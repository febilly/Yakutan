"""
OSC (Open Sound Control) 管理模块
负责处理VRChat的OSC通信，包括接收静音消息和发送聊天框消息
"""
import asyncio
import json
import logging
import time
import threading
import urllib.request
from typing import List, Optional, Tuple
from dataclasses import dataclass
from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import ThreadingOSCUDPServer
from pythonosc.udp_client import SimpleUDPClient

from vrchat_oscquery.common import dict_to_dispatcher
import vrchat_oscquery.common as vrchat_osc_common
from vrchat_oscquery.threaded import vrc_osc

import config as app_config
from shared.vrchat_text_limits import (
    normalize_osc_text_max_length,
    trim_text_prefix_to_limit,
)
from text_processor import (
    RTL_PDI,
    RTL_RLI,
    apply_arabic_reshaper_if_needed,
    is_rtl_isolate_wrapped,
)

__all__ = ["OSCManager", "osc_manager"]

logger = logging.getLogger(__name__)

# 翻译头部行（None 或空字符串表示禁用）
TRANSLATION_HEADER = ""

# 消息优先级
PRIORITY_HIGH = 1  # 最终确认的消息
PRIORITY_LOW = 2   # ongoing 消息

VRCHAT_MUTE_PATH = "/avatar/parameters/MuteSelf"

# VRChat 自己也会发布一个 OSCQuery 服务，节点树里带参数当前值，
# 可以用来在启动时主动读取静音状态（HTTP 端口每次启动都是随机的，只能靠 mDNS 发现）
VRCHAT_OSCQUERY_SERVICE_TYPE = "_oscjson._tcp.local."
VRCHAT_OSCQUERY_NAME_PREFIX = "VRChat-Client-"

@dataclass
class QueuedMessage:
    """待发送的消息实体"""
    text: str
    ongoing: bool
    priority: int
    timestamp: float


@dataclass
class HistoryMessage:
    """历史消息实体，用于拼接发送"""
    text: str
    timestamp: float
    speaker: str = "?"


class OSCManager:
    """OSC管理器单例类，负责OSC服务器和客户端的管理"""
    
    _instance = None
    _client = None
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(OSCManager, cls).__new__(cls)
        return cls._instance
    
    def __init__(self, truncate_messages: Optional[bool] = None):
        if not hasattr(self, '_initialized'):
            self._initialized = True
            self._client = None
            self._mute_callback = None  # 静音状态变化的回调函数
            self._oscquery_enabled = bool(
                getattr(app_config, "OSC_QUERY_ENABLED", True)
            )
            self._oscquery_app_name = (
                str(getattr(app_config, "OSCQUERY_APP_NAME", "DeafaultAppName")).strip()
                or "DeafaultAppName"
            )
            
            self._last_mute_value: Optional[bool] = None
            self._oscquery_lock = threading.Lock()
            self._oscquery_connected = False
            self._oscquery_httpd = None
            self._compat_server = None
            self._compat_server_thread = None
            self._compat_server_target: Optional[Tuple[str, int]] = None
            self._active_receive_mode: Optional[str] = None
            self._vrchat_linked_logged = False
            
            # 发送节流配置（仅保留一个待发消息）
            self._cooldown_seconds = 1.0  # 发送冷却时间（秒）
            self._last_send_time = 0.0  # 上次发送时间
            self._pending_message: Optional[QueuedMessage] = None
            self._pending_timer: Optional[threading.Timer] = None
            self._state_lock = threading.Lock()
            self._truncate_enabled = True
            self._message_history: list[HistoryMessage] = []
            self._speak_history: list[HistoryMessage] = []
            self._history_ttl_seconds = 10.0
            self._header_line = TRANSLATION_HEADER
            self._udp_send_target: Optional[Tuple[str, int]] = None
            self._ipc_client = None

            self._emit("[OSC] OSC manager initialized")
        if truncate_messages is not None:
            self._truncate_enabled = bool(truncate_messages)

    def _emit(self, message: str, level: str = "info"):
        print(message)
        if level == "warning":
            logger.warning(message)
        elif level == "error":
            logger.error(message)
        elif level == "debug":
            logger.debug(message)
        else:
            logger.info(message)

    @staticmethod
    def _normalize_udp_port(value, default: int) -> int:
        try:
            port = int(value)
        except (TypeError, ValueError):
            port = default
        return max(1, min(65535, port))

    @staticmethod
    def _compat_mode_enabled() -> bool:
        checker = getattr(app_config, "is_osc_compat_mode_enabled", None)
        if callable(checker):
            return bool(checker())
        return bool(getattr(app_config, "OSC_COMPAT_MODE", False))

    @staticmethod
    def _effective_text_max_length() -> Optional[int]:
        getter = getattr(app_config, "get_effective_osc_text_max_length", None)
        if callable(getter):
            return getter()
        return normalize_osc_text_max_length(
            getattr(app_config, "OSC_TEXT_MAX_LENGTH", None)
        )

    def _compat_listen_target(self) -> Tuple[str, int]:
        host = (getattr(app_config, "OSC_SERVER_IP", None) or "127.0.0.1").strip() or "127.0.0.1"
        port = self._normalize_udp_port(
            getattr(app_config, "OSC_COMPAT_LISTEN_PORT", 9001),
            9001,
        )
        return host, port
    
    def set_mute_callback(self, callback):
        """
        设置静音状态变化的回调函数
        
        Args:
            callback: 回调函数，接收一个布尔参数 (mute_value)
                     当收到 MuteSelf=True 时调用 callback(True)
                     当收到 MuteSelf=False 时调用 callback(False)
        """
        self._mute_callback = callback
        self._emit("[OSC] Mute callback registered")
    
    def clear_mute_callback(self):
        """清除静音状态回调函数"""
        self._mute_callback = None
        self._emit("[OSC] Mute callback cleared")

    def set_ipc_client(self, ipc_client):
        self._ipc_client = ipc_client
        self._emit("[OSC] IPC client registered")

    def clear_ipc_client(self):
        self._ipc_client = None
        self._emit("[OSC] IPC client cleared")

    def get_udp_client(self):
        """获取 OSC UDP 客户端（发往 VRChat；端口来自 config.OSC_SEND_TARGET_PORT）。"""
        host = (getattr(app_config, "OSC_CLIENT_IP", None) or "127.0.0.1").strip() or "127.0.0.1"
        try:
            port = int(getattr(app_config, "OSC_SEND_TARGET_PORT", 9000))
        except (TypeError, ValueError):
            port = 9000
        port = max(1, min(65535, port))
        target = (host, port)
        if self._client is None or self._udp_send_target != target:
            self._client = SimpleUDPClient(host, port)
            self._udp_send_target = target
            self._emit(f"[OSC] UDP client -> {host}:{port}")
        return self._client

    def _notify_mute_callback(self, mute_value: bool):
        if self._mute_callback is None:
            logger.debug("[OSC] Mute callback is not set; ignoring MuteSelf update")
            return

        try:
            if asyncio.iscoroutinefunction(self._mute_callback):
                try:
                    running_loop = asyncio.get_running_loop()
                    running_loop.create_task(self._mute_callback(mute_value))
                except RuntimeError:
                    asyncio.run(self._mute_callback(mute_value))
            else:
                self._mute_callback(mute_value)
        except Exception as e:
            self._emit(f"[OSC] Error while invoking mute callback: {e}", level="error")

    @staticmethod
    def _parse_mute_value(raw_value) -> Optional[bool]:
        """Parse OSC mute payload into bool with tolerant type handling."""
        if isinstance(raw_value, bool):
            return raw_value
        if isinstance(raw_value, (int, float)):
            return bool(raw_value)
        if isinstance(raw_value, str):
            normalized = raw_value.strip().lower()
            if normalized in ("true", "1", "on", "yes", "mute", "muted"):
                return True
            if normalized in ("false", "0", "off", "no", "unmute", "unmuted"):
                return False
        return None
    
    def _handle_mute_self(self, address, *args):
        """处理来自OSC的MuteSelf消息"""
        if not args:
            self._emit(f"[OSC] Received MuteSelf without args: address={address}", level="warning")
            return

        raw_value = args[0]
        mute_value = self._parse_mute_value(raw_value)
        if mute_value is None:
            self._emit(
                f"[OSC] Unable to parse MuteSelf value: raw={raw_value!r}, type={type(raw_value).__name__}",
                level="warning",
            )
            return

        with self._oscquery_lock:
            previous = self._last_mute_value
            self._last_mute_value = mute_value
        if previous == mute_value:
            self._emit(
                f"[OSC] Received duplicated MuteSelf={mute_value} (raw={raw_value!r}), ignored",
                level="debug",
            )
            return

        self._emit(
            f"[OSC] Received MuteSelf: {mute_value} (raw={raw_value!r}, type={type(raw_value).__name__})"
        )
        if not self._vrchat_linked_logged:
            self._vrchat_linked_logged = True
            self._oscquery_connected = True
            if self._active_receive_mode == "compat":
                self._emit("[OSC Compat] Linked with game (received first MuteSelf event)")
            else:
                self._emit("[OSCQuery] Linked with VRChat (received first MuteSelf event)")
        self._notify_mute_callback(mute_value)

    @staticmethod
    def _http_get_json(url: str, timeout: float):
        with urllib.request.urlopen(url, timeout=timeout) as response:
            body = response.read()
        return json.loads(body.decode("utf-8", "replace"))

    @staticmethod
    def _find_oscquery_node(root, path: str):
        """Walk an OSCQuery tree (CONTENTS nesting) down to the node at `path`."""
        node = root
        for segment in path.strip("/").split("/"):
            if not isinstance(node, dict):
                return None
            contents = node.get("CONTENTS")
            if not isinstance(contents, dict):
                return None
            node = contents.get(segment)
        return node

    @classmethod
    def _extract_mute_from_node(cls, node) -> Optional[bool]:
        """Read a bool out of an OSCQuery node: VALUE first, TYPE tag as fallback."""
        if not isinstance(node, dict):
            return None

        values = node.get("VALUE")
        if isinstance(values, list) and values:
            parsed = cls._parse_mute_value(values[0])
            if parsed is not None:
                return parsed

        type_tag = node.get("TYPE")
        if type_tag == "T":
            return True
        if type_tag == "F":
            return False
        return None

    def _discover_vrchat_oscquery_endpoints(self, timeout: float) -> List[Tuple[str, int]]:
        """Browse mDNS for VRChat's own OSCQuery HTTP service (blocking)."""
        from zeroconf import ServiceBrowser, Zeroconf

        endpoints: List[Tuple[str, int]] = []
        discovered = threading.Event()
        info_timeout_ms = max(500, int(timeout * 1000))

        class _VRChatServiceListener:
            def add_service(self, zeroconf_instance, service_type, name):
                if not name.startswith(VRCHAT_OSCQUERY_NAME_PREFIX):
                    return
                try:
                    info = zeroconf_instance.get_service_info(
                        service_type, name, timeout=info_timeout_ms
                    )
                except Exception as error:
                    logger.debug("[OSCQuery] Failed to resolve %s: %r", name, error)
                    return
                if info is None or not info.port:
                    return
                for address in info.parsed_addresses():
                    endpoint = (address, int(info.port))
                    if endpoint not in endpoints:
                        endpoints.append(endpoint)
                if endpoints:
                    discovered.set()

            def update_service(self, zeroconf_instance, service_type, name):
                self.add_service(zeroconf_instance, service_type, name)

            def remove_service(self, zeroconf_instance, service_type, name):
                pass

        zeroconf_instance = Zeroconf()
        try:
            ServiceBrowser(
                zeroconf_instance,
                VRCHAT_OSCQUERY_SERVICE_TYPE,
                _VRChatServiceListener(),
            )
            discovered.wait(timeout)
        finally:
            zeroconf_instance.close()
        return endpoints

    def _fetch_mute_state_from_endpoint(
        self, host: str, port: int, timeout: float
    ) -> Optional[bool]:
        host_part = f"[{host}]" if ":" in host else host
        base_url = f"http://{host_part}:{port}"

        try:
            node = self._http_get_json(base_url + VRCHAT_MUTE_PATH, timeout)
        except Exception as error:
            logger.debug("[OSCQuery] Leaf query failed on %s: %r", base_url, error)
            node = None

        mute_value = self._extract_mute_from_node(node)
        if mute_value is not None:
            return mute_value

        # 叶子节点查不到就退回整棵树再找一次
        try:
            root = self._http_get_json(base_url + "/", timeout)
        except Exception as error:
            logger.debug("[OSCQuery] Root query failed on %s: %r", base_url, error)
            return None
        return self._extract_mute_from_node(
            self._find_oscquery_node(root, VRCHAT_MUTE_PATH)
        )

    def inspect_vrchat_oscquery(self, timeout: float = 2.0) -> dict:
        """同步探查 VRChat 的 OSCQuery 服务，供启动前检查使用（阻塞，最多 timeout 秒）。

        返回 {'detected': bool, 'endpoints': [(host, port)], 'osc_ip': str|None, 'osc_port': int|None}，
        其中 osc_ip / osc_port 来自 VRChat 的 ?HOST_INFO，即它实际接收 OSC 的地址与端口。
        """
        result = {"detected": False, "endpoints": [], "osc_ip": None, "osc_port": None}
        try:
            endpoints = self._discover_vrchat_oscquery_endpoints(timeout)
        except Exception as error:
            self._emit(f"[OSCQuery] Failed to browse for VRChat: {error!r}", level="warning")
            return result

        if not endpoints:
            return result

        result["detected"] = True
        result["endpoints"] = endpoints

        for host, port in endpoints:
            host_part = f"[{host}]" if ":" in host else host
            try:
                host_info = self._http_get_json(
                    f"http://{host_part}:{port}/?HOST_INFO", timeout
                )
            except Exception as error:
                logger.debug("[OSCQuery] HOST_INFO query failed on %s:%s: %r", host, port, error)
                continue
            if not isinstance(host_info, dict):
                continue
            try:
                osc_port = int(host_info.get("OSC_PORT"))
            except (TypeError, ValueError):
                continue
            result["osc_ip"] = host_info.get("OSC_IP") or None
            result["osc_port"] = osc_port
            break

        return result

    def _probe_mute_state_blocking(self, timeout: float) -> Optional[bool]:
        endpoints = self._discover_vrchat_oscquery_endpoints(timeout)
        if not endpoints:
            self._emit(
                "[OSCQuery] VRChat OSCQuery service not found; falling back to event-driven mute state",
                level="debug",
            )
            return None

        for host, port in endpoints:
            mute_value = self._fetch_mute_state_from_endpoint(host, port, timeout)
            if mute_value is not None:
                self._emit(f"[OSCQuery] Probed MuteSelf={mute_value} from {host}:{port}")
                return mute_value

        self._emit(
            "[OSCQuery] VRChat OSCQuery service found but MuteSelf value is unavailable",
            level="debug",
        )
        return None

    async def probe_initial_mute_state(self, timeout: Optional[float] = None) -> Optional[bool]:
        """启动时主动读取一次游戏内的静音状态，避免必须等玩家切换一次麦克风。

        走的是 VRChat 自己发布的 OSCQuery HTTP 服务（节点树带当前值）。
        只在还没收到过任何真实 MuteSelf 事件时生效；读不到就静默放弃。
        """
        if not bool(getattr(app_config, "OSC_MUTE_PROBE_ENABLED", True)):
            return None

        try:
            probe_timeout = float(
                timeout
                if timeout is not None
                else getattr(app_config, "OSC_MUTE_PROBE_TIMEOUT_SECONDS", 3.0)
            )
        except (TypeError, ValueError):
            probe_timeout = 3.0
        probe_timeout = max(0.5, min(10.0, probe_timeout))

        with self._oscquery_lock:
            if self._last_mute_value is not None:
                return None

        try:
            mute_value = await asyncio.to_thread(
                self._probe_mute_state_blocking, probe_timeout
            )
        except Exception as error:
            self._emit(f"[OSCQuery] Failed to probe initial mute state: {error!r}", level="warning")
            return None

        if mute_value is None:
            return None

        with self._oscquery_lock:
            # 探测期间收到了真实事件，以事件为准
            if self._last_mute_value is not None:
                self._emit(
                    "[OSCQuery] Discarded probed mute state; a live MuteSelf event arrived first",
                    level="debug",
                )
                return None
            self._last_mute_value = mute_value

        self._emit(f"[OSCQuery] Applying probed initial MuteSelf={mute_value}")
        self._notify_mute_callback(mute_value)
        return mute_value

    async def start_server(self, app_name: Optional[str] = None):
        """Start the configured OSC receive service and wait for callbacks."""
        if app_name is not None:
            normalized_name = str(app_name).strip()
            if normalized_name:
                self._oscquery_app_name = normalized_name

        if self._compat_mode_enabled():
            target = self._compat_listen_target()
            with self._oscquery_lock:
                already_running = (
                    self._active_receive_mode == "compat"
                    and self._compat_server is not None
                    and self._compat_server_target == target
                )
            if already_running:
                self._emit(f"[OSC Compat] Direct listener already running on {target[0]}:{target[1]}")
                return None

            await self._stop_receive_service()
            try:
                server, server_thread = await asyncio.to_thread(
                    self._start_compat_server_blocking,
                    target[0],
                    target[1],
                )
                with self._oscquery_lock:
                    self._compat_server = server
                    self._compat_server_thread = server_thread
                    self._compat_server_target = target
                    self._active_receive_mode = "compat"
                    self._vrchat_linked_logged = False
                    self._oscquery_connected = False
                    self._last_mute_value = None
                self._emit(
                    f"[OSC Compat] Listening on {target[0]}:{target[1]} for {VRCHAT_MUTE_PATH}"
                )
            except Exception as error:
                with self._oscquery_lock:
                    self._compat_server = None
                    self._compat_server_thread = None
                    self._compat_server_target = None
                    if self._active_receive_mode == "compat":
                        self._active_receive_mode = None
                self._emit(f"[OSC Compat] Failed to start direct listener: {error!r}", level="error")
            return None

        if not self._oscquery_enabled:
            await self._stop_receive_service()
            self._emit("[OSC] OSCQuery is disabled by config; skipping startup", level="warning")
            return None

        with self._oscquery_lock:
            already_running = (
                self._active_receive_mode == "oscquery"
                and self._oscquery_httpd is not None
            )
        if already_running:
            self._emit("[OSC] OSCQuery service is already running")
            return None

        await self._stop_receive_service()
        try:
            httpd = await asyncio.to_thread(self._start_oscquery_service_blocking)
            with self._oscquery_lock:
                self._oscquery_httpd = httpd
                self._active_receive_mode = "oscquery"
                self._vrchat_linked_logged = False
                self._oscquery_connected = False
                self._last_mute_value = None
            self._emit(
                f"[OSCQuery] Service published as '{self._oscquery_app_name}'. Waiting for VRChat to connect..."
            )
        except Exception as error:
            with self._oscquery_lock:
                self._oscquery_httpd = None
                if self._active_receive_mode == "oscquery":
                    self._active_receive_mode = None
            self._emit(f"[OSCQuery] Failed to publish OSCQuery service: {error!r}", level="error")
        return None

    def _start_oscquery_service_blocking(self):
        vrchat_osc_common.APP_HOST = "127.0.0.1"
        dispatcher = dict_to_dispatcher({VRCHAT_MUTE_PATH: self._handle_mute_self})
        return vrc_osc(self._oscquery_app_name, dispatcher, foreground=False)

    def _start_compat_server_blocking(self, host: str, port: int):
        dispatcher = Dispatcher()
        dispatcher.map(VRCHAT_MUTE_PATH, self._handle_mute_self)
        server = ThreadingOSCUDPServer((host, port), dispatcher)
        server_thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
        )
        server_thread.start()
        return server, server_thread

    def reset_runtime_state(self):
        """Reset per-run runtime state while keeping OSCQuery service alive."""
        with self._state_lock:
            if self._pending_timer is not None:
                self._pending_timer.cancel()
                self._pending_timer = None
            self._pending_message = None
            self._message_history.clear()
            self._speak_history.clear()
            self._last_send_time = 0.0

        self._last_mute_value = None
    
    async def stop_server(self):
        """Stop OSC receive service."""
        self.reset_runtime_state()
        await self._stop_receive_service()

    async def apply_runtime_config(self, app_name: Optional[str] = None):
        """Hot-apply OSC runtime config without restarting recognition."""
        self._apply_send_policy_changes()
        await self.start_server(app_name=app_name)

    async def _stop_receive_service(self):
        with self._oscquery_lock:
            httpd = self._oscquery_httpd
            compat_server = self._compat_server
            compat_thread = self._compat_server_thread
            active_mode = self._active_receive_mode
            self._oscquery_httpd = None
            self._compat_server = None
            self._compat_server_thread = None
            self._compat_server_target = None
            self._active_receive_mode = None

        if compat_server is not None:
            try:
                await asyncio.to_thread(self._shutdown_compat_server_blocking, compat_server, compat_thread)
                self._emit("[OSC Compat] Direct listener stopped")
            except Exception as error:
                self._emit(f"[OSC Compat] Error while stopping direct listener: {error}", level="warning")

        if httpd is not None:
            try:
                await asyncio.to_thread(self._shutdown_oscquery_service_blocking, httpd)
                self._emit("[OSCQuery] Service stopped")
            except Exception as error:
                self._emit(f"[OSCQuery] Error while stopping service: {error}", level="warning")

        if active_mode in {"oscquery", "compat"}:
            self._oscquery_connected = False
            self._vrchat_linked_logged = False
            self._last_mute_value = None

    @staticmethod
    def _shutdown_oscquery_service_blocking(httpd):
        httpd.shutdown()
        httpd.server_close()

    @staticmethod
    def _shutdown_compat_server_blocking(server, thread):
        server.shutdown()
        server.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)

    def _apply_send_policy_changes(self):
        pending_message = None
        if not self._compat_mode_enabled():
            return

        with self._state_lock:
            if self._pending_timer is not None:
                self._pending_timer.cancel()
                self._pending_timer = None
            if self._pending_message is not None:
                pending_message = self._pending_message
                self._pending_message = None
            self._last_send_time = 0.0

        if pending_message is not None:
            self._send_message_immediately(pending_message.text, pending_message.ongoing)
        self._last_mute_value = None

    @staticmethod
    def _contains_only_wrapped_rtl_lines(text: str) -> bool:
        lines = [line for line in (text or "").split("\n") if line]
        return bool(lines) and all(is_rtl_isolate_wrapped(line) for line in lines)

    def _truncate_wrapped_rtl_lines(self, text: str, max_length: int) -> str:
        lines = [line for line in (text or "").split("\n") if line]
        if not lines or max_length <= 0:
            return ""

        def assemble(line_list):
            return "\n".join(line_list)

        while len(lines) > 1 and len(assemble(lines)) > max_length:
            lines.pop(0)

        combined = assemble(lines)
        if len(combined) <= max_length:
            return combined

        line_overhead = len(RTL_RLI) + len(RTL_PDI)
        if max_length <= line_overhead:
            return ""

        inner_text = lines[-1][len(RTL_RLI):-len(RTL_PDI)]
        inner_text = self._truncate_text(inner_text, max_length=max_length - line_overhead)
        if not inner_text:
            return ""
        return f"{RTL_RLI}{inner_text}{RTL_PDI}"
    
    def _truncate_text(self, text: str, max_length: Optional[int] = None) -> str:
        """
        截断过长的文本，优先删除前面的句子
        
        Args:
            text: 需要截断的文本
            max_length: 最大长度限制
            
        Returns:
            截断后的文本
        """
        if max_length is None:
            max_length = self._effective_text_max_length()
        if not getattr(self, "_truncate_enabled", True):
            return text
        if max_length is None:
            return text
        if max_length <= 0:
            return ""

        if len(text) <= max_length:
            return text

        if self._contains_only_wrapped_rtl_lines(text):
            return self._truncate_wrapped_rtl_lines(text, max_length)
        
        return trim_text_prefix_to_limit(text, max_length)

    @staticmethod
    def _prepare_text_for_osc(text: str, max_length: Optional[int] = None) -> str:
        """Apply OSC-only text transforms while keeping panel text unchanged."""
        raw_text = text or ""
        processed_text = apply_arabic_reshaper_if_needed(raw_text, max_chars=max_length)
        if processed_text != raw_text:
            print(f"[TextPost] OSC发送原文：{raw_text}")
            print(f"[TextPost] OSC发送处理后：{processed_text} (repr={processed_text!r})")
        return processed_text

    def _prepare_outgoing_text_for_osc(self, text: str) -> str:
        max_length = self._effective_text_max_length()
        if not getattr(self, "_truncate_enabled", True):
            max_length = None

        text = self._prepare_text_for_osc(text, max_length=max_length)
        if max_length is None:
            return text
        return self._truncate_text(text, max_length=max_length)

    def _prune_history_locked(self, now: float):
        """移除超过 TTL 的历史消息（需要在锁内调用）"""
        ttl = getattr(self, "_history_ttl_seconds", 10.0)
        self._message_history = [msg for msg in self._message_history if now - msg.timestamp <= ttl]

    def _build_combined_history_locked(self) -> str:
        """组合历史消息，最多9行且超长时优先丢弃旧消息，始终保留头部（需要在锁内调用）"""
        header = getattr(self, "_header_line", "") or ""
        header_enabled = bool(header)
        max_lines = 9
        max_length = self._effective_text_max_length()

        # 构造行：前缀含说话人
        lines = []
        if header_enabled:
            lines.append(header)

        for msg in self._message_history:
            prefix = f"S{msg.speaker}：" if msg.speaker else "S？："
            lines.append(f"{prefix}{msg.text}")

        # 限制行数（保留最新），头部算一行
        while len(lines) > max_lines:
            # 如果有头部，先尝试移除最早的消息行（不能移除头部）
            if header_enabled and len(lines) == 1:
                break
            if header_enabled and len(lines) > 1:
                # 删除 header 之后的第一条消息
                lines.pop(1)
                if self._message_history:
                    self._message_history.pop(0)
            else:
                lines.pop(0)
                if self._message_history:
                    self._message_history.pop(0)

        def assemble(line_list):
            return "\n".join(line_list)

        combined = assemble(lines)
        if not combined:
            return ""

        if max_length is None:
            return combined

        # 超长时优先删除旧的整条消息（不删除头部）
        while len(combined) > max_length and len(lines) > 1:
            # 删除 header 后的第一条消息，如果没有 header 就删第一条
            drop_index = 1 if header_enabled and len(lines) > 1 else 0
            if drop_index < len(lines):
                lines.pop(drop_index)
            if self._message_history:
                self._message_history.pop(0)
            combined = assemble(lines)

        if len(combined) > max_length and len(lines) >= 1:
            # 仅剩头部 + 最新一条或只有一条消息仍然超长，截断最新消息
            header_overhead = len(lines[0]) + 1 if header_enabled and len(lines) > 1 else (len(lines[0]) if header_enabled else 0)
            if header_enabled and len(lines) > 1:
                latest_idx = len(lines) - 1
                budget = max(0, max_length - header_overhead)
                body = lines[latest_idx]
                truncated_body = self._truncate_text(body, max_length=budget if budget > 0 else 0)
                lines[latest_idx] = truncated_body
                if self._message_history:
                    self._message_history[-1] = HistoryMessage(
                        text=truncated_body.split("：", 1)[-1] if "：" in truncated_body else truncated_body,
                        timestamp=self._message_history[-1].timestamp,
                        speaker=self._message_history[-1].speaker,
                    )
                combined = assemble(lines)
            elif not header_enabled and lines:
                latest_idx = len(lines) - 1
                budget = max_length
                body = lines[latest_idx]
                truncated_body = self._truncate_text(body, max_length=budget)
                lines[latest_idx] = truncated_body
                if self._message_history:
                    self._message_history[-1] = HistoryMessage(
                        text=truncated_body.split("：", 1)[-1] if "：" in truncated_body else truncated_body,
                        timestamp=self._message_history[-1].timestamp,
                        speaker=self._message_history[-1].speaker,
                    )
                combined = assemble(lines)
            elif header_enabled and len(lines) == 1:
                lines[0] = self._truncate_text(lines[0], max_length=max_length)
                combined = assemble(lines)

        return combined

    def clear_history(self):
        """清空历史消息（线程安全）"""
        with self._state_lock:
            self._message_history.clear()
            self._speak_history.clear()

    def _send_high_priority_chatbox_update(self, text: str, ongoing: bool = False):
        """Queue an urgent chatbox update while still respecting send cooldown."""
        message = QueuedMessage(
            text=text,
            ongoing=ongoing,
            priority=PRIORITY_HIGH,
            timestamp=time.time(),
        )

        send_now = None

        with self._state_lock:
            now = time.time()
            elapsed = now - self._last_send_time
            can_send_now = elapsed >= self._cooldown_seconds and self._pending_message is None

            if can_send_now:
                self._last_send_time = now
                send_now = message
            else:
                if self._pending_message is not None:
                    logger.debug(
                        "[OSC] Replaced pending message priority %s -> %s",
                        self._pending_message.priority,
                        message.priority,
                    )
                else:
                    logger.debug("[OSC] Added pending high-priority chatbox update")

                self._pending_message = message
                self._schedule_pending_send_locked()

        if send_now is not None:
            self._send_message_immediately(send_now.text, send_now.ongoing)

    async def clear_chatbox(self):
        """清空 VRChat 聊天框：清理内部历史，并高优先级排队发送空字符串。"""
        # 清理内部状态，避免随后又把旧内容拼接发送出去
        self.clear_history()

        # IPC 委托模式：通过 IPC 发送空字符串
        if (self._ipc_client is not None
                and self._ipc_client.is_connected()
                and self._ipc_client.is_delegate_osc_enabled()):
            await self._ipc_client.send_message("", False)
            self._emit("[OSC] Chatbox cleared (via IPC)")
            return

        # 直接通过 UDP 高优先级发送空字符串清空聊天框，但仍遵守发送冷却
        self._send_high_priority_chatbox_update("", False)
        self._emit("[OSC] Chatbox cleared")

    def add_message_and_send(self, text: str, ongoing: bool = False, speaker: Optional[str] = None):
        """记录消息并按历史拼接发送，自动清理过期消息"""
        safe_text = (text or "").strip()
        if not safe_text:
            return

        speaker_label = (speaker or "").strip()
        speaker_label = speaker_label if speaker_label else "?"

        now = time.time()
        with self._state_lock:
            self._prune_history_locked(now)
            self._message_history.append(HistoryMessage(text=safe_text, timestamp=now, speaker=speaker_label))
            combined = self._build_combined_history_locked()

        if combined:
            # 使用已有的发送节流逻辑
            self.send_text_sync(combined, ongoing)
    
    def _schedule_pending_send_locked(self):
        """在锁内调用，安排发送待处理消息"""
        if self._pending_message is None:
            self._pending_timer = None
            return

        if self._pending_timer is not None:
            self._pending_timer.cancel()

        wait = self._cooldown_seconds - (time.time() - self._last_send_time)
        if wait <= 0:
            wait = 0.01  # 避免忙等待，稍作延迟

        timer = threading.Timer(wait, self._flush_pending_message)
        timer.daemon = True
        self._pending_timer = timer
        timer.start()

    def _flush_pending_message(self):
        """发送当前待处理的消息（如果冷却结束）"""
        with self._state_lock:
            message = self._pending_message
            if not message:
                self._pending_timer = None
                return

            elapsed = time.time() - self._last_send_time
            if elapsed < self._cooldown_seconds:
                # 冷却尚未结束，重新安排
                logger.debug("[OSC] Cooldown active; delaying pending message")
                self._schedule_pending_send_locked()
                return

            # 可以发送
            self._pending_message = None
            self._pending_timer = None
            self._last_send_time = time.time()
            text = message.text
            ongoing = message.ongoing

        self._send_message_immediately(text, ongoing)
    
    def _send_message_immediately(self, text: str, ongoing: bool):
        """
        立即发送消息到VRChat聊天框（内部方法）
        
        Args:
            text: 要发送的文本
            ongoing: 是否正在输入中
        """
        try:
            client = self.get_udp_client()
            client.send_message("/chatbox/typing", ongoing)
            client.send_message("/chatbox/input", [text, True, not ongoing])
            logger.info(f"[OSC] Sent chatbox message: '{text}' (ongoing={ongoing})")
        except Exception as e:
            logger.error(f"[OSC] Failed to send OSC message: {e}")
    
    async def set_typing(self, typing: bool):
        if (self._ipc_client is not None 
                and self._ipc_client.is_connected() 
                and self._ipc_client.is_delegate_osc_enabled()):
            await self._ipc_client.set_typing(typing)
            return
        if hasattr(asyncio, "to_thread"):
            await asyncio.to_thread(self.set_typing_sync, typing)
        else:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self.set_typing_sync, typing)

    def set_typing_sync(self, typing: bool):
        """
        设置 VRChat 聊天框的 typing 状态
        
        Args:
            typing: True 表示正在输入，False 表示停止输入
        """
        try:
            client = self.get_udp_client()
            client.send_message("/chatbox/typing", typing)
            logger.debug(f"[OSC] Set typing state: {typing}")
        except Exception as e:
            logger.error(f"[OSC] Failed to set typing state: {e}")
    
    def _speak_chatbox(self, text: str, ongoing: bool) -> str:
        """Keep whole language groups; a draft only overlays committed history."""
        lines = [line.strip() for line in text.splitlines() if line.strip()][:9]
        if not lines:
            return ""
        limit = self._effective_text_max_length() if self._truncate_enabled else None
        if limit is not None:
            while len(lines) > 1 and 2 * len(lines) - 1 > limit:
                lines.pop()
            budget = limit - len(lines) + 1
            order = sorted(range(len(lines)), key=lambda i: len(lines[i]))
            for remaining, index in zip(range(len(lines), 0, -1), order):
                lines[index] = self._truncate_text(lines[index], max_length=budget // remaining)
                budget -= len(lines[index])
        block = "\n".join(lines)
        now = time.time()
        with self._state_lock:
            self._speak_history = [
                msg for msg in self._speak_history
                if now - msg.timestamp <= self._history_ttl_seconds
            ]
            history = list(self._speak_history) if ongoing else self._speak_history
            history.append(HistoryMessage(text=block, timestamp=now))
            while len(history) > 1:
                combined = "\n".join(msg.text for msg in history)
                if combined.count("\n") < 9 and (limit is None or len(combined) <= limit):
                    return combined
                history.pop(0)
            return block

    async def send_text(self, text: str, ongoing: bool):
        if (self._ipc_client is not None 
                and self._ipc_client.is_connected() 
                and self._ipc_client.is_delegate_osc_enabled()):
            text = self._prepare_outgoing_text_for_osc(text)
            await self._ipc_client.send_message(text, ongoing)
            return
        # The IPC receiver owns history and prefixes when delegated.
        text = self._speak_chatbox(text, ongoing)
        if hasattr(asyncio, "to_thread"):
            await asyncio.to_thread(self.send_text_sync, text, ongoing)
        else:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self.send_text_sync, text, ongoing)

    def send_text_sync(self, text: str, ongoing: bool):
        """发送文本到 VRChat（带冷却，最多保留一个待发消息）"""
        text = self._prepare_outgoing_text_for_osc(text)

        if self._compat_mode_enabled():
            with self._state_lock:
                if self._pending_timer is not None:
                    self._pending_timer.cancel()
                    self._pending_timer = None
                self._pending_message = None
                self._last_send_time = time.time()
            self._send_message_immediately(text, ongoing)
            return
        
        # 确定优先级
        priority = PRIORITY_LOW if ongoing else PRIORITY_HIGH

        message = QueuedMessage(
            text=text,
            ongoing=ongoing,
            priority=priority,
            timestamp=time.time(),
        )

        send_now = None

        with self._state_lock:
            now = time.time()
            elapsed = now - self._last_send_time
            can_send_now = elapsed >= self._cooldown_seconds and self._pending_message is None

            if can_send_now:
                self._last_send_time = now
                send_now = message
            else:
                if self._pending_message is not None:
                    if priority == PRIORITY_LOW and self._pending_message.priority == PRIORITY_HIGH:
                        logger.debug("[OSC] Dropped low-priority message; high-priority pending exists")
                        return
                    logger.debug(
                        "[OSC] Replaced pending message priority %s -> %s",
                        self._pending_message.priority,
                        priority,
                    )
                else:
                    logger.debug("[OSC] Added pending message (priority=%s)", priority)

                self._pending_message = message
                self._schedule_pending_send_locked()

        if send_now is not None:
            self._send_message_immediately(send_now.text, send_now.ongoing)


# 创建全局单例实例
osc_manager = OSCManager()
