"""Hy-MT3 StreamRevise backend for the saved `hymt2` translation option."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import threading
import time
from typing import Dict, List, Optional

from local_inference.hymt_engine import (
    HyMT3LocalEngine as HyMT2LocalEngine, dispose_local_engine as _dispose_local_engine,
)
from local_inference.hymt_prompt import render_streamrevise_prompt, source_was_cut
from local_inference.remote_client import PROTOCOL_VERSION, TEXT_SERVICE, normalize_server_url
from shared.hymt_languages import normalize_hymt_language

from .base import BaseTranslationAPI
from local_inference.repetition_guard import (
    RETRY_REPEAT_PENALTY, is_runaway, max_translation_tokens, source_is_repetitive,
)

try:
    from websockets.sync.client import connect as _sync_ws_connect
except ImportError:  # pragma: no cover
    raise ImportError(
        "websockets not installed. Run: pip install websockets>=12"
    )

logger = logging.getLogger(__name__)

MAX_HISTORY = 8        # 服务端接受 <=10 条，取 8 与本应用上下文窗口一致
HISTORY_KEEP = 20      # 本地保留的完成句对上限（截断后再取最新一条发送）

def _local_backend_available() -> bool:
    """本地推理后端是否可用（仅本地推理版打包 / 源码模式带 local_inference 运行时）。"""
    try:
        from local_inference import is_local_inference_ui_enabled
    except Exception:
        return False
    try:
        return bool(is_local_inference_ui_enabled())
    except Exception:
        return False


def _sanitize_local_device(value) -> str:
    """把运行位置收敛成 'auto' / 'cpu' / 'vulkan:N'（不触碰 GPU 运行时）。"""
    normalized = str(value or "").strip().lower()
    if normalized == "cpu":
        return "cpu"
    if normalized.startswith("vulkan:") and normalized[len("vulkan:"):].isdigit():
        return normalized
    return "auto"


# ── 进程内共享本地引擎注册表（引用计数） ─────────────────────────────────
# 主/次翻译器等同一进程内的多个翻译器共享同一本地模型实例，避免重复加载
# 同一份 GGUF 占用数倍内存；引用计数归零时才真正释放模型与显存/内存。
# 加载与释放均线程安全（推理跑在 executor 线程，配置热重载/停止跑在事件循环线程）。

_local_engine_registry: Dict[tuple, Dict] = {}
_local_engine_registry_lock = threading.Lock()


def _local_engine_key(
    model_path: Optional[str], device: str
) -> tuple:
    """按 (模型文件, 运行位置) 归并共享实例：同一路径同一设备只加载一次。"""
    path = model_path
    if not path:
        try:
            from local_inference.model_manager import get_hymt2_model_path

            path = get_hymt2_model_path()
        except Exception:  # pragma: no cover - 非本地构建
            path = None
    return (str(path) if path else "", _sanitize_local_device(device))


def _new_engine_entry() -> Dict:
    return {
        "engine": None,
        "refcount": 0,
        "loading": False,
        "load_error": None,
        "load_event": threading.Event(),
    }


def acquire_local_engine(
    model_path: Optional[str] = None, device: str = "auto"
) -> HyMT2LocalEngine:
    """获取一个本地引擎引用；尚无实例时负责加载（同参数并发调用只会加载一次）。

    调用成功即持有 1 个引用，必须配对的 :func:`release_local_engine`。
    等待中的调用方会按 key 重新检查最新状态（等待期间实例可能被释放后重建）。
    """
    key = _local_engine_key(model_path, device)
    while True:
        with _local_engine_registry_lock:
            entry = _local_engine_registry.get(key)
            if entry is None:
                entry = _new_engine_entry()
                _local_engine_registry[key] = entry
            if entry["engine"] is not None:
                entry["refcount"] += 1
                return entry["engine"]
            if entry["loading"]:
                # 有加载在进行：等它结束后回到循环顶部重新按 key 检查
                # （加载完成前实例可能被全部引用释放，需继续等新实例）
                event = entry["load_event"]
                wait_inflight = True
            else:
                event = None
                wait_inflight = False
                # 首个请求（或上次失败后的重试）：由本调用方负责加载
                entry["loading"] = True
                entry["load_error"] = None
                entry["load_event"].clear()
                entry["refcount"] += 1

        if wait_inflight:
            event.wait()
            continue

        try:
            engine = HyMT2LocalEngine(model_path, device=device)
        except Exception as exc:
            with _local_engine_registry_lock:
                entry["engine"] = None
                entry["load_error"] = exc
                entry["loading"] = False
                entry["refcount"] -= 1
                entry["load_event"].set()
            raise
        with _local_engine_registry_lock:
            entry["engine"] = engine
            entry["load_event"].set()
            entry["loading"] = False
            refcount = entry["refcount"]
        logger.info(
            "Hy-MT3 本地引擎已加载（进程内共享实例，引用计数 %d）: %s",
            refcount,
            key,
        )
        return engine


def release_local_engine(engine: Optional[HyMT2LocalEngine]) -> bool:
    """释放一个本地引擎引用；引用计数归零时真正卸载模型（释放内存/显存）。"""
    if engine is None:
        return False
    with _local_engine_registry_lock:
        disposed = False
        for key, entry in _local_engine_registry.items():
            if entry["engine"] is engine:
                entry["refcount"] -= 1
                if entry["refcount"] <= 0:
                    entry["refcount"] = 0
                    # 先从注册表摘除并置空，避免等待中的 acquire 拿到已卸载实例
                    entry["engine"] = None
                    del _local_engine_registry[key]
                    disposed = True
                break
        if not disposed:
            return False
    _dispose_local_engine(engine)
    logger.info("Hy-MT3 本地引擎已卸载（引用计数归零，模型内存已释放）")
    return True


def get_local_engine_runtime_status() -> Dict:
    """进程内本地引擎运行时状态快照（供 Web 前端展示加载/已加载）。"""
    with _local_engine_registry_lock:
        engines = [
            {
                "model_path": model_path or None,
                "device": device,
                "loaded": entry["engine"] is not None,
                "loading": bool(entry["loading"] and entry["engine"] is None),
                "refcount": int(entry["refcount"]),
            }
            for (model_path, device), entry in _local_engine_registry.items()
        ]
    return {
        "loaded": any(e["loaded"] for e in engines),
        "loading": any(e["loading"] for e in engines),
        "engines": engines,
    }


class HyMT2API(BaseTranslationAPI):
    """Hy-MT3 实时流式修订翻译（支持 WebSocket 外部服务与本地 GGUF 推理）。"""

    SUPPORTS_CONTEXT = True

    DEFAULT_SOURCE_LANG = "en"
    DEFAULT_TARGET_LANG = "zh"

    def __init__(
        self,
        websocket_url: str = "",
        timeout: float = 30.0,
        max_retries: int = 3,
        proxy_url: Optional[str] = None,
        backend: str = "local",
        model_path: Optional[str] = None,
        local_device: str = "auto",
    ):
        self.backend = (backend or "local").lower().strip()
        if self.backend == "local" and not _local_backend_available():
            logger.warning(
                "Hy-MT3 本地推理运行时不可用（标准版不含本地模型支持），已回退到 API 后端"
            )
            self.backend = "api"
        self.websocket_url = (websocket_url or "").strip()
        self.timeout = float(timeout or 30.0)
        self.max_retries = int(max_retries if max_retries is not None else 3)
        self._proxy_url = proxy_url
        self._model_path = model_path
        self.local_device = _sanitize_local_device(local_device)
        self._local_engine: Optional[HyMT2LocalEngine] = None

        self._lock = threading.RLock()
        self._ws = None
        self.reset_session()

    # ── Session / chain state ─────────────────────────────────────────

    def reset_session(self) -> None:
        """重置进行中的句子修订链（识别会话开始 / 应用重配置时调用）。

        已完成句子的 ``history`` 保留（仍可作为上下文），仅清空当前句。
        """
        with self._lock:
            self._prev_source: Optional[str] = None
            self._prev_translation: Optional[str] = None
            # 上一次中间译文的 token，作为下一次修订的推测解码草稿（仅 local 后端用）
            self._prev_tokens: List[int] = []
            self._last_final = True
            self._last_source_lang: Optional[str] = None
            self._last_target_lang: Optional[str] = None
            self._history: List[List[str]] = []

    # ── Language helpers ───────────────────────────────────────────────

    @staticmethod
    def _normalize_lang(code: Optional[str]) -> str:
        return normalize_hymt_language(code)

    def _resolve_source_lang(self, source_language: str, detected: Optional[str]) -> str:
        code = self._normalize_lang(detected) or self._normalize_lang(source_language)
        if not code:
            # 兜底：沿用本连接最近一次已知的具体语言码
            code = self._last_source_lang or self.DEFAULT_SOURCE_LANG
        return code

    # ── Local engine lifecycle ─────────────────────────────────────────

    def load_local_engine(self) -> bool:
        """立即加载（或复用）本地模型；非 local 后端或已加载时直接返回。

        服务启动 / 切换为本地后端时由宿主调用，避免首次请求才加载。
        """
        if self.backend != "local" or self._local_engine is not None:
            return self._local_engine is not None
        self._local_engine = acquire_local_engine(
            self._model_path, device=self.local_device,
        )
        return True

    def unload_local_engine(self) -> bool:
        """放弃本实例对本地模型的引用；最后一个引用释放时真正卸载模型。

        返回是否成功释放了本实例持有的引用（是否真正卸载取决于引用计数）。
        """
        engine, self._local_engine = self._local_engine, None
        if engine is None:
            return False
        try:
            release_local_engine(engine)
            return True
        except Exception as e:
            logger.warning("Hy-MT3 本地引擎释放失败: %s", e)
            return False

    def close(self) -> None:
        """释放本实例持有的全部资源（本地模型引用 + WebSocket 连接）。"""
        self.unload_local_engine()
        self._close_ws()

    # ── Connection management ──────────────────────────────────────────

    def _close_ws(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass

    def _recv_json(self, ws) -> Dict:
        message = ws.recv(timeout=self.timeout)
        if isinstance(message, (bytes, bytearray)):
            message = bytes(message).decode("utf-8")
        data = json.loads(message)
        if not isinstance(data, dict):
            raise RuntimeError(f"unexpected non-object message: {data!r}")
        return data

    def _open_connection(self) -> None:
        """Open a WebSocket connection and complete the ``init`` handshake."""
        last_error: Optional[Exception] = None
        connect_kwargs: Dict = {"open_timeout": self.timeout, "close_timeout": 1}
        if self._proxy_url:
            connect_kwargs["proxy"] = self._proxy_url

        for attempt in range(self.max_retries + 1):
            ws = None
            try:
                ws = _sync_ws_connect(normalize_server_url(self.websocket_url), **connect_kwargs)
                ws.send(json.dumps({
                    "type": "init", "service": TEXT_SERVICE, "protocol_version": PROTOCOL_VERSION,
                }))
                reply = self._recv_json(ws)
                if (
                    reply.get("type") != "init_ok"
                    or reply.get("service") != TEXT_SERVICE
                    or reply.get("protocol_version") != PROTOCOL_VERSION
                ):
                    raise RuntimeError(
                        "远程服务不支持文本翻译，请使用 Yakutan v2 服务端或切换到本机翻译"
                    )
                self._ws = ws
                if attempt:
                    logger.info(
                        "Hy-MT3 connection established after %d retries", attempt
                    )
                return
            except Exception as exc:  # noqa: BLE001 - surface as [ERROR]
                last_error = exc
                if ws is not None:
                    try:
                        ws.close()
                    except Exception:
                        pass
                if attempt < self.max_retries:
                    time.sleep(min(2 ** attempt, 8.0))

        raise RuntimeError(
            f"cannot connect to Hy-MT3 service: "
            f"{last_error}"
        )

    def _request(self, payload: Dict) -> Dict:
        with self._lock:
            ws = self._ws
            if ws is None:
                self._open_connection()
                ws = self._ws
            try:
                ws.send(json.dumps(payload, ensure_ascii=False))
                reply = self._recv_json(ws)
            except Exception:
                # 传输层失败：断开，让下一次请求重连（无状态，重连不丢链）
                self._close_ws()
                raise
            if reply.get("type") == "error":
                raise RuntimeError(str(reply.get("message") or reply.get("code") or "Hy-MT3 server error"))
            if reply.get("type") != "translation":
                raise RuntimeError(f"unexpected Hy-MT3 message: {reply}")
            return reply

    # ── History helpers ────────────────────────────────────────────────

    @staticmethod
    def _strip_speaker_prefix(source: str) -> str:
        for prefix in ("[Me] ", "[Others] "):
            if source.startswith(prefix):
                return source[len(prefix):]
        return source

    @classmethod
    def _history_from_context_pairs(
        cls,
        context_pairs: Optional[List[Dict[str, str]]],
    ) -> List[List[str]]:
        """把 ContextAwareTranslator 的完成句对转成协议 history 格式。"""
        if not context_pairs:
            return []
        pairs: List[List[str]] = []
        for pair in context_pairs:
            source = cls._strip_speaker_prefix(str(pair.get("source") or "")).strip()
            target = str(pair.get("target") or "").strip()
            if source:
                pairs.append([source, target])
        return pairs[-MAX_HISTORY:]

    # ── Translation entry point ────────────────────────────────────────

    def translate(
        self,
        text: str,
        source_language: str = "auto",
        target_language: str = "zh-CN",
        context: Optional[str] = None,
        context_pairs: Optional[List[Dict[str, str]]] = None,
        **kwargs,
    ) -> str:
        if not text or not text.strip():
            return ""

        is_partial = bool(kwargs.get("is_partial", False))
        detected_source = kwargs.get("detected_source_language")
        source_lang = self._resolve_source_lang(source_language, detected_source)
        target_lang = self._normalize_lang(target_language) or (
            self._last_target_lang or self.DEFAULT_TARGET_LANG
        )
        history = self._history_from_context_pairs(context_pairs)

        if self.backend == "local":
            try:
                if self._local_engine is None:
                    # 兜底：宿主未预载时首次请求仍可用（走共享注册表）
                    self._local_engine = acquire_local_engine(
                        self._model_path, device=self.local_device,
                    )
                return self._translate_local(
                    text=text,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    is_partial=is_partial,
                    history=history,
                )
            except Exception as e:
                logger.warning("Hy-MT3 local translate failed: %s", e)
                return f"[ERROR] Hy-MT3 本地模型错误: {e}"

        if not self.websocket_url:
            return (
                "[ERROR] Hy-MT3: WebSocket 地址未配置，请在网页「翻译API设置」"
                "中填写远程推理服务地址。"
            )

        try:
            with self._lock:
                payload, previous_translation = self._build_update(
                    text=text, source_lang=source_lang, target_lang=target_lang,
                    is_partial=is_partial, history=history,
                )
                reply = self._request(payload)
                display = str(reply.get("text") or "").strip() or previous_translation or ""
                self._record_response(text=text, display=display, is_partial=is_partial,
                                      source_lang=source_lang, target_lang=target_lang)
            return display

        except Exception as e:
            logger.warning("Hy-MT3 translate failed: %s", e)
            return f"[ERROR] Hy-MT3: {e}"

    def _translate_local(
        self,
        *,
        text: str,
        source_lang: str,
        target_lang: str,
        is_partial: bool,
        history: List[List[str]],
    ) -> str:
        with self._lock:
            direction_changed = (
                self._last_source_lang not in (None, source_lang)
                or self._last_target_lang not in (None, target_lang)
            )
            if self._last_final or direction_changed or source_was_cut(self._prev_source, text):
                self._prev_source = None
                self._prev_translation = None
                self._prev_tokens = []
            if direction_changed:
                self._history.clear()
            prompt = render_streamrevise_prompt(
                target_lang=target_lang,
                current_source=text,
                is_partial=is_partial,
                history=[pair[0] for pair in (history or self._history)],
                previous_translation=self._prev_translation or "",
            )
            if self._local_engine is None:
                display = ""
            else:
                inference_started = time.monotonic()
                guard = not source_is_repetitive(text)
                max_tokens = max_translation_tokens(text)
                display, out_tokens = self._local_engine.generate(
                    prompt, max_tokens=max_tokens, draft=self._prev_tokens or None,
                    stop_on_runaway=guard,
                )
                if guard and is_runaway(display):
                    display, out_tokens = self._local_engine.generate(
                        prompt, max_tokens=max_tokens, repeat_penalty=RETRY_REPEAT_PENALTY,
                        stop_on_runaway=True,
                    )
                # 同一句的下一次修订拿这次的结果当草稿；整句定稿后这一句就翻篇了。
                self._prev_tokens = [] if not is_partial else out_tokens
                # 临时：本地模型每次推理后输出一行日志，记录本次耗时（毫秒）
                print(
                    f"[Hy-MT3 本地] 推理完成（{'最终' if not is_partial else '中间'}）: "
                    f"耗时 {(time.monotonic() - inference_started) * 1000.0:.0f}ms"
                )

            self._prev_source = text
            self._prev_translation = display
            self._last_final = not is_partial
            self._last_source_lang = source_lang
            self._last_target_lang = target_lang
            if not is_partial and text and display:
                self._history.append([text, display])
                self._history = self._history[-HISTORY_KEEP:]
            return display

    def _build_update(
        self,
        *,
        text: str,
        source_lang: str,
        target_lang: str,
        is_partial: bool,
        history: List[List[str]],
    ) -> tuple[Dict, Optional[str]]:
        with self._lock:
            direction_changed = (
                (
                    self._last_source_lang is not None
                    and source_lang != self._last_source_lang
                )
                or (
                    self._last_target_lang is not None
                    and target_lang != self._last_target_lang
                )
            )
            if self._last_final or direction_changed or source_was_cut(self._prev_source, text):
                self._prev_source = None
                self._prev_translation = None
            if direction_changed:
                self._history.clear()
            previous_translation = self._prev_translation

            payload: Dict = {
                "type": "translate_text",
                "is_final": not is_partial,
                "source": text,
                "target_lang": target_lang,
                "previous_translation": previous_translation or "",
                "history": [pair[0] for pair in (history or self._history[-MAX_HISTORY:])],
            }
        return payload, previous_translation

    def _record_response(
        self,
        *,
        text: str,
        display: str,
        is_partial: bool,
        source_lang: str,
        target_lang: str,
    ) -> None:
        with self._lock:
            self._last_final = not is_partial
            self._last_source_lang = source_lang
            self._last_target_lang = target_lang
            if not is_partial:
                # 句子已完成：记入历史，清空修订链（下一条 update 自动开新句）
                if text.strip() and display.strip():
                    self._history.append([text, display])
                    if len(self._history) > HISTORY_KEEP:
                        self._history = self._history[-HISTORY_KEEP:]
                self._prev_source = None
                self._prev_translation = None
                self._prev_tokens = []
            else:
                self._prev_source = text
                self._prev_translation = display
