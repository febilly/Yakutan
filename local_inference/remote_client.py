"""Protocol v2 full-duplex Opus client for the remote Qwen3-ASR + Hy-MT service."""
from __future__ import annotations

import asyncio
from collections import deque
import json
import logging
import threading
from typing import Any, Callable
from urllib.parse import urlsplit

from websockets.asyncio.client import connect as async_connect
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect as sync_connect

from .opus_audio import FRAME_MS, RawOpusEncoder

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = 2
STREAM_SERVICE = "subtitle_stream"
TEXT_SERVICE = "text_translation"
REQUIRED_AUDIO_ENCODING = "opus"
SAMPLE_RATE = 16000
_MAX_QUEUED_AUDIO_PACKETS = 256
HYMT3_MODELS = {"hymt3-1.8b", "hymt3-7b"}


def normalize_server_url(value: str | None) -> str:
    url = str(value or "").strip()
    if not url:
        return ""
    if "://" not in url:
        url = "ws://" + url
    if url.startswith("http://"):
        url = "ws://" + url[7:]
    elif url.startswith("https://"):
        url = "wss://" + url[8:]
    parsed = urlsplit(url)
    if parsed.scheme not in {"ws", "wss"} or not parsed.hostname:
        raise ValueError("远程推理地址须为 ws:// 或 wss:// 地址")
    if parsed.username or parsed.password or parsed.fragment:
        raise ValueError("远程推理地址不能包含用户名、密码或片段")
    _ = parsed.port  # Validate malformed/out-of-range ports before connecting.
    return url


def _recv_json(ws, timeout: float) -> dict[str, Any]:
    raw = ws.recv(timeout=timeout)
    if isinstance(raw, (bytes, bytearray)):
        raw = bytes(raw).decode("utf-8")
    reply = json.loads(raw)
    if not isinstance(reply, dict):
        raise RuntimeError("远程推理服务返回了无效消息")
    if reply.get("type") == "error":
        raise RuntimeError(str(reply.get("message") or reply.get("code") or "远程推理失败"))
    return reply


def probe_remote_server(url: str, *, timeout: float = 10.0) -> dict[str, Any]:
    try:
        normalized = normalize_server_url(url)
        if not normalized:
            raise ValueError("远程推理服务器地址为空")
        with sync_connect(normalized, open_timeout=timeout, close_timeout=1) as ws:
            ws.send(json.dumps({"type": "health", "protocol_version": PROTOCOL_VERSION}))
            reply = _recv_json(ws, timeout)
        if (
            reply.get("type") != "health_ok"
            or reply.get("protocol_version") != PROTOCOL_VERSION
            or reply.get("audio_encoding") != REQUIRED_AUDIO_ENCODING
        ):
            raise RuntimeError("远程服务协议不兼容，需要 protocol v2 (Opus) 推理服务")
        return reply
    except Exception as exc:
        return {"ready": False, "error": str(exc)}


def remote_translation_info(status: dict[str, Any]) -> dict[str, Any]:
    kind = status.get("translation_model")
    if kind not in HYMT3_MODELS:
        return {}
    models = status.get("models") or {}
    if not isinstance(models, dict):
        return {}
    info = models.get(kind) or models.get("hymt2")
    return info if isinstance(info, dict) else {}


def remote_readiness_error(status: dict[str, Any], *, translation_enabled: bool) -> str:
    if status.get("error"):
        return str(status["error"])
    encoding = status.get("audio_encoding")
    if encoding is not None and encoding != REQUIRED_AUDIO_ENCODING:
        return "远程推理服务不支持 Opus 音频流"
    models = status.get("models")
    if isinstance(models, dict):
        missing: list[str] = []
        asr_info = models.get("qwen3-asr")
        if not isinstance(asr_info, dict) or not asr_info.get("ready"):
            missing.append("qwen3-asr")
        if translation_enabled:
            if not remote_translation_info(status).get("ready"):
                missing.append("Hy-MT3")
        return "远程模型未就绪: " + ", ".join(missing) if missing else ""
    return "" if status.get("ready") else "远程推理服务未就绪"


class RemoteSubtitleStreamClient:
    """Full-duplex WebSocket sink: encodes PCM16 -> Opus and receives subtitle frames."""

    def __init__(
        self,
        server_url: str,
        *,
        init_config: dict[str, Any],
        on_frame: Callable[[dict[str, Any]], None],
        on_final: Callable[[dict[str, Any]], None],
        on_error: Callable[[Exception | str], None],
        on_disconnect: Callable[[Exception | None], None] | None = None,
        timeout: float = 10.0,
        stop_timeout: float = 10.0,
    ) -> None:
        self.server_url = normalize_server_url(server_url)
        if not self.server_url:
            raise ValueError("远程推理服务器地址为空")
        self._init_config = dict(init_config)
        self._on_frame = on_frame
        self._on_final = on_final
        self._on_error = on_error
        self._on_disconnect = on_disconnect
        self.timeout = max(1.0, float(timeout))
        self._stop_timeout = max(1.0, float(stop_timeout))

        self._encode_lock = threading.Lock()
        self._encoder: RawOpusEncoder | None = None
        self._running = False
        self._stopping = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task | None = None
        self._audio_buf: deque[bytes] = deque(maxlen=_MAX_QUEUED_AUDIO_PACKETS)
        self._control_buf: deque[str] = deque()
        self._outgoing_event: asyncio.Event | None = None
        self._thread: threading.Thread | None = None
        self._ready_event = threading.Event()
        self._start_error: Exception | None = None
        self.server_info: dict[str, Any] = {}

    def start(self) -> dict[str, Any]:
        with self._encode_lock:
            if self._running:
                return dict(self.server_info)
            # Fail fast before opening a socket if libopus is unavailable.
            self._encoder = RawOpusEncoder(SAMPLE_RATE)
            self._running = True
            self._stopping = False
            self._start_error = None
            self._ready_event.clear()

        self._thread = threading.Thread(
            target=self._run_thread,
            name="RemoteSubtitleStream",
            daemon=True,
        )
        self._thread.start()

        if not self._ready_event.wait(timeout=self.timeout + 2.0):
            self._cancel_task()
            self.stop()
            raise RuntimeError("连接远程推理服务器超时")
        if self._start_error is not None:
            error = self._start_error
            self.stop()
            raise error
        return dict(self.server_info)

    def send(self, pcm_bytes: bytes) -> None:
        """WebSocket-compatible PCM16 sink called directly by AudioStreamer."""
        if not pcm_bytes:
            return
        with self._encode_lock:
            if not self._running or self._stopping or self._encoder is None:
                return
            loop = self._loop
            if loop is None or loop.is_closed():
                return
            try:
                packets = self._encoder.encode(pcm_bytes)
            except Exception as exc:
                self._report_error(exc)
                return
            for packet in packets:
                self._enqueue_audio(packet)

    def update_config(self, updates: dict[str, Any]) -> None:
        payload = {"type": "config_update", **updates}
        self._enqueue_control(json.dumps(payload, ensure_ascii=False))

    def stop(self) -> None:
        final_packets: list[bytes] = []
        with self._encode_lock:
            already_stopped = not self._running and self._encoder is None and self._thread is None
            self._stopping = True
            encoder, self._encoder = self._encoder, None
            if encoder is not None:
                try:
                    final_packets = encoder.finish()
                except Exception:
                    try:
                        encoder.close()
                    except Exception:
                        logger.debug("Failed to close the Opus encoder", exc_info=True)
            self._running = False
        if already_stopped:
            return

        for packet in final_packets:
            self._enqueue_audio(packet)
        self._enqueue_control(json.dumps({"type": "stop"}))

        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=self._stop_timeout + 2.0)
            if thread.is_alive():
                self._cancel_task()
                thread.join(timeout=2.5)
        self._thread = None

    def _cancel_task(self) -> None:
        loop, task = self._loop, self._task
        if loop is not None and task is not None:
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass

    def _enqueue_audio(self, packet: bytes) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return

        def _put() -> None:
            self._audio_buf.append(packet)
            if self._outgoing_event is not None:
                self._outgoing_event.set()

        try:
            loop.call_soon_threadsafe(_put)
        except RuntimeError:
            pass

    def _enqueue_control(self, message: str) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return

        def _put() -> None:
            self._control_buf.append(message)
            if self._outgoing_event is not None:
                self._outgoing_event.set()

        try:
            loop.call_soon_threadsafe(_put)
        except RuntimeError:
            pass

    def _report_error(self, error: Exception | str) -> None:
        try:
            self._on_error(error)
        except Exception:
            logger.debug("Remote stream error callback failed", exc_info=True)

    def _run_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._audio_buf.clear()
        self._control_buf.clear()
        self._outgoing_event = asyncio.Event()
        self._task = loop.create_task(self._run_async())
        try:
            loop.run_until_complete(self._task)
        except asyncio.CancelledError:
            pass
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            self._loop = None
            self._task = None
            self._outgoing_event = None
            self._audio_buf.clear()
            self._control_buf.clear()
            loop.close()

    async def _run_async(self) -> None:
        assert self._outgoing_event is not None
        disconnect_error: Exception | None = None
        handshake_done = False
        try:
            async with async_connect(
                self.server_url,
                open_timeout=self.timeout,
                close_timeout=2.0,
                ping_interval=20,
                ping_timeout=20,
                max_size=16 * 1024 * 1024,
            ) as ws:
                init_payload = {
                    "type": "init",
                    "protocol_version": PROTOCOL_VERSION,
                    "service": STREAM_SERVICE,
                    "audio_encoding": REQUIRED_AUDIO_ENCODING,
                    "sample_rate": SAMPLE_RATE,
                    "frame_ms": FRAME_MS,
                    **self._init_config,
                }
                await ws.send(json.dumps(init_payload, ensure_ascii=False))
                raw_reply = await asyncio.wait_for(ws.recv(), timeout=self.timeout)
                if isinstance(raw_reply, (bytes, bytearray)):
                    raw_reply = bytes(raw_reply).decode("utf-8")
                reply = json.loads(raw_reply)
                if not isinstance(reply, dict):
                    raise RuntimeError("远程推理服务返回了无效握手消息")
                if reply.get("type") == "error":
                    raise RuntimeError(str(reply.get("message") or reply.get("code") or "远程推理握手失败"))
                if (
                    reply.get("type") != "init_ok"
                    or reply.get("protocol_version") != PROTOCOL_VERSION
                    or reply.get("service") != STREAM_SERVICE
                    or reply.get("audio_encoding") != REQUIRED_AUDIO_ENCODING
                ):
                    raise RuntimeError("远程推理流式握手不兼容，需要 protocol v2 (Opus) 推理服务")

                if self._init_config.get("segmentation_mode") == "silence" and reply.get("segmentation_mode") != "silence":
                    logger.warning("Remote server did not confirm silence segmentation; punctuation may split speech")
                self.server_info = reply
                handshake_done = True
                self._ready_event.set()

                sender = asyncio.create_task(self._send_loop(ws))
                receiver = asyncio.create_task(self._recv_loop(ws))
                try:
                    done, _ = await asyncio.wait((sender, receiver), return_when=asyncio.FIRST_COMPLETED)
                    if sender in done:
                        sender.result()
                        await asyncio.wait_for(receiver, timeout=self._stop_timeout)
                    else:
                        receiver.result()
                finally:
                    sender.cancel()
                    receiver.cancel()
                    await asyncio.gather(sender, receiver, return_exceptions=True)
        except Exception as exc:
            if not handshake_done:
                self._start_error = exc
                self._ready_event.set()
                return
            if not self._stopping:
                disconnect_error = exc
                self._report_error(f"远程推理连接已断开：{exc}")
        finally:
            if not handshake_done:
                self._ready_event.set()
            with self._encode_lock:
                self._running = False
                encoder, self._encoder = self._encoder, None
                if encoder is not None:
                    try:
                        encoder.close()
                    except Exception:
                        pass
            if handshake_done and not self._stopping and self._on_disconnect is not None:
                try:
                    self._on_disconnect(disconnect_error)
                except Exception:
                    logger.debug("Remote disconnect callback failed", exc_info=True)

    @staticmethod
    def _is_stop_control(payload: str) -> bool:
        try:
            return json.loads(payload).get("type") == "stop"
        except Exception:
            return False

    async def _send_loop(self, ws) -> None:
        assert self._outgoing_event is not None
        while True:
            if self._control_buf and not self._is_stop_control(self._control_buf[0]):
                await ws.send(self._control_buf.popleft())
                continue
            if self._audio_buf:
                await ws.send(self._audio_buf.popleft())
                continue
            if self._control_buf:
                ctrl = self._control_buf.popleft()
                await ws.send(ctrl)
                if self._is_stop_control(ctrl):
                    return
                continue
            self._outgoing_event.clear()
            await self._outgoing_event.wait()

    async def _recv_loop(self, ws) -> None:
        while True:
            try:
                raw = await ws.recv()
            except ConnectionClosed as exc:
                if self._stopping:
                    return
                raise RuntimeError(str(exc)) from exc

            if isinstance(raw, (bytes, bytearray)):
                continue
            try:
                msg = json.loads(raw)
            except Exception:
                continue
            if not isinstance(msg, dict):
                continue
            msg_type = msg.get("type")
            if msg_type == "frame":
                frame = msg.get("frame")
                if isinstance(frame, dict):
                    self._on_frame(frame)
            elif msg_type == "final_row":
                row = msg.get("row")
                if isinstance(row, dict):
                    self._on_final(row)
            elif msg_type == "error":
                self._report_error(str(msg.get("message") or msg.get("code") or "远程推理失败"))
            elif msg_type == "stopped":
                return
