#!/usr/bin/env python3
"""Unified WebSocket inference service for Yakutan's Qwen3-ASR and Hy-MT3 streaming."""

from __future__ import annotations

import argparse
import asyncio
import hmac
import logging
import json
import os
import socket
import sys
from http import HTTPStatus
from urllib.parse import parse_qs, urlsplit
from pathlib import Path
from typing import Any

import numpy as np
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from local_inference.remote_client import PROTOCOL_VERSION, REQUIRED_AUDIO_ENCODING, STREAM_SERVICE, TEXT_SERVICE
from remote_inference_service.stream_session import (
    ASRSessionState, HyMTBackend, MODEL_KIND, check_stream_dependencies,
    handle_subtitle_stream, handle_text_translation,
)

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18775)
    parser.add_argument("--runtime-root", default=os.getenv("YAKUTAN_RUNTIME_ROOT", str(PROJECT_ROOT)))
    parser.add_argument("--models-root", default=os.getenv("YAKUTAN_MODELS_ROOT", str(PROJECT_ROOT / "local_asr_models")))
    parser.add_argument(
        "--llama-url",
        default=os.getenv("YAKUTAN_HYMT3_LLAMA_URL", ""),
    )
    parser.add_argument("--max-message-bytes", type=int, default=128 * 1024)
    parser.add_argument("--device", default=os.getenv("YAKUTAN_HYMT3_DEVICE", "auto"))
    parser.add_argument("--auth-token", default=os.getenv("YAKUTAN_REMOTE_AUTH_TOKEN", ""))
    parser.add_argument("--warmup", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--microbatch", action=argparse.BooleanOptionalAction,
                        default=sys.platform != "win32",
                        help="share a multi-sequence Qwen context (default on Linux)")
    parser.add_argument(
        "--qwen-workers", type=int,
        default=int(os.getenv("YAKUTAN_QWEN_WORKERS", "16")),
        help="maximum Qwen sequence IDs combined into one llama.cpp microbatch",
    )
    parser.add_argument(
        "--qwen-batch-wait-ms", type=float,
        default=float(os.getenv("YAKUTAN_QWEN_BATCH_WAIT_MS", "80")),
        help="maximum adaptive batching delay for the oldest Qwen request",
    )
    return parser.parse_args()


def _require_dir(value: str, label: str) -> Path:
    path = Path(value).expanduser().resolve() if value else None
    if path is None or not path.is_dir():
        raise SystemExit(f"{label} is missing or not a directory: {value!r}")
    return path


def configure_runtime(runtime_root: Path, models_root: Path) -> None:
    sys.path.insert(0, str(runtime_root))
    # Both platforms must use the b11985 ABI; never reuse the older CUDA structs.
    os.environ.pop("YAKUTAN_LLAMA_ABI_PROFILE", None)
    import config
    from local_inference import model_manager

    model_manager.MODELS_DIR = models_root
    model_manager.prepare_qwen_llama_runtime_env()
    config.LOCAL_INFERENCE_DEVICE = "auto"
    config.LOCAL_QWEN_ENCODER_DEVICE = "gpu"
    config.LOCAL_QWEN_LOG_PIPELINE_TIMING = True


def _model_status(models_root: Path, *, external_mt_ready: bool | None = None) -> dict[str, dict[str, Any]]:
    from local_inference.model_manager import (
        HYMT3_DIR_NAME, HYMT3_MODEL_FILE, llama_runtime_required_paths, qwen3_required_paths,
    )

    qwen_paths = qwen3_required_paths(models_root)
    mt_paths = [
        models_root / HYMT3_DIR_NAME / HYMT3_MODEL_FILE, *llama_runtime_required_paths(models_root),
    ]
    asr_missing = [str(path) for path in qwen_paths if not path.is_file()]
    if external_mt_ready is None:
        mt_missing = [str(path) for path in mt_paths if not path.is_file()]
    else:
        mt_missing = [] if external_mt_ready else ["llama-server"]
    return {
        "qwen3-asr": {"ready": not asr_missing, "missing": asr_missing},
        MODEL_KIND: {"ready": not mt_missing, "missing": mt_missing, "model": HYMT3_MODEL_FILE},
    }


class ASREngineManager:
    def __init__(self, *, use_microbatch: bool, qwen_workers: int, qwen_batch_wait_ms: float) -> None:
        self._use_microbatch = use_microbatch
        self._qwen_workers = max(1, int(qwen_workers))
        self._qwen_load_lock = asyncio.Lock()
        self._qwen_run_lock = asyncio.Lock()
        self._qwen_base: Any | None = None
        self._qwen_scheduler: Any | None = None
        self._qwen_batch_wait_ms = max(0.0, float(qwen_batch_wait_ms))

    @staticmethod
    def _load_qwen_base():
        from local_inference.asr_qwen3 import Qwen3ASREngine
        return Qwen3ASREngine(corpus_text=None)

    async def _ensure_qwen_pool(self) -> None:
        if self._qwen_base is not None:
            return
        async with self._qwen_load_lock:
            if self._qwen_base is not None:
                return
            base = await asyncio.to_thread(self._load_qwen_base)
            if self._use_microbatch:
                import config
                from local_inference.qwen_microbatch import QwenDynamicBatchScheduler, QwenMicroBatchEngine

                engine = await asyncio.to_thread(
                    QwenMicroBatchEngine, base, max_sequences=self._qwen_workers,
                    n_ctx_per_sequence=config.LOCAL_QWEN_ASR_N_CTX,
                )
                self._qwen_scheduler = QwenDynamicBatchScheduler(engine, max_wait_ms=self._qwen_batch_wait_ms)
            self._qwen_base = base

    async def transcribe(
        self,
        name: str,
        state: ASRSessionState,
        audio: np.ndarray,
        payload: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, str, dict[str, float | int]]:
        queued_at = asyncio.get_running_loop().time()
        if name != "qwen3-asr":
            raise ValueError(f"unknown ASR engine: {name}")
        await self._ensure_qwen_pool()
        if not self._use_microbatch:
            return await self._transcribe_single(state, audio, payload, queued_at)
        from local_inference.qwen_microbatch import QwenBatchInput
        if self._qwen_scheduler is None:  # defensive; _ensure_qwen_pool sets it atomically
            raise RuntimeError("Qwen microbatch scheduler failed to initialize")
        result, context, draft, timing = await self._qwen_scheduler.submit(QwenBatchInput(
            audio=audio,
            language=str(payload.get("language") or "auto"),
            corpus_text=str(payload.get("corpus_text") or ""),
            context=str(payload.get("context") or state.context),
            draft_tokens=[] if payload.get("reset_draft") else list(state.draft_tokens),
            update_context=bool(payload.get("update_context", True)),
        ))
        state.context = context
        state.draft_tokens = draft
        total_ms = (asyncio.get_running_loop().time() - queued_at) * 1000
        timing["queue_ms"] = round(max(0.0, total_ms - float(timing.get("run_ms", 0.0))), 3)
        return result, state.context, timing

    async def _transcribe_single(self, state, audio, payload, queued_at):
        engine = self._qwen_base

        def transcribe():
            engine.set_language(str(payload.get("language") or "auto"))
            engine.set_corpus_text(str(payload.get("corpus_text") or ""))
            engine.set_context(str(payload.get("context") or state.context))
            # The model and context are shared, but speculative drafts are session state.
            engine._draft_tokens = [] if payload.get("reset_draft") else list(state.draft_tokens)
            result = engine.transcribe(audio, update_context=bool(payload.get("update_context", True)))
            state.context = engine.context
            state.draft_tokens = list(engine._draft_tokens)
            return result

        async with self._qwen_run_lock:
            clock = asyncio.get_running_loop().time
            started_at = clock()
            result = await asyncio.to_thread(transcribe)
            return result, state.context, {
                "queue_ms": round((started_at - queued_at) * 1000, 3),
                "run_ms": round((clock() - started_at) * 1000, 3),
                "workers": 1,
            }


def make_auth_process_request(token: str):
    if not token:
        return None

    def check(connection, request):
        url = urlsplit(request.path)
        query_tokens = parse_qs(url.query).get("token", [])
        supplied = url.path.removeprefix("/s/") if url.path.startswith("/s/") else (
            query_tokens[0] if len(query_tokens) == 1 else ""
        )
        if not hmac.compare_digest(supplied.encode("utf-8"), token.encode("utf-8")):
            return connection.respond(HTTPStatus.UNAUTHORIZED, "Unauthorized\n")
        return None

    return check


def make_connection_handler(models_status, manager, hymt):
    async def connection(websocket) -> None:
        async def reply(payload):
            await websocket.send(json.dumps(payload, ensure_ascii=False))

        try:
            raw = await asyncio.wait_for(websocket.recv(), timeout=10)
            init = json.loads(raw) if isinstance(raw, str) else None
            if not isinstance(init, dict):
                await reply({"type": "error", "code": "init_required"})
                return
            if init.get("protocol_version") != PROTOCOL_VERSION:
                await reply({"type": "error", "code": "unsupported_protocol",
                             "message": "Yakutan remote inference requires protocol v2"})
                return

            status = await asyncio.to_thread(models_status)
            if init.get("type") == "health":
                await reply({
                    "type": "health_ok",
                    "protocol_version": PROTOCOL_VERSION,
                    "service": STREAM_SERVICE,
                    "audio_encoding": REQUIRED_AUDIO_ENCODING,
                    "translation_model": MODEL_KIND,
                    "text_translation": True,
                    "ready": all(item["ready"] for item in status.values()),
                    "models": status,
                    "hostname": socket.gethostname(),
                })
                return
            if init.get("type") != "init":
                await reply({"type": "error", "code": "init_required"})
                return

            service = init.get("service")
            if service == STREAM_SERVICE:
                if not status["qwen3-asr"]["ready"]:
                    await reply({"type": "error", "code": "model_not_ready", "message": "Qwen3-ASR is not ready"})
                    return
                if init.get("machine_translation", True) and not status[MODEL_KIND]["ready"]:
                    await reply({"type": "error", "code": "model_not_ready", "message": "Hy-MT3 is not ready"})
                    return
                await handle_subtitle_stream(websocket, init, asr_manager=manager, hymt_backend=hymt)
            elif service == TEXT_SERVICE:
                if not status[MODEL_KIND]["ready"]:
                    await reply({"type": "error", "code": "model_not_ready", "message": "Hy-MT3 is not ready"})
                    return
                await handle_text_translation(websocket, hymt)
            else:
                await reply({"type": "error", "code": "unsupported_service"})
        except ConnectionClosed:
            return
        except (TypeError, ValueError, TimeoutError):
            await reply({"type": "error", "code": "invalid_message"})
        except Exception as exc:
            logger.exception("Remote inference connection failed")
            await reply({"type": "error", "code": "connection_failed", "message": str(exc)})

    return connection


async def main() -> None:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout)
    args = parse_args()
    models_root = _require_dir(args.models_root, "models root")
    configure_runtime(_require_dir(args.runtime_root, "runtime root"), models_root)
    missing = check_stream_dependencies()
    if missing:
        raise SystemExit("Missing remote v2 dependencies: " + ", ".join(missing))

    manager = ASREngineManager(use_microbatch=args.microbatch, qwen_workers=args.qwen_workers,
                               qwen_batch_wait_ms=args.qwen_batch_wait_ms)
    hymt = HyMTBackend(args.llama_url, args.device)

    def status():
        return _model_status(models_root, external_mt_ready=hymt.external_ready())

    if args.warmup:
        ready = await asyncio.to_thread(status)
        try:
            if ready["qwen3-asr"]["ready"]:
                for duration in (1, 6):
                    await manager.transcribe("qwen3-asr", ASRSessionState(),
                                             np.zeros(16000 * duration, dtype=np.float32), {})
        except Exception:
            logger.exception("Qwen3-ASR warmup failed")
        try:
            if ready[MODEL_KIND]["ready"]:
                await hymt.translate("你好。", "en", is_partial=False, history=[], previous_translation="")
        except Exception:
            logger.exception("Hy-MT3 warmup failed")

    try:
        async with serve(make_connection_handler(status, manager, hymt), args.host, args.port,
                         max_size=args.max_message_bytes, process_request=make_auth_process_request(args.auth_token)):
            logger.info("Yakutan protocol v2 listening on %s:%s", args.host, args.port)
            await asyncio.Future()
    finally:
        await asyncio.to_thread(hymt.close)


if __name__ == "__main__":
    asyncio.run(main())
