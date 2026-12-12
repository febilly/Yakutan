"""Protocol v2 exercises real Opus and WebSockets with deterministic model substitutes."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

import config
from local_inference.remote_client import normalize_server_url, probe_remote_server, remote_readiness_error
from remote_inference_service.server import make_auth_process_request, make_connection_handler
from speech_recognizers.recognizer_factory import create_recognizer
from streaming_translation.api.hymt2 import HyMT2API


def test_normalize_server_url_keeps_path_and_auth_query():
    assert normalize_server_url("https://example.test/s/key?token=a/") == "wss://example.test/s/key?token=a/"
    assert normalize_server_url("127.0.0.1:18775") == "ws://127.0.0.1:18775"


def test_asr_can_run_when_hymt3_is_missing():
    status = {"ready": False, "translation_model": "hymt3-7b", "audio_encoding": "opus",
              "models": {"qwen3-asr": {"ready": True}, "hymt3-7b": {"ready": False}}}
    assert not remote_readiness_error(status, translation_enabled=False)
    assert "Hy-MT3" in remote_readiness_error(status, translation_enabled=True)


def test_authenticated_v2_audio_flush_and_text_translation(monkeypatch):
    monkeypatch.setattr(config, "LOCAL_INFERENCE_BACKEND", "remote")
    monkeypatch.setattr(config, "LOCAL_INFERENCE_REMOTE_TIMEOUT_SECONDS", 2)
    monkeypatch.setattr(config, "LOCAL_VAD_MODE", "energy")
    monkeypatch.setattr(config, "LOCAL_VAD_MIN_SPEECH_DURATION", 0.1)
    monkeypatch.setattr(config, "LOCAL_INCREMENTAL_ASR", False)
    monkeypatch.setattr(config, "TRANSLATION_API_TYPE", "hymt2")
    monkeypatch.setattr(config, "ENABLE_TRANSLATION", True)
    monkeypatch.setattr(config, "TARGET_LANGUAGE", "zh")
    monkeypatch.setattr(config, "SECONDARY_TARGET_LANGUAGE", None)
    monkeypatch.setattr(config, "SMART_TARGET_PRIMARY_ENABLED", False)
    monkeypatch.setattr(config, "SMART_TARGET_SECONDARY_ENABLED", False)

    reports = []
    calls = []

    async def transcribe(engine_name, _state, audio, request):
        reports.append((engine_name, audio.copy(), request))
        return {"text": "Hello world. Still talking!", "language": "en"}, "", {}

    async def translate(source, target, **kwargs):
        calls.append((source, target, kwargs))
        return "你好，世界。"

    async def exercise():
        models = {"qwen3-asr": {"ready": True}, "hymt3-1.8b": {"ready": True}}
        handler = make_connection_handler(lambda: models, SimpleNamespace(transcribe=transcribe),
                                          SimpleNamespace(translate=translate))
        async with serve(handler, "127.0.0.1", 0, process_request=make_auth_process_request("test-token")) as listener:
            url = f"ws://127.0.0.1:{listener.sockets[0].getsockname()[1]}"
            assert not (await asyncio.to_thread(probe_remote_server, url, timeout=2))["ready"]
            url += "/s/test-token"
            async with connect(url) as ws:
                await ws.send(json.dumps({"type": "health", "protocol_version": 1}))
                assert json.loads(await ws.recv())["code"] == "unsupported_protocol"

            for mode in (None, "sentence", "silence", "unknown"):
                async with connect(url) as ws:
                    init = {"type": "init", "protocol_version": 2, "service": "subtitle_stream",
                            "audio_encoding": "opus", "sample_rate": 16000}
                    if mode is not None:
                        init["segmentation_mode"] = mode
                    await ws.send(json.dumps(init))
                    reply = json.loads(await ws.recv())
                    if mode == "unknown":
                        assert reply["code"] == "unsupported_segmentation_mode"
                    else:
                        assert reply["segmentation_mode"] == (mode or "sentence")
                        await ws.send(json.dumps({"type": "stop"}))

            monkeypatch.setattr(config, "LOCAL_INFERENCE_SERVER_URL", url)
            callback = Mock()
            recognizer = create_recognizer("local", callback, corpus_text="test hotword")
            await asyncio.to_thread(recognizer.start)
            try:
                samples = np.sin(2 * np.pi * 300 * np.arange(6437) / 16000)
                # A short leftover PCM block must be sent before stop, too.
                recognizer.send_audio_frame((samples * 9000).astype("<i2").tobytes())
                await asyncio.to_thread(recognizer.pause)
                events = [call.args[0] for call in callback.on_result.call_args_list]
                assert [(item.text, item.is_final, item.translation) for item in events] == [
                    ("Hello world.", True, "你好，世界。"),
                    ("Still talking!", True, "你好，世界。"),
                ]
                await asyncio.to_thread(recognizer.resume)
            finally:
                await asyncio.to_thread(recognizer.stop)

            callback.on_error.assert_not_called()
            callback.on_session_started.assert_called_once()
            callback.on_session_stopped.assert_called_once()
            api = HyMT2API(backend="api", websocket_url=url, timeout=2, max_retries=0)
            try:
                assert await asyncio.to_thread(api.translate, "Hello.", "en", "zh") == "你好，世界。"
            finally:
                await asyncio.to_thread(api.close)

    asyncio.run(exercise())
    assert len(reports) == 1
    assert reports[0][0] == "qwen3-asr"
    assert len(reports[0][1]) >= 6437
    assert reports[0][2]["corpus_text"].startswith("test hotword")
    assert [(source, target) for source, target, _ in calls] == [("Hello world.", "zh"), ("Still talking!", "zh"), ("Hello.", "zh")]
