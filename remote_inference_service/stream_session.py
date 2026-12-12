"""Opus subtitle sessions and Yakutan's v2 text-translation service."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import threading
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

from websockets.exceptions import ConnectionClosed

from local_inference.hymt_prompt import (
    HYMT3_STOP_SEQUENCES, TRAINED_HISTORY_PAIRS, clean_hymt3_output, render_streamrevise_prompt,
)
from local_inference.opus_audio import RawOpusDecoder
from local_inference.remote_client import PROTOCOL_VERSION, REQUIRED_AUDIO_ENCODING, STREAM_SERVICE, TEXT_SERVICE
from local_inference.repetition_guard import (
    RETRY_REPEAT_PENALTY, is_runaway, max_translation_tokens, source_is_repetitive,
)
from local_inference.subtitle_pipeline import LocalSubtitlePipeline
from shared.hymt_languages import normalize_hymt_language
from speech_recognizers.base_speech_recognizer import SpeechRecognitionCallback

MODEL_KIND = "hymt3-1.8b"


def check_stream_dependencies() -> list[str]:
    from local_inference.model_manager import is_silero_cached
    from local_inference.opus_native import ensure_libopus_available

    issues = []
    try:
        ensure_libopus_available()
    except RuntimeError as exc:
        issues.append(str(exc))
    if not is_silero_cached():
        issues.append("Silero VAD model")
    return issues


class HyMTBackend:
    def __init__(self, url: str = "", device: str = "auto") -> None:
        self.url = url
        self.device = device
        self._engine = None
        self._load_lock = asyncio.Lock()

    def external_ready(self) -> bool | None:
        if not self.url:
            return None
        url = urlsplit(self.url)
        health_url = urlunsplit((url.scheme, url.netloc, "/health", "", ""))
        try:
            with urlopen(health_url, timeout=1) as response:
                return response.status == 200
        except OSError:
            return False

    async def _complete(self, prompt: str, max_tokens: int, guard: bool,
                        repeat_penalty: float) -> str:
        if self.url:
            body = json.dumps({
                "prompt": prompt, "n_predict": max_tokens, "temperature": 0,
                "repeat_penalty": repeat_penalty, "cache_prompt": True,
                "stop": HYMT3_STOP_SEQUENCES,
            }).encode("utf-8")

            def complete():
                request = Request(self.url, data=body, headers={"Content-Type": "application/json"})
                with urlopen(request, timeout=60) as response:
                    return clean_hymt3_output(str(json.load(response).get("content") or ""))

            return await asyncio.to_thread(complete)

        async with self._load_lock:
            if self._engine is None:
                from local_inference.hymt_engine import HyMT3LocalEngine

                self._engine = await asyncio.to_thread(HyMT3LocalEngine, device=self.device)
        text, _ = await asyncio.to_thread(self._engine.generate, prompt, max_tokens=max_tokens,
                                          repeat_penalty=repeat_penalty, stop_on_runaway=guard)
        return text

    async def translate(self, source: str, target: str, *, is_partial: bool,
                        history: list[str], previous_translation: str) -> str:
        prompt = render_streamrevise_prompt(
            target_lang=target, current_source=source, is_partial=is_partial,
            history=history, previous_translation=previous_translation,
        )
        guard = not source_is_repetitive(source)
        max_tokens = max_translation_tokens(source)
        text = await self._complete(prompt, max_tokens, guard, 1.0)
        if guard and is_runaway(text):
            text = await self._complete(prompt, max_tokens, guard, RETRY_REPEAT_PENALTY)
        return text or previous_translation

    def close(self) -> None:
        if self._engine is not None:
            from local_inference.hymt_engine import dispose_local_engine

            dispose_local_engine(self._engine)
            self._engine = None


@dataclass
class ASRSessionState:
    context: str = ""
    draft_tokens: list[int] = field(default_factory=list)


class _ServerASREngine:
    def __init__(self, manager, loop, disconnected):
        self.manager = manager
        self.loop = loop
        self.disconnected = disconnected
        self.state = ASRSessionState()
        self.language = "auto"
        self.corpus_text = ""

    def set_language(self, language):
        self.language = language

    def set_corpus_text(self, text):
        self.corpus_text = text or ""

    def reset_draft(self):
        self.state.draft_tokens = []

    def unload(self):
        self.reset_draft()

    def transcribe(self, audio, *, update_context=True):
        if self.disconnected.is_set():
            return None
        future = asyncio.run_coroutine_threadsafe(
            self.manager.transcribe("qwen3-asr", self.state, audio, {
                "language": self.language, "corpus_text": self.corpus_text, "update_context": False,
            }),
            self.loop,
        )
        result, _, _ = future.result()
        if update_context:
            self.reset_draft()
        return result


class _RowTranslator:
    def __init__(self, backend, loop, disconnected):
        self.backend = backend
        self.loop = loop
        self.disconnected = disconnected
        self.previous_source = ""
        self.previous_translation = ""
        self.previous_target = ""

    def translate(self, text, *, target_language, is_partial, context_pairs, **_kwargs):
        from local_inference.hymt_prompt import source_was_cut

        if self.disconnected.is_set():
            return ""
        keep_previous = self.previous_target == target_language and not source_was_cut(self.previous_source, text)
        previous = self.previous_translation if keep_previous else ""
        history = [row["source"] for row in context_pairs if row.get("source")]
        future = asyncio.run_coroutine_threadsafe(
            self.backend.translate(text, target_language, is_partial=is_partial, history=history,
                                   previous_translation=previous), self.loop,
        )
        self.previous_translation = future.result()
        self.previous_source = text
        self.previous_target = target_language
        return self.previous_translation

    def close(self):
        pass  # The server owns the shared engine.


class _StreamCallback(SpeechRecognitionCallback):
    def __init__(self, pipeline, settings, on_error):
        self.pipeline = pipeline
        self.settings = settings
        self.report_error = on_error
        self._language = ""

    def on_result(self, event):
        language = normalize_hymt_language((event.raw or {}).get("language"))
        language = language or self._language or normalize_hymt_language(self.settings.get("source_language")) or "en"
        self._language = "" if event.is_final else language
        settings = self.settings.copy()
        mode = settings.get("translation", "one_way")
        target = normalize_hymt_language(settings.get("translation_target_lang")) or "zh"
        if mode == "two_way":
            first = normalize_hymt_language(settings.get("target_lang_1")) or "en"
            second = normalize_hymt_language(settings.get("target_lang_2")) or "ja"
            target = second if language == first else first
        enabled = mode != "none" and settings.get("translation_enabled", True)
        enabled = bool(enabled and settings.get("machine_translation", True)
                       and (event.is_final or settings.get("translate_partials", True)))
        self.pipeline.update(event.text, event.is_final, language, target, translation_enabled=enabled)

    def on_error(self, error):
        self.report_error(error)


def _vad_settings(init):
    supplied = init.get("vad")
    if not isinstance(supplied, dict):
        return {}
    settings = {}
    if supplied.get("vad_mode") in ("silero", "energy", "disabled"):
        settings["vad_mode"] = supplied["vad_mode"]
    for key, low, high in (
        ("vad_threshold", 0.01, 0.99), ("min_speech_duration", 0.1, 5),
        ("max_speech_duration", 1, 60), ("silence_duration", 0.2, 6), ("pre_speech_duration", 0, 2),
    ):
        value = supplied.get(key)
        if isinstance(value, (int, float)) and low <= value <= high:
            settings[key] = float(value)
    return settings


async def handle_subtitle_stream(websocket, init, *, asr_manager, hymt_backend) -> None:
    from speech_recognizers.local_speech_recognizer import LocalSpeechRecognizer

    if init.get("audio_encoding") != REQUIRED_AUDIO_ENCODING or init.get("sample_rate") != 16000:
        await websocket.send(json.dumps({"type": "error", "code": "unsupported_audio_format",
                                         "message": "Expected 16 kHz mono Opus"}))
        return

    segmentation_mode = init.get("segmentation_mode", "sentence")
    if segmentation_mode not in ("sentence", "silence"):
        await websocket.send(json.dumps({
            "type": "error", "code": "unsupported_segmentation_mode",
            "message": "segmentation_mode must be 'sentence' or 'silence'",
        }))
        return

    loop = asyncio.get_running_loop()
    disconnected = threading.Event()
    outgoing = asyncio.Queue(maxsize=256)
    settings = dict(init)

    def enqueue(payload):
        if disconnected.is_set():
            return
        if outgoing.full():
            disconnected.set()
            asyncio.create_task(websocket.close(1013, "subtitle output backlog"))
            return
        outgoing.put_nowait(payload)

    def publish(kind, **payload):
        if not disconnected.is_set():
            loop.call_soon_threadsafe(enqueue, {"type": kind, **payload})

    def on_error(exc):
        publish("error", code="stream_error", message=str(exc))

    pipeline = LocalSubtitlePipeline(
        lambda: _RowTranslator(hymt_backend, loop, disconnected),
        lambda frame: publish("frame", frame=frame), lambda row: publish("final_row", row=row),
        on_error,
        silence_only=segmentation_mode == "silence",
    )

    async def send_updates():
        while (message := await outgoing.get()) is not None:
            await websocket.send(json.dumps(message, ensure_ascii=False))

    recognizer = None
    decoder = None
    sender = None
    graceful = False
    try:
        decoder = RawOpusDecoder()
        recognizer = LocalSpeechRecognizer(
            _StreamCallback(pipeline, settings, on_error),
            source_language=str(settings.get("source_language") or "auto"),
            corpus_text=str(settings.get("corpus_text") or ""),
            engine_factory=lambda: _ServerASREngine(asr_manager, loop, disconnected),
            vad_settings=_vad_settings(init),
        )
        await asyncio.to_thread(recognizer.start)
        await websocket.send(json.dumps({
            "segmentation_mode": segmentation_mode,
            "type": "init_ok", "protocol_version": PROTOCOL_VERSION, "service": STREAM_SERVICE,
            "audio_encoding": REQUIRED_AUDIO_ENCODING, "sample_rate": 16000,
            "translation_model": MODEL_KIND, "prompt_mode": "streamrevise",
        }))
        sender = asyncio.create_task(send_updates())
        async for raw in websocket:
            if isinstance(raw, bytes):
                try:
                    recognizer.send_audio_frame(decoder.decode(raw))
                except (RuntimeError, ValueError) as exc:
                    on_error(exc)
                continue
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                on_error("Expected a JSON control object")
                continue
            if payload.get("type") == "stop":
                graceful = True
                break
            if payload.get("type") == "config_update":
                settings.update(payload)
                recognizer.update_context(
                    source_language=str(settings.get("source_language") or "auto"),
                    corpus_text=str(settings.get("corpus_text") or ""),
                )
            else:
                on_error("Unsupported subtitle stream control")
    except ConnectionClosed:
        pass
    finally:
        if not graceful:
            disconnected.set()
        if decoder is not None:
            decoder.close()
        try:
            if recognizer is not None:
                await asyncio.to_thread(recognizer.stop)
        finally:
            try:
                await asyncio.to_thread(pipeline.close)
            finally:
                if sender is not None:
                    if graceful and not disconnected.is_set():
                        enqueue({"type": "stopped"})
                        if not outgoing.full():
                            outgoing.put_nowait(None)
                        else:
                            await websocket.close(1013, "subtitle output backlog")
                    else:
                        sender.cancel()
                    await asyncio.gather(sender, return_exceptions=True)


async def handle_text_translation(websocket, backend) -> None:
    await websocket.send(json.dumps({"type": "init_ok", "service": TEXT_SERVICE,
                                     "protocol_version": PROTOCOL_VERSION}))
    async for raw in websocket:
        payload = json.loads(raw) if isinstance(raw, str) else None
        if not isinstance(payload, dict) or payload.get("type") != "translate_text":
            await websocket.send(json.dumps({"type": "error", "code": "unsupported_message"}))
            continue
        source = str(payload.get("source") or "").strip()
        target = normalize_hymt_language(payload.get("target_lang")) or "zh"
        history = payload.get("history")
        history = [str(item) for item in history[-TRAINED_HISTORY_PAIRS:]] if isinstance(history, list) else []
        try:
            text = await backend.translate(source, target, is_partial=not payload.get("is_final"),
                                           history=history, previous_translation=str(payload.get("previous_translation") or "")) if source else ""
            reply = {"type": "translation", "text": text}
        except Exception as exc:
            reply = {"type": "error", "code": "translation_failed", "message": str(exc)}
        await websocket.send(json.dumps(reply, ensure_ascii=False))
