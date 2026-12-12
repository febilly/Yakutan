"""Adapt protocol-v2 subtitle rows to Yakutan recognition events."""
from __future__ import annotations

import threading
import time

import config
from local_inference.remote_client import (
    RemoteSubtitleStreamClient, probe_remote_server, remote_readiness_error,
)
from shared.hymt_languages import normalize_hymt_language
from vrcx_context_bridge import build_asr_context_text

from .base_speech_recognizer import RecognitionEvent, SpeechRecognizer


class RemoteSpeechRecognizer(SpeechRecognizer):
    def __init__(self, callback, source_language, corpus_text, sample_rate=16000):
        if sample_rate != 16000:
            raise ValueError("远程推理 v2 需要 16 kHz 音频")
        self._callback = callback
        self._source_language = source_language
        self._corpus_text = corpus_text
        self._url = config.LOCAL_INFERENCE_SERVER_URL
        self._timeout = config.LOCAL_INFERENCE_REMOTE_TIMEOUT_SECONDS
        self._stream = None
        self._settings = {}
        self._lock = threading.Lock()
        self._disconnected = threading.Event()
        self._running = False
        self._paused = False
        self._retry_at = 0.0
        self._last_draft = None
        self._latest_order = float("-inf")

    def _stream_settings(self):
        local_mt = config.ENABLE_TRANSLATION and config.TRANSLATION_API_TYPE == "hymt2"
        # The standard stream has one target per row. Let Yakutan resolve
        # smart and simultaneous targets with the text translation service.
        bundled_mt = local_mt and not (
            config.SECONDARY_TARGET_LANGUAGE or config.SMART_TARGET_PRIMARY_ENABLED
            or config.SMART_TARGET_SECONDARY_ENABLED
        )
        target = normalize_hymt_language(config.TARGET_LANGUAGE) or "ja"
        fallback = normalize_hymt_language(config.FALLBACK_LANGUAGE)
        two_way = bool(fallback and fallback != target)
        return {
            "source_language": self._source_language or "auto",
            "corpus_text": build_asr_context_text(self._corpus_text) or "",
            "translation": ("two_way" if two_way else "one_way") if bundled_mt else "none",
            "translation_enabled": bundled_mt,
            "machine_translation": bundled_mt,
            "translate_partials": bool(config.TRANSLATE_PARTIAL_RESULTS),
            "translation_target_lang": target,
            "target_lang_1": target,
            "target_lang_2": fallback or target,
            "vad": {
                "vad_mode": config.LOCAL_VAD_MODE if config.VAD_ENABLED else "disabled",
                "vad_threshold": config.LOCAL_VAD_THRESHOLD,
                "min_speech_duration": config.LOCAL_VAD_MIN_SPEECH_DURATION,
                "max_speech_duration": config.LOCAL_VAD_MAX_SPEECH_DURATION,
                "silence_duration": config.LOCAL_VAD_SILENCE_DURATION,
                "pre_speech_duration": config.VAD_PRE_SPEECH_DURATION,
            },
        }

    def _open(self):
        self._settings = self._stream_settings()
        status = probe_remote_server(self._url, timeout=self._timeout)
        needs_mt = config.ENABLE_TRANSLATION and config.TRANSLATION_API_TYPE == "hymt2"
        error = remote_readiness_error(status, translation_enabled=needs_mt)
        if error:
            raise RuntimeError(error)
        if needs_mt and not self._settings["machine_translation"] and not status.get("text_translation"):
            raise RuntimeError("远程服务不支持文本翻译。智能语言和双目标翻译需使用 Yakutan v2 服务端。")
        self._last_draft = None
        self._latest_order = float("-inf")
        self._disconnected.clear()
        stream = RemoteSubtitleStreamClient(
            self._url, init_config={**self._settings, "segmentation_mode": "sentence"},
            on_frame=self._on_frame, on_final=self._on_final,
            on_error=self._on_error, on_disconnect=lambda _exc: self._disconnected.set(),
            timeout=self._timeout,
        )
        stream.start()
        self._stream = stream

    def _close(self):
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.stop()

    def set_callback(self, callback):
        self._callback = callback

    def start(self):
        with self._lock:
            if self._running:
                return
            self._open()
            self._running = True
            self._paused = False
            self._callback.on_session_started()

    def pause(self):
        with self._lock:
            if self._running and not self._paused:
                self._paused = True
                # Standard v2 stop flushes the tail, including when VAD is disabled.
                self._close()

    def resume(self):
        with self._lock:
            if self._running and self._paused:
                self._open()
                self._paused = False

    def stop(self):
        with self._lock:
            if not self._running:
                return
            self._running = False
            self._close()
            self._callback.on_session_stopped()

    def send_audio_frame(self, data):
        if not data:
            return
        with self._lock:
            if not self._running or self._paused:
                return
            if self._disconnected.is_set():
                if time.monotonic() < self._retry_at:
                    return
                try:
                    self._close()
                    self._open()
                except Exception as exc:
                    self._disconnected.set()
                    self._retry_at = time.monotonic() + 2
                    self._on_error(exc)
                    return
            settings = self._stream_settings()
            if settings != self._settings:
                self._stream.update_config(settings)
                self._settings = settings
            self._stream.send(data)

    def _emit(self, row, final):
        text = str(row.get("source") or "").strip()
        if not text:
            return
        translated = str(row.get("translation") or "").strip() or None
        carried = bool(self._settings.get("machine_translation"))
        state = getattr(self._callback, "state", None)
        mark_speech = getattr(state, "mark_eligible_speech", None)
        if callable(mark_speech):
            mark_speech()
        self._callback.on_result(RecognitionEvent(
            text=text, is_final=final, raw=row, force_partial_translation=not final,
            source_language=row.get("source_language"),
            translation_target=row.get("target_language") if carried else None,
            translation=translated if carried else None,
            awaiting_remote_translation=bool(carried and not final and not translated),
        ))

    def _on_frame(self, frame):
        rows = frame.get("local_segments")
        if not isinstance(rows, list):
            return
        for row in rows:
            if not isinstance(row, dict) or row.get("is_final"):
                continue
            order = row.get("order") or 0
            if order < self._latest_order:
                continue
            draft = (row.get("id"), row.get("source"), row.get("translation"), row.get("target_language"))
            if draft != self._last_draft:
                self._latest_order = order
                self._last_draft = draft
                self._emit(row, False)

    def _on_final(self, row):
        order = row.get("order")
        if isinstance(order, (int, float)) and order >= self._latest_order:
            self._latest_order = order
            self._last_draft = None
        self._emit(row, True)

    def _on_error(self, error):
        self._callback.on_error(error if isinstance(error, Exception) else RuntimeError(str(error)))

    def get_last_request_id(self):
        return "remote-qwen3-asr-v2"

    def get_first_package_delay(self):
        return None

    def get_last_package_delay(self):
        return None
