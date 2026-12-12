"""Tests for recognition_handler — core callback logic."""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from recognition_handler import VRChatRecognitionCallback, _PartialDraft
from speech_recognizers.base_speech_recognizer import RecognitionEvent


class TestNormalizeLang:
    def test_english(self):
        result = VRChatRecognitionCallback._normalize_lang("en")
        assert result == "en"

    def test_chinese_simplified(self):
        result = VRChatRecognitionCallback._normalize_lang("zh-cn")
        assert result == "zh-hans"

    def test_chinese_traditional(self):
        result = VRChatRecognitionCallback._normalize_lang("zh-tw")
        assert result == "zh-hant"

    def test_japanese(self):
        result = VRChatRecognitionCallback._normalize_lang("ja")
        assert result == "ja"

    def test_none(self):
        result = VRChatRecognitionCallback._normalize_lang(None)
        assert result == "auto"


class TestShouldTranslate:
    @patch("recognition_handler.config")
    def test_same_language_no_translate(self, mock_config):
        mock_config.TARGET_LANGUAGE = "ja"
        result = VRChatRecognitionCallback._should_translate("ja", "ja")
        assert result is False

    @patch("recognition_handler.config")
    def test_different_language_translate(self, mock_config):
        mock_config.TARGET_LANGUAGE = "ja"
        result = VRChatRecognitionCallback._should_translate("en", "ja")
        assert result is True

    @patch("recognition_handler.config")
    def test_no_target_no_translate(self, mock_config):
        mock_config.TARGET_LANGUAGE = None
        result = VRChatRecognitionCallback._should_translate("en", None)
        assert result is False


class TestExtractStreamingSegment:
    def test_no_punctuation(self):
        result = VRChatRecognitionCallback._extract_streaming_segment("hello")
        assert result is None

    def test_punctuation_at_end_no_content_after(self):
        """Nothing after punctuation → no segment extracted."""
        result = VRChatRecognitionCallback._extract_streaming_segment("hello.")
        assert result is None

    def test_punctuation_in_middle(self):
        result = VRChatRecognitionCallback._extract_streaming_segment("hello, world")
        assert result == "hello,"

    def test_multiple_punctuation(self):
        """Finds last punctuation that has content after it."""
        result = VRChatRecognitionCallback._extract_streaming_segment("hello! world.")
        # last "." has nothing after → fallback to "!" which has " world"
        assert result == "hello!"

    def test_chinese_punctuation(self):
        result = VRChatRecognitionCallback._extract_streaming_segment("你好。世界")
        assert result == "你好。"

    def test_japanese_punctuation(self):
        result = VRChatRecognitionCallback._extract_streaming_segment("こんにちは。元気ですか")
        assert result == "こんにちは。"

    def test_empty_text(self):
        result = VRChatRecognitionCallback._extract_streaming_segment("")
        assert result is None

    def test_none_text(self):
        result = VRChatRecognitionCallback._extract_streaming_segment(None)
        assert result is None

    def test_text_with_only_punctuation(self):
        """Only punctuation: last char has no content after, but penultimate does."""
        result = VRChatRecognitionCallback._extract_streaming_segment("...")
        assert result == ".."

    def test_trailing_whitespace_no_content(self):
        """Whitespace after punctuation is stripped, so nothing remains."""
        result = VRChatRecognitionCallback._extract_streaming_segment("hello.   ")
        assert result is None


class TestShouldTriggerPartialTranslation:
    @patch("recognition_handler.config")
    def test_segment_long_enough(self, mock_config):
        mock_config.MIN_PARTIAL_TRANSLATION_CHARS = 2
        result = VRChatRecognitionCallback._should_trigger_partial_translation("hello")
        assert result is True

    @patch("recognition_handler.config")
    def test_segment_too_short(self, mock_config):
        mock_config.MIN_PARTIAL_TRANSLATION_CHARS = 5
        result = VRChatRecognitionCallback._should_trigger_partial_translation("hi")
        assert result is False

    @patch("recognition_handler.config")
    def test_strips_punctuation_before_counting(self, mock_config):
        mock_config.MIN_PARTIAL_TRANSLATION_CHARS = 2
        result = VRChatRecognitionCallback._should_trigger_partial_translation("a.")
        assert result is False

    @patch("recognition_handler.config")
    def test_none_segment(self, mock_config):
        mock_config.MIN_PARTIAL_TRANSLATION_CHARS = 2
        result = VRChatRecognitionCallback._should_trigger_partial_translation(None)
        assert result is False

    @patch("recognition_handler.config")
    def test_empty_segment(self, mock_config):
        mock_config.MIN_PARTIAL_TRANSLATION_CHARS = 2
        result = VRChatRecognitionCallback._should_trigger_partial_translation("")
        assert result is False


class TestForcedPartialTranslation:
    @patch("recognition_handler.config")
    def test_default_event_without_punctuation_does_not_trigger(self, mock_config):
        mock_config.ENABLE_TRANSLATION = True
        mock_config.TRANSLATE_PARTIAL_RESULTS = True
        mock_config.SHOW_PARTIAL_RESULTS = False
        mock_config.MIN_PARTIAL_TRANSLATION_CHARS = 2

        callback = VRChatRecognitionCallback(_make_mock_state())
        callback.loop = MagicMock()
        callback._schedule_partial_output_with_debounce = MagicMock()
        callback._schedule_partial_translation_with_debounce = MagicMock()

        callback.on_result(RecognitionEvent(text="hello", is_final=False, raw={}))

        callback._schedule_partial_translation_with_debounce.assert_not_called()

    @patch("recognition_handler.config")
    def test_forced_event_triggers_full_text_without_punctuation(self, mock_config):
        mock_config.ENABLE_TRANSLATION = True
        mock_config.TRANSLATE_PARTIAL_RESULTS = True
        mock_config.SHOW_PARTIAL_RESULTS = False
        mock_config.MIN_PARTIAL_TRANSLATION_CHARS = 2

        callback = VRChatRecognitionCallback(_make_mock_state())
        callback.loop = MagicMock()
        callback._schedule_partial_output_with_debounce = MagicMock()
        callback._schedule_partial_translation_with_debounce = MagicMock()

        callback.on_result(
            RecognitionEvent(
                text="a",
                is_final=False,
                raw={},
                force_partial_translation=True,
            )
        )

        assert callback.pending_partial_segment == "a"
        assert callback._schedule_partial_translation_with_debounce.call_args.args[0] == "a"


class TestHasErrorText:
    def test_has_error(self):
        assert VRChatRecognitionCallback._has_error_text("[ERROR] something") is True

    def test_no_error(self):
        assert VRChatRecognitionCallback._has_error_text("normal text") is False

    def test_none(self):
        assert VRChatRecognitionCallback._has_error_text(None) is False

    def test_empty(self):
        assert VRChatRecognitionCallback._has_error_text("") is False

    def test_error_in_middle(self):
        assert VRChatRecognitionCallback._has_error_text("prefix [ERROR] suffix") is True


class TestFilterErrorLinesForOsc:
    @patch("recognition_handler.config")
    def test_no_error_shows_display(self, mock_config):
        mock_config.OSC_SEND_ERROR_MESSAGES = False
        result = VRChatRecognitionCallback._filter_error_lines_for_osc(
            "hello [original]",
            primary_raw_text="translated text",
            primary_display_text="translated text",
        )
        assert result == "hello [original]"

    @patch("recognition_handler.config")
    def test_primary_error_removes_primary(self, mock_config):
        mock_config.OSC_SEND_ERROR_MESSAGES = False
        result = VRChatRecognitionCallback._filter_error_lines_for_osc(
            "ERR [original]",
            primary_raw_text="[ERROR] fail",
        )
        assert result is None

    @patch("recognition_handler.config")
    def test_osc_send_errors_override(self, mock_config):
        mock_config.OSC_SEND_ERROR_MESSAGES = True
        result = VRChatRecognitionCallback._filter_error_lines_for_osc(
            "[ERROR] fail",
            primary_raw_text="[ERROR] fail",
        )
        assert result == "[ERROR] fail"

    @patch("recognition_handler.config")
    def test_all_lines_error_returns_none(self, mock_config):
        mock_config.OSC_SEND_ERROR_MESSAGES = False
        result = VRChatRecognitionCallback._filter_error_lines_for_osc(
            "[ERROR] a\n[ERROR] b",
            primary_raw_text="[ERROR] a",
            primary_display_text="[ERROR] a",
            secondary_raw_text="[ERROR] b",
            secondary_display_text="[ERROR] b",
        )
        assert result is None

    @patch("recognition_handler.config")
    def test_default_display_text_none(self, mock_config):
        mock_config.OSC_SEND_ERROR_MESSAGES = False
        result = VRChatRecognitionCallback._filter_error_lines_for_osc(None)
        assert result is None


class TestVRChatRecognitionCallbackInit:
    def test_initial_state(self):
        state = MagicMock()
        callback = VRChatRecognitionCallback(state)
        assert callback.state is state
        assert not callback._partial_drafts
        assert callback.translating_partial is False
        assert callback._finalized_seq == 0
        assert callback._final_output_version == 0
        assert callback._last_osc_typing_ongoing is False

    def test_mute_finalization(self):
        state = MagicMock()
        callback = VRChatRecognitionCallback(state)
        assert callback._prefer_deepl_on_next_final is False
        callback.mark_mute_finalization_requested()
        assert callback._prefer_deepl_on_next_final is True
        callback.clear_mute_finalization_requested()
        assert callback._prefer_deepl_on_next_final is False


class TestSeqManagement:
    @pytest.fixture
    def cb(self):
        return VRChatRecognitionCallback(MagicMock())

    def test_next_async_result_seq_increments(self, cb):
        seq1 = cb._next_async_result_seq()
        seq2 = cb._next_async_result_seq()
        assert seq2 == seq1 + 1

    def test_session_generation(self, cb):
        gen1 = cb._get_session_generation()
        cb._translate_ordering_lock = MagicMock()  # reset
        with cb._translate_ordering_lock:
            cb._session_generation += 1
        gen2 = cb._get_session_generation()
        assert gen2 == gen1 + 1

    def test_is_latest_partial_request(self, cb):
        cb._latest_partial_request_id = 5
        cb._finalized_seq = 2
        cb._final_output_version = 1
        cb._session_generation = 0
        assert cb._is_latest_partial_request(5, 2, 1, 0) is True
        assert cb._is_latest_partial_request(4, 2, 1, 0) is False
        assert cb._is_latest_partial_request(5, 3, 1, 0) is False

    def test_adopt_async_result(self, cb):
        assert cb._try_adopt_async_result(1, 0) is True
        assert cb._try_adopt_async_result(0, 0) is False  # older seq
        assert cb._try_adopt_async_result(2, 0) is True
        assert cb._try_adopt_async_result(1, 0) is False  # already applied

    def test_adopt_async_result_wrong_generation(self, cb):
        cb._session_generation = 5
        assert cb._try_adopt_async_result(1, 3) is False

    def test_is_async_result_current(self, cb):
        cb._latest_applied_async_result_seq = 5
        cb._session_generation = 0
        assert cb._is_async_result_current(5, 0) is True
        assert cb._is_async_result_current(4, 0) is False

    def test_reset_partial_state(self, cb):
        cb._partial_drafts.append(_PartialDraft("Hello", "你好", "こんにちは", "zh", "ja"))
        cb._latest_partial_request_id = 42
        cb._prefer_deepl_on_next_final = True
        cb._reset_partial_translation_state()
        assert not cb._partial_drafts
        assert cb._latest_partial_request_id == 0
        assert cb._prefer_deepl_on_next_final is False

    def test_revision_reuses_only_the_longest_matching_translation(self, cb):
        cb._partial_drafts.extend([
            _PartialDraft("Hey,", "嗨", None, "zh", None),
            _PartialDraft("Hey, wait here,", "嗨，在这等", "ここで待って", "zh", "ja"),
            _PartialDraft("Hey, wait here, I can join.", "我可以来", "参加できる", "zh", "ja"),
        ])
        latest = "Hey. wait here, I can't join."
        assert cb._matching_draft(latest, "zh", "ja") == (
            "Hey, wait here,", "嗨，在这等", "ここで待って",
        )
        assert cb._matching_draft(latest, "fr", "ja") == ("Hey, wait here,", None, "ここで待って")
        assert cb._matching_draft("Don't wait here.", "zh", "ja") == (None, None, None)

    @patch("recognition_handler.config")
    def test_reverted_partial_invalidates_pending_translation(self, cfg, cb):
        cfg.ENABLE_TRANSLATION = cfg.TRANSLATE_PARTIAL_RESULTS = True
        cb.loop = MagicMock()
        cb._last_osc_typing_ongoing = True
        cb.last_partial_source_segment = "Wait here,"
        cb.pending_partial_segment = "Wait there,"
        cb._latest_partial_request_id = 2
        with patch.object(cb, "_schedule_partial_translation_with_debounce") as dispatch:
            cb.on_result(RecognitionEvent(text="Wait here, please", is_final=False))
        assert not cb._is_latest_partial_request(2, 0, 0, 0)
        assert cb.pending_partial_segment is None
        dispatch.assert_not_called()


class TestSessionLifecycle:
    def test_on_session_started(self):
        cb = VRChatRecognitionCallback(MagicMock())
        old_gen = cb._get_session_generation()
        cb.mark_mute_finalization_requested()
        cb._last_osc_typing_ongoing = True
        cb._partial_drafts.append(_PartialDraft("Hello", "你好", None, "zh", None))
        cb.on_session_started()
        assert cb._get_session_generation() > old_gen
        assert not cb._partial_drafts
        assert cb._last_osc_typing_ongoing is False

    def test_on_session_stopped_preserves_final_generation_and_invalidates_partial(self):
        cb = VRChatRecognitionCallback(MagicMock())
        old_gen = cb._get_session_generation()
        old_output_version = cb._final_output_version
        cb._latest_partial_request_id = 7
        cb._finalized_seq = 3
        cb._last_osc_typing_ongoing = True

        assert cb._is_latest_partial_request(
            7, 3, old_output_version, old_gen,
        ) is True

        cb.on_session_stopped()

        assert cb._get_session_generation() == old_gen
        assert cb._final_output_version == old_output_version + 1
        assert cb._is_latest_partial_request(
            7, 3, old_output_version, old_gen,
        ) is False
        assert cb._last_osc_typing_ongoing is False

    def test_on_error_logs(self):
        cb = VRChatRecognitionCallback(MagicMock())
        # Should not raise
        cb.on_error(RuntimeError("test error"))


# ═══════════════════════════════════════════════════════════════════════
# Decoupling Tests — ASR ↔ Translation non-blocking guarantees
# ═══════════════════════════════════════════════════════════════════════


def _make_mock_state(executor=None, loop=None):
    """Create a minimal mock state with required attributes for testing."""
    state = MagicMock()
    state.executor = executor or ThreadPoolExecutor(max_workers=4)
    state.audio_executor = ThreadPoolExecutor(max_workers=1)
    state.asr_send_executor = ThreadPoolExecutor(
        max_workers=1,
        thread_name_prefix="test-asr-send",
    )
    state.audio_send_generation = 1
    state.ensure_asr_send_executor = MagicMock()
    state.translator = MagicMock()
    state.secondary_translator = None
    state.deepl_fallback_translator = None
    state.secondary_deepl_fallback_translator = None
    state.backwards_translator = MagicMock()
    state.language_detector = MagicMock()
    state.language_detector.detect.return_value = {"language": "zh-cn"}
    state.subtitles_state = {"original": "", "translated": "", "reverse_translated": "", "ongoing": False}
    state.current_asr_backend = "qwen"
    state.main_loop = loop
    return state


def test_bilingual_sentence_order_in_chatbox(monkeypatch):
    import config
    from osc_manager import osc_manager

    for name, value in {
        "ENABLE_TRANSLATION": True, "TARGET_LANGUAGE": "ja", "SECONDARY_TARGET_LANGUAGE": None,
        "SMART_TARGET_PRIMARY_ENABLED": False, "SMART_TARGET_SECONDARY_ENABLED": False,
        "SHOW_ORIGINAL_AND_LANG_TAG": True, "ENABLE_REVERSE_TRANSLATION": False,
    }.items():
        monkeypatch.setattr(config, name, value)

    async def exercise():
        loop = asyncio.get_running_loop()
        state = _make_mock_state(loop=loop)
        callback = VRChatRecognitionCallback(state)
        callback.loop = loop
        done = asyncio.Event()
        messages = []

        def capture(text, ongoing):
            messages.append(text)
            if len(messages) == 2:
                loop.call_soon_threadsafe(done.set)

        osc_manager.clear_history()
        try:
            with patch.object(osc_manager, "send_text_sync", side_effect=capture), \
                 patch("recognition_handler.translate_with_backend", side_effect=["こんにちは。", "またね！"]):
                callback.on_result(RecognitionEvent(text="你好。明天见！", is_final=True, source_language="zh"))
                await asyncio.wait_for(done.wait(), timeout=2)
            lines = messages[-1].splitlines()
            assert len(lines) == 4
            assert all(not line.startswith(">>> ") for line in lines)
            assert lines[0].endswith("こんにちは。") and lines[1] == "你好。"
            assert lines[2].endswith("またね！") and lines[3] == "明天见！"
            assert state.update_subtitles.call_args_list[-1].args == (
                "你好。明天见！", "こんにちは。またね！", False, "",
            )
        finally:
            osc_manager.clear_history()
            state.executor.shutdown(wait=True)

    asyncio.run(exercise())


def test_split_sentences_merge_per_language_with_reverse_and_english(monkeypatch):
    import config
    from osc_manager import osc_manager

    for name, value in {
        "ENABLE_TRANSLATION": True, "TARGET_LANGUAGE": "zh-CN", "SECONDARY_TARGET_LANGUAGE": None,
        "SMART_TARGET_PRIMARY_ENABLED": False, "SMART_TARGET_SECONDARY_ENABLED": False,
        "SHOW_ORIGINAL_AND_LANG_TAG": True, "ENABLE_REVERSE_TRANSLATION": True,
    }.items():
        monkeypatch.setattr(config, name, value)

    async def exercise():
        loop = asyncio.get_running_loop()
        state = _make_mock_state(loop=loop)
        state.backwards_translator = MagicMock()
        callback = VRChatRecognitionCallback(state)
        callback.loop = loop
        done = asyncio.Event()
        subtitles_history = []

        def record_subtitles(orig, trans, ongoing, rev=""):
            state.subtitles_state.update({
                "original": orig, "translated": trans,
                "ongoing": ongoing, "reverse_translated": rev,
            })
            subtitles_history.append((orig, trans, ongoing, rev))
            if rev == "Hello world. See you!":
                done.set()

        state.update_subtitles.side_effect = record_subtitles
        osc_manager.clear_history()
        try:
            with patch.object(osc_manager, "send_text_sync"), \
                 patch("recognition_handler.translate_with_backend", side_effect=["你好世界。", "再见！"]), \
                 patch("recognition_handler.reverse_translation", side_effect=["Hello world.", "See you!"]):
                callback.on_result(RecognitionEvent(text="Hello world. See you!", is_final=True, source_language="en"))
                await asyncio.wait_for(done.wait(), timeout=2)
            assert subtitles_history[-1] == (
                "Hello world. See you!", "你好世界。再见！", False, "Hello world. See you!",
            )
        finally:
            osc_manager.clear_history()
            state.executor.shutdown(wait=True)

    asyncio.run(exercise())


def test_remote_final_uses_server_translation_without_second_request(monkeypatch):
    import config

    for name, value in {
        "ENABLE_TRANSLATION": True, "TARGET_LANGUAGE": "zh-CN", "SECONDARY_TARGET_LANGUAGE": None,
        "SMART_TARGET_PRIMARY_ENABLED": False, "SMART_TARGET_SECONDARY_ENABLED": False,
        "TRANSLATION_API_TYPE": "hymt2", "ENABLE_REVERSE_TRANSLATION": False,
    }.items():
        monkeypatch.setattr(config, name, value)

    async def exercise():
        loop = asyncio.get_running_loop()
        state = _make_mock_state(loop=loop)
        callback = VRChatRecognitionCallback(state)
        callback.loop = loop
        done = asyncio.Event()
        with patch("recognition_handler.osc_manager.send_text", new=AsyncMock(side_effect=lambda *_a, **_kw: done.set())):
            callback.on_result(RecognitionEvent(text="Hello", is_final=True, source_language="en",
                                                translation_target="zh", translation="你好"))
            await asyncio.wait_for(done.wait(), timeout=2)
        state.translator.translate.assert_not_called()
        state.translator.append_history_entry.assert_called_once_with("Hello", "你好", "zh-CN")
        assert "你好" in state.update_subtitles.call_args.args[1]

    asyncio.run(exercise())


class TestASRNotBlockedByTranslation:
    """Verify that ASR callbacks return immediately, even when translation is slow."""

    @patch("recognition_handler.config")
    def test_on_result_returns_immediately_for_final_with_slow_translation(self, mock_config):
        """ASR callback must not block while translation runs in background."""
        mock_config.ENABLE_TRANSLATION = True
        mock_config.TRANSLATE_PARTIAL_RESULTS = False
        mock_config.TARGET_LANGUAGE = "ja"
        mock_config.SOURCE_LANGUAGE = "auto"
        mock_config.SECONDARY_TARGET_LANGUAGE = None
        mock_config.CONTEXT_PREFIX = ""
        mock_config.ENABLE_REVERSE_TRANSLATION = False
        mock_config.SHOW_ORIGINAL_AND_LANG_TAG = True
        mock_config.SMART_TARGET_PRIMARY_ENABLED = False
        mock_config.SMART_TARGET_SECONDARY_ENABLED = False
        mock_config.TRANSLATION_API_TYPE = "deepl"
        mock_config.get_effective_osc_text_max_length.return_value = None

        executor = ThreadPoolExecutor(max_workers=2)
        state = _make_mock_state(executor=executor)

        translate_call_count = 0

        def slow_translate(*args, **kwargs):
            nonlocal translate_call_count
            translate_call_count += 1
            time.sleep(2.0)
            return "翻訳結果"

        state.translator.translate = MagicMock(side_effect=slow_translate)

        callback = VRChatRecognitionCallback(state)
        callback.loop = None

        event = RecognitionEvent(text="こんにちは世界", is_final=True, raw={})

        start = time.monotonic()
        callback.on_result(event)
        elapsed = time.monotonic() - start

        assert elapsed < 0.5, (
            f"on_result took {elapsed:.2f}s — should be < 0.5s "
            "(ASR callback must not block on translation)"
        )

        time.sleep(2.5)
        assert translate_call_count >= 1, "Translation was never called"

        executor.shutdown(wait=True)

    @patch("recognition_handler.config")
    def test_new_asr_events_processed_while_translation_running(self, mock_config):
        """Verify that new ASR events can be processed during slow translation."""
        mock_config.ENABLE_TRANSLATION = True
        mock_config.TRANSLATE_PARTIAL_RESULTS = False
        mock_config.TARGET_LANGUAGE = "ja"
        mock_config.SOURCE_LANGUAGE = "auto"
        mock_config.SECONDARY_TARGET_LANGUAGE = None
        mock_config.CONTEXT_PREFIX = ""
        mock_config.ENABLE_REVERSE_TRANSLATION = False
        mock_config.SHOW_ORIGINAL_AND_LANG_TAG = True
        mock_config.SMART_TARGET_PRIMARY_ENABLED = False
        mock_config.SMART_TARGET_SECONDARY_ENABLED = False
        mock_config.TRANSLATION_API_TYPE = "deepl"
        mock_config.get_effective_osc_text_max_length.return_value = None

        executor = ThreadPoolExecutor(max_workers=2)
        state = _make_mock_state(executor=executor)

        translate_started = threading.Event()
        translate_block = threading.Event()

        def slow_translate(*args, **kwargs):
            translate_started.set()
            translate_block.wait()
            return "翻訳結果"

        state.translator.translate = MagicMock(side_effect=slow_translate)

        callback = VRChatRecognitionCallback(state)
        callback.loop = None

        event1 = RecognitionEvent(text="最初の文章", is_final=True, raw={})
        callback.on_result(event1)

        assert translate_started.wait(timeout=3), "Translation did not start"

        start = time.monotonic()
        event2 = RecognitionEvent(text="二番目の文章", is_final=True, raw={})
        callback.on_result(event2)
        elapsed = time.monotonic() - start

        assert elapsed < 0.5, (
            f"Second on_result took {elapsed:.2f}s — should not block "
            "while previous translation is running"
        )

        translate_block.set()
        executor.shutdown(wait=True)

    @patch("recognition_handler.config")
    def test_partial_result_not_blocked_by_translation(self, mock_config):
        """Partial (ongoing) results should always be fast — no translation on ASR thread."""
        mock_config.ENABLE_TRANSLATION = True
        mock_config.TRANSLATE_PARTIAL_RESULTS = True
        mock_config.TARGET_LANGUAGE = "ja"
        mock_config.SOURCE_LANGUAGE = "auto"
        mock_config.SHOW_ORIGINAL_AND_LANG_TAG = True
        mock_config.SHOW_PARTIAL_RESULTS = True
        mock_config.MIN_PARTIAL_TRANSLATION_CHARS = 2
        mock_config.SMART_TARGET_PRIMARY_ENABLED = False
        mock_config.SMART_TARGET_SECONDARY_ENABLED = False
        mock_config.SECONDARY_TARGET_LANGUAGE = None
        mock_config.get_effective_osc_text_max_length.return_value = None

        state = _make_mock_state()
        callback = VRChatRecognitionCallback(state)
        callback.loop = None

        event = RecognitionEvent(text="こんにちは。これ", is_final=False, raw={})

        start = time.monotonic()
        callback.on_result(event)
        elapsed = time.monotonic() - start

        assert elapsed < 0.1, (
            f"Partial on_result took {elapsed:.3f}s — partial results must be instant"
        )

        state.executor.shutdown(wait=True)

    @patch("recognition_handler.osc_manager.send_text", new_callable=AsyncMock)
    @patch("recognition_handler.config")
    def test_final_translation_survives_session_stop(
        self, mock_config, mock_send_text,
    ):
        """A final accepted before stop must still apply after its LLM response."""
        mock_config.SOURCE_LANGUAGE = "auto"
        mock_config.CONTEXT_PREFIX = ""
        mock_config.ENABLE_REVERSE_TRANSLATION = False
        mock_config.SHOW_ORIGINAL_AND_LANG_TAG = True
        mock_config.get_effective_osc_text_max_length.return_value = None

        executor = ThreadPoolExecutor(max_workers=1)
        state = _make_mock_state(executor=executor)
        state.update_subtitles = MagicMock()
        state.translator.append_history_entry = MagicMock()
        callback = VRChatRecognitionCallback(state)

        translation_started = threading.Event()
        translation_release = threading.Event()

        def delayed_translation(*args, **kwargs):
            translation_started.set()
            assert translation_release.wait(timeout=2)
            return "The final translation"

        async def scenario():
            generation = callback._get_session_generation()
            with patch(
                "recognition_handler.translate_with_backend",
                side_effect=delayed_translation,
            ):
                task = asyncio.create_task(
                    callback._translate_final_task(
                        text="最终句",
                        source_lang="zh-cn",
                        normalized_source="zh-hans",
                        actual_target="en",
                        actual_secondary_target=None,
                        primary_should_translate=True,
                        secondary_should_translate=False,
                        use_secondary_output=False,
                        use_deepl_final=False,
                        previous_translation=None,
                        previous_translation_secondary=None,
                        previous_source_segment=None,
                        request_id=1,
                        async_result_seq=1,
                        session_generation=generation,
                    )
                )
                for _ in range(100):
                    if translation_started.is_set():
                        break
                    await asyncio.sleep(0.01)
                assert translation_started.is_set()

                callback.on_session_stopped()
                assert callback._get_session_generation() == generation
                translation_release.set()
                await asyncio.wait_for(task, timeout=2)

        try:
            asyncio.run(scenario())
        finally:
            translation_release.set()
            executor.shutdown(wait=True)

        state.translator.append_history_entry.assert_called_once_with(
            "最终句", "The final translation", "en",
        )
        assert any(
            call.args[0] == "最终句"
            and call.args[1] == "The final translation"
            and call.args[2] is False
            for call in state.update_subtitles.call_args_list
        )
        mock_send_text.assert_awaited_once()

    @patch("recognition_handler.asyncio.run_coroutine_threadsafe")
    @patch("recognition_handler.osc_manager")
    @patch("recognition_handler.config")
    def test_typing_status_sent_only_on_ongoing_rising_edge(
        self, mock_config, mock_osc_manager, mock_run_coroutine_threadsafe,
    ):
        mock_config.ENABLE_TRANSLATION = False
        mock_config.SHOW_PARTIAL_RESULTS = False
        mock_config.ENABLE_REVERSE_TRANSLATION = False

        typing_coro = object()
        send_coro = object()
        mock_osc_manager.set_typing.return_value = typing_coro
        mock_osc_manager.send_text.return_value = send_coro

        state = _make_mock_state()
        state.update_subtitles = MagicMock()
        callback = VRChatRecognitionCallback(state)
        callback.loop = MagicMock()

        callback.on_result(RecognitionEvent(text="partial one", is_final=False, raw={}))
        callback.on_result(RecognitionEvent(text="partial two", is_final=False, raw={}))
        callback.on_result(RecognitionEvent(text="final", is_final=True, raw={}))
        callback.on_result(RecognitionEvent(text="partial three", is_final=False, raw={}))

        assert [call.args for call in mock_osc_manager.set_typing.call_args_list] == [
            (True,),
            (True,),
        ]
        assert mock_run_coroutine_threadsafe.call_args_list[0].args == (
            typing_coro,
            callback.loop,
        )
        assert mock_run_coroutine_threadsafe.call_args_list[-1].args == (
            typing_coro,
            callback.loop,
        )


class TestPartialOutputDebounce:
    """中间结果（终端打印 + OSC 发送）消抖：新更新重置计时，窗口内静默才输出。"""

    def _make_callback(self, mock_config):
        mock_config.ENABLE_TRANSLATION = False
        mock_config.SHOW_PARTIAL_RESULTS = True
        mock_config.ENABLE_REVERSE_TRANSLATION = False
        mock_config.PARTIAL_DEBOUNCE_MS = 30
        state = _make_mock_state()
        state.update_subtitles = MagicMock()
        callback = VRChatRecognitionCallback(state)
        loop = asyncio.new_event_loop()
        callback.loop = loop
        return callback, loop

    def _run_loop(self, loop):
        thread = threading.Thread(target=loop.run_forever, daemon=True)
        thread.start()
        return thread

    def _stop_loop(self, loop, thread):
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2)

    def test_rapid_partials_coalesce_to_latest(self):
        """连续快速中间结果只输出最后一次（打印 + OSC 各一次）。"""
        with patch("recognition_handler.config") as mock_config, \
             patch("recognition_handler.osc_manager") as mock_osc:
            mock_osc.send_text = AsyncMock()
            callback, loop = self._make_callback(mock_config)
            thread = self._run_loop(loop)
            try:
                for chunk in ["你", "你好", "你好世", "你好世界"]:
                    callback.on_result(
                        RecognitionEvent(text=chunk, is_final=False, raw={})
                    )
                time.sleep(0.2)
                # 消抖窗口过后，只应发送一次，且为最新的文本
                mock_osc.send_text.assert_awaited_once()
                args, kwargs = mock_osc.send_text.await_args
                assert args[0] == "你好世界"
                assert kwargs.get("ongoing", args[1] if len(args) > 1 else None) is True
            finally:
                self._stop_loop(loop, thread)
                loop.close()

    def test_single_partial_emitted_after_window(self):
        """单个中间结果在消抖窗口后正常输出。"""
        with patch("recognition_handler.config") as mock_config, \
             patch("recognition_handler.osc_manager") as mock_osc:
            mock_osc.send_text = AsyncMock()
            callback, loop = self._make_callback(mock_config)
            thread = self._run_loop(loop)
            try:
                # 窗口内不应发送
                callback.on_result(
                    RecognitionEvent(text="你好世界", is_final=False, raw={})
                )
                assert mock_osc.send_text.await_count == 0
                time.sleep(0.2)
                mock_osc.send_text.assert_awaited_once()
            finally:
                self._stop_loop(loop, thread)
                loop.close()

    def test_final_cancels_pending_partial_output(self):
        """终句到达后，未触发的中间结果消抖被取消，不再输出。"""
        with patch("recognition_handler.config") as mock_config, \
             patch("recognition_handler.osc_manager") as mock_osc:
            mock_osc.send_text = AsyncMock()
            callback, loop = self._make_callback(mock_config)
            thread = self._run_loop(loop)
            try:
                callback.on_result(
                    RecognitionEvent(text="中间句", is_final=False, raw={})
                )
                callback.on_result(
                    RecognitionEvent(text="最终句。", is_final=True, raw={})
                )
                time.sleep(0.2)
                # 中间结果不应被发送；只有终句被发送
                sent_texts = [
                    c.args[0] for c in mock_osc.send_text.await_args_list
                ]
                assert "中间句" not in sent_texts
                assert "最终句。" in sent_texts
            finally:
                self._stop_loop(loop, thread)
                loop.close()


class TestExecutorDispatchPath:
    """Verify that the executor fallback path correctly translates and applies results."""

    @patch("recognition_handler.config")
    def test_dispatch_final_translation_to_executor_returns_immediately(self, mock_config):
        """_dispatch_final_translation_to_executor must return without waiting."""
        mock_config.ENABLE_REVERSE_TRANSLATION = False
        mock_config.SOURCE_LANGUAGE = "auto"
        mock_config.CONTEXT_PREFIX = ""
        mock_config.TRANSLATION_API_TYPE = "deepl"

        executor = ThreadPoolExecutor(max_workers=1)
        state = _make_mock_state(executor=executor)

        def slow_translate(*args, **kwargs):
            time.sleep(1.0)
            return "翻訳"

        with patch("recognition_handler.translate_with_backend", side_effect=slow_translate):
            callback = VRChatRecognitionCallback(state)
            callback.loop = MagicMock()

            start = time.monotonic()
            callback._dispatch_final_translation_to_executor(
                text="テスト",
                source_lang="ja",
                normalized_source="ja",
                actual_target="en",
                actual_secondary_target=None,
                primary_should_translate=True,
                secondary_should_translate=False,
                use_secondary_output=False,
                use_deepl_final=False,
                previous_translation=None,
                previous_translation_secondary=None,
                previous_source_segment=None,
                async_result_seq=1,
                session_generation=callback._get_session_generation(),
            )
            elapsed = time.monotonic() - start

            assert elapsed < 0.2, (
                f"_dispatch_final_translation_to_executor took {elapsed:.2f}s "
                "— must return immediately"
            )

        executor.shutdown(wait=True)

    @patch("recognition_handler.config")
    def test_executor_dispatch_posts_results_to_event_loop(self, mock_config):
        """Translation results from executor must be posted to event loop."""
        mock_config.ENABLE_REVERSE_TRANSLATION = False
        mock_config.SOURCE_LANGUAGE = "auto"
        mock_config.CONTEXT_PREFIX = ""
        mock_config.TRANSLATION_API_TYPE = "deepl"

        executor = ThreadPoolExecutor(max_workers=1)
        state = _make_mock_state(executor=executor)
        state.translator.append_history_entry = MagicMock()

        loop = MagicMock()
        callback = VRChatRecognitionCallback(state)
        callback.loop = loop
        callback._try_adopt_async_result = MagicMock(return_value=True)
        callback._is_async_result_current = MagicMock(return_value=True)

        with patch("recognition_handler.translate_with_backend", return_value="hello"):
            callback._dispatch_final_translation_to_executor(
                text="世界",
                source_lang="zh-cn",
                normalized_source="zh-hans",
                actual_target="en",
                actual_secondary_target=None,
                primary_should_translate=True,
                secondary_should_translate=False,
                use_secondary_output=False,
                use_deepl_final=False,
                previous_translation=None,
                previous_translation_secondary=None,
                previous_source_segment=None,
                async_result_seq=1,
                session_generation=callback._get_session_generation(),
            )

        executor.shutdown(wait=True)

        assert loop.call_soon_threadsafe.called, (
            "Results must be posted to event loop via call_soon_threadsafe"
        )

    @patch("recognition_handler.config")
    def test_executor_dispatch_records_history(self, mock_config):
        """Translation history must be recorded after executor translation."""
        mock_config.ENABLE_REVERSE_TRANSLATION = False
        mock_config.SOURCE_LANGUAGE = "auto"
        mock_config.CONTEXT_PREFIX = ""
        mock_config.TRANSLATION_API_TYPE = "deepl"

        executor = ThreadPoolExecutor(max_workers=1)
        state = _make_mock_state(executor=executor)
        state.translator.append_history_entry = MagicMock()

        callback = VRChatRecognitionCallback(state)
        callback.loop = MagicMock()  # Prevent event loop posting from failing

        with patch("recognition_handler.translate_with_backend", return_value="hello world"):
            callback._dispatch_final_translation_to_executor(
                text="世界你好",
                source_lang="zh-cn",
                normalized_source="zh-hans",
                actual_target="en",
                actual_secondary_target=None,
                primary_should_translate=True,
                secondary_should_translate=False,
                use_secondary_output=False,
                use_deepl_final=False,
                previous_translation=None,
                previous_translation_secondary=None,
                previous_source_segment=None,
                async_result_seq=1,
                session_generation=callback._get_session_generation(),
            )

        executor.shutdown(wait=True)

        state.translator.append_history_entry.assert_called_once_with(
            "世界你好", "hello world", "en",
        )

    @patch("recognition_handler.config")
    def test_executor_dispatch_discards_stale_session_results(self, mock_config):
        """Results from an old session must be discarded."""
        mock_config.ENABLE_REVERSE_TRANSLATION = False
        mock_config.SOURCE_LANGUAGE = "auto"
        mock_config.CONTEXT_PREFIX = ""
        mock_config.TRANSLATION_API_TYPE = "deepl"

        executor = ThreadPoolExecutor(max_workers=1)
        state = _make_mock_state(executor=executor)
        state.translator.append_history_entry = MagicMock()

        callback = VRChatRecognitionCallback(state)
        callback.loop = MagicMock()

        old_gen = callback._get_session_generation()
        callback.on_session_started()
        new_gen = callback._get_session_generation()
        assert new_gen > old_gen

        with patch("recognition_handler.translate_with_backend", return_value="stale result"):
            callback._dispatch_final_translation_to_executor(
                text="古いメッセージ",
                source_lang="ja",
                normalized_source="ja",
                actual_target="en",
                actual_secondary_target=None,
                primary_should_translate=True,
                secondary_should_translate=False,
                use_secondary_output=False,
                use_deepl_final=False,
                previous_translation=None,
                previous_translation_secondary=None,
                previous_source_segment=None,
                async_result_seq=1,
                session_generation=old_gen,
            )

        executor.shutdown(wait=True)

        state.translator.append_history_entry.assert_not_called()


class TestAudioExecutorSeparation:
    """Verify audio capture and ASR sending do not block each other."""

    @patch("recognition_handler.config")
    def test_audio_frame_send_uses_asr_send_executor(self, mock_config):
        """send_audio_frame must use the ASR sender executor."""
        import audio_capture

        state = _make_mock_state()
        state.executor = ThreadPoolExecutor(max_workers=8)
        state.audio_executor = ThreadPoolExecutor(max_workers=1)
        state.asr_send_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="test-asr-send",
        )
        state.ensure_asr_send_executor = MagicMock()

        recognizer = MagicMock()
        send_thread_names = []

        def _record_thread(_data):
            send_thread_names.append(threading.current_thread().name)

        recognizer.send_audio_frame.side_effect = _record_thread

        async def _test():
            await audio_capture.send_audio_frame_async(state, recognizer, b"\x00" * 1024)

        asyncio.run(_test())

        recognizer.send_audio_frame.assert_called_once()
        assert send_thread_names[0].startswith("test-asr-send")

        state.executor.shutdown(wait=True)
        state.audio_executor.shutdown(wait=True)
        state.asr_send_executor.shutdown(wait=True)

    @patch("recognition_handler.config")
    def test_audio_capture_keeps_reading_while_send_blocks(self, mock_config):
        """A slow WebSocket send must not stop the mic read loop."""
        import audio_capture

        state = _make_mock_state()
        state.stop_event = asyncio.Event()
        state.recognition_active = True
        state.audio_send_generation = 1

        send_block = threading.Event()
        send_started = threading.Event()
        read_count = 0

        async def fake_read_audio_data(_state):
            nonlocal read_count
            read_count += 1
            if read_count >= 3:
                state.stop_event.set()
            return b"\x01" * 3200

        recognizer = MagicMock()

        def slow_send(_data):
            send_started.set()
            send_block.wait(timeout=2.0)

        recognizer.send_audio_frame.side_effect = slow_send

        async def _test():
            with patch("audio_capture.read_audio_data", side_effect=fake_read_audio_data):
                await asyncio.wait_for(
                    audio_capture.audio_capture_task(state, recognizer),
                    timeout=1.0,
                )

        try:
            asyncio.run(_test())
        finally:
            send_block.set()
            state.executor.shutdown(wait=True)
            state.audio_executor.shutdown(wait=True)
            state.asr_send_executor.shutdown(wait=True)

        assert send_started.wait(timeout=1.0)
        assert read_count >= 3
