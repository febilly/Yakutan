"""
识别回调处理模块 - 负责语音识别事件的处理和翻译协调
"""
import asyncio
from dataclasses import replace
import logging
import threading
import time
from collections import deque
from typing import NamedTuple, Optional
from urllib.parse import urlparse

import config
from error_reporting import asr_backend_key, classify_error, record_error
from osc_manager import osc_manager
from shared.hymt_languages import normalize_hymt_language
from speech_recognizers.base_speech_recognizer import (
    RecognitionEvent,
    SpeechRecognitionCallback,
)
from text_processor import (
    normalize_optional_language_code,
    normalize_lang_code,
    language_code_for_osc_tag,
    resolve_output_target_language,
    get_display_text,
    get_display_translation_text,
    build_streaming_output_line,
    build_dual_output_display,
)
from streaming_translation import (
    add_translation_error_listener,
    config_from_module,
    ensure_secondary_translator,
    is_streaming_deepl_hybrid_mode,
    reverse_translation,
    translate_with_backend,
)
from streaming_translation.api.openrouter import draft_source_tokens
from vrcx_context_bridge import build_translation_context_prefix

logger = logging.getLogger(__name__)

PAUSE_RESUME_BACKENDS = {'qwen', 'soniox', 'doubao_file', 'local'}


def _translation_context_prefix() -> str:
    return build_translation_context_prefix(getattr(config, 'CONTEXT_PREFIX', ''))


# ── 识别链路错误上报（P3-20）──────────────────────────────────────────
# 鉴权失败/配额耗尽等致命错误此前只写日志，UI 与 /api/status 消费方完全
# 无感知（"识别看似正常"）。错误统一记录到 AppState 的动态属性上，
# ui/app.py 的 /api/status 只读读取。AppState 未启用 __slots__，
# 动态挂载无需修改 app_state.py；main.py 的静音回调（P2-9）与 IPC
# 启动任务（P3-26）复用同一入口。

def report_recognition_error(state, error: BaseException, source: str) -> None:
    """将识别链路错误记录到 *state*（供 /api/status 只读展示）。

    写入三个动态属性：``last_recognition_error``（"异常类型: 消息"）、
    ``last_recognition_error_source``（错误来源）、
    ``last_recognition_error_at_ms``（毫秒 Unix 时间戳）。
    上报自身绝不抛异常，避免污染调用方线程。
    同时写入 error_reporting，服务停掉后网页端也能看到最后一次错误。
    """
    try:
        backend = getattr(state, 'current_asr_backend', None) if state is not None else None
        record_error(source, error, key=asr_backend_key(backend))
    except Exception:
        logger.debug('记录识别错误到错误汇总失败', exc_info=True)
    if state is None:
        return
    try:
        state.last_recognition_error = f'{type(error).__name__}: {error}'
        state.last_recognition_error_source = str(source)
        state.last_recognition_error_at_ms = time.time() * 1000.0
    except Exception:
        logger.debug('记录识别错误到状态接口失败', exc_info=True)


# ── 翻译错误上报 ──────────────────────────────────────────────────────
# 翻译 API 出错只返回 "[ERROR] ..." 字符串，各调用点会悄悄丢掉它，用户只能在
# 终端里看到。这里统一挂到 ContextAwareTranslator 的错误监听上，标明是哪个
# 翻译服务、哪个 API Key，报到网页端。

# 翻译 API 类名 -> (显示名, 用到的 API Key)
_TRANSLATION_API_INFO = {
    'DeepLAPI': ('DeepL', 'deepl'),
    'OpenRouterAPI': ('LLM', 'llm'),
    'OpenRouterStreamingAPI': ('LLM', 'llm'),
    'QwenMTAPI': ('Qwen-MT', 'dashscope'),
    'HyMT2API': ('Hy-MT2', None),
    'GoogleWebAPI': ('Google', None),
    'GoogleDictionaryAPI': ('Google 词典', None),
}

_GOOGLE_DICTIONARY_QUOTA_PATTERNS = (
    'http 429',
    'status 429',
    'error code: 429',
    'resource_exhausted',
    'quota exceeded',
    'quota metric',
    'rate limit',
    'ratelimitexceeded',
    'dailylimitexceeded',
    'http 403',
)

_KEY_ONLY_ERROR_HINTS = frozenset({'invalidApiKey', 'accountUnavailable'})


def _llm_endpoint_host(api) -> Optional[str]:
    client_mgr = getattr(api, '_client_mgr', None)
    base_url = getattr(client_mgr, 'base_url', None) or getattr(config, 'LLM_BASE_URL', '')
    host = urlparse(str(base_url or '')).hostname
    return host or None


def _is_google_dictionary_quota_error(detail: str) -> bool:
    lowered = str(detail or '').lower()
    return any(pattern in lowered for pattern in _GOOGLE_DICTIONARY_QUOTA_PATTERNS)


def _report_translation_error(translator, error_text: str) -> None:
    api = getattr(translator, 'translation_api', None)
    api_cls_name = type(api).__name__
    api_label, key = _TRANSLATION_API_INFO.get(
        api_cls_name,
        (getattr(translator, 'api_name', None) or api_cls_name, None),
    )
    key_detail = _llm_endpoint_host(api) if key == 'llm' else None
    if key_detail:
        api_label = f'{api_label} ({key_detail})'
    detail = str(error_text or '')
    if detail.startswith('[ERROR]'):
        detail = detail[len('[ERROR]'):].strip()

    is_reverse = bool(getattr(translator, 'is_reverse', False))
    prefix = '反向翻译失败' if is_reverse else '翻译失败'
    message = f'{prefix}（{api_label}）: {detail or "未知错误"}'

    hint = None
    if api_cls_name == 'GoogleDictionaryAPI' and _is_google_dictionary_quota_error(detail):
        hint = 'googleDictionaryQuota'
    elif key is None:
        # 无需用户 API Key 的内置/本地翻译后端绝不归类为 API Key 无效或账户欠费
        auto_hint = classify_error(message)
        hint = '' if auto_hint in _KEY_ONLY_ERROR_HINTS else auto_hint

    record_error(
        'translation',
        message,
        hint=hint,
        key=key,
        key_detail=key_detail,
    )


add_translation_error_listener(_report_translation_error)


# ── 次翻译器重建的 state 级锁（P2-14）────────────────────────────────
# on_result（终句路径，WS 回调线程）与 _translate_partial_task（中间结果
# 路径，事件循环）可能并发调用 ensure_secondary_translator：两线程同时
# release_local_engines + 覆盖 state.secondary_*，共享 Hy-MT2 本地引擎的
# 引用计数可能失衡（提前卸载或泄漏）。锁以 state 动态属性挂载，识别回调
# 与 main.reinitialize_translator_compat（配置热更新路径）共用同一实例。

_secondary_translator_lock_init = threading.Lock()


def get_secondary_translator_lock(state) -> threading.Lock:
    """获取（必要时惰性创建）挂在 *state* 上的次翻译器重建锁。"""
    lock = getattr(state, '_secondary_translator_lock', None)
    if lock is None:
        with _secondary_translator_lock_init:
            lock = getattr(state, '_secondary_translator_lock', None)
            if lock is None:
                lock = threading.Lock()
                state._secondary_translator_lock = lock
    return lock


def is_doubao_file_backend(backend: str) -> bool:
    return backend == 'doubao_file'


def is_effective_mic_control_enabled(backend: str) -> bool:
    return config.ENABLE_MIC_CONTROL or is_doubao_file_backend(backend)


def should_output_partial_results(backend: str) -> bool:
    return config.SHOW_PARTIAL_RESULTS and not is_doubao_file_backend(backend)


def _speak_bilingual_display(source_tag, target_tag, translation, source):
    return build_dual_output_display(f"[{source_tag}→{target_tag}] {translation}", source)


def _join_subtitle_fragments(fragments: list[str]) -> str:
    """Join split sentence fragments into one line per language for the floating panel."""
    parts = [part.strip() for part in fragments if part and part.strip()]
    if not parts:
        return ""
    result = parts[0]
    for part in parts[1:]:
        if result[-1] in "。！？，、；：……）］】》」』":
            result += part
        else:
            result = f"{result} {part}"
    return result


class _SubtitleUtteranceGroup:
    """Keep split final sentences merged per language in the floating panel."""

    def __init__(self, count: int) -> None:
        self._lock = threading.Lock()
        self._originals: list[str] = [""] * count
        self._primary_translations: list[str] = [""] * count
        self._secondary_translations: list[str] = [""] * count
        self._reverse_translations: list[str] = [""] * count

    def set_sentence(
        self,
        index: int,
        original: str,
        primary_translation: str = "",
        secondary_translation: Optional[str] = None,
    ) -> tuple[str, str, str]:
        with self._lock:
            self._originals[index] = original or ""
            self._primary_translations[index] = primary_translation or ""
            if secondary_translation is not None:
                self._secondary_translations[index] = secondary_translation or ""
            return self._merged_locked()

    def set_reverse(self, index: int, reverse_translation_text: str) -> tuple[str, str, str]:
        with self._lock:
            self._reverse_translations[index] = reverse_translation_text or ""
            return self._merged_locked()

    def _merged_locked(self) -> tuple[str, str, str]:
        original = _join_subtitle_fragments(self._originals)
        primary = _join_subtitle_fragments(self._primary_translations)
        secondary = _join_subtitle_fragments(self._secondary_translations)
        if secondary:
            translated = f"{primary}\n{secondary}" if primary else secondary
        else:
            translated = primary
        reverse = _join_subtitle_fragments(self._reverse_translations)
        return original, translated, reverse


class _PartialDraft(NamedTuple):
    source: str
    primary: Optional[str]
    secondary: Optional[str]
    primary_target: Optional[str]
    secondary_target: Optional[str]


class VRChatRecognitionCallback(SpeechRecognitionCallback):
    """语音识别回调 — 处理部分结果和最终结果的翻译与输出。"""

    def __init__(self, state):
        """
        Args:
            state: AppState 实例，提供翻译器、executor 等运行时依赖。
        """
        self.state = state
        self.loop = None  # 将在主线程中设置
        self._partial_drafts: deque[_PartialDraft] = deque(maxlen=12)
        self.translating_partial = False
        self.last_partial_source_segment = None
        self.pending_partial_segment = None
        self._partial_request_seq = 0
        self._latest_partial_request_id = 0
        self._partial_inflight = 0
        self._finalized_seq = 0
        self._final_output_version = 0
        self._final_output_lock = asyncio.Lock()
        self._final_translate_request_seq = 0
        self._async_result_seq = 0
        self._latest_applied_async_result_seq = 0
        self._session_generation = 0
        self._translate_ordering_lock = threading.RLock()
        self._last_osc_typing_ongoing = False
        self.partial_translation_update_count = 0
        self._prefer_deepl_on_next_final = False
        self._partial_debounce_handle: Optional[asyncio.TimerHandle] = None
        self._partial_output_debounce_handle: Optional[asyncio.TimerHandle] = None
        self._discard_results = False
        self._discard_deadline = 0.0

    def discard_pending_outputs(self) -> None:
        """撤回作废：丢弃所有在途及随后迟到的识别/翻译结果，不再发送到 OSC。

        - 递增 session_generation：让已派发的异步翻译任务在返回事件循环时被丢弃。
        - 设置丢弃标志与截止时间：让随后迟到的识别结果（on_result）在窗口内被直接忽略。
        - 重置流式翻译状态并清空字幕显示。

        识别重新开始/恢复（resume_outputs / on_session_started）会立即解除丢弃。
        """
        self._cancel_partial_debounce()
        self._cancel_partial_output_debounce()
        with self._translate_ordering_lock:
            self._session_generation += 1
            self._reset_partial_translation_state()
        self._last_osc_typing_ongoing = False
        window = max(
            0.0, float(getattr(config, 'DOUBLE_MUTE_CLEAR_DISCARD_WINDOW_SECONDS', 2.0)),
        )
        self._discard_results = True
        self._discard_deadline = time.monotonic() + window
        try:
            self.state.update_subtitles("", "", False, "")
        except Exception:
            pass

    def resume_outputs(self) -> None:
        """识别重新开始/恢复时解除丢弃标志。"""
        self._discard_results = False

    def mark_mute_finalization_requested(self) -> None:
        self._prefer_deepl_on_next_final = True

    def clear_mute_finalization_requested(self) -> None:
        self._prefer_deepl_on_next_final = False

    @staticmethod
    def _normalize_lang(lang):
        """标准化语言代码"""
        return normalize_lang_code(lang)

    @staticmethod
    def _provided_translation(event: Optional[RecognitionEvent], target: Optional[str]) -> Optional[str]:
        if (
            event and event.translation and config.TRANSLATION_API_TYPE == "hymt2"
            and normalize_hymt_language(event.translation_target) == normalize_hymt_language(target)
        ):
            return event.translation
        return None

    @staticmethod
    def _should_translate(source_lang: Optional[str], target_lang: Optional[str]) -> bool:
        """当目标语言有效且与源语言不同，才需要执行翻译。"""
        normalized_target = normalize_optional_language_code(target_lang)
        if normalized_target is None:
            return False
        return normalize_lang_code(source_lang) != normalize_lang_code(normalized_target)

    @staticmethod
    def _extract_streaming_segment(text: str) -> Optional[str]:
        """从识别文本中截取可用于流式翻译的片段"""
        if not text:
            return None

        punctuation_chars = ("。", "？", "！", "，", "、", ".", "?", "!", ",")
        for idx in range(len(text) - 1, -1, -1):
            if text[idx] in punctuation_chars:
                remainder = text[idx + 1:]
                if remainder and remainder.strip():
                    segment = text[:idx + 1].strip()
                    if segment:
                        return segment
        return None

    @staticmethod
    def _should_trigger_partial_translation(segment: Optional[str]) -> bool:
        if not segment:
            return False

        min_chars = max(0, int(getattr(config, 'MIN_PARTIAL_TRANSLATION_CHARS', 2)))
        normalized_segment = segment.strip().rstrip("。？！，、.?!,… ")
        return len(normalized_segment) >= min_chars

    @staticmethod
    def _has_error_text(text: Optional[str]) -> bool:
        return bool(text) and "[ERROR]" in str(text)

    @staticmethod
    def _resolve_smart_targets(self_language: Optional[str]) -> tuple[Optional[str], Optional[str]]:
        primary_enabled = getattr(config, 'SMART_TARGET_PRIMARY_ENABLED', False)
        secondary_enabled = getattr(config, 'SMART_TARGET_SECONDARY_ENABLED', False)

        if not primary_enabled and not secondary_enabled:
            return None, None

        from app_state import get_smart_selector
        selector = get_smart_selector()
        min_samples = getattr(config, 'SMART_TARGET_LANGUAGE_MIN_SAMPLES', 1)

        if len(selector._history) < min_samples:
            return None, None

        smart_targets = selector.select_target_language(self_language)

        primary = None
        secondary = None

        if primary_enabled and secondary_enabled:
            if smart_targets:
                primary = smart_targets[0]
            if len(smart_targets) > 1:
                secondary = smart_targets[1]
        elif primary_enabled:
            if smart_targets:
                primary = smart_targets[0]
        elif secondary_enabled:
            if smart_targets:
                secondary = smart_targets[0]

        return primary, secondary

    @staticmethod
    def _filter_error_lines_for_osc(
        default_display_text: Optional[str],
        primary_raw_text: Optional[str] = None,
        primary_display_text: Optional[str] = None,
        primary_language: Optional[str] = None,
        secondary_raw_text: Optional[str] = None,
        secondary_display_text: Optional[str] = None,
        secondary_language: Optional[str] = None,
    ) -> Optional[str]:
        if not default_display_text:
            return default_display_text
        if getattr(config, 'OSC_SEND_ERROR_MESSAGES', False):
            return default_display_text

        primary_has_error = VRChatRecognitionCallback._has_error_text(primary_raw_text)
        secondary_has_error = VRChatRecognitionCallback._has_error_text(secondary_raw_text)
        if not primary_has_error and not secondary_has_error:
            return default_display_text

        visible_lines = []
        visible_languages = []
        if primary_display_text and not primary_has_error:
            visible_lines.append(primary_display_text)
            visible_languages.append(primary_language)
        if secondary_display_text and not secondary_has_error:
            visible_lines.append(secondary_display_text)
            visible_languages.append(secondary_language)

        if len(visible_lines) >= 2:
            return build_dual_output_display(
                visible_lines[0],
                visible_lines[1],
                visible_languages[0],
                visible_languages[1],
            )
        if len(visible_lines) == 1:
            return build_dual_output_display(visible_lines[0], None)
        return None

    def _cancel_partial_debounce(self) -> None:
        """取消尚未触发的流式翻译消抖定时器。"""

        def _cancel() -> None:
            if self._partial_debounce_handle is not None:
                self._partial_debounce_handle.cancel()
                self._partial_debounce_handle = None

        if self.loop and self.loop.is_running():
            self.loop.call_soon_threadsafe(_cancel)
        else:
            _cancel()

    def _cancel_partial_output_debounce(self) -> None:
        """取消尚未触发的中间结果（终端打印 + OSC 发送）消抖定时器。"""

        def _cancel() -> None:
            if self._partial_output_debounce_handle is not None:
                self._partial_output_debounce_handle.cancel()
                self._partial_output_debounce_handle = None

        if self.loop and self.loop.is_running():
            self.loop.call_soon_threadsafe(_cancel)
        else:
            _cancel()

    def _next_async_result_seq(self) -> int:
        """为异步翻译结果分配一个全局递增序号。"""
        with self._translate_ordering_lock:
            self._async_result_seq += 1
            return self._async_result_seq

    def _get_session_generation(self) -> int:
        with self._translate_ordering_lock:
            return self._session_generation

    def _is_session_generation_current(self, session_generation: int) -> bool:
        with self._translate_ordering_lock:
            return session_generation == self._session_generation

    def _is_latest_partial_request(
        self,
        request_id: int,
        finalized_seq: int,
        final_output_version: int,
        session_generation: int,
    ) -> bool:
        with self._translate_ordering_lock:
            return (
                request_id == self._latest_partial_request_id
                and finalized_seq == self._finalized_seq
                and final_output_version == self._final_output_version
                and session_generation == self._session_generation
            )

    def _try_adopt_async_result(
        self, async_result_seq: int, session_generation: int,
    ) -> bool:
        with self._translate_ordering_lock:
            if session_generation != self._session_generation:
                return False
            if async_result_seq <= self._latest_applied_async_result_seq:
                return False
            self._latest_applied_async_result_seq = async_result_seq
            return True

    def _is_async_result_current(
        self, async_result_seq: int, session_generation: int,
    ) -> bool:
        with self._translate_ordering_lock:
            return (
                session_generation == self._session_generation
                and async_result_seq == self._latest_applied_async_result_seq
            )

    def _matching_draft(
        self, text: str, primary_target: Optional[str], secondary_target: Optional[str],
    ) -> tuple[Optional[str], Optional[str], Optional[str]]:
        """Reuse the longest translated prefix still present in this utterance."""
        with self._translate_ordering_lock:
            drafts = tuple(self._partial_drafts)
        return self._select_draft(drafts, text, primary_target, secondary_target)

    @staticmethod
    def _select_draft(
        drafts: tuple[_PartialDraft, ...], text: str,
        primary_target: Optional[str], secondary_target: Optional[str],
    ) -> tuple[Optional[str], Optional[str], Optional[str]]:
        if not drafts:
            return None, None, None
        current = draft_source_tokens(text)
        longest = 0
        best = (None, None, None)
        for draft in drafts:
            primary = draft.primary if draft.primary_target == primary_target else None
            secondary = draft.secondary if draft.secondary_target == secondary_target else None
            if not (primary or secondary):
                continue
            prefix = draft_source_tokens(draft.source)
            if prefix and len(prefix) >= longest and current[:len(prefix)] == prefix:
                best = (draft.source, primary, secondary)
                longest = len(prefix)
        return best

    def _reset_partial_translation_state(self) -> None:
        self._partial_drafts.clear()
        self.last_partial_source_segment = None
        self.pending_partial_segment = None
        self._latest_partial_request_id = 0
        self.partial_translation_update_count = 0
        self._prefer_deepl_on_next_final = False

    def _schedule_partial_translation_with_debounce(
        self,
        segment,
        request_id,
        finalized_seq,
        final_output_version,
        async_result_seq,
        session_generation,
        remote_result=None,
    ) -> None:
        """对流式翻译请求做消抖。"""
        if not self.loop:
            return

        debounce_ms = max(0, int(getattr(config, 'PARTIAL_DEBOUNCE_MS', 50)))
        debounce_seconds = debounce_ms / 1000.0

        def _dispatch() -> None:
            self._partial_debounce_handle = None
            if not self._is_latest_partial_request(
                request_id, finalized_seq, final_output_version, session_generation,
            ):
                return
            asyncio.create_task(
                self._translate_partial_task(
                    segment,
                    request_id,
                    finalized_seq,
                    final_output_version,
                    async_result_seq,
                    session_generation,
                    remote_result=remote_result,
                )
            )

        def _schedule() -> None:
            if self._partial_debounce_handle is not None:
                self._partial_debounce_handle.cancel()
            self._partial_debounce_handle = self.loop.call_later(
                debounce_seconds, _dispatch,
            )

        self.loop.call_soon_threadsafe(_schedule)

    def _schedule_partial_output_with_debounce(
        self,
        text,
        osc_text,
        should_send_osc,
        session_generation,
    ) -> None:
        """对中间结果的终端打印与 OSC 发送做消抖。

        每收到一个新中间结果就重置计时；只有消抖窗口内没有新更新时，
        才真正打印到终端并按需发送 OSC（与流式翻译消抖逻辑一致）。
        """
        if not self.loop:
            return

        debounce_ms = max(0, int(getattr(config, 'PARTIAL_DEBOUNCE_MS', 50)))
        debounce_seconds = debounce_ms / 1000.0
        finalized_seq = self._finalized_seq
        final_output_version = self._final_output_version

        def _dispatch() -> None:
            self._partial_output_debounce_handle = None
            if not self._is_session_generation_current(session_generation):
                return
            if (
                self._finalized_seq != finalized_seq
                or self._final_output_version != final_output_version
            ):
                return
            _now = time.time()
            print(
                f"[{time.strftime('%H:%M:%S', time.localtime(_now))}"
                f".{int(_now * 1000) % 1000:03d}] 部分：{text}"
            )
            if should_send_osc and osc_text:
                asyncio.create_task(
                    osc_manager.send_text(osc_text, ongoing=True),
                )

        def _schedule() -> None:
            if self._partial_output_debounce_handle is not None:
                self._partial_output_debounce_handle.cancel()
            self._partial_output_debounce_handle = self.loop.call_later(
                debounce_seconds, _dispatch,
            )

        self.loop.call_soon_threadsafe(_schedule)

    def _update_final_subtitles(
        self,
        original: str,
        primary_translation: str = "",
        secondary_translation: Optional[str] = None,
        *,
        ongoing: bool = False,
        subtitle_group: Optional[_SubtitleUtteranceGroup] = None,
        subtitle_index: int = 0,
    ) -> None:
        if subtitle_group is not None:
            merged_original, merged_translated, merged_reverse = subtitle_group.set_sentence(
                subtitle_index,
                original,
                primary_translation,
                secondary_translation,
            )
            self.state.update_subtitles(merged_original, merged_translated, ongoing, merged_reverse)
            return

        if secondary_translation is not None:
            subtitles_translated = f"{primary_translation}\n{secondary_translation}"
        else:
            subtitles_translated = primary_translation
        self.state.update_subtitles(original, subtitles_translated, ongoing, "")

    def _update_final_reverse_subtitles(
        self,
        reverse_translated_text: str,
        *,
        subtitle_group: Optional[_SubtitleUtteranceGroup] = None,
        subtitle_index: int = 0,
    ) -> None:
        s = self.state
        current_ongoing = s.subtitles_state.get("ongoing", False)
        if subtitle_group is not None:
            merged_original, merged_translated, merged_reverse = subtitle_group.set_reverse(
                subtitle_index, str(reverse_translated_text),
            )
            s.update_subtitles(merged_original, merged_translated, current_ongoing, merged_reverse)
            return

        current_original = s.subtitles_state.get("original", "")
        current_translated = s.subtitles_state.get("translated", "")
        s.update_subtitles(
            current_original,
            current_translated,
            current_ongoing,
            str(reverse_translated_text),
        )

    def _schedule_final_translation_task(
        self,
        *,
        text: str,
        source_lang: str,
        normalized_source: str,
        actual_target: Optional[str],
        actual_secondary_target: Optional[str],
        primary_should_translate: bool,
        secondary_should_translate: bool,
        use_secondary_output: bool,
        use_deepl_final: bool,
        previous_translation: Optional[str],
        previous_translation_secondary: Optional[str],
        previous_source_segment: Optional[str],
        request_id: int,
        async_result_seq: int,
        session_generation: int,
        primary_translation: Optional[str] = None,
        subtitle_group: Optional[_SubtitleUtteranceGroup] = None,
        subtitle_index: int = 0,
    ) -> bool:
        if not self.loop:
            return False

        def _dispatch() -> None:
            asyncio.create_task(
                self._ordered_final_task(
                    text=text,
                    source_lang=source_lang,
                    normalized_source=normalized_source,
                    actual_target=actual_target,
                    actual_secondary_target=actual_secondary_target,
                    primary_should_translate=primary_should_translate,
                    secondary_should_translate=secondary_should_translate,
                    use_secondary_output=use_secondary_output,
                    use_deepl_final=use_deepl_final,
                    previous_translation=previous_translation,
                    previous_translation_secondary=previous_translation_secondary,
                    previous_source_segment=previous_source_segment,
                    request_id=request_id,
                    async_result_seq=async_result_seq,
                    session_generation=session_generation,
                    primary_translation=primary_translation,
                    subtitle_group=subtitle_group,
                    subtitle_index=subtitle_index,
                )
            )

        try:
            self.loop.call_soon_threadsafe(_dispatch)
            return True
        except RuntimeError:
            return False

    def _dispatch_final_translation_to_executor(
        self,
        *,
        text: str,
        source_lang: str,
        normalized_source: str,
        actual_target: Optional[str],
        actual_secondary_target: Optional[str],
        primary_should_translate: bool,
        secondary_should_translate: bool,
        use_secondary_output: bool,
        use_deepl_final: bool,
        previous_translation: Optional[str],
        previous_translation_secondary: Optional[str],
        previous_source_segment: Optional[str],
        async_result_seq: int,
        session_generation: int,
        primary_translation: Optional[str] = None,
        subtitle_group: Optional[_SubtitleUtteranceGroup] = None,
        subtitle_index: int = 0,
    ) -> None:
        """Non-blocking: run final translation in executor, post results to event loop.

        Used when ``_schedule_final_translation_task`` fails (event loop unavailable).
        The ASR callback returns immediately; translation happens in ``state.executor``.
        Display/OSC updates are posted to the event loop when it becomes available.
        """
        s = self.state

        def _translate_and_post() -> None:
            """Runs in executor thread — translation + history, then post to event loop."""
            try:
                if not self._is_session_generation_current(session_generation):
                    return

                # ── Translation (the slow part) ──────────────────────────
                secondary_translator = s.secondary_translator
                secondary_deepl_fallback = s.secondary_deepl_fallback_translator

                if use_secondary_output:
                    translated_text = text
                    secondary_translated_text = text
                    if primary_should_translate:
                        translated_text = primary_translation or translate_with_backend(
                            s.translator, s.deepl_fallback_translator,
                            text, actual_target,
                            previous_translation, use_deepl_final,
                            previous_source_segment, source_lang,
                            source_language=config.SOURCE_LANGUAGE,
                            context_prefix=_translation_context_prefix(),
                            record_history=False,
                        )
                    if secondary_should_translate and secondary_translator is not None:
                        secondary_translated_text = translate_with_backend(
                            secondary_translator, secondary_deepl_fallback,
                            text, actual_secondary_target,
                            previous_translation_secondary, use_deepl_final,
                            previous_source_segment, source_lang,
                            source_language=config.SOURCE_LANGUAGE,
                            context_prefix=_translation_context_prefix(),
                            record_history=False,
                        )
                else:
                    secondary_translated_text = None
                    if primary_should_translate:
                        translated_text = primary_translation or translate_with_backend(
                            s.translator, s.deepl_fallback_translator,
                            text, actual_target,
                            previous_translation, use_deepl_final,
                            previous_source_segment, source_lang,
                            source_language=config.SOURCE_LANGUAGE,
                            context_prefix=_translation_context_prefix(),
                            record_history=False,
                        )
                    else:
                        translated_text = text

                if not self._is_session_generation_current(session_generation):
                    return

                # ── History recording (thread-safe) ─────────────────────
                if primary_should_translate and translated_text and not str(
                    translated_text,
                ).startswith("[ERROR]"):
                    s.translator.append_history_entry(
                        text, translated_text, actual_target,
                    )
                if (
                    use_secondary_output
                    and secondary_should_translate
                    and secondary_translated_text
                    and not str(secondary_translated_text).startswith("[ERROR]")
                    and secondary_translator is not None
                ):
                    secondary_translator.append_history_entry(
                        text, secondary_translated_text, actual_secondary_target,
                    )

                # ── Reverse translation ─────────────────────────────────
                reverse_text = None
                if primary_should_translate and config.ENABLE_REVERSE_TRANSLATION:
                    reverse_text = reverse_translation(
                        s.backwards_translator, translated_text,
                        actual_target, normalized_source,
                    )

                # ── Post results to event loop ──────────────────────────
                loop = self.loop
                if loop is not None:
                    try:
                        loop.call_soon_threadsafe(
                            lambda: asyncio.ensure_future(
                                self._apply_direct_translation_results(
                                    text=text,
                                    source_lang=source_lang,
                                    normalized_source=normalized_source,
                                    translated_text=translated_text,
                                    secondary_translated_text=secondary_translated_text,
                                    actual_target=actual_target,
                                    actual_secondary_target=actual_secondary_target,
                                    primary_should_translate=primary_should_translate,
                                    secondary_should_translate=secondary_should_translate,
                                    use_secondary_output=use_secondary_output,
                                    reverse_translated_text=reverse_text,
                                    async_result_seq=async_result_seq,
                                    session_generation=session_generation,
                                    subtitle_group=subtitle_group,
                                    subtitle_index=subtitle_index,
                                )
                            )
                        )
                    except RuntimeError:
                        pass
            except Exception:
                logger.exception("Translation executor dispatch failed")

        s.executor.submit(_translate_and_post)

    async def _apply_direct_translation_results(
        self,
        *,
        text: str,
        source_lang: str,
        normalized_source: str,
        translated_text: str,
        secondary_translated_text: Optional[str],
        actual_target: Optional[str],
        actual_secondary_target: Optional[str],
        primary_should_translate: bool,
        secondary_should_translate: bool,
        use_secondary_output: bool,
        reverse_translated_text: Optional[str],
        async_result_seq: int,
        session_generation: int,
        subtitle_group: Optional[_SubtitleUtteranceGroup] = None,
        subtitle_index: int = 0,
    ) -> None:
        """Apply translation results on the event loop (display, subtitles, OSC).

        Counterpart to ``_dispatch_final_translation_to_executor``.
        Runs on the asyncio event loop after translation completes in the executor.
        """
        s = self.state
        try:
            if not self._is_session_generation_current(session_generation):
                return
            if not self._try_adopt_async_result(async_result_seq, session_generation):
                return

            is_translated = primary_should_translate or secondary_should_translate
            display_source_text = get_display_text(text, source_lang)
            display_text = None
            display_translated_text = None
            secondary_display_translated_text = None

            if not is_translated:
                print(f'识别：{display_source_text}')
                display_text = display_source_text
                self._update_final_subtitles(
                    display_source_text,
                    subtitle_group=subtitle_group,
                    subtitle_index=subtitle_index,
                )
            else:
                print(f'主目标语言：{actual_target}')
                primary_display_language = (
                    actual_target if primary_should_translate else source_lang
                )
                display_translated_text = get_display_translation_text(
                    translated_text, primary_display_language,
                )
                print(f'主译文：{display_translated_text}')

                if use_secondary_output and actual_secondary_target is not None:
                    print(f'第二目标语言：{actual_secondary_target}')
                    secondary_display_language = (
                        actual_secondary_target if secondary_should_translate else source_lang
                    )
                    secondary_display_translated_text = get_display_translation_text(
                        secondary_translated_text, secondary_display_language,
                    )
                    print(f'第二译文：{secondary_display_translated_text}')

                if use_secondary_output and secondary_display_translated_text is not None:
                    display_text = build_dual_output_display(
                        display_translated_text,
                        secondary_display_translated_text,
                        actual_target,
                        actual_secondary_target,
                    )
                    self._update_final_subtitles(
                        display_source_text,
                        str(display_translated_text),
                        str(secondary_display_translated_text),
                        subtitle_group=subtitle_group,
                        subtitle_index=subtitle_index,
                    )
                else:
                    show_tag = primary_should_translate and getattr(
                        config, 'SHOW_ORIGINAL_AND_LANG_TAG', True,
                    )
                    if show_tag:
                        display_text = _speak_bilingual_display(
                            language_code_for_osc_tag(source_lang),
                            language_code_for_osc_tag(actual_target),
                            display_translated_text,
                            display_source_text,
                        )
                    else:
                        display_text = str(display_translated_text)
                    self._update_final_subtitles(
                        display_source_text,
                        str(display_translated_text),
                        subtitle_group=subtitle_group,
                        subtitle_index=subtitle_index,
                    )

            if not self._is_async_result_current(async_result_seq, session_generation):
                return

            osc_text = display_text
            if is_translated:
                osc_text = self._filter_error_lines_for_osc(
                    display_text,
                    primary_raw_text=translated_text if primary_should_translate else None,
                    primary_display_text=display_translated_text,
                    primary_language=(
                        actual_target if actual_target is not None and primary_should_translate
                        else source_lang
                    ),
                    secondary_raw_text=(
                        secondary_translated_text
                        if use_secondary_output and secondary_should_translate
                        else None
                    ),
                    secondary_display_text=secondary_display_translated_text,
                    secondary_language=(
                        actual_secondary_target
                        if use_secondary_output and actual_secondary_target is not None
                        else None
                    ),
                )

            if osc_text:
                await osc_manager.send_text(osc_text, ongoing=False)

            if (
                reverse_translated_text is not None
                and self._is_async_result_current(async_result_seq, session_generation)
            ):
                self._update_final_reverse_subtitles(
                    str(reverse_translated_text),
                    subtitle_group=subtitle_group,
                    subtitle_index=subtitle_index,
                )
        except Exception:
            logger.exception("Apply direct translation results failed")

    def on_session_started(self) -> None:
        logger.info('Speech recognizer session opened.')
        self._cancel_partial_debounce()
        self._cancel_partial_output_debounce()
        self._discard_results = False
        self._last_osc_typing_ongoing = False
        with self._translate_ordering_lock:
            self._session_generation += 1
            self._reset_partial_translation_state()
            self._final_output_version = 0
            self._final_translate_request_seq = 0
        # 重置翻译 API 的进行中句子修订链（如 Hy-MT2 的 WebSocket 会话），
        # 避免上一句未完成的链被当作下一句的 previous_* 携带发送
        s = self.state
        if s is not None:
            for api in (
                getattr(s, 'translation_api', None),
                getattr(s, 'secondary_translation_api', None),
                getattr(s, 'deepl_fallback_translation_api', None),
                getattr(s, 'secondary_deepl_fallback_translation_api', None),
            ):
                reset = getattr(api, 'reset_session', None)
                if callable(reset):
                    try:
                        reset()
                    except Exception:
                        pass

    def on_session_stopped(self) -> None:
        self._cancel_partial_debounce()
        self._cancel_partial_output_debounce()
        self._last_osc_typing_ongoing = False
        with self._translate_ordering_lock:
            self._final_output_version += 1
        logger.info('Speech recognizer session closed.')

    def on_error(self, error: Exception) -> None:
        logger.error('Speech recognizer failed: %s', error)
        # P3-20: 鉴权失败/配额耗尽等不可恢复错误上报到状态接口，
        # 让 /api/status 消费方可以感知“识别已不可用”
        report_recognition_error(self.state, error, 'recognizer')

    async def _translate_partial_task(
        self,
        segment,
        request_id,
        finalized_seq,
        final_output_version,
        async_result_seq,
        session_generation,
        remote_result=None,
    ):
        """异步流式翻译任务"""
        s = self.state
        self._partial_inflight += 1
        self.translating_partial = True
        try:
            if not self._is_session_generation_current(session_generation):
                return
            if self._final_output_lock.locked():
                async with self._final_output_lock:
                    if not self._is_latest_partial_request(
                        request_id, finalized_seq, final_output_version, session_generation,
                    ):
                        return
            detected_lang_info = s.language_detector.detect(segment)
            detected_lang = (remote_result.source_language if remote_result else None) or detected_lang_info['language']
            primary_enabled = getattr(config, 'SMART_TARGET_PRIMARY_ENABLED', False)
            secondary_enabled = getattr(config, 'SMART_TARGET_SECONDARY_ENABLED', False)
            smart_primary, smart_secondary = self._resolve_smart_targets(detected_lang)

            if primary_enabled and smart_primary is not None:
                actual_target = smart_primary
            else:
                actual_target = resolve_output_target_language(detected_lang, config.TARGET_LANGUAGE)

            if secondary_enabled and smart_secondary is not None:
                actual_secondary_target = smart_secondary
            else:
                requested_secondary_target = normalize_optional_language_code(
                    getattr(config, 'SECONDARY_TARGET_LANGUAGE', None)
                )
                actual_secondary_target = resolve_output_target_language(
                    detected_lang, requested_secondary_target,
                )
            with get_secondary_translator_lock(s):
                ensure_secondary_translator(
                    s, actual_secondary_target, config_from_module(config),
                )
            use_secondary_output = (
                actual_secondary_target is not None and s.secondary_translator is not None
            )

            primary_should_translate = self._should_translate(detected_lang, actual_target)
            secondary_should_translate = (
                use_secondary_output
                and self._should_translate(detected_lang, actual_secondary_target)
            )

            loop = asyncio.get_running_loop()
            primary_future = None
            secondary_future = None

            translated_text = segment
            secondary_translated_text = segment if use_secondary_output else None
            previous_source_segment, previous_translation, previous_translation_secondary = (
                self._matching_draft(segment, actual_target, actual_secondary_target)
            )

            primary_translation = self._provided_translation(remote_result, actual_target)
            if primary_should_translate and primary_translation:
                translated_text = primary_translation
            elif primary_should_translate:
                primary_future = loop.run_in_executor(
                    s.executor,
                    lambda: s.translator.translate(
                        segment,
                        source_language='auto',
                        target_language=actual_target,
                        context_prefix=_translation_context_prefix(),
                        is_partial=True,
                        record_history=False,
                        previous_translation=previous_translation,
                        previous_source_text=previous_source_segment,
                        detected_source_language=detected_lang,
                    ),
                )

            secondary_translator = s.secondary_translator
            if use_secondary_output and secondary_should_translate and secondary_translator is not None:
                secondary_future = loop.run_in_executor(
                    s.executor,
                    lambda: secondary_translator.translate(
                        segment,
                        source_language='auto',
                        target_language=actual_secondary_target,
                        context_prefix=_translation_context_prefix(),
                        is_partial=True,
                        record_history=False,
                        previous_translation=previous_translation_secondary,
                        previous_source_text=previous_source_segment,
                        detected_source_language=detected_lang,
                    ),
                )

            if primary_future is not None:
                translated_text = await primary_future

            if secondary_future is not None:
                secondary_translated_text = await secondary_future

            raw_translated_text = translated_text
            raw_secondary_translated_text = secondary_translated_text

            if primary_should_translate and (not translated_text or translated_text.startswith("[ERROR]")):
                translated_text = ""
            if secondary_should_translate and (
                not secondary_translated_text or secondary_translated_text.startswith("[ERROR]")
            ):
                secondary_translated_text = ""

            # The ASR thread can finalize between a validity check and a draft write.
            with self._translate_ordering_lock:
                if not self._is_latest_partial_request(
                    request_id, finalized_seq, final_output_version, session_generation,
                ) or not self._try_adopt_async_result(async_result_seq, session_generation):
                    return
                if primary_should_translate or secondary_should_translate:
                    self.partial_translation_update_count += 1
                    self._partial_drafts.append(_PartialDraft(
                        segment,
                        translated_text if primary_should_translate else None,
                        secondary_translated_text if secondary_should_translate else None,
                        actual_target,
                        actual_secondary_target,
                    ))
                self.last_partial_source_segment = segment

            display_translation = get_display_translation_text(
                translated_text,
                actual_target if primary_should_translate else detected_lang,
            )
            translation_display = build_streaming_output_line(display_translation)
            current_original_display = (
                s.subtitles_state.get("original", "") or build_streaming_output_line(segment)
            )

            if use_secondary_output and actual_secondary_target is not None:
                secondary_display_translation = get_display_translation_text(
                    secondary_translated_text,
                    actual_secondary_target if secondary_should_translate else detected_lang,
                )
                secondary_translation_display = build_streaming_output_line(
                    secondary_display_translation,
                )
                display_text = build_dual_output_display(
                    translation_display,
                    secondary_translation_display,
                    actual_target,
                    actual_secondary_target,
                )
            else:
                show_tag = primary_should_translate and getattr(
                    config, 'SHOW_ORIGINAL_AND_LANG_TAG', True,
                )
                if show_tag:
                    display_text = _speak_bilingual_display(
                        language_code_for_osc_tag(detected_lang),
                        language_code_for_osc_tag(actual_target),
                        translation_display,
                        current_original_display,
                    )
                else:
                    display_text = translation_display

            osc_text = self._filter_error_lines_for_osc(
                display_text,
                primary_raw_text=raw_translated_text if primary_should_translate else None,
                primary_display_text=translation_display,
                primary_language=actual_target if primary_should_translate else detected_lang,
                secondary_raw_text=(
                    raw_secondary_translated_text
                    if use_secondary_output and secondary_should_translate
                    else None
                ),
                secondary_display_text=(
                    secondary_translation_display
                    if use_secondary_output and actual_secondary_target is not None
                    else None
                ),
                secondary_language=(
                    actual_secondary_target if secondary_should_translate else detected_lang
                ) if use_secondary_output and actual_secondary_target is not None else None,
            )

            current_reverse_trans = s.subtitles_state.get("reverse_translated", "")

            if not self._is_latest_partial_request(
                request_id,
                finalized_seq,
                final_output_version,
                session_generation,
            ) or not self._is_async_result_current(async_result_seq, session_generation):
                return

            if use_secondary_output and actual_secondary_target is not None:
                s.update_subtitles(
                    current_original_display,
                    f"{translation_display}\n{secondary_translation_display}",
                    True,
                    current_reverse_trans,
                )
            else:
                s.update_subtitles(
                    current_original_display,
                    translation_display,
                    True,
                    current_reverse_trans,
                )

            if not self._is_latest_partial_request(
                request_id,
                finalized_seq,
                final_output_version,
                session_generation,
            ) or not self._is_async_result_current(async_result_seq, session_generation):
                return

            if osc_text:
                await osc_manager.send_text(osc_text, ongoing=True)
        except Exception:
            # P3-19: 流式翻译任务此前整体静默（except: pass），失败无任何
            # 可观测信号；这里至少留下带堆栈的告警日志
            logger.warning('Partial translation task failed', exc_info=True)
        finally:
            self._partial_inflight = max(0, self._partial_inflight - 1)
            self.translating_partial = self._partial_inflight > 0
            with self._translate_ordering_lock:
                if self._is_latest_partial_request(
                    request_id, finalized_seq, final_output_version, session_generation,
                ):
                    self.pending_partial_segment = None

    async def _ordered_final_task(self, **kwargs):
        # A single recognition result can enqueue multiple final sentences.
        async with self._final_output_lock:
            await self._translate_final_task(**kwargs)

    async def _translate_final_task(
        self,
        *,
        text: str,
        source_lang: str,
        normalized_source: str,
        actual_target: Optional[str],
        actual_secondary_target: Optional[str],
        primary_should_translate: bool,
        secondary_should_translate: bool,
        use_secondary_output: bool,
        use_deepl_final: bool,
        previous_translation: Optional[str],
        previous_translation_secondary: Optional[str],
        previous_source_segment: Optional[str],
        request_id: int,
        async_result_seq: int,
        session_generation: int,
        primary_translation: Optional[str] = None,
        subtitle_group: Optional[_SubtitleUtteranceGroup] = None,
        subtitle_index: int = 0,
    ) -> None:
        s = self.state
        try:
            if not self._is_session_generation_current(session_generation):
                return

            loop = asyncio.get_running_loop()
            translated_text = text
            secondary_translated_text = text if use_secondary_output else None

            primary_future = None
            secondary_future = None
            if primary_should_translate and primary_translation:
                translated_text = primary_translation
            elif primary_should_translate:
                primary_future = loop.run_in_executor(
                    s.executor,
                    lambda: translate_with_backend(
                        s.translator,
                        s.deepl_fallback_translator,
                        text,
                        actual_target,
                        previous_translation,
                        use_deepl_final,
                        previous_source_segment,
                        source_lang,
                        source_language=config.SOURCE_LANGUAGE,
                        context_prefix=_translation_context_prefix(),
                        record_history=False,
                    ),
                )
            secondary_translator = s.secondary_translator
            secondary_deepl_fallback = s.secondary_deepl_fallback_translator
            if use_secondary_output and secondary_should_translate and secondary_translator is not None:
                secondary_future = loop.run_in_executor(
                    s.executor,
                    lambda: translate_with_backend(
                        secondary_translator,
                        secondary_deepl_fallback,
                        text,
                        actual_secondary_target,
                        previous_translation_secondary,
                        use_deepl_final,
                        previous_source_segment,
                        source_lang,
                        source_language=config.SOURCE_LANGUAGE,
                        context_prefix=_translation_context_prefix(),
                        record_history=False,
                    ),
                )

            if primary_future is not None:
                translated_text = await primary_future
            if secondary_future is not None:
                secondary_translated_text = await secondary_future

            if not self._is_session_generation_current(session_generation):
                return

            if not self._try_adopt_async_result(async_result_seq, session_generation):
                return

            if primary_should_translate and translated_text and not str(
                translated_text,
            ).startswith("[ERROR]"):
                s.translator.append_history_entry(text, translated_text, actual_target)
            if (
                use_secondary_output
                and secondary_should_translate
                and secondary_translated_text
                and not str(secondary_translated_text).startswith("[ERROR]")
            ):
                s.secondary_translator.append_history_entry(
                    text, secondary_translated_text, actual_secondary_target,
                )

            display_source_text = get_display_text(text, source_lang)

            if not self._is_async_result_current(async_result_seq, session_generation):
                return

            is_translated = primary_should_translate or secondary_should_translate
            display_translated_text = None
            secondary_display_translated_text = None
            display_text = None

            if not is_translated:
                print(f'识别：{display_source_text}')
                display_text = display_source_text
                self._update_final_subtitles(
                    display_source_text,
                    subtitle_group=subtitle_group,
                    subtitle_index=subtitle_index,
                )
            else:
                print(f'主目标语言：{actual_target}')

                primary_display_language = (
                    actual_target if primary_should_translate else source_lang
                )
                display_translated_text = get_display_translation_text(
                    translated_text,
                    primary_display_language,
                )
                print(f'主译文：{display_translated_text}')

                if use_secondary_output and actual_secondary_target is not None:
                    print(f'第二目标语言：{actual_secondary_target}')
                    secondary_display_language = (
                        actual_secondary_target
                        if secondary_should_translate
                        else source_lang
                    )
                    secondary_display_translated_text = get_display_translation_text(
                        secondary_translated_text,
                        secondary_display_language,
                    )
                    print(f'第二译文：{secondary_display_translated_text}')

                if (
                    use_secondary_output
                    and secondary_display_translated_text is not None
                ):
                    display_text = build_dual_output_display(
                        display_translated_text,
                        secondary_display_translated_text,
                        actual_target,
                        actual_secondary_target,
                    )
                    self._update_final_subtitles(
                        display_source_text,
                        str(display_translated_text),
                        str(secondary_display_translated_text),
                        subtitle_group=subtitle_group,
                        subtitle_index=subtitle_index,
                    )
                else:
                    show_tag = primary_should_translate and getattr(
                        config, 'SHOW_ORIGINAL_AND_LANG_TAG', True,
                    )
                    if show_tag:
                        display_text = _speak_bilingual_display(
                            language_code_for_osc_tag(source_lang),
                            language_code_for_osc_tag(actual_target),
                            display_translated_text,
                            display_source_text,
                        )
                    else:
                        display_text = str(display_translated_text)
                    self._update_final_subtitles(
                        display_source_text,
                        str(display_translated_text),
                        subtitle_group=subtitle_group,
                        subtitle_index=subtitle_index,
                    )

            if not self._is_async_result_current(async_result_seq, session_generation):
                return

            osc_text = display_text
            if is_translated:
                osc_text = self._filter_error_lines_for_osc(
                    display_text,
                    primary_raw_text=translated_text if primary_should_translate else None,
                    primary_display_text=display_translated_text,
                    primary_language=(
                        actual_target if primary_should_translate else source_lang
                    ) if actual_target is not None else None,
                    secondary_raw_text=(
                        secondary_translated_text
                        if use_secondary_output and secondary_should_translate
                        else None
                    ),
                    secondary_display_text=secondary_display_translated_text,
                    secondary_language=(
                        actual_secondary_target if secondary_should_translate else source_lang
                    ) if use_secondary_output else None,
                )

            if osc_text:
                await osc_manager.send_text(osc_text, ongoing=False)

            if (
                primary_should_translate
                and config.ENABLE_REVERSE_TRANSLATION
                and self._is_async_result_current(async_result_seq, session_generation)
            ):
                reverse_translated_text = await loop.run_in_executor(
                    s.executor,
                    lambda: reverse_translation(
                        s.backwards_translator,
                        translated_text,
                        actual_target,
                        normalized_source,
                    ),
                )
                if (
                    reverse_translated_text is not None
                    and self._is_async_result_current(
                        async_result_seq, session_generation,
                    )
                ):
                    self._update_final_reverse_subtitles(
                        str(reverse_translated_text),
                        subtitle_group=subtitle_group,
                        subtitle_index=subtitle_index,
                    )
        except Exception:
            logger.exception("Final translation task failed")

    def on_result(self, event: RecognitionEvent) -> None:
        # 撤回作废：触发清空后，丢弃在途及迟到返回的识别/翻译结果，不再发送
        if self._discard_results:
            if time.monotonic() < self._discard_deadline:
                return
            self._discard_results = False
        text = str(event.text or "").strip()
        is_ongoing = not event.is_final
        should_set_typing_started = is_ongoing and not self._last_osc_typing_ongoing
        self._last_osc_typing_ongoing = is_ongoing
        if not text:
            return
        if event.is_final and not event.translation:
            from local_inference.sentence_segmentation import split_text_at_sentence_boundaries

            # A remote row carrying a translation already has a matched source.
            # Only split unpaired finals, before scheduling their translations.
            sentences = [part.strip() for part in split_text_at_sentence_boundaries(text) if part.strip()]
            if len(sentences) > 1:
                subtitle_group = _SubtitleUtteranceGroup(len(sentences))
                for index, sentence in enumerate(sentences):
                    self._on_sentence(
                        replace(event, text=sentence),
                        sentence,
                        False,
                        subtitle_group=subtitle_group,
                        subtitle_index=index,
                    )
                return
        self._on_sentence(event, text, should_set_typing_started)

    def _on_sentence(
        self,
        event: RecognitionEvent,
        text: str,
        should_set_typing_started: bool,
        *,
        subtitle_group: Optional[_SubtitleUtteranceGroup] = None,
        subtitle_index: int = 0,
    ) -> None:
        s = self.state
        is_ongoing = not event.is_final
        if event.is_final:
            asr_context = getattr(s, 'asr_context', None)
            if asr_context is not None:
                asr_context.add(text)
        # If local VAD gating is disabled or unavailable for an online backend,
        # a real ASR result is the remaining evidence of transcribed speech.
        if s.current_asr_backend != 'local' and not getattr(s, 'vad_enabled', False):
            mark_speech = getattr(s, 'mark_eligible_speech', None)
            if callable(mark_speech):
                mark_speech()
        session_generation = self._get_session_generation()

        is_translated = False
        display_text = None

        # 可能在翻译分支中赋值的变量
        display_translated_text = None
        secondary_display_translated_text = None
        display_source_text = None
        use_secondary_output = False
        actual_target = None
        normalized_source = None
        translated_text = None
        primary_translated = False

        if is_ongoing:
            display_text = get_display_text(text)
            current_trans = s.subtitles_state.get("translated", "")
            current_reverse_trans = s.subtitles_state.get("reverse_translated", "")
            s.update_subtitles(display_text, current_trans, True, current_reverse_trans)

            # 终端打印 + OSC 发送：对中间结果做消抖，新更新到达后需静默窗口才真正输出
            self._schedule_partial_output_with_debounce(
                text,
                display_text,
                should_output_partial_results(s.current_asr_backend),
                session_generation,
            )

            if (
                config.ENABLE_TRANSLATION and getattr(config, 'TRANSLATE_PARTIAL_RESULTS', False)
                and not event.awaiting_remote_translation
            ):
                force_partial_translation = bool(event.force_partial_translation)
                segment = text if force_partial_translation else self._extract_streaming_segment(text)
                # A → B → A: keep the displayed A and invalidate any pending B.
                with self._translate_ordering_lock:
                    if (
                        segment and segment == self.last_partial_source_segment
                        and self.pending_partial_segment and self.pending_partial_segment != segment
                    ):
                        self._latest_partial_request_id = 0
                        self.pending_partial_segment = None
                if (
                    (force_partial_translation or self._should_trigger_partial_translation(segment))
                    and (event.translation or (
                        segment != self.last_partial_source_segment and segment != self.pending_partial_segment
                    ))
                    and self.loop
                ):
                    with self._translate_ordering_lock:
                        self._partial_request_seq += 1
                        request_id = self._partial_request_seq
                        self._latest_partial_request_id = request_id
                    async_result_seq = self._next_async_result_seq()
                    self.pending_partial_segment = segment
                    final_output_version = self._final_output_version
                    self._schedule_partial_translation_with_debounce(
                        segment,
                        request_id,
                        self._finalized_seq,
                        final_output_version,
                        async_result_seq,
                        session_generation,
                        remote_result=event if event.source_language else None,
                    )

        else:
            # 终句到达：先让上一句未触发的 debounce（流式翻译 / 中间结果输出）
            # 因 finalized_seq / final_output_version 失效并取消，
            # 避免迟到的中间结果在终句之后仍被打印 / 发送到 OSC。
            # （与是否启用翻译无关，中间结果输出消抖始终会被调度）
            # P3-23: qwen 新旧 conversation 回调线程可能并发到达终句/
            # 会话结束，计数自增统一移入 _translate_ordering_lock，
            # 避免丢增量导致乱序判断失效。
            with self._translate_ordering_lock:
                self._finalized_seq += 1
                self._final_output_version += 1
                # Detach this utterance before language detection can overlap the next one.
                final_drafts = tuple(self._partial_drafts)
                prefer_deepl = self._prefer_deepl_on_next_final
                partial_updates = self.partial_translation_update_count
                self._reset_partial_translation_state()
            self._cancel_partial_debounce()
            self._cancel_partial_output_debounce()

            if not config.ENABLE_TRANSLATION:
                source_lang_info = s.language_detector.detect(text)
                source_lang = event.source_language or source_lang_info['language']
                display_text = get_display_text(text, source_lang)
                print(f'识别：{display_text}')
                self._update_final_subtitles(
                    display_text,
                    ongoing=is_ongoing,
                    subtitle_group=subtitle_group,
                    subtitle_index=subtitle_index,
                )
            else:
                source_lang_info = s.language_detector.detect(text)
                source_lang = event.source_language or source_lang_info['language']

                normalized_source = self._normalize_lang(source_lang)
                primary_enabled = getattr(config, 'SMART_TARGET_PRIMARY_ENABLED', False)
                secondary_enabled = getattr(config, 'SMART_TARGET_SECONDARY_ENABLED', False)
                smart_primary, smart_secondary = self._resolve_smart_targets(source_lang)

                if primary_enabled and smart_primary is not None:
                    actual_target = smart_primary
                else:
                    actual_target = resolve_output_target_language(source_lang, config.TARGET_LANGUAGE)

                if secondary_enabled and smart_secondary is not None:
                    actual_secondary_target = smart_secondary
                else:
                    requested_secondary_target = normalize_optional_language_code(
                        getattr(config, 'SECONDARY_TARGET_LANGUAGE', None)
                    )
                    actual_secondary_target = resolve_output_target_language(
                        source_lang, requested_secondary_target,
                    )
                with get_secondary_translator_lock(s):
                    ensure_secondary_translator(
                        s, actual_secondary_target, config_from_module(config),
                    )

                print(f'原文：{text} [{source_lang_info["language"]}]')
                if not primary_enabled and actual_target != config.TARGET_LANGUAGE:
                    print(f'检测到主输出语言与源语言相同，使用备用语言: {config.FALLBACK_LANGUAGE}')
                if not secondary_enabled and actual_secondary_target != normalize_optional_language_code(
                    getattr(config, 'SECONDARY_TARGET_LANGUAGE', None)
                ):
                    print(f'检测到第二输出语言与源语言相同，使用备用语言: {config.FALLBACK_LANGUAGE}')

                primary_should_translate = self._should_translate(source_lang, actual_target)

                use_deepl_final = False
                max_updates = max(0, int(getattr(config, 'STREAMING_FINAL_DEEPL_MAX_UPDATES', 2)))
                if (
                    prefer_deepl
                    and is_streaming_deepl_hybrid_mode(config.TRANSLATION_API_TYPE)
                    and partial_updates <= max_updates
                    and s.deepl_fallback_translator is not None
                ):
                    use_deepl_final = True

                secondary_translator = s.secondary_translator
                secondary_deepl_fallback = s.secondary_deepl_fallback_translator
                use_secondary_output = (
                    actual_secondary_target is not None and secondary_translator is not None
                )
                secondary_should_translate = (
                    use_secondary_output
                    and self._should_translate(source_lang, actual_secondary_target)
                )

                if not primary_should_translate:
                    print('主输出语言与源语言相同，跳过翻译，直接输出原文')
                if use_secondary_output and not secondary_should_translate:
                    print('第二输出语言与源语言相同，跳过翻译，直接输出原文')

                will_network_translate = (
                    primary_should_translate or secondary_should_translate
                )
                my_final_tid = None
                if will_network_translate:
                    with self._translate_ordering_lock:
                        self._final_translate_request_seq += 1
                        my_final_tid = self._final_translate_request_seq

                previous_source_segment, previous_translation, previous_translation_secondary = (
                    self._select_draft(final_drafts, text, actual_target, actual_secondary_target)
                )
                async_result_seq = self._next_async_result_seq()

                primary_translation = self._provided_translation(event, actual_target)
                if my_final_tid is not None:
                    if self._schedule_final_translation_task(
                        text=text,
                        source_lang=source_lang,
                        normalized_source=normalized_source,
                        actual_target=actual_target,
                        actual_secondary_target=actual_secondary_target,
                        primary_should_translate=primary_should_translate,
                        secondary_should_translate=secondary_should_translate,
                        use_secondary_output=use_secondary_output,
                        use_deepl_final=use_deepl_final,
                        previous_translation=previous_translation,
                        previous_translation_secondary=previous_translation_secondary,
                        previous_source_segment=previous_source_segment,
                        request_id=my_final_tid,
                        async_result_seq=async_result_seq,
                        session_generation=session_generation,
                        primary_translation=primary_translation,
                        subtitle_group=subtitle_group,
                        subtitle_index=subtitle_index,
                    ):
                        return
                    self._dispatch_final_translation_to_executor(
                        text=text,
                        source_lang=source_lang,
                        normalized_source=normalized_source,
                        actual_target=actual_target,
                        actual_secondary_target=actual_secondary_target,
                        primary_should_translate=primary_should_translate,
                        secondary_should_translate=secondary_should_translate,
                        use_secondary_output=use_secondary_output,
                        use_deepl_final=use_deepl_final,
                        previous_translation=previous_translation,
                        previous_translation_secondary=previous_translation_secondary,
                        previous_source_segment=previous_source_segment,
                        async_result_seq=async_result_seq,
                        session_generation=session_generation,
                        primary_translation=primary_translation,
                        subtitle_group=subtitle_group,
                        subtitle_index=subtitle_index,
                    )
                    return

                if use_secondary_output:
                    translated_text = text
                    secondary_translated_text = text
                    if primary_should_translate:
                        translated_text = translate_with_backend(
                            s.translator,
                            s.deepl_fallback_translator,
                            text,
                            actual_target,
                            previous_translation,
                            use_deepl_final,
                            previous_source_segment,
                            source_lang,
                            source_language=config.SOURCE_LANGUAGE,
                            context_prefix=_translation_context_prefix(),
                            record_history=False,
                        )
                    if secondary_should_translate and secondary_translator is not None:
                        secondary_translated_text = translate_with_backend(
                            secondary_translator,
                            secondary_deepl_fallback,
                            text,
                            actual_secondary_target,
                            previous_translation_secondary,
                            use_deepl_final,
                            previous_source_segment,
                            source_lang,
                            source_language=config.SOURCE_LANGUAGE,
                            context_prefix=_translation_context_prefix(),
                            record_history=False,
                        )
                else:
                    if primary_should_translate:
                        translated_text = translate_with_backend(
                            s.translator,
                            s.deepl_fallback_translator,
                            text,
                            actual_target,
                            previous_translation,
                            use_deepl_final,
                            previous_source_segment,
                            source_lang,
                            source_language=config.SOURCE_LANGUAGE,
                            context_prefix=_translation_context_prefix(),
                            record_history=False,
                        )
                    else:
                        translated_text = text
                    secondary_translated_text = None

                if primary_should_translate and translated_text and not str(
                    translated_text,
                ).startswith("[ERROR]"):
                    s.translator.append_history_entry(
                        text, translated_text, actual_target,
                    )
                if (
                    use_secondary_output
                    and secondary_should_translate
                    and secondary_translated_text
                    and not str(secondary_translated_text).startswith("[ERROR]")
                ):
                    secondary_translator.append_history_entry(
                        text, secondary_translated_text, actual_secondary_target,
                    )

                display_source_text = get_display_text(text, source_lang)

                primary_translated = primary_should_translate
                is_translated = primary_should_translate or secondary_should_translate

                if not is_translated:
                    print(f'识别：{display_source_text}')
                    display_text = display_source_text
                    self._update_final_subtitles(
                        display_source_text,
                        ongoing=is_ongoing,
                        subtitle_group=subtitle_group,
                        subtitle_index=subtitle_index,
                    )
                else:
                    print(f'主目标语言：{actual_target}')

                    primary_display_language = (
                        actual_target if primary_should_translate else source_lang
                    )
                    display_translated_text = get_display_translation_text(
                        translated_text,
                        primary_display_language,
                    )
                    print(f'主译文：{display_translated_text}')

                    secondary_display_translated_text = None
                    if use_secondary_output and actual_secondary_target is not None:
                        print(f'第二目标语言：{actual_secondary_target}')
                        secondary_display_language = (
                            actual_secondary_target if secondary_should_translate else source_lang
                        )
                        secondary_display_translated_text = get_display_translation_text(
                            secondary_translated_text,
                            secondary_display_language,
                        )
                        print(f'第二译文：{secondary_display_translated_text}')

                    if use_secondary_output and secondary_display_translated_text is not None:
                        display_text = build_dual_output_display(
                            display_translated_text,
                            secondary_display_translated_text,
                            actual_target,
                            actual_secondary_target,
                        )
                    else:
                        show_tag = primary_should_translate and getattr(
                            config, 'SHOW_ORIGINAL_AND_LANG_TAG', True,
                        )
                        if show_tag:
                            display_text = _speak_bilingual_display(
                                language_code_for_osc_tag(source_lang),
                                language_code_for_osc_tag(actual_target),
                                display_translated_text,
                                display_source_text,
                            )
                        else:
                            display_text = str(display_translated_text)

        if display_text is None:
            return

        osc_text = display_text
        if is_translated:
            osc_text = self._filter_error_lines_for_osc(
                display_text,
                primary_raw_text=translated_text if primary_should_translate else None,
                primary_display_text=display_translated_text,
                primary_language=(
                    actual_target if primary_should_translate else source_lang
                ) if actual_target is not None else None,
                secondary_raw_text=(
                    secondary_translated_text
                    if use_secondary_output and secondary_should_translate
                    else None
                ),
                secondary_display_text=secondary_display_translated_text,
                secondary_language=(
                    actual_secondary_target if secondary_should_translate else source_lang
                ) if use_secondary_output else None,
            )

        if is_translated:
            if use_secondary_output and secondary_display_translated_text is not None:
                self._update_final_subtitles(
                    display_source_text,
                    str(display_translated_text),
                    str(secondary_display_translated_text),
                    ongoing=is_ongoing,
                    subtitle_group=subtitle_group,
                    subtitle_index=subtitle_index,
                )
            else:
                self._update_final_subtitles(
                    display_source_text,
                    str(display_translated_text),
                    ongoing=is_ongoing,
                    subtitle_group=subtitle_group,
                    subtitle_index=subtitle_index,
                )

        _should_send = (not is_ongoing) or should_output_partial_results(
            s.current_asr_backend,
        )

        if self.loop:
            if is_ongoing:
                # 中间结果的终端打印 + OSC 发送由消抖处理；这里只负责按需设置 typing 状态
                if not _should_send and should_set_typing_started:
                    asyncio.run_coroutine_threadsafe(
                        osc_manager.set_typing(True),
                        self.loop,
                    )
            elif _should_send:
                if osc_text:
                    asyncio.run_coroutine_threadsafe(
                        osc_manager.send_text(osc_text, ongoing=is_ongoing),
                        self.loop,
                    )
            elif should_set_typing_started:
                asyncio.run_coroutine_threadsafe(
                    osc_manager.set_typing(True),
                    self.loop,
                )
        else:
            print('[OSC] Warning: Event loop not set, cannot send OSC message.')

        if primary_translated and config.ENABLE_REVERSE_TRANSLATION:
            reverse_translated_text = reverse_translation(
                s.backwards_translator, translated_text, actual_target, normalized_source,
            )
            if reverse_translated_text is not None:
                self._update_final_reverse_subtitles(
                    str(reverse_translated_text),
                    subtitle_group=subtitle_group,
                    subtitle_index=subtitle_index,
                )
