"""
Translation pipeline – backend registry, factory, and high-level helpers.

Everything in this module accepts a ``TranslationConfig`` (or individual
parameters) instead of importing a global ``config`` module, making it
suitable for reuse outside of the original host application.
"""
from __future__ import annotations

import hashlib
import logging
from typing import Optional

from ._config import TranslationConfig
from .api.base import BaseTranslationAPI
from .api.deepl import DeepLAPI
from .api.google_dictionary import GoogleDictionaryAPI
from .api.google_web import GoogleWebAPI
from .api.hymt2 import HyMT2API
from .api.openrouter import OpenRouterAPI, OpenRouterStreamingAPI
from .api.qwen_mt import QwenMTAPI
from .core.context_aware import ContextAwareTranslator
from terminology_manager import get_terminology_manager

logger = logging.getLogger(__name__)

# ── API class registry ────────────────────────────────────────────────

TRANSLATION_API_CLASS_REGISTRY: dict[str, type[BaseTranslationAPI]] = {
    "google_web": GoogleWebAPI,
    "google_dictionary": GoogleDictionaryAPI,
    "openrouter": OpenRouterAPI,
    "openrouter_streaming": OpenRouterStreamingAPI,
    "openrouter_streaming_deepl_hybrid": OpenRouterStreamingAPI,
    "deepl": DeepLAPI,
    "qwen_mt": QwenMTAPI,
    "hymt2": HyMT2API,
}

DEFAULT_API_TYPE = "openrouter_streaming"

TRANSLATOR_CONTEXT_ATTRS = (
    "translator",
    "secondary_translator",
    "backwards_translator",
    "deepl_fallback_translator",
    "secondary_deepl_fallback_translator",
)

# 翻译器实例属性 → state 上对应翻译 API 属性的映射
_TRANSLATOR_API_ATTRS = {
    "translator": "translation_api",
    "secondary_translator": "secondary_translation_api",
    "backwards_translator": "backwards_translation_api",
    "deepl_fallback_translator": "deepl_fallback_translation_api",
    "secondary_deepl_fallback_translator": "secondary_deepl_fallback_translation_api",
}

SECONDARY_TRANSLATOR_ATTRS = (
    "secondary_translator",
    "secondary_deepl_fallback_translator",
)


# ── Helpers ───────────────────────────────────────────────────────────

def _normalize_optional_language_code(language: Optional[str]) -> Optional[str]:
    if language is None:
        return None
    normalized = str(language).strip()
    return normalized or None


def is_streaming_translation_mode(api_type: str) -> bool:
    return api_type in (
        "openrouter_streaming",
        "openrouter_streaming_deepl_hybrid",
        "hymt2",
    )


def is_streaming_deepl_hybrid_mode(api_type: str) -> bool:
    return api_type == "openrouter_streaming_deepl_hybrid"


def _get_api_class(api_type: str) -> type[BaseTranslationAPI]:
    return TRANSLATION_API_CLASS_REGISTRY.get(
        api_type,
        TRANSLATION_API_CLASS_REGISTRY[DEFAULT_API_TYPE],
    )


def _secret_fingerprint(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    normalized = str(value)
    if not normalized:
        return ""
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _primary_config_signature(cfg: TranslationConfig) -> tuple:
    api_type = cfg.translation_api_type
    signature = [
        ("api_type", api_type),
        ("target_language", cfg.target_language),
        ("context_size", cfg.translation_context_size),
        ("context_aware", cfg.translation_context_aware),
        ("proxy_url", cfg.proxy_url),
        ("translate_partial_results", cfg.translate_partial_results),
    ]

    if api_type in (
        "openrouter",
        "openrouter_streaming",
        "openrouter_streaming_deepl_hybrid",
    ):
        signature.extend(
            [
                ("llm_base_url", cfg.llm_base_url),
                ("llm_model", cfg.llm_model),
                ("llm_api_key", _secret_fingerprint(cfg.llm_api_key)),
                ("openai_api_key", _secret_fingerprint(cfg.openai_api_key)),
                ("llm_temperature", cfg.llm_temperature),
                ("llm_timeout", cfg.llm_timeout),
                ("llm_max_retries", cfg.llm_max_retries),
                ("llm_formality", cfg.llm_formality),
                ("llm_style", cfg.llm_style),
                ("llm_extra_body_json", cfg.llm_extra_body_json),
                ("llm_parallel_fastest_mode", cfg.llm_parallel_fastest_mode),
            ]
        )

    if api_type in ("deepl", "openrouter_streaming_deepl_hybrid"):
        signature.extend(
            [
                ("deepl_api_key", _secret_fingerprint(cfg.deepl_api_key)),
                ("deepl_formality", cfg.deepl_formality),
            ]
        )

    if api_type == "qwen_mt":
        signature.extend(
            [
                ("dashscope_api_key", _secret_fingerprint(cfg.dashscope_api_key)),
                ("use_international_endpoint", cfg.use_international_endpoint),
            ]
        )

    if api_type == "hymt2":
        signature.extend(
            [
                ("hymt2_backend", cfg.hymt2_backend),
                ("hymt2_local_device", cfg.hymt2_local_device),
                ("hymt2_websocket_url", cfg.hymt2_websocket_url),
                ("hymt2_timeout", cfg.hymt2_timeout),
                ("hymt2_max_retries", cfg.hymt2_max_retries),
            ]
        )

    return tuple(signature)


def clear_translation_contexts(
    state,
    attributes: Optional[tuple[str, ...]] = None,
) -> int:
    """Clear accumulated context buffers from translator instances on *state*."""
    cleared = 0
    seen: set[int] = set()
    for attr in attributes or TRANSLATOR_CONTEXT_ATTRS:
        translator = getattr(state, attr, None)
        if translator is None:
            continue
        translator_id = id(translator)
        if translator_id in seen:
            continue
        seen.add(translator_id)
        clear = getattr(translator, "clear_contexts", None)
        if callable(clear):
            clear()
            cleared += 1

    # 同时重置各翻译 API 实例的进行中句子修订链（如 Hy-MT2 的 WebSocket 会话）
    seen_apis: set[int] = set()
    for attr in TRANSLATOR_CONTEXT_ATTRS:
        translator = getattr(state, attr, None)
        api = getattr(translator, "translation_api", None)
        if api is None:
            continue
        # 仅对真正实现了 reset_session 的 API 生效（避免误把 mock 的任意属性当方法）
        if not hasattr(type(api), "reset_session"):
            continue
        api_id = id(api)
        if api_id in seen_apis:
            continue
        seen_apis.add(api_id)
        reset = getattr(api, "reset_session", None)
        if callable(reset):
            reset()
            cleared += 1
    return cleared


def _iter_state_apis(state, attributes: Optional[tuple[str, ...]] = None):
    """按 *attributes*（翻译器属性名）遍历 state 上对应的翻译 API 实例（去重）。"""
    seen: set[int] = set()
    for attr in attributes or TRANSLATOR_CONTEXT_ATTRS:
        api_attr = _TRANSLATOR_API_ATTRS.get(attr)
        api = getattr(state, api_attr, None) if api_attr else None
        if api is None or id(api) in seen:
            continue
        seen.add(id(api))
        yield api


def release_local_engines(
    state,
    attributes: Optional[tuple[str, ...]] = None,
) -> int:
    """释放 *state* 上各翻译器持有的本地模型引用（如 Hy-MT2 进程内 GGUF 引擎）。

    引用计数归零时模型才会真正卸载（释放内存/显存）；主/次翻译器共享同一
    实例时，需全部释放后才卸载。返回实际释放的引用数。
    """
    released = 0
    for api in _iter_state_apis(state, attributes):
        unload = getattr(api, "unload_local_engine", None)
        if not callable(unload):
            continue
        try:
            if unload():
                released += 1
        except Exception as e:
            logger.warning("释放本地翻译模型失败: %s", e)
    return released


def _api_still_attached(state, api) -> bool:
    """判断 *api* 是否仍是 *state* 上当前使用的翻译 API 实例。"""
    for attr in TRANSLATOR_CONTEXT_ATTRS:
        api_attr = _TRANSLATOR_API_ATTRS.get(attr)
        if api_attr and getattr(state, api_attr, None) is api:
            return True
    return False


def prewarm_local_engines(state) -> int:
    """立即加载 *state* 上各翻译器需要的本地模型（幂等，已加载则跳过）。

    返回取得本地引擎的翻译器数量；单引擎加载失败仅告警不抛异常，
    失败后由首次翻译请求重试（懒加载兜底）。
    加载耗时数秒，期间若发生配置热重载替换了翻译实例，则立即释放
    刚取得的引用，避免旧实例持有的模型引用泄漏。
    """
    loaded = 0
    for api in _iter_state_apis(state):
        load = getattr(api, "load_local_engine", None)
        if not callable(load):
            continue
        try:
            if not load():
                continue
        except Exception as e:
            logger.warning("预加载本地翻译模型失败（首次翻译时将重试）: %s", e)
            continue
        if not _api_still_attached(state, api):
            try:
                api.unload_local_engine()
            except Exception:
                pass
            continue
        loaded += 1
    return loaded


# ── Factory ───────────────────────────────────────────────────────────

def _build_api(api_class: type[BaseTranslationAPI], cfg: TranslationConfig) -> BaseTranslationAPI:
    """Instantiate a translation API backend from its class and config."""
    kwargs: dict = {}

    # Common: proxy
    if cfg.proxy_url:
        kwargs["proxy_url"] = cfg.proxy_url

    if issubclass(api_class, DeepLAPI):
        kwargs["api_key"] = cfg.deepl_api_key
        kwargs["formality"] = cfg.deepl_formality

    elif issubclass(api_class, (OpenRouterAPI, OpenRouterStreamingAPI)):
        kwargs["base_url"] = cfg.llm_base_url
        kwargs["model"] = cfg.llm_model
        kwargs["api_key"] = cfg.llm_api_key or cfg.openai_api_key
        kwargs["temperature"] = cfg.llm_temperature
        kwargs["timeout"] = cfg.llm_timeout
        kwargs["max_retries"] = cfg.llm_max_retries
        kwargs["formality"] = cfg.llm_formality
        kwargs["style"] = cfg.llm_style
        kwargs["extra_body_json"] = cfg.llm_extra_body_json
        kwargs["parallel_fastest_mode"] = cfg.llm_parallel_fastest_mode
        kwargs["app_url"] = cfg.llm_app_url
        kwargs["app_title"] = cfg.llm_app_title

    elif issubclass(api_class, QwenMTAPI):
        kwargs["api_key"] = cfg.dashscope_api_key
        kwargs["use_international"] = cfg.use_international_endpoint

    elif issubclass(api_class, HyMT2API):
        kwargs["backend"] = cfg.hymt2_backend
        kwargs["local_device"] = cfg.hymt2_local_device
        kwargs["websocket_url"] = cfg.hymt2_websocket_url
        kwargs["timeout"] = cfg.hymt2_timeout
        kwargs["max_retries"] = cfg.hymt2_max_retries

    elif issubclass(api_class, GoogleDictionaryAPI):
        kwargs["proxy_url"] = cfg.proxy_url

    elif issubclass(api_class, GoogleWebAPI):
        kwargs["proxy_url"] = cfg.proxy_url

    return api_class(**kwargs)


def _build_context_translator(
    api_class: type[BaseTranslationAPI],
    target_language: str,
    cfg: TranslationConfig,
    terminology_manager=None,
) -> tuple[BaseTranslationAPI, ContextAwareTranslator]:
    api_instance = _build_api(api_class, cfg)
    translator = ContextAwareTranslator(
        translation_api=api_instance,
        max_context_size=cfg.translation_context_size,
        target_language=target_language,
        context_aware=cfg.translation_context_aware,
        terminology_manager=terminology_manager if cfg.terminology_enabled else None,
    )
    return api_instance, translator


# ── State helpers (for host-app state objects) ────────────────────────

def _is_primary_config_changed(state, cfg: TranslationConfig) -> bool:
    signature = _primary_config_signature(cfg)
    current_signature = getattr(state, "_primary_translation_config_signature", None)
    if current_signature is not None:
        return signature != current_signature

    return (
        cfg.translation_api_type != getattr(state, "translation_api_type", None)
        or cfg.target_language != getattr(state, "target_language", None)
        or cfg.translate_partial_results != getattr(state, "_last_translate_partial_results", None)
        or cfg.translation_context_size != getattr(state, "_last_translation_context_size", None)
        or cfg.translation_context_aware != getattr(state, "_last_translation_context_aware", None)
        or cfg.llm_base_url != getattr(state, "_last_llm_base_url", None)
        or cfg.llm_model != getattr(state, "_last_llm_model", None)
        or _secret_fingerprint(cfg.llm_api_key) != getattr(state, "_last_llm_api_key_fingerprint", None)
        or _secret_fingerprint(cfg.openai_api_key) != getattr(state, "_last_openai_api_key_fingerprint", None)
        or cfg.llm_temperature != getattr(state, "_last_llm_temperature", None)
        or cfg.llm_timeout != getattr(state, "_last_llm_timeout", None)
        or cfg.llm_max_retries != getattr(state, "_last_llm_max_retries", None)
        or cfg.llm_formality != getattr(state, "_last_llm_formality", None)
        or cfg.llm_style != getattr(state, "_last_llm_style", None)
        or cfg.llm_extra_body_json != getattr(state, "_last_llm_extra_body_json", None)
        or cfg.deepl_formality != getattr(state, "_last_deepl_formality", None)
        or _secret_fingerprint(cfg.deepl_api_key) != getattr(state, "_last_deepl_api_key_fingerprint", None)
        or _secret_fingerprint(cfg.dashscope_api_key) != getattr(state, "_last_dashscope_api_key_fingerprint", None)
        or cfg.use_international_endpoint != getattr(state, "_last_use_international_endpoint", None)
        or cfg.llm_parallel_fastest_mode != getattr(
            state, "_last_parallel_fastest_mode", None
        )
        or getattr(state, "_last_hymt2_backend", None) != cfg.hymt2_backend
        or getattr(state, "_last_hymt2_local_device", None) != cfg.hymt2_local_device
        or getattr(state, "_last_hymt2_websocket_url", None) != cfg.hymt2_websocket_url
        or getattr(state, "_last_hymt2_timeout", None) != cfg.hymt2_timeout
        or getattr(state, "_last_hymt2_max_retries", None) != cfg.hymt2_max_retries
    )


def ensure_secondary_translator(
    state,
    target_language: Optional[str],
    cfg: Optional[TranslationConfig] = None,
) -> bool:
    """Ensure a secondary translator exists for *target_language*.

    Returns ``True`` if a translator is ready, ``False`` otherwise.
    ``state`` is any object with ``secondary_translator``,
    ``secondary_target_language``, etc. attributes.
    """
    if not target_language:
        release_local_engines(state, SECONDARY_TRANSLATOR_ATTRS)
        state.secondary_translation_api = None
        state.secondary_translator = None
        state.secondary_deepl_fallback_translation_api = None
        state.secondary_deepl_fallback_translator = None
        state.secondary_target_language = None
        return False

    if (
        state.secondary_translator is not None
        and state.secondary_target_language == target_language
    ):
        return True

    release_local_engines(state, SECONDARY_TRANSLATOR_ATTRS)
    state.secondary_translation_api = None
    state.secondary_translator = None
    state.secondary_deepl_fallback_translation_api = None
    state.secondary_deepl_fallback_translator = None

    if cfg is None:
        cfg = getattr(state, "_translation_config", None)
    if cfg is None:
        cfg = TranslationConfig()

    api_class = _get_api_class(cfg.translation_api_type)
    tm = get_terminology_manager()
    state.secondary_translation_api, state.secondary_translator = _build_context_translator(
        api_class, target_language, cfg, tm,
    )
    if is_streaming_deepl_hybrid_mode(cfg.translation_api_type):
        try:
            (
                state.secondary_deepl_fallback_translation_api,
                state.secondary_deepl_fallback_translator,
            ) = _build_context_translator(DeepLAPI, target_language, cfg)
        except Exception as e:
            logger.warning("DeepL secondary init failed: %s", e)

    state.secondary_target_language = target_language
    logger.info("Secondary translator created: %s", target_language)
    return True


def reinitialize_translator(state, cfg: TranslationConfig) -> None:
    """(Re)initialise all translator instances on *state* from *cfg*."""
    if cfg.translation_api_type in (
        "openrouter_streaming",
        "openrouter_streaming_deepl_hybrid",
    ):
        cfg.translate_partial_results = True

    clear_translation_contexts(state)
    # 先释放旧翻译器持有的本地模型引用（避免新旧引擎内存叠加），
    # 再构建新翻译器；新引擎由宿主调用 prewarm_local_engines 立即加载。
    release_local_engines(state)
    api_class = _get_api_class(cfg.translation_api_type)
    tm = get_terminology_manager()

    # Primary
    state.translation_api, state.translator = _build_context_translator(
        api_class, cfg.target_language, cfg, tm,
    )

    # Secondary
    state.secondary_translation_api = None
    state.secondary_translator = None
    secondary_target = _normalize_optional_language_code(cfg.secondary_target_language)
    if secondary_target:
        state.secondary_translation_api, state.secondary_translator = _build_context_translator(
            api_class, secondary_target, cfg, tm,
        )

    # Backwards (always Google Dictionary)
    state.backwards_translation_api = _build_api(GoogleDictionaryAPI, cfg)
    state.backwards_translator = ContextAwareTranslator(
        translation_api=state.backwards_translation_api,
        api_name="GoogleDictionary",
        max_context_size=6,
        target_language="en",
        context_aware=False,
    )
    state.backwards_translator.is_reverse = True

    # DeepL fallback (hybrid mode only)
    state.deepl_fallback_translation_api = None
    state.deepl_fallback_translator = None
    state.secondary_deepl_fallback_translation_api = None
    state.secondary_deepl_fallback_translator = None
    if is_streaming_deepl_hybrid_mode(cfg.translation_api_type):
        try:
            state.deepl_fallback_translation_api, state.deepl_fallback_translator = (
                _build_context_translator(DeepLAPI, cfg.target_language, cfg, tm)
            )
            if secondary_target:
                (
                    state.secondary_deepl_fallback_translation_api,
                    state.secondary_deepl_fallback_translator,
                ) = _build_context_translator(DeepLAPI, secondary_target, cfg, tm)
        except Exception as e:
            logger.warning("DeepL fallback init failed: %s", e)

    state.translation_api_type = cfg.translation_api_type
    state.target_language = cfg.target_language
    state.secondary_target_language = secondary_target
    state._translation_config = cfg
    state._primary_translation_config_signature = _primary_config_signature(cfg)
    state._last_translate_partial_results = cfg.translate_partial_results
    state._last_translation_context_size = cfg.translation_context_size
    state._last_translation_context_aware = cfg.translation_context_aware
    state._last_llm_base_url = cfg.llm_base_url
    state._last_llm_model = cfg.llm_model
    state._last_llm_api_key_fingerprint = _secret_fingerprint(cfg.llm_api_key)
    state._last_openai_api_key_fingerprint = _secret_fingerprint(cfg.openai_api_key)
    state._last_llm_temperature = cfg.llm_temperature
    state._last_llm_timeout = cfg.llm_timeout
    state._last_llm_max_retries = cfg.llm_max_retries
    state._last_llm_formality = cfg.llm_formality
    state._last_llm_style = cfg.llm_style
    state._last_llm_extra_body_json = cfg.llm_extra_body_json
    state._last_deepl_formality = cfg.deepl_formality
    state._last_deepl_api_key_fingerprint = _secret_fingerprint(cfg.deepl_api_key)
    state._last_dashscope_api_key_fingerprint = _secret_fingerprint(cfg.dashscope_api_key)
    state._last_use_international_endpoint = cfg.use_international_endpoint
    state._last_parallel_fastest_mode = cfg.llm_parallel_fastest_mode
    state._last_hymt2_backend = cfg.hymt2_backend
    state._last_hymt2_local_device = cfg.hymt2_local_device
    state._last_hymt2_websocket_url = cfg.hymt2_websocket_url
    state._last_hymt2_timeout = cfg.hymt2_timeout
    state._last_hymt2_max_retries = cfg.hymt2_max_retries


def update_secondary_translator(state, cfg: TranslationConfig) -> None:
    """Check and update the secondary translator if the config changed."""
    new_secondary = _normalize_optional_language_code(cfg.secondary_target_language)
    current_secondary = getattr(state, "secondary_target_language", None)
    if new_secondary == current_secondary:
        state._translation_config = cfg
        return

    clear_translation_contexts(state, SECONDARY_TRANSLATOR_ATTRS)
    release_local_engines(state, SECONDARY_TRANSLATOR_ATTRS)
    state.secondary_translation_api = None
    state.secondary_translator = None
    state.secondary_deepl_fallback_translation_api = None
    state.secondary_deepl_fallback_translator = None

    if new_secondary:
        api_class = _get_api_class(cfg.translation_api_type)
        state.secondary_translation_api, state.secondary_translator = _build_context_translator(
            api_class, new_secondary, cfg,
        )
        if is_streaming_deepl_hybrid_mode(cfg.translation_api_type):
            try:
                (
                    state.secondary_deepl_fallback_translation_api,
                    state.secondary_deepl_fallback_translator,
                ) = _build_context_translator(DeepLAPI, new_secondary, cfg)
            except Exception as e:
                logger.warning("DeepL secondary update failed: %s", e)

    state.secondary_target_language = new_secondary
    state._translation_config = cfg
    logger.info("Secondary translator updated: %s -> %s", current_secondary, new_secondary)


# ── Translation execution ─────────────────────────────────────────────

def translate_with_backend(
    translator_instance: ContextAwareTranslator,
    deepl_translator_instance: Optional[ContextAwareTranslator],
    text: str,
    target_language: str,
    previous_translation: Optional[str] = None,
    prefer_deepl: bool = False,
    previous_source_text: Optional[str] = None,
    detected_source_language: Optional[str] = None,
    source_language: str = "auto",
    context_prefix: str = "",
    record_history: bool = True,
) -> str:
    """Translate *text* with optional DeepL-first fallback."""
    translate_kwargs = {
        "source_language": source_language,
        "target_language": target_language,
        "context_prefix": context_prefix,
        "is_partial": False,
        "record_history": record_history,
    }
    if previous_translation is not None:
        translate_kwargs["previous_translation"] = previous_translation
    if previous_source_text is not None:
        translate_kwargs["previous_source_text"] = previous_source_text
    if detected_source_language is not None:
        translate_kwargs["detected_source_language"] = detected_source_language

    if prefer_deepl and deepl_translator_instance is not None:
        result = deepl_translator_instance.translate(text, **translate_kwargs)
        if result and not result.startswith("[ERROR]"):
            return result

    return translator_instance.translate(text, **translate_kwargs)


def reverse_translation(
    backwards_translator: ContextAwareTranslator,
    translated_text: str,
    source_language: str,
    target_language: str,
) -> Optional[str]:
    """Reverse-translate the result (e.g. for verification display)."""
    text = str(translated_text or "").strip()
    if not text or text.startswith("[ERROR]"):
        return None
    try:
        result = backwards_translator.translate(
            text,
            source_language=source_language,
            target_language=target_language,
        )
        if isinstance(result, str) and result.startswith("[ERROR]"):
            logger.warning("Reverse translation failed: %s", result)
            return None
        return result
    except Exception as e:
        logger.warning("Reverse translation failed: %s", e)
        return None
