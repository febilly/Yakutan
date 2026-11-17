"""
Web UI for VRChat Translator
提供配置管理和服务控制的Web界面
"""
import asyncio
import ctypes
import json
import threading
import time
import logging
import traceback
from ctypes import wintypes
from typing import List, Optional
from urllib.parse import urlencode
from flask import Flask, Response, render_template, jsonify, request
from flask_cors import CORS
import sys
import os

# 添加父目录到路径以导入config和main
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from audio_runtime_guard import hold_portaudio
from audio_devices import audio_devices, MicrophoneSelectionError
from microphone_meter import microphone_meters
from error_reporting import asr_backend_key, clear_errors, describe_exception, get_last_error, get_recent_errors, record_error
from text_processor import sanitize_text_fancy_style
from udp_port_check import (
    get_non_vrchat_udp_port_occupants,
    get_vrchat_udp_port_occupants,
    is_vrchat_running,
)
from vrcx_context_bridge import (
    build_console_script,
    get_status as get_vrcx_bridge_status,
    store_payload as store_vrcx_context_payload,
)
from vrchat_scene import get_scene_tracker
try:
    from local_inference import (
        LOCAL_INFERENCE_DISPLAY_NAMES,
        LOCAL_INFERENCE_ENGINES,
        LOCAL_MT_ENGINES,
        get_local_inference_features,
        is_local_inference_build_enabled,
        is_local_inference_ui_enabled,
    )
    from local_inference.model_manager import download_asr as download_local_inference_model
    from local_inference.model_manager import (
        download_hymt2,
        download_silero,
        get_all_local_models_status,
        get_engine_status,
        get_hymt2_status,
        is_silero_cached,
    )
except ImportError:  # pragma: no cover
    LOCAL_INFERENCE_ENGINES = ()
    LOCAL_MT_ENGINES = ()
    LOCAL_INFERENCE_DISPLAY_NAMES = {}

    def get_local_inference_features():
        return {
            'local_inference_build_enabled': False,
            'local_inference_ui_enabled': False,
            'engines': {},
        }

    def is_local_inference_build_enabled():
        return False

    def is_local_inference_ui_enabled():
        return False

    def download_silero(*args, **kwargs):
        raise RuntimeError('Local inference runtime unavailable')

    def is_silero_cached():
        return False

    def download_local_inference_model(*args, **kwargs):
        raise RuntimeError('Local inference runtime unavailable')

    def download_hymt2(*args, **kwargs):
        raise RuntimeError('Local inference runtime unavailable')

    def get_engine_status(*args, **kwargs):
        raise RuntimeError('Local inference runtime unavailable')

    def get_hymt2_status(*args, **kwargs):
        raise RuntimeError('Local inference runtime unavailable')

    def get_all_local_models_status(*args, **kwargs):
        raise RuntimeError('Local inference runtime unavailable')
from resource_path import get_resource_path

# 配置Flask使用正确的模板和静态文件路径
template_folder = get_resource_path('ui/templates')
static_folder = get_resource_path('ui/static')

app = Flask(__name__, 
            template_folder=template_folder,
            static_folder=static_folder)
app.config['TEMPLATES_AUTO_RELOAD'] = True
CORS(app)

VALID_LLM_TRANSLATION_FORMALITY = ('low', 'medium', 'high')
VALID_LLM_TRANSLATION_STYLE = ('standard', 'light')
DEFAULT_LLM_TRANSLATION_FORMALITY = 'medium'
DEFAULT_LLM_TRANSLATION_STYLE = 'standard'

def _sanitize_llm_translation_formality(value: Optional[str]) -> str:
    normalized = str(value or DEFAULT_LLM_TRANSLATION_FORMALITY).strip().lower()
    if normalized not in VALID_LLM_TRANSLATION_FORMALITY:
        return DEFAULT_LLM_TRANSLATION_FORMALITY
    return normalized


def _sanitize_llm_translation_style(value: Optional[str]) -> str:
    normalized = str(value or DEFAULT_LLM_TRANSLATION_STYLE).strip().lower()
    if normalized not in VALID_LLM_TRANSLATION_STYLE:
        return DEFAULT_LLM_TRANSLATION_STYLE
    return normalized


# 禁用Flask的请求日志
log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)

# 全局状态
service_status = {
    'lifecycle': 'stopped',
    'running': False,
    'recognition_active': False,
    'backend': config.PREFERRED_ASR_BACKEND
}
service_status_lock = threading.Lock()

service_thread: Optional[threading.Thread] = None
service_loop: Optional[asyncio.AbstractEventLoop] = None
stop_event: Optional[asyncio.Event] = None
local_inference_download_state = {
    'running': False,
    'engine': None,
    'status': '',
    'error': None,
    # 进度：stage 是当前正在下载/解压的文件，percent 在拿不到总长度时为 None（前端画不确定态）
    'stage': None,
    'downloaded_bytes': 0,
    'total_bytes': None,
    'percent': None,
}
local_inference_download_lock = threading.Lock()


def _snapshot_service_status() -> dict:
    with service_status_lock:
        return dict(service_status)


def _set_service_status(
    *,
    lifecycle: Optional[str] = None,
    recognition_active: Optional[bool] = None,
    backend: Optional[str] = None,
) -> dict:
    with service_status_lock:
        if lifecycle is not None:
            service_status['lifecycle'] = lifecycle
            service_status['running'] = lifecycle == 'running'
            if lifecycle != 'running' and recognition_active is None:
                service_status['recognition_active'] = False
        if recognition_active is not None:
            service_status['recognition_active'] = bool(recognition_active)
        if backend is not None:
            service_status['backend'] = backend
        return dict(service_status)


def _get_service_lifecycle() -> str:
    with service_status_lock:
        return str(service_status.get('lifecycle') or 'stopped')


def _is_service_active() -> bool:
    return _get_service_lifecycle() in {'starting', 'running', 'stopping'}


RUNTIME_CREDENTIAL_FIELDS = {
    'dashscope': 'DASHSCOPE_API_KEY',
    'deepl': 'DEEPL_API_KEY',
    'llm': 'LLM_API_KEY',
    'soniox': 'SONIOX_API_KEY',
    'doubao': 'DOUBAO_API_KEY',
}


def update_runtime_credentials(api_keys: Optional[dict]) -> None:
    """Update browser-managed credentials in process memory only."""
    if not isinstance(api_keys, dict):
        return
    for field_name, config_attr in RUNTIME_CREDENTIAL_FIELDS.items():
        if field_name in api_keys:
            setattr(config, config_attr, str(api_keys[field_name] or '').strip())


def _snapshot_runtime_config() -> dict:
    """Capture mutable process configuration for transactional updates."""
    return {
        name: value
        for name, value in vars(config).items()
        if name.isupper()
    }


def _restore_runtime_config(snapshot: dict) -> None:
    for name, value in snapshot.items():
        setattr(config, name, value)
    try:
        from app_state import get_smart_selector
        from streaming_translation import config_from_module
        get_smart_selector().reload_config(config_from_module(config))
    except Exception:
        # Rollback of the authoritative config must not be masked by an
        # optional runtime consumer that has not been initialized yet.
        pass


def _get_feature_flags() -> dict:
    return get_local_inference_features()


def _local_inference_config_dict() -> dict:
    return {
        'engine': getattr(config, 'LOCAL_INFERENCE_ENGINE', 'sensevoice'),
        'backend': config.sanitize_local_inference_backend(
            getattr(config, 'LOCAL_INFERENCE_BACKEND', 'local')
        ),
        'server_url': getattr(config, 'LOCAL_INFERENCE_SERVER_URL', ''),
        'device': config.sanitize_local_device(getattr(config, 'LOCAL_INFERENCE_DEVICE', 'auto')),
        'encoder_device': config.sanitize_qwen_encoder_device(
            getattr(config, 'LOCAL_QWEN_ENCODER_DEVICE', 'auto')
        ),
        # 注：两个模型各自的显存占用走 /api/features（那是模型固有属性，不是设置，
        # 而设置会经 localStorage 回灌、丢掉未知字段）
        'incremental_asr': getattr(config, 'LOCAL_INCREMENTAL_ASR', True),
        # 对外接口用秒（内部配置 LOCAL_INCREMENTAL_TRIGGER_SILENCE_MS 为毫秒）
        'incremental_trigger_silence': int(getattr(
            config, 'LOCAL_INCREMENTAL_TRIGGER_SILENCE_MS', 10)) / 1000,
        'incremental_min_interval': getattr(
            config, 'LOCAL_INCREMENTAL_MIN_UPDATE_INTERVAL', 0.3,
        ),
        'incremental_fallback_interval': getattr(
            config, 'LOCAL_INCREMENTAL_MAX_UPDATE_INTERVAL', 4.0,
        ),
    }


def _vad_config_dict() -> dict:
    return {
        'enabled': bool(getattr(config, 'VAD_ENABLED', True)),
        'mode': getattr(config, 'LOCAL_VAD_MODE', 'silero'),
        'threshold': getattr(config, 'LOCAL_VAD_THRESHOLD', 0.50),
        'min_speech_duration': getattr(config, 'LOCAL_VAD_MIN_SPEECH_DURATION', 1.0),
        'max_speech_duration': getattr(config, 'LOCAL_VAD_MAX_SPEECH_DURATION', 30.0),
        'silence_duration': getattr(config, 'LOCAL_VAD_SILENCE_DURATION', 0.8),
        'pre_speech_duration': getattr(config, 'VAD_PRE_SPEECH_DURATION', 0.5),
    }


def _osc_udp_port() -> int:
    """与游戏接收 OSC 的端口一致，用于占用检测；优先使用 OSC_SEND_TARGET_PORT。"""
    try:
        p = int(
            getattr(config, "OSC_SEND_TARGET_PORT", None)
            or getattr(config, "OSC_SERVER_PORT", 9000)
            or 9000
        )
        return max(1, min(65535, p))
    except (TypeError, ValueError):
        return 9000


def _osc_udp_port_status_payload() -> dict:
    """本机 OSC 目标 UDP 端口占用情况（供独立检测接口与启动前校验）。"""
    port = _osc_udp_port()
    if bool(getattr(config, 'OSC_COMPAT_MODE', False)):
        return {
            "osc_udp_port": port,
            "udp_port_conflicts": [],
            "port_clear": True,
            "skipped_due_to_compat_mode": True,
            "vrchat_udp_port_occupants": [],
            "vrchat_osc_listening": True,
        }
    conflicts = get_non_vrchat_udp_port_occupants(port)
    vrchat_occupants = get_vrchat_udp_port_occupants(port)
    return {
        "osc_udp_port": port,
        "udp_port_conflicts": conflicts,
        "port_clear": len(conflicts) == 0,
        "skipped_due_to_compat_mode": False,
        "vrchat_udp_port_occupants": vrchat_occupants,
        "vrchat_osc_listening": len(vrchat_occupants) > 0,
    }


def _vrchat_osc_warning_payload(udp_status: Optional[dict] = None) -> dict:
    """VRChat 未监听 OSC 目标 UDP 端口时返回非阻断启动提示。

    进一步用 VRChat 自己的 OSCQuery 服务区分三种情况：游戏没开、游戏开着但没打开 OSC、
    OSC 开着但实际端口和我们配置的发送端口对不上。
    """
    if bool(getattr(config, 'OSC_COMPAT_MODE', False)):
        return {
            'vrchat_osc_warning_message_id': None,
            'vrchat_osc_warning_message': '',
        }
    status = udp_status if udp_status is not None else _osc_udp_port_status_payload()
    if bool(status.get('vrchat_osc_listening', False)):
        return {
            'vrchat_osc_warning_message_id': None,
            'vrchat_osc_warning_message': '',
        }

    port = status.get('osc_udp_port', _osc_udp_port())
    payload = {
        'vrchat_osc_listening': False,
        'osc_udp_port': port,
        'vrchat_udp_port_occupants': status.get('vrchat_udp_port_occupants', []),
        'vrchat_process_running': False,
        'vrchat_oscquery_detected': False,
        'vrchat_osc_actual_port': None,
    }

    if not is_vrchat_running():
        payload.update({
            'vrchat_osc_warning_message_id': 'msg.vrchatOscNotListeningWarning',
            'vrchat_osc_warning_message': (
                f'未检测到 VRChat 正在监听本机 UDP {port} 端口。'
                '您可能未启动游戏，或未开启 OSC 端口。'
                '如需开启，请在游戏轮盘菜单的 Options（选项）里的 OSC 中打开开关。'
            ),
        })
        return payload

    payload['vrchat_process_running'] = True

    try:
        from osc_manager import osc_manager
        oscquery = osc_manager.inspect_vrchat_oscquery(timeout=2.0)
    except Exception as exc:
        print(f'[UI] VRChat OSCQuery inspection failed: {exc}')
        oscquery = {'detected': False, 'osc_port': None}

    payload['vrchat_oscquery_detected'] = bool(oscquery.get('detected'))
    actual_port = oscquery.get('osc_port')

    if not payload['vrchat_oscquery_detected']:
        payload.update({
            'vrchat_osc_warning_message_id': 'msg.vrchatOscDisabledWarning',
            'vrchat_osc_warning_message': (
                '检测到 VRChat 正在运行，但它没有开启 OSC。'
                '请在游戏内打开圆盘菜单（Action Menu）最顶层的 选项/Options → OSC → 已开启/Enabled，'
                '然后重启本服务。'
            ),
        })
        return payload

    if actual_port and int(actual_port) != int(port):
        payload['vrchat_osc_actual_port'] = int(actual_port)
        payload.update({
            'vrchat_osc_warning_message_id': 'msg.vrchatOscPortMismatchWarning',
            'vrchat_osc_warning_message': (
                f'VRChat 实际接收 OSC 的端口是 {int(actual_port)}，'
                f'与当前设置的发送端口 {port} 不一致，消息可能发不到游戏里。'
            ),
        })
        return payload

    # OSC 已开启但端口上暂时看不到监听（例如占用检测失败），沿用原有的通用提示
    payload.update({
        'vrchat_osc_warning_message_id': 'msg.vrchatOscNotListeningWarning',
        'vrchat_osc_warning_message': (
            f'未检测到 VRChat 正在监听本机 UDP {port} 端口。'
            '您可能未启动游戏，或未开启 OSC 端口。'
            '如需开启，请在游戏轮盘菜单的 Options（选项）里的 OSC 中打开开关。'
        ),
    })
    return payload


def _find_window_titles_containing(keyword: str) -> List[str]:
    """枚举顶层窗口标题，返回包含指定关键字的窗口标题。"""
    if os.name != 'nt' or not keyword:
        return []

    matches: List[str] = []
    seen = set()

    try:
        user32 = ctypes.windll.user32
        enum_windows_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        @enum_windows_proc
        def _enum_proc(hwnd, _lparam):
            if not user32.IsWindowVisible(hwnd):
                return True

            title_length = user32.GetWindowTextLengthW(hwnd)
            if title_length <= 0:
                return True

            buffer = ctypes.create_unicode_buffer(title_length + 1)
            user32.GetWindowTextW(hwnd, buffer, len(buffer))
            title = buffer.value.strip()
            if title and keyword in title and title not in seen:
                seen.add(title)
                matches.append(title)
            return True

        user32.EnumWindows(_enum_proc, 0)
    except Exception as exc:
        print(f'[UI] Failed to scan window titles for "{keyword}": {exc}')

    return matches


def _accelerator_window_warning_payload() -> dict:
    """检测是否存在标题含“加速器”的窗口，并返回前端提示所需字段。"""
    matched_titles = _find_window_titles_containing('加速器')
    detected = len(matched_titles) > 0
    return {
        'accelerator_window_detected': detected,
        'accelerator_window_titles': matched_titles,
        'accelerator_warning_message_id': (
            'msg.acceleratorProcessModeWarning' if detected else None
        ),
        'accelerator_warning_message': (
            '检测到疑似有加速器正在运行，如您在使用加速器，请确保加速器当前模式不是“进程模式”。'
            if detected else ''
        ),
    }


def _sanitize_preferred_backend(value: Optional[str]) -> str:
    backend = (value or config.PREFERRED_ASR_BACKEND or 'qwen').strip() or 'qwen'
    if backend == 'local' and not is_local_inference_ui_enabled():
        return 'qwen'
    return backend


def _update_local_inference_download_state(**changes) -> None:
    with local_inference_download_lock:
        local_inference_download_state.update(changes)


def _snapshot_local_inference_download_state() -> dict:
    with local_inference_download_lock:
        return dict(local_inference_download_state)


def _begin_local_inference_download(engine: str) -> bool:
    """占下下载位并把状态置为「进行中」，同一时刻只允许一个下载。

    检查与置位必须在同一把锁里：既避免两个请求同时起下载，也让接口返回时状态已经是
    running，前端不用等下一次轮询才知道自己点的下载开始了。
    """
    with local_inference_download_lock:
        if local_inference_download_state.get('running'):
            return False
        local_inference_download_state.update(
            running=True,
            engine=engine,
            status=f'准备下载 {LOCAL_INFERENCE_DISPLAY_NAMES.get(engine, engine)}',
            error=None,
            stage=None,
            downloaded_bytes=0,
            total_bytes=None,
            percent=None,
        )
    return True


def _report_local_inference_progress(stage: str, done_bytes: int,
                                     total_bytes: Optional[int]) -> None:
    """把 model_manager 的下载进度写进面板状态（前端轮询取用）。"""
    done_mb = done_bytes / (1024 * 1024)
    if total_bytes:
        percent = min(100, int(done_bytes * 100 / total_bytes))
        detail = f'{percent}% ({done_mb:.0f}/{total_bytes / (1024 * 1024):.0f} MB)'
    else:
        # 总长度未知（服务端没给 Content-Length）：只报已下载量，前端画不确定进度条
        percent = None
        detail = f'{done_mb:.0f} MB' if done_bytes else ''
    _update_local_inference_download_state(
        stage=stage,
        downloaded_bytes=done_bytes,
        total_bytes=total_bytes,
        percent=percent,
        status=('正在检测下载源' if stage == 'source-probe' else f'{stage} {detail}'.strip()),
    )


def _download_local_inference_worker(engine: str) -> None:
    # HTTP 接口已在 _begin_local_inference_download() 里占位并写好初始状态；
    # 脚本或测试直接调用本函数时在这里补一次，避免两处各写一份字段清单
    if not _snapshot_local_inference_download_state().get('running'):
        _begin_local_inference_download(engine)
    try:
        if engine == 'hymt2':
            download_hymt2(progress_callback=_report_local_inference_progress)
        else:
            if not is_silero_cached():
                download_silero(_report_local_inference_progress)
            download_local_inference_model(engine, _report_local_inference_progress)
        _update_local_inference_download_state(
            running=False,
            status='下载完成',
            error=None,
            stage=None,
            percent=100,
        )
    except Exception as e:
        _update_local_inference_download_state(
            running=False,
            status='下载失败',
            error=str(e),
            stage=None,
            percent=None,
        )


def get_config_dict():
    """获取当前配置"""
    return {
        'features': _get_feature_flags(),
        # 语音识别配置
        'asr': {
            'preferred_backend': _sanitize_preferred_backend(config.PREFERRED_ASR_BACKEND),
            'keepalive_interval': config.KEEPALIVE_INTERVAL,
            'enable_hot_words': config.ENABLE_HOT_WORDS,
            'use_international_endpoint': config.USE_INTERNATIONAL_ENDPOINT,
        },
        'vad': _vad_config_dict(),
        # 翻译配置
        'translation': {
            'enable_translation': config.ENABLE_TRANSLATION,
            'source_language': config.SOURCE_LANGUAGE,
            'target_language': config.TARGET_LANGUAGE,
            'secondary_target_language': getattr(config, 'SECONDARY_TARGET_LANGUAGE', None),
            'fallback_language': config.FALLBACK_LANGUAGE,
            'api_type': config.TRANSLATION_API_TYPE,
            'translate_partial_results': getattr(config, 'TRANSLATE_PARTIAL_RESULTS', True),
            'llm_streaming': bool(getattr(config, 'LLM_STREAMING_PREF', True)),
            'hymt2_streaming': bool(getattr(config, 'HYMT2_STREAMING_PREF', True)),
            'llm_template': getattr(
                config, 'LLM_TEMPLATE', config.DEFAULT_LLM_TEMPLATE
            ),
            'llm_base_url': getattr(
                config, 'LLM_BASE_URL', config.DEFAULT_LLM_BASE_URL
            ),
            'llm_model': getattr(
                config, 'LLM_MODEL', config.DEFAULT_LLM_MODEL
            ),
            'llm_translation_formality': _sanitize_llm_translation_formality(
                getattr(config, 'LLM_TRANSLATION_FORMALITY', DEFAULT_LLM_TRANSLATION_FORMALITY)
            ),
            'llm_translation_style': _sanitize_llm_translation_style(
                getattr(config, 'LLM_TRANSLATION_STYLE', DEFAULT_LLM_TRANSLATION_STYLE)
            ),
            'vrchat_scene_context': bool(getattr(config, 'VRCHAT_SCENE_CONTEXT_ENABLED', True)),
            'openai_compat_extra_body_json': getattr(
                config,
                'OPENAI_COMPAT_EXTRA_BODY_JSON',
                config.DEFAULT_LLM_EXTRA_BODY_JSON,
            ),
            'llm_parallel_fastest_mode': getattr(
                config, 'LLM_PARALLEL_FASTEST_MODE', 'off'
            ),
            'hymt2_backend': (
                'api' if getattr(config, 'LOCAL_INFERENCE_BACKEND', 'local') == 'remote'
                else 'local'
            ),
            'hymt2_local_device': config.sanitize_local_device(
                getattr(config, 'HYMT2_LOCAL_DEVICE', 'auto')
            ),
            'hymt2_websocket_url': getattr(config, 'LOCAL_INFERENCE_SERVER_URL', ''),
            'enable_llm_parallel_fastest': (
                getattr(config, 'LLM_PARALLEL_FASTEST_MODE', 'off')
                not in ('off', None, '')
            ),
            'show_partial_results': config.SHOW_PARTIAL_RESULTS,
            'enable_furigana': getattr(config, 'ENABLE_JA_FURIGANA', False),
            'enable_pinyin': getattr(config, 'ENABLE_ZH_PINYIN', False),
            'enable_arabic_reshaper': getattr(config, 'ENABLE_ARABIC_RESHAPER', True),
            'remove_trailing_period': getattr(config, 'REMOVE_TRAILING_PERIOD', False),
            'text_fancy_style': sanitize_text_fancy_style(
                getattr(config, 'TEXT_FANCY_STYLE', 'none')
            ),
            'enable_reverse_translation': config.ENABLE_REVERSE_TRANSLATION,
            'show_original_and_lang_tag': getattr(config, 'SHOW_ORIGINAL_AND_LANG_TAG', True),
        },
        # 麦克风控制配置
        'mic_control': {
            'enable_mic_control': config.ENABLE_MIC_CONTROL,
            'mute_delay_seconds': config.MUTE_DELAY_SECONDS,
            'mic_device_index': getattr(config, 'MIC_DEVICE_INDEX', None),
            'mic_device_id': getattr(config, 'MIC_DEVICE_ID', None),
            'enable_double_mute_clear': getattr(config, 'ENABLE_DOUBLE_MUTE_CLEAR', True),
        },
        # 语言检测器配置
        'language_detector': {
            'type': config.LANGUAGE_DETECTOR_TYPE,
        },
        'smart_target_language': {
            'primary_enabled': getattr(config, 'SMART_TARGET_PRIMARY_ENABLED', False),
            'secondary_enabled': getattr(config, 'SMART_TARGET_SECONDARY_ENABLED', False),
            'strategy': getattr(config, 'SMART_TARGET_LANGUAGE_STRATEGY', 'most_common'),
            'window_size': getattr(config, 'SMART_TARGET_LANGUAGE_WINDOW_SIZE', 10),
            'exclude_self_language': getattr(config, 'SMART_TARGET_LANGUAGE_EXCLUDE_SELF_LANGUAGE', True),
            'min_samples': getattr(config, 'SMART_TARGET_LANGUAGE_MIN_SAMPLES', 3),
        },
        'panel': {
            'width': getattr(config, 'PANEL_WIDTH', 600),
            'speech_idle_enabled': config.PANEL_SPEECH_IDLE_ENABLED,
            'speech_idle_warning_minutes': config.PANEL_SPEECH_IDLE_WARNING_MINUTES,
            'speech_idle_critical_minutes': config.PANEL_SPEECH_IDLE_CRITICAL_MINUTES,
        },
        # OSC配置
        'osc': {
            'server_ip': config.OSC_SERVER_IP,
            'server_port': config.OSC_SERVER_PORT,
            'client_ip': config.OSC_CLIENT_IP,
            'client_port': config.OSC_CLIENT_PORT,
            'send_target_port': int(getattr(config, 'OSC_SEND_TARGET_PORT', 9000)),
            'compat_mode': bool(getattr(config, 'OSC_COMPAT_MODE', False)),
            'compat_listen_port': int(getattr(config, 'OSC_COMPAT_LISTEN_PORT', 9001)),
            'bypass_udp_port_check': bool(getattr(config, 'BYPASS_OSC_UDP_PORT_CHECK', False)),
            'send_error_messages': bool(getattr(config, 'OSC_SEND_ERROR_MESSAGES', False)),
        },
        'local_inference': _local_inference_config_dict() if is_local_inference_ui_enabled() else None,
        'config_applied_at_ms': int(getattr(config, 'CONFIG_APPLIED_AT_MS', 0) or 0),
        'backend_boot_ms': int(getattr(config, 'BACKEND_BOOT_MS', 0) or 0),
    }


def update_config(config_data):
    """更新配置"""
    snapshot = _snapshot_runtime_config()
    try:
        api_keys = config_data.get('api_keys') or {}
        update_runtime_credentials(api_keys)

        # 更新ASR配置
        if 'asr' in config_data:
            asr = config_data['asr']
            if 'preferred_backend' in asr:
                config.PREFERRED_ASR_BACKEND = _sanitize_preferred_backend(asr['preferred_backend'])
            if 'enable_vad' in asr:
                config.ENABLE_VAD = asr['enable_vad']
            if 'vad_threshold' in asr:
                config.VAD_THRESHOLD = float(asr['vad_threshold'])
            if 'keepalive_interval' in asr:
                config.KEEPALIVE_INTERVAL = int(asr['keepalive_interval'])
            if 'enable_hot_words' in asr:
                config.ENABLE_HOT_WORDS = asr['enable_hot_words']
            if 'use_international_endpoint' in asr:
                config.USE_INTERNATIONAL_ENDPOINT = bool(asr['use_international_endpoint'])

        if 'vad' in config_data and config_data['vad']:
            vad = config_data['vad']
            if 'enabled' in vad:
                config.VAD_ENABLED = bool(vad['enabled'])
            if 'mode' in vad:
                mode = str(vad['mode'] or 'silero')
                config.LOCAL_VAD_MODE = mode if mode in ('silero', 'energy') else 'silero'
            if 'threshold' in vad:
                config.LOCAL_VAD_THRESHOLD = float(vad['threshold'])
            if 'min_speech_duration' in vad:
                config.LOCAL_VAD_MIN_SPEECH_DURATION = float(vad['min_speech_duration'])
            if 'max_speech_duration' in vad:
                config.LOCAL_VAD_MAX_SPEECH_DURATION = float(vad['max_speech_duration'])
            if 'silence_duration' in vad:
                config.LOCAL_VAD_SILENCE_DURATION = config.clamp_vad_silence_duration(
                    float(vad['silence_duration'])
                )
            if 'pre_speech_duration' in vad:
                config.VAD_PRE_SPEECH_DURATION = max(0.0, float(vad['pre_speech_duration']))

        # 更新翻译配置
        if 'translation' in config_data:
            trans = config_data['translation']
            if 'enable_translation' in trans:
                config.ENABLE_TRANSLATION = trans['enable_translation']
            if 'source_language' in trans:
                config.SOURCE_LANGUAGE = trans['source_language']
            if 'target_language' in trans:
                config.TARGET_LANGUAGE = trans['target_language']
            if 'secondary_target_language' in trans:
                config.SECONDARY_TARGET_LANGUAGE = trans['secondary_target_language'] if trans['secondary_target_language'] else None
            if 'fallback_language' in trans:
                config.FALLBACK_LANGUAGE = trans['fallback_language'] if trans['fallback_language'] else None
            if 'api_type' in trans:
                config.TRANSLATION_API_TYPE = trans['api_type']
                if 'translate_partial_results' in trans:
                    config.TRANSLATE_PARTIAL_RESULTS = bool(trans['translate_partial_results'])
                else:
                    config.TRANSLATE_PARTIAL_RESULTS = trans['api_type'] in (
                        'openrouter_streaming',
                        'openrouter_streaming_deepl_hybrid',
                        'hymt2',
                    )
            elif 'translate_partial_results' in trans:
                config.TRANSLATE_PARTIAL_RESULTS = bool(trans['translate_partial_results'])
            if 'llm_streaming' in trans:
                config.LLM_STREAMING_PREF = bool(trans['llm_streaming'])
            if 'hymt2_streaming' in trans:
                config.HYMT2_STREAMING_PREF = bool(trans['hymt2_streaming'])
            if 'hymt2_backend' in trans:
                config.HYMT2_BACKEND = (trans['hymt2_backend'] or 'api').strip()
            if 'hymt2_local_device' in trans:
                config.HYMT2_LOCAL_DEVICE = config.sanitize_local_device(
                    trans['hymt2_local_device']
                )
            if 'hymt2_websocket_url' in trans:
                config.HYMT2_WEBSOCKET_URL = (trans['hymt2_websocket_url'] or '').strip()
            if 'llm_template' in trans:
                config.LLM_TEMPLATE = (
                    trans['llm_template'] or config.DEFAULT_LLM_TEMPLATE
                ).strip() or config.DEFAULT_LLM_TEMPLATE
            if 'llm_base_url' in trans:
                config.LLM_BASE_URL = (trans['llm_base_url'] or '').strip()
            if 'llm_model' in trans:
                config.LLM_MODEL = (trans['llm_model'] or '').strip()
            if 'vrchat_scene_context' in trans:
                config.VRCHAT_SCENE_CONTEXT_ENABLED = bool(trans['vrchat_scene_context'])
            if 'llm_translation_formality' in trans:
                config.LLM_TRANSLATION_FORMALITY = _sanitize_llm_translation_formality(
                    trans['llm_translation_formality']
                )
            if 'llm_translation_style' in trans:
                config.LLM_TRANSLATION_STYLE = _sanitize_llm_translation_style(
                    trans['llm_translation_style']
                )
            if 'openai_compat_extra_body_json' in trans:
                raw_extra_body = (trans['openai_compat_extra_body_json'] or '').strip()
                if raw_extra_body:
                    parsed_extra_body = json.loads(raw_extra_body)
                    if not isinstance(parsed_extra_body, dict):
                        raise ValueError('OpenAI 兼容 extra_body 必须是 JSON 对象')
                config.OPENAI_COMPAT_EXTRA_BODY_JSON = raw_extra_body
            if 'llm_parallel_fastest_mode' in trans:
                mode = trans['llm_parallel_fastest_mode']
                if mode not in ('off', 'final_only', 'all'):
                    _restore_runtime_config(snapshot)
                    return (
                        False,
                        'msg.invalidParallelFastestMode',
                        '并行双发模式必须是 off、final_only 或 all',
                    )
                config.LLM_PARALLEL_FASTEST_MODE = mode
            elif 'enable_llm_parallel_fastest' in trans:
                config.LLM_PARALLEL_FASTEST_MODE = (
                    'final_only' if trans['enable_llm_parallel_fastest'] else 'off'
                )
            if 'show_partial_results' in trans:
                config.SHOW_PARTIAL_RESULTS = trans['show_partial_results']
            if 'enable_furigana' in trans:
                config.ENABLE_JA_FURIGANA = trans['enable_furigana']
            if 'enable_pinyin' in trans:
                config.ENABLE_ZH_PINYIN = trans['enable_pinyin']
            if 'enable_arabic_reshaper' in trans:
                config.ENABLE_ARABIC_RESHAPER = bool(trans['enable_arabic_reshaper'])
            if 'remove_trailing_period' in trans:
                config.REMOVE_TRAILING_PERIOD = bool(trans['remove_trailing_period'])
            if 'text_fancy_style' in trans:
                config.TEXT_FANCY_STYLE = sanitize_text_fancy_style(trans['text_fancy_style'])
            if 'enable_reverse_translation' in trans:
                config.ENABLE_REVERSE_TRANSLATION = trans['enable_reverse_translation']
            if 'show_original_and_lang_tag' in trans:
                config.SHOW_ORIGINAL_AND_LANG_TAG = bool(trans['show_original_and_lang_tag'])
        
        # 更新麦克风控制配置
        if 'mic_control' in config_data:
            mic = config_data['mic_control']
            if 'enable_mic_control' in mic:
                config.ENABLE_MIC_CONTROL = mic['enable_mic_control']
            if 'mute_delay_seconds' in mic:
                config.MUTE_DELAY_SECONDS = float(mic['mute_delay_seconds'])
            if 'enable_double_mute_clear' in mic:
                config.ENABLE_DOUBLE_MUTE_CLEAR = bool(mic['enable_double_mute_clear'])
            if 'mic_device_id' in mic:
                # Keep stale tokens visible until the user reselects. Opening is
                # the validation boundary; unrelated settings can still be saved.
                value = mic['mic_device_id']
                if value is not None and not isinstance(value, str):
                    raise ValueError('Invalid microphone selection')
                config.MIC_DEVICE_ID = value or None
                config.MIC_DEVICE_INDEX = None
            elif 'mic_device_index' in mic:
                value = mic['mic_device_index']
                config.MIC_DEVICE_INDEX = None if value in (None, '') else int(value)
                config.MIC_DEVICE_ID = None
        
        # 更新语言检测器配置
        if 'language_detector' in config_data:
            ld = config_data['language_detector']
            if 'type' in ld:
                config.LANGUAGE_DETECTOR_TYPE = ld['type']

        # 更新智能目标语言配置
        if 'smart_target_language' in config_data:
            st = config_data['smart_target_language']
            if 'primary_enabled' in st:
                config.SMART_TARGET_PRIMARY_ENABLED = bool(st['primary_enabled'])
                # 同步更新废弃变量以维持旧逻辑兼容
                config.SMART_TARGET_LANGUAGE_ENABLED = config.SMART_TARGET_PRIMARY_ENABLED
            if 'secondary_enabled' in st:
                config.SMART_TARGET_SECONDARY_ENABLED = bool(st['secondary_enabled'])
                # 同步更新废弃变量以维持旧逻辑兼容
                config.SMART_TARGET_LANGUAGE_COUNT = 2 if config.SMART_TARGET_SECONDARY_ENABLED else 1
                config.SMART_TARGET_LANGUAGE_ENABLED = config.SMART_TARGET_PRIMARY_ENABLED or config.SMART_TARGET_SECONDARY_ENABLED
            if 'strategy' in st:
                config.SMART_TARGET_LANGUAGE_STRATEGY = str(st['strategy'])
            if 'window_size' in st:
                config.SMART_TARGET_LANGUAGE_WINDOW_SIZE = int(st['window_size'])
            if 'exclude_self_language' in st:
                config.SMART_TARGET_LANGUAGE_EXCLUDE_SELF_LANGUAGE = bool(st['exclude_self_language'])
            if 'min_samples' in st:
                config.SMART_TARGET_LANGUAGE_MIN_SAMPLES = int(st['min_samples'])

            from streaming_translation import config_from_module
            from app_state import get_smart_selector
            get_smart_selector().reload_config(config_from_module(config))

        if 'panel' in config_data:
            panel = config_data['panel']
            if 'width' in panel:
                config.PANEL_WIDTH = max(300, int(panel['width']))
            warning_minutes = int(panel.get(
                'speech_idle_warning_minutes', config.PANEL_SPEECH_IDLE_WARNING_MINUTES
            ))
            critical_minutes = int(panel.get(
                'speech_idle_critical_minutes', config.PANEL_SPEECH_IDLE_CRITICAL_MINUTES
            ))
            if not 1 <= warning_minutes < critical_minutes <= 999:
                raise ValueError('Panel speech idle thresholds must be increasing minutes from 1 to 999')
            config.PANEL_SPEECH_IDLE_WARNING_MINUTES = warning_minutes
            config.PANEL_SPEECH_IDLE_CRITICAL_MINUTES = critical_minutes
            if 'speech_idle_enabled' in panel:
                config.PANEL_SPEECH_IDLE_ENABLED = bool(panel['speech_idle_enabled'])

        if 'osc' in config_data:
            osc = config_data['osc']
            if 'compat_mode' in osc:
                config.OSC_COMPAT_MODE = bool(osc['compat_mode'])
            if 'compat_listen_port' in osc:
                try:
                    p = int(osc['compat_listen_port'])
                except (TypeError, ValueError):
                    p = 9001
                config.OSC_COMPAT_LISTEN_PORT = max(1, min(65535, p))
            if 'bypass_udp_port_check' in osc:
                config.BYPASS_OSC_UDP_PORT_CHECK = bool(osc['bypass_udp_port_check'])
            if 'send_error_messages' in osc:
                config.OSC_SEND_ERROR_MESSAGES = bool(osc['send_error_messages'])
            if 'send_target_port' in osc:
                try:
                    p = int(osc['send_target_port'])
                except (TypeError, ValueError):
                    p = 9000
                config.OSC_SEND_TARGET_PORT = max(1, min(65535, p))

        if is_local_inference_ui_enabled() and (config_data.get('local_inference') or config_data.get('local_asr')):
            local_inference = config_data.get('local_inference') or config_data.get('local_asr')
            if 'engine' in local_inference:
                _eng = str(local_inference['engine'] or 'sensevoice')
                if _eng not in LOCAL_INFERENCE_ENGINES:
                    _eng = 'sensevoice'
                config.LOCAL_INFERENCE_ENGINE = _eng
            if 'backend' in local_inference:
                config.LOCAL_INFERENCE_BACKEND = config.sanitize_local_inference_backend(
                    local_inference['backend']
                )
            if 'server_url' in local_inference:
                config.LOCAL_INFERENCE_SERVER_URL = (
                    str(local_inference['server_url'] or '').strip()
                )
            # Hy-MT2 follows the same execution switch and endpoint. Keep the old
            # fields synchronized for TranslationConfig and older callers.
            if config.LOCAL_INFERENCE_BACKEND == 'remote':
                config.HYMT2_BACKEND = 'api'
                config.HYMT2_WEBSOCKET_URL = config.LOCAL_INFERENCE_SERVER_URL
            else:
                config.HYMT2_BACKEND = 'local'
            if 'vad_mode' in local_inference and 'vad' not in config_data:
                mode = str(local_inference['vad_mode'] or 'silero')
                config.LOCAL_VAD_MODE = mode if mode in ('silero', 'energy') else 'silero'
            if 'vad_threshold' in local_inference and 'vad' not in config_data:
                config.LOCAL_VAD_THRESHOLD = float(local_inference['vad_threshold'])
            if 'min_speech_duration' in local_inference and 'vad' not in config_data:
                config.LOCAL_VAD_MIN_SPEECH_DURATION = float(local_inference['min_speech_duration'])
            if 'max_speech_duration' in local_inference and 'vad' not in config_data:
                config.LOCAL_VAD_MAX_SPEECH_DURATION = float(local_inference['max_speech_duration'])
            if 'silence_duration' in local_inference and 'vad' not in config_data:
                config.LOCAL_VAD_SILENCE_DURATION = config.clamp_vad_silence_duration(
                    float(local_inference['silence_duration'])
                )
            if 'pre_speech_duration' in local_inference and 'vad' not in config_data:
                config.VAD_PRE_SPEECH_DURATION = max(0.0, float(local_inference['pre_speech_duration']))
            if 'device' in local_inference:
                config.LOCAL_INFERENCE_DEVICE = config.sanitize_local_device(local_inference['device'])
            if 'encoder_device' in local_inference:
                config.LOCAL_QWEN_ENCODER_DEVICE = config.sanitize_qwen_encoder_device(
                    local_inference['encoder_device']
                )
            if 'incremental_asr' in local_inference:
                config.LOCAL_INCREMENTAL_ASR = bool(local_inference['incremental_asr'])
            if 'incremental_trigger_silence' in local_inference:
                config.LOCAL_INCREMENTAL_TRIGGER_SILENCE_MS = int(round(max(
                    0.0, float(local_inference['incremental_trigger_silence']),
                ) * 1000))
            if 'incremental_min_interval' in local_inference:
                config.LOCAL_INCREMENTAL_MIN_UPDATE_INTERVAL = max(
                    0.0, float(local_inference['incremental_min_interval']),
                )
            if 'incremental_fallback_interval' in local_inference:
                config.LOCAL_INCREMENTAL_MAX_UPDATE_INTERVAL = max(
                    0.0, float(local_inference['incremental_fallback_interval']),
                )
        
        config.bump_config_applied_at_ms()
        return True, 'msg.configUpdated', '配置已更新'
    except json.JSONDecodeError:
        _restore_runtime_config(snapshot)
        return False, 'msg.invalidExtraBodyJson', 'OpenAI 兼容 extra_body 不是合法的 JSON 对象'
    except ValueError as e:
        _restore_runtime_config(snapshot)
        if 'extra_body' in str(e):
            return False, 'msg.invalidExtraBodyJson', str(e)
        print(f'Error updating config: {e}')
        return False, 'msg.configUpdateFailed', '配置更新失败'
    except Exception as e:
        _restore_runtime_config(snapshot)
        print(f'Error updating config: {e}')
        return False, 'msg.configUpdateFailed', '配置更新失败'


def run_service_async():
    """在独立线程中运行异步服务"""
    global service_loop, stop_event, service_status
    
    # 创建新的事件循环
    service_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(service_loop)

    def _lifecycle_callback(lifecycle: str, recognition_active: Optional[bool] = None):
        _set_service_status(
            lifecycle=lifecycle,
            recognition_active=recognition_active,
        )
    
    # 新一轮服务：清掉上一轮的错误，网页端只提示本轮出现的问题
    clear_errors()

    # 导入main模块并运行
    try:
        import main
        # 在 main() 函数内部会创建新的 stop_event，所以这里不需要清除
        service_loop.run_until_complete(
            main.main(
                keep_oscquery_alive=True,
                lifecycle_callback=_lifecycle_callback,
            )
        )
        # 运行完成后获取 main 模块中的 stop_event 引用
        stop_event = main.stop_event
    except Exception as e:
        # 打完整调用栈：异常消息为空时（如裸 TimeoutError()）光靠 str(e) 什么都看不出来
        print(f'Service error: {describe_exception(e)}')
        traceback.print_exc()
        # 启动阶段的 Key 问题来自识别后端（翻译 Key 出错走翻译自己的上报）
        backend = _snapshot_service_status().get('backend')
        record_error('service', e, key=asr_backend_key(backend))
    finally:
        service_loop.close()
        service_loop = None
        stop_event = None
        _set_service_status(lifecycle='stopped', recognition_active=False)


def _request_translator_context_clear():
    try:
        if service_loop is not None:
            import main as main_module
            clear_contexts = getattr(
                main_module,
                'clear_translator_contexts_compat',
                lambda: None,
            )
            service_loop.call_soon_threadsafe(clear_contexts)
    except Exception as e:
        print(f'Error requesting translator context clear: {e}')


def _vrcx_context_endpoint_from_request() -> str:
    host = request.host or '127.0.0.1:5001'
    port = request.environ.get('SERVER_PORT') or '5001'
    if ':' in host:
        maybe_port = host.rsplit(':', 1)[-1]
        if maybe_port.isdigit():
            port = maybe_port
    return f'http://127.0.0.1:{port}/vrcx/context'


@app.route('/')
def index():
    """主页面"""
    return render_template('index.html', app_version=config.APP_VERSION)


@app.route('/api/config', methods=['GET'])
def get_config():
    """获取配置"""
    return jsonify(get_config_dict())


@app.route('/api/features', methods=['GET'])
def get_features():
    """获取按构建/依赖裁剪后的前端功能开关。"""
    return jsonify(_get_feature_flags())


@app.route('/api/vrcx-bridge/script', methods=['GET'])
def get_vrcx_bridge_script():
    """Return the VRCX console bridge script with the current localhost endpoint."""
    endpoint = _vrcx_context_endpoint_from_request()
    return jsonify({
        'success': True,
        'endpoint': endpoint,
        'script': build_console_script(endpoint),
        'status': get_vrcx_bridge_status(),
    })


@app.route('/api/vrcx-bridge/status', methods=['GET'])
def get_vrcx_bridge_status_api():
    """Return the latest VRCX bridge receive status without exposing the token."""
    return jsonify(get_vrcx_bridge_status())


@app.route('/vrcx/context', methods=['POST', 'OPTIONS'])
def receive_vrcx_context():
    """Receive compact VRCX context posted by the console bridge script."""
    if request.method == 'OPTIONS':
        return ('', 204)

    token = request.args.get('token', '')
    ok, reason = store_vrcx_context_payload(token, request.get_data(cache=False))
    if not ok:
        status_code = 403 if reason == 'invalid token' else 400
        return jsonify({'success': False, 'message': reason}), status_code

    try:
        from app_state import get_state
        live_state = get_state()
        if live_state and live_state.recognition_instance:
            instance = live_state.recognition_instance
            if hasattr(instance, "notify_context_changed"):
                instance.notify_context_changed()
    except Exception as e:
        logger.debug("Failed to notify ASR context changed: %s", e)

    return ('', 204)


@app.route('/api/local-models/status', methods=['GET'])
@app.route('/api/local-inference/status', methods=['GET'])
def get_local_inference_status():
    """获取本地 ASR 及翻译模型下载/可用状态。"""
    if not is_local_inference_build_enabled():
        return jsonify({'success': False, 'message': 'Local inference is disabled in this build'}), 404

    # 先取下载状态再扫模型：反过来的话，如果下载正好在这两步之间完成，这次响应就会把
    # 「已经不在下载」和扫描时还没落盘的「未就绪」拼在一起，界面要等下一轮才变成已就绪。
    download_state = _snapshot_local_inference_download_state()
    models_status = get_all_local_models_status()
    backend = config.sanitize_local_inference_backend(
        getattr(config, 'LOCAL_INFERENCE_BACKEND', 'local')
    )
    remote_status = None
    if backend == 'remote':
        from local_inference.remote_client import probe_remote_server

        remote_status = probe_remote_server(
            getattr(config, 'LOCAL_INFERENCE_SERVER_URL', ''), timeout=5.0
        )
        remote_models = remote_status.get('models') if isinstance(remote_status, dict) else {}
        vad_ready = is_silero_cached()
        remote_engines = {}
        for engine in LOCAL_INFERENCE_ENGINES:
            row = dict((remote_models or {}).get(engine) or {})
            row.update({
                'engine': engine,
                'display_name': LOCAL_INFERENCE_DISPLAY_NAMES.get(engine, engine),
                'model_cached': bool(row.get('ready')),
                'runtime_issues': [] if remote_status.get('ready') else [
                    remote_status.get('error') or 'remote service unavailable'
                ],
                'ready': bool(remote_status.get('ready') and row.get('ready') and vad_ready),
                'remote': True,
                'vad_ready': vad_ready,
            })
            remote_engines[engine] = row
        models_status['asr'] = remote_engines
        remote_hymt2 = dict((remote_models or {}).get('hymt2') or {})
        models_status['translation']['hymt2'] = {
            **remote_hymt2,
            'engine': 'hymt2',
            'display_name': LOCAL_INFERENCE_DISPLAY_NAMES.get('hymt2', 'hymt2'),
            'ready': bool(remote_status.get('ready') and remote_hymt2.get('ready')),
            'remote': True,
        }
    hymt2_status = dict(models_status['translation'].get('hymt2') or {})
    # 进程内本地模型运行时状态（服务启动/切换本地后端时加载，停止时卸载）
    try:
        from streaming_translation import get_local_engine_runtime_status
        hymt2_status['engine'] = get_local_engine_runtime_status()
    except Exception:
        hymt2_status['engine'] = {'loaded': False, 'loading': False, 'engines': []}
    return jsonify({
        'success': True,
        'ui_enabled': is_local_inference_ui_enabled(),
        'backend': backend,
        'remote': remote_status,
        'engines': models_status['asr'],
        'models': models_status,
        'hymt2': hymt2_status,
        'download': download_state,
    })


@app.route('/api/local-models/download', methods=['POST'])
@app.route('/api/local-inference/download', methods=['POST'])
def download_local_inference():
    """后台下载本地 ASR / 翻译模型与运行时。"""
    if not is_local_inference_build_enabled():
        return jsonify({'success': False, 'message': 'Local inference is disabled in this build'}), 404

    data = request.json or {}
    engine = str(data.get('engine') or getattr(config, 'LOCAL_INFERENCE_ENGINE', 'sensevoice'))
    valid_engines = set(LOCAL_INFERENCE_ENGINES) | set(LOCAL_MT_ENGINES)
    if engine not in valid_engines:
        return jsonify({'success': False, 'message': f'Unsupported engine: {engine}'}), 400

    if not _begin_local_inference_download(engine):
        return jsonify({'success': False, 'message': 'Another download is already running'}), 409

    worker = threading.Thread(
        target=_download_local_inference_worker,
        args=(engine,),
        daemon=True,
    )
    try:
        worker.start()
    except Exception as e:
        # 线程没起来就得把占位放掉，否则下载入口会一直卡在「进行中」
        _update_local_inference_download_state(running=False, status='下载失败', error=str(e))
        return jsonify({'success': False, 'message': str(e)}), 500
    return jsonify({'success': True, 'message': 'download started', 'engine': engine})


@app.route('/api/local-models/devices', methods=['GET'])
def get_local_model_devices():
    """列出本地 GGUF 推理可用的 GPU 设备（子进程枚举，结果带缓存）。"""
    if not is_local_inference_build_enabled():
        return jsonify({'success': False, 'message': 'Local inference is disabled in this build'}), 404

    refresh = str(request.args.get('refresh') or '').strip().lower() in ('1', 'true', 'yes')
    try:
        from local_inference.gpu_devices import pick_auto_index, probe_gpu_devices

        devices = probe_gpu_devices(refresh=refresh)
        auto_index = pick_auto_index(devices)
    except Exception as e:
        print(f'枚举本地推理设备失败: {e}')
        devices, auto_index = [], None

    return jsonify({
        'success': True,
        'devices': devices,
        'auto_index': auto_index,
    })


@app.route('/api/local-inference/download-progress', methods=['GET'])
def get_local_inference_download_progress():
    """查询本地 ASR 下载状态。"""
    if not is_local_inference_build_enabled():
        return jsonify({'success': False, 'message': 'Local inference is disabled in this build'}), 404
    return jsonify({'success': True, **_snapshot_local_inference_download_state()})


@app.route('/api/local-inference/legacy-cleanup', methods=['POST'])
def cleanup_legacy_local_models():
    if not is_local_inference_build_enabled():
        return jsonify({'success': False, 'message': 'Local inference is disabled in this build'}), 404
    from local_inference.model_manager import is_qwen3_asr_ready, remove_legacy_files
    # The button is deliberately separate from download/migration. New files must
    # be present before an explicit user action can remove the previous version.
    with local_inference_download_lock:
        if local_inference_download_state.get('running'):
            return jsonify({'success': False, 'message': 'A model download is running'}), 409
        if not is_qwen3_asr_ready():
            return jsonify({'success': False, 'message': 'Download the new Qwen3-ASR model and runtime first'}), 409
        result = remove_legacy_files()
    return jsonify({'success': True, **result})


@app.route('/api/credentials/status', methods=['GET'])
@app.route('/api/env', methods=['GET'])
def get_credential_status():
    """获取进程内凭据状态；旧 /api/env 路径仅用于向后兼容。"""
    llm_api_key_set = bool(
        str(getattr(config, 'LLM_API_KEY', '') or '').strip()
        or str(getattr(config, 'OPENAI_API_KEY', '') or '').strip()
    )
    return jsonify({
        'llm': {
            'api_key_set': llm_api_key_set,
        },
    })


@app.route('/api/config', methods=['POST'])
def update_config_api():
    """更新配置"""
    try:
        config_data = request.json
        success, message_id, message = update_config(config_data)
        if success:
            # 如果服务正在运行，通知主服务线程热应用运行时配置（无需重启识别线程）
            try:
                if _get_service_lifecycle() == 'running' and service_loop is not None:
                    import main as main_module
                    # 在主服务的事件循环线程安全地调度热更新操作
                    service_loop.call_soon_threadsafe(getattr(main_module, 'reinitialize_translator_compat', lambda: None))
            except Exception as e:
                print(f'Error notifying service to reload translator: {e}')

            return jsonify({
                'success': True,
                'message_id': message_id,
                'message': message,
                'config_applied_at_ms': int(getattr(config, 'CONFIG_APPLIED_AT_MS', 0) or 0),
            })
        else:
            status_code = 400 if message_id == 'msg.invalidExtraBodyJson' else 500
            return jsonify({'success': False, 'message_id': message_id, 'message': message}), status_code
    except Exception as e:
        print(f'Error updating config: {e}')
        return jsonify({'success': False, 'message_id': 'msg.configUpdateFailed', 'message': '配置更新失败'}), 500


@app.route('/api/ipc_status', methods=['GET'])
def get_ipc_status():
    """获取 IPC 连接状态"""
    from osc_manager import osc_manager
    ipc_client = getattr(osc_manager, '_ipc_client', None)
    
    if ipc_client is None:
        return jsonify({"connected": False, "mode": "standalone"})
        
    return jsonify({
        "connected": ipc_client.is_connected(),
        "mode": ipc_client.get_mode()
    })

@app.route('/api/audio/level/stream', methods=['GET'])
def stream_audio_level():
    """Keep metering while the page is connected, even if recognition is stopped."""
    device_id = request.args.get('device_id', '') or None

    def generate():
        meter = microphone_meters.subscribe(device_id)
        try:
            while True:
                yield f'data: {json.dumps({"level": meter.level()})}\n\n'
                time.sleep(0.1)
        finally:
            microphone_meters.unsubscribe(meter)

    return Response(generate(), mimetype='text/event-stream', headers={
        'Cache-Control': 'no-cache, no-transform',
        'X-Accel-Buffering': 'no',
    })


@app.route('/api/status', methods=['GET'])
def get_status():
    """获取服务状态"""
    status = _snapshot_service_status()
    status['target_language'] = config.TARGET_LANGUAGE
    status['config_applied_at_ms'] = int(getattr(config, 'CONFIG_APPLIED_AT_MS', 0) or 0)
    status['backend_boot_ms'] = int(getattr(config, 'BACKEND_BOOT_MS', 0) or 0)
    status['local_inference_ui_enabled'] = is_local_inference_ui_enabled()
    # P3-20: 识别链路最近一次致命错误（只读字段）。由 recognition_handler /
    # main 写入 AppState 动态属性；服务未运行或尚无错误时为 None。
    live_state = _live_app_state()
    status['asr_error'] = getattr(live_state, 'last_recognition_error', None)
    status['asr_error_source'] = getattr(live_state, 'last_recognition_error_source', None)
    status['asr_error_at_ms'] = getattr(live_state, 'last_recognition_error_at_ms', None)
    # 最近一次面向用户的错误（服务崩溃、识别服务连接失败/被断开等），网页端据此弹出提示
    status['last_error'] = get_last_error()
    status['recent_errors'] = get_recent_errors()
    status['speech_idle_seconds'] = (
        live_state.speech_idle_seconds() if status['running'] and live_state else None
    )
    status['panel_speech_idle'] = {
        'enabled': config.PANEL_SPEECH_IDLE_ENABLED,
        'warning_minutes': config.PANEL_SPEECH_IDLE_WARNING_MINUTES,
        'critical_minutes': config.PANEL_SPEECH_IDLE_CRITICAL_MINUTES,
    }
    return jsonify(status)

@app.route('/api/subtitles', methods=['GET'])
def get_subtitles():
    """获取最新的一条字幕状态"""
    try:
        import sys
        if 'main' in sys.modules:
            import main as m
            if hasattr(m, 'subtitles_state'):
                state = m.subtitles_state.copy()
                snapshot = _snapshot_service_status()
                state['running'] = snapshot['running']
                state['lifecycle'] = snapshot['lifecycle']
                state['show_reverse_translation'] = bool(getattr(config, 'ENABLE_REVERSE_TRANSLATION', False))
                state['target_language'] = config.TARGET_LANGUAGE
                state['config_applied_at_ms'] = int(getattr(config, 'CONFIG_APPLIED_AT_MS', 0) or 0)
                state['backend_boot_ms'] = int(getattr(config, 'BACKEND_BOOT_MS', 0) or 0)
                return jsonify(state)
    except Exception:
        pass
    
    return jsonify({
        "original": "",
        "translated": "",
        "reverse_translated": "",
        "ongoing": False,
        "show_reverse_translation": bool(getattr(config, 'ENABLE_REVERSE_TRANSLATION', False)),
        "running": _snapshot_service_status()['running'],
        "lifecycle": _snapshot_service_status()['lifecycle'],
        "target_language": config.TARGET_LANGUAGE,
        "config_applied_at_ms": int(getattr(config, 'CONFIG_APPLIED_AT_MS', 0) or 0),
        "backend_boot_ms": int(getattr(config, 'BACKEND_BOOT_MS', 0) or 0),
    })

def _subtitles_envelope(subtitles: dict) -> dict:
    """把字幕正文补成和 /api/subtitles 一样的字段集合。"""
    snapshot = _snapshot_service_status()
    payload = dict(subtitles)
    payload['running'] = snapshot['running']
    payload['lifecycle'] = snapshot['lifecycle']
    payload['show_reverse_translation'] = bool(
        getattr(config, 'ENABLE_REVERSE_TRANSLATION', False)
    )
    payload['target_language'] = config.TARGET_LANGUAGE
    payload['config_applied_at_ms'] = int(getattr(config, 'CONFIG_APPLIED_AT_MS', 0) or 0)
    payload['backend_boot_ms'] = int(getattr(config, 'BACKEND_BOOT_MS', 0) or 0)
    return payload


def _live_app_state():
    """拿正在运行的 AppState；服务没起来时返回 None。

    直接问 app_state（main 和这里引的是同一个模块），不经过 main 的命名空间，
    免得受 main 是否已被 import 影响。
    """
    try:
        from app_state import get_state
        return get_state()
    except Exception:
        return None


# 字幕正文之外的字段（运行状态 / 目标语言等）不由 update_subtitles 驱动，
# 等不到唤醒。心跳周期同时也是这些字段的刷新上限，以及察觉客户端断开的上限。
_SUBTITLES_STREAM_HEARTBEAT_SECONDS = 5.0


@app.route('/api/subtitles/stream', methods=['GET'])
def stream_subtitles():
    """SSE 推送字幕：结果落地即推，不经过任何轮询。

    直接读 AppState，绕开 main.subtitles_state 那个每 50ms 同步一次的兼容变量
    （/api/subtitles 仍然走它，那条路没动）。
    """
    def generate():
        version = None
        last_payload = None
        while True:
            state = _live_app_state()
            if state is None:
                # 服务还没起来：先把空字幕推出去，然后慢速重试等它起来
                payload = _subtitles_envelope({
                    "original": "", "translated": "",
                    "reverse_translated": "", "ongoing": False,
                })
                if payload != last_payload:
                    last_payload = payload
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                else:
                    yield ": waiting-for-service\n\n"
                version = None
                time.sleep(1.0)
                continue

            version, subtitles = state.subtitles_snapshot(
                since_version=version,
                timeout=_SUBTITLES_STREAM_HEARTBEAT_SECONDS,
            )
            payload = _subtitles_envelope(subtitles)
            if payload == last_payload:
                # 内容没变（心跳超时返回）：发注释行保活，顺便探测客户端是否还在
                yield ": heartbeat\n\n"
                continue
            last_payload = payload
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    return Response(
        generate(),
        mimetype='text/event-stream',
        headers={
            'Cache-Control': 'no-cache, no-transform',
            'Connection': 'keep-alive',
            'X-Accel-Buffering': 'no',
        },
    )


@app.route('/api/target-language', methods=['POST'])
def set_target_language():
    """快速切换目标翻译语言（小面板快捷按钮）"""
    try:
        data = request.json or {}
        lang = (data.get('target_language') or '').strip()
        if not lang:
            return jsonify({'success': False, 'message': 'target_language is required'}), 400

        config.TARGET_LANGUAGE = lang
        applied_ms = config.bump_config_applied_at_ms()

        # 如果服务正在运行，热加载翻译器
        try:
            if _get_service_lifecycle() == 'running' and service_loop is not None:
                import main as main_module
                service_loop.call_soon_threadsafe(getattr(main_module, 'reinitialize_translator_compat', lambda: None))
        except Exception as e:
            print(f'Error notifying service to reload translator: {e}')

        return jsonify({
            'success': True,
            'target_language': lang,
            'config_applied_at_ms': applied_ms,
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/secondary-target-language', methods=['POST'])
def set_secondary_target_language():
    """设置第二目标翻译语言"""
    try:
        data = request.json or {}
        lang = data.get('secondary_target_language')
        if lang is not None:
            lang = str(lang).strip()
            if not lang:
                lang = None
        config.SECONDARY_TARGET_LANGUAGE = lang
        applied_ms = config.bump_config_applied_at_ms()
        try:
            if _get_service_lifecycle() == 'running' and service_loop is not None:
                import main as main_module
                service_loop.call_soon_threadsafe(getattr(main_module, 'reinitialize_translator_compat', lambda: None))
        except Exception as e:
            logging.error(f'Error notifying service to reload translator: {e}')
        return jsonify({
            'success': True,
            'secondary_target_language': lang,
            'config_applied_at_ms': applied_ms,
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/smart-target-status', methods=['GET'])
def get_smart_target_status():
    """获取智能目标语言选择器状态"""
    try:
        from app_state import get_smart_selector
        selector = get_smart_selector()
        enabled_primary = bool(getattr(config, 'SMART_TARGET_PRIMARY_ENABLED', False))
        enabled_secondary = bool(getattr(config, 'SMART_TARGET_SECONDARY_ENABLED', False))
        min_samples = int(getattr(config, 'SMART_TARGET_LANGUAGE_MIN_SAMPLES', 3))
        history_count = len(selector._history)
        active = enabled_primary and history_count >= min_samples
        enabled = enabled_primary or enabled_secondary
        active_languages = selector.select_target_language()
        return jsonify({
            'enabled': enabled,
            'history_count': history_count,
            'min_samples': min_samples,
            'active': active,
            'active_languages': active_languages,
            'recent_languages': list(selector._history),
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/smart-target-reset', methods=['POST'])
def reset_smart_target():
    """重置智能目标语言选择器历史记录"""
    try:
        from app_state import get_smart_selector
        get_smart_selector().clear_history()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/panel', methods=['GET'])
def panel():
    """渲染迷你面板"""
    return render_template('panel.html')

@app.route('/api/open-panel', methods=['POST'])
def open_panel():
    """打开迷你面板窗口"""
    try:
        # 接收大面板传来的 API Keys，仅写入进程内运行配置
        data = request.json or {}
        api_keys = data.get('api_keys', {})
        floating_mode = bool(data.get('floating_mode', False))
        quick_language_settings = data.get('quick_language_settings') or {}
        update_runtime_credentials(api_keys)

        quick_lang_defaults = ['en', 'zh-CN', 'ja', 'ko']
        raw_quick_langs = quick_language_settings.get('languages')
        panel_quick_langs = []
        for index, fallback in enumerate(quick_lang_defaults):
            value = fallback
            if isinstance(raw_quick_langs, list) and index < len(raw_quick_langs):
                candidate = str(raw_quick_langs[index]).strip()
                if candidate:
                    value = candidate
            panel_quick_langs.append(value)

        raw_quick_lang_enabled = quick_language_settings.get('enabled', True)
        if isinstance(raw_quick_lang_enabled, str):
            quick_lang_enabled = raw_quick_lang_enabled.strip().lower() not in {'', '0', 'false', 'no', 'off'}
        else:
            quick_lang_enabled = bool(raw_quick_lang_enabled)

        import subprocess
        python_exe = sys.executable
        # script is at project root
        panel_script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "panel_app.py")
        panel_query = [('quick_lang_bar', '1' if quick_lang_enabled else '0')]
        panel_query.extend(('quick_lang', lang) for lang in panel_quick_langs)
        panel_url = f"http://127.0.0.1:5001/panel?{urlencode(panel_query)}"
        initial_mode = "reverse-on" if getattr(config, 'ENABLE_REVERSE_TRANSLATION', False) else "reverse-off"
        floating_mode_arg = "floating-on" if floating_mode else "floating-off"
        panel_width_arg = str(max(300, int(getattr(config, 'PANEL_WIDTH', 600))))
        panel_args = [panel_url, initial_mode, floating_mode_arg, panel_width_arg]
        if getattr(sys, 'frozen', False):
            launch_cmd = [python_exe, '--panel-app', *panel_args]
        else:
            launch_cmd = [python_exe, panel_script, *panel_args]

        subprocess.Popen(launch_cmd)
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/scene-debug', methods=['GET'])
def scene_debug_page():
    """VRChat 场景调试悬浮窗：朝向、正在看谁、说话对象判定。"""
    return render_template('scene_debug.html')


@app.route('/api/vrchat-scene/debug', methods=['GET'])
def get_vrchat_scene_debug():
    return jsonify(get_scene_tracker().debug_snapshot())


@app.route('/api/open-scene-debug', methods=['POST'])
def open_scene_debug():
    """打开 VRChat 场景调试悬浮窗（独立进程，复用 panel_app 的 pywebview 启动）。"""
    try:
        import subprocess
        url = "http://127.0.0.1:5001/scene-debug"
        if getattr(sys, 'frozen', False):
            launch_cmd = [sys.executable, '--panel-app', '--scene-debug', url]
        else:
            panel_script = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "panel_app.py"
            )
            launch_cmd = [sys.executable, panel_script, '--scene-debug', url]
        subprocess.Popen(launch_cmd)
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/audio/input-devices', methods=['GET'])
def list_input_devices():
    """列出当前输入端点；Windows 可在采集中自动刷新。"""
    try:
        with hold_portaudio("list_input_devices"):
            if request.args.get('refresh') == '1':
                audio_devices.refresh()
            payload = audio_devices.list_inputs()
            payload['supports_hotplug'] = audio_devices.supports_hotplug
            payload['selected_id'] = getattr(config, 'MIC_DEVICE_ID', None)
            payload['selected_index'] = getattr(config, 'MIC_DEVICE_INDEX', None)
        return jsonify(payload)
    except Exception as e:
        return jsonify({'error': str(e)}), 409 if isinstance(e, MicrophoneSelectionError) else 500



@app.route('/api/udp-port-check', methods=['GET'])
def udp_port_check():
    """独立接口：检测本机 VRChat OSC 所用 UDP 端口是否被非 VRChat 进程占用。"""
    return jsonify({'success': True, **_osc_udp_port_status_payload()})


@app.route('/api/service/start', methods=['POST'])
def start_service():
    """启动服务"""
    global service_thread, service_status
    
    current_lifecycle = _get_service_lifecycle()
    if current_lifecycle != 'stopped':
        message_id = 'msg.serviceAlreadyRunning' if current_lifecycle == 'running' else 'msg.serviceBusy'
        return jsonify({
            'success': False,
            'message_id': message_id,
            'message': f'服务当前状态为 {current_lifecycle}，无法重复启动',
            'lifecycle': current_lifecycle,
        })
        return jsonify({'success': False, 'message_id': 'msg.serviceAlreadyRunning', 'message': '服务已在运行中'})

    try:
        with hold_portaudio('validate_microphone_selection'):
            audio_devices.resolve(config.MIC_DEVICE_ID, config.MIC_DEVICE_INDEX)
    except MicrophoneSelectionError as e:
        return jsonify({'success': False, 'message_id': 'option.micReselect',
                        'message': str(e)}), 400

    data = request.json or {}
    bypass_udp = (
        bool(data.get('bypass_osc_udp_port_check'))
        if 'bypass_osc_udp_port_check' in data
        else bool(getattr(config, 'BYPASS_OSC_UDP_PORT_CHECK', False))
    )
    if bool(getattr(config, 'OSC_COMPAT_MODE', False)):
        bypass_udp = True
    udp_status = None
    if not bypass_udp:
        udp_status = _osc_udp_port_status_payload()

    try:
        # 从请求中获取 API Keys
        api_keys = data.get('api_keys', {})
        
        update_runtime_credentials(api_keys)

        accelerator_warning = _accelerator_window_warning_payload()
        vrchat_osc_warning = _vrchat_osc_warning_payload(udp_status)
        backend = _sanitize_preferred_backend(config.PREFERRED_ASR_BACKEND)
        _set_service_status(
            lifecycle='starting',
            recognition_active=False,
            backend=backend,
        )
        
        service_thread = threading.Thread(target=run_service_async, daemon=True)
        service_thread.start()
        return jsonify({
            'success': True,
            'message_id': 'msg.serviceStarting',
            'lifecycle': 'starting',
            'message': '服务已启动',
            **(udp_status or {}),
            **accelerator_warning,
            **vrchat_osc_warning,
        })
    except Exception as e:
        _set_service_status(lifecycle='stopped', recognition_active=False)
        print(f'Error starting service: {e}')
        return jsonify({'success': False, 'message_id': 'msg.startFailed', 'message': '启动失败'}), 500


@app.route('/api/service/stop', methods=['POST'])
def stop_service():
    """停止服务"""
    global service_thread, service_status, service_loop, stop_event
    
    current_lifecycle = _get_service_lifecycle()
    if current_lifecycle == 'stopped':
        return jsonify({'success': False, 'message_id': 'msg.serviceNotRunning', 'message': '服务未运行'})
    if current_lifecycle == 'stopping':
        return jsonify({
            'success': True,
            'message_id': 'msg.serviceStopping',
            'message': '服务正在停止',
            'lifecycle': 'stopping',
        })
        return jsonify({'success': False, 'message_id': 'msg.serviceNotRunning', 'message': '服务未运行'})
    
    try:
        # 从 main 模块获取最新的 stop_event
        import main
        _request_translator_context_clear()
        _set_service_status(lifecycle='stopping', recognition_active=False)
        current_stop_event = main.stop_event
        
        if current_stop_event and service_loop:
            service_loop.call_soon_threadsafe(current_stop_event.set)
        
        # 等待线程结束（最多10秒）
        if service_thread:
            service_thread.join(timeout=10)
        
        still_alive = bool(service_thread and service_thread.is_alive())
        if not still_alive:
            _set_service_status(lifecycle='stopped', recognition_active=False)
            stop_event = None
            return jsonify({
                'success': True,
                'message_id': 'msg.serviceStopped',
                'message': '服务已停止',
                'lifecycle': 'stopped',
            })
        else:
            _set_service_status(lifecycle='stopping', recognition_active=False)
            return jsonify({
                'success': True,
                'message_id': 'msg.serviceStopping',
                'message': '服务正在停止',
                'lifecycle': 'stopping',
            })
        return jsonify({'success': True, 'message_id': 'msg.serviceStopped', 'message': '服务已停止'})
    except Exception as e:
        print(f'Error stopping service: {e}')
        return jsonify({'success': False, 'message_id': 'msg.stopFailed', 'message': '停止失败'}), 500


@app.route('/api/service/restart', methods=['POST'])
def restart_service():
    """重启服务"""
    global service_thread, service_status, service_loop, stop_event
    
    if _get_service_lifecycle() != 'running':
        return jsonify({'success': False, 'message_id': 'msg.noRestartNeeded', 'message': '服务未运行，无需重启'})

    udp_status = None
    if (
        not bool(getattr(config, 'BYPASS_OSC_UDP_PORT_CHECK', False))
        and not bool(getattr(config, 'OSC_COMPAT_MODE', False))
    ):
        udp_status = _osc_udp_port_status_payload()

    try:
        # 从 main 模块获取最新的 stop_event
        import main
        _request_translator_context_clear()
        _set_service_status(lifecycle='stopping', recognition_active=False)
        current_stop_event = main.stop_event
        
        # 先停止
        if current_stop_event and service_loop:
            service_loop.call_soon_threadsafe(current_stop_event.set)
        
        if service_thread:
            service_thread.join(timeout=10)
        
        stop_event = None
        backend = _sanitize_preferred_backend(config.PREFERRED_ASR_BACKEND)
        _set_service_status(
            lifecycle='starting',
            recognition_active=False,
            backend=backend,
        )
        
        # 再启动
        service_thread = threading.Thread(target=run_service_async, daemon=True)
        service_thread.start()

        return jsonify({
            'success': True,
            'message_id': 'msg.serviceRestarted',
            'lifecycle': 'starting',
            'message': '服务已重启',
            **(udp_status or {}),
            **_vrchat_osc_warning_payload(udp_status),
        })
    except Exception as e:
        _set_service_status(lifecycle='stopped', recognition_active=False)
        print(f'Error restarting service: {e}')
        return jsonify({'success': False, 'message_id': 'msg.restartFailed', 'message': '重启失败'}), 500


@app.route('/api/config/defaults', methods=['GET'])
def get_defaults():
    """获取默认配置"""
    defaults = config.get_default_ui_config()
    defaults['features'] = _get_feature_flags()
    defaults['local_inference'] = (
        {
            'engine': 'sensevoice',
            'incremental_asr': True,
            'incremental_trigger_silence': 0.01,
            'incremental_min_interval': 0.3,
            'incremental_fallback_interval': 4.0,
        }
        if is_local_inference_ui_enabled()
        else None
    )
    return jsonify(defaults)


@app.route('/api/check-api-key', methods=['POST'])
def check_api_key():
    """检查API Key是否有效"""
    try:
        data = request.json
        api_key = data.get('api_key', '').strip()
        
        if not api_key:
            return jsonify({'valid': False, 'message_id': 'msg.enterDashscopeKey', 'message': '请输入 DashScope API Key'})
        
        # 检查API Key格式
        if not api_key.startswith('sk-'):
            return jsonify({'valid': False, 'message_id': 'msg.invalidKeyFormat', 'message': 'API Key 格式无效（应以 sk- 开头）'})
        
        # 检查API Key是否是占位符
        if api_key == '<your-dashscope-api-key>':
            return jsonify({'valid': False, 'message_id': 'msg.replacePlaceholder', 'message': '请替换占位符为真实的 API Key'})
        
        config.DASHSCOPE_API_KEY = api_key
        
        return jsonify({'valid': True, 'message_id': 'msg.keyFormatValid', 'message': 'API Key 格式有效'})
    except Exception as e:
        print(f'Error checking API key: {e}')
        return jsonify({'valid': False, 'message_id': 'msg.checkFailed', 'message': '检查失败'}), 500


if __name__ == '__main__':
    print('='*60)
    print('VRChat 翻译器 Web UI')
    print('访问 http://localhost:5001 打开控制面板')
    print('按 Ctrl+C 退出')
    print('='*60)
    app.run(host='0.0.0.0', port=5001, debug=False)
