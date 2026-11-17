"""
应用状态模块 - 集中管理所有运行时可变状态，消除全局变量
"""
import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, TYPE_CHECKING

import config
from asr_context import RecentASRContext

if TYPE_CHECKING:
    from streaming_translation import SmartTargetLanguageSelector


class AppState:
    """集中管理应用的全部可变运行时状态。

    替代原 main.py 中散落的 19+ 个全局变量，通过依赖注入传递给各模块。
    """

    def __init__(self):
        self.asr_context = RecentASRContext()
        # ---- 音频采集 ----
        self.mic = None                   # pyaudio.PyAudio 实例
        self.stream = None                # pyaudio.Stream 实例
        self.input_sample_rate: int = config.SAMPLE_RATE
        self.input_block_size: int = config.BLOCK_SIZE
        self.capture_channels: int = config.CHANNELS
        self.resampler = None             # AudioResampler | None
        self.debug_pre_audio_recorder = None   # WaveDebugRecorder | None
        self.debug_audio_recorder = None       # WaveDebugRecorder | None
        self.audio_closing: bool = False

        # ---- 线程 / 异步 ----
        self.executor: ThreadPoolExecutor = ThreadPoolExecutor(
            max_workers=config.MAX_WORKERS
        )
        self.audio_executor: ThreadPoolExecutor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="yakutan-audio-io",
        )
        self.asr_send_executor: ThreadPoolExecutor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="yakutan-asr-send",
        )
        self.audio_send_generation: int = 0
        self.stop_event: Optional[asyncio.Event] = None
        self.main_loop: Optional[asyncio.AbstractEventLoop] = None

        # ---- 语音识别 ----
        self.recognition_active: bool = False
        self.mic_muted_for_recognition: bool = False
        self.last_eligible_speech_at: Optional[float] = None
        self.recognition_started: bool = False
        self.recognition_instance = None      # SpeechRecognizer | None
        self.recognition_callback = None      # VRChatRecognitionCallback | None
        self.mute_delay_task = None           # asyncio.Task | None
        self.last_mute_engaged_time: Optional[float] = None  # 上次收到静音消息的时刻（用于快速双击清空）
        self.current_asr_backend: str = config.PREFERRED_ASR_BACKEND
        self.vocabulary_id: Optional[str] = None

        # ---- 翻译器实例 ----
        self.translation_api = None
        self.translator = None                # ContextAwareTranslator | None
        self.secondary_translation_api = None
        self.secondary_translator = None
        self.backwards_translation_api = None
        self.backwards_translator = None
        self.deepl_fallback_translation_api = None
        self.deepl_fallback_translator = None
        self.secondary_deepl_fallback_translation_api = None
        self.secondary_deepl_fallback_translator = None
        self.secondary_target_language: Optional[str] = None
        self.translation_api_type: Optional[str] = None
        self.target_language: Optional[str] = None

        # ---- 语言检测 ----
        self.language_detector = None

        # ---- 字幕状态 ----
        self.subtitles_state: dict = {
            "original": "",
            "translated": "",
            "reverse_translated": "",
            "ongoing": False,
            # VRChat 场景推断出的说话对象（只在悬浮窗显示，不进 OSC 文本）：
            # {"kind": "person"|"group", "name": str|None, "confidence": "high"|"medium"}
            "addressee": None,
        }
        # 字幕版本号 + 条件变量：让 SSE 推送能在结果落地的那一刻被唤醒，
        # 不用靠定时轮询去"看看变了没"。版本号单调递增，订阅方拿着自己
        # 见过的版本来等，天然不会漏掉两次更新之间的变化。
        self._subtitles_version: int = 0
        self._subtitles_cv = threading.Condition()

        # ---- 本地 VAD 发送门控 ----
        self.vad_processor = None  # VADProcessor | None
        self.vad_enabled: bool = False
        self._vad_pending_samples = None  # np.ndarray | None, 累积未处理的音频帧
        self._vad_was_speaking: bool = False  # 上一次检测的状态（用于记录状态变化）
        self._vad_drop_count: int = 0  # 门控丢弃音频帧计数器

    def mark_eligible_speech(self) -> None:
        """Record speech only while its audio is eligible for transcription."""
        if self.recognition_active and not self.mic_muted_for_recognition:
            self.last_eligible_speech_at = time.monotonic()

    def speech_idle_seconds(self) -> Optional[float]:
        if self.last_eligible_speech_at is None:
            return None
        return max(0.0, time.monotonic() - self.last_eligible_speech_at)

    def update_subtitles(
        self,
        original: str,
        translated: str,
        ongoing: bool,
        reverse_translated: str = "",
    ):
        with self._subtitles_cv:
            self.subtitles_state["original"] = original
            self.subtitles_state["translated"] = translated
            self.subtitles_state["reverse_translated"] = reverse_translated
            self.subtitles_state["ongoing"] = ongoing
            self._subtitles_version += 1
            self._subtitles_cv.notify_all()

    def set_addressee(self, addressee: Optional[dict]) -> None:
        with self._subtitles_cv:
            if self.subtitles_state.get("addressee") == addressee:
                return
            self.subtitles_state["addressee"] = dict(addressee) if addressee else None
            self._subtitles_version += 1
            self._subtitles_cv.notify_all()

    def subtitles_snapshot(
        self,
        since_version: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> tuple[int, dict]:
        """取字幕快照；给了 *since_version* 就先等到版本变化或超时。

        返回 ``(版本号, 字幕状态的副本)``。超时返回时版本号与传入的相同，
        调用方据此判断"这次只是心跳，内容没变"。
        """
        with self._subtitles_cv:
            if since_version is not None and since_version == self._subtitles_version:
                self._subtitles_cv.wait(timeout)
            return self._subtitles_version, dict(self.subtitles_state)

    def ensure_executor(self):
        """如果 executor 已关闭，重新创建。"""
        if self.executor._shutdown:
            self.executor = ThreadPoolExecutor(max_workers=config.MAX_WORKERS)

    def ensure_audio_executor(self):
        """如果 audio_executor 已关闭，重新创建。"""
        if self.audio_executor._shutdown:
            self.audio_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="yakutan-audio-io",
            )

    def ensure_asr_send_executor(self):
        """如果 asr_send_executor 已关闭，重新创建。"""
        if self.asr_send_executor._shutdown:
            self.asr_send_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="yakutan-asr-send",
            )

    def bump_audio_send_generation(self) -> int:
        """让旧识别会话排队中的音频帧失效。"""
        self.audio_send_generation += 1
        return self.audio_send_generation


# ---- 模块级单例访问 ----
_current_state: Optional[AppState] = None


def get_state() -> Optional[AppState]:
    """获取当前应用状态（可能为 None，仅在服务启动后可用）。"""
    return _current_state


def set_state(state: Optional[AppState]):
    """设置当前应用状态（由 main() 在启动时调用）。"""
    global _current_state
    _current_state = state


# ---- 智能目标语言选择器单例 ----

_smart_selector_instance: Optional["SmartTargetLanguageSelector"] = None


def get_smart_selector() -> "SmartTargetLanguageSelector":
    """获取全局单例 SmartTargetLanguageSelector。"""
    global _smart_selector_instance
    if _smart_selector_instance is None:
        from streaming_translation import SmartTargetLanguageSelector, config_from_module
        _smart_selector_instance = SmartTargetLanguageSelector(config_from_module(config))
    return _smart_selector_instance
