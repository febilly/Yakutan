"""Hy-MT3 1.8B StreamRevise training template and output handling."""
from __future__ import annotations

import re

from shared.hymt_languages import hymt_language_name

TRAINED_HISTORY_PAIRS = 5
HYMT3_STOP_SEQUENCES = (
    "<｜hy_place▁holder▁no▁2｜>", "<｜hy_end▁of▁sentence｜>",
    "<｜hy_User｜>", "<｜hy_Assistant｜>",
)

TARGET_NAMES_ZH: dict[str, str] = {
    "zh": "中文",
    "zh-hant": "繁体中文",
    "zh-Hant": "繁体中文",
    "en": "英语",
    "ja": "日语",
    "ko": "韩语",
    "fr": "法语",
    "de": "德语",
    "es": "西班牙语",
    "ru": "俄语",
    "pt": "葡萄牙语",
    "it": "意大利语",
    "ar": "阿拉伯语",
    "th": "泰语",
    "vi": "越南语",
    "id": "印尼语",
    "tr": "土耳其语",
    "nl": "荷兰语",
    "pl": "波兰语",
    "uk": "乌克兰语",
    "yue": "粤语",
}

STREAM_INSTRUCTION = (
    "这是实时语音字幕翻译：结合上下文与上一版译文，尽量沿用仍然正确的前缀；"
    "进行中可输出半句且不猜后文，本句结束时补全结尾。"
)

def source_was_cut(previous_source: str | None, source: str) -> bool:
    """A substantially shorter revision must not preserve the removed content."""
    previous = (previous_source or "").strip()
    return bool(previous) and len(source.strip()) < 0.8 * len(previous)


def render_streamrevise_prompt(
    *, target_lang: str, current_source: str, is_partial: bool,
    history: list[str], previous_translation: str,
) -> str:
    user = render_hymt3_streaming_user(
        target_name=TARGET_NAMES_ZH.get(target_lang, hymt_language_name(target_lang)),
        current_source=current_source,
        is_partial=is_partial,
        history=history[-TRAINED_HISTORY_PAIRS:],
        previous_translation=previous_translation,
    )
    return wrap_hymt3_chat(user)


def render_hymt3_streaming_user(
    *,
    target_name: str,
    current_source: str,
    is_partial: bool,
    history: list[str],
    previous_translation: str,
) -> str:
    """严格对齐 Hy-MT3 StreamRevise 训练模板（templates.py:render_hymt3_streaming_user, noprev + src_only）。"""
    bg_parts: list[str] = [STREAM_INSTRUCTION]
    hist_lines = [str(line).strip() for line in history if str(line or "").strip()]
    if hist_lines:
        bg_parts.append("前文上下文：\n" + "\n".join(hist_lines))
    prev_tgt_clean = (previous_translation or "").strip()
    if prev_tgt_clean:
        bg_parts.append("上一版译文：\n" + prev_tgt_clean)
    state_label = "进行中" if is_partial else "本句结束"
    bg_parts.append(f"状态：{state_label}")
    return (
        "【背景信息】\n"
        + "\n\n".join(bg_parts)
        + f"\n\n请结合背景信息将以下文本翻译为{target_name}，注意只需要输出翻译后的结果，不要额外解释。\n\n"
        + f"【待翻译文本】\n{current_source}"
    )


def wrap_hymt3_chat(user_content: str) -> str:
    return f"<｜hy_begin▁of▁sentence｜><｜hy_User｜>{user_content}<｜hy_Assistant｜>"


def clean_hymt3_output(raw: str) -> str:
    text = raw or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.split(
        r"<\|eos\|>|<\|extra_4\|>|<\|extra_0\|>|<\|extra_5\|>|<\|startoftext\|>|<｜hy_place▁holder▁no▁2｜>|<｜hy_end▁of▁sentence｜>|<｜.*?｜>",
        text,
    )[0]
    text = text.strip().split("\n\n")[0].strip()
    for prefix in ("Translation:", "翻译：", "译文：", "【译文】", "【待翻译文本】"):
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
    return text
