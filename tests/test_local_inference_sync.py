"""Regressions for the committed realtime-subtitle inference fixes."""

import asyncio
import ctypes
from types import SimpleNamespace

import numpy as np
import pytest

import config
from local_inference.asr_qwen3 import Qwen3ASREngine
from local_inference.hymt_prompt import source_was_cut
from local_inference.qwen_microbatch import QwenBatchInput, QwenMicroBatchEngine, _Sequence
from local_inference.spec_decode import DraftTracker
from streaming_translation.api.hymt2 import HyMT2API

from remote_inference_service.stream_session import HyMTBackend


class RecordingEngine:
    def __init__(self):
        self.calls = []

    def generate(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        return "译文", [1, 2, 3]


def test_local_and_remote_share_exact_streamrevise_template():
    history = [[f"old{i}", f"译{i}"] for i in range(7)]
    api = HyMT2API(backend="local")
    api._local_engine = engine = RecordingEngine()
    api._history = history
    assert api.translate("Hello", "en", "zh", is_partial=True) == "译文"

    backend = HyMTBackend()
    backend._engine = remote_engine = RecordingEngine()
    assert asyncio.run(backend.translate("Hello", "zh", is_partial=True,
                                        history=[row[0] for row in history],
                                        previous_translation="")) == "译文"
    expected = (
        "<｜hy_begin▁of▁sentence｜><｜hy_User｜>【背景信息】\n"
        "这是实时语音字幕翻译：结合上下文与上一版译文，尽量沿用仍然正确的前缀；"
        "进行中可输出半句且不猜后文，本句结束时补全结尾。\n\n"
        "前文上下文：\nold2\nold3\nold4\nold5\nold6\n\n状态：进行中\n\n"
        "请结合背景信息将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释。"
        "\n\n【待翻译文本】\nHello<｜hy_Assistant｜>"
    )
    assert engine.calls[0][0] == remote_engine.calls[0][0] == expected


def test_cut_revision_drops_local_translation_and_speculative_draft():
    api = HyMT2API(backend="local")
    api._local_engine = engine = RecordingEngine()
    api.translate("Hello world and another sentence.", "en", "zh", is_partial=True)
    api.translate("Hello", "en", "zh", is_partial=True)
    prompt, options = engine.calls[-1]
    assert "上一版译文：" not in prompt
    assert options["draft"] is None
    api.translate("Hello again", "en", "zh", is_partial=True)
    assert "上一版译文：\n译文" in engine.calls[-1][0]
    assert engine.calls[-1][1]["draft"] == [1, 2, 3]


def test_cut_remote_revision_cannot_fall_back_to_stale_translation():
    api = HyMT2API(backend="api", websocket_url="ws://unused")
    replies = iter([{"text": "旧译文"}, {"text": ""}])
    requests = []
    api._request = lambda payload: requests.append(payload) or next(replies)
    assert api.translate("Hello world and another sentence.", "en", "zh", is_partial=True) == "旧译文"
    assert api.translate("Hello", "en", "zh", is_partial=True) == ""
    assert requests[-1]["previous_translation"] == ""


@pytest.mark.parametrize("update_context", [False, True])
def test_local_asr_final_clears_transcript_context_but_keeps_hotwords(monkeypatch, update_context):
    monkeypatch.setattr(config, "LOCAL_QWEN_LOG_PIPELINE_TIMING", False)
    engine = object.__new__(Qwen3ASREngine)
    engine._context, engine._corpus_text, engine._draft_tokens = "previous transcript", "hotword", [9]
    engine.language = "en"
    engine._prompt_context = lambda: "explicit hint"
    engine._engine = SimpleNamespace(
        encoder=SimpleNamespace(encode=lambda audio: (np.zeros((1, 2)), 0.0)),
        _build_prompt_embd=lambda **kwargs: np.zeros((1, 2)),
    )
    engine._decode = lambda embd: dict(text="hello", tokens=[1], t_prefill=0.0, t_generate=0.0,
                                     n_prefill=1, n_passes=1, n_drafted=0, n_accepted=0, n_biased=0)
    assert engine.transcribe(np.zeros(16000), update_context=update_context)["text"] == "hello"
    assert engine.context == ("" if update_context else "previous transcript")
    assert engine._corpus_text == "hotword"
    assert engine._draft_tokens == ([] if update_context else [1])


def test_microbatch_bias_is_per_sequence_and_leaves_the_tail_free():
    engine = object.__new__(QwenMicroBatchEngine)
    engine.ctx = SimpleNamespace(ptr=None)
    engine.core = SimpleNamespace(model=SimpleNamespace(n_vocab=8))
    logits = np.full(8, -20.0, dtype=np.float32)
    logits[1], logits[2], logits[3] = 5.0, 4.5, 2.0
    engine.m = SimpleNamespace(llama_get_logits_ith=lambda ptr, idx: logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    states = [
        _Sequence(None, i, np.zeros((1, 2)), 0.0, 1, None,
                  DraftTracker([token, 1]), draft_bias=1.0, bias_tail=1)
        for i, token in enumerate([2, 3])
    ]
    assert [engine._sample(state, 0, 0) for state in states] == [2, 1]
    assert [state.biased for state in states] == [1, 0]
    assert engine._sample(states[0], 0, 1) == 1


def test_microbatch_final_clears_only_its_own_context_and_uses_greedy_defaults(monkeypatch):
    monkeypatch.setattr(config, "LOCAL_QWEN_ASR_TEMPERATURE", 0.0)
    engine = object.__new__(QwenMicroBatchEngine)
    engine.max_sequences = 2
    engine.core = SimpleNamespace(
        encoder=SimpleNamespace(encode_batch=lambda audios: ([np.zeros((1, 2)) for _ in audios], 0.0)),
        model=SimpleNamespace(detokenize=lambda tokens: "hello"),
    )
    temperatures, logits_indices, removed = [], [], []

    def sampler(**kwargs):
        temperatures.append(kwargs["temperature"])
        return SimpleNamespace(sample=lambda ctx, idx: logits_indices.append(idx) or 1, free=lambda: None)

    engine.m = SimpleNamespace(LlamaSampler=sampler)
    engine.ctx = object()
    engine._remove_sequence = lambda *args: removed.append(args)
    engine._prompt_embeddings = lambda audio, **kwargs: np.zeros((2 if kwargs["context"] == "A" else 3, 2))
    engine._decode_prefill = lambda states: None

    def finish(states):
        for state in states:
            state.emitted = [state.current]
            state.done = True

    engine._decode_round = finish
    requests = [QwenBatchInput(np.zeros(16000), "en", "hotword", hint, [], final)
                for hint, final in [("A", True), ("B", False)]]
    results = engine.transcribe_batch(requests)
    assert temperatures == [0.0, 0.0]
    assert logits_indices == [1, 4]
    assert [result[1] for result in results] == ["", "B"]
    assert [result[2] for result in results] == [[], [1]]
    assert removed == [(0,), (1,), (0,), (1,)]


@pytest.mark.parametrize("previous,current,cut", [("12345", "1234", False), ("12345", "123", True), ("", "a", False)])
def test_cut_threshold_preserves_small_corrections(previous, current, cut):
    assert source_was_cut(previous, current) is cut
