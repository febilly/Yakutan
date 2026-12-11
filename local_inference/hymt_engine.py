"""Shared native Hy-MT3 inference engine for the desktop and remote service."""
from __future__ import annotations

import gc
import logging
from pathlib import Path
import threading
from typing import List, Optional

from .hymt_prompt import HYMT3_STOP_SEQUENCES, clean_hymt3_output

logger = logging.getLogger(__name__)


class HyMT3LocalEngine:
    """本地 Hy-MT3 GGUF 推理引擎（基于 llama.cpp / LlamaModel）。"""

    def __init__(self, model_path: Optional[str] = None, device: str = "auto"):
        from local_inference.gpu_devices import describe_device, resolve_device
        from local_inference.model_manager import (
            get_hymt2_model_path,
            prepare_qwen_llama_runtime_env,
        )

        prepare_qwen_llama_runtime_env()
        path = model_path or get_hymt2_model_path()
        if not path or not Path(path).is_file():
            raise FileNotFoundError(f"Hy-MT3 本地模型文件未找到: {path}")

        from local_inference.vendor.qwen_asr_gguf.inference import llama as llama_mod
        from local_inference.vendor.qwen_asr_gguf.inference.llama import (
            LlamaBatch,
            LlamaContext,
            LlamaModel,
            LlamaSampler,
        )

        self._llama_mod = llama_mod
        self._LlamaBatch = LlamaBatch

        # 解析运行位置：cpu -> 不卸载任何层；auto/vulkan:N -> 只用一张 GPU
        # （load_model 已固定 split_mode = NONE，不会把层切到核显上）
        n_gpu_layers, main_gpu, self.device = resolve_device(device)
        logger.info(
            "Hy-MT3 本地引擎运行位置: %s -> %s",
            self.device,
            describe_device(self.device),
        )

        self._LlamaSampler = LlamaSampler
        self.model = LlamaModel(str(path), n_gpu_layers=n_gpu_layers, main_gpu=main_gpu)
        self._n_ctx = 2048
        import config as _config
        self.ctx = LlamaContext(
            self.model, n_ctx=self._n_ctx, n_outputs_max=64,
            type_kv=8 if getattr(_config, "LOCAL_MT_KV_Q8", False) else None,
        )
        self.eos_token = self.model.token_eos()
        self.stop_ids = set()
        for s in (
            self.model.token_to_piece(self.eos_token),
            *HYMT3_STOP_SEQUENCES,
            "<|im_end|>",
            "<|endoftext|>",
            "</s>",
        ):
            tid = self._special_token_id(s)
            if tid >= 0:
                self.stop_ids.add(tid)
        if 120020 < self.model.n_vocab:
            self.stop_ids.add(120020)
        self._engine_lock = threading.Lock()

        from local_inference.spec_decode import SpeculativeDecoder

        self._spec = SpeculativeDecoder(llama_mod, self.ctx, self.model)
        # KV 里当前装着哪串 token（prompt + 已生成），供下一次比公共前缀
        self._cached_tokens: List[int] = []

    def _special_token_id(self, text: str) -> int:
        """词表里真正的特殊 token 才能当停止符，普通文本返回 -1。

        token_to_id 对普通文本会给出第一个片段（"</s>" -> "</"）；这个 GGUF 的 eos_token_id
        还指向普通 token "$"。它们一旦进停止符表，译文写到这里就被截断了。
        """
        ids = self.model.tokenize(text, add_special=False, parse_special=True)
        if len(ids) != 1 or ids == self.model.tokenize(text, add_special=False, parse_special=False):
            return -1
        return ids[0]

    def _prefill(self, tokens: List[int], cached: List[int]) -> int:
        """提交 prompt，返回本次真正送进模型的 token 数。

        逐 token 调用 llama_decode 时每个 token 都要走一遍完整的 kernel 提交/
        同步往返，实测 100+ token 的 prompt 比批量提交慢 30-40 倍；
        批量语义与逐个等价（位置编码相同，只对末位 token 取 logits）。

        流式修订里相邻两次 prompt 的开头（背景/历史那段）是一样的，KV 里已经算过；
        只重算从第一处不同开始的尾巴，把前面留着。
        """
        n = len(tokens)
        if n <= 0:
            return 0
        if n > self._n_ctx:
            raise ValueError(f"prompt 超过上下文长度: {n} > {self._n_ctx}")

        from local_inference.spec_decode import common_prefix_len

        reuse = 0
        if self._prompt_cache_enabled() and cached:
            reuse = common_prefix_len(cached, tokens)
            # 末位必须重算：要拿它的 logits 起头
            reuse = min(reuse, n - 1)

        if reuse > 0:
            self._spec.seq_rm(reuse, -1)
        else:
            self.ctx.clear_kv_cache()

        todo = tokens[reuse:]
        self._spec.decode_tokens(todo, reuse, logits="last")
        return len(todo)

    @staticmethod
    def _prompt_cache_enabled() -> bool:
        import config as _config

        return bool(getattr(_config, "LOCAL_MT_PROMPT_CACHE", True))

    def generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        draft: Optional[List[int]] = None,
        repeat_penalty: float = 1.0,
        stop_on_runaway: bool = False,
    ) -> tuple[str, List[int]]:
        """生成译文；返回 (清洗后的文本, 原始 token)。

        ``draft`` 是上一次中间结果的 token：流式修订里新旧译文大段重合，一次前向就能
        验证掉模型认同的部分。验证是精确比对，输出与逐 token 解码一致。

        ``stop_on_runaway``：末尾复读到 RUNAWAY_REPEATS 次就停（先按 token 粗筛，命中再按文本确认）。
        """
        import config as _config
        from local_inference.repetition_guard import RUNAWAY_REPEATS, tail_repeats, text_units

        def runaway(toks: List[int]) -> bool:
            if not tail_repeats(toks, RUNAWAY_REPEATS):
                return False
            return bool(tail_repeats(text_units(self.model.detokenize(toks)), RUNAWAY_REPEATS))

        with self._engine_lock:
            tokens = self.model.tokenize(prompt, add_special=False, parse_special=True)
            max_tokens = min(int(max_tokens), self._n_ctx - len(tokens))
            if max_tokens <= 0:
                raise ValueError("Hy-MT3 prompt leaves no context space for translation")
            # 中途出错时 KV 与 _cached_tokens 会对不上，先作废；成功后再写回真实内容
            cached, self._cached_tokens = self._cached_tokens, []
            n_new = self._prefill(tokens, cached)

            sampler = self._LlamaSampler(
                temperature=0.0, repeat_penalty=repeat_penalty, n_vocab=self.model.n_vocab
            )
            try:
                use_draft = bool(getattr(_config, "LOCAL_SPECULATIVE_DECODE", True))
                gen = self._spec.generate(
                    sampler,
                    len(tokens),
                    stop_ids=self.stop_ids,
                    # 上下文写满后 llama_decode 会失败，译文同样被截断；留在上下文之内。
                    max_tokens=max_tokens,
                    draft=draft if use_draft else None,
                    on_token=runaway if stop_on_runaway else None,
                )
            finally:
                del sampler

            # KV 现在正好是 prompt + 生成的 token，下一次可以拿它比前缀
            self._cached_tokens = list(tokens) + list(gen.tokens)

            logger.debug(
                "Hy-MT3 本地生成: %s token / %s 次前向 (草稿 %s/%s), prompt 复用 %s/%s",
                len(gen.tokens), gen.n_passes, gen.n_accepted, gen.n_drafted,
                len(tokens) - n_new, len(tokens),
            )

            raw = self.model.detokenize(gen.tokens)
            return clean_hymt3_output(raw), list(gen.tokens)


def dispose_local_engine(engine: HyMT3LocalEngine) -> None:
    """释放 llama.cpp 模型/上下文内存（通过包装对象的 __del__）。

    先等推理锁：若此刻有请求正在推理则等它结束，避免释放正在使用的模型。
    """
    engine_lock = getattr(engine, "_engine_lock", None)
    if engine_lock is not None:
        engine_lock.acquire()
    try:
        # 释放靠的是引用计数归零后包装对象的 __del__，所以每一个持有 ctx/model 的东西
        # 都得放手——推测解码器也持有它们，漏掉它显存就要留到进程退出才还。
        engine._spec = None
        engine._cached_tokens = []
        # 先释放上下文（llama_free），再释放模型（llama_model_free）
        engine.ctx = None
        engine.model = None
    finally:
        if engine_lock is not None:
            engine_lock.release()
    gc.collect()
