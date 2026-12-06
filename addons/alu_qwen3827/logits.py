# SPDX-License-Identifier: GPL-3.0-only
# alu_qwen3827.logits — ALU lm_head dispatch via the official PluggableLayer
# swap (LogitsProcessor is @PluggableLayer.register("logits_processor") on
# vLLM 0.34). Motivation (measured 12-04 kineto, fp16 Qwen3.8-27B TP4):
# the stock head path is eager and takes the fp32-out `torch.mm` branch =
# 6.3 ms/step rocBLAS (MT128x256) for the [1,5120]x[5120,N_rank] decode
# GEMM, while every other layer GEMM runs on the ALU m1_ksplit family
# (~96 us at (8704,5120)). Same kernel, one official swap away.
#
# Contract:
#   * Registered ONLY through op_registry_oot (never touches a host file);
#     a host-provided OOT entry of the same class name wins.
#   * Eligibility is decided at RUNTIME (real M, dtypes, guards). Anything
#     but a tiny-M fp16 bias-less decode step falls through to
#     super()._apply_head — the exact stock path (chunking, head_dtype,
#     fp32-out mm, quantized heads: all untouched).
#   * The ALU kernel writes FP16. Default acceleration is restricted to
#     FP16 heads; FP32 heads retain stock output precision unless the
#     operator explicitly opts into FP16-rounded logits.
from __future__ import annotations

import torch
from alu_attn.hardware import env_set, part_disabled
from alu_attn.numerics import fp16_logits_allowed

from alu_qwen3827 import gemm as _gemm_mod
from alu_qwen3827.gemm import _cap


def logits_disabled():
    # Narrow child veto: GEMM's master/compat/part/batch-invariance policy
    # still owns this route. No child force can re-enable the parent.
    return part_disabled("GEMM") or env_set("ALU_DISABLE_LOGITS")


def _unquantized_head(lm_head):
    # Unknown or quantized head methods retain the exact host implementation.
    try:
        from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    except ImportError:
        return False
    return type(getattr(lm_head, "quant_method", None)) is UnquantizedEmbeddingMethod


class AluLogitsProcessorMixin:
    """lm_head ALU dispatch for tiny-M decode steps (see module docstring)."""

    def _apply_head(self, lm_head, hidden_states, embedding_bias):
        head_dtype = getattr(self, "head_dtype", None)
        if (
            not logits_disabled()
            and fp16_logits_allowed(head_dtype, env_set("ALU_ALLOW_FP16_LOGITS"))
            and _gemm_mod._decode_op_ok
            and _cap()["GEMM"]["enabled"]
            and embedding_bias is None
            and _unquantized_head(lm_head)
            and hidden_states.device.type == "cuda"
            and hidden_states.dtype == torch.float16
            and hidden_states.dim() == 2
            and 0 < hidden_states.size(0) <= 4
            and hidden_states.is_contiguous()
        ):
            weight = getattr(lm_head, "weight", None)
            if (
                weight is not None
                and weight.device == hidden_states.device
                and weight.dtype == torch.float16
                and weight.dim() == 2
                and weight.size(1) == hidden_states.size(1)
                and weight.size(0) > 0
                and weight.size(1) > 0
                and weight.size(0) % 4 == 0
                and weight.size(1) % 8 == 0
                and weight.size(1) <= 8192
                and weight.is_contiguous()
            ):
                # A gate miss must use the real host head, not F.linear then
                # a cast to FP32 (which would silently change its precision).
                from vllm import envs
                m = hidden_states.size(0)
                cache = _gemm_mod._skinny_verify if m == 1 else _gemm_mod._smallm_verify
                mod = _gemm_mod._skinny_mod if m == 1 else _gemm_mod._smallm_mod
                verdict = cache.get(weight.device.index)
                if (getattr(envs, "VLLM_BATCH_INVARIANT", False)
                        or mod is None or not verdict or not verdict["ok"]
                        or hidden_states.data_ptr() % 16 or weight.data_ptr() % 16):
                    return super()._apply_head(lm_head, hidden_states, embedding_bias)
                # M=1 -> skinny; M=2..4 -> smallm (inside the leaf op).
                # Explicit opt-in only for FP32 heads: this cast does not
                # recover precision lost when the kernel wrote FP16.
                out = torch.ops.vllm.alu_qwen3827_decode(hidden_states, weight)
                return out.to(head_dtype)
        return super()._apply_head(lm_head, hidden_states, embedding_bias)


def make_oot_logits_processor(stock_cls):
    class _AluLogitsProcessor(AluLogitsProcessorMixin, stock_cls):
        pass

    _AluLogitsProcessor.__name__ = stock_cls.__name__
    _AluLogitsProcessor.__qualname__ = stock_cls.__qualname__
    return _AluLogitsProcessor


def register_logits_processor() -> bool:
    if logits_disabled():
        return False
    from vllm.model_executor.custom_op import op_registry_oot
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    cname = LogitsProcessor.__name__
    from alu_attn.integration import install_oot, method_compatible
    if (not _gemm_mod._ensure_decode_op() or cname in op_registry_oot
            or not method_compatible(LogitsProcessor, "_apply_head", 4)):
        return False
    return install_oot(op_registry_oot, cname, make_oot_logits_processor(LogitsProcessor))
