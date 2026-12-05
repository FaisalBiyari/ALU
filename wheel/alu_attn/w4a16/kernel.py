# SPDX-License-Identifier: GPL-3.0-only
# ALU Platform W4A16 linear kernel — gfx1030 (RDNA2) binding.
# Wraps ONLY ALU-owned kernels (alu_w4a16.hip: from-scratch, ALU-owned).
# Implements the vLLM v0.34 MPLinearKernel interface so it can be
# installed via the official vllm.kernel-registration extension point.
#
# Drop-in replacement contract (cold C1 A/B proven):
#   * Same checkpoint as stock TritonW4A16 (vLLM host zero convention):
#     stored qzeros = z_true + 1 (mod 16 nibbles). The ext computes
#     z = stored' + 1, so in "host" mode we repack stored' = stored - 1 once
#     at load. "legacy" mode (raw) skips the repack.
#   * ONE opaque torch custom-op leaf ("alu_w4a16::gemm"); NO M-branch or
#     shape logic in traced Python — runtime dispatch lives inside the op.
#   * fake_impl promises a fresh [M, N] fp16 tensor; the ext returns a fresh
#     allocation in eager mode (capture-mode reuses a stable buffer, which is
#     exactly what CUDA-graph replay needs).
#   * ineligible configs never reach the op (can_implement gates at load;
#     stock chain stays available as fallback for anything we reject).
import os

import torch
from alu_attn.hardware import component_status
from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
    MPLinearKernel,
    MPLinearLayerConfig,
)
from vllm.model_executor.layers.quantization.utils import replace_parameter
from vllm.scalar_type import scalar_types

ZERO_CONV = os.environ.get("ALU_W4A16_ZERO_CONVENTION", "host")

_ext = None  # set once by plugin.register() after the .so is loaded


def set_ext(ext):
    global _ext
    _ext = ext


def _zeros_nibble_delta(t: torch.Tensor, delta: int) -> torch.Tensor:
    """Add delta to every packed nibble (mod 16). t: [..., W] int32 words,
    each word = 8 nibbles packed along its last dim (auto-gptq layout)."""
    t64 = t.to(torch.int64) & 0xFFFFFFFF  # unsigned view
    words = []
    for k in range(8):
        v = ((t64 >> (4 * k)) & 0xF) + delta
        words.append((v & 0xF) << (4 * k))
    out = words[0]
    for k in range(1, 8):
        out = out | words[k]
    return out.to(torch.int32)


_LIB = torch.library.Library("alu_w4a16", "DEF")
_op_ready = False


def register_op():
    global _op_ready
    if _op_ready:
        return

    _LIB.define("gemm(Tensor x, Tensor bqw, Tensor bqs, Tensor bsc) -> Tensor")

    def _gemm_impl(x, bqw, bqs, bsc):
        return _ext.gemm(x, bqw, bqs, bsc)

    def _gemm_fake(x, bqw, bqs, bsc):
        M = x.numel() // x.size(-1)
        N = bqw.size(1)
        return torch.empty((M, N), dtype=x.dtype, device=x.device)

    _LIB.impl("gemm", _gemm_impl, "CUDA")
    torch.library.register_fake("alu_w4a16::gemm", _gemm_fake)
    _op_ready = True


class AluW4A16LinearKernel(MPLinearKernel):
    """ALU from-scratch W4A16 GPTQ kernels for gfx1030 (split-K decode,
    v2b/K.8 prefill; unified M-dispatch leaf op)."""

    @classmethod
    def get_min_capability(cls) -> int:
        return 60  # ROCm convention: real chip gate lives in can_implement

    @classmethod
    def can_implement(cls, c: MPLinearLayerConfig):
        reason = cls._reject_reason(c)
        if reason is not None:
            print(f"[alu-w4a16] can_implement REJECT: {reason}", flush=True)
            return False, reason
        return True, None

    @classmethod
    def _reject_reason(cls, c: MPLinearLayerConfig):
        hardware = component_status("W4A16")
        if not hardware.eligible:
            return hardware.reason
        if ZERO_CONV not in ("host", "legacy"):
            return "ALU_W4A16_ZERO_CONVENTION must be host or legacy"
        if _ext is None or not _op_ready:
            return "alu_w4a16_ext/op not loaded"
        if c.weight_type not in (scalar_types.uint4, scalar_types.uint4b8):
            return (f"weight_type={c.weight_type} (ALU supports uint4 and "
                    "uint4b8 GPTQ only)")
        if c.act_type != torch.float16:
            return "ALU W4A16 is fp16-activation only"
        if c.group_size != 32:
            return f"group_size={c.group_size} (kernel needs 32)"
        K, N = c.partition_weight_shape
        if N % 512 != 0:
            return f"N={N} not a multiple of 512 (kernel block)"
        if K % 32 != 0:
            return f"K={K} not a multiple of 32 (group)"
        return None

    def process_weights_after_loading(self, layer):
        # Guard: our kernels are act-order-free. If the loader left a
        # non-trivial g_idx behind, fail loudly instead of computing silently
        # wrong numbers (desc_act=True is not supported).
        g = getattr(layer, "g_idx", None)
        if g is not None:
            gv = g.data.view(torch.int32)
            if not torch.equal(gv, torch.arange(0, gv.numel(), 32,
                                                device=gv.device
                                                ).repeat_interleave(32
                                                                    )[:gv.numel()]):
                raise NotImplementedError(
                    "ALU W4A16 does not support desc_act=True (non-trivial "
                    "g_idx detected)")
        # vLLM auto_gptq param layout IS the ALU wire layout:
        #   qweight [K/8, N] int32 (packed along K) -> shuffle in-word
        #   qzeros  [G, N/8] int32 (packed along N) -> convention-matched
        #   scales  [G, N]   fp16                   -> as-is
        qw = getattr(layer, self.w_q_name).data.contiguous()
        bqw = _ext.shuffle(qw).contiguous()
        replace_parameter(layer, self.w_q_name,
                          torch.nn.Parameter(bqw, requires_grad=False))
        bqs = getattr(layer, self.w_zp_name).data.contiguous() \
            if self.w_zp_name else None
        if bqs is not None:
            if self.config.weight_type == scalar_types.uint4b8:
                # Symmetric GPTQ: stock uses constant z=8 and IGNORES stored
                # qzeros (checkpoint junk). Synthesize nibbles=7 so the ext's
                # measured f(stored)=stored+1 yields exactly 8.
                bqs = torch.full_like(bqs, 0x77777777)
            elif ZERO_CONV == "host":
                # Measured: ext f(stored)=stored+1 (no wrap; 15->16
                # representable); stock f(stored)=stored.
                # Parity delta: stored -> stored-1. Edge: stored=0 wraps to
                # 15 -> ext f=16 vs stock 0: unrepresentable in stock anyway
                # (z=0 never legitimately occurs; warning below).
                if any(bool(((bqs.to(torch.int64) >> (4 * k)) & 0xF
                             == 0).any()) for k in range(8)):
                    import logging
                    logging.getLogger("alu_attn.w4a16").warning(
                        "ALU host-convention: qzeros nibble 0 found; maps to "
                        "ext z=16 (stock cannot represent z=0 either).")
                bqs = _zeros_nibble_delta(bqs, -1)
            replace_parameter(layer, self.w_zp_name,
                              torch.nn.Parameter(bqs, requires_grad=False))
        bsc = getattr(layer, self.w_s_name).data.contiguous()
        replace_parameter(layer, self.w_s_name,
                          torch.nn.Parameter(bsc, requires_grad=False))

    def apply_weights(self, layer, x, bias=None):
        K = x.shape[-1]
        x2 = x.reshape(-1, K)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        out = torch.ops.alu_w4a16.gemm(
            x2,
            getattr(layer, self.w_q_name),
            getattr(layer, self.w_zp_name),
            getattr(layer, self.w_s_name),
        )
        y = out.view(*x.shape[:-1], out.size(-1))
        if bias is not None:
            y = y + bias
        return y
