# SPDX-License-Identifier: GPL-3.0-only
# ALU Platform W4A16 linear kernel — gfx1030 (RDNA2) binding.
# Wraps ONLY ALU-owned kernels (alu_w4a16.hip: from-scratch, ALU-owned).
# Implements the vLLM v0.34 MPLinearKernel interface so it can be
# installed via the official vllm.kernel-registration extension point.
#
# Drop-in replacement contract (cold C1 A/B proven):
#   * Host qzeros already represent z_true. Pass native zero_offset=0
#     without repacking (including z=0). Legacy/raw format uses its explicit
#     offset, default 1. Symmetric GPTQ synthesizes exact z=8.
#   * ONE opaque torch custom-op leaf ("alu_w4a16::gemm"); NO M-branch or
#     shape logic in traced Python — runtime dispatch lives inside the op.
#   * fake_impl promises a fresh [M, N] fp16 tensor; native execution uses
#     a fresh allocation in eager AND capture mode. PyTorch owns graph storage.
#   * ineligible configs never reach the op (can_implement gates at load;
#     stock chain stays available as fallback for anything we reject).
import os

import torch
from alu_attn.hardware import component_status
from alu_attn.numerics import packed_symmetric_zero, w4a16_zero_offset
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
    if getattr(ext, "W4A16_BUFFER_ABI", 0) != 1:
        raise RuntimeError("W4A16 invocation-owned buffer ABI required; rebuild engine")
    _ext = ext


_LIB = torch.library.Library("alu_w4a16", "DEF")
_op_ready = False


def register_op():
    global _op_ready
    if _op_ready:
        return

    _LIB.define("gemm(Tensor x, Tensor bqw, Tensor bqs, Tensor bsc, int zero_offset) -> Tensor")

    def _gemm_impl(x, bqw, bqs, bsc, zero_offset):
        return _ext.gemm(x, bqw, bqs, bsc, zero_offset)

    def _gemm_fake(x, bqw, bqs, bsc, zero_offset):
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
        try:
            w4a16_zero_offset(ZERO_CONV, os.environ.get("ALU_W4A16_ZERO_OFFSET"))
        except ValueError as exc:
            return str(exc)
        if _ext is None or not _op_ready:
            return "alu_w4a16_ext/op not loaded"
        if getattr(_ext, "W4A16_ZERO_OFFSET_ABI", 0) != 1:
            return "W4A16 extension lacks explicit zero-offset ABI; rebuild engine wheel"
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
        # Resolve the convention before mutating any checkpoint parameter.
        offset = w4a16_zero_offset(ZERO_CONV, os.environ.get("ALU_W4A16_ZERO_OFFSET"))
        qw = getattr(layer, self.w_q_name).data.contiguous()
        bsc = getattr(layer, self.w_s_name).data.contiguous()
        if not self.w_zp_name or getattr(layer, self.w_zp_name, None) is None:
            raise RuntimeError("ALU W4A16 requires packed zero-point storage")
        bqs = getattr(layer, self.w_zp_name).data.contiguous()
        if self.config.weight_type == scalar_types.uint4b8:
            bqs = torch.full_like(bqs, packed_symmetric_zero(offset))
        # Host codes are already exact z; legacy codes remain raw. Do not
        # subtract and wrap zero to 15 or alter the global environment.
        bqw = _ext.shuffle(qw).contiguous()
        replace_parameter(layer, self.w_q_name,
                          torch.nn.Parameter(bqw, requires_grad=False))
        replace_parameter(layer, self.w_zp_name,
                          torch.nn.Parameter(bqs, requires_grad=False))
        replace_parameter(layer, self.w_s_name,
                          torch.nn.Parameter(bsc, requires_grad=False))
        self._alu_zero_offset = offset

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
            self._alu_zero_offset,
        )
        y = out.view(*x.shape[:-1], out.size(-1))
        if bias is not None:
            y = y + bias
        return y
