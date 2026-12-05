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
from alu_attn.integration import startup_once, register_tensor_op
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
    if _ext is not None and _ext is not ext:
        raise RuntimeError("cannot replace an initialized W4A16 extension; restart process")
    _ext = ext


_LIB = None
_op_ready = False


@startup_once
def register_op():
    global _op_ready, _LIB
    if _op_ready:
        return

    if _ext is None:
        raise RuntimeError("W4A16 native extension not loaded")

    def _gemm_impl(x, bqw, bqs, bsc, zero_offset):
        return _ext.gemm(x, bqw, bqs, bsc, zero_offset)

    def _gemm_fake(x, bqw, bqs, bsc, zero_offset):
        torch._check(x.dim() == 2)
        torch._check(x.dtype == torch.float16)
        M = x.size(0)
        N = bqw.size(1)
        return torch.empty((M, N), dtype=x.dtype, device=x.device)

    _LIB = register_tensor_op("alu_w4a16",
        "gemm(Tensor x, Tensor bqw, Tensor bqs, Tensor bsc, int zero_offset) -> Tensor",
        _gemm_impl, _gemm_fake)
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
        from vllm import envs
        if getattr(envs, "VLLM_BATCH_INVARIANT", False):
            return "host batch invariance requested"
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
        if getattr(c, "has_g_idx", False):
            return "ALU W4A16 does not implement activation-order GPTQ"
        if c.weight_type == scalar_types.uint4 and not getattr(c, "zero_points", True):
            return "asymmetric uint4 requires zero-point storage"
        K, N = c.partition_weight_shape
        if K <= 0 or N <= 0 or K * N > 2147483647:
            return "W4A16 weight geometry out of range"
        if N % 512 != 0:
            return f"N={N} not a multiple of 512 (kernel block)"
        if K % 32 != 0:
            return f"K={K} not a multiple of 32 (quantization group)"
        # Check the default and explicit decode geometry at selection time.
        try:
            threads = int(os.environ.get("ALU_W4A16_DEC_THREADS", "0")) or (256 if N % 1024 == 0 else 128)
            split = int(os.environ.get("ALU_W4A16_DEC_SPLIT", "0")) or (512 if K >= 17408 or (K == 5120 and 10240 <= N <= 12288) else 256)
            if threads not in (128, 256, 512) or N % (threads * 4) or split not in (128, 256, 512) or K % split:
                return "unsupported W4A16 decode tuning geometry"
            pt = int(os.environ.get("ALU_W4A16_PREF_THREADS", "0")) or (512 if N % 2048 == 0 else 256 if N % 1024 == 0 else 128)
            mt = int(os.environ.get("ALU_W4A16_PREF_MTILE", "0")) or 8
            kc = int(os.environ.get("ALU_W4A16_PREF_KCHUNK", "512"))
            ps = int(os.environ.get("ALU_W4A16_PREF_SPLIT", "0"))
            if pt not in (128, 256, 512) or N % (pt * 4) or mt not in (8, 16) or kc not in (512, 1024):
                return "unsupported W4A16 prefill tuning geometry"
            if ps < 0 or (ps and (K % ps or K // ps % 32)):
                return "unsupported W4A16 prefill split"
        except ValueError:
            return "invalid W4A16 tuning value"
        return None

    def process_weights_after_loading(self, layer):
        # Guard: our kernels are act-order-free. If the loader left a
        # non-trivial g_idx behind, fail loudly instead of computing silently
        # wrong numbers (desc_act=True is not supported).
        if getattr(self, "_alu_weights_prepared", False):
            raise RuntimeError("W4A16 weight preparation must not run twice")
        g = getattr(layer, "g_idx", None)
        if g is not None:
            gv = g.data
            if (gv.dtype != torch.int32 or gv.dim() != 1 or not torch.equal(
                    gv, torch.arange(gv.numel(), device=gv.device, dtype=torch.int32) // 32)):
                raise NotImplementedError(
                    "ALU W4A16 does not support desc_act=True (non-trivial "
                    "g_idx detected)")
        # Resolve the convention before mutating any checkpoint parameter.
        offset = w4a16_zero_offset(ZERO_CONV, os.environ.get("ALU_W4A16_ZERO_OFFSET"))
        qw = getattr(layer, self.w_q_name).data.contiguous()
        bsc = getattr(layer, self.w_s_name).data.contiguous()
        K, N = self.config.partition_weight_shape
        # Validate checkpoint storage before replacing any parameter.
        if (qw.device.type != "cuda" or qw.dtype != torch.int32 or tuple(qw.shape) != (K // 8, N)
                or bsc.device != qw.device or bsc.dtype != torch.float16 or tuple(bsc.shape) != (K // 32, N)):
            raise RuntimeError("ALU W4A16 checkpoint layout does not match the selected kernel")
        zp = getattr(layer, self.w_zp_name, None) if self.w_zp_name else None
        if self.config.weight_type == scalar_types.uint4b8:
            # Symmetric formats may not have a host zero-point parameter.
            bqs = torch.full((K // 32, N // 8), packed_symmetric_zero(offset),
                             dtype=torch.int32, device=qw.device)
        elif zp is None:
            raise RuntimeError("ALU W4A16 requires packed zero-point storage")
        else:
            bqs = zp.data.contiguous()
            if (bqs.device != qw.device or bqs.dtype != torch.int32
                    or tuple(bqs.shape) != (K // 32, N // 8)):
                raise RuntimeError("ALU W4A16 checkpoint zero-point layout mismatch")
        # Host codes are already exact z; legacy codes remain raw. Do not
        # subtract and wrap zero to 15 or alter the global environment.
        bqw = _ext.shuffle(qw).contiguous()
        replace_parameter(layer, self.w_q_name,
                          torch.nn.Parameter(bqw, requires_grad=False))
        self._alu_zero_name = self.w_zp_name or "_alu_symmetric_zeros"
        if getattr(layer, self._alu_zero_name, None) is None:
            if hasattr(layer, self._alu_zero_name):
                delattr(layer, self._alu_zero_name)
            layer.register_parameter(self._alu_zero_name, torch.nn.Parameter(bqs, requires_grad=False))
        else:
            replace_parameter(layer, self._alu_zero_name,
                              torch.nn.Parameter(bqs, requires_grad=False))
        replace_parameter(layer, self.w_s_name,
                          torch.nn.Parameter(bsc, requires_grad=False))
        self._alu_zero_offset = offset
        self._alu_weights_prepared = True

    def apply_weights(self, layer, x, bias=None):
        if not getattr(self, "_alu_weights_prepared", False):
            raise RuntimeError("ALU W4A16 weights not prepared")
        K = x.shape[-1]
        x2 = x.reshape(-1, K)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        out = torch.ops.alu_w4a16.gemm(
            x2,
            getattr(layer, self.w_q_name),
            getattr(layer, self._alu_zero_name),
            getattr(layer, self.w_s_name),
            self._alu_zero_offset,
        )
        y = out.view(*x.shape[:-1], out.size(-1))
        if bias is not None:
            y = y + bias
        return y
