# SPDX-License-Identifier: GPL-3.0-only
# alu_attn.fusednorm — rev-C: ALU-native fused (add+)RMSNorm for gfx1030.
#
# The stock vLLM GemmaRMSNorm.forward_native is ~6 ATen launches (add, pow,
# mean, rsqrt, mul, cast) that inductor may or may not fuse. This module
# provides a single gfx1030-native HIP kernel (fusednorm_ext) reached through
# a GRAPH-SAFE torch op (vllm.alu_fusednorm), mirroring the validated
# alu_rocm_gemm pattern: the op node is opaque to inductor, so it is captured
# cleanly under CUDA-graph / mode:3 and the kernel runs on concrete shapes.
#
# Pure-Python module; the .so is optional (loud when missing -> stock path).
# No host file is modified; OOT swap is registered in alu_attn.plugin.
from __future__ import annotations

import logging

import torch
import math
from alu_attn.integration import startup_once, register_tensor_op

_logger = logging.getLogger("alu_attn.fusednorm")

_fusednorm_ok = False
_LIB = None
_fusednorm_mod = None
_first_kernel_log = True  # once-per-process engagement proof (runtime op impl
# only — _fake is what inductor sees at trace time, so this print is never
# inside a traced path)


def _log_first_kernel(x: torch.Tensor):
    """Loud, once-per-process proof the ALU norm kernel actually executed.
    (Registration/boot lines prove wiring, not engagement — this does.)"""
    global _first_kernel_log
    if _first_kernel_log:
        _first_kernel_log = False
        print(f"[alu-attn] NORM ACTIVE: first fused add+RMSNorm via ALU kernel "
              f"(H={x.shape[-1]}, R={x.shape[0] if x.dim() > 1 else 1})",
              flush=True)


def _get_fusednorm():
    """Import the standalone fusednorm ext (alu_attn/fusednorm_ext*.so)."""
    global _fusednorm_mod
    if _fusednorm_mod is None:
        try:
            from alu_attn import fusednorm_ext as _m  # alu_attn/fusednorm_ext*.so
            _fusednorm_mod = _m
        except Exception:  # noqa: BLE001 - loud once
            _logger.warning("[alu-attn] fusednorm ext not importable -> stock norm path")
            _fusednorm_mod = False
    return _fusednorm_mod or None


@startup_once
def ensure_fusednorm_op() -> bool:
    """Register vllm.alu_fusednorm exactly once (pre-capture). Graph-safe."""
    global _fusednorm_ok, _LIB
    if _fusednorm_ok:
        return True
    mod = _get_fusednorm()
    if mod is None or not callable(getattr(mod, "fused_add_rmsnorm", None)) or getattr(mod, "NORM_VALIDATION_ABI", 0) != 1:
        return False
    try:
        def _impl(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
                  eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
            # runtime, concrete shapes (also under CUDA-graph capture).
            # strict gating -> stock fallback (never wrong).
            # NB: x.is_cuda is a *property* (not a method) in this ROCm torch
            # build, so use x.device.type == "cuda" (build-independent).
            if (x.dtype == torch.float16 and weight.dtype == torch.float16
                    and residual.dtype == torch.float16
                    and x.device.type == "cuda" and weight.device == x.device
                    and residual.device == x.device
                    and x.dim() >= 2 and x.is_contiguous()
                    and residual.is_contiguous() and weight.is_contiguous()
                    and all(t.data_ptr() % 16 == 0 for t in (x, residual, weight))
                    and math.isfinite(eps) and 0 < eps < 3.4e38
                    and x.shape[-1] > 0
                    and residual.shape == x.shape and x.shape[-1] % 8 == 0
                    and weight.shape == (x.shape[-1],)):
                x2 = x.reshape(-1, x.shape[-1]) if x.dim() > 2 else x
                r2 = residual.reshape(-1, residual.shape[-1]) if residual.dim() > 2 else residual
                _log_first_kernel(x2)  # once-per-process (runtime, not traced)
                n, ro = mod.fused_add_rmsnorm(x2, r2, weight, eps)
                return n.reshape(*x.shape), ro.reshape(*residual.shape)
            # Gemma contract: retain FP32 through the weight+1 multiplication.
            wf = weight.float() + 1.0
            y = x.float() + residual.float()
            ro = y.to(x.dtype)
            v = y.pow(2).mean(-1, keepdim=True)
            y = (y * torch.rsqrt(v + eps)) * wf
            return y.to(x.dtype), ro

        def _fake(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
                  eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
            return x.new_empty(x.shape), x.new_empty(residual.shape)

        _LIB = register_tensor_op("vllm",
            "alu_fusednorm(Tensor x, Tensor residual, Tensor weight, float eps=1e-6) -> (Tensor, Tensor)",
            _impl, _fake)
        _fusednorm_ok = True
        _logger.warning("[alu-attn] registered torch op vllm.alu_fusednorm "
                        "(graph-safe fused add+RMSNorm, gfx1030; stock fallback on gate-miss).")
        return True
    except Exception as e:  # noqa: BLE001 - loud, never silent
        _logger.warning("[alu-attn] fusednorm op registration FAILED: %r (stock norm path)" % (e,))
        return False


def available() -> bool:
    return ensure_fusednorm_op()
