# SPDX-License-Identifier: GPL-3.0-only
# alu_attn.siluact — 0.9.5: ALU-native SwiGLU activation (silu_and_mul) for
# gfx1030, as a graph-safe opaque torch op.
#
# Why an opaque op (not a raw pybind): SiluAndMul's forward_native IS
# inductor-compiled in production mode:3 (unlike the GDN op, which is an eager
# island). A raw pybind call would graph-break (the 0.9.3 rev-B lesson); the
# opaque vllm.* custom op is a single inductor graph node — same mechanism as
# vllm.alu_fusednorm.
#
# Semantics: out (M, d) = silu(x[m, :d]) * x[m, d:], x (M, 2d) fp16 row-major
# (gate/up interleaved per row). silu computed in fp32, rounded once (slightly
# MORE accurate than ATen's fp16 chain: 4.9e-4 vs 8.0e-4 rel vs fp32 truth).
#
# Replaces BOTH stock paths (ROCm stock has no GPU silu_and_mul op — CPU-only
# in csrc, so mode:0 falls to eager ATen and mode:3 to an inductor-fused
# Triton elementwise):
#   M=1 (decode): ALU 7.35us vs inductor 41.5us = 5.65x
#   M=8192 (prefill): ALU 472us vs inductor 468us = parity (memory-roofline)
from __future__ import annotations

import logging
import torch
from alu_attn.integration import startup_once, register_tensor_op

_logger = logging.getLogger(__name__)
_siluact_mod = None
_siluact_ok = False
_LIB = None
_logged = {"act": False}


def _get_siluact():
    global _siluact_mod
    if _siluact_mod is None:
        try:
            from alu_attn import siluact_ext as _m  # alu_attn/siluact_ext*.so
            _siluact_mod = _m
        except Exception:  # noqa: BLE001 - loud once
            _logger.warning("[alu-attn] siluact ext not importable -> stock act path")
            _siluact_mod = False
    return _siluact_mod or None


def _log_first(x2: torch.Tensor) -> None:
    if not _logged["act"]:
        _logged["act"] = True
        print(f"[alu-attn] ACT ACTIVE: first SwiGLU via ALU kernel "
              f"(x={tuple(x2.shape)}, fp16)", flush=True)


def _gate_ok(x: torch.Tensor) -> bool:
    """fp16 cuda contiguous, last dim = 2d with d%8==0, dim in (2,3).
    NB: x.is_cuda is a *property* in this ROCm torch build -> device.type."""
    if x.dtype != torch.float16 or x.device.type != "cuda":
        return False
    if x.dim() not in (2, 3) or not x.is_contiguous() or x.data_ptr() % 16:
        return False
    return x.shape[-1] % 16 == 0 and x.shape[-1] >= 16


@startup_once
def ensure_siluact_op() -> bool:
    """Register vllm.alu_siluact exactly once (pre-capture). Graph-safe."""
    global _siluact_ok, _LIB
    if _siluact_ok:
        return True
    mod = _get_siluact()
    if mod is None or not callable(getattr(mod, "silu_and_mul", None)) or getattr(mod, "ACT_VALIDATION_ABI", 0) != 1:
        return False
    try:
        def _impl(x: torch.Tensor) -> torch.Tensor:
            # runtime, concrete shapes (also under CUDA-graph capture).
            if _gate_ok(x):
                x2 = x.reshape(-1, x.shape[-1])
                d = x.shape[-1] // 2
                out2 = torch.empty((x2.shape[0], d), dtype=x.dtype,
                                   device=x.device)
                _log_first(x2)
                mod.silu_and_mul(x2, out2)
                return out2.reshape(*x.shape[:-1], d)
            # stock fallback (the production mode:3 path semantics).
            d = x.shape[-1] // 2
            return torch.nn.functional.silu(x[..., :d]) * x[..., d:]

        def _fake(x: torch.Tensor) -> torch.Tensor:
            return x.new_empty((*x.shape[:-1], x.shape[-1] // 2))

        _LIB = register_tensor_op("vllm", "alu_siluact(Tensor x) -> Tensor", _impl, _fake)
        _siluact_ok = True
        _logger.warning("[alu-attn] registered torch op vllm.alu_siluact "
                        "(graph-safe SwiGLU, gfx1030; stock fallback on gate-miss).")
        return True
    except Exception as e:  # noqa: BLE001 - loud, never silent
        _logger.warning("[alu-attn] siluact op registration FAILED: %r "
                        "(stock act path)" % (e,))
        return False


def available() -> bool:
    return ensure_siluact_op()
