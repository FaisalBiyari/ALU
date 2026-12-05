# SPDX-License-Identifier: GPL-3.0-only
# alu_attn.oot_act — 0.9.5: OOT CustomOp replacement routing vLLM's SwiGLU
# activation (SiluAndMul) to the ALU-native gfx1030 kernel.
#
# OFFICIAL extension point (no monkey-patch, no host edits): stock
# CustomOp.__new__ consults op_registry_oot[cls.__name__] at instantiation —
# the same surface as the norm (0.9.3) and GDN-prefill (0.9.4) swaps.
#
# Dispatch: we override forward_native — the method reached in BOTH
# production modes (mode:0 custom_ops + mode:3 inductor, where it is compiled
# as a single opaque vllm.alu_siluact graph node).
from __future__ import annotations

import torch
from alu_attn.integration import install_oot, method_compatible
from vllm import envs

from vllm.model_executor.custom_op import op_registry_oot
from vllm.model_executor.layers.activation import SiluAndMul

__all__ = ["AluSiluAndMul", "register_act_oot"]


class AluSiluAndMul(SiluAndMul):
    """SwiGLU: the ALU kernel (opaque graph-safe op) with stock fallback."""

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        op = getattr(torch.ops.vllm, "alu_siluact", None)
        if (op is not None and not getattr(envs, "VLLM_BATCH_INVARIANT", False)
                and x.dtype == torch.float16 and x.device.type == "cuda"
                and x.dim() in (2, 3) and x.shape[-1] >= 16 and x.shape[-1] % 16 == 0
                and x.is_contiguous()):
            return op(x)
        return super().forward_native(x)


def register_act_oot() -> list[str]:
    """Register the OOT act class (never clobbers a host-provided OOT).
    Returns the registered class names."""
    from alu_attn.siluact import ensure_siluact_op
    if not ensure_siluact_op():
        return []
    cname = SiluAndMul.__name__
    if method_compatible(SiluAndMul, "forward_native", 2) and install_oot(op_registry_oot, cname, AluSiluAndMul):
        return [cname]
    return []
