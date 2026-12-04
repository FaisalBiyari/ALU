# SPDX-License-Identifier: GPL-3.0-or-later
# alu_attn.oot_norm — rev-C: OOT CustomOp replacements routing vLLM's
# RMSNorm-family forwards to the ALU-native gfx1030 fused kernel.
#
# OFFICIAL extension point (no monkey-patch, no host edits): stock
# CustomOp.__new__ consults op_registry_oot[cls.__name__] at instantiation —
# the same surface the Qwen3.8 add-on uses for the PluggableLayer linears.
#
# Imported ONLY from alu_attn.plugin (the vllm.general_plugins EP, which vLLM
# calls after `import vllm` completes), so top-level vllm imports here are
# safe (unlike the platform EP module, which must stay vllm-free).
#
# Dispatch: we override forward_native — the method reached in BOTH
# production modes:
#   mode:0 (custom_ops all)  : enabled -> forward_hip -> forward_cuda
#                              -> our forward_native
#   mode:3 (inductor, none)  : disabled -> maybe_compile(forward_native); our
#                              opaque torch op is the single graph node.
from __future__ import annotations

import torch

from alu_attn.fusednorm import ensure_fusednorm_op
from vllm.model_executor.custom_op import op_registry_oot
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm

__all__ = ["AluGemmaRMSNorm", "AluRMSNorm", "register_norm_oot"]


def _gate_ok(x: torch.Tensor, residual: torch.Tensor | None, w: torch.Tensor) -> bool:
    """Conservative gate: any mismatch -> stock path (bit-identical).
    NB: x.is_cuda is a *property* in this ROCm torch build -> use
    x.device.type == "cuda" (build-independent)."""
    if residual is None or x.dtype != torch.float16:
        return False
    if (x.dim() < 2 or x.stride(-1) != 1 or not x.is_contiguous()
            or x.device.type != "cuda"):
        return False
    if not (residual.shape == x.shape and residual.is_contiguous()
            and x.shape[-1] % 8 == 0):
        return False
    return (w.dtype == torch.float16 and w.device.type == "cuda"
            and w.shape == (x.shape[-1],))


class AluGemmaRMSNorm(GemmaRMSNorm):
    """GemmaRMSNorm: the ALU kernel folds in the +1 (weight passed raw)."""

    def forward_native(self, x: torch.Tensor,
                       residual: torch.Tensor | None = None):
        if _gate_ok(x, residual, self.weight):
            op = getattr(torch.ops.vllm, "alu_fusednorm", None)
            if op is not None and ensure_fusednorm_op():
                return op(x, residual, self.weight, float(self.variance_epsilon))
        return super().forward_native(x, residual)


class AluRMSNorm(RMSNorm):
    """RMSNorm (no +1): pass weight-1 so the kernel's (w+1) == w."""

    def forward_native(self, x: torch.Tensor,
                       residual: torch.Tensor | None = None):
        if _gate_ok(x, residual, self.weight):
            op = getattr(torch.ops.vllm, "alu_fusednorm", None)
            if op is not None and ensure_fusednorm_op():
                return op(x, residual, self.weight - 1.0, float(self.variance_epsilon))
        return super().forward_native(x, residual)


def register_norm_oot() -> list[str]:
    """Register the OOT CustomOp classes (never clobbers a host-provided OOT
    of the same name). Returns the registered class names."""
    registered = []
    for base, mine in ((GemmaRMSNorm, AluGemmaRMSNorm), (RMSNorm, AluRMSNorm)):
        # KEY = the class __name__ (what CustomOp.__new__ looks up). The OOT
        # class inherits the stock `name` op attribute (e.g. "gemma_rms_norm"),
        # so enabled()/bookkeeping stays identical to stock — we do NOT touch it.
        cname = base.__name__
        if cname in op_registry_oot:
            continue
        op_registry_oot[cname] = mine
        registered.append(cname)
    return registered
