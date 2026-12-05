# SPDX-License-Identifier: GPL-3.0-only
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
from alu_attn.integration import install_oot, method_compatible
from vllm import envs
from vllm.model_executor.custom_op import op_registry_oot
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm

__all__ = ["AluGemmaRMSNorm", "AluRMSNorm", "register_norm_oot"]


def _gate_ok(x: torch.Tensor, residual: torch.Tensor | None, w: torch.Tensor) -> bool:
    """Conservative gate: any mismatch -> stock path (bit-identical).
    NB: x.is_cuda is a *property* in this ROCm torch build -> use
    x.device.type == "cuda" (build-independent)."""
    if residual is None or x.dtype != torch.float16 or residual.dtype != x.dtype:
        return False
    if (x.dim() < 2 or x.stride(-1) != 1 or not x.is_contiguous()
            or x.device.type != "cuda"):
        return False
    if not (residual.shape == x.shape and residual.is_contiguous()
            and residual.device == x.device and x.shape[-1] > 0 and x.shape[-1] % 8 == 0):
        return False
    return (w.dtype == torch.float16 and w.device == x.device and w.is_contiguous()
            and w.shape == (x.shape[-1],))


class AluGemmaRMSNorm(GemmaRMSNorm):
    """GemmaRMSNorm: the ALU kernel folds in the +1 (weight passed raw)."""

    def forward_native(self, x: torch.Tensor,
                       residual: torch.Tensor | None = None):
        if (not getattr(envs, "VLLM_BATCH_INVARIANT", False)
                and _gate_ok(x, residual, self.weight)
                and getattr(self, "var_hidden_size", None) in (None, x.shape[-1])):
            op = getattr(torch.ops.vllm, "alu_fusednorm", None)
            if op is not None:
                return op(x, residual, self.weight, float(self.variance_epsilon))
        return super().forward_native(x, residual)


class AluRMSNorm(RMSNorm):
    """Compatibility class; ordinary RMSNorm uses the original host path.

    Subtracting one from an FP16 weight to adapt a Gemma kernel loses
    precision. A dedicated, numerically qualified RMSNorm path is required.
    """
    pass


def register_norm_oot() -> list[str]:
    """Register the OOT CustomOp classes (never clobbers a host-provided OOT
    of the same name). Returns the registered class names."""
    if not ensure_fusednorm_op():
        return []
    registered = []
    for base, mine in ((GemmaRMSNorm, AluGemmaRMSNorm),):
        # KEY = the class __name__ (what CustomOp.__new__ looks up). The OOT
        # class inherits the stock `name` op attribute (e.g. "gemma_rms_norm"),
        # so enabled()/bookkeeping stays identical to stock — we do NOT touch it.
        cname = base.__name__
        if method_compatible(base, "forward_native", 3) and install_oot(op_registry_oot, cname, mine):
            registered.append(cname)
    return registered
