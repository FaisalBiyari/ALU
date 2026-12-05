# SPDX-License-Identifier: GPL-3.0-only
# alu_qwen3827.gdn_decode — OOT pluggable layer: GDN decode via the ALU kernel.
#
# Out-of-tree replacement for the in-tree
# ``vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn.QwenGatedDeltaNetAttention``
# (a PluggableLayer subclass). Registered by the add-on's general_plugins EP via
# ``register_oot`` (op_registry_oot). When registered, vLLM's own ``__new__``
# instantiates THIS class instead of the stock one — no host file is touched.
#
# WHY TWO OVERRIDES (0.9.3):
#   On ROCm the GDN decode path is  forward_hip -> torch.ops.vllm.qwen_gdn_
#   attention_core -> _forward_core_rocm -> _forward_core_decode_aiter  (when the
#   aiter package's RDNA GDN kernels are available, as on this box). The earlier
#   add-on only overrode _forward_core_decode_non_spec (the CUDA / aiter-
#   unavailable path), which ROCm NEVER calls — so the ALU GDN decode was dead
#   and stock's slower aiter Triton fused kernel ran instead (the ~30% gap vs the
#   reference stack, which ran ALU gdn_dec_v4). 0.9.3 adds the override of the
#   method ROCm actually runs, so the validated ALU gdn_dec_v4 is reachable on
#   stock. Both overrides share the same kernel + guards; every failing guard
#   falls through to super() (bit-identical stock), so non-target boxes, ALU-
#   disable, or unexpected shapes are unchanged.
#
# Both overrides route to the native ``_C.gdn_dec`` / ``_C.gdn_dec_v4`` kernel
# (the validated reference 0.11.1 delta, already present in the alu-attn base wheel —
# 0.9.3 adds no kernel, it only makes it reachable).
from __future__ import annotations

import logging
import os

import torch

from alu_attn.hardware import env_set
from alu_attn.numerics import gdn_decode_reason
from alu_qwen3827.policy import resolve_addon_capability

_logger = logging.getLogger("alu_qwen3827.gdn_decode")

# Import the stock class + the ALU engine at module import (safe: this module is
# imported only from the add-on's general_plugins EP, i.e. AFTER vLLM is fully
# loaded).
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (  # noqa: E402
    QwenGatedDeltaNetAttention as _StockGDN,
)

_ALU_GDN = None
_ALU_GDN_V4 = None
_DECAY_FP32_OK = False
_VALIDATE_SLOTS = None
try:
    import alu_attn as _alu_pkg

    _ALU_GDN = _alu_pkg._C.gdn_dec
    _ALU_GDN_V4 = getattr(_alu_pkg._C, "gdn_dec_v4", None)
    _DECAY_FP32_OK = getattr(_alu_pkg._C, "GDN_DECAY_DTYPE_ABI", 0) == 1
    if getattr(_alu_pkg._C, "GDN_SLOT_VALIDATION_ABI", 0) == 1:
        _VALIDATE_SLOTS = _alu_pkg._C.gdn_validate_slots
except Exception as _e:  # noqa: BLE001 - loud, never silent
    _logger.error("alu-qwen3827: _C.gdn_dec import FAILED: %r (GDN decode will use stock)", _e)

# Which kernel to use when GDN decode is enabled. The reference stack validated "2" (= gdn_dec_v4,
# the sync-free v4). Default v4; falls back to v2 (gdn_dec) if v4 is absent.
_PREF = "v4"

# The capability resolution (torch device query) is cached once per process —
# it must NOT run on every decode step (48 layers x per-token). Set
# ALU_QWEN3827_RESOLVE=1 to force a re-resolve (used by tests/re-probes).
_CAP_CACHE: dict | None = None

# One-shot "engaged" evidence for the aiter path (WARNING so it survives vLLM's
# INFO filtering of third-party loggers) — the verification hook.
_AITER_ACTIVE_N = 0
_NONSPEC_ACTIVE_N = 0
_INIT_N = 0


def _cap() -> dict:
    global _CAP_CACHE
    if _CAP_CACHE is None or env_set("ALU_QWEN3827_RESOLVE"):
        _CAP_CACHE = resolve_addon_capability()
    return _CAP_CACHE


def _fn():
    if _VALIDATE_SLOTS is None:
        return None
    return _ALU_GDN_V4 if (_PREF == "v4" and _ALU_GDN_V4 is not None) else _ALU_GDN


def _precision_reason(mixed, a, b, layer, state, idx, out):
    reason = gdn_decode_reason(mixed, a, b, layer.A_log, layer.dt_bias,
                               state, idx, out)
    if not _DECAY_FP32_OK and (layer.A_log.dtype == torch.float32 or layer.dt_bias.dtype == torch.float32):
        return "native GDN decay dtype ABI missing; rebuild engine"
    return reason


def _log_active(prefix):
    global _AITER_ACTIVE_N
    _AITER_ACTIVE_N += 1
    if _AITER_ACTIVE_N == 1:
        _logger.warning(
            "[alu-qwen3827] GDN decode (aiter path): ALU %s kernel ACTIVE "
            "(first decode call; pid=%d, layer=%s)", _PREF, os.getpid(), prefix,
        )
    elif _AITER_ACTIVE_N % 2048 == 0:
        _logger.info("alu-qwen3827: GDN aiter decode ALU call count = %d", _AITER_ACTIVE_N)


class AluQwenGatedDeltaNetAttention(_StockGDN):  # type: ignore[misc, valid-type]
    """OOT Qwen GDN attention with the native gfx1030 GDN decode kernel.

    Everything is inherited from the stock class except the decode paths
    (``_forward_core_decode_aiter`` = the ROCm path, and
    ``_forward_core_decode_non_spec`` = the CUDA / aiter-unavailable path,
    which is the one this box actually runs), both routed to the ALU kernel
    when the policy is active.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        global _INIT_N
        _INIT_N += 1
        if _INIT_N == 1:
            _logger.warning(
                "[alu-qwen3827] GDN OOT swap CONFIRMED: first layer instance is "
                "AluQwenGatedDeltaNetAttention (pid=%d, prefix=%s)",
                os.getpid(), getattr(self, "prefix", "?"),
            )

    def _forward_core_decode_aiter(
        self,
        qkvz: torch.Tensor,
        ba: torch.Tensor,
        z_out: torch.Tensor,
        core_attn_out: torch.Tensor,
        attn_metadata,
    ):
        # The ROCm aiter decode path (forward_hip -> _forward_core_rocm). This
        # box has aiter UNAVAILABLE so the non_spec path is the active one; this
        # override covers aiter-capable boxes (wheel must work regardless).
        cap = _cap()
        if not cap["GDN_DECODE"]["enabled"]:
            return super()._forward_core_decode_aiter(qkvz, ba, z_out, core_attn_out, attn_metadata)
        fn = _fn()
        if fn is None:
            return super()._forward_core_decode_aiter(qkvz, ba, z_out, core_attn_out, attn_metadata)
        # Only pure non-spec decode (mirrors _forward_core_rocm's dispatch cond).
        if (
            getattr(attn_metadata, "num_prefills", 0) != 0
            or getattr(attn_metadata, "spec_sequence_masks", None) is not None
            or getattr(attn_metadata, "num_decodes", 0) <= 0
        ):
            return super()._forward_core_decode_aiter(qkvz, ba, z_out, core_attn_out, attn_metadata)

        num_actual = attn_metadata.num_actual_tokens
        state_idx_full = attn_metadata.non_spec_state_indices_tensor

        # 1. Unpack the packed qkvz/ba -> mixed_qkv, z, b, a (stock's own logic).
        mixed_qkv, z_view, b, a = self.prepare_gdn_attention_core_inputs(
            qkvz, ba, num_actual
        )
        # 2. Stock conv (identical to the non_spec / reference-stack path).
        self_kv_cache = self.kv_cache
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            is_conv_state_dim_first,
            causal_conv1d_update,
        )

        conv_state = (
            self_kv_cache[0]
            if is_conv_state_dim_first()
            else self_kv_cache[0].transpose(-1, -2)
        )
        ssm_state = self_kv_cache[1]
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        state_idx = state_idx_full[:num_actual]
        out_buf = core_attn_out[:num_actual].unsqueeze(1)
        reason = _precision_reason(mixed_qkv[:num_actual], a[:num_actual], b[:num_actual],
                                   self, ssm_state, state_idx, out_buf)
        if reason:
            return super()._forward_core_decode_aiter(qkvz, ba, z_out, core_attn_out, attn_metadata)
        if z_out is not None and z_view is not None:
            z_out.copy_(z_view.reshape(z_out.shape))
        # Replay-time slot validation precedes the stateful convolution.
        if conv_state.device != ssm_state.device or conv_state.size(0) != ssm_state.size(0):
            raise RuntimeError("GDN convolution and recurrent slot storage disagree")
        _VALIDATE_SLOTS(state_idx, ssm_state.size(0))
        # Stateful convolution begins here. A later failure must not replay it.
        mixed_qkv_non_spec = causal_conv1d_update(
            mixed_qkv[:num_actual],
            conv_state,
            conv_weights,
            self.conv1d.bias,
            self.activation,
            conv_state_indices=state_idx_full[:num_actual],  # type: ignore[index]
            validate_data=False,
        )
        fn(
            mixed_qkv_non_spec, a[:num_actual], b[:num_actual], self.A_log,
            self.dt_bias, ssm_state, state_idx, out_buf, self.head_k_dim ** -0.5,
        )
        _log_active(getattr(self, "prefix", "?"))
        return

    def _forward_core_decode_non_spec(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
        attn_metadata,
    ):
        # --- policy gate (code-driven; no env read at call time) ---
        cap = _cap()   # cached (was resolve_addon_capability() = device query
                       # on EVERY layer, EVERY token — a real perf bug)
        if not cap["GDN_DECODE"]["enabled"]:
            return super()._forward_core_decode_non_spec(
                mixed_qkv=mixed_qkv, b=b, a=a,
                core_attn_out=core_attn_out, attn_metadata=attn_metadata,
            )
        fn = _fn()
        if fn is None:
            return super()._forward_core_decode_non_spec(
                mixed_qkv=mixed_qkv, b=b, a=a,
                core_attn_out=core_attn_out, attn_metadata=attn_metadata,
            )
        # --- exact stock body up to the dispatch point (mirrors the reference stack) ---
        non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor  # noqa: E501
        self_kv_cache = self.kv_cache
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            is_conv_state_dim_first,
            causal_conv1d_update,
        )

        conv_state = (
            self_kv_cache[0]
            if is_conv_state_dim_first()
            else self_kv_cache[0].transpose(-1, -2)
        )
        ssm_state = self_kv_cache[1]
        num_actual_tokens = attn_metadata.num_actual_tokens

        state_idx = non_spec_state_indices_tensor[:num_actual_tokens]
        out_buf = core_attn_out[:num_actual_tokens].unsqueeze(1)
        reason = _precision_reason(mixed_qkv[:num_actual_tokens], a[:num_actual_tokens],
                                   b[:num_actual_tokens], self, ssm_state, state_idx, out_buf)
        if reason:
            return super()._forward_core_decode_non_spec(
                mixed_qkv=mixed_qkv, b=b, a=a,
                core_attn_out=core_attn_out, attn_metadata=attn_metadata,
            )
        mixed_qkv = mixed_qkv[:num_actual_tokens]
        b = b[:num_actual_tokens]
        a = a[:num_actual_tokens]

        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        if conv_state.device != ssm_state.device or conv_state.size(0) != ssm_state.size(0):
            raise RuntimeError("GDN convolution and recurrent slot storage disagree")
        _VALIDATE_SLOTS(state_idx, ssm_state.size(0))
        mixed_qkv_non_spec = causal_conv1d_update(
            mixed_qkv,
            conv_state,
            conv_weights,
            self.conv1d.bias,
            self.activation,
            conv_state_indices=non_spec_state_indices_tensor[:num_actual_tokens],  # type: ignore[index]
            validate_data=False,
        )
        # Do not fall back after convolution/state mutation has started.
        fn(
            mixed_qkv_non_spec, a, b, self.A_log, self.dt_bias,
            ssm_state, state_idx, out_buf, self.head_k_dim ** -0.5,
        )
        global _NONSPEC_ACTIVE_N
        _NONSPEC_ACTIVE_N += 1
        if _NONSPEC_ACTIVE_N == 1:
            _logger.warning(
                "[alu-qwen3827] GDN decode (non_spec path): ALU %s kernel ACTIVE "
                "(first decode call; pid=%d, layer=%s)",
                _PREF, os.getpid(), getattr(self, "prefix", "?"),
            )
        elif _NONSPEC_ACTIVE_N % 2048 == 0:
            _logger.info("alu-qwen3827: GDN non_spec decode ALU call count = %d", _NONSPEC_ACTIVE_N)

        return
