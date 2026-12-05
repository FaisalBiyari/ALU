# SPDX-License-Identifier: GPL-3.0-only
"""Single owner of the vLLM GDN decode integration (engine and add-on).

Use the host's OOT layer registry, never replace a host CUDA dispatcher
implementation. Only known pure non-spec decode calls enter ALU. After any
mutation begins, errors propagate; stock must not repeat a partial update.
"""
from __future__ import annotations

import logging
from alu_attn.integration import host_supported, host_version, startup_once, method_compatible, install_oot
from alu_attn.hardware import component_status, env_set

_log = logging.getLogger(__name__)
_engaged = 0
_failed = 0
_layer_class = None


def _build_layer(stock, modern, validate, legacy, host_conv, dim_first, host_env):
    from alu_attn.numerics import gdn_decode_reason, legacy_conv_reason
    import torch

    class AluQwenGatedDeltaNetAttention(stock):
        """Host layer with a pre-dispatch gate for ALU recurrent decode."""

        def _alu_plan(self, mixed, a, b, out, meta):
            if (not getattr(host_env, "VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE", True)
                    or getattr(host_env, "VLLM_BATCH_INVARIANT", False)
                    or meta is None
                    or getattr(meta, "num_prefills", None) != 0
                    or getattr(meta, "spec_sequence_masks", None) is not None
                    or getattr(meta, "num_decodes", 0) <= 0):
                return None
            n = getattr(meta, "num_actual_tokens", 0)
            ids = getattr(meta, "non_spec_state_indices_tensor", None)
            if (n <= 0 or ids is None or n > mixed.shape[0] or n > out.shape[0]
                    or getattr(self, "head_k_dim", None) != 128 or getattr(self, "head_v_dim", None) != 128):
                return None
            caches = getattr(self, "kv_cache", None)
            if caches is None or len(caches) < 2:
                return None
            cs = caches[0] if dim_first() else caches[0].transpose(-1, -2)
            ss = caches[1]
            if cs.dim() != 3 or ss.dim() != 4 or cs.device != ss.device or cs.size(0) != ss.size(0):
                return None
            mixed, a, b, out, idx = mixed[:n], a[:n], b[:n], out[:n].unsqueeze(1), ids[:n]
            use_legacy = not env_set("ALU_GDN_DECODE_NONFUSED", default=True)
            if (use_legacy and legacy is None) or (not use_legacy and modern is None):
                return None
            if gdn_decode_reason(mixed, a, b, self.A_log, self.dt_bias, ss, idx, out,
                                 legacy=use_legacy):
                return None
            cw = self.conv1d.weight
            if cw.dim() != 3 or cw.size(1) != 1 or cw.size(2) != 4:
                return None
            cw = cw.view(cw.size(0), cw.size(2))
            bias = self.conv1d.bias
            if getattr(self, "activation", None) not in ("silu", "swish"):
                return None
            if legacy_conv_reason(mixed, ss, cs, cw, bias):
                return None
            # All pointer/shape gates precede either path's state mutation.
            if (mixed.data_ptr() % 16 or ss.data_ptr() % 16
                    or mixed.stride(0) % 8 or ss.stride(0) % (8 if use_legacy else 4)):
                return None
            return mixed, a, b, out, idx, cs, ss, cw, bias, use_legacy

        def _alu_execute(self, plan):
            global _engaged, _failed
            mixed, a, b, out, idx, cs, ss, cw, bias, use_legacy = plan
            try:
                if use_legacy:
                    # The historical native convolution overwrites its input;
                    # retain the stock input contract by making a private copy.
                    H = (mixed.size(1) - out.size(2) * 128) // 256
                    legacy.gdn_decode_fused(mixed.clone(), a, b, self.A_log, self.dt_bias,
                        cw, bias, cs, ss, idx, out.squeeze(1), H, out.size(2),
                        float(self.head_k_dim ** -0.5))
                else:
                    validate(idx, ss.size(0))
                    convolved = host_conv(mixed, cs, cw, bias, self.activation,
                                          conv_state_indices=idx, validate_data=False)
                    modern(convolved, a, b, self.A_log, self.dt_bias, ss, idx, out,
                           float(self.head_k_dim ** -0.5))
            except Exception:
                _failed += 1
                raise
            _engaged += 1
            if _engaged == 1:
                _log.warning("ALU GDN decode native dispatch engaged (%s)", "legacy" if use_legacy else "modern")

        def _forward_core_decode_aiter(self, qkvz, ba, z_out, core_attn_out, attn_metadata):
            host = super()._forward_core_decode_aiter
            n = getattr(attn_metadata, "num_actual_tokens", 0)
            if (n <= 0 or getattr(attn_metadata, "num_prefills", None) != 0
                    or getattr(attn_metadata, "spec_sequence_masks", None) is not None
                    or getattr(attn_metadata, "num_decodes", 0) <= 0):
                return host(qkvz, ba, z_out, core_attn_out, attn_metadata)
            mixed, z_view, b, a = self.prepare_gdn_attention_core_inputs(qkvz, ba, n)
            plan = self._alu_plan(mixed, a, b, core_attn_out, attn_metadata)
            if plan is None:
                return host(qkvz, ba, z_out, core_attn_out, attn_metadata)
            if z_out is not None and z_view is not None:
                z_out.copy_(z_view.reshape(z_out.shape))
            return self._alu_execute(plan)

        def _forward_core_decode_non_spec(self, mixed_qkv, b, a, core_attn_out, attn_metadata):
            plan = self._alu_plan(mixed_qkv, a, b, core_attn_out, attn_metadata)
            if plan is None:
                return super()._forward_core_decode_non_spec(mixed_qkv, b, a, core_attn_out, attn_metadata)
            return self._alu_execute(plan)

    AluQwenGatedDeltaNetAttention.name = stock.__name__
    return AluQwenGatedDeltaNetAttention


@startup_once
def install_gdn_decode_hook(_env_set=None, _on_gfx1030=None):
    """Historical entry point, now a non-clobbering OOT layer registration."""
    global _layer_class
    status = component_status("GDN_DECODE")
    if not status.eligible or not host_supported(host_version()):
        return False
    try:
        from vllm import envs
        from vllm.model_executor.custom_op import op_registry_oot
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention as stock, causal_conv1d_update, is_conv_state_dim_first)
        if stock.__name__ in op_registry_oot:
            _log.warning("GDN OOT owner already present; ALU leaves it untouched")
            return False
        if not all(method_compatible(stock, name, argc) for name, argc in (
            ("_forward_core_decode_aiter", 6), ("_forward_core_decode_non_spec", 6),
            ("prepare_gdn_attention_core_inputs", 4))):
            _log.warning("GDN host method signature drift; host layer retained")
            return False
        modern = validate = legacy = None
        if env_set("ALU_GDN_DECODE_NONFUSED", default=True):
            from alu_attn import _C
            if (getattr(_C, "GDN_SLOT_VALIDATION_ABI", 0) != 1
                    or getattr(_C, "GDN_DECAY_DTYPE_ABI", 0) != 1):
                return False
            modern = getattr(_C, "gdn_dec_v4", None) or getattr(_C, "gdn_dec", None)
            validate = getattr(_C, "gdn_validate_slots", None)
            if not callable(modern) or not callable(validate):
                return False
        else:
            from alu_attn import gdn_decode_ext
            if (getattr(gdn_decode_ext, "GDN_LEGACY_PRECISION_ABI", 0) != 1
                    or getattr(gdn_decode_ext, "GDN_SLOT_VALIDATION_ABI", 0) != 1):
                return False
            if not callable(getattr(gdn_decode_ext, "gdn_decode_fused", None)):
                return False
            legacy = gdn_decode_ext
        mine = _build_layer(stock, modern, validate, legacy, causal_conv1d_update,
                            is_conv_state_dim_first, envs)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        _log.warning("GDN OOT preflight failed; host retained: %s", exc)
        return False
    if install_oot(op_registry_oot, stock.__name__, mine):
        _layer_class = mine
        _log.warning("ALU GDN OOT layer registered; host dispatcher unchanged")
        return True
    return False


def engagement_stats():
    return {"engaged": _engaged, "failed": _failed}
