# SPDX-License-Identifier: GPL-3.0-only
# alu_attn.gdn_decode — 0.9.6 GDN decode override (general wheel).
#
# Replaces BOTH stock decode Triton kernels (causal_conv1d_update +
# fused_recurrent_gated_delta_rule_packed_decode) with ONE fused from-scratch
# gfx1030 HIP kernel (gdn_decode_ext.gdn_decode_fused).
#
# MECHANISM (verified Gates 3/4/5b): stock registers qwen_gdn_attention_core via
# direct_register_custom_op at MODEL-MODULE import (STAGE3 of probe 5b — NOT at
# import vllm / general_plugins EP, and NOT at import vllm.model_executor.models).
# A base op registered AFTER a torch.library CUDA impl overwrites it (Gate 4);
# the one registered AFTER the base wins (Gate 3). Therefore: at the EP we
# force-import the GDN module (registers the base op NOW), then install our CUDA
# override — which is then last and wins. The override is a genuine official
# torch.library CUDA-key override; when not engaged it delegates to the stock
# op_func bit-identically (no monkey-patching of model behavior).
from __future__ import annotations

_GDN_MODULE = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
_OP = "qwen_gdn_attention_core"
_ext = None
_engaged = 0
_failed = 0
_dbg = {}


def _ext_loaded():
    global _ext
    if _ext is None:
        try:
            from alu_attn import gdn_decode_ext as _e
            _ext = _e
        except Exception:
            _ext = False
    return _ext or None


def _stock_op_func(module):
    """The stock base op_func (to delegate to when not engaged)."""
    # direct_register_custom_op captured op_func in its closure; but the module
    # also defines it as a plain function -> import it directly.
    return module.qwen_gdn_attention_core


def _resolve_layer_name(module, layer_name):
    try:
        return module._resolve_layer_name(layer_name)
    except Exception:
        return layer_name


def _alu_gdn_decode(qkv_or_qkvz, b_or_ba, a_or_z_out, core_attn_out,
                    layer_name, use_aiter=False, _module=None):
    """CUDA-key override of qwen_gdn_attention_core. Pure-decode -> ALU fused
    kernel; everything else (prefill / spec / use_aiter / gate-miss / failure)
    -> delegate to stock before mutation; failures after mutation propagate."""
    global _engaged, _failed
    # BOUNDED diagnostic (once per process): proves the override is ENTERED and
    # reveals WHICH gate condition delegates, so "registered but never engaged"
    # is never silent.
    if _engaged == 0 and _failed == 0 and not _dbg.get("entered"):
        _dbg["entered"] = True
        print("[alu-attn] GDN decode override ENTERED (call #1) use_aiter=%s"
              % use_aiter, flush=True)
    stock = None
    if _module is not None:
        try:
            stock = _module.qwen_gdn_attention_core
        except Exception:
            stock = None

    # Never retry a stateful op: even a failed launch may have updated the
    # convolution cache or recurrent state. Stock errors propagate too.
    mutation_started = False

    def _delegate():
        nonlocal mutation_started
        if stock is None:
            raise RuntimeError("GDN stock delegate unavailable; refusing recursive CUDA-op dispatch")
        mutation_started = True
        return stock(qkv_or_qkvz, b_or_ba, a_or_z_out, core_attn_out,
                     layer_name, use_aiter)

    try:
        if use_aiter or _module is None:
            return _delegate()
        import vllm.envs as envs
        if getattr(envs, "VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE", True) is False:
            if _dbg.get("enter") is None:
                _dbg["enter"] = ("env-off",)
            return _delegate()
        from vllm.forward_context import get_forward_context
        fc = get_forward_context()
        try:
            self = fc.no_compile_layers[_resolve_layer_name(_module, layer_name)]
        except Exception as _re:
            if _dbg.get("enter") is None:
                _dbg["enter"] = ("no_compile_layers-miss", repr(_re)[:80])
            return _delegate()
        am = fc.attn_metadata
        if isinstance(am, dict):
            _pfx = getattr(self, "prefix", None)
            am = am.get(_pfx)
            if _dbg.get("enter") is None:
                _dbg["enter"] = ("am-dict", "prefix=%r" % (_pfx,),
                                 "am-after-get=%s" % (am is not None),
                                 "dict-keys=%s" % (sorted(am.keys()) if
                                 isinstance(am, dict) else None))
        if _dbg.get("enter") is None:
            _dbg["enter"] = ("gates", "am_none=%s" % (am is None),
                             "enable=%s" % getattr(self,
                             "enable_packed_recurrent_decode", None),
                             "spec=%s" % (getattr(am, "spec_sequence_masks",
                             "n/a") is None if am is not None else "amnone"),
                             "num_prefills=%s" % (getattr(am, "num_prefills",
                             "n/a") if am is not None else "amnone"),
                             "num_decodes=%s" % (getattr(am, "num_decodes",
                             "n/a") if am is not None else "amnone"))
            print("[alu-attn] GDN decode first-call gates: %s" % (_dbg["enter"],),
                  flush=True)
        if (am is not None
                and getattr(self, "enable_packed_recurrent_decode", True)
                and am.spec_sequence_masks is None
                and am.num_prefills == 0
                and am.num_decodes > 0):
            n = am.num_actual_tokens
            kv = self.kv_cache
            from vllm.model_executor.layers.mamba.mamba_utils import (
                is_conv_state_dim_first)
            cs = kv[0] if is_conv_state_dim_first() else kv[0].transpose(-1, -2)
            ss = kv[1]
            H = self.num_k_heads // self.tp_size
            HV = self.num_v_heads // self.tp_size
            Kd = self.head_k_dim
            Vd = self.head_v_dim
            # TP-GENERAL SHAPE GATE: the gfx1030 fused kernel is now TP-agnostic —
            # D (packed conv dim) and the v-offset are derived AT RUNTIME from
            # H/K/HV/V, so it works at ANY TP. The gate admits any GDN with
            # K=V=128 (the kernel's compile-fixed head-dims) and a valid GQA ratio
            # (HV divisible by H, so i_h = hv/(HV//H) is exact). For Qwen3.8-27B
            # (global 16 key / 48 value heads) that is exactly TP 1/2/4/8:
            #   TP1 (H,HV)=(16,48) D=10240 | TP2 (8,24) D=5120 |
            #   TP4 (4,12) D=2560 | TP8 (2,6) D=1280.
            # Any other head-dim / non-divisible GQA -> delegate to stock (the
            # general wheel never runs a kernel on a shape it was not verified for).
            if not (Kd == 128 and Vd == 128 and H >= 1 and HV >= 1
                    and HV % H == 0):
                if _engaged + _failed == 0:
                    print("[alu-attn] GDN decode: per-rank (H,HV,K,V,tp)="
                          f"({H},{HV},{Kd},{Vd},{self.tp_size}) not a verified "
                          "K=V=128 GQA-GDN -> delegating to stock.", flush=True)
                return _delegate()
            cw = self.conv1d.weight
            cw = cw.view(cw.size(0), cw.size(2))
            idx = am.non_spec_state_indices_tensor[:n]
            mixed = qkv_or_qkvz[:n]
            b = b_or_ba[:n]
            a = a_or_z_out[:n]
            co = core_attn_out[:n]
            # Validate the selected precision contract before any state update.
            import torch
            from alu_attn.hardware import env_set
            from alu_attn.numerics import gdn_decode_reason, legacy_conv_reason

            _outbuf = co.unsqueeze(1)
            _v4 = None
            decay_fp32_ok = False
            if env_set("ALU_GDN_DECODE_NONFUSED", default=True):
                try:
                    from alu_attn import _C as _alu_C
                    _v4 = (_alu_C.gdn_dec_v4 if getattr(_alu_C, "GDN_SLOT_VALIDATION_ABI", 0) == 1 else None)
                    decay_fp32_ok = getattr(_alu_C, "GDN_DECAY_DTYPE_ABI", 0) == 1
                except Exception:
                    _v4 = None
            if _v4 is not None:
                reason = gdn_decode_reason(mixed, a, b, self.A_log, self.dt_bias,
                                           ss, idx, _outbuf)
                if not decay_fp32_ok and (self.A_log.dtype == torch.float32 or self.dt_bias.dtype == torch.float32):
                    reason = "native GDN decay dtype ABI missing; rebuild the engine wheel"
                if reason:
                    if not _dbg.get("precision"):
                        _dbg["precision"] = reason
                        print(f"[alu-attn] GDN decode stock fallback: {reason}", flush=True)
                    return _delegate()
                from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
                    causal_conv1d_update)
                # Validate replay-time indices before stock convolution mutates cache.
                if cs.device != ss.device or cs.size(0) != ss.size(0):
                    return _delegate()
                mutation_started = True  # any later failure is fatal, not a stock retry
                _alu_C.gdn_validate_slots(idx, ss.size(0))
                mixed_c = causal_conv1d_update(
                    mixed, cs, cw, self.conv1d.bias, self.activation,
                    conv_state_indices=idx, validate_data=False)
                _v4(mixed_c, a, b, self.A_log, self.dt_bias,
                    ss, idx, _outbuf, float(Kd ** -0.5))
                _engaged += 1
                if _engaged == 1:
                    print("[alu-attn] gdn_dec_v4 kernel ACTIVE (FP32 state)", flush=True)
                return None

            # Legacy fused extension is a DIFFERENT ABI: FP16 state and
            # decay vectors only. Never reinterpret FP32 state as FP16.
            ext = _ext_loaded()
            if ext is None or getattr(ext, "GDN_SLOT_VALIDATION_ABI", 0) != 1:
                return _delegate()
            reason = gdn_decode_reason(mixed, a, b, self.A_log, self.dt_bias,
                                       ss, idx, _outbuf, legacy=True)
            if reason is None:
                reason = legacy_conv_reason(mixed, ss, cs, cw, self.conv1d.bias)
            if reason:
                if not _dbg.get("precision"):
                    _dbg["precision"] = reason
                    print(f"[alu-attn] legacy GDN stock fallback: {reason}", flush=True)
                return _delegate()
            mutation_started = True
            ext.gdn_decode_fused(mixed, a, b, self.A_log, self.dt_bias, cw,
                                 self.conv1d.bias, cs, ss, idx, co, H, HV,
                                 float(Kd ** -0.5))
            _engaged += 1
            return None
    except Exception as e:
        _failed += 1
        if mutation_started:
            raise RuntimeError("GDN decode failed after stateful dispatch began; no retry") from e
        if _failed == 1:
            print("[alu-attn] GDN decode pre-dispatch error -> stock: %r" % (e,), flush=True)
    return _delegate()


def _make_impl(module):
    """Bound the override so it can reach the stock op_func + module."""
    stock = _module = module

    def impl(qkv_or_qkvz, b_or_ba, a_or_z_out, core_attn_out,
             layer_name: str, use_aiter: bool = False) -> None:
        return _alu_gdn_decode(qkv_or_qkvz, b_or_ba, a_or_z_out, core_attn_out,
                               layer_name, use_aiter, _module=stock)
    return impl


def install_gdn_decode_hook(_env_set=None, _on_gfx1030=None) -> bool:
    """Force-import the GDN module (registers the base op), then install the
    CUDA-key override (last -> wins). Loud on every outcome."""
    from alu_attn.hardware import component_status
    # Keep optional legacy arguments, but use one authoritative policy.
    hardware = component_status("GDN_DECODE")
    if not hardware.eligible:
        print(f"[alu-attn] GDN decode part OFF: {hardware.reason}", flush=True)
        return False
    if hardware.mode in ("override", "forced"):
        print(f"[alu-attn] GDN decode {hardware.mode}: {hardware.reason}", flush=True)

    import torch

    try:
        import importlib
        mod = importlib.import_module(_GDN_MODULE)
    except Exception as e:
        print("[alu-attn] GDN decode: GDN module import FAILED (%r) -> stock "
              "GDN decode." % (e,), flush=True)
        return False

    try:
        if torch._C._jit_get_schemas_for_operator("vllm::" + _OP):
            base_registered = True
        else:
            base_registered = False
    except Exception:
        base_registered = False

    # Register the CUDA impl on vLLM's OWN vllm_lib object — the same Library
    # direct_register_custom_op uses (it owns the op's schema). A FRESH
    # Library("vllm","FRAGMENT") object loses dispatch to the base op in the full
    # plugin-load context even when registered last (proven: gdn_bs2.py — fresh
    # lib => BASE-WON, vllm_lib => ALU-WON, same registration order). So use
    # vllm_lib; fall back to a fresh Library only if the import is unavailable.
    vllm_lib = None
    try:
        from vllm.utils.torch_utils import vllm_lib
    except Exception:
        vllm_lib = None
    try:
        lib = vllm_lib if vllm_lib is not None else torch.library.Library("vllm", "FRAGMENT")
        lib.impl(_OP, _make_impl(mod), "CUDA")
    except Exception as e:
        print("[alu-attn] GDN decode override install FAILED: %r -> stock "
              "GDN decode." % (e,), flush=True)
        return False

    print("[alu-attn] GDN decode part ON [source: wheel] — CUDA-key override of "
          "qwen_gdn_attention_core installed (base op %s; eligible pure-decode "
          "uses ALU, otherwise delegates to stock before state mutation)." % ("pre-registered" if base_registered else "registered-now"),
          flush=True)
    return True


def engagement_stats():
    return {"engaged": _engaged, "failed": _failed}
