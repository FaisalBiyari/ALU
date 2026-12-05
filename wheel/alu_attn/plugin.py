# SPDX-License-Identifier: GPL-3.0-only
# alu_attn.plugin — vllm.general_plugins entry point for the GENERAL wheel
# (rev 0.9.5). Called by vLLM AFTER `import vllm` completes (so the platform is
# resolved and stock's own env_override install() has already run). Registers
# the OOT CustomOp norm replacements, installs the wheel-first Triton static
# winners, swaps the from-scratch gfx1030 GDN fwd_h into the GDN chunked-prefill
# path (0.9.4), and the SwiGLU activation (0.9.5) — when the base wheel is
# active.
# Loud, never silent: every outcome (ON / OFF-by-gate / OFF-by-failure) prints
# one line at boot.
#
# The parts are INDEPENDENT: the master ALU_DISABLE gates all; each sub-var
# (ALU_DISABLE_NORM / ALU_DISABLE_TRITON_PIN / ALU_DISABLE_GDN_PREFILL /
# ALU_DISABLE_ACT) gates ONLY its part.
from __future__ import annotations


def _platform():
    """Import the policy helpers; return None (loud) if unavailable."""
    try:
        from alu_attn.platform import _env_set, _on_gfx1030
        return _env_set, _on_gfx1030
    except Exception as e:  # noqa: BLE001
        print("[alu-attn] plugin: platform module unavailable (%r) -> all "
              "parts OFF (stock path)." % (e,), flush=True)
        return None


def _install_triton_pin(_env_set, _on_gfx1030) -> None:
    """TRITON_PIN part (independent of NORM): wheel-first static winners."""
    if _env_set("ALU_DISABLE") or _env_set("ALU_DISABLE_TRITON_PIN"):
        which = "/ALU_DISABLE_TRITON_PIN" if _env_set("ALU_DISABLE_TRITON_PIN") else ""
        print("[alu-attn] TRITON_PIN part OFF (ALU_DISABLE%s) -> stock Triton "
              "autotune behavior." % which, flush=True)
        return
    try:
        from alu_attn.triton_winners import install_winners
        install_winners()
    except Exception as e:  # noqa: BLE001
        print("[alu-attn] TRITON_PIN winners install FAILED: %r -> stock "
              "Triton behavior (no wrong config)." % (e,), flush=True)


def _register_norm(_env_set, _on_gfx1030) -> None:
    """NORM part (independent of TRITON_PIN): OOT CustomOp norm swap."""
    gfx = _on_gfx1030("NORM")
    norm_off = _env_set("ALU_DISABLE_NORM")
    norm_force = _env_set("ALU_FORCE_NORM")

    if _env_set("ALU_DISABLE") or norm_off:
        which = "/ALU_DISABLE_NORM" if norm_off else ""
        print("[alu-attn] NORM part OFF (ALU_DISABLE%s) -> stock norm path."
              % which, flush=True)
        return
    if not gfx:
        if norm_force:
            print("[alu-attn] NORM part: ALU_FORCE_NORM set but this is NOT "
                  "gfx1030; the fusednorm kernel is gfx1030-compiled -> OFF "
                  "(stock norm path).", flush=True)
        return

    try:
        from alu_attn.fusednorm import ensure_fusednorm_op
        from alu_attn.oot_norm import register_norm_oot
    except Exception as e:  # noqa: BLE001
        print("[alu-attn] NORM part: module load failed (%r) -> OFF (stock "
              "norm path)." % (e,), flush=True)
        return

    if not ensure_fusednorm_op():
        print("[alu-attn] NORM part: fusednorm ext/op unavailable -> OFF "
              "(stock norm path).", flush=True)
        return

    try:
        reg = register_norm_oot()
    except Exception as e:  # noqa: BLE001
        print("[alu-attn] NORM register FAILED: %r -> OFF (stock norm path)."
              % (e,), flush=True)
        return
    if reg:
        print("[alu-attn] NORM part ON [source: wheel] — OOT CustomOp swap "
              "active for: %s" % (", ".join(reg),), flush=True)
    else:
        print("[alu-attn] NORM part: nothing to register (host OOTs already "
              "present) -> stock norm path for those classes.", flush=True)


def _register_gdn_prefill(_env_set, _on_gfx1030) -> None:
    """GDN_PREFILL part (0.9.4, independent): OOT CustomOp swap of the
    from-scratch gfx1030 GDN fwd_h (the 54% stage) into stock's GDN
    chunked-prefill glue. Model-agnostic (Qwen + Olmo GDN share the
    chunk_gated_delta_rule CustomOp). Multi-sequence prefill falls back to
    stock (the ALU fwd_h is single-sequence for now)."""
    gfx = _on_gfx1030("GDN_PREFILL")
    gdn_off = _env_set("ALU_DISABLE_GDN_PREFILL")
    gdn_force = _env_set("ALU_FORCE_GDN_PREFILL")

    if _env_set("ALU_DISABLE") or gdn_off:
        which = "/ALU_DISABLE_GDN_PREFILL" if gdn_off else ""
        print("[alu-attn] GDN_PREFILL part OFF (ALU_DISABLE%s) -> stock GDN "
              "prefill path." % which, flush=True)
        return
    if not gfx:
        if gdn_force:
            print("[alu-attn] GDN_PREFILL part: ALU_FORCE_GDN_PREFILL set but "
                  "this is NOT gfx1030; the fwd_h kernel is gfx1030-compiled "
                  "-> OFF (stock GDN prefill path).", flush=True)
        return

    try:
        from alu_attn import gdn_fwd_h_ext  # noqa: F401  (the .so)
    except Exception as e:  # noqa: BLE001
        print("[alu-attn] GDN_PREFILL part: gdn_fwd_h_ext not importable "
              "(%r) -> OFF (stock GDN prefill path)." % (e,), flush=True)
        return

    try:
        from alu_attn.gdn_hybrid import register_gdn_oot
        reg = register_gdn_oot()
    except Exception as e:  # noqa: BLE001
        print("[alu-attn] GDN_PREFILL register FAILED: %r -> OFF (stock GDN "
              "prefill path)." % (e,), flush=True)
        return
    if reg:
        print("[alu-attn] GDN_PREFILL part ON [source: wheel] — OOT CustomOp "
              "swap active for: %s (ALU fwd_h in GDN chunked-prefill; stock "
              "fwd_o + 4 Triton stages kept; multi-seq falls back to stock)."
              % (", ".join(reg),), flush=True)
    else:
        print("[alu-attn] GDN_PREFILL part: nothing to register (host OOT "
              "already present) -> stock GDN prefill path.", flush=True)


def _register_act(_env_set, _on_gfx1030) -> None:
    """ACT part (0.9.5, independent): OOT CustomOp swap of SwiGLU
    (SiluAndMul) to the from-scratch gfx1030 ALU kernel. Model-agnostic
    (every vLLM model with SwiGLU). Decode 5.65x vs inductor (M=1); prefill
    at memory-roofline parity. Gate-miss (odd/2d, non-fp16, non-cuda,
    non-contiguous) -> stock fallback (bit-identical)."""
    gfx = _on_gfx1030("ACT")
    act_off = _env_set("ALU_DISABLE_ACT")
    act_force = _env_set("ALU_FORCE_ACT")

    if _env_set("ALU_DISABLE") or act_off:
        which = "/ALU_DISABLE_ACT" if act_off else ""
        print("[alu-attn] ACT part OFF (ALU_DISABLE%s) -> stock act path."
              % which, flush=True)
        return
    if not gfx:
        if act_force:
            print("[alu-attn] ACT part: ALU_FORCE_ACT set but this is NOT "
                  "gfx1030; the siluact kernel is gfx1030-compiled -> OFF "
                  "(stock act path).", flush=True)
        return

    try:
        from alu_attn import siluact_ext  # noqa: F401  (the .so)
        from alu_attn.oot_act import register_act_oot
        from alu_attn.siluact import ensure_siluact_op
    except Exception as e:  # noqa: BLE001
        print("[alu-attn] ACT part: module load failed (%r) -> OFF (stock "
              "act path)." % (e,), flush=True)
        return

    if not ensure_siluact_op():
        print("[alu-attn] ACT part: siluact ext/op unavailable -> OFF (stock "
              "act path).", flush=True)
        return

    try:
        reg = register_act_oot()
    except Exception as e:  # noqa: BLE001
        print("[alu-attn] ACT register FAILED: %r -> OFF (stock act path)."
              % (e,), flush=True)
        return
    if reg:
        print("[alu-attn] ACT part ON [source: wheel] — OOT CustomOp swap "
              "active for: %s (ALU SwiGLU; stock fallback on gate-miss)."
              % (", ".join(reg),), flush=True)
    else:
        print("[alu-attn] ACT part: nothing to register (host OOT already "
              "present) -> stock act path.", flush=True)




def _register_gdn_decode(_env_set, _on_gfx1030):
    """0.9.7 GDN decode: replace both decode Triton kernels (causal_conv1d_update
    + fused_recurrent_gated_delta_rule_packed_decode) with two gfx1030 kernels
    (conv grid (D/64,B) one-thread-per-channel + recurrence grid B*HV
    register-resident 16-lane row-groups — coalesced float4 state, no LDS) via a
    CUDA-key torch.library override of qwen_gdn_attention_core. TP-generic (D +
    v-offset derived at runtime from H/K/HV/V; conv_b=None -> 0.0 bias).
    Pure-decode only; prefill/spec/use_aiter/shape-miss -> delegate to stock."""
    if _env_set("ALU_DISABLE") or _env_set("ALU_DISABLE_GDN_DECODE"):
        print("[alu-attn] GDN decode part OFF (disabled).", flush=True)
        return False
    if not _on_gfx1030("GDN_DECODE"):
        return False
    try:
        from alu_attn import gdn_decode as _g
    except Exception as e:
        print("[alu-attn] GDN decode: part import failed (%r) -> stock GDN "
              "decode." % (e,), flush=True)
        return False
    return _g.install_gdn_decode_hook(_env_set, _on_gfx1030)


def register_alu_plugins() -> None:
    """The base wheel's general_plugins EP (no-arg callable)."""
    helpers = _platform()
    if helpers is None:
        return
    _env_set, _on_gfx1030 = helpers
    if _env_set("ALU_DISABLE"):
        print("[alu-attn] general plugin OFF (ALU_DISABLE).", flush=True)
        return
    from alu_attn.hardware import inspect_hardware, part_disabled
    parts = ("BACKEND", "TRITON_PIN", "NORM", "ACT", "GDN_DECODE", "GDN_PREFILL", "W4A16")
    hardware = inspect_hardware(*parts)
    if not hardware.eligible:
        print(f"[alu-attn] general plugin OFF: {hardware.reason}", flush=True)
        return
    if hardware.mode in ("override", "forced"):
        print(f"[alu-attn] general plugin {hardware.mode}: {hardware.reason}", flush=True)
    # Independent backend check: forcing one component does not activate others.
    if not part_disabled("BACKEND") and inspect_hardware("BACKEND").eligible:
        from alu_attn.platform import _backend_binary_available
        ok, reason = _backend_binary_available()
        if ok:
            from alu_attn import register_torch_op
            if not register_torch_op():
                print("[alu-attn] compatibility torch operator registration failed.", flush=True)
        else:
            print(f"[alu-attn] compatibility torch operator OFF: {reason}", flush=True)
    # Independent parts (the master gate is also handled inside each).
    _install_triton_pin(_env_set, _on_gfx1030)
    _register_norm(_env_set, _on_gfx1030)
    _register_gdn_prefill(_env_set, _on_gfx1030)
    _register_act(_env_set, _on_gfx1030)
    _register_gdn_decode(_env_set, _on_gfx1030)
    _register_w4a16(_env_set, _on_gfx1030)


def _register_w4a16(_env_set, _on_gfx1030) -> None:
    """W4A16 linear-kernel replacement (0.13.0); gates inside."""
    try:
        from alu_attn.w4a16 import plugin as _w4p
        _w4p.register()
    except Exception as e:  # never break the other parts
        print(f"[alu-w4a16] registration FAILED (continuing without it): "
              f"{e}", flush=True)


# Alias so the EP can point at either name.
register_plugins = register_alu_plugins
