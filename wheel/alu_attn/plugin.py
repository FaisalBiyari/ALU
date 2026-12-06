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

from alu_attn.integration import host_version, host_supported, startup_once


def _allowed(part):
    from alu_attn.hardware import component_status
    status = component_status(part)
    if not status.eligible:
        print(f"[alu-attn] {part} part OFF: {status.reason}", flush=True)
    elif status.mode in ("override", "forced"):
        print(f"[alu-attn] {part} {status.mode}: {status.reason}", flush=True)
    return status.eligible


def _install_triton_pin() -> None:
    """Host-only tuning policy is set by ALUPlatform.check_and_update_config."""
    from alu_attn.platform import resolve_capability
    cap = resolve_capability()["TRITON_PIN"]
    print(f"[alu-attn] TRITON_PIN: {cap['reason']}; host autotuner unchanged.", flush=True)


def _register_norm() -> None:
    """NORM part (independent of TRITON_PIN): OOT CustomOp norm swap."""
    if not _allowed("NORM"):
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


def _register_gdn_prefill() -> None:
    """GDN_PREFILL part (0.9.4, independent): OOT CustomOp swap of the
    from-scratch gfx1030 GDN fwd_h (the 54% stage) into stock's GDN
    chunked-prefill glue. Model-agnostic (Qwen + Olmo GDN share the
    chunk_gated_delta_rule CustomOp). Multi-sequence prefill falls back to
    stock (the ALU fwd_h is single-sequence for now)."""
    if not _allowed("GDN_PREFILL"):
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


def _register_act() -> None:
    """ACT part (0.9.5, independent): OOT CustomOp swap of SwiGLU
    (SiluAndMul) to the from-scratch gfx1030 ALU kernel. Model-agnostic
    (every vLLM model with SwiGLU). Decode 5.65x vs inductor (M=1); prefill
    at memory-roofline parity. Gate-miss (odd/2d, non-fp16, non-cuda,
    non-contiguous) -> stock fallback (bit-identical)."""
    if not _allowed("ACT"):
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




def _register_gdn_decode():
    """Register the single engine-owned GDN OOT layer; never replace a host dispatcher."""
    if not _allowed("GDN_DECODE"):
        return False

    try:
        from alu_attn import gdn_decode as _g
    except Exception as e:
        print("[alu-attn] GDN decode: part import failed (%r) -> stock GDN "
              "decode." % (e,), flush=True)
        return False
    return _g.install_gdn_decode_hook()


@startup_once
def register_alu_plugins() -> None:
    """The base wheel's general_plugins EP (no-arg callable)."""
    from alu_attn.hardware import env_set
    for name in ("ALU_DISABLE", "ALU_PLATFORM_COMPAT_ONLY", "VLLM_BATCH_INVARIANT"):
        if env_set(name):
            print(f"[alu-attn] acceleration plugins OFF ({name}).", flush=True)
            return
    version = host_version()
    if not host_supported(version):
        print(f"[alu-attn] general plugin OFF: unsupported vLLM {version or 'unknown'}; expected 0.34.0", flush=True)
        return
    if _allowed("BACKEND"):
        from alu_attn.platform import _backend_binary_available
        ok, reason = _backend_binary_available()
        if ok:
            from alu_attn import register_torch_op
            if not register_torch_op():
                print("[alu-attn] compatibility torch operator registration failed.", flush=True)
        else:
            print(f"[alu-attn] compatibility torch operator OFF: {reason}", flush=True)
    # Independent parts (the master gate is also handled inside each).
    _install_triton_pin()
    _register_norm()
    _register_gdn_prefill()
    _register_act()
    _register_gdn_decode()
    _register_w4a16()


def _register_w4a16() -> None:
    """W4A16 linear-kernel replacement (0.13.0); gates inside."""
    if not _allowed("W4A16"):
        return
    try:
        from alu_attn.w4a16 import plugin as _w4p
        _w4p.register()
    except Exception as e:  # never break the other parts
        print(f"[alu-w4a16] registration FAILED (continuing without it): "
              f"{e}", flush=True)


# Alias so the EP can point at either name.
register_plugins = register_alu_plugins
