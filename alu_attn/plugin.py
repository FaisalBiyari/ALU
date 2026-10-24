# alu_attn.plugin — vllm.general_plugins entry point for the GENERAL wheel
# (rev-C). Called by vLLM AFTER `import vllm` completes (so the platform is
# resolved and stock's own env_override install() has already run). Registers
# the OOT CustomOp norm replacements and installs the wheel-first Triton
# static winners when the base wheel is active.
# Loud, never silent: every outcome (ON / OFF-by-gate / OFF-by-failure) prints
# one line at boot.
#
# The two parts are INDEPENDENT: the master ALU_DISABLE gates both; each
# sub-var (ALU_DISABLE_NORM / ALU_DISABLE_TRITON_PIN) gates ONLY its part.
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
    gfx = _on_gfx1030()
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


def register_alu_plugins() -> None:
    """The base wheel's general_plugins EP (no-arg callable)."""
    helpers = _platform()
    if helpers is None:
        return
    _env_set, _on_gfx1030 = helpers
    # Independent parts (the master gate is handled inside each).
    _install_triton_pin(_env_set, _on_gfx1030)
    _register_norm(_env_set, _on_gfx1030)


# Alias so the EP can point at either name.
register_plugins = register_alu_plugins
