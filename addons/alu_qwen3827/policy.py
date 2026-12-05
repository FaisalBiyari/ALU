# SPDX-License-Identifier: GPL-3.0-only
# alu_qwen3827.policy — add-on capability resolution (pure Python, no vLLM).
#
# Mirrors the base alu-attn POLICY surface but only for the add-on parts
# (GDN decode / GDN prefill / GEMM). The base wheel's master ALU_DISABLE /
# ALU_FORCE are honored here too (a master-off base means the add-on is off as
# well — the add-on cannot force ON against a master off).
from __future__ import annotations

import logging
import os

_logger = logging.getLogger("alu_qwen3827.policy")

_ADDON_PARTS = ("GDN_DECODE", "GDN_PREFILL", "GEMM")


def _env_int(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _gfx1030() -> bool:
    # torch-only detection (import-safe; no vLLM). Matches the base wheel.
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        major, minor = torch.cuda.get_device_capability(0)
        return (major, minor) == (10, 3)
    except Exception:
        return False


def _base_state() -> tuple:
    """(present, reason) for the base alu-attn wheel. One-shot per process
    (the caller caches the whole capability dict).

    0.9.9's report line "base alu-attn on" checked env-gates + gfx1030 only,
    which read True even when the base wheel was not installed. 0.9.10 makes
    this a real import check; the reason string keeps the report truthful
    ("not installed" vs "ALU_DISABLE" vs on).
    """
    try:
        from alu_attn import _C  # noqa: F401 - require the native engine, not just metadata
        return True, ""
    except Exception as exc:  # noqa: BLE001
        return False, f"base native engine unavailable ({type(exc).__name__})"


def resolve_addon_capability() -> dict:
    """Resolve the add-on capability for the current hardware.

    Returns a dict of part -> {"enabled": bool, "source": "wheel"|"host"|...}
    for the three add-on parts. The add-on is ON only when:
      - the base alu-attn wheel is actually importable, AND
      - gfx1030 (or ALU_FORCE master), AND
      - the base wheel's master ALU_DISABLE is NOT set, AND
      - the part's own ALU_DISABLE_<PART> is NOT set.
    ALU_FORCE_<PART> forces that part on any GPU (but the kernels are
    gfx1030-compiled; where no binary exists the boot report names the part +
    why — never silent).
    """
    gfx1030 = _gfx1030()
    master_disable = _env_int("ALU_DISABLE", "0") not in ("0", "")
    master_force = _env_int("ALU_FORCE", "0") not in ("0", "")
    base_present, base_reason = _base_state()

    hw_active = gfx1030 or master_force
    # Master off wins over everything (add-on cannot force against base off);
    # a missing base wheel means there is nothing for the parts to run on.
    base_on = (not master_disable) and hw_active and base_present
    if master_disable and base_present:
        base_reason = "ALU_DISABLE master"
    elif not hw_active and base_present:
        base_reason = "not gfx1030 (ALU_FORCE unset)"

    cap: dict = {"gfx1030": gfx1030, "base_on": base_on,
                 "base_present": base_present, "base_reason": base_reason}
    for part in _ADDON_PARTS:
        dis = _env_int(f"ALU_DISABLE_{part}", "0") not in ("0", "")
        forc = _env_int(f"ALU_FORCE_{part}", "0") not in ("0", "")
        # DISABLE wins over FORCE if both set.
        if dis:
            enabled = False
        elif forc:
            enabled = True
        else:
            enabled = base_on
        cap[part] = {"enabled": bool(enabled), "source": "wheel"}
    return cap


def report_addon_capability() -> None:
    """One-boot add-on capability report (print-based; vLLM filters module
    INFO logs). Called from the add-on's general_plugins EP at import."""
    cap = resolve_addon_capability()
    base_line = "  base alu-attn on: %s" % ("True" if cap["base_on"] else "False")
    if cap["base_reason"]:
        base_line += " (%s)" % cap["base_reason"]
    lines = ["====================================================================",
             "[alu-qwen3827] add-on capability report (alu-qwen3827 wheel)",
             "  GPU arch        : gfx1030 (gfx1030=%s)" % cap["gfx1030"],
             base_line]
    for part in _ADDON_PARTS:
        lines.append("  %-14s %s [source: %s]"
                     % (part, "ON " if cap[part]["enabled"] else "off",
                        cap[part]["source"]))
    lines.append("  GDN/GEMM kernels are gfx1030-compiled; where no binary "
                 "exists the report names the part + why (never silent).")
    lines.append("====================================================================")
    print("\n".join(lines), flush=True)
