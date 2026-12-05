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


def resolve_addon_capability() -> dict:
    """Resolve architecture first; force flags never authorize another ISA."""
    master_disable = _env_int("ALU_DISABLE", "0") not in ("0", "")
    gfx1030 = False
    base_present = False
    base_reason = "ALU_DISABLE master" if master_disable else "engine hardware policy unavailable"
    if not master_disable:
        try:
            from alu_attn.hardware import inspect_hardware
            hardware = inspect_hardware()
            gfx1030 = hardware.eligible
            base_reason = hardware.reason
            if gfx1030:
                from alu_attn.platform import _backend_binary_available
                base_present, base_reason = _backend_binary_available()
        except Exception as exc:
            base_reason = f"base engine unavailable ({type(exc).__name__})"
    base_on = not master_disable and gfx1030 and base_present
    cap: dict = {"gfx1030": gfx1030, "base_on": base_on,
                 "base_present": base_present, "base_reason": base_reason if not base_on else ""}
    for part in _ADDON_PARTS:
        dis = _env_int(f"ALU_DISABLE_{part}", "0") not in ("0", "")
        enabled = base_on and not dis
        cap[part] = {"enabled": enabled, "source": "wheel" if enabled else "n/a"}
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
             "  gfx1030 eligible: %s" % cap["gfx1030"],
             base_line]
    for part in _ADDON_PARTS:
        lines.append("  %-14s %s [source: %s]"
                     % (part, "ON " if cap[part]["enabled"] else "off",
                        cap[part]["source"]))
    lines.append("  All visible devices must report gfx1030; force flags cannot bypass the hardware gate.")
    lines.append("====================================================================")
    print("\n".join(lines), flush=True)
