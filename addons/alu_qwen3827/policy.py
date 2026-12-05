# SPDX-License-Identifier: GPL-3.0-only
# alu_qwen3827.policy — add-on capability resolution (pure Python, no vLLM).
#
# Mirrors the base alu-attn POLICY surface but only for the add-on parts
# (GDN decode / GDN prefill / GEMM). The base wheel's master ALU_DISABLE /
# ALU_FORCE are honored here too (a master-off base means the add-on is off as
# well — the add-on cannot force ON against a master off).
from __future__ import annotations

import logging

_logger = logging.getLogger("alu_qwen3827.policy")

_ADDON_PARTS = ("GDN_DECODE", "GDN_PREFILL", "GEMM")


def resolve_addon_capability() -> dict:
    """Resolve each component independently; disable wins over explicit force."""
    cap = {"gfx1030": False, "base_on": False, "base_present": False,
           "base_reason": "engine hardware policy unavailable"}
    cap.update({part: {"enabled": False, "source": "n/a"} for part in _ADDON_PARTS})
    try:
        from alu_attn.hardware import authorize_hardware, env_set, part_disabled, probe_hardware
        from alu_attn.platform import _backend_binary_available
        if env_set("ALU_DISABLE"):
            cap["base_reason"] = "ALU_DISABLE master"
            return cap
        hardware = probe_hardware()
        cap["gfx1030"] = hardware.eligible
        cap["base_reason"] = hardware.reason
        for part in _ADDON_PARTS:
            if part_disabled(part):
                continue
            status = authorize_hardware(hardware, part)
            if not status.eligible:
                continue
            available, reason = _backend_binary_available(part)
            if not available:
                cap["base_reason"] = reason
                continue
            cap[part] = {"enabled": True, "source": "wheel", "hardware_mode": status.mode,
                         "hardware_reason": status.reason}
            cap["base_present"] = True
            cap["base_on"] = True
        if cap["base_on"]:
            cap["base_reason"] = ""
    except Exception as exc:
        cap = {"gfx1030": False, "base_on": False, "base_present": False,
               "base_reason": f"base engine unavailable ({type(exc).__name__})"}
        cap.update({part: {"enabled": False, "source": "n/a"} for part in _ADDON_PARTS})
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
        if cap[part]["enabled"] and cap[part].get("hardware_mode") in ("override", "forced"):
            lines.append("    " + cap[part]["hardware_reason"])
    lines.append("  Explicit overrides/force are operator compatibility choices; disable wins.")
    lines.append("====================================================================")
    print("\n".join(lines), flush=True)
