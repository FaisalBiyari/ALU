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


def _off(reason):
    return {"enabled": False, "source": "n/a", "reason": reason}


def resolve_addon_capability() -> dict:
    """Resolve each component independently; disable wins over explicit force."""
    cap = {"gfx1030": False, "base_on": False, "base_present": False,
           "base_reason": "engine hardware policy unavailable"}
    cap.update({part: _off(cap["base_reason"]) for part in _ADDON_PARTS})
    try:
        from alu_attn.hardware import component_status, env_set, probe_hardware
        from alu_attn.platform import _backend_binary_available, _host_vllm_version
        from alu_attn.integration import host_supported
        for name in ("ALU_DISABLE", "ALU_PLATFORM_COMPAT_ONLY", "VLLM_BATCH_INVARIANT"):
            if env_set(name):
                cap["base_reason"] = f"disabled ({name})"
                cap.update({part: _off(cap["base_reason"]) for part in _ADDON_PARTS})
                return cap
        version = _host_vllm_version()
        if not host_supported(version):
            cap["base_reason"] = f"unsupported vLLM {version or 'unknown'}; expected 0.34.0"
            cap.update({part: _off(cap["base_reason"]) for part in _ADDON_PARTS})
            return cap
        hardware = probe_hardware()
        cap["gfx1030"] = hardware.eligible
        cap["base_reason"] = hardware.reason
        for part in _ADDON_PARTS:
            status = component_status(part, hardware)
            if not status.eligible:
                cap[part] = _off(status.reason)
                continue
            available, reason = _backend_binary_available(part)
            if not available:
                cap["base_reason"] = reason
                cap[part] = _off(reason)
                continue
            cap[part] = {"enabled": True, "source": "wheel", "hardware_mode": status.mode,
                         "hardware_reason": status.reason}
            cap["base_present"] = True
            cap["base_on"] = True
        if cap["base_on"]:
            cap["base_reason"] = ""
        else:
            cap["base_reason"] = "; ".join(dict.fromkeys(cap[part]["reason"] for part in _ADDON_PARTS))
    except Exception as exc:
        cap = {"gfx1030": False, "base_on": False, "base_present": False,
               "base_reason": f"base engine unavailable ({type(exc).__name__})"}
        cap.update({part: _off(cap["base_reason"]) for part in _ADDON_PARTS})
    return cap


def report_addon_capability(cap=None) -> None:
    """One-boot add-on capability report (print-based; vLLM filters module
    INFO logs). Called from the add-on's general_plugins EP at import."""
    if cap is None:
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
        if not cap[part]["enabled"]:
            lines.append("    " + cap[part]["reason"])
        elif cap[part].get("hardware_mode") in ("override", "forced"):
            lines.append("    " + cap[part]["hardware_reason"])
    lines.append("  Explicit overrides/force are operator compatibility choices; disable wins.")
    lines.append("====================================================================")
    print("\n".join(lines), flush=True)
