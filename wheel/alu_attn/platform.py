# SPDX-License-Identifier: GPL-3.0-only
"""alu_attn.platform — out-of-tree vLLM platform plugin (detection + EP factory).

PURE PYTHON — this module MUST NOT import vLLM. vLLM loads the
``vllm.platform_plugins`` entry points from inside ``vllm/platforms/__init__.py``
while vLLM is still importing; importing vLLM from here would be a circular
import and vLLM would silently drop the plugin. The actual ``ALUPlatform`` class
lives in ``alu_attn.alu_platform`` and is imported only AFTER vLLM finishes
loading, when vLLM resolves the qualname returned by :func:`platform_qualname`.

This module holds:
  * gfx1030 detection (torch-only),
  * the ALU_DISABLE / ALU_FORCE capability resolution (the ALU capability policy),
  * the one loud boot capability report,
  * the zero-arg entry-point factory :func:`platform_qualname`.

Policy: gfx1030 ROCm devices activate automatically. Explicit HSA overrides
and ALU_FORCE requests can opt in other ROCm reports; disable flags win.
Binary, ABI and component checks still apply. This module does not import vLLM.
"""
from __future__ import annotations

import logging
import os

from alu_attn.hardware import (authorize_hardware, env_set as _env_set,
                               inspect_hardware, part_disabled, probe_hardware)

_logger = logging.getLogger("alu_attn.platform")

__all__ = ["platform_qualname", "resolve_capability", "_BASE_PARTS"]

# The wheel backend + communicator qualnames. Resolved by vLLM's selector /
# parallel_state via resolve_obj_by_qualname — the host tree is never modified
# and the wheel always precedes it.
_ALU_BACKEND_QUALNAME = "alu_attn.vllm_backend.AluAttentionBackend"
_ALU_COMMUNICATOR_QUALNAME = "alu_attn.communicator.AluCommunicator"

# Out-of-tree platform qualname returned to vLLM (imported only post-load).
_ALU_PLATFORM_QUALNAME = "alu_attn.alu_platform.ALUPlatform"

# Base-package parts (add-on parts GDN_DECODE/GDN_PREFILL/GEMM are resolved by
# alu-qwen3827; the master ALU_DISABLE/ALU_FORCE gates are shared).
_BASE_PARTS = ("BACKEND", "QUICK_REDUCE", "CUSTOM_AR", "TRITON_PIN")

# Only the QuickReduce module present in the development wheel is advertised.
_QR_SO_MAP = {"0.34": "qr_gfx1030_vllm034.so"}


def _on_gfx1030(*parts):
    """True for an eligible target or an explicit compatibility request."""
    return inspect_hardware(*parts).eligible


def _device_arch() -> str:
    return ", ".join(arch or "unknown" for arch in inspect_hardware().architectures)


def _host_vllm_version() -> str:
    """Distribution version of vLLM WITHOUT importing vLLM (EP-load-safe)."""
    try:
        import importlib.metadata as _md
        return _md.version("vllm") or ""
    except Exception:
        return ""


def _vllm_abi_key(version: str) -> str:
    """'0.31.0+rocm101' -> '0.31'."""
    parts = version.split("+")[0].split(".")
    if len(parts) >= 2:
        return f"{parts[0]}.{parts[1]}"
    return ""


def _backend_binary_available(*parts) -> tuple[bool, str]:
    """Check the shared native engine for the requesting component(s)."""
    hardware = inspect_hardware(*(parts or ("BACKEND",)))
    if not hardware.eligible:
        return False, hardware.reason
    try:
        from alu_attn import _C  # noqa: F401
        if int(getattr(_C, "DECODE_ABI_VERSION", 0) or 0) < 3:
            return False, "ALU _C decode ABI < 3"
        return True, "ok"
    except Exception as e:  # noqa: BLE001
        return False, f"alu_attn._C not importable: {type(e).__name__}: {e}"


def _qr_binary_available() -> tuple[bool, str]:
    """Resolve the bundled QuickReduce .so for the host vLLM ABI."""
    hardware = inspect_hardware("QUICK_REDUCE")
    if not hardware.eligible:
        return False, hardware.reason
    try:
        import alu_attn
        pkg_dir = os.path.dirname(os.path.abspath(alu_attn.__file__))
    except Exception as e:  # noqa: BLE001
        return False, f"alu_attn not importable: {e}"
    abi = _vllm_abi_key(_host_vllm_version())
    so_name = _QR_SO_MAP.get(abi)
    if so_name is None:
        return False, (
            f"no bundled QuickReduce .so for vLLM ABI {abi!r} "
            f"(have: {', '.join(sorted(_QR_SO_MAP.values()))})"
        )
    for sub in ("", "quickreduce"):
        p = os.path.join(pkg_dir, sub, so_name)
        if os.path.isfile(p):
            return True, p
    return False, f"bundled {so_name} missing from wheel"


def resolve_capability() -> dict:
    """Resolve the full ALU capability for this boot.

    Returns a dict with one entry per base part
    ({"enabled": bool, "reason": str, "source": "wheel"|"n/a"}) plus ``_meta``.
    Pure function of the environment + hardware; safe to call repeatedly.
    """
    disable_master = _env_set("ALU_DISABLE")
    force_master = _env_set("ALU_FORCE")
    hardware = None if disable_master else probe_hardware()
    gfx1030 = bool(hardware and hardware.eligible)
    arch = ", ".join(a or "unknown" for a in hardware.architectures) if hardware else ""
    hardware_reason = hardware.reason if hardware else "master disabled; hardware not probed"
    vllm_ver = _host_vllm_version()

    cap = {
        "_meta": {
            "arch": arch,
            "on_gfx1030": gfx1030,
            "hardware_reason": hardware_reason,
            "hardware_mode": hardware.mode if hardware else "off",
            "disable_master": disable_master,
            "force_master": force_master,
            "vllm": vllm_ver,
            "vllm_abi": _vllm_abi_key(vllm_ver),
        }
    }

    for part in _BASE_PARTS:
        # POLICY precedence: DISABLE (master or part) beats FORCE (master or part).
        disabled = part_disabled(part)
        if disabled:
            cap[part] = {"enabled": False, "reason": "disabled (ALU_DISABLE)", "source": "n/a"}
            continue
        status = authorize_hardware(hardware, part)
        if not status.eligible:
            cap[part] = {"enabled": False, "reason": status.reason, "source": "n/a"}
            continue

        # Explicit compatibility choices do not waive binary/ABI checks.
        if part == "BACKEND":
            ok, why = _backend_binary_available()
        elif part == "QUICK_REDUCE":
            ok, why = _qr_binary_available()
        elif part == "CUSTOM_AR":
            ok, why = True, "host custom all-reduce eligibility still applies"
        elif part == "TRITON_PIN":
            # Default tuning target is gfx1030; explicit force is opt-in.
            ok, why = True, "ok"
        else:  # pragma: no cover
            ok, why = True, "ok"

        cap[part] = {
            "enabled": bool(ok),
            "reason": why if ok else f"{part} unavailable: {why}",
            "source": "wheel" if ok else "n/a",
            "hardware_mode": status.mode,
            "hardware_reason": status.reason,
        }
    return cap


def _print_report(cap: dict) -> None:
    """One loud, single boot capability report (never silent)."""
    meta = cap["_meta"]
    on1030 = meta["on_gfx1030"]
    state = "ACTIVE" if any(cap[p]["enabled"] for p in _BASE_PARTS) else "INACTIVE"
    lines = [
        "=" * 68,
        "[alu-attn] capability report (alu-attn wheel)",
        f"  GPU arch        : {meta['arch'] or 'unknown'} (gfx1030={on1030})",
        f"  Hardware gate   : {meta['hardware_reason']}",
        f"  host vLLM       : {meta['vllm'] or 'unknown'} (ABI {meta['vllm_abi'] or '?'})",
        f"  platform        : {state}",
        f"  ALU_DISABLE     : {'set' if meta['disable_master'] else 'unset'} (master off)",
        f"  ALU_FORCE       : {'set' if meta['force_master'] else 'unset'} (explicit compatibility request)",
    ]
    for part in _BASE_PARTS:
        e = cap[part]
        flag = "ON " if e["enabled"] else "off"
        src = f" [source: {e['source']}]" if e["enabled"] else ""
        note = "" if e["enabled"] else f"  ({e['reason']})"
        lines.append(f"  {flag}  {part:<13} {src}{note}")
        if e["enabled"] and e.get("hardware_mode") in ("override", "forced"):
            lines.append(f"       {e['hardware_mode']}: {e['hardware_reason']}")
    lines.append("  WHEEL ALWAYS PRECEDES the host tree (same or different component).")
    lines.append("=" * 68)
    for ln in lines:
        _logger.warning(ln)  # warning => always visible in the serve log


def platform_qualname():
    """``vllm.platform_plugins`` entry-point factory (zero-arg).

    Returns the ALUPlatform qualname to activate, or None. Prints the loud
    capability report in every case (loud, never silent). Never raises.

    Must NOT import vLLM at module level (see module docstring) — the factory
    returns a qualname that vLLM resolves only after vLLM itself is loaded.
    """
    try:
        cap = resolve_capability()
    except Exception as e:  # noqa: BLE001
        _logger.warning("[alu-attn] capability resolution failed: %s", e)
        return None
    try:
        if not getattr(platform_qualname, "_reported", False):
            _print_report(cap)
            platform_qualname._reported = True  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass

    if any(cap[p]["enabled"] for p in _BASE_PARTS):
        return _ALU_PLATFORM_QUALNAME
    return None
