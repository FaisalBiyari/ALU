# SPDX-License-Identifier: GPL-3.0-or-later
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

POLICY (2026-10-20): gfx1030 = full path ON by default; nothing changes
automatically — only via the ALU_DISABLE / ALU_FORCE env-var families. No
hardware "step-aside". WHEEL ALWAYS PRECEDES the host tree. If both FORCE and
DISABLE are set for a component, DISABLE wins (off beats forced on). The wheel
neither sets nor reads any ``VLLM_ROCM_GFX1030_*`` var (those are reference-stack-only);
all activation is wired in code here.

Control variables (presence + truthy value = set):
  OFF family  : ALU_DISABLE (master) + ALU_DISABLE_BACKEND/_QUICK_REDUCE/
                _CUSTOM_AR/_TRITON_PIN (base) + ALU_DISABLE_GDN_DECODE/
                _GDN_PREFILL/_GEMM (add-on).
  ON family   : ALU_FORCE (master)  + ALU_FORCE_BACKEND/_QUICK_REDUCE/
                _CUSTOM_AR/_TRITON_PIN (base) + ALU_FORCE_GDN_DECODE/
                _GDN_PREFILL/_GEMM (add-on).
  ALU_FORCE_* bypasses the gfx1030 gate (forces a path ON on any GPU), but a
  part whose gfx1030-compiled binary does not exist for the current arch is
  reported as unavailable and left off (never silent).
"""
from __future__ import annotations

import logging
import os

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

# vLLM ABI -> bundled QuickReduce .so filename. The .so is built per vLLM ABI;
# the ALU engine _C is ABI-stable (no map needed). On no match, QuickReduce is
# disabled (logged) and everything else stays active.
_QR_SO_MAP = {
    "0.34": "qr_gfx1030_vllm034.so",
    "0.32": "qr_gfx1030_vllm032.so",
    "0.31": "qr_gfx1030_vllm031.so",
    "0.30": "qr_gfx1030_vllm030.so",
    "0.29": "qr_gfx1030_vllm029.so",
}


def _env_set(name: str) -> bool:
    """True when the env var is present with a truthy value."""
    raw = os.environ.get(name)
    if raw is None:
        return False
    return raw.strip().lower() not in ("", "0", "false", "no", "off")


def _on_gfx1030():
    """True (gfx1030), False (known non-gfx1030), None (undetermined).

    Torch-only; never touches vLLM so it is safe at plugin-detection time,
    before the platform is resolved.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        props = torch.cuda.get_device_properties(0)
        arch = getattr(props, "gcnArchName", "") or ""
        if "gfx1030" in arch:
            return True
        cap = torch.cuda.get_device_capability(0)
        if tuple(int(c) for c in cap) == (10, 3):
            return True
        return False
    except Exception:
        return None


def _device_arch() -> str:
    try:
        import torch
        if not torch.cuda.is_available():
            return ""
        props = torch.cuda.get_device_properties(0)
        return (getattr(props, "gcnArchName", "") or "").split(":", 1)[0]
    except Exception:
        return ""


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


def _backend_binary_available() -> tuple[bool, str]:
    """Whether the ALU engine _C can be imported AND the arch is gfx1030."""
    arch = _device_arch()
    if arch and arch != "gfx1030":
        return False, f"gfx1030-compiled _C binary; current arch is {arch!r}"
    try:
        from alu_attn import _C  # noqa: F401
        if int(getattr(_C, "DECODE_ABI_VERSION", 0) or 0) < 3:
            return False, "ALU _C decode ABI < 3"
        return True, "ok"
    except Exception as e:  # noqa: BLE001
        return False, f"alu_attn._C not importable: {type(e).__name__}: {e}"


def _qr_binary_available() -> tuple[bool, str]:
    """Resolve the bundled QuickReduce .so for the host vLLM ABI."""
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
    arch = _device_arch()
    gfx1030 = _on_gfx1030()  # True / False / None
    disable_master = _env_set("ALU_DISABLE")
    force_master = _env_set("ALU_FORCE")
    vllm_ver = _host_vllm_version()

    cap = {
        "_meta": {
            "arch": arch,
            "on_gfx1030": gfx1030,
            "disable_master": disable_master,
            "force_master": force_master,
            "vllm": vllm_ver,
            "vllm_abi": _vllm_abi_key(vllm_ver),
        }
    }

    for part in _BASE_PARTS:
        # POLICY precedence: DISABLE (master or part) beats FORCE (master or part).
        disabled = disable_master or _env_set(f"ALU_DISABLE_{part}")
        forced = force_master or _env_set(f"ALU_FORCE_{part}")
        default_on = gfx1030 is True

        if disabled:
            cap[part] = {"enabled": False, "reason": "disabled (ALU_DISABLE)", "source": "n/a"}
            continue
        if not (forced or default_on):
            # Not forced and not on gfx1030 -> off (the gfx1030 gate).
            cap[part] = {"enabled": False, "reason": "not gfx1030 and not ALU_FORCE", "source": "n/a"}
            continue

        # Part is requested ON (default-on gfx1030, or forced). Verify the
        # binary exists for this arch; a forced part with no binary is reported
        # and left off (never silent, never broken).
        if part == "BACKEND":
            ok, why = _backend_binary_available()
        elif part == "QUICK_REDUCE":
            ok, why = _qr_binary_available()
        elif part == "CUSTOM_AR":
            ok, why = (gfx1030 is True), (
                "ok" if gfx1030 is True else "custom AR (XGMI) requires gfx1030"
            )
        elif part == "TRITON_PIN":
            # Env-only (VLLM_TRITON_FORCE_FIRST_CONFIG); arch-independent.
            ok, why = True, "ok"
        else:  # pragma: no cover
            ok, why = True, "ok"

        cap[part] = {
            "enabled": bool(ok),
            "reason": why if ok else f"ALU_FORCE_{part} requested but unavailable: {why}",
            "source": "wheel" if ok else "n/a",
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
        f"  host vLLM       : {meta['vllm'] or 'unknown'} (ABI {meta['vllm_abi'] or '?'})",
        f"  platform        : {state}",
        f"  ALU_DISABLE     : {'set' if meta['disable_master'] else 'unset'} (master off)",
        f"  ALU_FORCE       : {'set' if meta['force_master'] else 'unset'} (master on)",
    ]
    for part in _BASE_PARTS:
        e = cap[part]
        flag = "ON " if e["enabled"] else "off"
        src = f" [source: {e['source']}]" if e["enabled"] else ""
        note = "" if e["enabled"] else f"  ({e['reason']})"
        lines.append(f"  {flag}  {part:<13} {src}{note}")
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
