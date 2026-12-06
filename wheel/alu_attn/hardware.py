# SPDX-License-Identifier: GPL-3.0-only
"""ROCm architecture detection with explicit operator compatibility overrides."""
from dataclasses import dataclass, replace
import os
import re


SUPPORTED_ARCH = "gfx1030"
PARTS = ("BACKEND", "QUICK_REDUCE", "CUSTOM_AR", "TRITON_PIN", "NORM", "ACT",
         "GDN_DECODE", "GDN_PREFILL", "GEMM", "W4A16")
# The shared _C module is needed by the attention backend and add-on.
ENGINE_PARTS = ("BACKEND", "GDN_DECODE", "GDN_PREFILL", "GEMM")


def env_set(name, default=False):
    """Read a boolean: the default applies only when the variable is unset."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("", "0", "false", "no", "off")


def disabled_by(part):
    """Return the actual disabling variable, in precedence order, or None."""
    names = ("ALU_DISABLE", "ALU_PLATFORM_COMPAT_ONLY", f"ALU_DISABLE_{part}")
    if part == "W4A16":
        names += ("ALU_W4A16_DISABLE",)
    # Startup contract: let the host own the entire batch-invariant route,
    # including tuning and collective setup. Existing ALU disable reasons
    # retain precedence. Never import vLLM during entry-point discovery.
    names += ("VLLM_BATCH_INVARIANT",)
    return next((name for name in names if env_set(name)), None)


def part_disabled(part):
    return disabled_by(part) is not None


def part_forced(part):
    return not part_disabled(part) and (env_set("ALU_FORCE") or env_set(f"ALU_FORCE_{part}"))


@dataclass(frozen=True)
class HardwareStatus:
    eligible: bool
    architectures: tuple[str, ...]
    reason: str
    runtime_available: bool = False
    mode: str = "off"


def normalize_arch(value):
    """Return the exact GCN target; ROCm may append feature qualifiers."""
    if not isinstance(value, str):
        return ""
    arch = value.split(":", 1)[0].strip().lower()
    return arch if re.fullmatch(r"gfx[0-9a-f]+", arch) else ""


def probe_hardware():
    """Inspect visible ROCm devices, honoring the user's HSA compatibility choice."""
    try:
        import torch
        if not getattr(torch.version, "hip", None):
            return HardwareStatus(False, (), "ROCm-enabled PyTorch required")
        if not torch.cuda.is_available():
            return HardwareStatus(False, (), "ROCm devices unavailable")
        count = torch.cuda.device_count()
        if count <= 0:
            return HardwareStatus(False, (), "no visible ROCm devices")
    except Exception as exc:
        return HardwareStatus(False, (), f"ROCm device detection failed ({type(exc).__name__})")
    arches = []
    for i in range(count):
        try:
            arches.append(normalize_arch(getattr(torch.cuda.get_device_properties(i), "gcnArchName", None)))
        except Exception:
            arches.append("")
    arches = tuple(arches)
    override = os.environ.get("HSA_OVERRIDE_GFX_VERSION", "").strip()
    per_device = [value.strip() for key, value in os.environ.items()
                  if key.startswith("HSA_OVERRIDE_GFX_VERSION_") and value.strip()]
    if all(arch == SUPPORTED_ARCH for arch in arches):
        mode = "override" if override or per_device else "auto"
        reason = ("all visible GPUs report gfx1030 with an HSA override set" if mode == "override"
                  else "all visible GPUs report gfx1030")
        return HardwareStatus(True, arches, reason, True, mode)
    # Preserve the original 10.3.0 compatibility mode even when PyTorch still
    # reports a board's original ISA. Never infer per-device override ordinals:
    # if they differ from the global target, rely on ROCm reporting or ALU_FORCE.
    if override == "10.3.0" and all(value == "10.3.0" for value in per_device):
        return HardwareStatus(True, arches,
                              "explicit HSA_OVERRIDE_GFX_VERSION=10.3.0; compatibility asserted by operator",
                              True, "override")
    reason = ("one or more visible GPU architectures are unknown" if not all(arches)
              else "not all visible GPUs report gfx1030")
    return HardwareStatus(False, arches, reason, True)


def authorize_hardware(status, *parts):
    """Force requests apply only to named components (or the master switch)."""
    if status.eligible or not status.runtime_available or env_set("ALU_DISABLE"):
        return status
    forced = any(part_forced(part) for part in parts) if parts else env_set("ALU_FORCE")
    if forced:
        return replace(status, eligible=True, mode="forced",
                       reason=f"explicit ALU force request; operator assumes compatibility ({status.reason})")
    return status


def inspect_hardware(*parts):
    return authorize_hardware(probe_hardware(), *parts)


def component_status(part, status=None):
    """Resolve plugin activation, not raw hardware eligibility.

    A disable is authoritative even on an automatically eligible target;
    do not probe hardware when this component has been explicitly disabled.
    A caller can supply one hardware snapshot for a complete boot report.
    """
    blocker = disabled_by(part)
    if blocker:
        if status is None:
            return HardwareStatus(False, (), f"disabled ({blocker})")
        return replace(status, eligible=False, mode="off", reason=f"disabled ({blocker})")
    return authorize_hardware(probe_hardware() if status is None else status, part)


def require_gfx1030(*parts):
    """Require an eligible ROCm target or explicit compatibility request."""
    status = inspect_hardware(*parts)
    if not status.eligible:
        raise RuntimeError(f"ALU native kernels unavailable: {status.reason}")
    return status


def eligible_device_index(device, *parts):
    """Resolve a selected, visible ROCm device; force does not invent a device."""
    status = inspect_hardware(*parts)
    if not status.eligible:
        return None
    try:
        import torch
        if device is None:
            ordinal = torch.cuda.current_device()
        elif isinstance(device, int) and not isinstance(device, bool):
            ordinal = device
        else:
            dev = torch.device(device)
            if dev.type != "cuda":
                return None
            ordinal = dev.index if dev.index is not None else torch.cuda.current_device()
        if isinstance(ordinal, int) and 0 <= ordinal < len(status.architectures):
            return ordinal
    except Exception:
        pass
    return None
