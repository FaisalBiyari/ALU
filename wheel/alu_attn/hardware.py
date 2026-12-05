# SPDX-License-Identifier: GPL-3.0-only
"""Fail-closed architecture policy for the gfx1030 development engine."""
from dataclasses import dataclass
import os
import re


SUPPORTED_ARCH = "gfx1030"


@dataclass(frozen=True)
class HardwareStatus:
    eligible: bool
    architectures: tuple[str, ...]
    reason: str


def normalize_arch(value):
    """Return the exact GCN target; ROCm may append feature qualifiers."""
    if not isinstance(value, str):
        return ""
    arch = value.split(":", 1)[0].strip().lower()
    return arch if re.fullmatch(r"gfx[0-9a-f]+", arch) else ""


def inspect_hardware():
    """Inspect every visible device. Never infer AMD ISA from CUDA capability."""
    if any((key == "HSA_OVERRIDE_GFX_VERSION" or key.startswith("HSA_OVERRIDE_GFX_VERSION_"))
           and value.strip() for key, value in os.environ.items()):
        return HardwareStatus(False, (), "HSA architecture override is set; actual ISA cannot be trusted")
    try:
        import torch
        if not getattr(torch.version, "hip", None):
            return HardwareStatus(False, (), "ROCm-enabled PyTorch required")
        if not torch.cuda.is_available():
            return HardwareStatus(False, (), "ROCm devices unavailable")
        count = torch.cuda.device_count()
        if count <= 0:
            return HardwareStatus(False, (), "no visible ROCm devices")
        arches = tuple(normalize_arch(getattr(torch.cuda.get_device_properties(i), "gcnArchName", None))
                       for i in range(count))
    except Exception as exc:
        return HardwareStatus(False, (), f"GPU architecture detection failed ({type(exc).__name__})")
    if not all(arches):
        return HardwareStatus(False, arches, "one or more visible GPU architectures are unknown")
    if any(arch != SUPPORTED_ARCH for arch in arches):
        return HardwareStatus(False, arches, "all visible GPUs must be gfx1030")
    return HardwareStatus(True, arches, "all visible GPUs report gfx1030")


def require_gfx1030():
    """Reject unsupported direct native API use before loading the extension."""
    status = inspect_hardware()
    if not status.eligible:
        raise RuntimeError(f"ALU native kernels unavailable: {status.reason}")
    return status


def eligible_device_index(device):
    """Resolve a specific ROCm device ordinal, or None on any incompatibility."""
    status = inspect_hardware()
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
