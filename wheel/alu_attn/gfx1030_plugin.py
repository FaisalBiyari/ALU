# SPDX-License-Identifier: GPL-3.0-only
"""gfx1030_plugin — vLLM platform plugin for ALU Attention (RDNA2 / gfx1030).

Legacy reference-stack compatibility helper, formerly installed as the
``alu_attn_gfx1030`` entry point. It is not the development wheel's current
platform entry point. When explicitly called before model/platform init, it:

  1. Detects gfx1030 (RDNA2) via the PyTorch/ROCm device arch.
  2. Sets the full gfx1030-optimized env-var config that the reference vLLM stack
     reads at model-init time: GDN decode (ALU v4) + GDN prefill, the split-N
     GEMM / skinny / WVSPLITK hooks (1k-prefill 2.35x win), WIDE_UA, SPLITKV,
     the static-winner Triton pin, quick-reduce + custom all-reduce. Each var is
     applied ONLY if the user has not already set it, so manual overrides win.
  3. Points ``VLLM_ROCM_GFX1030_QUICK_REDUCE_SO`` at the quick-reduce ``.so``
     bundled inside this wheel (drops the dependency on the reference
     ``experimental/gfx1030/quickreduce`` tree).

On hardware without automatic or explicit compatibility eligibility the plugin is a no-op. On the reference vLLM tree the
ALU_ATTN backend and its gfx1030 default are already registered in-tree; this
plugin supplies the runtime env config + the bundled quick-reduce so the entire
gfx1030 path activates from ``pip install alu-attn`` alone.

Idempotent and import-safe: safe to call more than once, never raises.
"""
from __future__ import annotations

import logging
import os

_logger = logging.getLogger("alu_attn.gfx1030_plugin")
_CONFIGURED = False

# The full gfx1030 runtime config. Values mirror the reference-stack canonical
# serving env (ALU Attention Master Guide, section 1 item 7). Applied only when
# the variable is not already present, so explicit user env always wins.
_GFX1030_ENV = {
    # GDN (linear-attention) decode + prefill via ALU native kernels.
    #   VLLM_ROCM_GFX1030_GDN_ALU: 0=Triton, 1=ALU v2, 2=ALU v4 (production)
    "VLLM_ROCM_GFX1030_GDN_ALU": "2",
    "VLLM_ROCM_GFX1030_GDN_PREFILL_ALU": "1",
    "VLLM_ROCM_GFX1030_GDN_STATIC_WINNERS": "1",  # keep Triton GDN fallback fast
    "VLLM_TRITON_FORCE_FIRST_CONFIG": "1",
    # GEMM hooks: Opt-24 split-N (1k-prefill 2.35x) + skinny + WVSPLITK.
    "VLLM_ROCM_USE_SKINNY_GEMM": "1",
    "VLLM_ROCM_GFX1030_WVSPLITK": "1",
    # Attention / all-reduce hooks.
    "VLLM_ROCM_GFX1030_WIDE_UA": "1",
    "VLLM_ROCM_GFX1030_SPLITKV": "1",
    "VLLM_ROCM_GFX1030_QUICK_REDUCE": "1",
    # Quick-reduce AR precision (match the canonical proven-best serve env).
    "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION": "FP",
    "VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16": "False",
    "VLLM_ROCM_GFX1030_CUSTOM_AR": "1",
    "VLLM_USE_NCCL_SYMM_MEM": "0",
}

# Apply only the defaults belonging to a requested, eligible component.
_ENV_PARTS = {
    "VLLM_ROCM_GFX1030_GDN_ALU": ("GDN_DECODE",),
    "VLLM_ROCM_GFX1030_GDN_PREFILL_ALU": ("GDN_PREFILL",),
    "VLLM_ROCM_GFX1030_GDN_STATIC_WINNERS": ("TRITON_PIN",),
    "VLLM_TRITON_FORCE_FIRST_CONFIG": ("TRITON_PIN",),
    "VLLM_ROCM_USE_SKINNY_GEMM": ("GEMM",),
    "VLLM_ROCM_GFX1030_WVSPLITK": ("GEMM",),
    "VLLM_ROCM_GFX1030_WIDE_UA": ("BACKEND",),
    "VLLM_ROCM_GFX1030_SPLITKV": ("BACKEND",),
    "VLLM_ROCM_GFX1030_QUICK_REDUCE": ("QUICK_REDUCE",),
    "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION": ("QUICK_REDUCE",),
    "VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16": ("QUICK_REDUCE",),
    "VLLM_ROCM_GFX1030_CUSTOM_AR": ("CUSTOM_AR",),
    "VLLM_USE_NCCL_SYMM_MEM": ("QUICK_REDUCE", "CUSTOM_AR"),
}


def _is_gfx1030():
    from alu_attn.hardware import inspect_hardware
    return inspect_hardware().eligible


def _bundled_quickreduce_so():
    """Absolute path to the quick-reduce .so bundled in this wheel, or None."""
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    for sub in ("", "quickreduce"):
        for name in ("qr_gfx1030_vllm034.so",):
            p = os.path.join(pkg_dir, sub, name)
            if os.path.isfile(p):
                return p
    return None


def _backend_already_registered():
    """True if this vLLM build already knows the ALU_ATTN backend (reference vLLM tree)."""
    try:
        from vllm.v1.attention.backends.registry import AttentionBackendEnum
        return hasattr(AttentionBackendEnum, "ALU_ATTN")
    except Exception:
        return False


def register():
    """vLLM ``vllm.platform_plugins`` entry point: configure the gfx1030 ALU path.

    Never raises. Requires automatic or explicit ROCm compatibility eligibility.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return
    try:
        _do_register()
    except Exception as e:  # noqa: BLE001 — plugin must never break vLLM startup
        _logger.warning("[alu_attn] gfx1030 plugin setup failed (continuing): %s", e)
    _CONFIGURED = True


def _do_register():
    from alu_attn.hardware import component_status, env_set, probe_hardware
    if env_set("ALU_DISABLE"):
        return
    hardware = probe_hardware()
    parts = {part for group in _ENV_PARTS.values() for part in group}
    enabled = {part for part in parts if component_status(part, hardware).eligible}
    if not enabled:
        _logger.info("[alu_attn] no eligible legacy components")
        return

    # Set the runtime env config (respect user overrides).
    applied = []
    for k, v in _GFX1030_ENV.items():
        if k not in os.environ and enabled.intersection(_ENV_PARTS[k]):
            os.environ[k] = v
            applied.append(f"{k}={v}")

    # Quick-reduce .so bundled in the wheel (if present).
    qr = _bundled_quickreduce_so() if "QUICK_REDUCE" in enabled else None
    if qr and "VLLM_ROCM_GFX1030_QUICK_REDUCE_SO" not in os.environ:
        os.environ["VLLM_ROCM_GFX1030_QUICK_REDUCE_SO"] = qr
        applied.append("QUICK_REDUCE_SO=<bundled>")

    backend_in_tree = _backend_already_registered()
    _logger.info(
        "[alu_attn] legacy compatibility defaults (parts=%s, backend-in-tree=%s); "
        "set %s", sorted(enabled), backend_in_tree,
        ", ".join(applied) if applied else "no vars (all already set)",
    )
