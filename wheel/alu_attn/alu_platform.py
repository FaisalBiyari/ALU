# SPDX-License-Identifier: GPL-3.0-only
"""alu_attn.alu_platform — the out-of-tree ALUPlatform class (out-of-tree).

This module imports vLLM and is imported ONLY after vLLM has finished loading
(when vLLM resolves the platform qualname returned by
``alu_attn.platform:platform_qualname``). Keeping the vLLM import out of
``alu_attn.platform`` avoids a circular import during vLLM's own plugin load
(vLLM loads the ``vllm.platform_plugins`` entry points from inside
``vllm/platforms/__init__.py``, which must not re-enter vLLM imports).
"""
from __future__ import annotations

import logging
import os

from vllm.platforms.rocm import RocmPlatform as _RocmPlatformBase

from alu_attn.platform import (
    _ALU_BACKEND_QUALNAME,
    _ALU_COMMUNICATOR_QUALNAME,
    resolve_capability,
)

_logger = logging.getLogger("alu_attn.alu_platform")

__all__ = ["ALUPlatform"]


class ALUPlatform(_RocmPlatformBase):  # type: ignore[misc, valid-type]
    """Out-of-tree ROCm platform that injects the ALU gfx1030 path.

    Subclasses the host RocmPlatform so every other ROCm behavior is
    inherited untouched. Only official extension points are overridden. No
    host file is modified.
    """

    @classmethod
    def is_device_capability_family(cls, capability: int, device_id: int = 0) -> bool:
        """Suppress NVIDIA Blackwell 'family' false positives on AMD.

        vLLM's is_device_capability_family() reduces a device's compute
        capability to a CUDA major 'family' ((major*100+minor)//10). gfx1030
        (RDNA2) reports capability (10, 3) -> major 10 -> 'family 100', which
        is the SAME family NVIDIA Blackwell (SM100) occupies. Stock vLLM
        therefore routes gfx1030 into CUDA/Blackwell-only code paths (the
        cutlass bf16x3 MoE router warmup, trtllm, nvfp4, flashinfer-SM100,
        deep_gemm, ...); several of them `import cutlass` (CUDA-only) and
        crash on ROCm.

        the reference stack fixes this in-tree by guarding those call sites with is_cuda();
        The wheel must not edit the host tree, so the false positive is
        suppressed here, at the platform extension point. ALUPlatform is
        definitively ROCm (it only activates on gfx1030), so any NVIDIA
        Blackwell family query (capability//10 >= 10 -> 100/110/120/...) is
        always False here. Non-Blackwell families (80 Ampere, 90 Hopper) pass
        through to super() unchanged (already False on gfx1030).
        """
        if (capability // 10) >= 10:
            # major >= 10 on AMD is RDNA2/3, never NVIDIA Blackwell.
            return False
        return super().is_device_capability_family(capability, device_id)

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend,
        attn_selector_config,
        num_heads=None,
    ):
        cap = resolve_capability()
        # An explicit --attention-backend is honored (needed for the Triton
        # A/B reference run); it wins over the wheel default.
        if selected_backend is not None:
            return super().get_attn_backend_cls(
                selected_backend, attn_selector_config, num_heads
            )
        import torch
        from alu_attn.hardware import env_set
        if getattr(attn_selector_config, "dtype", None) == torch.bfloat16 and not env_set("ALU_ALLOW_BF16_FP16_ATTENTION"):
            _logger.info("ALU platform: BF16 attention retains host precision by default.")
            return super().get_attn_backend_cls(selected_backend, attn_selector_config, num_heads)
        if cap["BACKEND"]["enabled"]:
            _logger.info(
                "ALU platform: selecting wheel attention backend (wheel precedence)."
            )
            return _ALU_BACKEND_QUALNAME
        return super().get_attn_backend_cls(
            selected_backend, attn_selector_config, num_heads
        )

    @classmethod
    def get_device_communicator_cls(cls):
        cap = resolve_capability()
        if cap["QUICK_REDUCE"]["enabled"] or cap["CUSTOM_AR"]["enabled"]:
            _logger.info(
                "ALU platform: selecting wheel communicator (QuickReduce/custom AR)."
            )
            return _ALU_COMMUNICATOR_QUALNAME
        return super().get_device_communicator_cls()

    @classmethod
    def use_custom_allreduce(cls):
        cap = resolve_capability()
        if cap["CUSTOM_AR"]["enabled"]:
            _logger.info("ALU platform: custom all-reduce enabled on gfx1030.")
            return True
        return super().use_custom_allreduce()

    @classmethod
    def check_and_update_config(cls, vllm_config):
        cap = resolve_capability()
        if cap["TRITON_PIN"]["enabled"]:
            # A genuine stock vLLM var (VLLM_TRITON_*), NOT a
            # VLLM_ROCM_GFX1030_* var. Respect any user override.
            if "VLLM_TRITON_FORCE_FIRST_CONFIG" not in os.environ:
                os.environ["VLLM_TRITON_FORCE_FIRST_CONFIG"] = "1"
                _logger.info("ALU platform: Triton static-winner pin set.")
        return super().check_and_update_config(vllm_config)
