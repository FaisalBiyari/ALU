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
        # Explicit non-CUSTOM backends and foreign CUSTOM owners always win.
        # Resolve registry ownership without importing the selected backend.
        # Delegating an ALU-owned or unclaimed CUSTOM slot to stock selection
        # would make the host import that disabled/unavailable implementation.
        fallback = selected_backend
        if selected_backend is not None:
            if getattr(selected_backend, "name", None) != "CUSTOM":
                return super().get_attn_backend_cls(selected_backend, attn_selector_config, num_heads)
            try:
                owner = selected_backend.get_path()
            except ValueError:
                if getattr(selected_backend, "value", None) or selected_backend.is_overridden():
                    raise  # malformed foreign registry entry, not our slot
                owner = None
            if owner not in (None, _ALU_BACKEND_QUALNAME):
                return super().get_attn_backend_cls(selected_backend, attn_selector_config, num_heads)
            fallback = None

        import torch
        from alu_attn.concurrency import SUPPORTED_HEAD_DIMS
        from vllm import envs
        cap = resolve_capability()
        config = attn_selector_config
        dtype = getattr(config, "dtype", None)
        eligible = (cap["BACKEND"]["enabled"]
                    and dtype in (torch.float16, torch.float32)
                    and getattr(config, "head_size", None) in SUPPORTED_HEAD_DIMS
                    and not getattr(envs, "VLLM_BATCH_INVARIANT", False)
                    and not any(getattr(config, key, False) for key in
                                ("use_mla", "use_sparse", "has_sink", "use_mm_prefix"))
                    and getattr(config, "kv_cache_dtype", "auto") in
                        ("auto", "float16", "float32"))
        if eligible:
            try:
                from alu_attn.vllm_backend import ensure_backend_registered
                if ensure_backend_registered():
                    _logger.info("ALU platform: selected wheel attention backend")
                    return _ALU_BACKEND_QUALNAME
            except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _logger.warning("ALU backend unavailable before selection: %s", exc)
        return super().get_attn_backend_cls(fallback, attn_selector_config, num_heads)

    @classmethod
    def get_device_communicator_cls(cls):
        # All ranks already using ALUPlatform must enter the same communicator
        # handshake, even if one rank locally disables QuickReduce/custom AR.
        # The communicator delegates to the unmodified stock path on rejection.
        # Compatibility-only ranks must also vote before delegating to stock.
        return _ALU_COMMUNICATOR_QUALNAME

    @classmethod
    def use_custom_allreduce(cls):
        # ParallelConfig queries this *before* the final model/compilation
        # config exists. This is candidate capability, not authorization.
        # Do not delegate a disabled ALU part to an enabling host default.
        return bool(resolve_capability()["CUSTOM_AR"]["enabled"])

    @classmethod
    def check_and_update_config(cls, vllm_config):
        cap = resolve_capability()
        from alu_attn.custom_ar_policy import bf16_model
        if cap["TRITON_PIN"]["enabled"] and not bf16_model(vllm_config):
            # A genuine stock vLLM var (VLLM_TRITON_*), NOT a
            # VLLM_ROCM_GFX1030_* var. Respect any user override.
            if "VLLM_TRITON_FORCE_FIRST_CONFIG" not in os.environ:
                os.environ["VLLM_TRITON_FORCE_FIRST_CONFIG"] = "1"
                _logger.info("ALU platform: host first-config tuning requested.")
        # vLLM's Worker consumes parallel_config.disable_custom_all_reduce
        # before constructing host communicators. Make the decision here,
        # after the host has resolved its configuration, not during capture.
        result = super().check_and_update_config(vllm_config)
        from alu_attn.custom_ar_policy import enforce_config
        from vllm import envs
        reason = enforce_config(
            vllm_config, enabled=cap["CUSTOM_AR"]["enabled"],
            batch_invariant=bool(getattr(envs, "VLLM_BATCH_INVARIANT", False)),
        )
        if reason is None:
            _logger.info("ALU platform: host custom AR eligible for explicit eager serving (subject to worker consensus).")
        else:
            _logger.info("ALU platform: host custom AR OFF: %s", reason)
        return result
