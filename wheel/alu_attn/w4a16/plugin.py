# SPDX-License-Identifier: GPL-3.0-or-later
# vLLM general-plugin entry: load ALU w4a16 ext, register op + kernel.
# Attached purely via official extension points:
#   * vllm.general_plugins entry point (wheel alu_attn.plugin EP calls
#     alu_attn.w4a16.plugin.register())
#   * vllm.model_executor.kernels.linear.register_linear_kernel
#
# Priority policy: on gfx10-series (RDNA2) ALU takes index 0 by default —
# cold C1 A/B: 8.5-9.6x prefill and 2-2.7x decode over the stock chain
# (which falls to TritonW4A16 ~110 t/s on gfx1030 because the RDNA3 hybrid
# kernel gates itself to gfx11/12). Knobs:
#   ALU_DISABLE=1        -> master off (with the rest of the platform)
#   ALU_W4A16_DISABLE=1  -> do not register at all (pure stock stack)
#   ALU_DISABLE_W4A16=1  -> accepted alias of the above (house naming)
#   ALU_W4A16_APPEND=1   -> register but keep stock priority (A/B debugging)
import os
import importlib.util
import logging
import torch

log = logging.getLogger("alu_attn.w4a16")

_HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.environ.get("ALU_W4A16_EXT", "") or os.path.join(
    _HERE, "alu_w4a16_ext.so")


def _env_on(*names):
    return any(os.environ.get(n, "").strip().lower()
               in ("1", "true", "yes", "on") for n in names)


def register():
    if _env_on("ALU_DISABLE"):
        return
    if _env_on("ALU_W4A16_DISABLE", "ALU_DISABLE_W4A16"):
        print("[alu-w4a16] registration DISABLED (env)", flush=True)
        return
    if torch.version.hip is None:
        return
    from vllm.platforms import PlatformEnum
    from vllm.platforms import current_platform
    if not current_platform.is_rocm():
        return
    if not os.path.exists(SO):
        print(f"[alu-w4a16] registration SKIPPED: ext not found at {SO}",
              flush=True)
        return
    spec = importlib.util.spec_from_file_location("alu_w4a16_ext", SO)
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    from . import kernel
    kernel.set_ext(ext)
    kernel.register_op()
    from vllm.model_executor.kernels.linear import register_linear_kernel
    register_linear_kernel(kernel.AluW4A16LinearKernel, PlatformEnum.ROCM, "mp")
    # Context-free arch gate: gcnArchName (works BEFORE CUDA context init —
    # torch.cuda.get_device_capability() fails at plugin time in workers and
    # silently downgraded priority once; lesson learned, do not revert).
    try:
        arch = getattr(torch.cuda.get_device_properties(0),
                       "gcnArchName", "")
    except Exception:
        arch = ""
    arch = arch.split(":")[0].lower()  # e.g. 'gfx1030'
    is_gfx10 = arch.startswith("gfx10")
    if os.environ.get("ALU_W4A16_APPEND") == "1":
        print(f"[alu-w4a16] kernel registered (appended; "
              f"ALU_W4A16_APPEND=1) [{arch}]", flush=True)
    elif is_gfx10:
        from vllm.model_executor.kernels.linear import _POSSIBLE_KERNELS
        lst = _POSSIBLE_KERNELS[PlatformEnum.ROCM]
        lst.remove(kernel.AluW4A16LinearKernel)
        lst.insert(0, kernel.AluW4A16LinearKernel)
        print(f"[alu-w4a16] kernel registered FIRST on {arch} "
              "(gfx10-series replacement default)", flush=True)
    else:
        print(f"[alu-w4a16] kernel registered (appended; arch {arch} is not "
              "gfx10-series — stock chain keeps priority)", flush=True)
