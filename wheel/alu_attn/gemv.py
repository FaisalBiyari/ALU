# alu_attn.gemv — fp16 M=1 GEMV for UNQUANTIZED linears on gfx1030 (ALU 0.10.0).
#
# PROVENANCE: from-scratch ALU implementation, written to COMPETE with (not
# port from) R2O's LLMM1 skinny GEMM. Zero shared code. Design: one warp per
# output row, lanes stride K in 16B (8-half) steps -> fully coalesced warp
# loads; x is tiny (10-12 KB, L2-resident) and re-read per warp; fp32
# accumulation via 4 x fdot2 per 16B; slab+reduce K-split for small N.
#
# WHY: vLLM 0.34 runs every unquantized fp16 linear (notably the lm_head,
# 151936x5120 on Qwen3.8-27B) through rocBLAS Cijk at decode — measured
# 7.07 ms/decode step at ~20% of copy bandwidth (2026-11-21 A/B profile).
# R2O's equivalent custom M=1 GEMV does the same work in 2.55 ms. This part
# replaces the rocBLAS path with the ALU kernel for M=1 fp16 only.
#
# INTEGRATION: wraps vllm.model_executor.layers.utils.rocm_unquantized_gemm
# (the dispatch function every linear module binds at build time via
# dispatch_unquantized_gemm). M=1 eligible calls go to torch op
# vllm.alu_fp16_gemv (direct_register_custom_op, graph-safe leaf); anything
# else falls through to the stock path bit-identically.
#
# Gates: master ALU_DISABLE, sub ALU_DISABLE_GEMV. Loud, never silent.
from __future__ import annotations

import os
import torch

from .w4a16 import _load_ext  # shared ext loader (same .so)

_gemm_op_ok = False


def _ensure_gemv_op(ext) -> bool:
    """Register torch.ops.vllm.alu_fp16_gemv as a graph-safe leaf op."""
    global _gemm_op_ok
    if _gemm_op_ok:
        return True
    try:
        from vllm.utils.torch_utils import direct_register_custom_op

        def _impl(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return ext.gemv(x, w)

        def _fake(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return x.new_empty((1, w.shape[0]))

        direct_register_custom_op(
            op_name="alu_fp16_gemv",
            op_func=_impl,
            fake_impl=_fake,
        )
        _gemm_op_ok = True
        print("[alu-attn] gemv: registered torch op vllm.alu_fp16_gemv "
              "(from-scratch M=1 fp16 GEMV, graph-safe).", flush=True)
        return True
    except Exception as e:  # noqa: BLE001
        print("[alu-attn] gemv: torch op registration FAILED (%r) -> "
              "rocBLAS path." % (e,), flush=True)
        return False


def _gemv_eligible(x, weight) -> bool:
    # M == 1 (exactly one token row), fp16, contiguous, K % 8 == 0,
    # K within the kernel's tuned range, N large enough to matter.
    return (
        x.is_cuda
        and x.dtype == torch.float16
        and weight.dtype == torch.float16
        and x.numel() == x.shape[-1]          # n == 1 for any leading dims
        and x.is_contiguous()
        and weight.dim() == 2
        and weight.is_contiguous()
        and weight.shape[1] % 8 == 0
        and 0 < weight.shape[1] <= 16384
        and weight.shape[0] >= 8
    )


# ---------------------------------------------------------------------------
# Small-N fp16 GEMV (GDN in_proj_ba family).
#
# Qwen3.8's GDN layers carry an unquantized merged gate linear in_proj_ba
# (per rank N=48, K=5120). vLLM 0.34 dispatches it to rocBLAS Cijk —
# 27 us/call at M=1, 48 GDN layers per decode step = 1.3 ms/step (2026-11-22
# pf1k profile: 48 Cijk_Alik + 48 Cijk_H_PostGSU epilogues per step, 1:1
# with gdn_dec_v4; plus 17-21 per mamba-align partial step). R2O runs the
# equivalent through its skinny path at ~0 ms. The from-scratch alu_ba_gemv
# kernel does the same work in ~4-5 us (M=1) and beats Cijk at prefill M
# too. It is mathematically identical to F.linear (fp32-accum fdot2), so
# routing ANY fp16 2-D linear with N <= 128 to it is safe.
#
# HOOK POINT: UnquantizedLinearMethod.apply (class-level). The M=1 wrapper
# on rocm_unquantized_gemm alone does NOT catch in_proj_ba on this build —
# its captured self._gemm_impl chain bypasses the patched module global in
# practice (2026-11-22 trace: Cijk, not alu_fp16_gemv, per GDN layer) — so
# the class-level patch is the authoritative hook; it runs before the
# captured _gemm_impl and only diverts shapes the stock path would send to
# rocBLAS anyway.
_ba_op_ok = False
_ba_any_op_ok = False
_ba_apply_hooked = False


def _ensure_ba_op(ext) -> bool:
    """Register torch.ops.vllm.alu_ba_gemv as a graph-safe leaf op."""
    global _ba_op_ok
    if _ba_op_ok:
        return True
    try:
        from vllm.utils.torch_utils import direct_register_custom_op

        def _impl(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return ext.ba_gemv(x, w)

        def _fake(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return x.new_empty((x.shape[0], w.shape[0]))

        direct_register_custom_op(
            op_name="alu_ba_gemv",
            op_func=_impl,
            fake_impl=_fake,
        )
        _ba_op_ok = True
        print("[alu-attn] gemv: registered torch op vllm.alu_ba_gemv "
              "(from-scratch small-N fp16 GEMV, graph-safe).", flush=True)
        return True
    except Exception as e:  # noqa: BLE001
        print("[alu-attn] gemv: ba torch op registration FAILED (%r) -> "
              "rocBLAS path." % (e,), flush=True)
        return False


def _ba_eligible(x, weight) -> bool:
    return (
        x.is_cuda
        and x.dtype == torch.float16
        and weight.dtype == torch.float16
        and x.dim() == 2
        and x.is_contiguous()
        and weight.dim() == 2
        and weight.is_contiguous()
        and 1 <= weight.shape[0] <= 128
        and weight.shape[1] % 8 == 0
        and 0 < weight.shape[1] <= 16384
        and 1 <= x.shape[0] <= 4096
    )


def _install_ba_apply_hook() -> bool:
    """Class-level hook on UnquantizedLinearMethod.apply (idempotent)."""
    global _ba_apply_hooked
    if _ba_apply_hooked:
        return True
    try:
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    except Exception as e:  # noqa: BLE001
        print("[alu-attn] gemv: UnquantizedLinearMethod unavailable (%r) -> "
              "stock small-N GEMM." % (e,), flush=True)
        return False
    if getattr(UnquantizedLinearMethod, "_alu_ba_hooked", False):
        _ba_apply_hooked = True
        return True
    orig = UnquantizedLinearMethod.apply

    def alu_apply(self, layer, x, bias=None):
        if bias is None and _ba_eligible(x, layer.weight):
            return torch.ops.vllm.alu_ba_gemv(x, layer.weight)
        return orig(self, layer, x, bias)

    alu_apply._alu_ba_orig = orig
    UnquantizedLinearMethod.apply = alu_apply
    UnquantizedLinearMethod._alu_ba_hooked = True
    _ba_apply_hooked = True
    print("[alu-attn] GEMV-ba part ON: UnquantizedLinearMethod.apply "
          "wrapped — fp16 2-D linears with N<=128 (GDN in_proj_ba) -> ALU "
          "from-scratch small-N GEMV; everything else unchanged.",
          flush=True)
    return True


# ---------------------------------------------------------------------------
# FORWARD-LEVEL ba hook (the authoritative one for vLLM 0.34 + GPTQ).
#
# in_proj_ba is created WITH the model's GPTQ quant config (create_ba_proj
# passes quant_config through), so its quant_method is AutoGPTQLinearMethod,
# NOT UnquantizedLinearMethod — the apply-level hook above never sees it.
# The checkpoint simply stores its weights as plain fp16, so the GPTQ
# method's apply falls back to a plain mm (rocBLAS Cijk: 27 us/call at M=1,
# 48 GDN layers/step = 1.3 ms/step). Patching the forward() of the linear
# classes that define one (Column/Row/Replicated — LinearBase has none)
# catches it regardless of quant method, and is safe for any other small
# fp16 linear (the op is mathematically identical to F.linear:
# fp32-accum fdot2, rel-L2 ~2e-4 vs fp32 reference).
_ba_fwd_hooked = False


def _ensure_ba_any_op(ext) -> bool:
    """Register torch.ops.vllm.alu_ba_any (3-arg, bias-aware) leaf op."""
    global _ba_any_op_ok
    if _ba_any_op_ok:
        return True
    try:
        from vllm.utils.torch_utils import direct_register_custom_op

        def _impl(x: torch.Tensor, w: torch.Tensor,
                  bias: torch.Tensor) -> torch.Tensor:
            return ext.ba_any(x, w, bias)

        def _fake(x: torch.Tensor, w: torch.Tensor,
                  bias: torch.Tensor) -> torch.Tensor:
            return x.new_empty((x.shape[0], w.shape[0]))

        direct_register_custom_op(
            op_name="alu_ba_any",
            op_func=_impl,
            fake_impl=_fake,
        )
        _ba_any_op_ok = True
        print("[alu-attn] gemv: registered torch op vllm.alu_ba_any "
              "(small-N fp16 GEMM, in-C++ dispatch, graph-safe).",
              flush=True)
        return True
    except Exception as e:  # noqa: BLE001
        print("[alu-attn] gemv: ba_any torch op registration FAILED (%r) "
              "-> rocBLAS small-N GEMM." % (e,), flush=True)
        return False


_ba_fwd_hooked = False
# "No bias" sentinel for the 3-arg op: numel()==0 means bias-less. The
# C++ side never touches its data, so a CPU tensor is fine.
_NO_BIAS = torch.empty(0, dtype=torch.float16)


def _install_ba_forward_hook() -> bool:
    """Forward-level hook — the PRODUCTION hook (vLLM 0.34 + GPTQ).

    TORCH.COMPILE CONTRACT: the Python gate may test ONLY per-layer
    constants (weight dtype/dim, bias presence). Any data-dependent
    condition (M range, contiguity, N/K ranges) must live in the C++ op
    (alu_ba_any), because vLLM compiles first at the 8192-token chunk,
    where an M-dependent Python gate resolves against the compile-time
    shape and bakes the stock branch into the graph for every later
    replay (including M=1 decode). The op is a registered leaf, so
    inductor keeps it in the graph; its C++ dispatch re-evaluates all
    eligibility on the real tensor at every launch and falls back to
    at::mm / at::addmm (stock-equivalent) when ineligible.

    Class coverage: LinearBase has NO forward of its own;
    ColumnParallelLinear (inherited by Merged/QKV/Stacked),
    RowParallelLinear and ReplicatedLinear each define their own.
    """
    global _ba_fwd_hooked
    if _ba_fwd_hooked:
        return True
    try:
        from vllm.model_executor.layers.linear import (
            ColumnParallelLinear, RowParallelLinear, ReplicatedLinear)
    except Exception as e:  # noqa: BLE001
        print("[alu-attn] gemv: linear classes unavailable (%r) -> stock "
              "small-N GEMM." % (e,), flush=True)
        return False
    if getattr(ColumnParallelLinear, "_alu_ba_fwd_hooked", False):
        _ba_fwd_hooked = True
        return True

    def make_wrapper(cls):
        orig = cls.forward

        def alu_forward(self, input_):
            # Per-layer constants only (see TORCH.COMPILE CONTRACT above).
            try:
                w = self.weight
            except Exception:  # noqa: BLE001
                w = None
            if (isinstance(w, torch.Tensor)
                    and w.dim() == 2
                    and w.dtype == torch.float16
                    and getattr(self, "bias", None) is None):
                out = torch.ops.vllm.alu_ba_any(input_, w, _NO_BIAS)
                if cls is ColumnParallelLinear or issubclass(
                        type(self), ColumnParallelLinear):
                    return out, None
                return out
            return orig(self, input_)

        alu_forward._alu_ba_orig = orig
        return alu_forward

    for cls in (ColumnParallelLinear, RowParallelLinear, ReplicatedLinear):
        cls.forward = make_wrapper(cls)
    ColumnParallelLinear._alu_ba_fwd_hooked = True
    _ba_fwd_hooked = True
    print("[alu-attn] GEMV-ba part ON (forward-level v2, compile-safe): "
          "Column/Row/ReplicatedLinear.forward wrapped — any fp16 2-D "
          "bias-less linear -> vllm.alu_ba_any (ALU small-N kernel when "
          "eligible, at::mm fallback otherwise, all decided in C++); "
          "all other layers unchanged.", flush=True)
    return True


def install_gemv_hook(_env_set, _on_gfx1030) -> bool:
    if _env_set("ALU_DISABLE") or _env_set("ALU_DISABLE_GEMV"):
        which = ("/ALU_DISABLE_GEMV"
                 if _env_set("ALU_DISABLE_GEMV") else "")
        print("[alu-attn] GEMV part OFF (ALU_DISABLE%s) -> stock fp16 GEMM "
              "(rocBLAS)." % which, flush=True)
        return False
    if not _on_gfx1030():
        print("[alu-attn] GEMV part OFF (not gfx1030) -> stock fp16 GEMM.",
              flush=True)
        return False
    ext = _load_ext()
    if ext is None or not hasattr(ext, "gemv"):
        print("[alu-attn] GEMV part OFF (ext without gemv) -> stock fp16 "
              "GEMM.", flush=True)
        return False
    if not _ensure_gemv_op(ext):
        return False

    # Small-N ba part (GDN in_proj_ba): forward-level hook + ba_any op
    # (in-C++ dispatch). Fails soft and independently of the M=1 part.
    # The apply-level hook (UnquantizedLinearMethod) is intentionally NOT
    # installed: on vLLM 0.34 + GPTQ the ba linear carries the GPTQ/AO
    # quant method, so only the forward-level hook catches it, and for
    # genuinely-unquantized linears the forward hook subsumes it (and its
    # M<=4096 gate disagreed with the kernel's M<=1024 dispatch).
    if hasattr(ext, "ba_any"):
        if _ensure_ba_any_op(ext):
            _install_ba_forward_hook()
        else:
            print("[alu-attn] GEMV-ba part OFF (op registration failed) "
                  "-> rocBLAS small-N GEMM.", flush=True)
    else:
        print("[alu-attn] GEMV-ba part OFF (ext without ba_any) -> stock "
              "small-N GEMM.", flush=True)

    try:
        import vllm.model_executor.layers.utils as lu
    except Exception as e:  # noqa: BLE001
        print("[alu-attn] GEMV part: layers.utils unavailable (%r) -> stock "
              "fp16 GEMM." % (e,), flush=True)
        return False
    if getattr(lu, "_alu_gemv_hooked", False):
        print("[alu-attn] GEMV part: already installed.", flush=True)
        return True

    orig = lu.rocm_unquantized_gemm

    def alu_rocm_unquantized_gemm(layer, x, weight, bias=None):
        if bias is None and _gemv_eligible(x, weight):
            return torch.ops.vllm.alu_fp16_gemv(x.reshape(1, -1), weight)
        return orig(layer, x, weight, bias)

    alu_rocm_unquantized_gemm._alu_orig = orig
    lu.rocm_unquantized_gemm = alu_rocm_unquantized_gemm
    lu._alu_gemv_hooked = True

    # Capture-state hook (shared with the W4A16 part): the K-split slab
    # buffer must take the immortal path during CUDA-graph capture.
    # _install_capture_hook is idempotent (skips already-hooked methods).
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
        if not getattr(GPUModelRunner.capture_model,
                       "_alu_w4a16_hooked", False):
            from .w4a16 import _install_capture_hook
            _install_capture_hook(ext)
            print("[alu-attn] GEMV part: capture-state hook installed here "
                  "(W4A16 part OFF).", flush=True)
    except Exception:  # noqa: BLE001
        pass

    print("[alu-attn] GEMV part ON: rocm_unquantized_gemm wrapped — M=1 "
          "fp16 unquantized linears (incl. lm_head) -> ALU from-scratch "
          "GEMV; all other shapes -> stock path unchanged.", flush=True)
    return True
