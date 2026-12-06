# SPDX-License-Identifier: GPL-3.0-only
# alu_qwen3827.gemm — OOT pluggable linear: skinny GEMM for Qwen3.8-27B on
# gfx1030, now FULLY ALU-OWNED (0.9.2), TORCH.COMPILE-CORRECT (0.13.0).
#
# Out-of-tree replacement for the in-tree concrete column-parallel linears via
# the stock OOT pluggable-layer registry. No host file is modified; the swap is
# GLOBAL by class name, so every dispatch is strictly gated (shape + dtype +
# policy + ALU-kernel self-test) to keep non-target workloads bit-identical.
#
# 0.9.2: the DECODE path no longer touches the host _rocm_C at all. It uses
# the ALU-native `alu_attn.skinny.skinny_mm` kernel (shipped in the alu-attn
# base wheel, built from ALU's own csrc — one-wave-per-(row,kslice), P-way
# in-block K-split, 16B coalesced, fp32 accumulate). That kernel is
# host-AGNOSTIC (its own .so, no dependency on any vLLM tree's _rocm_C), so
# the decode GEMM works identically on stock 0.31.0, the reference tree, or
# any other tree. The 0.9.1 host-kernel self-test (which REFUSED on stock
# because stock's 36MB _rocm_C LLMM1 is wrong + wvSplitK crashes) is replaced
# by a self-test of the ALU kernel itself — which is always correct on this
# model's shapes, so decode is ACTIVE on every tree and the stock 12.4 t/s
# decode floor closes.
#
# 0.13.0: the decode dispatch is TORCH.COMPILE-CORRECT. The 0.9.x dispatch
# computed `n = x.numel() // x.size(-1)` and tested `1 <= n <= 5` in traced
# Python; with a dynamic (symbolic) batch dimension that inequality is
# unresolvable at trace time and the branch resolved against the compile-time
# shape (the 8192-token warmup chunk) — baking `return None` into the compiled
# graph for every later replay, including M=1 decode. Symptom: the boot log
# said "decode dispatch ACTIVE" while the CUDA-graphed decode ran hipBLAS
# Cijk (27-52 us/call) instead of the 3.6 us skinny kernel — verified by
# production kernel census (48x Cijk/decode span, 0x m1_ksplit).
# Fix (the ALU hook contract, see vault "ALU W4A16 Kernel Study 2026-11-20.md"
# appendix L): the traced Python gate tests ONLY per-layer constants (bias
# presence, dtype, dim, N%4/K%8/K<=8192, verification verdict) and calls a
# REGISTERED LEAF OP, vllm.alu_qwen3827_decode. All runtime dispatch — M
# range, contiguity, P selection — happens inside the op's runtime impl,
# which is opaque to inductor (it executes at replay time, so its kernels are
# captured by the CUDA graph). Ineligible inputs fall back to F.linear
# (exact stock path) inside the op.
#
# Paths:
#   prefill  n>=128, (m,k)=(8704,5120) -> two half-N F.linear + cat (rocBLAS
#            M=1024 N-cliff fix; pure Python, any _rocm_C). UNCHANGED.
#   decode   M==1    -> vllm.alu_qwen3827_decode -> alu_attn.skinny.skinny_mm16
#                       (P autotuned, capture-safe heuristic when cold)
#            M=2..4  -> vllm.alu_qwen3827_decode -> alu_attn.smallm_ext.
#                       smallm_mm (weight-stationary multi-row kernel; P
#                       per-shape cache, heuristic under capture)
#            M>=5    -> F.linear (stock; n==5 was refused since 0.9.1)
#
# ALU-KERNEL SELF-TEST (loud, never silent): once per device, at the first
# swapped linear-layer init (GPU up, pre-capture), the ALU skinny (M=1) and
# smallm (M=2..4) kernels are verified against float32 references on this
# model's per-rank decode shapes and the P-autotune caches are warmed (so no
# autotune/timing runs under CUDA graph capture). On any failure the affected
# dispatch REFUSES (stays on the stock path) and the boot/worker log says
# why. The kernels' own capture-safe guards are a second layer: if they are
# somehow reached during capture with a cold cache, they use P heuristics
# (never timing events).
from __future__ import annotations

import logging
import os
from threading import RLock

import torch

from alu_attn.hardware import env_set
from alu_attn.integration import startup_once, register_tensor_op
from alu_attn.numerics import relative_max_error
from alu_qwen3827.policy import resolve_addon_capability

_logger = logging.getLogger("alu_qwen3827.gemm")

# Validated N-cliff (M,K) shape for the prefill split (Qwen3.8-27B per-rank @
# TP4): FFN gate_up = 2 * (intermediate 17408 / 4) = (8704, 5120).
_SPLIT_SHAPES = {(8704, 5120)}

# Per-rank (N,K) decode GEMM shapes for Qwen3.8-27B @ TP4 — used to verify the
# ALU kernels AND warm their P-autotune caches (derived from the live model;
# the P0 catalog). The kernels are shape-generic; these are just the ones
# that occur.
_DECODE_SHAPES = (
    (8704, 5120),   # FFN gate_up (hot)
    (5120, 4352),   # FFN down
    (4096, 5120),   # GDN in_proj_qkvz
    (1536, 5120),   # full-attn q
    (512, 5120),    # full-attn k+v
    (5120, 1536),   # full-attn o
)
# Small-m (M=2..4) verification shapes: the hot FFN shape plus a small-N
# shape (GDN in_proj_ba per-rank class, e.g. (48, 5120) @ TP2).
_SMALLM_VERIFY_SHAPES = (
    (8704, 5120),
    (48, 5120),
)
_VERIFY_REL_TOL = 1e-3   # ALU kernels are fp32-accum (abs err ~2e-5); 1e-3 is generous

_cap_cache: dict | None = None
_skinny_verify: dict = {}  # device ordinal -> immutable completed verdict
_smallm_verify: dict = {}
_verify_lock = RLock()
_skinny_mod = None                   # cached alu_attn.skinny module (or None)
_smallm_mod = None                   # cached alu_attn.smallm_ext module (or None)
_smallm_p_cache: dict = {}           # (device,M,N,K) -> measured P (1/2/4)
_decode_lib = None
_decode_op_ok = False                # vllm.alu_qwen3827_decode registered


def _cap() -> dict:
    global _cap_cache
    if _cap_cache is None or env_set("ALU_QWEN3827_RESOLVE"):
        _cap_cache = resolve_addon_capability()
    return _cap_cache


def _get_skinny():
    """Import the ALU-native skinny ext once. None if unavailable (base wheel
    < 0.9.2 or install problem)."""
    global _skinny_mod
    if _skinny_mod is None and not hasattr(_get_skinny, "_tried"):
        _get_skinny._tried = True
        try:
            from alu_attn import skinny as _m   # alu_attn/skinny*.so (base wheel)
            if (hasattr(_m, "skinny_mm16") and hasattr(_m, "skinny_tune")
                    and getattr(_m, "SKINNY_TUNING_ABI", 0) == 1):
                _skinny_mod = _m
        except Exception as e:   # noqa: BLE001
            _logger.warning("[alu-qwen3827] alu_attn.skinny unavailable: %s" % str(e)[:90])
    return _skinny_mod


def _get_smallm():
    """Import the ALU-native small-M ext once (weight-stationary M=2..12
    kernel; base wheel >= 0.9.2). None if unavailable."""
    global _smallm_mod
    if _smallm_mod is None and not hasattr(_get_smallm, "_tried"):
        _get_smallm._tried = True
        try:
            from alu_attn import smallm_ext as _m   # alu_attn/smallm_ext*.so
            if hasattr(_m, "smallm_mm") and getattr(_m, "SMALLM_VALIDATION_ABI", 0) == 1:
                _smallm_mod = _m
        except Exception as e:   # noqa: BLE001
            _logger.warning("[alu-qwen3827] alu_attn.smallm_ext unavailable: %s" % str(e)[:90])
    return _smallm_mod


def _verify_skinny_kernel(device: torch.device) -> dict:
    """Explicit startup verification; no lazy GPU work during inference."""
    if device.type != "cuda":
        return {"ok": False, "detail": "GPU required"}
    with torch.cuda.device(device):
        ordinal = torch.cuda.current_device()
        # Avoid waiting for another thread's GPU warmup while capturing.
        if torch.cuda.is_current_stream_capturing():
            return _skinny_verify.get(ordinal, {"ok": False, "detail": "deferred (graph capture)"})
        with _verify_lock:
            if ordinal not in _skinny_verify:
                _skinny_verify[ordinal] = _run_skinny_verification(device)
            return _skinny_verify[ordinal]


def _run_skinny_verification(device: torch.device) -> dict:

    mod = _get_skinny()
    if mod is None:
        verdict = {"ok": False,
                          "detail": "alu_attn.skinny not importable (base wheel < 0.9.2?)"}
        _logger.warning(
            "[alu-qwen3827] GEMM skinny decode: REFUSED (%s). Decode GEMMs stay on the "
            "stock path. Fix: pip install the alu-attn 0.9.2 base wheel (bundles the "
            "ALU-native skinny kernel)." % verdict["detail"])
        return verdict

    detail: list[str] = []
    ok = True
    for (N, K) in _DECODE_SHAPES:
        w = (torch.randn(N, K, device=device, dtype=torch.float16) * 0.02).contiguous()
        x = (torch.randn(K, device=device, dtype=torch.float16) * 0.02).contiguous()
        try:
            out = mod.skinny_tune(w, x, True)        # explicit pre-capture warmup
            ref = x.float() @ w.float().T         # [N] fp32
            rel = relative_max_error(out, ref)
            if rel >= _VERIFY_REL_TOL:
                ok = False
                detail.append("skinny_mm16 N=%d K=%d rel=%.1e (>=tol)" % (N, K, rel))
        except Exception as e:   # noqa: BLE001
            ok = False
            detail.append("skinny_mm16 N=%d K=%d exception: %s" % (N, K, str(e)[:50]))
            break

    verdict = {"ok": ok,
                      "detail": "; ".join(detail) if detail else
                                "ALU skinny kernel verified on %d decode shapes (fp32-accum, fp16 out)"
                                % len(_DECODE_SHAPES)}
    if ok:
        _logger.warning(
            "[alu-qwen3827] GEMM skinny decode: ALU kernel VERIFIED (M=1; host-agnostic, "
            "fp32-accum, fp16 out) - M=1 dispatch ACTIVE via alu_attn.skinny. "
            "No host _rocm_C dependency.")
    else:
        _logger.warning(
            "[alu-qwen3827] GEMM skinny decode (M=1): REFUSED - ALU skinny kernel failed "
            "self-test (%s). M=1 decode GEMMs stay on the stock path."
            % verdict["detail"])
    return verdict


def _verify_smallm_kernel(device: torch.device) -> dict:
    """Explicit startup verification; no lazy GPU work during inference."""
    if device.type != "cuda":
        return {"ok": False, "detail": "GPU required"}
    with torch.cuda.device(device):
        ordinal = torch.cuda.current_device()
        # Avoid waiting for another thread's GPU warmup while capturing.
        if torch.cuda.is_current_stream_capturing():
            return _smallm_verify.get(ordinal, {"ok": False, "detail": "deferred (graph capture)"})
        with _verify_lock:
            if ordinal not in _smallm_verify:
                _smallm_verify[ordinal] = _run_smallm_verification(device)
            return _smallm_verify[ordinal]


def _run_smallm_verification(device: torch.device) -> dict:

    mod = _get_smallm()
    if mod is None:
        verdict = {"ok": False,
                          "detail": "alu_attn.smallm_ext not importable (base wheel < 0.9.2?)"}
        _logger.warning(
            "[alu-qwen3827] GEMM smallm decode: REFUSED (%s). M=2..4 decode GEMMs stay on "
            "the stock path." % verdict["detail"])
        return verdict

    detail: list[str] = []
    ok = True
    for (N, K) in _SMALLM_VERIFY_SHAPES:
        w = (torch.randn(N, K, device=device, dtype=torch.float16) * 0.02).contiguous()
        for M in (2, 4):
            x = (torch.randn(M, K, device=device, dtype=torch.float16) * 0.02).contiguous()
            P = _pick_smallm_p(M, N, K, w, x, tune=True)
            try:
                out = mod.smallm_mm(w, x, M, N, K, P)
                ref = x.float() @ w.float().T
                rel = relative_max_error(out, ref)
                if rel >= _VERIFY_REL_TOL:
                    ok = False
                    detail.append("smallm_mm M=%d N=%d K=%d rel=%.1e (>=tol)" % (M, N, K, rel))
            except Exception as e:   # noqa: BLE001
                ok = False
                detail.append("smallm_mm M=%d N=%d K=%d exception: %s" % (M, N, K, str(e)[:50]))
                break

    verdict = {"ok": ok,
                      "detail": "; ".join(detail) if detail else
                                "ALU smallm kernel verified (M=2,4) on %d shapes (fp32-accum, fp16 out)"
                                % len(_SMALLM_VERIFY_SHAPES)}
    if ok:
        _logger.warning(
            "[alu-qwen3827] GEMM smallm decode: ALU kernel VERIFIED (M=2..4; weight-stationary) "
            "- M=2..4 dispatch ACTIVE via alu_attn.smallm_ext.")
    else:
        _logger.warning(
            "[alu-qwen3827] GEMM smallm decode (M=2..4): REFUSED - ALU smallm kernel failed "
            "self-test (%s). M=2..4 decode GEMMs stay on the stock path."
            % verdict["detail"])
    return verdict


# ---------------------------------------------------------------------------
# vllm.alu_qwen3827_decode — the torch.compile-safe leaf op (0.13.0).
#
# The traced Python gate (_gemm_decode_impl) may only test per-layer
# constants; the runtime dispatch (M range, contiguity, P selection,
# kernel choice, stock fallback) lives HERE, in the op's runtime impl.
# Custom ops are opaque leaves: inductor keeps the call in the graph and it
# executes at replay time, so the kernels it launches are captured by the
# CUDA graph.
# ---------------------------------------------------------------------------

def _skinny_decode_op_impl(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Runtime dispatch (executes at replay time; never traced)."""
    if x.dtype != torch.float16 or w.dtype != torch.float16 or x.dim() != 2 or w.dim() != 2:
        raise ValueError("ALU decode leaf requires rank-two FP16 inputs")
    # Runtime eligibility (real tensors; the traced gate already checked the
    # per-layer constants: fp16, 2-D, bias-less, N%4, K%8, K<=8192).
    if not (x.dtype == torch.float16 and w.dtype == torch.float16
            and x.device.type == "cuda" and w.device == x.device
            and x.is_contiguous() and w.is_contiguous()
            and x.data_ptr() % 16 == 0 and w.data_ptr() % 16 == 0
            and x.dim() == 2 and w.dim() == 2
            and x.size(1) == w.size(1)
            and 0 < w.size(1) <= 8192 and w.size(1) % 8 == 0
            and 0 < w.size(0) and w.size(0) % 4 == 0):
        return torch.nn.functional.linear(x, w)
    M = x.shape[0]
    N, K = w.shape
    if M == 1:
        v = _skinny_verify.get(x.device.index)
        mod = _skinny_mod  # startup-loaded; no import during capture
        if v is None or not v["ok"] or mod is None:
            return torch.nn.functional.linear(x, w)
        # [N] fp16; P autotuned (cached) — capture-safe heuristic when cold.
        return mod.skinny_mm16(w, x.reshape(-1), -1).unsqueeze(0)
    if 2 <= M <= 4:
        v = _smallm_verify.get(x.device.index)
        mod = _smallm_mod  # startup-loaded; no import during capture
        if v is None or not v["ok"] or mod is None:
            return torch.nn.functional.linear(x, w)
        P = _pick_smallm_p(M, N, K, w, x)
        return mod.smallm_mm(w, x, M, N, K, P)
    # M >= 5: prefill territory. The N-cliff split lives INSIDE this op
    # (0.9.12): apply()'s traced _gemm_split_impl is never reached once the
    # decode leaf gate fronts the layer, and ONLY here is the real M known at
    # replay time. gate_up (8704,5120): two half-N F.linear (rocBLAS M=1024
    # N-cliff fix). M = 5..127 stays stock (n==5 refused since 0.9.1).
    if M >= 128 and (N, K) in _SPLIT_SHAPES:
        h = N // 2
        return torch.cat(
            (torch.nn.functional.linear(x, w[:h], None),
             torch.nn.functional.linear(x, w[h:], None)),
            dim=-1,
        )
    return torch.nn.functional.linear(x, w)


def _skinny_decode_op_fake(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    # The public leaf is FP16-only; fallback is restricted to the same dtype.
    torch._check(x.dtype == torch.float16 and w.dtype == torch.float16)
    torch._check(x.dim() == 2 and w.dim() == 2)
    return x.new_empty((x.shape[0], w.shape[0]))


@startup_once
def _ensure_decode_op() -> bool:
    """Register vllm.alu_qwen3827_decode (soft-fail: on failure the decode
    dispatch stays on the stock path)."""
    global _decode_op_ok, _decode_lib
    if _decode_op_ok:
        return True
    try:
        _decode_lib = register_tensor_op("vllm",
            "alu_qwen3827_decode(Tensor x, Tensor w) -> Tensor",
            _skinny_decode_op_impl, _skinny_decode_op_fake)
        _decode_op_ok = True
        _logger.warning("[alu-qwen3827] registered torch op vllm.alu_qwen3827_decode "
                        "(leaf; runtime dispatch; graph-safe).")
    except Exception as e:   # noqa: BLE001
        _logger.warning("[alu-qwen3827] decode op registration FAILED (%s); "
                        "decode dispatch stays stock." % str(e)[:90])
    return _decode_op_ok


def _pick_smallm_p(M: int, N: int, K: int, w: torch.Tensor,
                   x: torch.Tensor, *, tune=False) -> int:
    """Measured plans are device-local; cold dispatch never times kernels."""
    key = (w.device.index, M, N, K)
    cached = _smallm_p_cache.get(key)
    if cached is not None:
        return cached
    candidates = [p for p in (1, 2, 4) if K % (p * 8) == 0]
    if not candidates:
        raise ValueError("small-M GEMM requires K divisible by eight")
    heuristic = candidates[-1]
    if not tune:
        return heuristic
    with torch.cuda.device(w.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("small-M tuning must run before graph capture")
        mod = _get_smallm()
        stream = torch.cuda.current_stream(w.device)
        best, bp = float("inf"), heuristic
        for cand in candidates:
            mod.smallm_mm(w, x, M, N, K, cand)
            t0 = torch.cuda.Event(enable_timing=True)
            t1 = torch.cuda.Event(enable_timing=True)
            t0.record(stream)
            for _ in range(10):
                mod.smallm_mm(w, x, M, N, K, cand)
            t1.record(stream)
            t1.synchronize()
            dt = t0.elapsed_time(t1)
            if dt < best:
                best, bp = dt, cand
        if len(_smallm_p_cache) >= 4096:
            _smallm_p_cache.clear()
        return _smallm_p_cache.setdefault(key, bp)


def _gemm_split_impl(x, weight, bias):
    """Prefill N-cliff split (n>=128). Returns None when not eligible."""
    if bias is not None or not weight.is_contiguous():
        return None
    # Keep BF16 projection arithmetic on the exact host route. The split
    # optimization was qualified for the FP16 workload, not BF16 models.
    if x.dtype != torch.float16 or weight.dtype != torch.float16:
        return None
    n = x.numel() // x.size(-1)
    m, k = weight.shape[0], weight.shape[1]
    if (m, k) not in _SPLIT_SHAPES or m % 2 != 0 or n < 128:
        return None
    h = m // 2
    return torch.cat(
        (
            torch.nn.functional.linear(x, weight[:h], None),
            torch.nn.functional.linear(x, weight[h:], None),
        ),
        dim=-1,
    )


def _gemm_decode_impl(x, weight, bias):
    """Decode dispatch (0.13.0, torch.compile-safe).

    TRACED PYTHON GATE — per-layer constants ONLY (the ALU hook contract):
    bias presence, dtype, dim, K match, N%4/K%8/K<=8192 (all per-layer
    constants), verification verdict (module-global, set pre-capture).
    The dynamic dimension x.size(0) (= the decode batch M) is NEVER tested
    here: any data-dependent condition baked at compile time against the
    8192-token warmup shape silently kills the dispatch for M=1 replays.
    All runtime dispatch happens inside the vllm.alu_qwen3827_decode leaf
    op (executes at replay time; kernels are captured by the CUDA graph).
    """
    if bias is not None:
        return None
    if (weight.dtype != torch.float16 or x.dtype != torch.float16
            or weight.device.type != "cuda" or x.device != weight.device
            or not weight.is_contiguous()):
        return None
    if not (weight.dim() == 2 and x.dim() == 2 and x.size(-1) == weight.size(1)):
        return None
    m, k = weight.shape[0], weight.shape[1]
    if m % 4 != 0 or k % 8 != 0 or k > 8192:
        return None
    if not _decode_op_ok:
        return None
    return torch.ops.vllm.alu_qwen3827_decode(x, weight)


def make_oot_linear(stock_linear_cls, quant_method_cls=None):
    """Build an OOT subclass of a concrete stock linear that swaps the
    unquantized GEMM for the split/decode paths when eligible."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod as _StockLM

    base_method = quant_method_cls or _StockLM

    class _AluLinearMethod(base_method):  # type: ignore[misc, valid-type]
        def apply(self, layer, x, bias=None):
            # (envs imported at call time: runtime only, never during vLLM
            # import, so no circular-import risk.)
            if _cap()["GEMM"]["enabled"]:
                from vllm import envs as _envs
                if not _envs.VLLM_BATCH_INVARIANT:
                    out = _gemm_decode_impl(x, layer.weight, bias)
                    if out is not None:
                        return out
                    out = _gemm_split_impl(x, layer.weight, bias)
                    if out is not None:
                        return out
            # Everything else: EXACT stock path (all stock guards preserved).
            return super().apply(layer, x, bias)

    class _AluLinear(stock_linear_cls):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if type(self.quant_method) is base_method:
                self.quant_method = _AluLinearMethod()
                # Per-device ALU-kernel self-tests + autotune warm at the first
                # swapped linear (GPU up, model load, pre-capture). Unverified devices use stock dispatch until explicit warmup.
                if _cap()["GEMM"]["enabled"]:
                    try:
                        dev = self.weight.device
                        if dev.type == "cuda" and self.weight.dtype == torch.float16:
                            _verify_skinny_kernel(dev)
                            _verify_smallm_kernel(dev)
                    except Exception as exc:
                        _logger.warning("ALU GEMM warmup failed; unverified paths stay stock: %s", exc)

    _AluLinear.__name__ = stock_linear_cls.__name__
    _AluLinear.__qualname__ = stock_linear_cls.__qualname__
    return _AluLinear


# The general plugin registers the leaf explicitly before model construction.
