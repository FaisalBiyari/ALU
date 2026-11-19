# alu_qwen3827.gemm — OOT pluggable linear: skinny GEMM for Qwen3.8-27B on
# gfx1030, now FULLY ALU-OWNED (0.9.2).
#
# Out-of-tree replacement for the in-tree concrete column-parallel linears via
# the stock OOT pluggable-layer registry. No host file is modified; the swap is
# GLOBAL by class name, so every dispatch is strictly gated (shape + dtype +
# policy + ALU-kernel self-test) to keep non-target workloads bit-identical.
#
# 0.9.2: the DECODE path no longer touches the host _rocm_C at all. It uses the
# ALU-native `alu_attn.skinny.skinny_mm` kernel (shipped in the alu-attn base
# wheel, built from ALU's own csrc — one-wave-per-(row,kslice), P-way in-block
# K-split, 16B coalesced, fp32 accumulate). That kernel is host-AGNOSTIC (its
# own .so, no dependency on any vLLM tree's _rocm_C), so the decode GEMM works
# identically on stock 0.31.0, the reference tree, or any other tree. The 0.9.1
# host-kernel self-test (which REFUSED on stock because stock's 36MB _rocm_C
# LLMM1 is wrong + wvSplitK crashes) is replaced by a self-test of the ALU
# kernel itself — which is always correct on this model's shapes, so decode is
# ACTIVE on every tree and the stock 12.4 t/s decode floor closes.
#
# Paths:
#   prefill  n>=128, (m,k)=(8704,5120) -> two half-N F.linear + cat (rocBLAS
#            M=1024 N-cliff fix; pure Python, any _rocm_C). UNCHANGED.
#   decode   n==1    -> alu_attn.skinny.skinny_mm(weight, x)   [fast path]
#            n=2..5  -> stacked skinny_mm (MTP-verify fallback; P already
#                       cached per shape after the first call).
#
# ALU-KERNEL SELF-TEST (loud, never silent): once per process, at the first
# swapped linear-layer init (GPU up, pre-capture), the ALU skinny kernel is
# verified against a float32 reference on this model's per-rank decode shapes
# and the P-autotune cache is warmed (so no autotune/timing runs under CUDA
# graph capture). On any failure the decode dispatch REFUSES (stays on the
# stock path) and the boot/worker log says why. The kernel's own capture-safe
# guard is a second layer: if skinny_mm is somehow reached during capture with
# a cold cache, it uses a P heuristic (never timing events).
from __future__ import annotations

import logging
import os

import torch

from alu_qwen3827.policy import resolve_addon_capability

_logger = logging.getLogger("alu_qwen3827.gemm")

# Validated N-cliff (M,K) shape for the prefill split (Qwen3.8-27B per-rank @
# TP4): FFN gate_up = 2 * (intermediate 17408 / 4) = (8704, 5120).
_SPLIT_SHAPES = {(8704, 5120)}

# Per-rank (N,K) decode GEMM shapes for Qwen3.8-27B @ TP4 — used to verify the
# ALU kernel AND warm its P-autotune cache (derived from the live model; the
# P0 catalog). The kernel is shape-generic; these are just the ones that occur.
_DECODE_SHAPES = (
    (8704, 5120),   # FFN gate_up (hot)
    (5120, 4352),   # FFN down
    (4096, 5120),   # GDN in_proj_qkvz
    (1536, 5120),   # full-attn q
    (512, 5120),    # full-attn k+v
    (5120, 1536),   # full-attn o
)
_VERIFY_REL_TOL = 1e-3   # ALU kernel is fp32-accum (abs err ~2e-5); 1e-3 is generous

_cap_cache: dict | None = None
_skinny_verify: dict | None = None   # {"ok": bool, "detail": str}
_skinny_mod = None                   # cached alu_attn.skinny module (or None)


def _cap() -> dict:
    global _cap_cache
    if _cap_cache is None or os.environ.get("ALU_QWEN3827_RESOLVE") == "1":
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
            if hasattr(_m, "skinny_mm"):
                _skinny_mod = _m
        except Exception as e:   # noqa: BLE001
            _logger.warning("[alu-qwen3827] alu_attn.skinny unavailable: %s" % str(e)[:90])
    return _skinny_mod


def _verify_skinny_kernel(device: torch.device) -> dict:
    """One-shot ALU skinny-kernel verification + P-autotune warm (see module
    docstring). Returns {"ok": bool, "detail": str}. Host-agnostic: validates
    the ALU kernel (not the host _rocm_C), so it is ACTIVE on every tree."""
    global _skinny_verify
    if _skinny_verify is not None:
        return _skinny_verify
    # No timing (.item()/events) inside a CUDA graph capture; defer to a later
    # call. The kernel's own capture-safe guard covers the deferred case.
    if torch.cuda.is_current_stream_capturing():
        return {"ok": False, "detail": "deferred (graph capture)"}

    mod = _get_skinny()
    if mod is None:
        _skinny_verify = {"ok": False,
                          "detail": "alu_attn.skinny not importable (base wheel < 0.9.2?)"}
        _logger.warning(
            "[alu-qwen3827] GEMM skinny decode: REFUSED (%s). Decode GEMMs stay on the "
            "stock path. Fix: pip install the alu-attn 0.9.2 base wheel (bundles the "
            "ALU-native skinny kernel)." % _skinny_verify["detail"])
        return _skinny_verify

    detail: list[str] = []
    ok = True
    for (N, K) in _DECODE_SHAPES:
        w = (torch.randn(N, K, device=device, dtype=torch.float16) * 0.02).contiguous()
        x = (torch.randn(K, device=device, dtype=torch.float16) * 0.02).contiguous()
        try:
            out = mod.skinny_mm(w, x, -1)           # autotunes P (warms cache) + runs
            ref = x.float() @ w.float().T           # [N] fp32
            rel = (out.float() - ref).abs().max().item() / ref.abs().max().item()
            if rel >= _VERIFY_REL_TOL:
                ok = False
                detail.append("skinny_mm N=%d K=%d rel=%.1e (>=tol)" % (N, K, rel))
        except Exception as e:   # noqa: BLE001
            ok = False
            detail.append("skinny_mm N=%d K=%d exception: %s" % (N, K, str(e)[:50]))
            break

    _skinny_verify = {"ok": ok,
                      "detail": "; ".join(detail) if detail else
                                "ALU skinny kernel verified on %d decode shapes (fp32)" % len(_DECODE_SHAPES)}
    # One-line boot verdict at WARNING (vLLM filters third-party INFO; this
    # component state must be visible in the boot log — loud, never silent).
    if ok:
        _logger.warning(
            "[alu-qwen3827] GEMM skinny decode: ALU kernel VERIFIED (host-agnostic, fp32) - "
            "decode dispatch ACTIVE via alu_attn.skinny (n==1 fast path, n=2..5 stacked). "
            "No host _rocm_C dependency.")
    else:
        _logger.warning(
            "[alu-qwen3827] GEMM skinny decode: REFUSED - ALU skinny kernel failed self-test "
            "(%s). Decode GEMMs stay on the stock path." % _skinny_verify["detail"])
    return _skinny_verify


def _gemm_split_impl(x, weight, bias):
    """Prefill N-cliff split (n>=128). Returns None when not eligible."""
    if bias is not None or not weight.is_contiguous():
        return None
    if x.dtype not in (torch.float16, torch.bfloat16):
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
    """Decode skinny dispatch (n=1..5) via the ALU-native kernel. Returns None
    when not eligible or when the ALU kernel failed verification (caller falls
    back to stock). No host _rocm_C dependency."""
    if bias is not None or not weight.is_contiguous():
        return None
    if x.dtype not in (torch.float16, torch.bfloat16):
        return None
    n = x.numel() // x.size(-1)
    m, k = weight.shape[0], weight.shape[1]
    if not (1 <= n <= 5):
        return None
    if m % 4 != 0 or k % 8 != 0 or k > 8192:
        return None
    v = _verify_skinny_kernel(weight.device)
    if not v["ok"]:
        return None
    mod = _get_skinny()
    if mod is None:
        return None
    k_last = weight.shape[1]
    if n == 1:
        out = mod.skinny_mm(weight, x.reshape(-1).contiguous(), -1)      # [m] fp32
    else:
        # MTP-verify fallback: stacked single-row calls (P cached per shape).
        # n==5 marginal on reference-stack parity -> keep stock for n==5 (refuse), as 0.9.1.
        if n > 4:
            return None
        rows = [mod.skinny_mm(weight, x.reshape(-1, k_last)[i].contiguous(), -1)
                for i in range(n)]
        out = torch.stack(rows, dim=0)                                   # [n, m] fp32
    return out.to(x.dtype).reshape(*x.shape[:-1], weight.shape[0])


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
            if isinstance(self.quant_method, base_method) and not isinstance(
                self.quant_method, _AluLinearMethod
            ):
                self.quant_method = _AluLinearMethod()
                # One-shot ALU-kernel self-test + autotune warm at the first
                # swapped linear (GPU up, model load, pre-capture). Lazy retry
                # on the first decode call covers the non-swapped/edge cases.
                if _cap()["GEMM"]["enabled"]:
                    try:
                        dev = self.weight.device
                        if dev.type == "cuda":
                            _verify_skinny_kernel(dev)
                    except Exception:   # noqa: BLE001 - retried lazily later
                        pass

    _AluLinear.__name__ = stock_linear_cls.__name__
    _AluLinear.__qualname__ = stock_linear_cls.__qualname__
    return _AluLinear