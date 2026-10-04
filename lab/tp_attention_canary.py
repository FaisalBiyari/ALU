"""Validate ALU Attention prefill and decode for Qwen-style TP=1/2/4/8 rank-local head layouts.

This is a single-GPU canary: tensor parallelism itself is owned by the serving framework.
ALU Attention only needs to compute each rank's local attention correctly. The matrix below
matches a 24-query-head / 4-KV-head model when KV heads are sharded through TP4 and replicated
at TP8:

    TP1: Hq=24, Hkv=4, local GQA=6
    TP2: Hq=12, Hkv=2, local GQA=6
    TP4: Hq= 6, Hkv=1, local GQA=6
    TP8: Hq= 3, Hkv=1, local GQA=3

The cache uses the vLLM-style interleaved row ABI exercised by the production integration:
[K(head_dim) | V(head_dim)] with kv_row=2*head_dim and v_off=head_dim.
"""
import math
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT, "package"))

from alu_attn import _C, flash_attn_func  # noqa: E402


def decode_reference(q, k, v, scale):
    """q: [1,1,Hq,D], k/v: [ctx,Hkv,D]."""
    hq = q.shape[2]
    hkv = k.shape[1]
    kr = k.repeat_interleave(hq // hkv, dim=1)
    vr = v.repeat_interleave(hq // hkv, dim=1)
    scores = torch.einsum("bthd,shd->bths", q.float(), kr.float()) * scale
    return torch.einsum("bths,shd->bthd", torch.softmax(scores, dim=-1), vr.float())


def prefill_reference(q, k, v, scale):
    """q: [B,S,Hq,D], k/v: [B,S,Hkv,D]."""
    hq = q.shape[2]
    hkv = k.shape[2]
    kr = k.repeat_interleave(hq // hkv, dim=2)
    vr = v.repeat_interleave(hq // hkv, dim=2)
    scores = torch.einsum("bthd,bshd->bhts", q.float(), kr.float()) * scale
    return torch.einsum("bhts,bshd->bthd", torch.softmax(scores, dim=-1), vr.float())


def run_prefill_case(tp, hq, hkv, *, seq=32, d=128):
    device = torch.device("cuda:0")
    dtype = torch.float16
    scale = 1.0 / math.sqrt(d)
    q = (torch.randn(1, seq, hq, d, device=device, dtype=dtype) * 0.1).contiguous()
    k = (torch.randn(1, seq, hkv, d, device=device, dtype=dtype) * 0.1).contiguous()
    v = (torch.randn(1, seq, hkv, d, device=device, dtype=dtype) * 0.1).contiguous()
    out = flash_attn_func(q, k, v, softmax_scale=scale, causal=False)
    ref = prefill_reference(q, k, v, scale)
    err = float((out.float() - ref).abs().max().item())
    print(f"TP{tp} prefill: Hq={hq:2d} Hkv={hkv} GQA={hq // hkv} max_abs_err={err:.6f}")
    if err > 0.05:
        raise RuntimeError(f"TP{tp} prefill error is too large: {err}")


def run_case(tp, hq, hkv, *, page=1024, ctx=64, d=256):
    device = torch.device("cuda:0")
    dtype = torch.float16
    scale = 1.0 / math.sqrt(d)

    q = (torch.randn(1, 1, hq, d, device=device, dtype=dtype) * 0.1).contiguous()
    k = (torch.randn(ctx, hkv, d, device=device, dtype=dtype) * 0.1).contiguous()
    v = (torch.randn(ctx, hkv, d, device=device, dtype=dtype) * 0.1).contiguous()

    cache = torch.zeros((1, page, hkv, 2 * d), device=device, dtype=dtype)
    cache[0, :ctx, :, :d].copy_(k)
    cache[0, :ctx, :, d:].copy_(v)
    block_table = torch.tensor([[0]], device=device, dtype=torch.int32)
    cache_seqlens = torch.tensor([ctx], device=device, dtype=torch.int32)

    result = _C.dec(
        q, cache, cache, block_table, cache_seqlens,
        None, None, None, None, False, scale, -1, 0,
        kv_row=2 * d, v_off=d,
    )
    out = result[0] if isinstance(result, (tuple, list)) else result
    torch.cuda.synchronize()

    ref = decode_reference(q, k, v, scale)
    err = float((out.float() - ref).abs().max().item())
    print(f"TP{tp} decode: Hq={hq:2d} Hkv={hkv} GQA={hq // hkv} max_abs_err={err:.6f}")
    if err > 0.05:
        raise RuntimeError(f"TP{tp} decode error is too large: {err}")
    return q, cache, block_table, cache_seqlens, ref


def graph_canary(q, cache, block_table, cache_seqlens, ref):
    d = q.shape[-1]
    scale = 1.0 / math.sqrt(d)
    graph_out = torch.empty_like(q)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        result = _C.dec(
            q, cache, cache, block_table, cache_seqlens,
            None, None, None, None, False, scale, -1, 0,
            kv_row=2 * d, v_off=d,
        )
        tensor = result[0] if isinstance(result, (tuple, list)) else result
        graph_out.copy_(tensor)
    graph.replay()
    torch.cuda.synchronize()
    err = float((graph_out.float() - ref).abs().max().item())
    print(f"TP8 CUDA graph max_abs_err={err:.6f}")
    if err > 0.05:
        raise RuntimeError(f"TP8 CUDA graph decode error is too large: {err}")


def main():
    if not torch.cuda.is_available():
        raise SystemExit("ERROR: a ROCm/HIP GPU is required")
    prop = torch.cuda.get_device_properties(0)
    arch = getattr(prop, "gcnArchName", "")
    print(f"GPU: {prop.name}")
    print(f"GCN: {arch}")
    if "gfx1030" not in arch:
        raise SystemExit(f"ERROR: this canary targets gfx1030, got {arch!r}")

    torch.manual_seed(7)
    matrix = [(1, 24, 4), (2, 12, 2), (4, 6, 1), (8, 3, 1)]
    tp8_state = None
    for tp, hq, hkv in matrix:
        run_prefill_case(tp, hq, hkv)
        state = run_case(tp, hq, hkv)
        if tp == 8:
            tp8_state = state
    graph_canary(*tp8_state)
    print("ALU_TP1_TP2_TP4_TP8_ATTENTION_PASS")


if __name__ == "__main__":
    main()
