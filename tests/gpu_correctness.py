# SPDX-License-Identifier: GPL-3.0-only
"""Bounded native correctness cases against independent CPU references.

Executed individually by scripts/run_gpu_qualification.py. This is not a
unittest discovery module: CPU CI must never initialize ROCm for these cases.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_reference import attention, chunk_h, compare, cpu64, dequantize, gdn_step, pack_nibbles

SEED = 160034
CASES = ("dense", "backward", "varlen", "paged", "paged_graph", "bf16_policy",
         "gdn_decode", "gdn_prefill", "gemm", "w4a16", "norm_act")
# Tolerances are frozen here before execution; failures are not retried with
# looser tolerances. Reference accumulation is CPU FP64 unless noted.
ATTN = dict(atol=0.002, rtol=0.01)
LSE = dict(atol=0.004, rtol=0.001)
GRAD = dict(atol=0.003, rtol=0.02)
GDN_OUT = dict(atol=0.0005, rtol=0.01)
GDN_STATE = dict(atol=0.00005, rtol=0.003)
GEMM = dict(atol=0.003, rtol=0.01)
QUANT = dict(atol=0.015, rtol=0.01)


class Evidence:
    def __init__(self, path, case, device):
        self.path = path
        self.data = {"schema": 1, "case": case, "device": device,
                     "seed": SEED, "comparisons": [], "checks": [], "status": "running"}
        self.save()

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, allow_nan=False) + "\n")
        tmp.replace(self.path)

    def check(self, label, ok):
        self.data["checks"].append({"label": label, "passed": bool(ok)})
        self.save()
        if not ok:
            raise AssertionError(label)

    def tensor(self, label, actual, expected, *, dtype, atol, rtol):
        torch.cuda.synchronize()
        metrics = compare(actual, expected, dtype=dtype, atol=atol, rtol=rtol)
        self.data["comparisons"].append({"label": label, **metrics})
        self.save()
        if not metrics["passed"]:
            raise AssertionError(f"{label}: {metrics}")

    def lse(self, label, actual, expected):
        torch.cuda.synchronize()
        actual_cpu = cpu64(actual)
        self.check(label + "/shape", actual_cpu.shape == expected.shape)
        self.check(label + "/dtype", actual.dtype == torch.float32)
        masked = torch.isneginf(expected)
        self.check(label + "/negative_infinity_mask",
                   torch.equal(torch.isneginf(actual_cpu), masked))
        # Expected -inf is legal only at exactly the reference's masked rows.
        if (~masked).any():
            self.tensor(label + "/finite", actual[~masked.to(actual.device)], expected[~masked],
                        dtype=torch.float32, **LSE)

    def rejects(self, label, fn, text, exc=RuntimeError):
        try:
            fn()
        except exc as err:
            self.check(label, text.lower() in str(err).lower())
        else:
            self.check(label, False)


def rand(shape, dtype=torch.float16, magnitude=0.3):
    # Generate on CPU, round before copying to GPU; identical bits across GPUs.
    return (torch.randn(shape, dtype=torch.float32) * magnitude).to(dtype).cuda()


def idx(values):
    return torch.tensor(values, dtype=torch.int32, device="cuda")


def dense(e):
    from alu_attn import _C
    for d, sq, sk, causal, left, cap in (
        (32, 1, 17, False, -1, 0.),
        (64, 33, 65, False, -1, 0.),
        (128, 65, 129, True, -1, 0.),
        (128, 17, 7, True, -1, 0.),
        (256, 33, 129, True, 11, 0.7),
        (512, 3, 257, True, -1, 0.),
    ):
        q = rand((2, 4, sq, d))
        k, v = rand((2, 2, sk, d)), rand((2, 2, sk, d))
        tag = f"d{d}/q{sq}/k{sk}/causal{causal}/left{left}/cap{cap}"
        scale = d ** -0.5
        out, lse = _C.fwd(q, k, v, scale, causal, left, 0 if causal else -1,
                          cap, None, 0., SEED)
        ref, rlse = attention(cpu64(q), cpu64(k), cpu64(v), scale=scale,
                              causal=causal, window=(left, -1), softcap=cap)
        e.tensor(tag + "/out", out, ref, dtype=q.dtype, **ATTN)
        e.lse(tag + "/lse", lse, rlse)
    # Gemma-style full and sliding-window attention: explicit unit scale,
    # query tile boundaries, and GQA. No change to numerical tolerances.
    for d, sq, left in ((256, 31, 15), (256, 32, 31), (256, 33, 31),
                        (256, 65, -1), (512, 33, -1)):
        q, k, v = rand((1, 8, sq, d)), rand((1, 2, 97, d)), rand((1, 2, 97, d))
        tag = f"gemma-d{d}/q{sq}/left{left}/scale1"
        out, lse = _C.fwd(q, k, v, 1.0, True, left, 0, 0., None, 0., SEED)
        ref, rlse = attention(cpu64(q), cpu64(k), cpu64(v), scale=1.,
                              causal=True, window=(left, -1))
        e.tensor(tag + "/out", out, ref, dtype=q.dtype, **ATTN)
        e.lse(tag + "/lse", lse, rlse)
    q, k, v = (rand((1, 2, 17, 64), torch.float32) for _ in range(3))
    out, lse = _C.fwd(q, k, v, .125, False, -1, -1, 0., None, 0., SEED)
    ref, rlse = attention(cpu64(q), cpu64(k), cpu64(v), scale=.125)
    e.tensor("fp32/out", out, ref, dtype=q.dtype, atol=0.0001, rtol=0.001)
    e.lse("fp32/lse", lse, rlse)
    e.rejects("mixed dtype", lambda: _C.fwd(q, k.half(), v, .125, False, -1, -1,
                                          0., None, 0., SEED), "dtype")


def backward(e):
    from alu_attn import _C
    from alu_attn.flash_attn_interface import flash_attn_func
    flag = "ALU_EXPERIMENTAL_FP16_BATCH_BACKWARD"
    e.check("backward/shared-ABI", getattr(_C, "ATTENTION_BACKWARD_ABI", None) == 1)
    q = rand((2, 4, 17, 64))
    k, v = rand((2, 2, 31, 64)), rand((2, 2, 31, 64))
    dout = rand(q.shape)
    out, lse = _C.fwd(q, k, v, .125, False, -1, -1, 0., None, 0., SEED)
    with patch.dict(os.environ, {flag: "0", "ALU_FORCE": "1"}):
        e.rejects("fp16/b2/default refusal with force", lambda: _C.bwd(
            dout, q, k, v, out, lse, .125, False, -1, -1, 0., None, 0., SEED), "C16-F01")
        inputs = tuple(t.transpose(1, 2).detach().requires_grad_() for t in (q, k, v))
        e.rejects("fp16/b2/public autograd refusal", lambda: flash_attn_func(
            *inputs).backward(dout.transpose(1, 2)), "C16-F01")

    def run(batch, dtype, d, sq, sk, causal, *, heads=4, kvheads=2,
            strided=False, side_stream=False, zero=False, left=-1, cap=0.):
        # Preserve original numerical assertions. No sync between fwd/bwd.
        experimental = dtype == torch.float16 and batch > 1
        stream = torch.cuda.Stream() if side_stream else torch.cuda.current_stream()
        with patch.dict(os.environ, {flag: "1" if experimental else "0"}):
            with torch.cuda.stream(stream):
                def make(h, s):
                    if strided:
                        return rand((batch, s, h, d), dtype).transpose(1, 2)
                    return rand((batch, h, s, d), dtype)
                q, k, v = make(heads, sq), make(kvheads, sk), make(kvheads, sk)
                dout = torch.zeros_like(q) if zero else make(heads, sq)
                scale = d ** -0.5
                out_buf = torch.empty_like(q) if strided else None
                out, lse = _C.fwd(q, k, v, scale, causal, left, 0 if causal else -1,
                                  cap, None, 0., SEED, 0, out_buf)
                grads = _C.bwd(dout, q, k, v, out, lse, scale, causal, left,
                               0 if causal else -1, cap, None, 0., SEED)
            # Wait only after the entire sequence, before reading evidence.
            stream.synchronize()
        refs = tuple(cpu64(x).requires_grad_() for x in (q, k, v))
        expected, _ = attention(*refs, scale=scale, causal=causal,
                                window=(left, -1), softcap=cap)
        rg = torch.autograd.grad(expected, refs, cpu64(dout))
        tag = (f"{dtype}/b{batch}/d{d}/q{sq}/k{sk}/h{heads}-{kvheads}/causal{causal}"
               f"/strided{strided}/side{side_stream}/zero{zero}/left{left}/cap{cap}"
               f"/experimental{experimental}")
        for name, actual, ref in zip(("dq", "dk", "dv"), grads, rg, strict=True):
            e.tensor(tag + "/" + name, actual, ref, dtype=dtype, **GRAD)

    # Original failure reproduction and controls.
    run(2, torch.float16, 64, 17, 31, False)
    run(2, torch.float16, 128, 33, 47, True)
    run(2, torch.float32, 64, 17, 19, True)
    run(1, torch.float16, 64, 17, 31, False)
    run(1, torch.float32, 64, 17, 19, True)
    run(3, torch.float16, 64, 33, 47, True, heads=4, kvheads=4, strided=True)
    run(4, torch.float16, 128, 17, 31, False, strided=True, side_stream=True)
    run(2, torch.float16, 64, 17, 7, True, left=3, cap=.7)
    run(2, torch.float16, 64, 17, 31, False, zero=True)

    # Public autograd must honor the same safety gate and corrected ABI.
    with patch.dict(os.environ, {flag: "1"}):
        q, k, v = (rand((2, h, s, 64)).transpose(1, 2).detach().requires_grad_()
                   for h, s in ((4, 17), (2, 31), (2, 31)))
        dout = rand((2, 4, 17, 64)).transpose(1, 2)
        out = flash_attn_func(q, k, v)
        grads = torch.autograd.grad(out, (q, k, v), dout)
        refs = tuple(cpu64(x.transpose(1, 2)).requires_grad_() for x in (q, k, v))
        expected, _ = attention(*refs, scale=.125)
        rg = torch.autograd.grad(expected, refs, cpu64(dout.transpose(1, 2)))
        for name, actual, ref in zip(("dq", "dk", "dv"), grads, rg, strict=True):
            e.tensor("public/experimental/b2/" + name, actual.transpose(1, 2), ref,
                     dtype=torch.float16, **GRAD)


def varlen(e):
    from alu_attn import _C
    for d, left, scale, q_lengths, k_lengths in (
        (64, -1, 64**-.5, (3, 33, 7), (17, 65, 4)),
        (128, -1, 128**-.5, (3, 33, 7), (17, 65, 4)),
        (256, -1, 256**-.5, (3, 33, 7), (17, 65, 4)),
        (256, 31, 1., (31, 33, 65), (65, 97, 129)),
        (512, -1, 1., (31, 33, 65), (65, 97, 129)),
    ):
        q, k, v = (rand((sum(q_lengths), 4, d)),
                   rand((sum(k_lengths), 2, d)), rand((sum(k_lengths), 2, d)))
        qoff, koff = [0], [0]
        for qn, kn in zip(q_lengths, k_lengths):
            qoff.append(qoff[-1] + qn)
            koff.append(koff[-1] + kn)
        out = _C.fwd_varlen(q, k, v, idx(qoff), idx(koff), max(q_lengths),
                            max(k_lengths), scale, True, left, 0, 0., None, 0., SEED)
        refs = []
        for i in range(3):
            tensors = [cpu64(x).transpose(0, 1)[None] for x in
                       (q[qoff[i]:qoff[i+1]], k[koff[i]:koff[i+1]], v[koff[i]:koff[i+1]])]
            ref, _ = attention(*tensors, scale=scale, causal=True, window=(left, -1))
            refs.append(ref[0].transpose(0, 1))
        e.tensor(f"d{d}/ragged/left{left}/scale{scale}", out, torch.cat(refs), dtype=q.dtype, **ATTN)


def paged_reference(q, k, v, tables, lengths, offsets, window, *, scale=None):
    result = torch.zeros_like(cpu64(q))
    lse = torch.full(q.shape[:-1], -torch.inf, dtype=torch.float64)
    for row, length in enumerate(lengths):
        start, stop = offsets[row:row+2]
        if stop == start:
            continue
        block = torch.tensor(tables[row], dtype=torch.long)
        kh = cpu64(k)[block].flatten(0, 1)[:length].transpose(0, 1)[None]
        vh = cpu64(v)[block].flatten(0, 1)[:length].transpose(0, 1)[None]
        qh = cpu64(q[start:stop]).transpose(0, 1)[None]
        o, l = attention(qh, kh, vh, scale=q.shape[-1] ** -0.5 if scale is None else scale,
                         causal=True, window=window)
        result[start:stop] = o[0].transpose(0, 1)
        lse[start:stop] = l[0].transpose(0, 1)
    return result, lse


def paged(e):
    from alu_attn.paged import paged_attention
    for d, page, length, splits, head_major in (
        (64, 16, 31, 1, False), (128, 32, 65, 4, True),
        (256, 128, 257, 4, False), (512, 16, 33, 1, True),
        (128, 128, 8193, 8, False), (128, 256, 32769, 16, True),
    ):
        blocks = math.ceil(length / page)
        tables = [list(range(blocks-1, -1, -1)), list(range(blocks, 2*blocks))]
        k, v = rand((2*blocks, page, 2, d)), rand((2*blocks, page, 2, d))
        if head_major:
            k, v = (x.transpose(1, 2).contiguous().transpose(1, 2) for x in (k, v))
        q = rand((6, 4, d))
        lengths, offsets = [length, max(3, length-2)], [0, 1, 4]
        window = (127, -1) if length > 10000 else (-1, -1)
        out, lse = paged_attention(q, k, v, idx(tables), idx(lengths), idx(offsets),
                                   window_size=window, num_splits=splits, return_lse=True)
        ref, rlse = paged_reference(q, k, v, tables, lengths, offsets, window)
        tag = f"d{d}/page{page}/context{length}/splits{splits}/head_major{head_major}"
        e.tensor(tag + "/out", out, ref, dtype=q.dtype, **ATTN)
        e.lse(tag + "/lse", lse, rlse)


    # Mixed-length Gemma-style requests with a shared prefix block.
    # Reading a shared cache must never mutate either physical K/V tensor.
    for d, window in ((256, (31, -1)), (512, (-1, -1))):
        k, v = rand((5, 32, 2, d)), rand((5, 32, 2, d))
        q = rand((5, 8, d))
        tables, lengths, offsets = [[0, 2, 4], [0, 1, 3]], [65, 63], [0, 2, 5]
        rk, rv = k.cpu().clone(), v.cpu().clone()
        out, lse = paged_attention(q, k, v, idx(tables), idx(lengths), idx(offsets),
                                   window_size=window, num_splits=4, return_lse=True, softmax_scale=1.0)
        ref, rlse = paged_reference(q, rk, rv, tables, lengths, offsets, window, scale=1.0)
        tag = f"gemma-d{d}/shared-prefix"
        e.tensor(tag + "/out", out, ref, dtype=q.dtype, **ATTN)
        e.lse(tag + "/lse", lse, rlse)
        e.tensor(tag + "/unchanged_k", k, rk, dtype=k.dtype, atol=0., rtol=0.)
        e.tensor(tag + "/unchanged_v", v, rv, dtype=v.dtype, atol=0., rtol=0.)

    # Append across page boundaries using nonsequential physical blocks.
    # The caller owns logical sequence lengths; the primitive must not change them.
    page, d = 16, 64
    tables, offsets, lengths = [[2, 0, 4], [3, 1, 5]], [0, 2, 3], [15, 31]
    k, v = rand((6, page, 2, d)), rand((6, page, 2, d))
    q, nk, nv = rand((3, 4, d)), rand((3, 2, d)), rand((3, 2, d))
    rk, rv = k.cpu().clone(), v.cpu().clone()
    final_lengths = []
    for row, old in enumerate(lengths):
        start, stop = offsets[row:row+2]
        for j in range(start, stop):
            logical = old + j - start
            block = tables[row][logical // page]
            rk[block, logical % page].copy_(nk[j].cpu())
            rv[block, logical % page].copy_(nv[j].cpu())
        final_lengths.append(old + stop - start)
    lens = idx(lengths)
    actual, lse = paged_attention(q, k, v, idx(tables), lens, idx(offsets),
                                  new_k=nk, new_v=nv, num_splits=2, return_lse=True)
    ref, rlse = paged_reference(q, rk, rv, tables, final_lengths, offsets, (-1, -1))
    e.tensor("append/output", actual, ref, dtype=q.dtype, **ATTN)
    e.lse("append/lse", lse, rlse)
    e.tensor("append/whole_k_cache", k, rk, dtype=k.dtype, atol=0., rtol=0.)
    e.tensor("append/whole_v_cache", v, rv, dtype=v.dtype, atol=0., rtol=0.)
    e.tensor("append/unchanged_lengths", lens, torch.tensor(lengths),
             dtype=torch.int32, atol=0., rtol=0.)

def paged_graph(e):
    from alu_attn.paged import paged_attention, create_decode_workspace
    q, k, v = rand((3, 4, 128)), rand((4, 32, 2, 128)), rand((4, 32, 2, 128))
    tables, offsets = [[2, 0], [3, 1]], [0, 1, 3]
    table, lens, loc = idx(tables), idx([63, 61]), idx(offsets)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        work = create_decode_workspace(q, k, table, num_splits=2, return_lse=True,
                                       serialized_graph=True)
        paged_attention(q, k, v, table, lens, loc, workspace=work, return_lse=True)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out, lse = paged_attention(q, k, v, table, lens, loc, workspace=work, return_lse=True)
    for i, lengths in enumerate(([63, 61], [15, 29], [64, 48])):
        with torch.cuda.stream(stream):
            lens.copy_(idx(lengths))
            q.copy_(rand(q.shape))
            graph.replay()
        stream.synchronize()
        ref, rlse = paged_reference(q, k, v, tables, lengths, offsets, (-1, -1))
        e.tensor(f"replay{i}/out", out, ref, dtype=q.dtype, **ATTN)
        e.lse(f"replay{i}/lse", lse, rlse)
    del graph


def bf16_policy(e):
    from alu_attn import _C
    from alu_attn.flash_attn_interface import flash_attn_func, flash_attn_with_kvcache
    from alu_attn.paged import paged_attention, create_decode_workspace
    q, k, v = (rand((1, 2, 17, 64), torch.bfloat16) for _ in range(3))
    for t in (q,k,v):
        t.masked_fill_(t.abs() < 2.**-14, 0.)
    e.check("BF16/native-policy-ABI", getattr(_C, "ATTENTION_BF16_POLICY_ABI", None) == 1)
    def dense(q=q, k=k, v=v, dropout=0.):
        return _C.fwd(q,k,v,.125,False,-1,-1,0.,None,dropout,SEED)
    q[0,0,0,0] = 2.**80
    with patch.dict(os.environ, {"ALU_ALLOW_BF16_FP16_ATTENTION": "0", "ALU_FORCE": "1"}):
        e.rejects("native BF16 default rejection", dense, "explicitly opt in")
        e.rejects("public BF16 default rejection", lambda: flash_attn_func(
                  q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)),
                  "explicitly set", ValueError)
    q[0,0,0,0] = .25
    # Explicit opt-in never waives finite normal-range checks, even with force.
    with patch.dict(os.environ, {"ALU_ALLOW_BF16_FP16_ATTENTION": "1", "ALU_FORCE": "1"}):
        out, lse = dense()
        ref, rlse = attention(cpu64(q), cpu64(k), cpu64(v), scale=.125)
        e.tensor("bounded opt-in", out, ref, dtype=q.dtype, atol=.004, rtol=.02)
        e.lse("bounded opt-in/lse", lse, rlse)
        # Zero and the smallest FP16 normal are admissible; the largest BF16
        # within the FP16 range is tested in an unweighted single-token row.
        for value in (0., 2.**-14, 65280.):
            sq = torch.zeros((1,1,1,64),device=q.device,dtype=q.dtype)
            sv = torch.full_like(sq,value)
            so,_ = dense(sq,sq,sv)
            e.tensor(f"BF16/boundary/{value}",so,cpu64(sv),dtype=q.dtype,atol=0.,rtol=0.)
        for value in (2.**80, 65536., 2.**-15, 2.**-80, float("nan"), float("inf"), -float("inf")):
            for name, pos in (("q",0),("k",1),("v",2)):
                args=[q.clone(),k.clone(),v.clone()]
                args[pos][0,0,0,0]=value
                e.rejects(f"BF16/{name}/reject/{value}", lambda: dense(*args), "finite FP16 normal range")
        # Write the smallest BF16 subnormal as raw bits, so conversion
        # cannot flush it to zero before the native range check sees it.
        for bits in (1, -32767):
            bad=q.clone()
            bad.view(torch.int16)[0,0,0,0]=bits
            e.rejects(f"BF16/raw-subnormal/{bits}",lambda: dense(bad,k,v),"finite FP16 normal range")
        e.rejects("BF16/dropout",lambda: dense(dropout=.1),"does not support dropout")
        # Varlen uses the identical native range boundary. Exercise one
        # independent bounded reference and one extreme value refusal.
        qv,kv,vv=(t[0].transpose(0,1).contiguous() for t in (q,k,v))
        offsets=idx([0,17])
        def var(a,b,c):
            return _C.fwd_varlen(a,b,c,offsets,offsets,17,17,.125,False,-1,-1,0.,None,0.,SEED)
        actual=var(qv,kv,vv)
        e.tensor("BF16/varlen/bounded",actual,ref[0].transpose(0,1),dtype=q.dtype,atol=.004,rtol=.02)
        bad=kv.clone(); bad[0,0,0]=2.**80
        e.rejects("BF16/varlen/range",lambda: var(qv,bad,vv),"finite FP16 normal range")
        e.rejects("BF16/native backward",lambda: _C.bwd(q,q,k,v,out,lse,.125,False,-1,-1,0.,None,0.,SEED),
                  "BF16 backward is not qualified")
        e.rejects("BF16/public training",lambda: flash_attn_func(
            q.transpose(1,2).detach().requires_grad_(),k.transpose(1,2),v.transpose(1,2)),
            "BF16 backward is not qualified",ValueError)
        packed=rand((1,2,64),torch.bfloat16)
        cache_k,cache_v=(rand((1,16,2,64),torch.bfloat16) for _ in range(2))
        original_k,original_v=cache_k.clone(),cache_v.clone()
        table,lens,loc=idx([[0]]),idx([1]),idx([0,1])
        e.rejects("BF16/paged",lambda: paged_attention(packed,cache_k,cache_v,table,lens,loc,
                  new_k=packed,new_v=packed),"BF16 paged/cache decode is not qualified",ValueError)
        e.rejects("BF16/workspace",lambda: create_decode_workspace(packed,cache_k,table),
                  "BF16 paged/cache decode is not qualified",ValueError)
        e.rejects("BF16/public kvcache",lambda: flash_attn_with_kvcache(
                  packed.unsqueeze(0),cache_k,cache_v),"BF16 paged/cache decode is not qualified",ValueError)
        e.rejects("BF16/native append",lambda: _C.dec(
                  packed,cache_k,cache_v,table,lens,packed,packed,None,None,True,.125,-1,1,
                  None,False,0.,None,0,None,query_start_loc=loc),
                  "BF16 paged/cache decode is not qualified")
        e.tensor("BF16/rejected append K unchanged",cache_k,original_k,dtype=q.dtype,atol=0.,rtol=0.)
        e.tensor("BF16/rejected append V unchanged",cache_v,original_v,dtype=q.dtype,atol=0.,rtol=0.)
        # Capture the error boundary without enqueuing a range scan or ALU
        # kernel. No new device sync is introduced into qualified FP16 paths.
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        dummy=torch.empty((1,),device=q.device,dtype=torch.float16)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                dummy.fill_(1)  # nonempty capture; not an ALU BF16 launch
                try:
                    dense()
                except RuntimeError as exc:
                    rejected="requires eager execution" in str(exc)
                else:
                    rejected=False
        e.check("BF16/capture refused",rejected)


def gdn_decode(e):
    from alu_attn import _C
    for name in ("gdn_dec", "gdn_dec_v4"):
        fn = getattr(_C, name)
        for ad, dd in ((torch.float16, torch.float16), (torch.float32, torch.float32),
                       (torch.float32, torch.float16), (torch.float16, torch.float32)):
            state = rand((5, 4, 128, 128), torch.float32, .03)
            original = state.clone()
            reference = cpu64(state)
            alog = rand((4,), ad, .3)
            bias = rand((4,), dd, .3)
            slots = idx([1, 0, 3, -1])
            for step in range(8):
                mixed = rand((4, 2*2*128+4*128))
                a, b = rand((4, 4)), rand((4, 4))
                out = torch.full((4, 1, 4, 128), float("nan"), device="cuda", dtype=torch.float16)
                ro, reference = gdn_step(mixed, a, b, alog, bias, reference,
                                         slots.cpu(), 128**-.5)
                fn(mixed, a, b, alog, bias, state, slots, out, 128**-.5)
                tag = f"{name}/{ad}/{dd}/step{step}"
                e.tensor(tag + "/output", out, ro, dtype=torch.float16, **GDN_OUT)
                e.tensor(tag + "/state", state, reference, dtype=torch.float32, **GDN_STATE)
            e.tensor(f"{name}/{ad}/{dd}/untouched", state[[0, 2, 4]], original[[0, 2, 4]],
                     dtype=torch.float32, atol=0., rtol=0.)


    # C16.4: compare recurrent state evolution under changing batch order
    # and slot reuse. Every sequence also runs independently (batch=1).
    # This tests native recurrence, not the entire Qwen model/cache scheduler.
    for name in ("gdn_dec", "gdn_dec_v4"):
        fn = getattr(_C, name)
        batched = rand((5, 4, 128, 128), torch.float32, .03)
        initial = batched.clone()
        singles = batched.clone()
        reference = cpu64(batched)
        alog, bias = rand((4,), torch.float32, .3), rand((4,), torch.float32, .3)
        for step in range(32):
            # Alternate order and replace one slot's state with a fresh
            # sequence midway; the untouched slot must stay bit-exact.
            order = [1, 3] if step % 2 == 0 else [3, 1]
            if step == 16:
                fresh = rand((4, 128, 128), torch.float32, .03)
                batched[3].copy_(fresh)
                singles[3].copy_(fresh)
                reference[3].copy_(cpu64(fresh))
            mixed, a, b = rand((2, 2*2*128+4*128)), rand((2, 4)), rand((2, 4))
            out = torch.full((2, 1, 4, 128), float("nan"), device="cuda", dtype=torch.float16)
            one = torch.full_like(out, float("nan"))
            slots = idx(order)
            ro, reference = gdn_step(mixed, a, b, alog, bias, reference,
                                     slots.cpu(), 128**-.5)
            fn(mixed, a, b, alog, bias, batched, slots, out, 128**-.5)
            for row, slot in enumerate(order):
                fn(mixed[row:row+1], a[row:row+1], b[row:row+1], alog, bias,
                   singles, idx([slot]), one[row:row+1], 128**-.5)
            tag = f"{name}/recurrence32/step{step}"
            e.tensor(tag + "/output", out, ro, dtype=torch.float16, **GDN_OUT)
            e.tensor(tag + "/state", batched, reference, dtype=torch.float32, **GDN_STATE)
            e.tensor(tag + "/singleton-output", out, one, dtype=torch.float16, **GDN_OUT)
            e.tensor(tag + "/singleton-state", batched, singles, dtype=torch.float32, **GDN_STATE)
        e.tensor(name + "/recurrence32/untouched", batched[[0, 2, 4]], initial[[0, 2, 4]],
                 dtype=torch.float32, atol=0., rtol=0.)


def gdn_prefill(e):
    from alu_attn import _C, gdn_fwd_h_ext
    for t in (1, 63, 64, 65, 129):
        k = rand((1, t, 2, 128), magnitude=.1)
        w, u = rand((1, t, 4, 128), magnitude=.1), rand((1, t, 4, 128), magnitude=.1)
        local = torch.arange(t, dtype=torch.float32).remainder(64) + 1.
        g = (-local[None, :, None] * torch.tensor([.001, .002, .003, .004])[None,None,:]).cuda()
        h0 = rand((1, 4, 128, 128), torch.float32, .02)
        rh, rv, rs = chunk_h(k, w, u, g, h0)
        for name in ("core", "standalone"):
            h = torch.empty((1, (t+63)//64, 4, 128, 128), device="cuda", dtype=torch.float16)
            vn, ht = torch.empty_like(u), torch.empty_like(h0)
            if name == "core":
                _C.gdn_prefill(k, w, u, g, h0, h, vn, ht)
            else:
                gdn_fwd_h_ext.gdn_fwd_h(k[0], w[0], u[0], g[0], h0[0], h[0], vn[0], ht[0])
            e.tensor(f"{name}/t{t}/chunks", h, rh, dtype=h.dtype, atol=.001, rtol=.01)
            e.tensor(f"{name}/t{t}/values", vn, rv, dtype=vn.dtype, atol=.001, rtol=.01)
            e.tensor(f"{name}/t{t}/state", ht, rs, dtype=ht.dtype, atol=.001, rtol=.01)


def gemm(e):
    from alu_attn import skinny, smallm_ext, midsm_ext
    for n, k in ((11, 256), (33, 512), (256, 1024)):
        w, x = rand((n, k), magnitude=.1), rand((k,), magnitude=.1)
        ref = cpu64(w) @ cpu64(x)
        for p in (1, 2, 4):
            for name, dtype in (("skinny_mm", torch.float32), ("skinny_mm16", torch.float16)):
                actual = getattr(skinny, name)(w, x, p)
                e.tensor(f"{name}/n{n}/k{k}/p{p}", actual, ref, dtype=dtype, **GEMM)
        for m in (2, 3, 12, 13, 17, 24):
            x = rand((m, k), magnitude=.1)
            ref = cpu64(x) @ cpu64(w).T
            fn = smallm_ext.smallm_mm if m <= 12 else midsm_ext.midsm_mm
            for p in (1, 2, 4):
                actual = fn(w, x, m, n, k, p)
                e.tensor(f"m{m}/n{n}/k{k}/p{p}", actual, ref, dtype=torch.float16, **GEMM)


    from alu_attn.w4a16 import alu_w4a16_ext as ext
    for n, k in ((11, 256), (48, 1024), (129, 512)):
        x, w = rand((1,k), magnitude=.1), rand((n,k), magnitude=.1)
        for split in (1, 2, 4):
            with patch.dict(os.environ, {"ALU_GEMV_KSPLIT": str(split)}):
                e.tensor(f"gemv/n{n}/k{k}/split{split}", ext.gemv(x,w),
                         cpu64(x) @ cpu64(w).T, dtype=x.dtype, **GEMM)
    for m in (1, 3, 17):
        x, w, bias = rand((m,1024), magnitude=.1), rand((48,1024), magnitude=.1), rand((48,))
        for split in (1, 4):
            with patch.dict(os.environ, {"ALU_BA_KSPLIT": str(split)}):
                e.tensor(f"ba/m{m}/split{split}", ext.ba_any(x,w,bias),
                         cpu64(x) @ cpu64(w).T + cpu64(bias), dtype=x.dtype, **GEMM)
    x, w, bias = rand((3,256), torch.bfloat16, .1), rand((48,256), torch.bfloat16, .1), rand((48,), torch.bfloat16)
    e.tensor("ba/BF16-stock-equivalent", ext.ba_any(x,w,bias),
             cpu64(x) @ cpu64(w).T + cpu64(bias), dtype=x.dtype, atol=.005, rtol=.015)

def w4a16(e):
    from alu_attn.w4a16 import alu_w4a16_ext as ext
    k = n = 1024
    # Exercise every nibble, including raw zero 0 and legacy zero 15->16.
    i, j = torch.arange(k)[:, None], torch.arange(n)[None, :]
    codes = (i * 3 + j * 5 + i//8) % 16
    zeros = (torch.arange(k//32)[:, None] + j) % 16
    scales = ((torch.arange(k//32)[:, None] + j) % 4 + 1).half() / 32
    qw = ext.shuffle(pack_nibbles(codes, 0).cuda())
    qz, sc = pack_nibbles(zeros, 1).cuda(), scales.cuda()
    for offset in (0, 1):
        ref_w = dequantize(codes, zeros, scales, offset)
        for m, split, fp16_prefill in ((1, 128, 0), (3, 256, 0), (32, 512, 0),
                                     (33, 1, 0), (65, 2, 0), (512, 1, 1)):
            x = rand((m, k), magnitude=.05)
            env = {"ALU_W4A16_DEC_THREADS": "256", "ALU_W4A16_PREF_THREADS": "256",
                   "ALU_W4A16_PREF_FP16": str(fp16_prefill)}
            env["ALU_W4A16_DEC_SPLIT" if m <= 32 else "ALU_W4A16_PREF_SPLIT"] = str(split)
            with patch.dict(os.environ, env):
                actual = ext.gemm(x, qw, qz, sc, offset)
                e.tensor(f"offset{offset}/m{m}/split{split}/pref16{fp16_prefill}",
                         actual, cpu64(x) @ ref_w, dtype=x.dtype, **QUANT)
    z = torch.full_like(zeros, 8)
    x = rand((1, k), magnitude=.05)
    with patch.dict(os.environ, {"ALU_W4A16_DEC_THREADS": "256", "ALU_W4A16_DEC_SPLIT": "256"}):
        for offset in (0, 1):
            stored = z - offset
            out = ext.gemm(x, qw, pack_nibbles(stored, 1).cuda(), sc, offset)
            e.tensor(f"symmetric/offset{offset}", out,
                     cpu64(x) @ dequantize(codes, stored, scales, offset),
                     dtype=x.dtype, **QUANT)


    # Two separately allocated graph pools, with independent fixed-address inputs.
    # A graph must never observe the other graph's output or split-K workspace.
    with patch.dict(os.environ, {"ALU_W4A16_DEC_THREADS": "256", "ALU_W4A16_DEC_SPLIT": "256"}):
        inputs = [rand((3,k), magnitude=.05), rand((3,k), magnitude=.05)]
        refs = dequantize(codes, zeros, scales, 0)
        streams, graphs, outputs = [], [], []
        for x in inputs:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                ext.gemm(x, qw, qz, sc, 0)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = ext.gemm(x, qw, qz, sc, 0)
            streams.append(stream)
            graphs.append(graph)
            outputs.append(out)
        e.check("independent graph outputs", outputs[0].data_ptr() != outputs[1].data_ptr())
        for iteration in range(3):
            for stream, graph, x in zip(streams, graphs, inputs, strict=True):
                with torch.cuda.stream(stream):
                    x.copy_(rand(x.shape, magnitude=.05))
                    graph.replay()
            torch.cuda.synchronize()
            for i, (x, out) in enumerate(zip(inputs, outputs, strict=True)):
                e.tensor(f"graph{i}/replay{iteration}", out, cpu64(x) @ refs,
                         dtype=x.dtype, **QUANT)
        graphs.clear()

def norm_act(e):
    from alu_attn import fusednorm_ext, siluact_ext
    for m, h in ((1, 128), (3, 1024), (17, 5120)):
        x, res, weight = rand((m,h)), rand((m,h)), rand((h,), magnitude=.1)
        for eps in (1e-6, .01):
            actual = fusednorm_ext.rmsnorm(x, weight, eps)
            ref = cpu64(x)
            ref = ref * torch.rsqrt(ref.square().mean(-1, keepdim=True)+eps) * (cpu64(weight)+1)
            e.tensor(f"norm/m{m}/h{h}/eps{eps}", actual, ref, dtype=x.dtype, **ATTN)
            actual, residual = fusednorm_ext.fused_add_rmsnorm(x, res, weight, eps)
            s = cpu64(x) + cpu64(res)
            ref = s * torch.rsqrt(s.square().mean(-1, keepdim=True)+eps) * (cpu64(weight)+1)
            e.tensor(f"fused/m{m}/h{h}/eps{eps}", actual, ref, dtype=x.dtype, **ATTN)
            e.tensor(f"residual/m{m}/h{h}/eps{eps}", residual, s.half(),
                     dtype=x.dtype, atol=0., rtol=0.)
        inp = rand((m, 2*h))
        out = torch.empty((m,h), dtype=inp.dtype, device="cuda")
        siluact_ext.silu_and_mul(inp, out)
        a,b = cpu64(inp).chunk(2, dim=-1)
        e.tensor(f"act/m{m}/h{h}", out, torch.nn.functional.silu(a)*b,
                 dtype=inp.dtype, **ATTN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if os.getenv("ALU_C16_WORKER") != "1" or not sys.flags.isolated or sys.flags.optimize:
        raise RuntimeError("use the isolated qualification runner")
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("ROCm required")
    torch.cuda.set_device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    e = Evidence(args.report, args.case, args.device)
    try:
        globals()[args.case](e)
        torch.cuda.synchronize()
        if not e.data["checks"] and not e.data["comparisons"]:
            raise RuntimeError("no evidence produced")
        e.data["status"] = "passed"
    except BaseException as exc:
        e.data["status"] = "failed"
        e.data["error"] = type(exc).__name__ + ": " + str(exc)
        raise
    finally:
        e.save()


if __name__ == "__main__":
    main()
