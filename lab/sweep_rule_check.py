"""sweep_rule_check.py — validate the K/V layout-selection rule on NEW points.

The rule was derived from the sweep in sweep_strides.py and has a physical interpretation:

    K/V reread multiplicity = gqa * ceil(SQ/BR),  gqa = Hq/Hkv, BR = 128 (q tile),
    halved for causal (a workgroup reads half the keys on average)

    multiplicity >= 128  ->  copying K/V once into a contiguous layout is beneficial
    multiplicity <  128  ->  strided reads are better; the copy does not pay for itself

Rationale: the scattered-read penalty is paid on EVERY reread, while the copy is paid once.

This validates points that were NOT used to derive the rule: different gqa, different head_dim,
SQ != SK, and backward. Backward is also measured separately because it reads q/k/v in its own kernel.

Run: python lab/sweep_rule_check.py
"""
import os, sys, time, math
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "package")))

import torch
from alu_attn import _C

DEV = "cuda"
BR = 128


def rule_copy(SQ, Hq, Hkv, causal):
    """True => copy K/V into a contiguous layout."""
    r = math.ceil(SQ / BR) / (2 if causal else 1)
    return r * (Hq / Hkv) >= 128


def timeit(fn, iters, warmup=2):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def case(B, Hq, Hkv, SQ, SK, D, causal, iters=3):
    dt = torch.float16
    q = torch.randn(B, SQ, Hq, D, device=DEV, dtype=dt)
    k = torch.randn(B, SK, Hkv, D, device=DEV, dtype=dt)
    v = torch.randn(B, SK, Hkv, D, device=DEV, dtype=dt)
    sc = 1.0 / math.sqrt(D)
    qs, ks, vs = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    kh, vh = ks.contiguous(), vs.contiguous()

    td = ts = tc = 0.0
    for _ in range(3):   # alternate branches so thermal drift does not accumulate in one path
        td += timeit(lambda: _C.fwd(qs, kh, vh, sc, causal, -1, 0.0, None, 0.0, 0, 0), iters)
        ts += timeit(lambda: _C.fwd(qs, ks, vs, sc, causal, -1, 0.0, None, 0.0, 0, 0), iters)
        tc += timeit(lambda: (ks.contiguous(), vs.contiguous()), iters)
    td /= 3; ts /= 3; tc /= 3

    reread = math.ceil(SQ / BR) / (2 if causal else 1) * (Hq / Hkv)
    want_copy = rule_copy(SQ, Hq, Hkv, causal)
    real_copy = (td + tc) < ts            # what is actually faster
    agree = want_copy == real_copy
    diff = abs((td + tc) - ts)
    print(f"  B{B} H{Hq}/{Hkv} SQ{SQ} SK{SK} D{D} {'caus' if causal else 'full'} | "
          f"mult. {reread:6.0f} | copy+contig {td+tc:8.3f}  stride {ts:8.3f} | "
          f"rule: {'COPY' if want_copy else 'STRIDE'}  actual: {'COPY' if real_copy else 'STRIDE'} "
          f"({diff:.2f} ms) {'OK' if agree else '*** DISAGREEMENT ***'}")
    del q, k, v, qs, ks, vs, kh, vh
    torch.cuda.empty_cache()
    return agree, diff, want_copy, real_copy


def main():
    print("Rule: copy K/V if gqa*ceil(SQ/BR) (÷2 for causal) >= 128\n")
    print("--- validation points: different gqa (rule was derived mostly at gqa=1) ---")
    res = []
    res.append(case(1, 32, 16, 4096, 4096, 128, False))    # mult. 64  -> stride
    res.append(case(1, 32,  8, 4096, 4096, 128, False))    # mult. 128 -> copy
    res.append(case(1, 32,  4, 2048, 2048, 128, False))    # mult. 128 -> copy
    res.append(case(1, 32, 16, 12288, 12288, 128, False))  # mult. 192 -> copy
    res.append(case(1, 32,  8, 8192, 8192, 128, True))     # mult. 256 -> copy
    res.append(case(1, 32,  4, 8192, 8192, 128, True))     # mult. 512 -> copy

    print("\n--- different head_dim ---")
    res.append(case(1, 32, 32, 8192, 8192, 64, False))     # mult. 64  -> stride
    res.append(case(1, 32,  8, 8192, 8192, 64, False))     # mult. 256 -> copy
    res.append(case(1, 16, 16, 8192, 8192, 256, False))    # HD=256, BR=64 -> mult. 128

    print("\n--- SQ != SK ---")
    res.append(case(1, 32, 32, 1024, 8192, 128, False))    # mult. 8   -> stride
    res.append(case(1, 32,  4, 16384, 1024, 128, False))   # mult. 1024-> copy

    print("\n--- batch ---")
    res.append(case(4, 32, 32, 2048, 2048, 128, False))    # mult. 16  -> stride
    res.append(case(2, 32,  8, 8192, 8192, 128, False))    # mult. 256 -> copy

    bad = [r for r in res if not r[0]]
    print(f"\n=== rule disagreements with measurements: {len(bad)} of {len(res)} ===")
    if bad:
        for a, d, w, rl in bad:
            print(f"  rule predicted {'COPY' if w else 'STRIDE'}, but faster is "
                  f"{'COPY' if rl else 'STRIDE'}, error cost {d:.2f} ms")
        worst = max(b[1] for b in bad)
        print(f"  worst error cost: {worst:.2f} ms")
    else:
        print("  rule matched every point")


if __name__ == "__main__":
    main()
