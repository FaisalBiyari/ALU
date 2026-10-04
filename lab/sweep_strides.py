"""sweep_strides.py — identify where strided K/V reads cost more than a prior contiguous copy.

The wrapper currently copies q,k,v into contiguous [B,H,S,D]. Copies cost 9–30% of call time,
but on long sequences the strided kernel loses more than the copies save. We need to understand
WHAT controls this, not fit a threshold to two points.

Two hypotheses:
  A) K+V volume (does not fit in 128 MB Infinity Cache -> scattered reads hit DRAM);
  B) K/V reread multiplicity = number of q tiles = ceil(SQ/BR) (halved for causal):
     the penalty is paid on EVERY pass, while the copy is paid once.

Measure only the kernel (without the wrapper), contiguous versus strided, separating volume and multiplicity.

Run: python lab/sweep_strides.py
"""
import os, sys, time, math
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "package")))

import torch
from alu_attn import _C

DEV = "cuda"
BR = 128          # kernel q tile for HD<=128
IC_MB = 128.0     # Infinity Cache on RX 6800 XT


def timeit(fn, iters, warmup=2):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def one(B, H, S, D, causal, Hkv=None, iters=3):
    Hkv = Hkv or H
    dt = torch.float16
    q = torch.randn(B, S, H, D, device=DEV, dtype=dt)
    k = torch.randn(B, S, Hkv, D, device=DEV, dtype=dt)
    v = torch.randn(B, S, Hkv, D, device=DEV, dtype=dt)
    sc = 1.0 / math.sqrt(D)

    qs, ks, vs = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    qh = qs.contiguous(); kh = ks.contiguous(); vh = vs.contiguous()

    f_dense = lambda: _C.fwd(qh, kh, vh, sc, causal, -1, 0.0, None, 0.0, 0, 0)
    f_strid = lambda: _C.fwd(qs, ks, vs, sc, causal, -1, 0.0, None, 0.0, 0, 0)
    # copy only K/V (treat Q as free because it is read once)
    f_copykv = lambda: (ks.contiguous(), vs.contiguous())

    # alternate so thermal drift does not accumulate in one branch
    td = ts = tc = 0.0
    for _ in range(3):
        td += timeit(f_dense, iters)
        ts += timeit(f_strid, iters)
        tc += timeit(f_copykv, iters)
    td /= 3; ts /= 3; tc /= 3

    kv_mb = 2 * B * S * Hkv * D * 2 / 2**20
    reread = math.ceil(S / BR) / (2 if causal else 1)
    pen = (ts - td) / td * 100
    win = (td + tc) - ts       # >0 => strides are better (copy costs more than the penalty)
    print(f"  B{B} H{H}/{Hkv} S{S:<6d} D{D} {'caus' if causal else 'full'} | "
          f"K+V {kv_mb:7.1f} MB | rereads {reread:6.1f} | "
          f"contig {td:8.3f}  stride {ts:8.3f}  penalty {pen:+6.1f}% | "
          f"K/V copy {tc:7.3f} | result {'STRIDE' if win > 0 else 'COPY  '} {win:+8.3f} ms")
    del q, k, v, qs, ks, vs, qh, kh, vh
    torch.cuda.empty_cache()
    return dict(B=B, H=H, S=S, D=D, causal=causal, kv_mb=kv_mb, reread=reread,
                dense=td, strided=ts, copy=tc, pen=pen, win=win)


def main():
    print(f"Infinity Cache {IC_MB:.0f} MB, q tile BR={BR}\n")
    rows = []
    print("--- vary S at H=32 (BOTH volume and reread multiplicity increase) ---")
    for S in (2048, 4096, 8192, 12288, 16384):
        rows.append(one(1, 32, S, 128, False, iters=3 if S >= 8192 else 8))

    print("\n--- hold multiplicity fixed (S=8192), vary K+V volume via number of KV heads ---")
    for Hkv in (4, 8, 16, 32):
        rows.append(one(1, 32, 8192, 128, False, Hkv=Hkv, iters=3))

    print("\n--- hold volume fixed (K+V ~268 MB), vary multiplicity via B and S ---")
    rows.append(one(8, 32, 2048, 128, False, iters=4))    # rereads 16
    rows.append(one(4, 32, 4096, 128, False, iters=3))    # rereads 32
    rows.append(one(2, 32, 8192, 128, False, iters=3))    # rereads 64
    rows.append(one(1, 32, 16384, 128, False, iters=3))   # rereads 128

    print("\n--- causal (half the multiplicity at the same volume) ---")
    for S in (4096, 8192, 16384):
        rows.append(one(1, 32, S, 128, True, iters=3 if S >= 8192 else 6))

    print("\n=== where strides lose ===")
    bad = [r for r in rows if r["win"] <= 0]
    if not bad:
        print("  nowhere")
    for r in bad:
        print(f"  B{r['B']} H{r['H']} S{r['S']} {'caus' if r['causal'] else 'full'}: "
              f"K+V {r['kv_mb']:.0f} MB, rereads {r['reread']:.0f}, penalty {r['pen']:+.1f}%, "
              f"result {r['win']:+.2f} ms")
    print("\n=== stride penalty versus reread multiplicity ===")
    for r in sorted(rows, key=lambda x: x["reread"]):
        print(f"  rereads {r['reread']:6.1f}  K+V {r['kv_mb']:7.1f} MB  penalty {r['pen']:+6.1f}%")


if __name__ == "__main__":
    main()
