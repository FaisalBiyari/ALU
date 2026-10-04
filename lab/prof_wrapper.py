"""prof_wrapper.py — break down the cost of a public flash_attn_func call.

Question: the wrapper performs .transpose(1,2).contiguous() on q, k, and v — three full tensor
copies per call. The kernel itself supports arbitrary strides (only stride_d==1 is required).
Measure the cost of the copies versus the kernel itself with both layout types.

Run: python lab/prof_wrapper.py
"""
import os, sys, time, math
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "package")))

import torch
from alu_attn import _C

DEV = "cuda"


def timeit(fn, iters, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def run(B, H, S, D, causal, iters):
    dt = torch.float16
    q = torch.randn(B, S, H, D, device=DEV, dtype=dt)
    k = torch.randn(B, S, H, D, device=DEV, dtype=dt)
    v = torch.randn(B, S, H, D, device=DEV, dtype=dt)
    sc = 1.0 / math.sqrt(D)
    cf = 1 if causal else 0

    # 1) only the three copies, without the kernel
    def copies():
        return (q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous())
    t_cp = timeit(copies, iters)

    # 2) kernel on CONTIGUOUS [B,H,S,D] (current behavior: after copies)
    qh, kh, vh = copies()
    t_dense = timeit(lambda: _C.fwd(qh, kh, vh, sc, bool(cf), -1, 0.0, None, 0.0, 0, 0), iters)

    # 3) kernel directly on STRIDED transposed views (no copies)
    qs, ks, vs = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    t_strided = timeit(lambda: _C.fwd(qs, ks, vs, sc, bool(cf), -1, 0.0, None, 0.0, 0, 0), iters)

    # 4) mixed: Q strided (read once), K/V contiguous (read in the loop)
    t_mixed = timeit(lambda: _C.fwd(qs, kh, vh, sc, bool(cf), -1, 0.0, None, 0.0, 0, 0), iters)

    fl = 4.0 * B * H * S * S * D / (2 if causal else 1)
    name = f"B{B} H{H} S{S} D{D} {'causal' if causal else 'full  '}"
    print(f"  {name}")
    print(f"      q,k,v copies                   {t_cp:8.3f} ms")
    print(f"      kernel on contiguous               {t_dense:8.3f} ms   {fl/(t_dense*1e-3)/1e12:5.2f} TFLOP/s")
    print(f"      kernel on strides (no copies)  {t_strided:8.3f} ms   {fl/(t_strided*1e-3)/1e12:5.2f} TFLOP/s")
    print(f"      kernel: Q strided, K/V contiguous   {t_mixed:8.3f} ms   {fl/(t_mixed*1e-3)/1e12:5.2f} TFLOP/s")
    print(f"      TOTAL current (copies+contiguous)  {t_cp+t_dense:8.3f} ms   {fl/((t_cp+t_dense)*1e-3)/1e12:5.2f} TFLOP/s")
    print(f"      TOTAL without copies               {t_strided:8.3f} ms   "
          f"{'BETTER' if t_strided < t_cp+t_dense else 'WORSE'} by "
          f"{abs(t_strided-(t_cp+t_dense))/(t_cp+t_dense)*100:.1f}%")
    print()


def main():
    print("Public-call breakdown: wrapper copies versus kernel strides\n")
    for B, H, S, D, causal, it in [
        (1, 32, 2048, 128, False, 20),
        (1, 32, 4096, 128, True, 10),
        (1, 32, 8192, 128, True, 5),
        (1, 32, 8192, 128, False, 5),
        (1, 32, 16384, 128, False, 3),
        (8, 32, 2048, 128, False, 5),
        (1, 32, 8192, 64, False, 5),
    ]:
        run(B, H, S, D, causal, it)


if __name__ == "__main__":
    main()
