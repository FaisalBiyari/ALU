"""Linux end-to-end benchmarks through ALU Attention's public Python API.

Each matrix cell runs in a separate process. Its PyTorch caching allocator is capped,
and both peak allocated and peak reserved bytes are reported. These are allocator
statistics, not total device residency or a driver-eviction monitor. Other processes
and non-PyTorch allocations can still exhaust device memory.

Run: python lab/bench_e2e.py [allocator_cap_GB] [--device 0]
Optional measured hardware ceilings enable utilization columns; no GPU model is assumed.
"""
import argparse
import itertools
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(HERE, "..", "package")))

VRAM_CAP_GB = 6.0


def allocator_budget(total_bytes, free_bytes, cap_gb, reserve_gb):
    """Bound PyTorch-managed allocations; do not infer physical residency."""
    if not math.isfinite(cap_gb) or cap_gb <= 0:
        raise ValueError("allocator_cap_GB must be finite and positive")
    if not math.isfinite(reserve_gb) or reserve_gb < 0:
        raise ValueError("reserve_GB must be finite and non-negative")
    if total_bytes <= 0 or not 0 <= free_bytes <= total_bytes:
        raise ValueError("invalid device memory counters")
    budget = min(int(cap_gb * 1e9), max(0, free_bytes - int(reserve_gb * 1e9)))
    if budget <= 0:
        raise RuntimeError("Not enough free device memory after the requested reserve")
    return budget, budget / total_bytes


# ---------------------------------------------------------------- VRAM estimate
def est_gb(c):
    """Rough estimate of a cell's VRAM requirement in GB. Intentionally conservative;
    it is only a prefilter, while the actual peak is printed after the run."""
    el = 2  # fp16/bf16
    t = c["type"]
    if t == "varlen":
        tokens = sum(c["lens"])
        return (4 * tokens * c["H"] * c["D"] * el + tokens * c["H"] * 4) / 1e9
    if t == "forward":
        B, H, S, D, Hkv = c["B"], c["H"], c["S"], c["D"], c["Hkv"]
        q = B * S * H * D * el
        kv = 2 * B * S * Hkv * D * el
        return (q * 2 + kv + B * H * S * 4) / 1e9        # q, out, k, v, lse
    if t == "backward":
        B, H, S, D = c["B"], c["H"], c["S"], c["D"]
        one = B * S * H * D * el
        return (one * 8 + B * H * S * 4 * 2) / 1e9       # q,k,v,+grads,out,dout,workspace
    if t == "decode":
        ctx, Hkv, D = c["ctx"], c["Hkv"], c["D"]
        return (2 * ctx * Hkv * D * el) / 1e9 * 1.3
    return 0.0


# ---------------------------------------------------------------- one cell
def run_case(c, *, device=0, cap_gb=VRAM_CAP_GB, reserve_gb=1.0):
    import torch
    import alu_attn
    from alu_attn import (flash_attn_func, flash_attn_varlen_func,
                            flash_attn_with_kvcache)
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("A Linux ROCm PyTorch environment with a visible AMD GPU is required")
    torch.cuda.set_device(device)
    dev = torch.device("cuda", device)
    free_bytes, total_bytes = torch.cuda.mem_get_info(dev)
    budget, fraction = allocator_budget(total_bytes, free_bytes, cap_gb, reserve_gb)
    torch.cuda.set_per_process_memory_fraction(fraction, dev)
    dt = torch.float16 if c["dt"] == "fp16" else torch.bfloat16
    g = torch.Generator(device=dev).manual_seed(0)
    torch.cuda.reset_peak_memory_stats()

    def timeit(fn, iters, warmup=2):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters * 1e3

    t = c["type"]
    out = {"ms": None, "flops": None, "bytes": None}

    if t == "forward":
        B, H, S, D, Hkv = c["B"], c["H"], c["S"], c["D"], c["Hkv"]
        q = torch.randn(B, S, H,   D, device=dev, dtype=dt, generator=g)
        k = torch.randn(B, S, Hkv, D, device=dev, dtype=dt, generator=g)
        v = torch.randn(B, S, Hkv, D, device=dev, dtype=dt, generator=g)
        win = (c["win"], 0) if c["win"] > 0 else (-1, -1)
        f = lambda: flash_attn_func(q, k, v, causal=c["causal"], window_size=win)
        out["ms"] = timeit(f, iters=3 if S >= 8192 else 5)
        fl = 4.0 * B * H * S * S * D
        out["flops"] = fl / 2 if (c["causal"] or c["win"] > 0) else fl

    elif t == "varlen":
        H, D, lens = c["H"], c["D"], c["lens"]
        tot = sum(lens)
        cu = torch.tensor([0] + list(itertools.accumulate(lens)), device=dev, dtype=torch.int32)
        q = torch.randn(tot, H, D, device=dev, dtype=dt, generator=g)
        k = torch.randn(tot, H, D, device=dev, dtype=dt, generator=g)
        v = torch.randn(tot, H, D, device=dev, dtype=dt, generator=g)
        mx = max(lens)
        f = lambda: flash_attn_varlen_func(q, k, v, cu, cu, mx, mx, causal=False)
        out["ms"] = timeit(f, iters=5)
        out["flops"] = sum(4.0 * H * L * L * D for L in lens)

    elif t == "backward":
        B, H, S, D = c["B"], c["H"], c["S"], c["D"]
        q = torch.randn(B, S, H, D, device=dev, dtype=dt, generator=g, requires_grad=True)
        k = torch.randn(B, S, H, D, device=dev, dtype=dt, generator=g, requires_grad=True)
        v = torch.randn(B, S, H, D, device=dev, dtype=dt, generator=g, requires_grad=True)
        go = torch.randn(B, S, H, D, device=dev, dtype=dt, generator=g)

        def f():
            o = flash_attn_func(q, k, v, causal=c["causal"])
            o.backward(go, retain_graph=True)
            q.grad = k.grad = v.grad = None
        out["ms"] = timeit(f, iters=3)
        fl = 4.0 * B * H * S * S * D
        out["flops"] = 2.5 * (fl / 2 if c["causal"] else fl)

    elif t == "decode":
        ctx, H, Hkv, D, page = c["ctx"], c["H"], c["Hkv"], c["D"], c["page"]
        nblk = (ctx + page - 1) // page
        q  = torch.randn(1, 1, H, D, device=dev, dtype=dt, generator=g)
        kc = torch.randn(nblk, page, Hkv, D, device=dev, dtype=dt, generator=g)
        vc = torch.randn(nblk, page, Hkv, D, device=dev, dtype=dt, generator=g)
        bt = torch.arange(nblk, device=dev, dtype=torch.int32).view(1, nblk)
        cs = torch.tensor([ctx], device=dev, dtype=torch.int32)
        f = lambda: flash_attn_with_kvcache(q, kc, vc, cache_seqlens=cs,
                                            block_table=bt, causal=False)
        out["ms"] = timeit(f, iters=10)
        out["bytes"] = 2 * Hkv * ctx * D * 2

    out["peak_gb"] = torch.cuda.max_memory_allocated(dev) / 1e9
    out["reserved_peak_gb"] = torch.cuda.max_memory_reserved(dev) / 1e9
    out["allocator_limit_gb"] = budget / 1e9
    out["device"] = torch.cuda.get_device_name(dev)
    out["device_index"] = device
    return out


# ---------------------------------------------------------------- matrix
def matrix():
    cs = []
    for dt in ("fp16", "bf16"):
        for B, H, S, D, Hkv, causal, win in [
            (1, 32,   512, 128, 32, False, -1),
            (1, 32,  2048, 128, 32, False, -1),
            (1, 32,  8192, 128, 32, False, -1),
            (1, 32, 16384, 128, 32, False, -1),
            (1, 32,  8192, 128, 32, True,  -1),
            (1, 32,  8192, 128,  8, False, -1),   # GQA4
            (1, 32,  8192, 128,  4, False, -1),   # GQA8
            (1, 32,  8192,  64, 32, False, -1),
            (1, 16,  8192, 256, 16, False, -1),
            (8, 32,  2048, 128, 32, False, -1),
            (1, 32,  8192, 128, 32, True, 512),   # sliding-window
        ]:
            cs.append(dict(type="forward", dt=dt, B=B, H=H, S=S, D=D, Hkv=Hkv,
                           causal=causal, win=win))
        for lens in ([512, 1024, 2048, 256], [4096, 2048, 1024, 1024]):
            cs.append(dict(type="varlen", dt=dt, H=32, D=128, lens=lens,
                           B=1, S=sum(lens), Hkv=32))
        for S, causal in ((2048, False), (4096, False), (4096, True)):
            cs.append(dict(type="backward", dt=dt, B=1, H=32, S=S, D=128, causal=causal))
        for ctx, Hkv in ((2048, 32), (8192, 8), (32768, 8), (131072, 8)):
            cs.append(dict(type="decode", dt=dt, ctx=ctx, H=32, Hkv=Hkv, D=128, page=32))
    return cs


def label(c):
    t = c["type"]
    if t == "forward":
        n = "forward" + ("-causal" if c["causal"] else "") + ("-window" if c["win"] > 0 else "")
        return n, f"B{c['B']} H{c['H']}/{c['Hkv']} S{c['S']} D{c['D']}"
    if t == "varlen":
        return "varlen", f"{len(c['lens'])} seqs, total {sum(c['lens'])}"
    if t == "backward":
        return "backward" + ("-causal" if c["causal"] else ""), f"H{c['H']} S{c['S']} D{c['D']}"
    return "decode", f"ctx{c['ctx']} H{c['H']}/{c['Hkv']}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("allocator_cap_gb", type=float, nargs="?", default=VRAM_CAP_GB)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--reserve-gb", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--peak-tflops", type=float)
    parser.add_argument("--bandwidth-gbs", type=float)
    parser.add_argument("--case", help=argparse.SUPPRESS)
    args = parser.parse_args()
    for label, value, minimum in (("allocator_cap_gb", args.allocator_cap_gb, 0),
                                  ("timeout", args.timeout, 0)):
        if not math.isfinite(value) or value <= minimum:
            parser.error(label + " must be finite and positive")
    if args.device < 0 or not math.isfinite(args.reserve_gb) or args.reserve_gb < 0:
        parser.error("device and reserve-gb must be non-negative")
    for label, value in (("peak-tflops", args.peak_tflops), ("bandwidth-gbs", args.bandwidth_gbs)):
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(label + " must be finite and positive")
    if args.case:
        print("RESULT " + json.dumps(run_case(json.loads(args.case), device=args.device,
                    cap_gb=args.allocator_cap_gb, reserve_gb=args.reserve_gb)))
        return 0

    print(f"Allocator cap per cell: {args.allocator_cap_gb:.1f} GB; device {args.device}")
    print("Memory columns are PyTorch peaks, not total VRAM residency or evictions.")
    print(f"  {'path':22s} {'shape':26s} {'dt':5s} {'time':>10s}  {'throughput':>16s} {'util.':>7s} {'allocated/reserved GB':>22s}")
    failures = 0
    for c in matrix():
        name, shape = label(c)
        need = est_gb(c)
        if need > args.allocator_cap_gb:
            print(f"  {name:22s} {shape:26s} {c['dt']:5s} SKIP: estimate {need:.1f} GB exceeds cap")
            continue
        command = [sys.executable, os.path.abspath(__file__), str(args.allocator_cap_gb),
                   "--device", str(args.device), "--reserve-gb", str(args.reserve_gb),
                   "--case", json.dumps(c)]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout)
        except subprocess.TimeoutExpired:
            print(f"  {name:22s} {shape:26s} {c['dt']:5s} ERROR: cell timed out")
            failures += 1
            continue
        lines = [line for line in result.stdout.splitlines() if line.startswith("RESULT ")]
        if result.returncode or not lines:
            error = (result.stderr.strip().splitlines() or ["no result"])[-1]
            print(f"  {name:22s} {shape:26s} {c['dt']:5s} ERROR: {error}")
            failures += 1
            continue
        o = json.loads(lines[-1][7:])
        if not math.isfinite(o["ms"]) or o["ms"] <= 0:
            print(f"  {name:22s} {shape:26s} ERROR: invalid measured duration")
            failures += 1
            continue
        if o.get("flops"):
            rate = o["flops"] / (o["ms"] * 1e-3) / 1e12
            units, ceiling = "TFLOP/s", args.peak_tflops
        else:
            rate = o["bytes"] / (o["ms"] * 1e-3) / 1e9
            units, ceiling = "GB/s", args.bandwidth_gbs
        utilization = f"{100 * rate / ceiling:.1f}%" if ceiling else "n/a"
        memory = f"{o['peak_gb']:.3f}/{o['reserved_peak_gb']:.3f}"
        print(f"  {name:22s} {shape:26s} {c['dt']:5s} {o['ms']:8.3f} ms  "
              f"{rate:8.2f} {units:7s} {utilization:>7s} {memory:>22s}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
