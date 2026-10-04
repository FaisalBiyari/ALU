#!/usr/bin/env python3
"""GPU regressions for attention outputs that intentionally use negative infinity.

Run only after rebuilding 0.6.0. Finite q/k/v are used; this does not claim support
for arbitrary NaN/Inf model inputs. Existing concurrency_canary.py remains mandatory.
"""
from __future__ import annotations
import argparse
import importlib.metadata
import json
import math
from pathlib import Path
import time
import torch


def verify_decode_output(out, lse, lengths, leftpad=None):
    b, nq, h, d = out.shape
    assert nq == 1 and tuple(lse.shape) == (b, h, 1), (out.shape, lse.shape)
    visible = lengths if leftpad is None else torch.clamp(lengths - leftpad, min=0)
    empty = visible == 0
    if not torch.isfinite(out).all().item():
        raise AssertionError("nonfinite decode output with finite inputs")
    if empty.any().item():
        if torch.count_nonzero(out[empty]).item() != 0:
            raise AssertionError("empty decode rows must return exactly zero")
        if not torch.isneginf(lse[empty]).all().item():
            raise AssertionError("empty decode LSE must be negative infinity, not a finite sentinel or NaN")
    if (~empty).any().item():
        torch.testing.assert_close(out[~empty].float(), torch.full_like(out[~empty].float(), 0.25),
                                   atol=1e-5, rtol=1e-5)
        expected = visible[~empty].float().log()[:, None, None].expand(-1, h, 1)
        torch.testing.assert_close(lse[~empty].float(), expected, atol=3e-5, rtol=3e-5)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    report = {"status": "RUNNING", "scope": "rank-local empty-row/infinity regressions", "cases": []}
    start = time.monotonic()
    try:
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("A ROCm GPU is required")
        torch.cuda.set_device(args.device)
        if importlib.metadata.version("alu_attn") != "0.6.0":
            raise RuntimeError("Rebuild/install alu_attn 0.6.0 before running this regression")
        from alu_attn import flash_attn_with_kvcache, _C
        if getattr(_C, "COMPILER_POLICY_ID", None) != "alu-linux-cxx20-precise-v2":
            raise RuntimeError("Rebuild the native extension with the Linux compiler policy")
        from alu_attn.fa3_interface import flash_attn_func as fa3_forward
        device = torch.device("cuda", args.device)
        props = torch.cuda.get_device_properties(args.device)
        report["environment"] = {"gpu": props.name, "arch": getattr(props, "gcnArchName", ""),
                                 "torch": torch.__version__, "hip": torch.version.hip}
        with torch.inference_mode():
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                for d in (128, 256):
                    # Bottom-right causal alignment: six of eight query rows have no visible keys.
                    q = torch.zeros((1, 8, 6, d), device=device, dtype=dtype)
                    k = torch.zeros((1, 2, 1, d), device=device, dtype=dtype)
                    v = torch.full_like(k, 0.25)
                    output = fa3_forward(q, k, v, causal=True, return_attn_probs=True)
                    if not isinstance(output, (list, tuple)) or len(output) != 2:
                        raise AssertionError("Expected FA-3 (out, lse) return contract")
                    out, lse = output
                    assert tuple(lse.shape) == (1, 6, 8), tuple(lse.shape)
                    assert torch.count_nonzero(out[:, :6]).item() == 0
                    assert torch.isneginf(lse[:, :, :6]).all().item()
                    assert torch.isfinite(out).all().item()
                    torch.testing.assert_close(out[:, 6:].float(), torch.full_like(out[:, 6:].float(), 0.25),
                                               atol=1e-5, rtol=1e-5)
                    report["cases"].append({"kind": "forward_empty_causal_rows", "dtype": str(dtype), "d": d, "status": "PASS"})
                    for batch in (1, 4, 64):
                        for heads in (3, 6):
                            q = torch.zeros((batch, 1, heads, d), device=device, dtype=dtype)
                            k = torch.zeros((batch, 16, 1, d), device=device, dtype=dtype)
                            v = torch.full_like(k, 0.25)
                            for splits in (1, 4):
                                for profile in ("empty", "mixed", "leftpad_empty"):
                                    lens = (torch.zeros(batch, dtype=torch.int32, device=device) if profile == "empty"
                                            else (torch.arange(batch, device=device, dtype=torch.int32) % 3) * 4)
                                    leftpad = lens.clone() if profile == "leftpad_empty" else None
                                    out, lse = flash_attn_with_kvcache(
                                        q, k, v, cache_seqlens=lens, cache_leftpad=leftpad,
                                        causal=True, num_splits=splits, return_softmax_lse=True)
                                    verify_decode_output(out, lse, lens, leftpad)
                                    report["cases"].append({"kind": "decode", "batch": batch, "heads": heads,
                                        "d": d, "dtype": str(dtype), "splits": splits, "profile": profile, "status": "PASS"})
            # Replay the same graph with metadata switching between empty and nonempty requests.
            for batch in (4, 64):
                for splits in (1, 4):
                    q = torch.zeros((batch, 1, 3, 128), device=device, dtype=torch.float16)
                    k = torch.zeros((batch, 16, 1, 128), device=device, dtype=torch.float16)
                    v = torch.full_like(k, 0.25)
                    lens = torch.zeros(batch, device=device, dtype=torch.int32)
                    def run():
                        return flash_attn_with_kvcache(q, k, v, cache_seqlens=lens,
                            causal=True, num_splits=splits, return_softmax_lse=True)
                    stream = torch.cuda.Stream(device=device)
                    stream.wait_stream(torch.cuda.current_stream(device))
                    with torch.cuda.stream(stream):
                        for _ in range(3):
                            run()
                    torch.cuda.current_stream(device).wait_stream(stream)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        out, lse = run()
                    for size in (0, 8, 0, 1):
                        lens.fill_(size)
                        graph.replay()
                        torch.cuda.synchronize(device)
                        verify_decode_output(out, lse, lens)
                    report["cases"].append({"kind": "graph_empty_nonempty_replay", "batch": batch,
                                            "splits": splits, "status": "PASS"})
        report["status"] = "PASS"
    except Exception as exc:
        report["status"] = "FAIL"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["seconds"] = time.monotonic() - start
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"status": report["status"], "cases": len(report["cases"]),
                          "seconds": report["seconds"], "scope": report["scope"]}))


if __name__ == "__main__":
    main()
