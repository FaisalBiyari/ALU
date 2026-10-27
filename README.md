# ALU-Attention 0.9.13 — from-scratch 1-stage remote-read AR "v7b" (gfx1030)

General wheel (0.9.13) = 0.9.12 with the Quick-Reduce AR kernel replaced by
v7b: 1-stage remote-read all-reduce (per block: local copy -> 1 release flag
-> remote-read all peers' slots + v_pk_add_f16 reduce -> local write),
512 threads/block, parity ping-pong (graph-replay safe, end-barrier-free).
Installs with stock vLLM via official extension points only. gfx1030
default-on; OFF via ALU_DISABLE / ALU_DISABLE_QUICK_REDUCE.

## Why v7b
- v5 (0.9.12) pushed data with REMOTE fabric stores = 3.2x slower direction
  on this box (measured). Stock vLLM 1-stage (local writes + remote reads)
  is the fastest AR on the box.
- v7 = that structure from scratch on v5's proven IPC/parity plumbing.
- v7b = v7 at 512 threads (stock's geometry) = the remote-read MLP fix.

## Verified (2026-10-27, gfx1030 W6800X x4, Qwen3.8-27B)
- Isolated 4-way (correctness PASS vs NCCL 12 sizes; b2b-300 PASS):
  10KB: v7b 8.20us | v5 11.64 | prior-stack-kernel 9.69 | stock(in-harness) 18.25.
  v7b = 1.42x v5, 1.18x prior-stack, fastest at every size 2KB-160KB.
- E2E ruler APC-off MTP-off mode:3 max-seqs 3 (2 runs) vs 0.9.11 stock-CA bar:
  1K 30.877/30.902 (bar 30.868)  2K 30.801/30.817 (bar 30.785)
  4K 30.658/30.669 (bar 30.642)  8K 30.236/30.243 (bar 30.224)
  => GOAL MET: >= bar at all four contexts, both runs.
- prior-stack kernel byte-identical (a3f6706a) still bundled as vllm031 (env-switchable).

## Install
  pip install wheel/alu_attn-0.9.13-cp313-cp313-linux_x86_64.whl
Wheel sha256: 6edf5bcd6d1bfd69fc75ca0e8e885b46c18b03f7e1ed4cf8c1661ea77ed28f3c
