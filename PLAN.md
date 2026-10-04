# Development plan (historical)

Notes and measurements from developing the RDNA2 attention kernels. This is not the
current build procedure — see [COMPILER_HARDENING](docs/COMPILER_HARDENING.md). Current
version: **0.6.0**.

## Acceptance criteria

- **Complete flash-attn replacement.** Same functions, arguments, and behavior;
  `from flash_attn import ...` works unmodified.
- **25+ TFLOP/s end-to-end** through the public API (`flash_attn_func(q,k,v,...)`), on
  every path in the shape matrix — not a synthetic microbenchmark. For bandwidth-bound
  decode: run near the bandwidth limit.

Status (2026-07-20, RX 6800 XT, fp16; full table in
[`lab/BASELINE_2026-07-20.md`](lab/BASELINE_2026-07-20.md)): forward S=16384 **19.73**,
S=8192 **20.27**, causal S=8192 **18.56**, causal S=4096 **17.19 TFLOP/s**; decode
**505–528 GB/s** (~99% of bandwidth); backward **3.85**. The 25 TFLOP/s target
(= 68% of 36) is **not** reached — the structural ceiling is bounded (MAC floor
28.7 TFLOP/s).

## Shape matrix

| path | shapes |
|---|---|
| forward non-causal / causal | S 512…16384, HD 64/128/256, MHA + GQA 4/8, batch 1/8 |
| sliding-window | window 128/512/4096 |
| varlen | mixed lengths, `cu_seqlens` |
| backward | same, causal + non-causal |
| decode + paged KV | ctx 2048…131072, GQA 1/2/3/4/6/8, power-of-two pages incl. 1024 |
| dtype | fp16, bf16 (every path) |

Measured end-to-end through the public API; results in `lab/BASELINE_2026-07-20.md`.

## API parity (checked against source)

All FA-2/FA-3 gaps closed **except FP8 descales** — explicitly rejected, since gfx1030 has
no tensor cores, so FP8 is a precision loss, not a speedup. Gate: `lab/parity_new_api.py`;
every cell compared against an exact torch reference.

Functions: `flash_attn_func`, `flash_attn_qkvpacked_func`, `flash_attn_kvpacked_func`,
`flash_attn_varlen_func`, `flash_attn_varlen_qkvpacked_func`,
`flash_attn_varlen_kvpacked_func`, `flash_attn_with_kvcache`, `flash_attn_combine`,
`bert_padding` (unpad/pad), `get_scheduler_metadata` (returns `None`). FA-2 and FA-3 use
different argument orders, so they are exposed separately: `flash_attn` → FA-2 order;
`flash_attn_interface` / `alu_attn.fa3_interface` → FA-3 order.

## Performance position

Stage profile (causal S=8192, `lab/prof.hip`): GEMM1 (QKᵀ) 35.7%, GEMM2 (PV) 36.4%, load
K/V 15.7%, softmax 4.4%, P→LDS 7.7%. Ceilings: MAC floor **28.7 TFLOP/s**; raw `v_dot2`
issue **~36.9 TFLOP/s** (72 CU × 2 SIMD × 32 lanes × 4 FLOP × 2.0 GHz). The kernel runs at
**55%** (19.8 of 36 measured); the 25 TFLOP/s target is **68%**, in the FA-4 utilization
range (FA-3 H100 75–85%, FA-4 B200 71%).

## Structure

FA-2 structure is present: Q on the outside, online softmax, no materialized S×S matrix,
causal tile skipping, GQA, and a deterministic atomic-free backward. RDNA2 has no matrix
cores; all math runs on the vector ALU via `v_dot2_f32_f16` (a silicon limit, not a
software task).

## Work log (completed)

- **Wrapper copies removed** — three `.contiguous()` copies were on every call (9–35% per
  cell, −43% peak VRAM).
- **Strict 1:1 parity** closed (window, head_dim, decode, submodules).
- **Layout selection rule** — measured, not assumed: use strided reads where re-read
  multiplicity ≤ 32 (or ≤ 64 with K+V ≥ 128 MB), else copy. The penalty scales with
  multiplicity, not total size.
- **Defects fixed** — a `FwdParams` host struct shorter than the kernel's (read 3 fields
  past the end → bf16 scales from stack garbage); an all-masked row returning a V sum
  instead of zeros.

## Approaches rejected by measurement

| approach | result |
|---|---|
| small 64×32 tile for occupancy | −35% (reuse loss > extra waves) |
| GQA reuse G=2,4 | 0% (BR divides by G, workgroups double) |
| pipeline K/V reads into registers | 0% (Infinity Cache bandwidth bound) |

Rule for this work: **no new feature may cost performance on a path where it is disabled.**
New behavior lives behind a compile-time `FEAT` branch or a null-pointer check outside
loops; `qv` is handled by concatenation in Python and `return_attn_probs` by a separate
debug path.

Historical reference for the flash-attention semantics: `2kiss/flash-attention-rdna2`,
based on the flash-attention project.
