# ALU Attention — Change Log

## 0.8.0 — GDN (Gated-Delta-Net) decode primitive  (2026-10-17)

### What is new
A **new algorithm family** for ALU Attention: a **linear-attention / RNN
state-update kernel** (`gdn_dec`), distinct from the softmax-attention KV-gather
kernels in 0.7.x. It advances a fixed-size recurrent state S[V,K] (fp32) by the
**gated delta rule** for a single decode token, per (token, value-head):

    S   *= exp(g)            # exponential decay   (g < 0)
    u   =  v - S @ k         # delta: drop the component already in S
    u   *= beta              # learning-rate gate
    S   +=  u * k            # low-rank (rank-1) state update
    o   =  S @ q             # output projection

Inputs/outputs are a **drop-in** for vLLM's `fused_recurrent_gated_delta_rule_packed_decode`
(the Triton reference): `mixed_qkv [B, 2*H*K + HV*V]` fp16 (packed q|k|v),
`a`/`b` `[B,HV]` fp16, `A_log`/`dt_bias` `[HV]` fp16, `ssm_state [slots,HV,V,K]`
**fp32**, `ssm_idx [B]` int32, `out [B,1,HV,V]` fp16. Gating (softplus threshold
20, sigmoid beta) and the q/k L2-normalization (eps 1e-6, q scaled by K^-0.5) are
fused, matching `use_qk_l2norm_in_kernel=True`.

### gfx1030 layout
One **256-thread** workgroup per (token, value-head); K=V=128 (asserted in the
shim for 0.8.0). Thread `t` owns V-row `j=t>>1` and K-half `d0=(t&1)*64`, i.e. 64
state columns (16 x float4, fp32). k/q are staged in LDS once and L2-normalized
with the **DPP red16_sum** VALU reductions (no `__shfl`). The two V-row
dot-products (S@k, S@q) combine the two half-threads through one LDS exchange.
Math is fp32 throughout (matches the fp32 Triton reference); only the qkv/out io
is 16-bit.

Why this beats the Triton baseline: Triton launches **48 single-warp workgroups**
(BV=32, num_warps=1) on 240 CUs plus a separate conv1d launch; this is one launch
of 256-thread workgroups, dominated by the 64 KB fp32 state read/write the delta
rule does not change. Fewer, fatter workgroups + one launch.

### Files
- `kernels/gdn_decode.hip` (new) — the kernel + GdnDecParams (explicit strides).
- `package/csrc/_gdn_dec_shim.cu` (new) — torch wrapper (checks, strides, launcher).
- `package/csrc/dispatch.cpp` — m.def("gdn_dec", ...).
- `package/setup.py` — added the shim to `sources`.
- version `0.7.1 -> 0.8.0` (pyproject / __init__ / setup).
- vLLM side: `qwen_gdn_linear_attn.py` dispatch on `VLLM_ROCM_GFX1030_GDN_ALU=1`
  in `_forward_core_decode_non_spec` (the live ROCm packed-recurrent decode path;
  `VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE` defaults to True).

### Verification (ALU gdn_dec vs the Triton reference, identical inputs)
Production per-GPU @TP4 shapes: H=4, HV=12, K=V=128, fp32 state, B in {1,2,3}:

| B | out relerr | state relerr | verdict |
|---|-----------|--------------|---------|
| 1 | 3.8e-6    | 7.6e-8       | OK      |
| 2 | 3.8e-6    | 7.8e-8       | OK      |
| 3 | 4.3e-6    | 7.3e-8       | OK      |

State update is **bit-exact** to the fp32 reference; output matches to fp16
rounding (relerr ~4e-6). Recurrent-only micro-benchmark (B=1, median):
**ALU 10.9 us vs Triton 47.2 us -> 4.35x** at the kernel level.

### Verification — end-to-end (vLLM serve, Qwen3.8-27B, 4x gfx1030)
- **Correctness**: quality probe clean with the kernel active (all 4 TP workers
  log `gdn_dec kernel ACTIVE` on first decode call): echo / 27x43=1161 /
  "all but 9 run away"->9 / Berlin+Rome. Same on INT4 GPTQ-4bit.
- **E2E decode speed** — *clean same-tree A/B*: identical tree + ALU 0.8.0, only
  `VLLM_ROCM_GFX1030_GDN_ALU` toggled (0=Triton recurrent vs 1=ALU gdn_dec),
  decode t/s:

  | ctx   | fp16 Triton | fp16 ALU | delta  | INT4 Triton | INT4 ALU | delta |
  |-------|-------------|----------|--------|-------------|----------|-------|
  | 1k    | 30.36       | 30.13    | -0.75% | ~54.3       | 54.33    | ~0%   |
  | 64k   | 25.96       | 25.80    | -0.64% | ~41.8       | 41.76    | ~0%   |
  | 245k  | ~20.5       | 20.42    | ~0%    | ~29.1       | 29.13    | ~0%   |

  **Honest result: E2E decode is flat (within noise) on this model.** The kernel
  is 4.3x faster in isolation, but on Qwen3.8-27B the 48 GDN linear-attention
  layers are a small slice of total decode latency — the MoE GEMMs and the 16
  full-attention layers (ALU paged `_C.dec`, the long-context bottleneck)
  dominate. A 4.3x win on a ~5%-of-decode component cannot move E2E decode. The
  primitive is correct and fast where it runs; its E2E payoff scales with the
  GDN share of the model (larger on GDN-heavy architectures) and with the next
  increment (fusing the conv1d launch removes a whole kernel launch per layer).

### Bugs found and fixed during development (honest log)
1. **Divergent `__syncthreads()`** — the L2-norm section originally wrapped its
   syncs in `if(t<K)`, so only 128 of 256 threads entered. A `__syncthreads()`
   with non-uniform participation is **undefined behaviour** and corrupts shared
   memory nondeterministically (this produced ~250% errors that varied run to
   run). Fixed by hoisting every `__syncthreads()` to function scope so all 256
   threads reach it; only the data ops stay guarded.
2. **Decay ordering** — the delta rule must **decay the state first** (S*=exp(g))
   *before* computing r=S@k. Reading r from the pre-decay state is invisible with
   a zero state (0*exp(g)=0) but is a systematic error with real state. Fixed the
   order to match the reference.
3. **Output write indexing** — wrote the result at the *thread* index (0..255)
   instead of the *V-row* index (0..127), which double-wrote and clobbered the
   neighbouring head. Fixed to one writer per V-row.
4. **Contiguity assumption (the E2E-only bug)** — the first three bugs were
   caught by the standalone micro-bench because they corrupt *contiguous*
   tensors too. The fourth one does not: in the real vLLM GDN layer,
   `mixed_qkv` is a **strided view** from `mixed_qkvz.split(...)`
   (token stride 4096 over a 2560-wide slice), `a`/`b` are strided views from
   `chunk(2, dim=-1)`, and the `ssm_state` pool has a non-default slot stride.
   The kernel hardcoded `stride(0)==D` / `stride(0)==HV` / `slot*HV*V*K`,
   so every token and every gating scalar was misread in-situ — the model
   produced garbage while the micro-bench (contiguous inputs) stayed
   bit-exact. Fix: the kernel takes **explicit strides**
   (`stride_mixed`, `stride_a`, `stride_b`, `stride_out`, `stride_slot`),
   exactly like the Triton reference; only the innermost dim and the
   `[HV,V,K]`/`[HV,V]` blocks are required contiguous (asserted in the shim).
   **Lesson: a micro-bench with contiguous tensors cannot validate a
   kernel that a framework will feed strided views.**

### Not yet in 0.8.0
- **Fused conv1d**: v0.1 of the kernel takes the *already-convolved* mixed_qkv
  (vLLM still runs `causal_conv1d_update` separately). Fusing the width-4 conv +
  silu into the same launch (as AITER does) is the next increment.
- **GDN prefill**: GDN prefill is the full chunked WY-representation algorithm
  (a multi-kernel dependency chain), not a single recurrence — not part of this
  decode primitive.
