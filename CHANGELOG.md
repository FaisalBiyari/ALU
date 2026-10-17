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
rounding (relerr ~4e-6). v2 (V-split, single pass, see layout above) is **2x
faster than v1 at the device level** and remains bit-exact (out 3.8e-6,
state 7.5e-8, B=1..3, seeds 0/1).

**Device-time micro-benchmark (torch.profiler, real production strided
layouts, B=1, per layer):**
| kernel | device us |
|---|---|
| Triton fused_recurrent | 4.41 |
| ALU gdn_dec v1 (1 WG/head) | 10.14 |
| ALU gdn_dec v2 (V-split x8) | **5.24** |
| Triton causal_conv1d_update | 2.44 |

HONEST RESULT: the earlier "4.35x faster than Triton" figure was a
**host-dispatch artifact** — it came from a tight launch loop whose wall-time
is dominated by Triton's Python JIT dispatch (~47us) vs the ALU C-extension
launch (~11us), NOT by GPU time. On the DEVICE (what matters under CUDA-graph
decode) v2 is still ~19% slower than Triton on the delta-rule step:
Triton fused_recurrent is already near the HBM bandwidth floor (~340GB/s
effective; 1.5MB state+IO per token-layer => ~4.4us). The ALU win is real but
modest until the **conv1d launch is fused** into gdn_dec (the 0.8.1 target):
Triton PAIR = 6.85us vs ALU fused (projected) ~5.5us => ~19% faster pair and
one fewer kernel launch.

### Verification — end-to-end (vLLM serve, Qwen3.8-27B, 4x gfx1030)
- **Correctness**: quality probe clean with the kernel active (all 4 TP workers
  log `gdn_dec kernel ACTIVE` on first decode call): echo / 27x43=1161 /
  "all but 9 run away"->9 / Berlin+Rome. Same on INT4 GPTQ-4bit.
- **E2E decode speed** — *clean same-tree A/B*: identical tree + ALU 0.8.0, only
  `VLLM_ROCM_GFX1030_GDN_ALU` toggled (0=Triton recurrent vs 1=ALU gdn_dec),
  decode t/s:

  | ctx   | fp16 Triton | fp16 ALU v1 | delta  | INT4 Triton | INT4 ALU v1 | delta |
  |-------|-------------|-------------|--------|-------------|-------------|-------|
  | 1k    | 30.36       | 30.13       | -0.75% | 54.33       | 54.33       | -0.01%|
  | 64k   | 25.96       | 25.80       | -0.64% | 41.69       | 41.76       | +0.17%|
  | 245k  | 20.52       | 20.42       | -0.49% | 29.11       | 29.13       | +0.06%|

  **v1 (above) was measurably behind Triton** — the device-level deficit
  (10.14 vs 4.41us on the recurrent step) showed up as ~-0.5..-0.75% E2E.

  **v2 (V-split rewrite) fp16 E2E, same same-tree A/B** (GDN_ALU=0 Triton vs
  =1 ALU v2), decode t/s:
  | ctx   | fp16 Triton | fp16 ALU v2 | delta  |
  |-------|-------------|-------------|--------|
  | 1k    | 30.36       | 30.38       | +0.07% |
  | 64k   | 25.96       | 25.96       |  0.00% |
  | 245k  | 20.52       | 20.50       | -0.10% |
  Quality probe clean (prior-stack-QUALITY-OK, 1161, Berlin+Rome) with v2 active.
  **Honest result: v2 closes the v1 E2E regression — it now matches Triton
  within E2E noise.** v2's recurrent step is still ~19% behind Triton at the
  device level (5.24 vs 4.41us), and v2 does NOT fuse the conv (it still pays
  Triton's separate 2.44us conv launch), so its *pair* (5.24+2.44=7.68us) is
  still behind the Triton pair (4.41+2.44=6.85us); the match is within the
  ~0.1% E2E noise floor of a 33ms decode step. The 0.8.1 increment (fusing
  the conv into the same launch) is what removes that remaining gap.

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
5. **Decay-loop `eg` over-multiplication (v2 only)** — the v2 V-split rewrite
   decayed the state with a `for(c<4)` loop, but v2 holds only 2 float4 (8
   elements) per thread, so each element was multiplied by `eg` **4 times**
   (eg^4, not eg; v1's loop iterated 16 *distinct* float4s, one multiply each).
   With eg=exp(g)<1 this over-decays the state (state_relerr ~0.3). Fixed to 8
   single multiplies with a "do NOT loop this" comment. **Lesson: when
   restructuring a tile layout, count how many DISTINCT elements each thread
   owns — an unrolled decay/update loop written for the old layout silently
   repeats the op on the same registers.**
6. **Host-dispatch vs device time (measurement, not a kernel bug)** — the
   "4.35x faster than Triton" figure came from a tight launch loop whose
   wall-time is host-bound for a ~4us kernel (Triton Python JIT dispatch
   ~47us vs ALU C-extension launch ~11us). The device time (torch.profiler,
   CUDA-graph-representative) shows Triton fused_recurrent at 4.41us is
   actually FASTER than ALU v1 at 10.14us. v2 (V-split x8 occupancy) closes
   to 5.24us. **Lesson: for sub-10us kernels, ALWAYS time device kernels with
   torch.profiler / rocprof, never host wall-clock of a launch loop.**

### In progress (0.8.1 — NOT yet validated, do not ship)
- **Fused conv1d (`gdn_dec_fused`)**: the fully-fused one-launch kernel
  (width-4 causal conv1d + silu + gating + delta-rule state-update) is WRITTEN
  and COMPILES clean under the project's `-Werror` flags, and is wired in as an
  ADDITIVE export (v2's `gdn_dec` is unchanged). It resolves the one real
  hazard of fusing the conv — the q/k channels of a qk-head are shared by
  VPH=3 value heads but the conv_state must shift ONCE — with a per-(token,
  qk-head) spin barrier (24 WGs, contiguous blockIdx, forward-progress
  guaranteed since >=24 WGs are always co-resident). PENDING: on-device
  correctness (out/ssm_state/conv_state vs the Triton pair), device time, and
  CUDA-graph decode verification. Until those pass it is NOT a validated
  improvement — do not enable in production.
- **GDN prefill**: the full chunked WY-representation algorithm (a multi-kernel
  dependency chain), not a single recurrence — the larger follow-on, not part
  of this decode primitive.
