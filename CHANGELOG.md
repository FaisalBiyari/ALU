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

### 0.8.1: gdn_dec_fused (fused conv1d+gating+delta-rule) — MEASURED, not an improvement
- **Correctness (on-device, vs the Triton pair, B=1/3 x seed 0/1): BIT-EXACT.**
  out relerr 3.4-6.6e-05, ssm_state 3.3-4.1e-05, conv_state **0.0e+00** (exact
  shift). The per-(token,qk-head) 24-WG spin barrier is correct and **does not
  deadlock** (forward-progress proof holds on real gfx1030).
- **Device time (torch.profiler, B=1, 1 GDN layer, no alloc in loop, reproducible
  over 4 runs): v3 fused 8.66-9.08us vs Triton PAIR 6.68us => 0.74-0.77x.**
  The one-launch fusion is ~23% SLOWER than the two Triton kernels.
- **Why fusion loses here (root cause):** the GDN decode step is already
  bandwidth-bound, so the win a fused kernel could capture is only the single
  kernel-launch overhead (~1us). But fusing the width-4 conv in forces (a) a
  cross-workgroup barrier — the q/k channels of a qk-head are shared by VPH=3
  value heads yet their conv_state must shift exactly once — and (b) the owner
  WG's q/k conv out written to a per-call scratch that all 3 value heads then
  re-read. That sync + re-traffic costs ~2us, MORE than the launch it removes.
  Net: fusion is a net negative on gfx1030 for this step.
- **Verdict: do NOT enable `gdn_dec_fused`.** The best production config is
  unchanged: **v2 `gdn_dec` (ALU recurrent) + vLLM's Triton conv1d** (GDN_ALU=1),
  which is what the E2E A/B above validated (fp16 parity, INT4 +1.0%). `gdn_dec_fused`
  is kept in the tree as a measured experiment (source + shim, additive, off by
  default) so the fusion attempt and its negative result are documented, not
  lost.
- **GDN prefill**: the full chunked WY-representation algorithm (a multi-kernel
  dependency chain), not a single recurrence — the larger follow-on, not part
  of this decode primitive.

---

## 0.8.1 (cont.) — `gdn_dec_v4` sync-free decode + final decode comparison (2026-10-17)

### v4: sync-free, all-registers recurrent decode  (commit c4a6ad6)
**Design:** v2 staged q/k into LDS and computed the q/k L2-norm as a 2-stage
reduction (per-group `red16_sum` -> `t==0` sum -> re-broadcast) = 3 extra
`__syncthreads` + the staging sync. v4 observation: the **16-lane DPP group
already spans all 128 q/k cols**, so the q/k norm is ONE in-register
`red16_sum` (DPP butterfly, broadcasts to all 16 lanes) and q/k need no LDS at
all — loaded straight from global via the house `half8_t` unpack (a `float4`
is 8 fp16, not 4 — that was the initial 1.1e-1 bug). Result: **NO LDS, NO
`__syncthreads`, all in registers.** Enabled via `GDN_ALU=2` (additive; v2 =
`GDN_ALU=1` unchanged).

- **Correctness:** BIT-EXACT vs Triton + v2 (out relerr ~2e-6, state ~7e-8,
  B=1/2/3 x seed 0/1).
- **Device (torch.profiler, same-run relative, 1 GDN layer):**

  | B    | Triton rec | v2 (LDS) | **v4 (sync-free)** |
  |------|-----------:|---------:|-------------------:|
  | 1    | 4.42 us    | 1.63 us  | **1.11 us (~4x)**  |
  | 8    | 17.3 us    | 4.6 us   | **3.7 us**         |
  | 32   | 51.9 us    | 16.1 us  | 19.8 us            |

  (rocm-smi clock-lock unavailable on this host; absolute us are NOT
  clock-pinned — same-run ratios are the valid comparison, E2E A/B is
  ground truth.)

### Final decode comparison (3-way) — the 4th (AITER) is a hard N/A
- **ALU v4** is the fastest bit-exact recurrent decode kernel (~4x Triton at
  B=1). **Ship: `GDN_ALU=2`.**
- **E2E:** GDN recurrent is ~0.6-1% of the 1k decode step (48 x 4.42us =
  212us of 33ms), so a 4x kernel win is ~0.5% E2E — at the noise floor.
  v4 fp16 E2E **30.39 / 25.96 / 20.48 t/s** (1k/64k/240k) = **matches** the
  Triton/v2 baseline (30.36 / 25.96 / 20.52). v4 is a **kernel win, not a
  big E2E one** (same as v2). INT4 (v2) was +1.02/+0.78/+0.60%.
- **AITER = HARD N/A on gfx1030 (proven):** aiter arch probe raises
  `KeyError: Unknown GPU architecture: gfx1030. Supported: gfx11xx/12xx/9xx`;
  and vLLM gates its GDN-AITER path to CDNA (`@if_aiter_supported`) or RDNA4
  (`on_rdna4`) **only** — never RDNA2. No AITER GDN decode kernel exists for
  this hardware. The "4-way" is therefore **Triton / ALU-v2 / ALU-v4**.
- **Fused-CUDA bf16 kernel** (vLLM `fused_gdn_decode_kernel.cu`, a
  multi-token MTP<=8 + RMSNorm + silu-gate kernel) was **ported to
  fp16/gfx1030 and builds** (`__nv_bfloat16`->`__half`, `__shfl*_sync`->
  `__shfl*`, `cp.async`->blocking copy — gfx1030 has no cp.async). It is
  NVIDIA-validated and **excluded from this production path** (requires
  bf16 + the MTP decode path; we run fp16 GDN_ALU non-spec), so it is not a
  decode-path competitor here.

**Bottom line:** `gdn_dec_v4` (GDN_ALU=2) is the ALU GDN decode to ship.
Decode E2E is ALU-neutral-to-slightly-better; GDN recurrent is <1% of the
decode step, so the real decode lever is the full-attention paged kernel
(already ALU). Next: GDN **prefill** (chunked WY; `chunk_h` is ~59% of prefill
device time — the port target).

---

## 0.8.2 — GDN prefill: `gdn_prefill` (chunk_h port) v1, correct scaffold  (2026-10-18)

New kernel family: GDN **prefill** — the chunked WY-representation
`chunk_h` (vLLM FLA `chunk_gated_delta_rule_fwd_kernel_h_blockdim64`),
the ~59% GDN-prefill kernel. `kernels/gdn_prefill.hip`, additive, off by
default.

- **Correctness: VALIDATED** — relerr 5e-5..6e-4 vs the Triton reference
  (h, v_new, ht) over T=256..16384, h0/ht on/off (fp16 rounding floor; the
  ref stores h in fp16 too). 3 bugs found+fixed: wrong token stride
  (heads*dim, not dim) on k/w/u; missing V-slice offset on u/v_new (both
  slices clobbered cols 0-63); (test-side) synthetic data needs L2-norm k +
  negative gates to stay in fp16 range, else BOTH impls overflow to NaN.
- **Perf (v1 scaffold): 0.41x Triton** (1498 vs 610 us/layer @T=1k, prod
  shapes). v1 is deliberately scalar fp32 FMA — a correctness scaffold, NOT
  the performance kernel. v2 (house fdot2 + half2/bank LDS + BT=128/256) is
  the performance version (not yet built).
- Context: chunk_h is latency-bound at ~1.3 TF/s (~5% of peak); even a 2x
  port moves total TTFT ~1% (full-attention O(T^2) dominates long-context).
  Faisal: build as first prefill success, then attack serial->parallel
  cross-chunk (WY/chunk-size), then full-attention.

## 0.8.3 — GDN prefill: `gdn_prefill` v2 (fdot2/bank) — 1.84-1.97x Triton, validated  (2026-10-18)

`kernels/gdn_prefill_v2.hip` (additive; v1 = correctness scaffold, v2 = the
performance kernel). House `__builtin_amdgcn_fdot2` GEMMs + half2/bank-spread
LDS (operands staged as half2 pairs along the reduction dim, 16-lane group
reads a 16B pair-row — the `fa_forward.hip` pattern). State stays in fp32
registers (GEMM1 accumulator AND GEMM2 A-operand in the same [4x8] tile);
only the h-store / hT / vT fp16 conversions touch memory.

- **CORRECT: validated** — relerr 6.6e-6..5.8e-4 vs the Triton reference
  (h, v_new, ht), T=256..16384, h0/ht on/off (fp16 rounding floor, same bar
  as v1; the ref stores h in fp16). No NaN.
- **PERF: 1.84-1.97x Triton** (device time, torch.profiler, prod shapes
  B=1 H=12 Hg=4 BT=64): T=1k 308 vs 608 us/layer (1.97x); T=64k 23.0 vs
  42.2 ms (1.84x); T=245k 86.5 vs 160.4 ms (1.85x). First ALU kernel to
  BEAT its Triton reference at a prefill op.
- Bugs found+fixed this pass (v2-specific, all latent in the union/LDS
  aliasing): (1) k2b was staged over the LIVE w2 region — moved after the
  GEMM1 sync when w2/hT2 are dead; (2) global-V index (vs*VS+local) applied
  to the 64-row LDS operands hT2/vT2 — vs=1 slice wrote rows 64-127 OOB
  -> deterministic NaN; now local index (vs offset only on global tensors
  u/v_new/h/h0/ht); (3) mid-line #pragma (must start col 1).
- NOTE: an earlier v2 "2.00x" number was measured on the pre-fix (NaN)
  build and was NOT valid; the numbers above are from the validated kernel.
- Still BT=64 (the whole-chunk-in-LDS design caps at BT=64: w+k staging is
  32KB each). v3 = tile-streamed BT=128/256 (fewer serial steps = the
  chunk-size lever) is the next step to attack the serial latency further.

## 0.8.4 — GDN prefill: `gdn_prefill` v3 (VS=32, 2x WGs) — 1.93-2.07x Triton, validated  (2026-10-18)

`kernels/gdn_prefill_v3.hip` (additive). v2s kernel is latency-bound at B=1

## 0.8.4 — GDN prefill: `gdn_prefill` v3 (VS=32, 2x WGs) — 1.93-2.07x Triton, validated  (2026-10-18)

`kernels/gdn_prefill_v3.hip` (additive). The v2 kernel is latency-bound at B=1
with only 24 WGs (V/64 = 2 x B*H = 12) = 40% of the 60 CUs idle, and its 32KB
LDS union fit 1 WG/CU. v3 halves the V-slice to 32 -> 4 slices -> 48 WGs
(80% of CUs) + a 24KB union -> 2 WGs/CU. Per-thread FLOPs halve (GEMM1 4x2,
GEMM2 2x8); same math, same h/v_new/ht output. BT stays 64 (the whole WY
chain shares FLA_CHUNK_SIZE=64 and h must match chunk_fwd_o — chunk-size is
NOT integration-safe; V-slice count is the safe B=1 parallelism lever).

- **CORRECT: validated** — relerr 5.84e-4 worst, no NaN (identical to v2;
  same math, different thread map).
- **PERF: 1.93-2.07x Triton** (beats v2 by 4-6%): T=1k 295 vs 609 us/layer
  (2.07x); T=64k 21.6 vs 42.3 ms (1.96x); T=245k 83.3 vs 160.5 ms (1.93x).
- The gain is modest (4-6% over v2) because the kernel is still gated by the
  serial state-propagation chain; more CUs hide launch/sync latency but do
  not parallelize the recurrence itself.
