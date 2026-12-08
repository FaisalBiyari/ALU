# Numerical precision contracts (development)

This document describes the development sources, not a claim that the
published wheels contain these changes. Rebuild the matching engine and
add-on on the qualified ROCm/PyTorch/vLLM stack. CPU tests exercise policy
and reference arithmetic, not HIP execution.

## Route selection

| Component | Precision contract |
| --- | --- |
| Attention FP16 | Existing forward paths; reduced-precision input/output with FP32 math where implemented. Native backward at batch >1 is withheld pending C16-F01 physical qualification; see NATIVE_VALIDATION.md. |
| Attention BF16 | Host vLLM only. Direct dense/varlen forward is an eager-only, checked, explicit narrowing diagnostic. Native paged/cache decode and backward are withheld. |
| Attention FP32 | Native supported paths; forward/varlen dropout is rejected; backward head dimension must be at most 224. |
| QuickReduce v5 | FP16 tensors only; native storage is contiguous and aligned (views are normalized); local group sizes 2 and 4. BF16 and unsupported group sizes use the host collective. |
| Modern GDN v2/v4 | FP16 activations/output, FP32 recurrent state, independently FP16 or FP32 decay parameters. |
| Separate legacy GDN extension | FP16 state, activations, decay vectors and convolution storage. |
| GDN prefill | FP16 activations/intermediates where implemented; FP32 recurrent state. |
| Add-on logits | Stock for FP32 heads by default; native FP16 head route retained. |
| W4A16 GPTQ | Explicit zero-point convention and native offset; FP16 activation/output. |

The native BF16 kernels narrow operands to FP16. Power-of-two scaling does
not establish lossless conversion over the full BF16 exponent range.
Correction 16.5 retains `ALU_ALLOW_BF16_FP16_ATTENTION=1` only for direct
dense and varlen **forward** diagnostics: eager, no dropout, finite Q/K/V,
each value zero or with absolute magnitude in [2^-14, 65504]. A BF16
operand within that normal FP16 interval is representable, but that alone
does not prove the attention result is numerically equivalent. Nonzero
FP16 subnormals are rejected rather than assuming denormal handling.
The native preflight checks original BF16 magnitude bits (not converted
floating-point values) so even BF16 subnormals cannot evade the range gate
through flush-to-zero. It uses current-stream tensor checks and host reads
before any ALU computation. It is intentionally not a capture-safe or
production performance path. FP16/FP32 skip these checks.
Native BF16 cache decode/append and backward are withheld even with opt-in:
live-row/rotary range checks and scaled gradient correctness are not
qualified. The compatibility sentinel operator declines BF16 before
launch. vLLM uses the host attention path, regardless of opt-in.
Force and HSA override cannot waive these boundaries.

QuickReduce v5 previously treated BF16 payload bits as half in the
reduction arithmetic. Passing a cast flag did not make this a valid BF16
collective. The development wrapper and native binding now reject that
route. This is not a restriction on BF16 inference generally or on TP8
with a stock collective. The FP16 native reduction still uses half-rounded
additions and can differ from FP32 accumulation (including cancellation
and overflow). Do not interpret it as an FP32 sum. Use the host collective
if those rounding properties are unsuitable.

The add-on's old FP16-output logits kernel cannot recover FP32 precision by
casting its result to float. A head requiring FP32 now keeps its host
implementation unless `ALU_ALLOW_FP16_LOGITS=1` explicitly requests the
old rounded route. This may change throughput; measure it rather than
assuming the old speedup.

## GDN state safety

Select the dtype-compatible recurrence before calling convolution or any
state-mutating kernel. The modern v2/v4 kernels read FP32 decay parameters
as float rather than reinterpreting their storage as half. An older
extension without the new GDN decay dtype ABI marker cannot be used for
FP32 decay parameters. The separate historical fused path requires FP16
state; it must never read or write a FP32 state tensor as half.

An ineligible input can be delegated to stock before any mutation.
An exception after convolution or recurrence dispatch starts is propagated,
not retried on already-mutated state. Discard/reset affected request state
before continuing. An asynchronous device fault may surface later; this
policy is not transactional rollback. Native value-level bounds, graph
ownership, and all launch-error paths require separate qualification.

## GPTQ zero points

For the managed W4A16 host convention, the incoming nibble already represents
the effective zero point. Pass offset 0 and retain it unchanged. In
particular, subtracting 1 modulo 16 and adding 1 turns zero into 16;
this is not an equivalent encoding at the boundary.

Legacy/raw format retains its offset (1 by default, or explicit 0).
Symmetric GPTQ uses a packed constant encoding effective zero point 8
under the selected offset. Invalid offsets are rejected. Managed host
format intentionally does not apply the legacy offset environment variable.
All native W4A16 dispatches receive the explicit offset, including
dequantized prefill. The matching native extension must advertise
`W4A16_ZERO_OFFSET_ABI=1`; stale binaries are not silently used.

## Qualification required before release

`tests/test_numerical_policy.py` covers CPU reference encoding, finite-error
checks and simulated CUDA GDN metadata. The GEMM startup verification now
rejects nonfinite values and unverified verdicts. These checks are necessary
but not sufficient.

Target-stack tests must compare against a trusted reference for dense,
varlen and paged attention, masks and backward gradients; BF16 exponent
extremes and cancellation; multi-step GDN output and state (including
ineligible and failed dispatch); GPTQ all nibble values, symmetric packing,
split-K and dequantized prefill; logits precision, overflow and top-k
agreement; and QuickReduce FP16 TP2/TP4, BF16/TP8 stock routing, graph capture,
and cancellation. Record tolerance, dtype, tensor shapes, seeds, maximum
absolute/relative error and nonfinite counts per case. Benchmark only
routes that pass the corresponding correctness tests.

HSA overrides, ALU_FORCE, ALU_FORCE_<PART>, ALU_DISABLE and
ALU_DISABLE_<PART> retain their established meanings. They do not make
an incompatible dtype or numerical representation valid.

## Correction 16.4: model-level investigation boundaries

C16-F05 containment and F01 source repair do not establish model equivalence.
The previous Qwen FP16 and GPTQ compatibility-reference comparisons had
identical greedy token histories but outlier prompt-logprob deltas as large
as 2.05 and 2.51 nats. Do not treat those tails as ordinary FP16 noise without
identifying the responsible route. The independent ALU_DISABLE_LOGITS veto
allows head-only bisection without changing other GEMM eligibility. GDN
prefill/decode, GEMM, W4A16, attention, norm/activation, QR and host custom AR
need matched ablation evidence. No default performance route was disabled
solely on the basis of an unlocalized numerical discrepancy.

Host VLLM_BATCH_INVARIANT now vetoes all automatic ALU components at startup,
including Triton first-config tuning. Preserve eligible platform compatibility
and let the host own execution. This does not establish host batch-invariance
support, nor does it turn direct native APIs into batch-invariant operators.
The native recurrence suite now checks 32 steps, changing batch order, slot
reuse and independent singleton outputs/states against the same FP64 oracle
without weakening existing tolerances. These checks are primitive-level only.

## Correction 16.5: compatibility is not BF16 acceleration

The resolved BF16 model dtype vetoes host custom AR and the ALU request for
Triton first-config tuning; QuickReduce already refuses non-FP16 models.
BF16 projection splits stay on the exact host route, and FP16 GEMM warmup
is not run for BF16 weights. Existing per-tensor GDN, norm, activation,
W4A16 and LM-head precision checks still apply. Direct BF16 ba_any uses
its existing host linear path, not a BF16 native arithmetic claim.
Host-owned BF16 execution can still fail: F06 reported a Mistral D=128
Triton warmup requesting 81920 bytes of LDS against 65536 in both active
and compatibility-only arms. Neither matching failures nor compatibility
platform selection certify BF16 serving. Do not silently cast the model
or cache to FP16, tune upstream tile sizes by guess, or claim an ALU fix
for an unqualified host kernel. Separate BF16 model/stack qualification
is required; the native policy marker requires a fresh engine rebuild.


## Correction 16.5.1: precision-specific LDS host compatibility

RDNA2 gfx1030 has native FP16 arithmetic for ALU's production kernels;
BF16 matrix arithmetic requires emulation. FP16 remains the default.
The operator reports approximately 2 tokens/s BF16 decode on the local
stack, not a general performance guarantee. Smaller LDS allocations
cannot remove BF16 emulation costs.

Gemma 4's D512 native forward uses K/V LDS reuse and one full-dimension
softmax (50 KiB static pool); its old BF16 variant uses FP16 narrowing.
The separate host variant caps both prefill and decode KV tiles at 16
and sets num_stages=1 after host tuning. The split-K reducer receives
the same decode tile. Host arithmetic, query tile, segment count,
mask and cache layout are unchanged. --lds-fp16 requires FP16 Q/K/V/out;
--lds-bf16 requires BF16 Q/K/V/out. Neither changes precision. Both
require reported gfx1030 with 64 KiB per-block shared memory,
unquantized KV, D128/256/512, BLOCK_M=16, GQA<=16, no tensor descriptors
or quantized output, ordinary non-invariant mode and explicit isolated
startup opt-in (see the separate C16.9 invariant scope below). Master disable wins. Compatibility-only can be the matched
host reference. Force does not waive the gate. Normal FP16 production selection remains unchanged when the option is absent.
Correction 16.8 reduces the generic native D256 query tile to 32 (see below).
Smaller tiles may reduce compiled LDS but do not establish actual
resource usage. The exact F06 failing kernel is not yet identified.
If it differs from unified_attention, this policy does not repair it.
C16.5 native BF16 boundaries are unchanged.

## Correction 16.8: native D256 resource headroom

The generic native D256 forward kernel now uses BR=32, BC=32 rather
than BR=64, BC=32. Its explicit G=1 LDS allocation falls from 64 KiB
to 48 KiB (16 KiB nominal headroom). The compiler may allocate additional
LDS. Only a fresh native build and measured code-object/launch resources
can establish the actual footprint. The specialized phase80 path and
D512 native implementation are unchanged. This source-level resource
change is not a claim that the reported 66560-byte failure came from
this exact kernel. Preserve FP16 routing and numerical limits; new
unit-scale D256/D512 dense, ragged and shared-prefix paged cases compare
against the independent FP64 reference, including immutable KV checks.
Gemma concurrent numerical discrepancies remain open under C16.10.


## Correction 16.9: invariant resource policy

C16.6-F11 records 81920 bytes required versus 65536 bytes available
during Mistral invariant initialization. It does not identify the exact
kernel. The new LDS host variant supplies two targeted fixed-resource
candidates rather than disabling invariance:
- D128 FP16 unquantized attention: fixed KV tile 16, BLOCK_M=16,
  unchanged BLOCK_Q, 4 warps, one stage and host 2D execution.
- FP16 persistent mm and bmm: fixed M/N/K tiles 32/64/32, 4 warps,
  one stage; preserve output dtype, bias handling and ordered K loop.
  Do not use token-count-tuned matmul buckets for the selected path.

Both apply only to explicit isolated FP16 LDS qualification on reported
gfx1030 with 65536 bytes per-block shared memory. Master disable
wins. Nonmatching operations remain on the host's existing path; neither
candidate silently casts dtype or substitutes ordinary non-invariant
execution. No claim is made for BF16/FP32 invariant GEMM, quantized
KV, other attention widths, graphs, TP beyond physically tested scope,
or arbitrary models. The tile sizes are source-level choices and require
compiler resource and exactness evidence. Changes to tile shape can
change reduction rounding versus the original host; exact same-history
comparisons within and across the two invariant arms remain mandatory.
Do not relax the existing strict gate.


## Correction 16.10: numerical localization, not tolerance adjustment

C16.6 reproduced large Qwen teacher-forced log-probability tails and
Gemma batch-dependent deviations. Greedy token equality does not
resolve either finding. Preserve the c16.4-v1 maximum, mean, outlier
fraction, full-vocabulary top-10 overlap, argmax, state and invariant
gates. Additional diagnostics include p99.9, counts above 1/2/4 nats,
worst affected token IDs and vocabulary ranks, normalized vs raw
logit differences and top-two margins. These are diagnostic evidence,
not alternative acceptance thresholds. Exact comparisons additionally
distinguish positive and negative zero.

Sealed teacher-forced prefixes retain the original token position and
affected token even if greedy generation chooses another. Compare only
identical histories; after a generated-token divergence later logits
and recurrent states are not aligned. For actual GDN state capture,
preserve per-rank/layer logical histories, physical slot reuse, both
recurrent and convolution states, and byte-identical untouched states.
Compare each observed batch/repeat with the matching singleton as well
as with the corresponding reference arm. Uninstrumented and
synchronized diagnostic captures are separate evidence scopes.
A first failed state or ablation is a localization lead, not proof
of the responsible operation. No native arithmetic or tuned serving
policy is changed by these diagnostics.

## Correction 16.11: QuickReduce peer-link precision

The experimental peer-link path retains the native v5 FP16 arithmetic,
rank ordering, payload boundary and two-shot threshold. Its startup
probe checks actual uncached mapped memory visibility and ordering using
integer patterns; it is not a floating-point correctness test.
The separate native smoke compares exact small integer sums and RCCL,
then seeded fractional inputs against ordered half-rounded CPU addition
and a predeclared FP64 forward-error bound, independently for QR and RCCL.
See GPU_QUALIFICATION.md. No claim is made for subnormal/overflow inputs,
arbitrary PCIe links, concurrent graph use or model-level equivalence.
The existing full-logit, state and invariant numerical gates are unchanged.

## Correction 16.12: frozen release-candidate precision policy

FP16 and GPTQ with FP16 activations remain the primary targets. BF16 is
secondary actual host compatibility, not an accelerated FP16 substitution.
The isolated qualification workers explicitly freeze lossy FP16 logits,
BF16 forward narrowing and experimental batch backward opt-ins off; only
existing dedicated native diagnostics may exercise their narrow scope.
FP32 state and required FP32 head precision are preserved. Direct explicit
developer switches remain available, not proof of supported serving.
No arithmetic or c16.4-v1 tolerance is changed. Final promotion requires
fresh exact-prefix model, state, route and physical QR evidence on both
hosts; see DUAL_HOST_REQUALIFICATION.md.
