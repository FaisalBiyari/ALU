# GPU correctness and hardware qualification (Correction 16)

This is a correctness gate, not a speed benchmark. The earlier Correction 15
record in [BUILD.md](BUILD.md) establishes a clean build and bounded native
smoke on one four-W6800X stack. It does not certify other devices, models,
precisions, graph modes, or tensor-parallel configurations.

## Safety and prerequisites

Run only on a disposable or dedicated, non-production Linux x86-64 worker
with exclusive access to the GPUs selected for the test. Use a clean reviewed
checkout and a non-root Python 3.12 venv with compatible ROCm/TheRock, ROCm
PyTorch, vLLM 0.34.0 and Triton. Have GNU binutils and the SDK compiler available.
Do not attach a persistent private-infrastructure runner to public GitHub CI.
Use network isolation if required; offline environment flags are not a sandbox.
No credentials, production data or API keys are needed by native tests.

Record the exact approved commit, actual GPU board names, reported ISA, compute
units, VRAM, kernel/driver/SDK, PyTorch, Triton, vLLM build identity and physical
PCIe/XGMI topology. Use explicit consistent visible-device masks, established
before Python starts. Confirm that no unrelated processes use these devices.
Do not force gfx1030 code onto an unqualified architecture. A global or
per-device HSA override is permitted only on an operator-qualified compatible
device, with `--allow-hsa-override`; record the actual board and the override
rather than describing it as native automatic support.

Reuse the private Correction 15 engine and add-on wheels only if their trusted
digests, exact package sources and native build identity still match the
reviewed checkout. The new runner verifies all of these, including installed
package inventory and RECORD hashes. Recreate the disposable venv from the
trusted artifacts if there is drift or stale executable bytecode. If native
sources have changed, repeat the clean-build process in CI.md first. Never
modify or reinstall into an active production venv.

## Automated native qualification

Set VENV to the prepared, installed test venv and the two absolute local wheel
paths and trusted digests. Select an approved clean commit (not an unreviewed
moving branch). For the initial four-GPU test, reserve a four-device peer clique:

```bash
# All paths and hashes must be set to the trusted local inputs.
# Review the exact revision before setting APPROVED_COMMIT.
ALU_CI_ISOLATED_RUNNER=1 \
"$VENV/bin/python" -I scripts/run_gpu_qualification.py \
  --commit "$APPROVED_COMMIT" \
  --engine "$ENGINE_WHEEL" --engine-sha256 "$ENGINE_SHA256" \
  --addon "$ADDON_WHEEL" --addon-sha256 "$ADDON_SHA256" \
  --expected-gpus 4 --qr-tp 2 --qr-tp 4 \
  --output-dir "$HOME/alu-c16-native-$(date +%Y%m%d-%H%M%S)"
```

Use `--expected-gpus 1` without QR options for a single card. Use only the
first-visible two/four devices of a fully connected clique for each requested
QR group; run additional reserved masks to cover other cliques. For eight
compatible GPUs, `--expected-gpus 8` tests all eight individually, not a native
TP8 collective. QR is FP16 TP2/TP4 only. When baseline eager qualification is
successful, run a new output directory with the same explicit clique options
and `--qr-serialized-graph` to also exercise the opt-in graph path. Its graphs
are ordered on one stream per rank, not concurrent collectives.

The runner checks wheels, installed bytes, ABI markers and native source
identity, actual ROCm devices and peer access, plugin discovery and activation
policy. Each reference case is run in its own isolated subprocess on each
visible device, with deterministic CPU-generated inputs (seed 160034), fixed
tolerances and CPU FP64 references, except intentional rounding described
in the reference functions. It also reruns the four native validation and
four concurrency regression tests on the first visible GPU. Every requested
QR configuration must complete on all ranks. Process failures, wrong dtype
or shape, nonfinite values, numerical discrepancies, missing/incomplete
evidence, and timeouts fail the run. Fully masked attention rows require
exactly the specified negative-infinity LSE mask, not arbitrary nonfinites.

| Case | Scope |
| --- | --- |
| dense | FP16/FP32, batch 2, GQA, head dims 32–512, causal/window/softcap, all-masked rows, LSE |
| backward | FP16/FP32 dQ/dK/dV against CPU autograd |
| varlen | Ragged sequences, GQA, partial and fully masked rows |
| paged | Nonsequential pages, strided cache layouts, split-K, lengths through 32769, padded rows, cross-page append and exact whole-cache comparison |
| paged_graph | Fixed-address inputs, changing lengths and queries on serialized graph replay |
| bf16_policy | Default refusal even with force; bounded eager dense/varlen forward, finite range/exponent boundaries, dropout/capture/backward/decode rejection and exact unchanged cache after refused append |
| gdn_decode | v2/v4, four decay parameter dtype combinations, eight recurrence steps, inactive/padding slots and exact untouched-state check |
| gdn_prefill | Both chunk_h entry points, nonzero initial state, chunk tails 1/63/64/65/129, chunk states, residuals and final state |
| gemm | Skinny/small-M/mid-M, partial tiles, split factors, FP16/FP32 output contracts, unquantized GEMV, BA bias, BF16 stock-equivalent BA |
| w4a16 | Raw zero-point codes 0–15, offsets 0/1, shuffled nibble order, M=1/3/32/33/65/512, different splits, dequantized prefill, independent graph pools |
| norm_act | Gemma +1 RMSNorm, epsilon variation, fused residual and SwiGLU |
| hardware-policy | Real hardware eligibility and explicit disable precedence, without launching incompatible native code |
| QR | Exact FP16 sums and RCCL parity across cutoff/boundary payloads, fractional FP64/ordered FP16 reference, rank order, unaligned and strided inputs, BF16/oversize rejection, disable and mixed peer-policy consensus; optional ordered capture/replay; explicit experimental peer-link IPC probes |

The tolerances are predeclared in tests/gpu_correctness.py, not adjusted after
seeing a failure. A finite reference and output are mandatory, including
near-zero values. Each comparison records maximum absolute and relative error,
dtype/shape, nonfinite counts and count outside the absolute-plus-relative
bound. These are bounded test distributions, not proof for arbitrary inputs.
BF16 attention is not lossless native BF16; default policy should retain the
host implementation, especially for values outside FP16 range.

Preserve the complete private output directory: qualification.json,
preflight.json, policy.json, case JSON/log files, regression summaries,
QR logs and input-wheel digests. The runner fails fast by default. With explicit `--keep-going`, only a
recorded finite numerical assertion mismatch in an isolated native case may
continue, after the entire process group exits and the KFD process inventory
is idle. All failed cases still fail the overall run; unstarted cases are
explicitly recorded. A timeout, nonfinite result, contract failure, lost rank,
missing evidence or uncertain cleanup stops the run. A per-case deadline defaults to 600 seconds; use an explicit reviewed
`--case-timeout 900` (allowed range 60..1800 seconds) if the target needs it.
The KFD check is a conservative idle test, not proof of GPU/IPC health; do not continue after an
asynchronous HIP fault or trap.
Reset the disposable worker and discard live graph/IPC/model state before
attempting diagnostics in a new run. A killed process group is not proof
of driver/IPC cleanup. Do not relax tolerances or silently skip failed cases.

## C16-F05 targeted requalification

The host custom all-reduce graph route is withheld after the physical
report localized TP>=2 graph NaNs to that route. Build and install the
corrected engine wheel in a disposable venv; the previously verified
wheel has different Python sources and cannot prove the repair. No
manual CUSTOM_AR-disable workaround should be needed for the primary
graph tests. Preserve the prior report and evidence.

Compare the same prompts, models, settings and reference arms as the
original failure. Required retests include Qwen FP16 and GPTQ INT4 TP4
tuned FULL_DECODE_ONLY, Qwen INT4 TP2 qualification graphs, and Mistral
FP16 TP2 graphs. Check actual graph capture and replay, finite logits
and logprobs, successful requests, token-level equivalence on identical
positions, and effective collective routes on every rank. Confirm no
host custom AR, AITER custom AR or host custom QR communicator was
initialized in the graph case. Keep ordinary ALU QuickReduce off in
these graph tests, then independently recheck its explicit serialized
graph contract. Compare TP1 graph controls and FP16/INT4 TP2/TP4 eager
arms; verify the eligible eager custom AR request is preserved rather
than merely observing a passing host fallback. Repeat graph launch with
force flags and eager startup with one rank vetoing CUSTOM_AR in a
disposable group. The latter must use uniform fallback or fail startup,
never hang or submit divergent collectives. If the stack cannot provide
rank-specific controls without changing host code, report that case
blocked and preserve the CPU consensus evidence. No profiling or global
synchronization workaround may substitute for the primary test.

A clean graph-policy result does not resolve the independent backward
failure, Qwen logprob tails or BF16 host limitation. Treat all of those
as separate acceptance items.

## C16-F01 targeted backward requalification (Correction 16.2)

Build fresh matching native wheels; C15/C16 wheel bytes cannot qualify
the changed ABI. Require ATTENTION_BACKWARD_ABI and matching native source
identity. First prove default rejection of FP16 B>1 even with force.
The isolated backward worker opts into the experimental eager route only
for FP16 multi-batch comparisons; labels record that choice. Preserve the
original failing shapes and tolerances, and test every reserved GPU:
B=1/2/3/4, FP32 controls, MHA/GQA, all three gradients, strided inputs,
nondefault streams, masked rows, softcap, zero gradients and public
autograd. Repeat the original failure in fresh processes. Do not insert
synchronization between forward and backward, enable profilers or relax
tolerances. Retain failed reports; the default rejection remains until
reviewed physical acceptance. Experimental success is not a supported
training claim. BF16 backward, dropout and backward graphs remain separate
unqualified cases.

## Full vLLM serving acceptance (additional physical tests)

The native runner does NOT start vLLM or prove model-level equivalence,
host collective routing, scheduler ownership or production graph safety.
Perform these additional tests in fresh processes, one configuration at a
time. The default release candidate should leave QR graph opt-in disabled
until a separately qualified workload justifies it.

1. Establish a known-compatible host-only reference: use
   ALU_PLATFORM_COMPAT_ONLY=1 on the same local vLLM build if stock startup
   requires the platform workaround; otherwise use ALU_DISABLE=1 as an
   additional true stock comparison. Confirm no acceleration plugins/native
   routes are active in that reference. If stock cannot run, report that
   limitation, never substitute a different model or claim equivalence.
2. Use exactly the same immutable local SafeTensors model snapshot, tokenizer,
   weights, prompt token IDs, dtype, KV/cache settings, TP, scheduling options,
   seed, request ordering and graph mode for reference and active comparison.
   Record model/config/tokenizer/weight hashes or a verified immutable revision.
   Record whether host dependencies have local patches and their identities.
3. Run the versioned Qwen FP16 and GPTQ launchers with
   --profile qualification and --check-only, then actually serve using the
   same settings. Do NOT manually add the F1 workaround: it is now included
   in both wrappers. Start with context 8192 and a bounded memory budget,
   loopback, private per-run caches, an unused port and local checkpoints.
   Test readiness, actual completions and concurrent requests. Stop only the
   worker group created for that case. Preserve the full startup/exit logs.
4. Repeat with the tuned profile using a bounded context first; confirm
   FULL_DECODE_ONLY capture, capture sizes and actual replay. Exercise changed
   prompt lengths, mixed prefill/decode, single and concurrent requests,
   shared prefixes, state reuse/eviction, and long-context tails. Increase
   context in steps within available memory. Record the actual qualified
   maximum; never infer 262144 support from a smaller test.
5. Test model-level FP16 and GPTQ with fixed prompt sets, using temperature=0,
   fixed seed and explicit request parameters. Save prompt/token IDs and
   selected token logprobs (prefer teacher-forced comparison on identical
   token positions, e.g. prompt logprobs, over divergent generated histories).
   Use vLLM offline instrumentation or a reviewed bounded diagnostic in
   the identical stack for full logits and GDN recurrent-state comparison.
   Compare the same values/positions with the compatibility-only reference;
   record max error, top-k agreement, argmax agreement and nonfinite counts.
   Establish and record tolerances before running; a text-only smoke pass
   is not numerical equivalence. Investigate token divergence rather than
   treating different valid continuations as an automatic failure or pass.
6. BF16 model tests must use actual BF16 weights/activations as appropriate,
   keep ALU_ALLOW_BF16_FP16_ATTENTION=0, and establish host-safe fallback.
   The managed launcher now supports explicit --dtype bfloat16 in its
   unquantized qualification profile only. The default/versioned FP16
   configuration is unchanged. Cache dtype auto requests the host's native
   model-matched cache; inspect actual worker dtype/cache/collective/backend
   evidence. Do not silently present FP16 as BF16 qualification.
   Test QR FP16 routing and host complement on rejected sizes/dtypes; prove
   TP8 retains host collective routing where eight compatible GPUs exist.
7. In fresh processes, test ALU_DISABLE, compatibility-only, each relevant
   component disable and force-vs-disable precedence. On genuinely compatible
   boards with alternate reports, repeat the HSA override configuration and
   record policy and numerical evidence. On unsupported hardware test only
   safe inactivation/fallback without forcing a native launch. Capability
   messages and registered class names are NOT evidence of kernel execution:
   use a bounded profiler or direct instrumentation of actual native calls
   and host fallback routes, per worker. Do not publish raw profiles without
   a privacy review.
8. On a local loopback listener with an owner-only disposable API-key file,
   confirm protected inference routes reject missing/wrong keys and accept
   the correct key; verify unauthenticated health behavior separately.
   Do not expose the port to the internet, log the key, or claim all routes
   are authenticated. Keep the original tuned arguments unchanged.

### Matrix and release decisions

| Axis | Minimum requested qualification |
| --- | --- |
| Primary GPU | W6800X tested stack: all native cases on every reserved device |
| Additional boards | Each available W6800X Duo/W6800/RX 6800/6900/V620-compatible configuration only if verified hardware is available; record actual results separately |
| Precision | FP16, GPTQ INT4 and BF16 host-safe routes |
| TP | 1/2/4/8 as hardware and model head/weight/memory compatibility permit |
| Execution | Eager; tuned graph capture/replay; QR serialized graphs as explicit experimental opt-in only |
| Topology | Actual peer groups, normal and reversed ordering, unsupported peer topology rejected/fallback |
| Models | Local FP16/GPTQ Qwen snapshot; at least one standard attention model if available; exact model/config/revision recorded |
| Workloads | Single/concurrent, short/long context, mixed prefill/decode, cache/state ownership |
| Controls | Auto, compatibility-only, master and per-component disable, supported override; safe unsupported-hardware inactivation |

Use PASS, FAIL, BLOCKED or NOT TESTED for every requested matrix entry,
including the reason. A 27B FP16 model may not fit TP1 on a 32 GB GPU; use
a smaller compatible model for TP1 and explicitly distinguish the scope.
Do not force TP8 or incompatible ranks just to fill the matrix. Native
runner status native-correctness-passed covers only the reserved devices,
case inventory and explicitly requested QR configurations. It does not
establish full GDN model-state equivalence, dropout training, the retired
fully fused convolution path, unsupported-device safety under force,
production serving at maximum context, cross-device graph ownership or
performance. Report limitations rather than inferring universal support.

## Report and acceptance

Submit a private Markdown summary with:
- reviewed commit/tree, wheel and native source identities, dependency/build
  versions and hardware/topology evidence;
- exact commands, requested/effective environment switches (redacted),
  case and matrix outcomes, elapsed time, error metrics and nonfinite counts;
- real native dispatch and host fallback evidence, model comparison results,
  graph and authentication observations;
- failure reproductions, proposed repairs, untouched baseline results, and
  all untested/blocked cases with reasons.

Include the private machine-readable results and relevant logs for review.
Do not commit results containing local paths, credentials, internal network
details, device identifiers or private model information. Keep the source
tree and existing releases unchanged during qualification. Acceptance is a
review decision; no automated status or single-board result authorizes
public release. Correction 17 covers performance separately.


## Correction 16.3: automated serving API matrix

The example `tests/serving_matrix.example.json` contains 14 matched model/TP/
execution cells, including the original F05 reproductions, and targeted
component/master and matched host batch-invariant controls. Replace placeholder local paths and digest
inventories in a private copy outside the checkout. Every exposed model
file (including config, tokenizer, weight shards and index) must appear in
the inventory with its actual SHA-256. For example, generate each inventory
from a trusted immutable local snapshot with Python's hashlib.file_digest;
review the model, never enable remote code, and seal the resulting plan
with sha256sum before execution. Hashes are checked before and after each
arm; an exclusive trusted worker and immutable snapshots remain prerequisites.

```bash
ALU_CI_ISOLATED_RUNNER=1 \
"$VENV/bin/python" -I scripts/run_serving_matrix.py \
  --commit "$APPROVED_COMMIT" \
  --plan "$PRIVATE_PLAN" --plan-sha256 "$PLAN_SHA256" \
  --engine "$ENGINE_WHEEL" --engine-sha256 "$ENGINE_SHA256" \
  --addon "$ADDON_WHEEL" --addon-sha256 "$ADDON_SHA256" \
  --expected-gpus 4 \
  --output-dir "$HOME/alu-c16-serve-$(date +%Y%m%d-%H%M%S)"
```

The matrix uses the managed launcher for FP16 and GPTQ, including the
existing tuned Qwen arguments and graph custom-AR restriction. Every arm
gets a fresh process group, owner-only random key, loopback port and caches.
It tests missing/wrong keys on protected inference and model routes, correct
authentication, unauthenticated health, deterministic greedy completions, exact output token IDs,
prompt-token logprobs, warm repeats and three concurrent requests. It uses
identical tokenized prompts in each matched arm, truncating to the explicit
context budget and recording lengths. It stops on startup, request or teardown
failure (retain logs and reset before another run); clean deterministic token
divergence is recorded as failure without hiding subsequent completed cells.
Insufficient GPU reservation or peer clique is BLOCKED, not a pass. The
top-level matrix never passes if any requested cell failed or is blocked.
The KFD inventory must be readable and idle between cells; use a disposable
exclusive VM, not a shared production host. No unrelated GPU process is killed.

The active/compatibility-only comparison is NOT a stock comparison. Master
disable is separately requested; actual stock dispatch must be reviewed.
Reports include exact commands, requested switches, per-request token IDs,
chosen-token logprobs, error counts, timing context and per-arm logs. Compare
aligned prompt positions even when generated histories diverge; compare
generated logprobs only for identical histories. Correction 16.4 now
enforces the frozen policy in scripts/model_numerics.py both per request
and pooled: mean absolute chosen-token logprob delta <=0.01 nats, maximum
<=0.5 nats, and fraction above 0.1 nats <=1%; no token/finish divergence.
Both prompt and generated histories must provide aligned finite evidence.
The prior 2.05/2.51-nat tails fail this gate. These are provisional
conservative qualification bounds, not universal hardware tolerances; do
not loosen them after observing results. Worst prompt positions are recorded
with actual token IDs and per-arm values. Ordinary repeat/concurrent requests
use the same bounds; the matched invariant-mode arms require exact values
and tokens both within each arm and between the invariant references.
If the host cannot provide invariant mode on ROCm, record it as BLOCKED
after review, never as PASS. Token equality and these bounded gates are
not full-logit equivalence. A successful API regression does not certify
actual native routes, graph replay, recurrence, BF16, long-context maximum
or performance. The host must support the specified vLLM token-ID and
prompt-logprob response contract; missing evidence fails rather than being
silently substituted with retokenized text.
Use repeated `--cell ID` to run a reviewed subset in a fresh output directory
(after resetting the isolated worker when required). Unselected cells remain
NOT TESTED and the result is explicitly not a full-matrix pass. This is the
safe way to resume after a fatal failure without rerunning unrelated cells.
The server must echo exact prompt token IDs for positional alignment; verify
the target host's API contract. Request and whole-arm deadlines are bounded.
Keep all outputs private. No result or wheel is published by either runner.


## Correction 16.4: bounded offline full-logit qualification

Run the separate eager-only offline diagnostic for the FP16 and GPTQ
qualification cells. It uses the host LLM API with logprobs_mode=raw_logits
and max_logprobs=-1, requesting every vocabulary token for two generated
steps (bounded to 300000 vocabulary entries and three distinct prefixes).
It verifies the effective host configuration and complete finite vectors,
including exact token identities. This API is documented by vLLM; verify
the specific installed 0.34.0 build's response contract on the target.
No server or host-file patch is used. It deliberately disables prefix caching
to compare identical inputs independent of cached rows. It is not a tuned
graph test or direct model-state capture.

```bash
ALU_CI_ISOLATED_RUNNER=1 \
"$VENV/bin/python" -I scripts/run_full_logit_qualification.py \
  --commit "$APPROVED_COMMIT" --plan "$PRIVATE_PLAN" --plan-sha256 "$PLAN_SHA256" \
  --cell S01 --arm logits-disabled --arm gemm-disabled \
  --engine "$ENGINE_WHEEL" --engine-sha256 "$ENGINE_SHA256" \
  --addon "$ADDON_WHEEL" --addon-sha256 "$ADDON_SHA256" \
  --host-wheel "$HOST_WHEEL" --host-wheel-sha256 "$HOST_SHA256" \
  --expected-gpus 4 --output-dir "$HOME/alu-c16-logits-$(date +%Y%m%d-%H%M%S)"
```

Repeat with S02 for GPTQ and the other approved component ablations.
For a worst teacher-forced position p from the serving report, use its
actual prompt token IDs up to but excluding p as the prefix. Seal a private
JSON file containing model_fingerprint (the canonical plan file-digest
inventory hash) and prompts (three distinct named token ID arrays, each
within the diagnostic context bound). Supply --prompt-file and its trusted
--prompt-sha256 to reproduce the affected context. The default short corpus
does not reproduce every earlier outlier. Record the original request,
position and chosen token ID in the private report. Do not choose new
tolerances after viewing results.

Every arm runs fresh, singleton, batched, reversed and repeated inputs.
Compare raw and normalized full vectors: maximum absolute difference <=0.5,
mean <=0.05, top-10 overlap >=80%, exact argmax and generated-token agreement.
Invariant-mode arms require exact full vectors. After a generated token
diverges, subsequent logits are not aligned and the comparison fails.
These predeclared provisional bounds are diagnostic release-candidate gates,
not proof of accuracy for arbitrary models. Keep raw evidence private;
the host may refuse full logits or invariant mode, in which case record the
limitation and do not claim success. No tolerance is relaxed.

The extended native GDN recurrence case covers 32 steps, reordered batches,
slot reuse and independent singleton outputs/states. It is not proof of
Qwen layer-level convolution/recurrent cache equivalence. For physical
acceptance, use reviewed target-stack instrumentation (separate from the
primary uninstrumented run) to capture corresponding layer states by logical
sequence and layer, not physical cache-slot number. Compare prefill state,
each teacher-forced decode step, convolution state, slot reuse/eviction,
and unchanged unrelated slots; record actual route per worker. Host/model
state instrumentation and actual graph replay remain required. No source
gate or CPU fixture substitutes for those observations.


For externally instrumented model-state captures, use
`scripts/compare_model_state.py`. Seal the JSON state plan before capture:
schema=1, full commit, model_fingerprint, stack_fingerprint,
engine_sha256, addon_sha256, instrumentation_sha256, tp, and records
(object keyed by safe record ID). Each record declares rank, layer,
sequence (logical ID), phase (prefill/decode/reuse/untouched-before/
untouched-after), step, kind (recurrent/convolution), shape, dtype
(original float16/float32/bfloat16), prefix_sha256 (exact logical input
history digest), unchanged_from (null except untouched-after, which names
the matching before record). Cover all ranks and both kinds in every phase.
Each arm's private directory must contain only manifest.json with schema=1,
arm=compat or active, plan_sha256, records (ID to file SHA-256) and
ID.f32le files (logical row-major IEEE float32, little endian; conversion
from FP16/BF16 is exact). Instrumentation must capture the actual states
and align their logical identities; the comparator cannot prove the origin
of supplied values. Check source, stack, instrumentation and actual routes
during review. No pickle or arbitrary executable artifacts are loaded.

```bash
"$VENV/bin/python" -I scripts/compare_model_state.py \
  --plan "$STATE_PLAN" --plan-sha256 "$STATE_PLAN_SHA256" \
  --reference "$COMPAT_STATE_DIR" --active "$ACTIVE_STATE_DIR" \
  --report "$PRIVATE_STATE_REPORT"
```

The comparator rejects missing/extra records, wrong bytes/shape, nonfinite
values, and insufficient phase/rank coverage. It uses the existing native
recurrence tolerance (atol 0.00005, rtol 0.003) and a provisional FP16
convolution tolerance (atol 0.002, rtol 0.01), with zero tolerance for
untouched state within each arm. No whole-model claim follows from a
partial logical inventory. Keep the sealed plan and raw captures private.

## Correction 16.5: F06 BF16 host qualification and scope

The S05 and S06 cells repeat the Mistral D=128 TP2 BF16 eager/graph cases
using the same sealed local model snapshot as its FP16 controls, provided
that snapshot is BF16-capable. Verify actual checkpoint tensor dtypes and
resolved BF16 model and KV cache dtype from host/worker evidence; the
requested CLI dtype and cache auto are not proof. Inspect that the host
owns attention, QuickReduce and custom AR are off, and no BF16-to-FP16
narrowing is enabled. No tuned or GPTQ BF16 cell is implied. Test optional
TP1 separately with a reviewed plan to distinguish collective effects.
The offline full-logit diagnostic also retains the explicitly requested
model dtype and rejects a resolved model dtype mismatch.

Run these cells independently after reviewing/resetting the isolated VM.
On startup failure, the runner terminates the run even if the known Triton
LDS signature matches and teardown is clean. It records only a
blocked-candidate, never a pass. To reproduce the other arm independently,
use --cell S05 --bf16-arm active (or compat); repeat for S06 with separate
private output directories. Single-arm API success is not matched
qualification. Compare exact failures only after checking matched plan,
wheel hashes, stack, GPU identity, dtype, route and logs. Other failures,
timeouts, lost ranks, unsafe cleanup, missing telemetry or unexpected
resource requirements are unclassified failures, not known F06. Never
continue a failed worker or loosen the numerical limits to force a pass.
A host stack/tile repair may be evaluated later as a distinct qualification
configuration; it is not part of this correction.


## Correction 16.5.1: precision-specific LDS host qualification

Prefer FP16 on gfx1030: native FP16 arithmetic is the production path;
BF16 matrix arithmetic is emulated on this hardware. Approximately
2 tokens/s BF16 decode has been observed by the operator on the local
stack; this is not a portable benchmark or guaranteed rate. LDS tiling
addresses resource usage, not BF16 emulation overhead.

Recover the original F06 traceback, failing kernel, device properties
and compiler metadata. The prior report establishes the 81920/65536
resource error, not the exact source location. The reviewed unified
attention function selects both 2D and split-K tiles. The LDS host
variant caps both at 16 and sets num_stages=1 without changing operand
precision or the attention kernel arithmetic. The reducer uses the
same decode tile. See BUILD.md for the pinned host build. If the trace
identifies another kernel, investigate it separately. No global Triton
hook or installed host edits are used.

Install matching corrected ALU wheels in the separate host qualification
venv. Use the existing serving matrix command with additional options
such as:

```bash
--cell S08e --cell S08g --lds-fp16 \
--host-wheel "$LDS_HOST_WHEEL" --host-wheel-sha256 "$HOST_SHA256"
```

These options require explicitly selected unquantized qualification cells
with exactly the matched compat/active arms. If necessary, create a sealed
private plan with only those arms for the selected FP16 cells.
For the BF16 compatibility check use S05/S06 and --lds-bf16 instead.
Both flags select the matching host TRITON_ATTN route; no implicit cast.
Both arms use the same verified LDS host variant. Neither arm is an
unmodified stock reference. The runner verifies installed host package
bytes and requires a matching dtype/rank/device/head-width/mode/tile/stage
launch marker on every TP rank. The C16.8 host build is required. Inspect every rank and actual dtype/cache/backend, graph
replay and compiled LDS bytes. A marker is not measured LDS consumption.
Use the original unmodified host in a separate baseline with --host-wheel
and --host-wheel-sha256 and neither LDS flag. Preserve failed logs, reset
after failure and do not retry within a process.

Repeat full-logit qualification with the same precision and host wheel
options for S08e (FP16) and S05 (BF16). Add the local Gemma 4 31B snapshot
in a sealed private plan, testing FP16 native ALU, host baseline and
LDS-aware host FP16 separately. Include BF16 only as a compatibility
check. Test the D256 sliding-window and D512 full-attention paths, with
TP as supported by model layout and memory. Compare the matching
precision's host paged attention to an independent FP64 oracle on
ragged/GQA, prefill, single/multi-token split-K, 2D decode, block/tile
boundaries, partial pages and sliding windows. For BF16 include
finite, well-conditioned values outside FP16's range. Record actual
compiled LDS, numerical gates and dtype-specific decode speed. Do not
loosen thresholds. Measure performance relative to each same-dtype
baseline; BF16 compatibility is not a claim of native BF16 performance.


## Correction 16.8: Gemma-specific matrix and resource evidence

Use `tests/gemma_serving_matrix.example.json` as a template, replacing
all placeholder paths and hashes with the complete sealed local model
inventory. The six cells cover text-only Gemma 4 31B FP16 TP2/TP4 eager
and graph, plus BF16 TP4 eager and graph. TP2 is a capacity/compatibility
test, not a promise that the model fits. With an LDS flag, the declared
`lds_head_sizes` requires D256 and D512 markers on each rank. No LDS flag
means that this field is not an assertion that the host LDS path ran.
A marker proves selection of a launch configuration, not successful
kernel execution, graph replay or compiler-allocated LDS.

Run the unmodified-host baseline and native FP16 separately from the
LDS host wheel. If a compat arm cannot start, record its full traceback,
reset the process group and run the same sealed cell independently with
`--single-arm active` (or `--single-arm compat` for the reference).
This is allowed only for one selected unquantized qualification cell;
its result is not a matched comparison. The existing BF16-only option
remains supported. For an LDS comparison, run both matched arms with
`--lds-fp16` or `--lds-bf16` and the verified v3 host wheel. Record actual
prefill/decode routes, compiled LDS, graph replay and all numerical
receipts. Use both W6800X/Infinity Fabric and V620/PCIe hosts in the final
physical campaign. Keep FP16 primary and BF16 secondary. A compatibility
veto in QuickReduce's prepare vote is already recoverable on consensus;
obtain the full failing Gemma traceback before attributing that message
to a particular operation. Do not weaken collective or numeric gates.

## Correction 16.7: reliable isolated qualification

The C16.6 physical campaign required import, IPC-path and port-drain
workarounds. These are now handled by the qualification source. Use the
reviewed checkout and the target prepared venv's `python -I`; no .pth file,
runpy bootstrap, sitecustomize, symlink shortcut, or supplemental runner is
needed for the corrected entry point. Do not reuse the prior campaign's
shim-modified venvs. Set ALU_CI_ISOLATED_RUNNER=1 only after reserving the
whole host/VM and stopping other workloads. The runner checks this before
stack inspection, Git inspection or output creation, derives SDK loader
paths from the target venv, and carries the validated marker to workers.
Local tokenization runs in a separate SDK-prepared child with offline and
no-remote-code settings.

Keep the evidence output directory as long/descriptive as needed. Each
serving, native, preflight, tokenizer and offline-logit worker uses a fresh
real owner-only /tmp/alu-ipc-* directory for TMPDIR and
VLLM_RPC_BASE_PATH; the pinned host appends a UUID to the latter.
The real root is checked against a 48-byte budget, leaving room within
Linux's 107-byte UNIX socket pathname limit. Compiler caches and
persistent logs/results remain in the requested private evidence
directory; large build and install staging uses that filesystem too.
Review each ipc.json receipt. Only an empty scratch directory is removed
after normal verified completion. Failed or nonempty scratch is retained
at the recorded private path. Copy necessary scratch evidence back to the
private report and remove it manually only after checking that no worker
uses it. Do not sweep unrelated /tmp directories or foreign PIDs.

The serving runner uses a bounded loopback bind/listen probe with
SO_REUSEADDR, never SO_REUSEPORT, before startup and after teardown. It
allows up to 150 seconds for address reuse, without accepting a live
listener. The probe is not a reservation across exec. An isolated host,
fresh authenticated readiness and owned process-group termination are
still required. Concurrent request threads are joined after server
termination. KFD clients must disappear before another worker starts.
A surviving group, unavailable KFD inventory, remaining clients or
unavailable port is a failed gate; reset/review before reuse. Do not
weaken these checks to continue a failed worker.

Per-arm result.json, server.log and ipc.json remain in the evidence
directory on failure. Credentials are created owner-only and the
controller-created key file is removed on ordinary teardown, including
setup/startup errors. Preserve private logs (they may contain sensitive
host or workload details); do not publish them. Log hashes are recorded
after verified teardown, otherwise logs are marked unsealed. Primary
error and teardown error are separate fields. SIGKILL/power loss cannot
guarantee finalization: inspect existing receipts and reset manually.
A cold tuned graph startup can take more than 900 seconds; use the
existing --startup-timeout 2400 if required and record it. The default
serving settings and numerical gates are unchanged.

The next dual-host verification must run the unmodified corrected
launcher and clean build/install workflow with no private import shim,
use a deliberately deep evidence directory, demonstrate sequential
authenticated arm reuse, and preserve evidence of a controlled failed
startup. Test both W6800X and V620 independently. These harness changes
do not qualify the LDS build, fix Qwen/Gemma model-level numerics, or
change QuickReduce topology policy.


## Correction 16.9: F06/F11 targeted dual-host acceptance

Retain three distinct host environments with hash-verified wheels:
unmodified pinned host, guard-only host and LDS v4 host. In the clean
guard-only host environment repeat S09g2 with
`--cell S09g2 --rocm-host-compat --host-wheel "$GUARD_HOST_WHEEL"
--host-wheel-sha256 "$GUARD_HOST_SHA256"` alongside the usual runner
arguments. Preserve the original unmodified-host failure separately.
Verify the master-disabled arm still sets ALU_DISABLE=1 and ALU_FORCE=1,
selects stock ROCm platform/communicator, registers no ALU acceleration,
does not import CUDA-only CUTLASS router modules, and captures/replays
graphs with finite correct results. Both matching arms and all declared
controls must finish, including the final master-disabled arm. Do not
claim that the guard-only host is byte-identical stock. No disabling
graph capture or all JIT warmup to pass F06.

For F11, recover the original complete traceback and compiler kernel name.
The pinned plan's S07e now declares D128 evidence. Use
`--cell S07e --lds-fp16 --host-wheel "$LDS_HOST_WHEEL"
--host-wheel-sha256 "$LDS_HOST_SHA256"` in the separate LDS host v4
environment. The four arms are ordinary compat/active and invariant
compat/active; compare only the latter two with each other for strict
invariance. Both invariant arms must demonstrate VLLM_BATCH_INVARIANT=1,
no native ALU acceleration, 2D fixed attention tile 16 and fixed FP16 mm
on every rank. Per-rank markers are mandatory, but are not resource
measurements or proof of actual batched execution. In ordinary arms,
invariant markers must not occur. Keep the normal and invariant
comparison results separate; no cross-mode bitwise expectation.

In addition to the serving battery, use direct host kernel probes
with fixed seeded inputs and independent FP64 reference: D128 causal
paged attention across single/batched/reordered/ragged requests,
different sequence lengths and block boundaries; persistent FP16 mm
and bmm including M=1/2/7/31/32/33/65, N/K tile boundaries, bias,
noncontiguous inputs and real model projection shapes. Compare the
same logical rows exactly across batch shapes/order, including signed
zeros and finite checks, and record independent reference errors.
Collect actual compiled LDS and kernel identity (including any
remaining FP32/BF16 or other invariant kernels); verify actual batched
scheduling and no hidden non-invariant fallback. If another kernel
still exceeds LDS, preserve its traceback and block acceptance rather
than masking the error. Once C16.10 memory-safe capture is available,
repeat the full-logit invariant pair with matching explicit arms and
the same host digest. Physical exactness and F06 graph evidence are
required separately on the W6800X/XGMI and V620/PCIe qualification hosts.


## Correction 16.10: memory-bounded full logits and actual model-state evidence

C16.6-F13 reported a 7.58 GiB allocation failure. The earlier runner
already isolated each arm in a fresh process and checked KFD idleness;
the report does not establish the exact failing allocator call. The
revised diagnostic independently limits the profiling envelope and checks
physical VRAM release. It does not alter production serving parameters.

Use a trusted host wheel and digest as well as the engine and add-on
wheel digests. The offline runner uses three distinct prefixes, two
greedy generated tokens, and the complete raw vocabulary (at most
300000 entries). Prefix and extensible KV caching are disabled. Its
default `--capture-max-batched-tokens 512` may be explicitly changed
within 32..2048, the sealed cell's limit, and the bounded context
capacity. The combined exact prefixes must fit; none is silently
truncated. The model context is reduced to the necessary bounded
diagnostic length. Reserve at least 1 GiB plus 32 bytes per vocabulary
entry per batched token outside the memory-utilization envelope. This
is a conservative budgeting estimate, not a measured allocation peak
or guarantee of successful startup. The runner verifies the resolved
host dtype, model length, scheduler, cache, TP and memory settings.
Use a new output directory for each attempt, not a retry within the
same worker. Do not automatically reduce precision, change host
variants or skip failed arms.

The whole isolated VM must expose readable AMD DRM VRAM telemetry for
exactly the reserved GPU inventory. KFD must be idle; each device must
initially use at most 1 GiB. Before/after arms require three consecutive
observations within 128 MiB of the original idle level, also at most
1 GiB. The controller waits at most 150 seconds for drain; absent or
inconsistent telemetry, a worker failure, or incomplete release
blocks further work. Keep the receipts. Do not forcibly reset a GPU
or kill unrelated processes to obtain a pass.

### Independently captured arms

The normal paired command still works, with the new host-wheel
arguments. If one arm fails, successful earlier captures are retained.
For independent captures, choose an explicit common `--capture-gmu`
within the calculated bound (lowering it cannot guarantee capacity).
Use exactly the same reviewed cell, host, wheels, token budget and
prefixes for every arm. Repeat the following with ARM set to compat,
active, or one explicitly approved control, and a fresh OUTPUT each time:

```bash
ALU_CI_ISOLATED_RUNNER=1 \
"$VENV/bin/python" -I scripts/run_full_logit_qualification.py \
  --commit "$APPROVED_COMMIT" --plan "$PRIVATE_PLAN" --plan-sha256 "$PLAN_SHA256" \
  --cell S01 --capture-arm "$ARM" --capture-gmu "$COMMON_GMU" \
  --capture-max-batched-tokens "$TOKEN_BUDGET" \
  --engine "$ENGINE_WHEEL" --engine-sha256 "$ENGINE_SHA256" \
  --addon "$ADDON_WHEEL" --addon-sha256 "$ADDON_SHA256" \
  --host-wheel "$HOST_WHEEL" --host-wheel-sha256 "$HOST_SHA256" \
  --expected-gpus 4 --output-dir "$OUTPUT"
```

Include the appropriate LDS/guard-host options if that exact host
variant is under qualification. Keep the sealed per-arm capture.json,
result.json, release.json, ipc.json, worker.log, and probe directory
when present. A single capture is not a paired pass. CPU-only comparison
accepts separately retained arms and rejects mismatched commit, plan,
model, host identity, stack, wheel digests, masks, precision, envelope,
prefixes or probe scope. Obtain both receipt hashes from trusted private
evidence, not from an untrusted manifest alone.

```bash
"$VENV/bin/python" -I scripts/run_full_logit_qualification.py --compare-captures \
  --reference "$REFERENCE_CAPTURE" --reference-sha256 "$REFERENCE_SHA256" \
  --active "$ACTIVE_CAPTURE" --active-sha256 "$ACTIVE_SHA256" \
  --report "$NEW_COMPARISON_REPORT"
```

Compare one pair at a time; a matched pair includes self-comparisons
against singleton outputs, not merely active/compat agreement. Independent
CPU comparison repeats the same verified-host variant and launch-evidence
checks used when sealing a capture. For LDS, the hashed worker log must
contain every required rank/head-size observation at the requested precision;
LDS invariant arms additionally require the fixed GEMM observation on every
TP rank. Missing evidence or a substituted host variant fails review even
if the captured vectors match exactly. These are launch-policy observations,
not proof of device completion or whole-model qualification. The cleanup
receipt must also contain nonempty, valid per-device VRAM telemetry and the
frozen drain tolerance. New capture contexts bind the exact reserved GPU
count; older receipts must cover at least the sealed TP. Missing devices,
invalid telemetry, incomplete drain samples or unsuccessful worker exit
cannot be accepted as cleanup evidence. For
invariance compare invariant-compat only with invariant-active. Keep
W6800X/XGMI and V620/PCIe results separate; do not use one host's
capture as the other's reference. Hardware identity fingerprints,
logits, prompt IDs, and model states are private qualification evidence.

### Reproduce rare Qwen and Gemma numerical discrepancies

Derive teacher-forced prefixes from the exact failing serving result,
rather than re-tokenizing prompt text or replaying only the generated
answer. The original serving plan, matrix summary and both arm result
digests must be approved. For a prompt position p the diagnostic input
is exactly the first p token IDs, and the target is the token at p.
The tool records its original chosen-token log probabilities.

```bash
"$VENV/bin/python" -I scripts/make_logit_prefixes.py \
  --matrix "$MATRIX_JSON" --matrix-sha256 "$MATRIX_SHA256" \
  --plan "$SOURCE_PLAN" --plan-sha256 "$SOURCE_PLAN_SHA256" \
  --cell "$SOURCE_CELL" --reference-arm "$REFERENCE_ARM" --active-arm "$CANDIDATE_ARM" \
  --reference-sha256 "$REFERENCE_RESULT_SHA256" --active-sha256 "$CANDIDATE_RESULT_SHA256" \
  --max-batched-tokens "$TOKEN_BUDGET" --output "$NEW_PREFIX_JSON"
```

The default selects three distinct exact prefixes with the largest
observed differences across the complete matched source request inventory.
To choose a specific set, repeat `--position request@position` exactly three
times; explicit matched positions can also be recovered from partial failed
arms with verified startup and teardown. The requested positions are kept in
the supplied order. The source matrix must match the original plan, frozen
policy, model, requested precision and arm controls. Both histories must
contain exact integer token IDs and valid teacher-forced log probabilities.
For new matrix runs the prompt inventory and completed arm result hashes
are also recorded in the matrix; retain the sealed prompt file. Historical
results may instead use independently approved arm digests and the original
matrix prompt lengths and repetition histories. JSON digests are verified
against the bounded bytes actually parsed; duplicate keys, nonfinite
numbers and redirected final file components are rejected. The prefix
metadata itself is revalidated when captured or compared. This is a
diagnostic reproduction, not a new numerical or physical qualification. For Gemma's
within-arm concurrency issue use the same reference/candidate arm
and add `--self-concurrent`; it uses the original singleton/concurrent
short, math and code requests. If the prefixes exceed the bounded
budget, choose reviewed positions that fit or record the limitation.
Pass the new JSON as `--prompt-file` with its trusted
`--prompt-sha256` to the offline runner, using a compatible eager cell
for the same exact model. The capture comparison reports the target
token's raw logit, normalized log probability and vocabulary rank
even if it is not the generated token. Compare the original and
reproduced errors; a short eager reproduction is not proof of tuned
graph equivalence.

On both hosts run FP16 Qwen first, then the GPTQ Qwen model with the
same precision and quantization convention as the source failure.
Use approved component controls (LM-head logits, GEMM, GDN prefill
and decode, attention, normalization, QR and other declared controls)
without changing thresholds or combining multiple changes to hide a
failure. For Gemma compare actual singleton/batch behavior within
each arm as well as between arms. An ablation correlation is not a
root-cause proof; record the earliest divergent stage and reproduce
it independently before changing the kernel.

### Separate scheduler and GDN state diagnostic

Start with uninstrumented full-logit pairs. Repeat the exact capture
with `--observe-schedule` in new output directories to verify actual
co-scheduling on every TP rank. For Qwen additionally repeat
`--gdn-layer INDEX` for one or two verified GDN layer indices
(the option also enables scheduler observation). The pinned host
worker extension installs instance-only hooks after engine warmup,
without modifying installed files or production plugins. It checks
actual request IDs, input token positions, prefill and decode history,
actual rank scheduling, and GDN metadata/cache slot identities.
Only eager non-speculative execution with full initial prefill,
one subsequent decode, no padded or chunked batches, and supported
host GDN cache layout is accepted by the probe. Missing hooks,
unrecognized metadata, or missing rank evidence fail closed.
Reverse submission is not proof of reverse execution: inspect the
recorded actual order.

For each selected layer and rank capture convolution and recurrent
states using logical sequence and input history, not physical slot
number. Record actual physical reuse and before/after snapshots
of previously initialized untouched slots. Require observed reuse
and untouched evidence for both state kinds on every selected
rank/layer. Compare within arms against singleton and across arms
against the matched reference. Reject unaligned histories and
nonfinite states; require byte-exact untouched state. Capture files
are finite little-endian float32 arrays (exact for FP16/BF16 source
values), with original dtype and shape, bounded to 32 MiB per record,
512 MiB total per arm, and hashed per-rank manifests bound into the
capture receipt. No arbitrary file loading or executable payload.
Existing externally supplied state-plan comparison remains available.

The synchronized probe can perturb timing and mask a race; compare
its results separately from the uninstrumented run and do not
combine the two receipt scopes. This is bounded selected-layer
eager state qualification, not a complete model-state, CUDA graph,
concurrent serving, or performance proof. The pinned host API and
GPU hooks still require physical validation. Retain the c16.4-v1
thresholds unchanged, including exact invariant comparisons.

## Correction 16.11: dual-host QuickReduce topology qualification

This source revision introduces lifecycle ABI 4. Rebuild the engine and
matching add-on in separate prepared isolated environments; do not use
the previous ABI 3 wheels or replace the historical published release.
Use the clean build workflow with `--qr-tp 0` first so the default host
predicate does not prevent obtaining a verified build on the PCIe host.
Record the actual reviewed commit, wheel SHA-256s, host wheel SHA-256,
ROCm/PyTorch versions, native module identities, visible PCI identities,
actual peer topology and mask. Verify the exact prepared host wheel
before comparing observations. A host digest alone does not identify
the physical interconnect; retain independent topology evidence.

On the W6800X/XGMI host first repeat the default host-clique tests with
no peer-link opt-in. On the V620/PCIe host use the experimental route
only, via the explicit controller option, not a persistent environment
change. Repeat on a fenced XGMI control if useful. The controller clears
inherited ALU settings, supplies the explicit route to the worker and
requires approved host wheel identity and digest for peer-link testing.

```bash
# Use the matching venv, exact reviewed commit and independently trusted
# wheel paths/digests from the clean build and approved host build.
ALU_CI_ISOLATED_RUNNER=1 \
"$VENV/bin/python" -I scripts/run_gpu_qualification.py \
  --commit "$APPROVED_COMMIT" \
  --engine "$ENGINE_WHEEL" --engine-sha256 "$ENGINE_SHA256" \
  --addon "$ADDON_WHEEL" --addon-sha256 "$ADDON_SHA256" \
  --host-wheel "$HOST_WHEEL" --host-wheel-sha256 "$HOST_SHA256" \
  --expected-gpus 4 --qr-tp 2 --qr-tp 4 \
  --output-dir "$NEW_PRIVATE_OUTPUT"
```

Add `--qr-peer-link` to the command for the experimental run; do not
supply it to the default control. Use a fresh output directory. Test
both normal and reversed rank/device mapping, and reserve separate
approved masks for additional TP2 cliques if required. Once eager is
accepted on a topology, repeat independently with `--qr-serialized-graph`.
No concurrent replay is implied. The QR worker uses the same bounded
case timeout as other native workers. On a timeout, device error,
uncertain IPC cleanup or failed test, retain the evidence and reset the
disposable worker before another run; do not automatically retry with
a weakened check or kill unrelated processes.

The smoke tests use the actual native peer-mode flag and successful probe
rounds, unique selected PCI identities, 24 exact integer FP16/RCCL cases,
six fractional seeded CPU-reference and RCCL cases, two reduction modes,
changing tile counts and parity, boundary payloads, unaligned/strided
inputs, one-rank disable and mixed policy rejection. The fractional
vectors are exactly representable FP16 values on a binary grid with
bounded magnitude. For QR require exact ordered half-rounded additions,
and for each output from QR and RCCL independently enforce the FP64
forward-error bound gamma_(world-1) times the sum of absolute inputs,
where u=2^-11 and gamma_k=k*u/(1-k*u). This allows different legitimate
RCCL reduction trees; do not demand bit equality for general fractional
inputs or infer FP32 accumulation from it. The controlled exact integer
cases do require equality with RCCL. No existing model-level thresholds
are changed.

The controller requires complete per-rank route, probe, GPU identity
and test-count receipts, finite numerical metrics and positive bounded
latency observations. The optional graph run verifies ten exact shape/
replay outputs and independent probe evidence for its fresh communicator.
Experimental smoke also tests no-opt-in behavior against the original
host predicate: record rejected or host-clique without claiming a bypass.
If actual V620 topology is rejected by HIP or the mapped visibility
probe, keep QuickReduce off and preserve the precise blocker. Never
override the blocker merely because raw peer-copy tests pass.

Save the private qualification JSON, QR step JSON and logs, build/ABI
receipts and physical topology evidence. The per-size timing samples
(32 calls after warmup, every rank, QR and RCCL) are smoke observations,
not a performance gate, production threshold tuner or evidence that
the new route is faster. Record any slowdown and defer tuning to
Correction 17 after correctness.

Further physical acceptance requires actual GPU-originated peer access
and compiler/system-scope ordering inspection, disposable IPC failure
injection (including partial import and lost rank), sustained changing
payloads and replay, verified wrong-device/restricted-visibility rejection,
and a real isolated vLLM FP16/GPTQ TP2/TP4 serving comparison with the
same host/model/settings, including explicit QR-disabled controls and
actual route review. The standalone smoke alone does not prove model
logits, real vLLM teardown order or performance. The existing sealed
serving/full-logit matrix scrubs inherited ALU overrides; do not assume
it has opted into the new path. Add reviewed explicit matched QR route
controls before claiming model-level PCIe qualification. Keep all raw
evidence private. No automatic production enablement or publication.

## Correction 16.12: consolidated dual-host campaign

Use [DUAL_HOST_REQUALIFICATION.md](DUAL_HOST_REQUALIFICATION.md) for the
sealed per-host plan generator, exact native/serving/logit/state sequence,
extended QR stress and lifecycle checks, explicit host variant separation,
precision freeze, failure containment, and private report inventory.
The physical campaign and review are still outstanding; no source-only or
CPU regression result clears them.
