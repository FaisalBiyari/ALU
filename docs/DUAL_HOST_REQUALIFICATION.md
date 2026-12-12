# Correction 16.12: final precision policy and dual-host qualification

**Status: implementation/CPU qualification candidate; physical evidence pending.**
This is a private campaign procedure, not a claim that the latest revision
passed any native build, model or performance gate. Do not publish a wheel
or promote an experimental route from a synthetic test or a previous ABI.

## Scope and release policy

Reserve two independent disposable four-device environments: W6800X/XGMI and
V620/PCIe. Verify actual PCI identities, link topology, direction-specific
P2P access, reported architecture, firmware, kernel, ROCm/TheRock, PyTorch,
Triton and vLLM. Do not infer topology from product name or from one peer-copy
success. Run sequentially on each host with no other GPU clients. Reset only
the reserved worker after a fatal device/IPC failure, timeout, uncertain
cleanup or lost rank; never kill unrelated workloads, change ACS/IOMMU or
force incompatible devices to obtain a pass. Do not install into production.

| Precision / route | C16.12 policy |
| --- | --- |
| FP16 | Primary compute target; preserve documented FP32 intermediate/state/accumulation contracts |
| GPTQ INT4 | FP16 activations/output; exact host zero convention, no reinterpretation |
| FP32 logits | Host FP32 implementation when required; no FP16-rounded substitution |
| FP16 backward batch >1 | Withheld by default; isolated explicit numerical test only |
| BF16 | Secondary actual host compatibility; no silent FP16 casts; cache auto must be verified physically |
| BF16 attention narrowing | Explicit bounded direct forward diagnostic only, never normal serving qualification |
| QR | FP16 TP2/TP4, <=327680 bytes; default host clique, experimental peer link only in isolated qualification |
| Host custom AR | Existing eager-only policy; off in explicit QR comparisons and batch-invariant mode |
| Batch invariance | Host-owned; exact within/across invariant arms, no native acceleration or tolerance substitution |
| Force/HSA | Retain the existing operator compatibility controls; never waive precision or consensus |

The isolated qualification controller freezes ALU_ALLOW_BF16_FP16_ATTENTION,
ALU_ALLOW_FP16_LOGITS and ALU_EXPERIMENTAL_FP16_BATCH_BACKWARD to 0.
Only the dedicated native diagnostic cases may deliberately exercise their
existing bounded opt-ins. Direct developer APIs retain their explicit switches.
No tuned launch defaults, kernel precision, thresholds or existing numerical
acceptance tolerances are changed by C16.12. Do not relax c16.4-v1 after seeing
results. FP16 and GPTQ model-level failures still block their claimed scope.

## A. Seal source, environment, host and models

1. Independently approve the final full ALU commit and verify the checkout
   is clean. Record the exact tree/commit, all dependencies, build inputs and
   approved wheel digests; retain private build and install reports.
2. Prepare separate disposable, non-root Python 3.12 venvs with the pinned
   vLLM 0.34.0 host, compatible TheRock SDK and offline dependency inventory.
   Do not modify installed host files, reuse old ABI 3 native extensions or
   use a previously modified environment. Use BUILD.md and DEPLOYMENT.md.
3. Distinguish these host builds and verify their individual SHA-256s:

   - Pinned vLLM stock: built from the reviewed unmodified pinned source.
     Preflight checks exact original bytes of all three C16-patched modules,
     complete installed package bytes and approved wheel hash. The build
     receipt, not three preimages alone, establishes full stock provenance.
   - c16.9-rocm-compat-v1: guard-only with --rocm-host-compat; no LDS tuning.
   - c16.9-lds-v4: --lds-fp16 or --lds-bf16 matching the explicit dtype.
     LDS includes guard changes; never combine the flags or call it stock.

   For C16.13 or later, use the builder-generated version policy, not a
   manually exported version override. Retain each variant's version_policy
   receipt, exact wheel and installed identity, and actual ROCm stack. An
   older temporarily overridden build does not qualify the corrected builder.
   A host variant failure is evidence, not permission to replace it silently.
4. Run the native build/install with the approved commit and no QR first:

```bash
ALU_CI_ISOLATED_RUNNER=1 "$VENV/bin/python" -I scripts/run_rocm_ci.py \
  --commit "$APPROVED_COMMIT" --output-dir "$NEW_BUILD_OUTPUT" --qr-tp 0
```

   Verify all ten native modules, source identity, fresh ABI 4 QR, build
   logs, wheel RECORD/entry points and installed digests. Keep the wheels
   with the exact build receipt. Use a separately approved local host wheel.
5. Use actual reviewed local SafeTensors snapshots: Qwen3.8-27B FP16,
   corresponding GPTQ INT4, Mistral D128 and Gemma 4 31B IT. Check actual
   model config, weight dtype/quantization, tokenizer and layer inventory.
   Do not assume names or a loader's dtype request prove the model format.

```bash
"$VENV/bin/python" -I scripts/prepare_dual_host_plan.py \
  --commit "$APPROVED_COMMIT" --topology "$TOPOLOGY" \
  --qwen-fp16 "$QWEN_FP16" --qwen-int4 "$QWEN_INT4" \
  --mistral "$MISTRAL" --gemma "$GEMMA" \
  --output-dir "$NEW_PRIVATE_PLAN_DIR"
```

   TOPOLOGY is xgmi or pcie after independent physical verification.
   The CPU-only generator seals every local model file digest and the
   original matrix plus additional cells into qwen-mistral.json,
   gemma.json, qr-topology.json, and an optional qr-fenced-control.json
   on XGMI. It writes campaign.json with all tasks NOT TESTED. Compare
   model fingerprints across hosts; absolute paths can differ. Review
   all plans/hashes before execution. Keep plans and receipts outside Git.
   Do not reuse older example placeholder digests.

## B. Native correctness and distributed qualification (both hosts)

Use the rebuilt installed wheels and approved host wheel. All variables
below are explicit reviewed local paths/digests; each OUTPUT is a new
private path outside the repository. The arrays are explicit Bash options,
not strings interpreted by eval.

```bash
COMMON=(--commit "$APPROVED_COMMIT" --engine "$ENGINE_WHEEL"
  --engine-sha256 "$ENGINE_SHA256" --addon "$ADDON_WHEEL"
  --addon-sha256 "$ADDON_SHA256" --host-wheel "$HOST_WHEEL"
  --host-wheel-sha256 "$HOST_SHA256" --expected-gpus 4)
HOST_ARGS=()   # OR (--rocm-host-compat) for the verified guard-only host
QR_ARGS=()     # OR (--qr-peer-link) for the experimental PCIe run
ALU_CI_ISOLATED_RUNNER=1 "$VENV/bin/python" -I scripts/run_gpu_qualification.py \
  "${COMMON[@]}" "${HOST_ARGS[@]}" "${QR_ARGS[@]}" \
  --qr-tp 2 --qr-tp 4 --qr-extended --output-dir "$NEW_NATIVE_OUTPUT"
```

Run all eleven native cases per reserved GPU (44 per host; 88 total),
plus the independent native/concurrency regression suite and hardware
policy checks. Retain all numerical comparison records, not only counts.
Repeat the original FP16 backward failing shapes on every GPU and the
supplemental B1/2/3/4, D, FP32-control, gradient, mask, stride and stream
matrix previously executed by the operator (preserve the original
1,120-test campaign parameters and raw results where available; no claim
that the eleven-case runner alone reproduces all of those cases).
Record any missing prior script as BLOCKED; rebuild an equivalent reviewed
inventory before claiming the same coverage. No BF16 backward promotion.

Use default host-clique on XGMI and explicit peer-link on PCIe. Run
TP2/TP4 normal/reverse; repeat under a new output directory with
--qr-serialized-graph only after eager acceptance. On XGMI optionally
repeat with --qr-peer-link as the fenced control, not the default route.
On PCIe retain evidence of the original default predicate/rejection.
Test additional qualified TP2 masks individually. Extend case timeout
within the documented bounds only before running, not to hide a hang.
HSA override is allowed only for verified gfx1030-compatible boards
with explicit --allow-hsa-override; retain the actual override evidence.

Extended QR tests check 256 queued changing payloads, 128 queued graph
outputs when requested, actual allocation/export and post-bind rollback
on one rank with all peers participating, wrong current device vs owning
device, wrong-device tensor rejection before any native launch, and
successful fresh-group recovery. These deliberate boundary exceptions
are not an injected HIP error halfway through import. The four real peer
probe rounds and existing exact/fractional RCCL comparisons remain
mandatory. Record latency observations; no tuning or performance gate.

Separately review compiler/ISA system ordering and actual restricted
visibility, missing peer, partial native import and lost-rank behavior
in independently reviewed disposable test processes. Do not corrupt live
IPC handles, inject faults into production, or invent a pass from the
safe post-bind control. Record BLOCKED/NOT TESTED if the necessary
operator-approved fault setup cannot be safely established. The default
QR route must stay unchanged; failure after submission requires restart.

## C. Serving and matched QR comparisons

Run each selected cell in a new private output directory; all selected
cells/arms must complete or retain the first failure. Use the appropriate
plan/digest from campaign.json.

```bash
ALU_CI_ISOLATED_RUNNER=1 "$VENV/bin/python" -I scripts/run_serving_matrix.py \
  "${COMMON[@]}" --plan "$PLAN" --plan-sha256 "$PLAN_SHA256" \
  --cell "$CELL" "${HOST_ARGS[@]}" --output-dir "$NEW_SERVING_OUTPUT"
```

Do not use --rocm-host-compat with tuned cells; that profile is disallowed
on the guarded host. Keep stock S03/S04 tuned graph evidence separate.
If stock is blocked, run S01g/S02g bounded qualification graph controls
on the guard-only host, but do not call those tuned equivalents. Repeat
the original exact failing cell first where compatible. Preserve previous
failed reports. Record startup errors, HTTP status, NaN/Inf, token IDs,
chosen-token logprobs, authentication, concurrency and clean teardown.

| Plan | Required physical scope |
| --- | --- |
| qwen-mistral | S01/S02 FP16/GPTQ TP4 eager and ablations, S03/S04 stock tuned graph, S01g/S02g bounded graph, S10e2/S10g2 FP16 TP2 if capacity permits, S09e1/e2/g1/g2 GPTQ TP1/2, S07e/g and S08e/g Mistral, S08i invariant TP2 |
| gemma | G4/G2 FP16 eager/graph on matched guard-only and explicit LDS FP16 where supported; actual D256/D512 LDS launches, sliding window, singleton/concurrent/reversed order |
| qr-topology | QRF2/4, QRQ2/4, QRM2 eager then graph; explicit QR reference vs topology candidate and compatibility-only reference |
| qr-fenced-control | Optional XGMI fenced-vs-default evidence, not a new automatic production route |
| secondary BF16 | S05/S06 and Gemma G4 BF16 eager/graph; stock, guard-only and explicit LDS BF16 separately where applicable |

TP2 FP16 27B may exceed capacity; do not lower dtype or quantize it
silently. Record BLOCKED with actual memory evidence and retain Mistral
TP2 as the separate smaller standard-attention QR control. TP8 is outside
these four-device hosts; do not emulate it or infer TP8 qualification.

The QR plan explicitly disables host custom AR in all three QR-specific
arms, isolates QR-off (qr-reference) from qr-host-clique or qr-peer-link,
and otherwise holds the active ALU settings constant. Graph candidate
arms request the serialized graph contract explicitly; ordinary active
graph arms do not. Every TP rank must log init and actual native
eager/capture submission (or host submission for qr-reference), correct
precision, expected probe count and no host custom AR. The parser rejects
wrong route, missing rank or initialization-only banners. Submission
is not proof of completed physical work, replay or correct shutdown.
Inspect actual request-phase native dispatch, physical graph replay and
host teardown separately; missing close-all-ranks evidence is unresolved,
not a clean collective-destroy claim. Do not publish raw private logs.

## D. Full logits, exact source outliers and actual model states

Do not substitute a new prompt or use generated text equality as evidence.
Recover the exact C16.6 source matrix and result hashes (Qwen FP16 and
GPTQ teacher-forced tails, Gemma within-arm concurrency differences).
Use scripts/make_logit_prefixes.py with the **original** sealed source
plan, cell and arm result hashes; use --self-concurrent for Gemma.
Record the exact affected token IDs/positions/values, including original
large tails. If prior evidence cannot be recovered, mark those specific
reproductions BLOCKED and obtain new evidence independently.

Use scripts/run_full_logit_qualification.py as in GPU_QUALIFICATION.md
C16.10. Start with bounded eager S01/S02 on each host, same model, host,
wheel hashes, dtype, common reviewed GMU/token budget, three exact prefixes
and fixed seed. Compare complete uninstrumented vectors, singleton/batch/
reverse/repeat; separately repeat instrumented --observe-schedule and
--gdn-layer for selected actual Qwen recurrent/convolution layers. Preserve
the same logical histories, slot reuse, byte-identical untouched states,
and compare both within/across arms. Cover early/middle/late verified GDN
layers by separate approved captures, at most two per run. A bounded
selected-layer result is not proof of every layer or graph state.

For matched QR full logits use an eager cell in qr-topology.json, e.g.
QRF4-eager, QRQ4-eager or QRM2-eager. Add --arm qr-reference and
--arm qr-host-clique (XGMI) or --arm qr-peer-link (PCIe). Independent
--capture-arm captures require common --capture-gmu and approved
context hashes; compare receipts both against compat and the matched
qr-reference using --compare-captures. Receipt contexts must match
exactly, including host fingerprint, model, source, wheel, plan,
precision controls, exact tokens and instrumentation. The new QR
log evidence is parsed from the hashed worker log, not accepted from
a claimed route flag. The same applies to LDS attention launch and fixed
invariant GEMM evidence in independent CPU comparison: require the verified
host variant, precision and every applicable rank/head-size observation
from each hashed worker log. Independent host captures cannot be mixed.

Frozen c16.4-v1: prompt and generated mean abs logprob <=0.01 nats,
max <=0.5 nats, fraction >0.1 nats <=1%; raw/logprob full vector mean
<=0.05, max <=0.5, top10 overlap >=0.8, exact argmax/token/finish,
finite aligned histories; invariant comparisons exact. Recurrent
atol 0.00005 rtol 0.003; convolution atol 0.002 rtol 0.01; untouched
state byte-identical. Do not change thresholds or compare later logits
after token divergence. Use the existing independent capture receipts,
state comparator and schedule evidence. If failures remain, localize one
component at a time (LM-head, GEMM, GDN prefill/decode, W4A16, attention,
norm/act, QR, host custom AR, Triton tuning); no speculative multi-kernel
patch or tolerance change. Repeat exact failing cases before any promotion.

## E. Precision and remaining release gates

Repeat original F06 CUDA-only warmup and F11 LDS invariant resource
failures on matched stock/guard/LDS hosts. For BF16 verify actual
checkpoint/activation/cache dtype and host dispatch, no native narrowing
or QR, finite outputs and appropriate fallback; do not claim acceleration
or force FP16. A documented secondary host compatibility blocker may
narrow public support, but cannot be labelled PASS. Mistral invariant
FP16 must show actual fixed GEMM and attention launch evidence, same
tokens and exact logits within/between invariant arms; if host cannot
provide invariant mode report BLOCKED. Preserve all F01-F14 findings
and explicitly identify withdrawn F12 rather than rerunning a nonexistent
LLVM fault. Never infer Gemma D512 qualification from Mistral D128.

After bounded success, test original tuned Qwen settings, same safe
loopback/authentication controls, graph replay, long and shared-prefix
cache/state reuse, repeated startup/shutdown, gradually increasing
context within capacity, and independently review real kernel routing.
No 255K/262144 claim follows from an 8K test. Preserve actual maximum
tested context and distinguish compatibility from stock. Run the
hardware/force/disable tests from fresh processes; no unsupported
native launches. Performance optimization and repeatable benchmarks
remain Correction 17.

## F. Private results and decision

Return one private Markdown report plus complete per-host evidence archive.
Use campaign.json task inventory and plan cells/arms; statuses are PASS,
FAIL, BLOCKED, NOT TESTED with specific reasons. Never omit an unrun case
or let a later pass erase an earlier failure. Report:

- exact ALU/host commits, tree, source/ABI identities, model fingerprints,
  all wheel/plan/receipt digests, compiler, dependency and hardware details;
- actual commands, sanitized effective environment, reserved device order,
  topology/pair matrix, observed routes, graph and close evidence;
- numerical result counts and errors, original outlier reproduction,
  all per-arm/full-vector/state receipts, logs and cleanup evidence;
- per-host independent PASS/FAIL/BLOCKED/NOT TESTED matrix, all F01-F14
  resolutions and remaining defects, scope reductions, proposed next
  correction and reasons (not unapproved code changes);
- SHA-256 inventory of private evidence files and report. Never publish
  host identities, internal paths, raw tokens/logits/states or API keys.

A completed campaign is not acceptance. Review the underlying evidence
for every mandatory cell, not just a summary or self-reported PASS.
Correction 16 remains open for unresolved FP16/GPTQ numerical or
collective-safety defects; a route may be explicitly withheld only by a
reviewed source/policy correction followed by the same failing regression
and a newly qualified scope. Do not proceed to performance or public
release solely because CPU CI passed. No automatic publication, hardware
access, package installation or production configuration change is
authorized by this document.
