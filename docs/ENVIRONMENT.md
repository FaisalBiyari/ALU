# Environment variable reference

This reference describes the development source, not a retrofit of published
versioned launchers. Configure the environment before starting vLLM and keep
it uniform across TP ranks. These are startup policies, not an API to undo
registered operators or invalidate an already captured GPU graph.

## Activation controls

The Python component decision is centralized in
`alu_attn.hardware.component_status`. Master disable takes precedence over
compatibility-only mode and a component disable (including W4A16's historical alias), then explicit
force/compatibility requests and automatic detection determine eligibility.
An explicit host `VLLM_BATCH_INVARIANT=1` also disables all automatic ALU acceleration, including first-config tuning and collectives, while retaining the eligible ROCm platform compatibility fix. Existing ALU disable reasons take precedence; force and HSA overrides cannot waive this host-owned mode. Set the host flag uniformly before startup. Direct native APIs remain separate; this is not a claim that stock ROCm supports batch invariance.
A disabled component is rejected before its own hardware probe or binary load.
The base platform and add-on reports name the actual disabling variable.
Eligibility does not establish that a binary imported, registered or executed
successfully; component-specific checks and runtime logs remain authoritative.

| Variable | Default | Meaning |
| --- | --- | --- |
| ALU_DISABLE | off | Disable automatic ALU integration |
| ALU_PLATFORM_COMPAT_ONLY | off | Retain eligible platform compatibility fix; disable ALU acceleration |
| ALU_FORCE | off | Explicit compatibility request for otherwise-enabled parts |
| ALU_DISABLE_<PART> | off | Disable that component, even if forced |
| ALU_FORCE_<PART> | off | Request that component on visible ROCm hardware |
| ALU_W4A16_DISABLE | off | Alias of ALU_DISABLE_W4A16; either disables |
| HSA_OVERRIDE_GFX_VERSION | unset | ROCm override; 10.3.0 compatibility mode is supported |
| HSA_OVERRIDE_GFX_VERSION_<N> | unset | Per-device ROCm override; honor effective reports |

PART is one of BACKEND, QUICK_REDUCE, CUSTOM_AR, TRITON_PIN, NORM, ACT,
GDN_DECODE, GDN_PREFILL, GEMM, W4A16. GEMM includes the add-on's logits
optimization; GDN_DECODE/PREFILL controls are shared across engine and add-on.
Disabling BACKEND does not disable independent GDN or GEMM components.
When ALUPlatform is active, disabling CUSTOM_AR forbids initialization of
the host custom all-reduce on the TP group; ordinary host fallback remains.
The initial capability report is only eligibility. C16-F05 requires explicit
eager execution and unanimous startup agreement before custom AR can run.
Neither force nor the independent QR graph opt-in waives this safety gate.
When ALU is entirely inactive, the host retains its own policy. An explicit vLLM backend selection still
takes precedence over ALU's default selection.

The boolean convention is unchanged from the original engine policy:
unset uses the documented default; explicit empty, 0, false, no, and off
are false (case insensitive, whitespace trimmed); other nonempty values
are true. Use 1/0 for automation and compatibility with older releases.
Native route flags use the same ASCII convention. Use only ASCII boolean
values. An explicit empty value on a default-on route flag now means off,
rather than treating it as unset.

See [vLLM integration](VLLM_INTEGRATION.md) for the reference configuration.
See [hardware compatibility](HARDWARE.md) for automatic versus operator
asserted compatibility, required ROCm runtime, and collective constraints.
ALU never changes HSA override settings. Force cannot supply missing
libraries, invent devices, or waive tensor/ABI/topology requirements.

## Other boolean controls

| Variable | Default | Meaning |
| --- | --- | --- |
| ALU_GDN_DECODE_NONFUSED | on | Prefer base GDN v4/nonfused route; off selects legacy route if its existing constraints allow |
| ALU_QR_SERIALIZED_GRAPH | off | Explicit operator promise of strictly serialized native QuickReduce graph replay; group agreement required |
| ALU_QR_ALLOW_PCIE | off | Experimental fenced peer-link QuickReduce on local TP2/TP4; requires isolated-runner marker, unanimous opt-in, directional HIP peer access and real IPC probes; not automatic PCIe activation |
| ALU_W4A16_APPEND | off | Keep stock kernel priority when registering ALU W4A16 |
| ALU_QWEN3827_RESOLVE | off | Re-evaluate cached add-on capabilities for diagnostics; not recommended in timed runs |
| ALU_DISPATCH_DEBUG | off | Emit attention route diagnostics |
| ALU_ALLOW_BF16_FP16_ATTENTION | off | Direct eager dense/varlen forward diagnostic only: check finite FP16-normal-range-or-zero operands, no dropout. Does not enable BF16 vLLM attention, backward, paged decode or append |
| ALU_EXPERIMENTAL_FP16_BATCH_BACKWARD | off | Private eager qualification only: permit unqualified C16-F01 repair candidate; never set in production |
| ALU_ALLOW_FP16_LOGITS | off | Permit FP16-rounded native logits for a head requesting FP32 output |
| ALU_DISABLE_LOGITS | off | Disable only the add-on LM-head acceleration, retaining eligible other GEMM paths; parent GEMM/master/compat/invariance disable still wins |
| ALU_DEC_NSPLIT_SCHED | off | Enable native per-row decode split scheduling |
| ALU_W4A16_PREF_FP16 | on | Enable eligible FP16-dequantized prefill path |
| ALU_W4A16_PREF_V2 | off | Enable eligible alternate W4A16 prefill path |

These switches do not enable a disabled parent component. ALU_QR_ALLOW_PCIE
requires ALU_CI_ISOLATED_RUNNER=1 on the reserved worker and does not waive
precision, topology, probe, graph or force/disable policy. The experimental
route is separate from the default host-clique path; no production launch
profile enables it automatically. The GDN route flag controls the shared engine/add-on GDN decoder. The build-only ALU_WARNINGS_AS_ERRORS retains its strict 0/1
compiler policy.

## Numeric, path and format controls

| Variable | Default |
| --- | --- |
| ALU_PREFILL_TRITON_MAX | -1 (negative disables; integer token threshold, read at backend init) |
| ALU_W4A16_EXT | bundled alu_w4a16_ext.so |
| ALU_W4A16_ZERO_CONVENTION | host (other supported value: legacy) |
| ALU_W4A16_ZERO_OFFSET | 1 for raw/legacy calls (0 or 1); managed host convention uses explicit 0 |
| ALU_W4A16_DEC_THREADS | 0 (automatic) |
| ALU_W4A16_DEC_SPLIT | 0 (automatic) |
| ALU_W4A16_PREF_THREADS | 0 (automatic) |
| ALU_W4A16_PREF_MTILE | 0 (automatic) |
| ALU_W4A16_PREF_KCHUNK | 512 |
| ALU_W4A16_PREF_SPLIT | 0 (automatic) |
| ALU_GEMV_KSPLIT | 0 (automatic) |
| ALU_BA_KSPLIT | 0 (automatic) |
| ALU_AR_2SHOT_THRESH | 16384 (half elements; integer 0..200000, group agreement required) |

These are not boolean flags. Kernel tuning defaults are unchanged. See [precision contracts](NUMERICS.md) for the explicit zero-point and dtype rules. Force and architecture overrides do not waive these contracts.
Do not use arbitrary kernel geometry or quantization settings without
qualification. Native tuning ranges are checked in the development implementation; see [QuickReduce lifecycle](QUICKREDUCE.md).
An invalid Python prefill threshold now fails with a named configuration
error at initialization; an unknown zero convention is rejected instead
of silently selecting legacy handling. Only load trusted extension files.

## Legacy host defaults

The old gfx1030_plugin helper is not a registered development entry point.
If manually called on the reference stack, it sets only defaults associated
with eligible parts, leaving pre-existing VLLM_* values untouched. The current
platform also respects an existing VLLM_TRITON_FORCE_FIRST_CONFIG value.
Host-owned configuration may still activate host features independently;
ALU_DISABLE controls ALU's automatic integration, not arbitrary host code.

## Examples

```bash
# Existing operator-qualified compatible cards:
export HSA_OVERRIDE_GFX_VERSION=10.3.0
export ALU_FORCE=1
export ALU_DISABLE_QUICK_REDUCE=1
# Stock comparison (restart the process):
export ALU_DISABLE=1
```

Use the installed-plugin diagnostic to check entry-point discovery. Use
the environment-policy tests for CPU-side precedence and parsing checks.
GPU execution and accuracy require actual target-stack qualification.

## Managed deployment

The versioned development launchers retain the original tuned serving defaults,
respect existing ALU/HSA settings and reject conflicting GPU visibility masks.
The managed launcher requires the bundled W4A16 binary; the external path remains
available to direct developer APIs. See [deployment](DEPLOYMENT.md) for the
qualification and tuned profiles, network opt-in and cache rules.


The separate C16.5.1 LDS-compatible host build reads
`ALU_LDS_DTYPE=float16` or `ALU_LDS_DTYPE=bfloat16` together with
`ALU_CI_ISOLATED_RUNNER=1` at module startup. Managed serving clears
inherited LDS requests and accepts only explicit --lds-fp16 or
--lds-bf16 with matching --dtype, isolated local unquantized
qualification, loopback and fresh caches. It selects host TRITON_ATTN,
not ALU's native attention, and disables first-config tuning for these
runs. Master disable always vetoes LDS activation. Host batch invariance
vetoes ordinary LDS tuning; Correction 16.9 permits only an explicit
isolated eager FP16 D128 invariant attention policy and fixed invariant
FP16 mm/bmm configuration on the new LDS host. All automatic native ALU
acceleration remains disabled in host batch-invariant mode.
Compatibility-only is permitted as the matched host reference.
Normal FP16 production defaults are unchanged.

The guard-only host source fix is independent of ALU environment switches.
It is not an ALU acceleration route and does not require ALU_FORCE.
Do not classify a guard-only or LDS wheel as unmodified stock vLLM.

## C16.12 explicit qualification controls

ALU_QR_QUALIFICATION_EVIDENCE=1 emits one per-TP-rank observation per
initialization/submission/close event only on an isolated qualification
worker. It does not instrument graph replay or certify GPU completion.
The sealed QR-specific arms disable host custom AR and require actual
native or host submission receipts. Managed serving refuses experimental
peer-link/evidence activation outside isolated local FP16 TP2/TP4
qualification, fresh caches and reviewed local snapshots. Normal tuned
settings and direct developer controls remain unchanged.
Qualification workers freeze ALU_ALLOW_BF16_FP16_ATTENTION,
ALU_ALLOW_FP16_LOGITS and ALU_EXPERIMENTAL_FP16_BATCH_BACKWARD to 0;
explicit native diagnostic tests exercise the existing opt-ins separately.
