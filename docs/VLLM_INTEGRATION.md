# vLLM integration and fallback contract

The development source targets vLLM **0.34.0** (including local build labels
such as 0.34.0+rocm), Python 3.12 and a matching ROCm-enabled PyTorch.
Version matching is necessary, not sufficient: the installed host methods,
registry interfaces, native ABI markers and component prerequisites must
also match. Unknown or unsupported versions do not activate the plugins.
The platform entry point remains import-safe: discovering it does not import
torch or vLLM.

## Startup policy

ALU_DISABLE=1 retains its original meaning: disable the automatic platform
and acceleration integration. ALU_PLATFORM_COMPAT_ONLY=1 instead retains the
eligible ALU platform and its gfx1030 capability-family compatibility fix,
but disables ALU acceleration, including the add-on, custom AR opt-in and
Triton tuning request. This is a reference configuration for comparing ALU
with host execution without removing the platform fix. Host options and
environment settings still apply independently. Use a fresh process for
each comparison and keep the entire platform policy uniform across ranks.

Neither mode changes HSA_OVERRIDE_GFX_VERSION. The precedence is master
disable, compatibility-only, component disable, explicit force/override,
then automatic eligibility. Force never bypasses native or host contracts.
The compatibility-only communicator still participates in ALU's group vote
where applicable; it does not allocate or use QuickReduce IPC resources
when the group is ineligible.

Example on operator-qualified compatible ROCm hardware:

```bash
export HSA_OVERRIDE_GFX_VERSION=10.3.0
export ALU_PLATFORM_COMPAT_ONLY=1
# Ensure ALU_DISABLE is unset or 0; start the host normally.
```

## Registry ownership

The engine and optional add-on share a single GDN decode OOT registration.
The host layer is the fallback. Both honor ALU_GDN_DECODE_NONFUSED.
The normal host model registry remains unchanged. Registration attempts are
serialized and not repeated within a process. ALU checks existing registry
owners and refuses to overwrite another OOT implementation or an occupied
CUSTOM attention slot. Existing explicit host attention choices are respected.
ALU no longer replaces Triton's global autotuner. The TRITON_PIN component
may still request the host's VLLM_TRITON_FORCE_FIRST_CONFIG setting if the
user has not already set it.

Tensor operators use explicit schemas, fake implementations where supported,
and owned library fragments. Failed registration rolls back the fragment
ALU created; this currently requires PyTorch's private Library._destroy.
The vLLM OOT registry and some host methods also remain version-sensitive
integration surfaces. They require actual host startup testing.
Installing the flash-attn alias is explicit and refuses to replace an already
imported implementation without replace_existing=True. Direct API import
does not implicitly register the compatibility dispatcher.

## Execution boundary

Fallback is a routing decision made before execution, not a recovery
mechanism for a native launch error. Never retry a stateful update or
collective through the stock path after ALU dispatch begins. Unexpected
native failures propagate. For the eager-only alu_attn::forward compatibility
operator, an empty tensor is a preflight rejection sentinel; it is not a
GPU error result. It has no fake/compiled-graph contract.

Ordinary RMSNorm stays on the host: converting an ordinary FP16 weight to
a Gemma weight by subtracting one loses information. The Gemma-specific
fused norm remains gated separately. FP32 logits retain the original host
head unless the explicit precision opt-in and the native eligibility checks
both succeed. Unverified GEMM devices stay on the host. W4A16 validates
configuration and checkpoint storage before preparation, forbids repeated
transformation, and does not attempt host execution with ALU-transformed
weights. A preparation error is fatal, not a reason to retry on mutated
parameters. GDN hybrid prefill is restricted to the supported full-sequence
layout outside graph capture; its sequence-offset check synchronizes the
small metadata tensor and must be measured during performance qualification.

The rebuilt native modules must expose the source-required ABI markers.
Pre-existing release binaries are unchanged and must not be treated as
validated implementations of this development source.

## Validation

Run the focused CPU tests from a complete checkout:

```bash
python -m unittest discover -s tests -p 'test_vllm_integration.py' -v
```

They exercise version decisions, startup registration ownership, thread
serialization, explicit operator schema/fake handling, rollback and the
compatibility operator's rejection/error boundary. They are not evidence
that vLLM's private APIs or ROCm kernels work on physical GPUs.

Before release, rebuild all native libraries and install the matching engine
and add-on in a clean target environment. Verify engine-only and add-on
startup, both plugin orders, repeated discovery, occupied registry entries,
explicit host/CUSTOM backend choices, compatibility-only and master-off
startup, per-component disables and HSA/force modes. Exercise actual vLLM
FP16/BF16, GPTQ, TP2/4/8, eager/graph execution, batch-invariant operation and
GDN state-update equivalence; measure performance relative to compatibility-only
host execution. No actual vLLM 0.34.0/ROCm runtime qualification is claimed
by the CPU integration tests.

### BF16 boundary (C16.5)

The direct bounded eager BF16 forward diagnostic is not a vLLM backend opt-in.
BF16 query or cache selects/delegates to the host regardless of the narrowing
flag. A resolved BF16 model also vetoes ALU's host custom AR authorization and
first-config tuning request; QuickReduce rejects BF16. Use explicit managed
BF16 qualification only, with actual dtype and route evidence, not a silent
FP16 cast. The reported Mistral D=128 Triton LDS failure remains a host-stack
qualification blocker until reproduced and repaired in the target stack.
