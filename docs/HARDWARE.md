# Development hardware compatibility and controls

The development engine compiles all ten native libraries for gfx1030.
Automatic eligibility is intentionally conservative, while explicit operator
choices remain supported for compatible GPUs whose architecture is reported
differently. Eligibility is not proof of numerical or performance correctness.

| Configuration | Automatic / requested behavior |
| --- | --- |
| All visible ROCm GPUs report gfx1030 | Automatic activation, subject to component checks |
| Other, mixed or unknown ISA reports | Off by default; explicit compatibility request permitted |
| HSA_OVERRIDE_GFX_VERSION=10.3.0 on visible ROCm devices | Explicit compatibility mode, even if PyTorch retains the original ISA report |
| Per-device HSA overrides | Honor effective ROCm reports; no guessing ordinal mappings |
| ALU_FORCE=1 | Request all otherwise-enabled ALU components on visible ROCm devices |
| ALU_FORCE_<PART>=1 | Request only the named component |
| NVIDIA CUDA, CPU-only PyTorch, no visible ROCm device | Off, even with force or HSA override |

The shared `alu_attn.hardware` policy retains the actual `gcnArchName` reports
and labels an explicit choice as override or forced rather than claiming
automatic qualification. ROCm feature qualifiers such as `:xnack-` do not
change the base target. CUDA capability tuples are not AMD ISA identifiers.
GPU probing may initialize the ROCm runtime; it does not happen at entry-point
import time.

## Environment controls and precedence

See the [environment variable reference](ENVIRONMENT.md) for the complete
runtime control inventory and defaults.

Set variables before starting the process; they are startup controls, not
a mechanism for undoing registered operators in a running worker.

1. ALU_DISABLE disables the entire automatic integration, regardless of
   any force or HSA override setting.
2. ALU_PLATFORM_COMPAT_ONLY retains the eligible platform compatibility fix
   but disables ALU acceleration, even if forced.
3. ALU_DISABLE_<PART> disables that component, even when master or per-part
   force is set. ALU_W4A16_DISABLE is retained as an alias.
4. ALU_FORCE or ALU_FORCE_<PART> explicitly requests compatibility activation
   on visible ROCm devices, even if automatic ISA detection would decline.
5. Otherwise use the automatic/override architecture eligibility policy.
6. Required native libraries, import/ABI, tensor shape/dtype, and collective
   topology checks still apply. Force is not a promise that a kernel works.
   See [numerical precision](NUMERICS.md) for additional dtype-specific rules.

The common boolean parser retains the engine's established convention:
unset, empty, 0, false, no and off (case-insensitive after trimming) are false;
other nonempty values are true. Prefer explicit 1 and 0.
The component suffixes are BACKEND, QUICK_REDUCE, CUSTOM_AR, TRITON_PIN, NORM,
ACT, GDN_DECODE, GDN_PREFILL, GEMM and W4A16. Unforced components retain their
normal default behavior; forcing one component does not force others.
The controls govern plugin activation, not arbitrary direct calls into
native extension modules.

Examples:

```bash
# Existing compatible RDNA2 deployments with a different reported ISA:
export HSA_OVERRIDE_GFX_VERSION=10.3.0
export ALU_FORCE=1
# Keep QuickReduce disabled even when forcing ALU:
export ALU_DISABLE_QUICK_REDUCE=1
```

## Visibility and ISA overrides

Choose visible devices before launching Python/vLLM. Keep configuration
uniform across all tensor-parallel ranks. The global 10.3.0 override is
treated as an explicit compatibility assertion when there are no conflicting
per-device override values. Per-device overrides whose effective architecture
is reported as gfx1030 are accepted; ALU does not guess the mapping from HSA
override suffixes to process-visible ordinals. For unusual configurations,
use explicit force only after confirming actual GPU compatibility.

ALU does not change the user's HSA override values. It does not claim that
setting an override transforms physical hardware or makes an incompatible ISA
safe. An incompatible GPU can fail to load or execute the kernels or produce
incorrect results. Qualify any explicitly opted-in device before relying on
its results. Raw imports and external native callers can bypass Python policy.

## QuickReduce

QuickReduce uses ALU's bundled native module, local TP2/TP4, FP16 only,
with a 327680-byte boundary. Development lifecycle ABI 4 requires unanimous
CPU-group preparation and IPC bind votes, selected physical GPU identities,
a connected peer clique, and matching two-shot thresholds, graph and topology
policy. The default host predicate is unchanged. Isolated experimental peer-link
qualification uses explicit ALU_QR_ALLOW_PCIE=1, HIP directional access by
visible BDF and actual GPU IPC visibility/ordering probes before activation.
PCIe copies alone do not qualify this route. A rank-local
disable or missing binary rejects the entire ALU QuickReduce group. The
native kernel requires aligned contiguous storage; rank-local views are
normalized after a collective-invariant payload decision. BF16 and TP8
retain host collective routing. See [QuickReduce lifecycle](QUICKREDUCE.md)
for rollback, shutdown, and remaining qualification requirements.

## BF16 and compatibility boundaries (C16.5)

Reported ISA eligibility, HSA overrides and ALU force requests do not
qualify BF16 arithmetic. Automatic vLLM BF16 attention stays host-owned;
ALU does not request first-config Triton tuning or host custom AR for a
resolved BF16 model. QuickReduce is FP16-only. A host BF16 warmup can still
be blocked by hardware-specific tile resource limits. The compatibility-only
platform fixes ROCm/CUDA-family selection; it cannot supply missing BF16
kernels or guarantee host success. See NUMERICS.md for the narrower direct
BF16 forward diagnostic and GPU_QUALIFICATION.md for exact target tests.

For gfx1030, prefer native FP16 arithmetic for production inference. BF16
matrix operations rely on emulation on this architecture; the operator's
observed roughly 2 tokens/s BF16 decode is stack/workload-specific. LDS
compatibility controls address shared-memory use only and do not provide
native BF16 acceleration. See NUMERICS.md and GPU_QUALIFICATION.md.
