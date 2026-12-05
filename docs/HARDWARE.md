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
2. ALU_DISABLE_<PART> disables that component, even when master or per-part
   force is set. ALU_W4A16_DISABLE is retained as an alias.
3. ALU_FORCE or ALU_FORCE_<PART> explicitly requests compatibility activation
   on visible ROCm devices, even if automatic ISA detection would decline.
4. Otherwise use the automatic/override architecture eligibility policy.
5. Required native libraries, import/ABI, tensor shape/dtype, and collective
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

QuickReduce advertises the bundled vLLM 0.34 library. Groups remain limited
to local sizes 2 and 4 in the tracked v5 source. TP8 and BF16 tensors use the host collective instead. Before IPC allocation, participating ranks exchange
selected-device eligibility and require distinct physical devices and a
connected peer clique, including TP2. Force and HSA overrides do not waive
these constraints. These checks assume all ranks enter the same collectives;
they do not establish cross-process platform consensus or recover from a rank
that never enters the check. The selected device is checked on the tensor
routing path.

P2P and collective behavior require target-stack tests. Do not weaken PCIe
isolation or hypervisor protections merely to make a capability report pass.

## Qualification

Run the CPU-side hardware policy regression tests and test actual vLLM
startup and native kernels on the target GPU stack. Confirm automatic
activation, explicitly opted-in compatible devices, master/part disable
precedence, and consistent TP rank decisions. CPU mocks do not qualify
drivers, device code, collective execution, graph capture or numerical
results.
