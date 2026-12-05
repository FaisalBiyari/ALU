# Development hardware compatibility

The ALU development engine builds all ten native libraries for gfx1030.
The following is an eligibility policy, not evidence that a particular
board, driver or kernel has passed numerical or performance qualification.

| Hardware/runtime | Development ALU plugin eligibility |
| --- | --- |
| ROCm PyTorch; all visible devices report gfx1030 | Eligible, subject to component checks |
| gfx1032, other gfx10 devices, gfx11 or gfx12 | Off |
| CDNA (gfx90a, gfx94x, gfx95x) | Off |
| NVIDIA CUDA, CPU-only PyTorch, no visible device | Off |
| Mixed visible gfx1030 and any other ISA | Off |
| Unknown architecture, failed detection, HSA ISA override | Off |

The shared `alu_attn.hardware` check uses `torch.version.hip` and the exact
base of each visible device's `gcnArchName`. ROCm feature qualifiers such
as `:xnack-` do not change the base target. CUDA compute-capability tuples
are not AMD ISA identifiers. A failed or incomplete probe is ineligible,
not permission to guess. GPU probing may initialize the ROCm runtime; it
happens during capability evaluation, not entry-point import.

ALU_FORCE and component force flags do not bypass the hardware gate.
Unsupported devices use the host's stock paths if the host supports them.
Direct native API use via ALU's Python loader rejects incompatible hardware.
Raw imports of native extensions and external callers that bypass the Python
policy are outside this gate; native-side validation is a separate task.

## Visibility and ISA overrides

Choose the visible GPU set before launching Python/vLLM. The policy checks
the process-visible devices, not hidden devices on the host. Every rank of
an ALU tensor-parallel group must be eligible and use a uniform ALU
configuration. Independent processes may use separate homogeneous device
sets on a mixed host.

An environment variable named HSA_OVERRIDE_GFX_VERSION or its per-device
variants can change the runtime-reported ISA. Development ALU rejects a
nonempty override rather than assuming the hardware is safe. In particular,
the published 0.13.3 launcher sets HSA_OVERRIDE_GFX_VERSION=10.3.0; it is
a historical release asset, not a launcher for these development wheels.
Use an isolated development environment with unmodified architecture
reporting. This gate does not attest physical hardware or detect every
possible way a driver/runtime might misreport ISA.

## QuickReduce

QuickReduce only advertises the bundled vLLM 0.34 library. Groups are
restricted to existing supported local sizes 2, 4 and 8. Before allocating
IPC buffers, participating ranks exchange selected-device eligibility
and require distinct physical devices and a connected peer clique, including
TP2. A disconnected or unknown group is rejected. These checks assume all
ranks enter the same collectives; they do not establish cross-process
platform consensus or recover from a rank that never enters the check.
The selected device is also checked on the tensor-routing path.

P2P and collective behavior require target-stack tests. Do not weaken PCIe
isolation or hypervisor protections merely to make a capability report pass.

## Qualification

Run the CPU-side hardware policy regression tests, then exercise actual
vLLM startup and native kernels on the intended target. Confirm a supported
gfx1030 environment activates ALU and unsupported or mixed environments
do not select its platform or general plugins. Confirm all TP ranks make
consistent decisions and that QuickReduce safely stays disabled without
the required peer connectivity. CPU mocks cannot qualify drivers, device
code, collectives, graph capture or numerical results.
