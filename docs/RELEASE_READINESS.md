# Release readiness and support boundaries

**The development source is a qualification candidate, not a validated
production release.** CPU CI is necessary but does not qualify the native
ABI or any physical GPU workload. Earlier qualification receipts describe
only their exact source, wheel and stack identities.

## Target matrix (not a blanket support claim)

| Dimension | Reviewed target / boundary |
| --- | --- |
| OS / Python | Linux x86_64 / CPython 3.12; earlier observed Ubuntu 26.04.1 LTS / 3.12.16 |
| vLLM | 0.34.0, reviewed commit `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` |
| ROCm stack | Earlier observed TheRock 10.0.0, torch 2.13.0+rocm10.0.0, Triton 3.8.0+git669b31ac.rocm10.0.0; transitive dependency lock and fresh build remain required |
| ALU pair | 0.14.0a1 / 0.10.0a1; development QuickReduce lifecycle ABI 4 |
| GPU | gfx1030 native build target; W6800X/XGMI and V620/PCIe physical qualification scopes, not automatic certification |
| Precision | FP16 default; eligible GPTQ INT4; BF16 restricted compatibility diagnostics, not native accelerated production support |
| Collectives | Default qualified-host predicate, FP16 TP2/TP4 QuickReduce only; PCIe peer-link explicitly experimental and isolated; no automatic promotion |
| Models / execution | Exact approved local model snapshot, TP, dtype, cache, graph and context cells only. Qwen, Mistral and Gemma evidence must be assessed separately. |
| Host variants | Stock, guard-only and LDS are separate wheel identities. Patched variants are explicit qualification-only choices; LDS is unquantized and precision-matched. |
| Other GPUs / software stacks | Unqualified; do not extrapolate gfx1030 results to CDNA/MI250, other RDNA, CUDA or CPU inference. |

See [build](BUILD.md), [hardware](HARDWARE.md), [numerics](NUMERICS.md) and
[deployment](DEPLOYMENT.md) for the exact constraints and examples.
Support claims are limited to the final reviewed evidence, not the intended
target table above. HSA/force controls never prove compatible execution.

## Gate checklist

Record immutable artifact/evidence hashes privately against the final
reviewed source commit. A historical pass, a synthetic CPU fixture or a
configuration flag cannot fill a current physical gate.

| Repository-side work (no GPU needed) | Required evidence |
| --- | --- |
| Documentation and source consistency | Current versions, commands, boundaries, troubleshooting/rollback, security guidance |
| Licensing and attribution | Actual source/third-party provenance, preserved notices, corresponding source for binaries |
| Dependency and supply chain | Exact production dependency closure, reviewed wheel identities and metadata, vulnerability/license/SBOM review |
| Repository privacy | Full authenticated mirror (all exposed refs), actual release assets, logs/discussions and private-term review; independently resolve findings |
| Release governance | Approved source and artifact identities, CI check, administrative permissions and explicit owner decision |
| Performance methodology | Predeclared matched cases, offline analysis tests; no physical speedup claim |

| Physical/independent installation work | Required evidence |
| --- | --- |
| Current native build/ABI | Clean source builds and exact wheel/installed identities on the approved targets |
| Numerical and serving | Resolve observed failures; matched API/full-logit/state and dtype gates, actual route, graph capture/replay and cleanup |
| Collective safety | Exact topology/rank/IPC lifecycle and replay evidence; keep experimental PCIe separate |
| Performance | Paired repeated measurements only after numerical/safety gates; include actual route, resources and reproducibility |
| Independent installation and rollback | Clean approved stack, verified dependencies, secure startup/authentication, actual inference and rollback |

These are required gate categories, not completed sign-offs. Review
[dual-host qualification](DUAL_HOST_REQUALIFICATION.md),
[performance](PERFORMANCE.md), [privacy](PRIVACY_AUDIT.md),
[provenance](PURITY.md), [historical release audit](HISTORICAL_RELEASE_AUDIT.md),
[dependency qualification](DEPENDENCIES.md), [signed candidate review](RELEASE_CANDIDATE.md)
and [versioning](VERSIONING.md).
Do not start physical work without an approved reservation. Do not promote
a route or publish a new artifact solely because CPU CI passed.

## Release decision

Freeze one reviewed commit and exact versions before the final campaign.
Keep original historical releases immutable. Collect the clean build,
dependency, wheel, ABI, runtime, privacy, licensing and performance evidence
for that exact scope; obtain independent review and owner approval.
Any source/binary or relevant dependency change invalidates the affected
qualification. If the owner elects an experimental source publication
before full qualification, disclose unresolved failures and scope clearly;
that is not a qualified binary release. No automatic tagging, publication
or repository visibility change is authorized by this document.
