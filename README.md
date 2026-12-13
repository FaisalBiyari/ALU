# ALU

Attention, GEMM, GDN, norm, activation, W4A16 and all-reduce kernels for **vLLM on AMD RDNA2 (gfx1030)**.
ALU builds on the Apache-2.0 RDNA2 attention implementation [2kiss/flash-attention-rdna2](https://github.com/2kiss/flash-attention-rdna2), with additional ALU kernels, dispatch, and model-specific optimizations. The main integration is out of tree, using plugin entry points and selected runtime overrides. The optional, separately built guard-only and LDS vLLM host variants modify pinned upstream source; they are not stock vLLM. ALU itself builds as an engine wheel and an optional model add-on wheel.

**Development / experimental status:** current native ABI 4, model numerical gates, independent installation and performance remain unqualified as a complete release. Earlier development observations do not establish current support for every model, GPU, TP size or context length. See [release readiness](docs/RELEASE_READINESS.md) for the actual acceptance boundaries.

## Version status

| Line | Engine (`alu-attn`) | Add-on (`alu-qwen3827`) |
|---|---|---|
| Development source (`main`, earlier native-build evidence; current ABI 4 pending) | 0.14.0a1 | 0.10.0a1 |
| Existing published release | 0.13.3 | 0.9.16 |

Development builds are prereleases, not replacements for existing assets.
See [versioning and compatibility](docs/VERSIONING.md).

## What you get

| Piece | File | Job |
|---|---|---|
| Engine | `alu_attn` wheel | FP16 attention and eligible skinny GEMM, GDN, norm/activation, QuickReduce (up to 327680 bytes, subject to route eligibility), W4A16 GPTQ implementations |
| Add-on | `alu_qwen3827` wheel | Qwen3.8-27B routing: which kernel for which shape, incl. lm_head decode swap |

## Benchmarks

No current-revision speedup is claimed. The [performance methodology](docs/PERFORMANCE.md) defines matched reference/active comparisons, repeated runs, exact token accounting and offline analysis. Report performance only after the same revision passes the required correctness and safety gates.

## Requirements

- Linux x86_64, **Python 3.12**
- ROCm-enabled PyTorch. Automatic activation requires all visible devices to report `gfx1030`; explicit `HSA_OVERRIDE_GFX_VERSION=10.3.0` or `ALU_FORCE` supports operator-qualified compatible GPUs. See [hardware compatibility and controls](docs/HARDWARE.md). VRAM requirements depend on model, context and TP.
- vLLM **0.34.0**, reviewed source commit `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`, with a matching ROCm stack. Use the current source-tree [host build and deployment procedure](docs/DEPLOYMENT.md), not the historical release asset. The earlier observed stack is documented in BUILD.md; a fully validated dependency lock is still required for release.
- Multi-GPU TP: compatible ranks with uniform ALU configuration; QuickReduce additionally requires local TP2/TP4, FP16, and a host-qualified peer clique by default. Correction 16.11 adds an isolated, explicitly experimental peer-link/PCIe candidate, not automatic PCIe support. See [QuickReduce](docs/QUICKREDUCE.md).

## Deployment (development)

A clean native build and installed ABI checks passed on an earlier four-GPU Radeon Pro W6800X (gfx1030) revision; see the [qualification record](docs/BUILD.md#qualification-record-2026-12-05). Correction 16.11 changes the QuickReduce native ABI and requires a fresh build and physical requalification. Current model-level numerical failures remain unresolved; full numerical, performance and independent-installation qualification is pending. The current development pair is not yet a supported production release. Use the matching development wheels, the
verified local installer and the secure serving launchers described in
[deployment and tuned serving](docs/DEPLOYMENT.md). Begin with the
qualification profile; the versioned FP16 and GPTQ-INT4 launchers default to
the original tuned Qwen3.8 settings for use after qualification.

Existing 0.13.3 / 0.9.16 release assets are available in
[Releases](https://github.com/FaisalBiyari/ALU/releases) for historical use.
The earlier installers and launchers are archived and do not implement the
new security policy. Do not mix historical wheels with development source.

Check component registration and native dispatch separately: a capability
report is not evidence that a kernel executed, and QuickReduce is optional.

See [environment controls](docs/ENVIRONMENT.md) for force/disable precedence,
HSA compatibility overrides and tuning switches.

## Build from source

From a complete checkout, activate the matching vLLM 0.34.0 / ROCm development environment:

```bash
source /path/to/vllm-venv/bin/activate
export PYTORCH_ROCM_ARCH=gfx1030
python scripts/build_engine_wheel.py --output-dir dist/source-build
python scripts/build_addon_wheel.py --output-dir dist/source-build
```

The development tree is source-only. The clean-build wrapper compiles all ten
native engine extensions; historical binaries are not included in main. Both build commands check wheel contents, metadata,
license files, entry points and RECORD hashes before saving an artifact.
See [build requirements and validation](docs/BUILD.md) and [numerical precision and qualification](docs/NUMERICS.md).
The source-build recipe produces the development pair. Earlier revision-specific native-build and ABI evidence is recorded in [BUILD.md](docs/BUILD.md); current ABI 4 and full serving behavior still require qualification. Install the two development wheels together in a separate test
environment; do not replace or mix them with existing release assets.

## Automated testing

The hosted CPU regression workflow runs on changes to `main` and pull
requests. See [CI and private ROCm qualification](docs/CI.md) for local
reproduction, native smoke tests and the separate hardware release gates.
No self-hosted GPU runner is enabled by this repository.
See [dual-host requalification](docs/DUAL_HOST_REQUALIFICATION.md) for the
C16.12 private qualification procedure, precision policy and outstanding
physical acceptance gates.

## Project guidance

- [Troubleshooting and rollback](docs/DEPLOYMENT.md#troubleshooting-and-rollback)
- [Development changelog](CHANGELOG.md)
- [Contribution and evidence requirements](CONTRIBUTING.md)
- [Security and private reporting](SECURITY.md)
- [Release readiness and limitations](docs/RELEASE_READINESS.md)

## License

ALU is distributed as a combined work under [GPL-3.0-only](LICENSE). Inherited code from 2kiss/flash-attention-rdna2 was originally licensed under Apache-2.0; its original license and applicable notices remain in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt) and [NOTICE](NOTICE). See [source provenance](docs/PURITY.md) for the known lineage, review scope, and outstanding release checks. Earlier releases and upstream code retain the rights granted under their respective original licenses.
