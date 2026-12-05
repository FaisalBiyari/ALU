# ALU

Attention, GEMM, GDN, norm, activation, W4A16 and all-reduce kernels for **vLLM on AMD RDNA2 (gfx1030)**.
ALU builds on the Apache-2.0 RDNA2 attention implementation [2kiss/flash-attention-rdna2](https://github.com/2kiss/flash-attention-rdna2), with additional ALU kernels, dispatch, and model-specific optimizations. It is an out-of-tree vLLM integration using plugin entry points and selected runtime overrides, not a vLLM source fork. Ships as two wheels.

Verified on Qwen3.8-27B (fp16 + GPTQ-INT4), gemma-4-31B-it, and Muse Glimmer, TP1–TP8, 255K ctx: decode 31.7 t/s @ 4×W6800X, primed-traffic prefill +11% vs the tuned-fork reference, deep-context (64K–255K) ahead at every point.

## Version status

| Line | Engine (`alu-attn`) | Add-on (`alu-qwen3827`) |
|---|---|---|
| Development source (`main`, unqualified) | 0.14.0a1 | 0.10.0a1 |
| Existing published release | 0.13.3 | 0.9.16 |

Development builds are prereleases, not replacements for existing assets.
See [versioning and compatibility](docs/VERSIONING.md).

## What you get

| Piece | File | Job |
|---|---|---|
| Engine | `alu_attn` wheel | FA2-class attention (d256 fp16), skinny/N-cliff GEMM splits, fp32-native GDN decode, fused prefill scan, fused norm/act, QuickReduce TP all-reduce (≤320 KB), W4A16 GPTQ |
| Add-on | `alu_qwen3827` wheel | Qwen3.8-27B routing: which kernel for which shape, incl. lm_head decode swap |

## Benchmarks

To be added later.

## Requirements

- Linux x86_64, **Python 3.12**
- ROCm-enabled PyTorch. Automatic activation requires all visible devices to report `gfx1030`; explicit `HSA_OVERRIDE_GFX_VERSION=10.3.0` or `ALU_FORCE` supports operator-qualified compatible GPUs. See [hardware compatibility and controls](docs/HARDWARE.md). VRAM requirements depend on model, context and TP.
- vLLM **0.34.0** + its PyTorch ROCm stack (build: release asset `vLLM-0.34.0-Build.sh`)
- Multi-GPU TP: compatible ranks with uniform ALU configuration; QuickReduce additionally requires a supported local group size and a directly connected peer clique.

## Deployment (development)

The current source is unqualified. Use the matching development wheels, the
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

The clean-build wrapper compiles the ten native engine extensions rather than
reusing tracked binaries. Both build commands check wheel contents, metadata,
license files, entry points and RECORD hashes before saving an artifact.
See [build requirements and validation](docs/BUILD.md) and [numerical precision and qualification](docs/NUMERICS.md).
The source-build recipe produces the development pair, pending end-to-end ROCm
qualification. Install the two development wheels together in a separate test
environment; do not replace or mix them with existing release assets.

## Automated testing

The hosted CPU regression workflow runs on changes to `main` and pull
requests. See [CI and private ROCm qualification](docs/CI.md) for local
reproduction, native smoke tests and the separate hardware release gates.
No self-hosted GPU runner is enabled by this repository.

## License

ALU is distributed as a combined work under [GPL-3.0-only](LICENSE). Inherited code from 2kiss/flash-attention-rdna2 was originally licensed under Apache-2.0; its original license and applicable notices remain in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt) and [NOTICE](NOTICE). See [source provenance](docs/PURITY.md) for the known lineage, review scope, and outstanding release checks. Earlier releases and upstream code retain the rights granted under their respective original licenses.
