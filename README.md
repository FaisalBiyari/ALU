# ALU

Attention, GEMM, GDN, norm, activation, W4A16 and all-reduce kernels for **vLLM on AMD RDNA2 (gfx1030/gfx1032)**.
100% written from scratch. No vLLM fork — official plugin entry points only. Ships as two wheels.

Verified on Qwen3.8-27B (fp16 + GPTQ-INT4), TP1–TP8, 255K ctx: decode 31.7 t/s @ 4×W6800X, primed-traffic prefill +11% vs the tuned-fork reference, deep-context (64K–255K) ahead at every point.

## What you get

| Piece | File | Job |
|---|---|---|
| Engine | `alu_attn` wheel | FA2-class attention (d256 fp16), skinny/N-cliff GEMM splits, fp32-native GDN decode, fused prefill scan, fused norm/act, QuickReduce TP all-reduce (≤320 KB), W4A16 GPTQ |
| Add-on | `alu_qwen3827` wheel | Qwen3.8-27B routing: which kernel for which shape, incl. lm_head decode swap |

## Requirements

- Linux x86_64, **Python 3.12**
- AMD RDNA2 GPU, 16 GB+: RX 6800/6900, W6800X/W6900X, V620 (gfx1030 line)
- vLLM **0.34.0** + its PyTorch ROCm stack (build: release asset `vLLM-0.34.0-Build.sh`)
- Multi-GPU TP: P2P-capable host (bare-metal ACS-off, or Proxmox + the P2P SeaBIOS)

## Install (binaries)

```bash
pip install alu_attn-0.13.1-cp312-cp312-linux_x86_64.whl \
            alu_qwen3827-0.9.14-py3-none-any.whl
bash vLLM-0.34.0-ALU-v0.13.1-Qwen3.8-27B-fp16-serve.sh
```

Wheels + scripts: [Releases](https://github.com/FaisalBiyari/ALU/releases). One-shot installer: `ALU-v0.13.1-Install.sh`.
Prove it engaged: server log must show the `[alu-attn]` capability report and `QUICK_REDUCE` in the all-reduce dispatch order.

## Build from scratch

```bash
git clone https://github.com/FaisalBiyari/ALU.git && cd ALU
source <vllm-0.34.0-venv>/bin/activate              # load-bearing: sets ROCm SDK env
export PYTORCH_ROCM_ARCH=gfx1030 HSA_OVERRIDE_GFX_VERSION=10.3.0
python setup.py -q bdist_wheel -o dist               # kernels/ + csrc/ -> engine + package
python src/alu_ar/build_v5/build.py                  # QuickReduce .so -> alu_attn/quickreduce/
pip wheel -q addons/alu_qwen3827 -w dist             # Qwen3.8 add-on (pure Python)
pip install dist/alu_attn-*.whl dist/alu_qwen3827-*.whl
```

Requires ROCm ≥ 6.4 devel (hipcc), torch installed, gfx1030 GPU present at build time.
Kernel policy (`alu_build_policy.py`) forbids fast-math reassociation — builds are bit-reproducible by design.

## Purity

Every line here was written for ALU — kernels, wrappers, and the flash-attn/vLLM-compatible API shims (behavior-compatible re-implementations; see `docs/PURITY.md`). Nothing is copied or vendored from vLLM, flash-attention, AITER, or ROCm samples.

## License

**GPL-3.0-or-later.** Derivative or linked distribution must be open source under the same license.
