# ALU Attention 0.6.2

**AMD RDNA2 / gfx1030 FlashAttention HIP kernels — now with MTP support in the vLLM adapter.**

## What's new in 0.6.2

- **1 file changed:** `integrations/vllm/alu_attn.py` (the vLLM backend adapter).
- **What it does:** KV-shared attention layers (MTP assistant draft layers) now route to the paged `_C.dec` path.
- **Result:** speculative decoding (MTP) works for Gemma 4 in vLLM. All 5 Gemma 4 models verified.
- **Native HIP kernels: unchanged.** Same wheel, same ABI 3, same build.
- **Everything from 0.6.0 still stands:** head_dim 512, packed continuous batching, GQA 1/2/3/4/6/8.

## MTP verified (measured, not claimed)

Hardware: 4× Radeon PRO W6800X (gfx1030), TP4, vLLM 0.30.0, fp16.

| model | context | KV pool (tokens) | max concurrency | ALU |
|---|---:|---:|---:|---|
| gemma-4-31B-it + MTP (K=2) | 262,144 | 378,786 | 1.44× | 4/4 ranks |
| gemma-4-E2B-it + MTP (K=2) | 131,072 | 3,215,164 | 24.53× | 4/4 ranks |
| gemma-4-E4B-it + MTP (K=2) | 131,072 | 2,133,233 | 16.28× | 4/4 ranks |
| Qwen3.8-27B + MTP (K=2, built-in head) | 262,144 | 882,290 | 3.37× | 4/4 ranks |

- All four: **health OK, real chat/completion requests returned correct text.**
- Qwen3.8-27B MTP acceptance: **80.0%** mean (per-position 0.92 / 0.68).
- MTP = `{"method": "mtp", "num_speculative_tokens": K}` — plus the model path for assistant-based drafts (Gemma 4 uses Google's official `*-assistant` checkpoints).

## What's in 0.6.0 (all still valid)

- **head_dim 512** — D-split forward + register-resident 512-dim decode. Lets Gemma-4 full-attention layers run natively.
- **Packed continuous batching** — many requests in one native call, request-local causal masking.
- **GQA decode groups 1, 2, 3, 4, 6, 8** — rank-local TP1/2/4/8 layouts, no padding.
- **Compiler hardening** — C++20, NaN/infinity-preserving FP policy, `-O3`, no blanket fast-math.

## Supported shapes

```
SUPPORTED_HEAD_DIMS = 16 32 48 64 80 96 112 128 160 192 224 256 512
SUPPORTED_GQA       = 1  2  3  4  6  8
```

Unsupported shapes raise — never silently fall back to a dense reference.

## Environment

- Linux, Python 3.11+, ROCm-enabled PyTorch, gfx1030 GPU.
- Dual Radeon PRO W6800X Duo (4 dies) up to 8× Radeon PRO V620.
- One ROCm runtime per process. Full checkout (incl. `kernels/`) required to build.

## Build and install

```bash
bash tools/build_rocm_linux.sh          # build + install
```

+ qualification suite (compiler/edge/concurrency):

```bash
ALU_TEST_DEVICE=0 bash tools/rebuild_compiler_hardened.sh
```

Optional `flash_attn` compat dist (separate install):

```bash
python -m pip install --no-deps --no-build-isolation ./compat
```

## Usage

```python
import torch
from alu_attn import flash_attn_func

q = torch.randn(1, 1024, 6, 128, device="cuda", dtype=torch.float16)
out = flash_attn_func(q, q, q, causal=True)
```

Packed paged serving: `alu_attn.paged_attention` → [CONCURRENCY](docs/CONCURRENCY.md).

## Tensor parallelism

Attention is rank-local. The serving framework owns scheduling, KV-head replication,
collectives, IFLB/RCCL. For a 24-Q / 4-KV model:

| TP | local Q heads | local KV heads | GQA |
|---:|---:|---:|---:|
| 1 | 24 | 4 | 6 |
| 2 | 12 | 2 | 6 |
| 4 | 6 | 1 | 6 |
| 8 | 3 | 1 | 3 |

G=3 and G=6 decode kernels are instantiated → no head padding on any rank.

## vLLM integration

- Adapter: `integrations/vllm/alu_attn.py` — drop into `vllm/v1/attention/backends/`.
- Backend name: `ALU_ATTN`. Inherited only for vLLM metadata + KV-cache contract.
- Forward path is 100% ALU HIP kernels (`_C.dec`).
- MTP: assistant draft (KV-shared) layers take the paged path automatically.
- Details: [VLLM_INTEGRATION](docs/VLLM_INTEGRATION.md).

## Host checks (no GPU)

```bash
python -m unittest discover -s tests -p 'test_*host.py' -v
python tools/verify_compiler_hardening.py --report qualification/host-compiler.json
```

## Lineage

Based on **[2kiss/flash-attention-rdna2](https://github.com/2kiss/flash-attention-rdna2)**.
Apache License 2.0 (`LICENSE`, `NOTICE`). Original `Copyright 2026 2kiss` retained.
