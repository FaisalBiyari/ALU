# ALU Attention

**Linux-only FlashAttention HIP kernels for AMD RDNA2 / gfx1030.**

Dense, varlen, and paged-cache attention — plus native decode for packed
continuous batching — built on HIP for RDNA2. The `flash_attn` import surface is
retained for drop-in compatibility; the engine lives in `alu_attn`.

## What's in 0.6.0

- **head_dim 512** — new D-split forward kernel (and an fp32 correctness kernel)
  plus a register-resident 512-dim decode. This is what lets full-attention layers
  with `head_dim` 512 run natively (e.g. Gemma-4). See [CONCURRENCY](docs/CONCURRENCY.md).
- **Packed continuous batching** — many requests in one native call, with
  request-local causal masking for linear speculative (MTP) verification.
- **Native GQA decode groups 1, 2, 3, 4, 6, 8** — covers rank-local TP1/2/4/8
  head layouts without padding.
- **Compiler hardening** — C++20, an explicit NaN/infinity-preserving floating-point
  policy, `-O3`, no blanket fast-math. See [COMPILER_HARDENING](docs/COMPILER_HARDENING.md).

## Supported head dimensions and GQA

```
SUPPORTED_HEAD_DIMS = 16 32 48 64 80 96 112 128 160 192 224 256 512
SUPPORTED_GQA       = 1  2  3  4  6  8        (rank-local query_heads / kv_heads)
```

Unsupported shapes raise an error — they are never silently routed to a dense
reference.

## Environment

Linux, Python 3.11+, a ROCm-enabled PyTorch build, and an AMD gfx1030 GPU.
Intended for dual Radeon PRO W6800X Duo (four dies) and up to eight Radeon PRO V620.
Use the packaged ROCm SDK next to PyTorch; do not mix a second ROCm runtime in the
same process. A complete checkout including `kernels/` is required to build.

## Build and install

From this source root, in your active ROCm PyTorch environment:

```bash
bash tools/build_rocm_linux.sh          # build + install, no GPU qualification
```

To also run the compiler/edge-case/concurrency qualification suite:

```bash
ALU_TEST_DEVICE=0 bash tools/rebuild_compiler_hardened.sh
```

The optional `flash_attn` compatibility distribution is a separate install:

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

PyTorch uses the `cuda` device/API spelling for HIP tensors — this is the normal
ROCm compatibility path. Packed paged-cache serving uses `alu_attn.paged_attention`
(see [CONCURRENCY](docs/CONCURRENCY.md) for offsets, cache lengths, and scratch
ownership).

## Tensor parallelism

Attention is rank-local. The serving framework owns scheduling, KV-head
replication, collectives, and IFLB/RCCL transport. For a 24-query / 4-KV-head
model:

| TP | local query heads | local KV heads | GQA ratio |
|---:|---:|---:|---:|
| 1  | 24 | 4 | 6 |
| 2  | 12 | 2 | 6 |
| 4  | 6  | 1 | 6 |
| 8  | 3  | 1 | 3 |

Native `G=3` and `G=6` decode kernels are instantiated, so no head padding is
needed on any of these ranks. An optional vLLM 0.30 adapter lives in
`integrations/vllm/alu_attn.py` — see [VLLM_INTEGRATION](docs/VLLM_INTEGRATION.md).

## Host checks (no GPU)

```bash
python -m unittest discover -s tests -p 'test_*host.py' -v
python tools/verify_compiler_hardening.py --report qualification/host-compiler.json
```

## Lineage

ALU Attention is based on
**[2kiss/flash-attention-rdna2](https://github.com/2kiss/flash-attention-rdna2)**
and is distributed under the **Apache License 2.0** (see `LICENSE` and `NOTICE`).
The original `Copyright 2026 2kiss` notice is retained.

## Historical measurements

`lab/BASELINE_2026-07-20.md` and `PLAN.md` retain the original RX 6800 XT
forward/decode numbers (forward ~19.7 TFLOP/s at S=16384; decode ~505–528 GB/s
≈ 99% of bandwidth). They are historical records, not claims about this release.
