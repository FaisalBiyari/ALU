# ALU Attention 0.8.0

FlashAttention HIP kernels for **AMD RDNA2 / gfx1030**. Drop-in `flash_attn` replacement
with paged decode, a context-aware decode split schedule, packed continuous batching, and
MTP (speculative) support in the vLLM adapter.

## Versions (read this first)

| Component | Version | What it is |
|---|---|---|
| **ALU Attention** (`alu_attn` package) | **0.8.0** | The kernel package. **0.8.0 adds `gdn_dec`** - a new Gated-Delta-Net (GDN) decode primitive (see below). |
| **prior-stack** (RDNA2 Optimization) | **0.10.4** | The vLLM-side optimization/integration line (this adapter + MTP routing + dispatch debug). |
| **vLLM** | 0.30.0 | Upstream framework the adapter targets. |

- **ALU Attention** = the kernels + the `flash_attn`-compatible API → version **0.7.1**.
- **prior-stack** = the optimization work on top of vLLM → version **0.10.4**. It is a separate
  axis from ALU; the two move independently.
- **vLLM** keeps its own upstream version. We do not re-version vLLM.

## 0.8.0 - GDN (Gated-Delta-Net) decode primitive

New **algorithm family**: `gdn_dec` is a fused linear-attention / RNN state-update
kernel (the gated delta rule), not softmax attention. It is a drop-in for vLLM's
`fused_recurrent_gated_delta_rule_packed_decode` (same inputs/outputs), dispatched
from the GDN layer with `VLLM_ROCM_GFX1030_GDN_ALU=1`.

- One 256-thread workgroup per (token, value-head); K=V=128; fp32 state.
- Takes **explicit tensor strides** (frameworks feed strided views - see CHANGELOG).
- Verified bit-exact vs the fp32 Triton reference; ~4x faster recurrent-only
  (11 us vs 45 us at B=1). Full details + the honest bug log: `CHANGELOG.md`.

## 0.7.0 → 0.7.1 (rebuild)

- 0.7.0 added a **context-aware decode split schedule** (`ALU_DEC_NSPLIT_SCHED`).
- The original 0.7.0 source was **lost**. 0.7.1 is a **rebuild** against the 0.7.0 ABI.
- It is **not byte-identical** to the original 0.7.0 binary — that is why it is 0.7.1, not 0.7.0.
- Verified before release: same decode ABI, same kernel symbol set, **bit-identical decode
  output**, 240K decode within 0.3% of the recorded 0.7.0 number.

## What's in 0.7.1

- **Decode split schedule** — `ALU_DEC_NSPLIT_SCHED=1` enables a per-row split that scales
  with context length (shorter context → fewer splits → less combine overhead). Default
  **off** = legacy fixed-nsplit decode (byte-identical).
- **head_dim 512** forward + decode (Gemma-4 full-attention).
- **Packed continuous batching** — many requests in one call, request-local causal masking.
- **GQA decode** groups 1, 2, 3, 4, 6, 8 — rank-local TP1/2/4/8, no head padding.
- **Compiler hardening** — C++20, NaN/Inf-preserving FP policy, `-O3`, no blanket fast-math.

## Supported shapes

```
SUPPORTED_HEAD_DIMS = 16 32 48 64 80 96 112 128 160 192 224 256 512
SUPPORTED_GQA       = 1  2  3  4  6  8
```
Unsupported shapes **raise** — never a silent dense fallback.

## Environment

- Linux, Python 3.11+, ROCm PyTorch, gfx1030 GPU.
- Dual Radeon PRO W6800X Duo (4 dies) up to 8× Radeon PRO V620.
- One ROCm runtime per process. Full checkout (incl. `kernels/`) required to build.

## Build and install

```bash
bash tools/build_rocm_linux.sh          # build + install
```
Optional qualification suite (compiler/edge/concurrency):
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

## vLLM integration (prior-stack 0.10.4)

- Adapter: `integrations/vllm/alu_attn.py` → drop into `vllm/v1/attention/backends/`.
- Backend name `ALU_ATTN`; forward path is 100% ALU HIP kernels (`_C.dec`).
- MTP: KV-shared draft layers auto-route to the paged path.
- `ALU_DISPATCH_DEBUG=1`: log the FRESH/SPP/DEC dispatch mix (diagnostics only).
- Details: [VLLM_INTEGRATION](docs/VLLM_INTEGRATION.md).

## Tensor parallelism

Attention is rank-local; vLLM owns scheduling, KV replication, collectives, IFLB/RCCL.

| TP | local Q | local KV | GQA |
|---:|---:|---:|---:|
| 1 | 24 | 4 | 6 |
| 2 | 12 | 2 | 6 |
| 4 | 6 | 1 | 6 |
| 8 | 3 | 1 | 3 |

G=3 and G=6 decode kernels are instantiated → no head padding on any rank.

## Lineage

Based on **[2kiss/flash-attention-rdna2](https://github.com/2kiss/flash-attention-rdna2)**.
Apache-2.0 (`LICENSE`, `NOTICE`).
