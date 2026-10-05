# vLLM integration

This tree includes an optional vLLM 0.30 adapter (`integrations/vllm/alu_attn.py`)
plus the native ABI features it needs. The serving framework (vLLM) owns scheduling,
KV-head replication, collectives, and IFLB/RCCL transport; ALU Attention is
rank-local attention only.

## Native ABI the adapter relies on

- **Interleaved paged KV rows.** `kv_row` = row stride in elements (`0` infers the
  actual tensor strides; head-major views should use `0`); `v_off` = V offset in
  elements (`0` = separate K/V). For a combined `[K|V]` row, pass
  `kv_row=2*head_dim`, `v_off=head_dim`; K and V may share one backing tensor. The
  public flash-attn-compatible API still uses separate K/V caches.
- **Tensor-parallel rank-local GQA.** Native `G=3` and `G=6` decode kernels are
  instantiated, so the TP1/2/4/8 local head layouts (24/4, 12/2, 6/1, 3/1) need no
  head padding. `lab/tp_attention_canary.py` verifies all four against a PyTorch
  reference, including the TP8 path under a CUDA/HIP graph.
- **Current-stream execution.** Launches on PyTorch's current CUDA-spelling stream;
  append and attention are ordered by the stream — no device-wide
  `hipDeviceSynchronize`.
- **CU-aware split planning.** Targets four workgroups per active CU (reads the
  device CU count), not a fixed 72-CU assumption.

## What stays in vLLM (not in this package)

- Registering the ALU backend in vLLM's registry.
- Adapting the vLLM 0.30 Triton metadata builder and forward contract (the adapter
  inherits these).
- Mapping vLLM's KV-cache tensor to `kv_row` / `v_off`.
- Choosing the block size (the validated integration uses 1024; native code accepts
  power-of-two pages).
- vLLM-specific environment and backend-disable flags.

Install the adapter into a disposable vLLM clone:

```bash
python tools/install_vllm_backend.py --vllm-root "$VLLM_ROOT" --check-only
python tools/install_vllm_backend.py --vllm-root "$VLLM_ROOT"
```

The adapter targets the Apache-2.0 vLLM v0.30.0 Triton backend contract. See
[CONCURRENCY](CONCURRENCY.md) for the packed-cache offsets, scratch ownership, and
routing policy.

## MTP / speculative decoding (0.6.2)

The adapter supports KV-shared attention layers — the draft layers of a Gemma 4
MTP **assistant** (`is_kv_shared_layer=True`). They do not compute their own K/V;
they read the target's K/V from the shared paged cache.

- Fresh-prefill fast path requires the layer's *current* K/V tensors.
- KV-shared layers have none (`key`/`value` are `None`).
- The adapter detects this and routes to the **paged `_C.dec` path**, which reads
  K/V from the shared cache (the native "MTP verification" path).

Verified on gfx1030 (4× W6800X, TP4, vLLM 0.30.0, fp16):

| draft model | context | KV pool | max concurrency |
|---|---:|---:|---:|
| gemma-4-31B-it + assistant (K=2) | 262,144 | 378,786 | 1.44× |
| gemma-4-E2B-it + assistant (K=2) | 131,072 | 3,215,164 | 24.53× |
| gemma-4-E4B-it + assistant (K=2) | 131,072 | 2,133,233 | 16.28× |

Pass the assistant explicitly:

```bash
--speculative-config '{"method":"mtp","model":"<assistant>","num_speculative_tokens":2}'
```

Built-in MTP heads (e.g. Qwen 3.5 `mtp_num_hidden_layers=1`) need no assistant:

```bash
--speculative-config '{"method":"mtp","num_speculative_tokens":2}'
```

Qwen3.8-27B + MTP (K=2): acceptance 80.0% mean (0.92 / 0.68 per position),
KV pool 882,290, 3.37× concurrency @ 262,144 context.
