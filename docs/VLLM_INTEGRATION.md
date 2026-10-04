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
