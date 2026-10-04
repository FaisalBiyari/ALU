# Packed concurrency and MTP verification

`alu_attn.paged_attention` runs many requests in one native decode call. This page
documents the ABI, the request-local causal contract, the scratch policy, and the
optional vLLM adapter. Build policy is in [COMPILER_HARDENING](COMPILER_HARDENING.md).

## API

```text
q                 [allocated_query_rows, Hq, D]
query_start_loc   [requests + 1]       GPU int32
seq_lens          [requests]           GPU int32
block_table       [requests, max_blocks] GPU int32
K cache, V cache  [physical_blocks, page_size, Hkv, D]
```

Request `b` owns rows `query_start_loc[b]:query_start_loc[b+1]`. The HIP kernel finds
the request on the device — no per-request Python call, no offset copy to the CPU,
no split into separate requests. Repeated offsets are empty requests; rows after the
final offset are graph padding (zero output, `-inf` LSE). A zero-token call returns
without launching. Queries and caches keep their dtype and layout; block/token/head
strides are passed in, so head-major and token-major interleaved caches work. The
head dimension must have stride 1, cache axes must not overlap, and 16-bit rows stay
16-byte aligned for vector loads.

The legacy `flash_attn_with_kvcache` entry point routes packed queries through the
same operation. Use `paged_attention` directly for no-copy serving.

## Request-local MTP causality

Each request may carry its own number of query rows (linear speculative verification,
K proposed tokens → up to K+1 rows). This is the attention computation only: the
serving engine owns proposal generation, accept/reject, committed lengths, rollback,
and page allocation.

- **Read-only mode:** `seq_lens[b]` INCLUDES the query K/V already in cache. For
  query `j` of `Qb` rows: `query_position = seq_lens[b] - Qb + j`, and a key is
  visible iff `key_position <= query_position`.
- **Append mode:** `seq_lens[b]` is the length BEFORE the append; attention is
  computed over the post-append length. The primitive never increments or commits
  `seq_lens`; the caller supplies accepted lengths next call. Old speculative bytes
  beyond the committed length are ignored (this is length semantics, not masking).

Read-only prefix pages may be shared; a page that will be written needs exclusive
ownership or a copy first. Tree/branch masks and independent ragged append lengths are
not implemented. Mask semantics are bottom-right aligned.

## Split and scratch policy

The split heuristic uses `allocated_query_rows × local KV heads`, targeting four
workgroups per active CU, bounded by context capacity and at most 512 splits. A
caller may force a split count.

- One split: the workgroup writes output and LSE directly; no scratch, no combine.
- Otherwise scratch bytes = `4 × allocated_query_rows × Hq × num_splits × (D + 2)`.

`create_decode_workspace` allocates output, scratch, and optional LSE buffers outside
graph capture. They are caller-owned, not global. One workspace may be reused
serially (previous outputs are overwritten); simultaneous operations/streams/graphs/TP
ranks need independent writable buffers. Shared read-only cache access is fine;
ordering and writable-page ownership are the caller's duty.

Entry points guard the query device and launch on its current PyTorch stream; append
and attention use stream ordering, not a device-wide barrier. Graph replay may update
metadata values without changing captured addresses, shapes, strides, or the plan.

## Tensor parallelism (rank-local)

For the 24-query / 4-KV-head geometry:

| TP | query heads/rank | KV heads/rank | GQA ratio |
|---:|---:|---:|---:|
| 1 | 24 | 4 | 6 |
| 2 | 12 | 2 | 6 |
| 4 | 6  | 1 | 6 |
| 8 | 3  | 1 | 3 |

Native `G=3` and `G=6` decode kernels exist, so no head padding is required. ALU
implements no collectives; the framework owns sharding, IFLB/RCCL/XGMI/PCIe, and
rank construction. Single-GPU head-shape tests do not prove multi-rank behavior.

## Optional vLLM 0.30 adapter

`integrations/vllm/alu_attn.py` targets the public vLLM v0.30.0 Triton backend
contract. It inherits the metadata builder and a separate KV-cache update; its forward
must not append K/V again. It uses the packed GPU offsets, the complete logical batch,
the actual cache strides, and the existing output buffer. There is no B=1 gate and no
Hq-in-{3,6}-only gate, so the TP geometries above all route to ALU.

Routing: supported short-query batches go to ALU; `max_query_len > 16` falls back to
the inherited Triton path (`ALU_MAX_QUERY_LEN` changes the threshold, not a kernel
limit). Quantized KV, special masks, sinks, ALiBi variants, per-request causal tensors,
and other unsupported combinations also use Triton. `ALU_STRICT_DECODE=1` makes an
unsupported short-query fallback raise (prevents measuring Triton decode under the ALU
name); `ALU_DISABLE=1` forces fallback unless strict mode forbids it. Use separate
processes when comparing policies.

Bitwise batch-invariance is not promised: changing the split count can change the
floating-point reduction order. Correctness is tolerance-based.

## Capacity

For unshared full-attention pages on one rank:

```text
KV bytes = 2 * element_bytes * full_attention_layers * local_KV_heads * head_dim
           * page_size * sum_b ceil((length_b + reserved_lookahead_b) / page_size)
```

Count only the model's actual full-attention layers (not every layer of a hybrid).
The formula excludes weights, recurrent/linear-attention state, MTP state, activations,
graph pools, allocator fragmentation, and communication buffers. The 1024-token page
is the serving-qualification baseline; smaller power-of-two pages are accepted by
native code but need independent end-to-end qualification. CPU-only budget example:

```bash
python tools/concurrency_budget.py --attention-layers 10 --tp 4 \
  --requests 64 --context 32768 --lookahead 4
```

## Qualification

Build and test in a disposable clone and matching ROCm/PyTorch environment. The native
ABI is 3; an older extension must be rebuilt.

```bash
bash tools/build_rocm_linux.sh
python lab/concurrency_canary.py --device 0 --report qualification/smoke.json
python lab/concurrency_canary.py --device 0 --full  --report qualification/full.json
```

The GPU suite covers packed ragged requests, all TP head geometries, page boundaries,
separate/token-major/head-major storage, append/read-only modes, empty requests, graph
padding, non-default streams, dynamic graph metadata, shared read-only prefixes, and
future-token/cross-request isolation; the full sweep adds fp16/bf16/fp32, head dims
128/256, and query counts 1/2/3/5.

Install the adapter only into an explicitly selected vLLM clone:

```bash
python tools/install_vllm_backend.py --vllm-root "$VLLM_ROOT" --check-only
python tools/install_vllm_backend.py --vllm-root "$VLLM_ROOT"
```

The installer checks source-level API anchors, backs up changed files, and adds the ALU
registry entry; it does not import/test vLLM or alter other optimizations. For a serving
sweep, select `--attention-backend ALU --block-size 1024` and sweep `--max-num-seqs`
(1, 2, 4, …, 64) in separate runs — a test grid, not a literal value. Measure useful
accepted tokens/s, inter-token latency, p50/p95/p99 TTFT, MTP acceptance, memory peaks,
and preemptions; validate full model outputs against a known-good backend, not just
plausible text.

## Files

Shared decode ABI/index/scheduling headers live in `kernels/`; the native binding,
packed Python API, optional adapter, host tests, GPU canary, and capacity utility are in
this tree; the validation records and CPU-check details are in `../Validation.md`. New code and
documentation use English and ALU Attention naming; the original LICENSE is unchanged.
ALU Attention is based on kiss2's `2kiss/flash-attention-rdna2`.
