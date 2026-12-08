# Concurrency and graph-capture contract

Correction 11 removes process-global mutable GEMM storage, separates warmup
from runtime dispatch, and makes ownership constraints explicit for stateful
operations. It changes development source only. Rebuild the matching engine
and add-on before qualification; existing release wheels are unchanged.

## Stateless operations

- W4A16 decode/prefill output, split-K accumulators and dequantized weights,
  and FP16/BA GEMV split-K scratch are invocation-owned tensors. PyTorch's
  stream-aware caching allocator owns the storage, including graph-private
  allocation pools during capture. The old capture hooks are compatibility
  no-ops; they cannot select global buffers. Retain the graph and all static
  inputs and outputs for the required lifetime.
- Skinny tuning caches contain scalar plans keyed by device ordinal, shape and
  output precision. Qwen add-on verification is device-local; measured
  small-M plans are keyed by device and shape. Cold runtime dispatch uses a
  legal deterministic split, not events or synchronization. Explicit tuning
  and verification must finish before any concurrent capture. Use
  `skinny_tune(W, x, f16=True)` during isolated warmup for measured plans.
- Attention native dropout is eager-only because host seeds would repeat on
  graph replay. BF16 backward is eager-only because its scaling reads
  reduction results on the host. Fixed-shape inference attention remains
  eligible; dynamic metadata must be provided in fixed-address tensors.
- For paged attention, prefer invocation-owned output/scratch. Explicit
  `DecodeWorkspace` reuse is limited to its creating device and stream,
  geometry and nonoverlapping execution. The reusable output is overwritten
  by the next call; consume or copy it before reuse. For capture, allocate on
  the actual capture stream before capture and pass `serialized_graph=True`.
  This is a caller promise: no overlapping replay, no concurrent use, no
  sharing of graph memory pools between independently replayable graphs.
- Across streams, callers must order tensor producers and consumers using
  stream waits/events and preserve allocator lifetime (record_stream or an
  equivalent explicit lifetime guarantee). Independent buffers do not remove
  this requirement.

## GDN state

Writable positive slot IDs must be unique within each decode batch and within
the selected cache bounds. Null/padding IDs <= 0 retain their prior treatment.
The development native validation kernel reads indices on the execution
stream, so changing graph input values is checked on every replay. Modern
vLLM paths validate before stock convolution and again at the native
recurrence boundary; legacy two-kernel decode validates before mutation.
A device trap is asynchronous and fatal: stop the worker and discard its
state, never retry or assume the state was not changed. The check uses a
pairwise scan; measure its overhead at the planned batch sizes.

Concurrent operations must own disjoint writable recurrent/convolution slots
and cache pages or be ordered by the caller. ALU does not implement the host
scheduler, per-request leases, graph replay locks, speculative rollback or
prefix copy-on-write. In particular, same-slot updates across distinct
streams or graphs are unsupported, even if each call has unique indices.
The historical fully fused GDN v3 entry point now rejects calls because
non-cooperative inter-workgroup spin barriers have no guaranteed residency.
The v4/v2 recurrence and separate convolution paths remain available.

## Host Custom AllReduce (C16-F05)

The Correction 16 physical report observed nonfinite model logits on
multi-GPU graph serving with the ALU-enabled host custom all-reduce, in
two model families. Disabling that component restored inference in the
reported bisection; native ALU QuickReduce was already off. This is a
containment of the identified unsafe route, not a demonstrated repair of
the host custom kernel itself.

The initial platform capability is only a candidate: the final vLLM
configuration must explicitly enforce eager execution, have no CUDA graph
mode and no encoder graph request, and permit custom all-reduce. Before
host communicator allocation, all TP ranks on the registered Gloo CPU
group must agree. A rank veto disables the host custom path for all ranks;
failed agreement aborts startup. Missing or unknown model configuration
is not permission to enable. Unqualified TP transports cannot establish
the startup agreement. Graph-enabled managed launchers additionally pass
the host disable option. The safety restriction cannot be bypassed by
ALU_FORCE, ALU_FORCE_CUSTOM_AR or ALU_QR_SERIALIZED_GRAPH.

A worker initialized with the host custom route must not capture it later.
Unexpected capture is rejected rather than changing collective routes.
Do not change these startup controls while workers are running. The host
setter is only used to turn the custom path off before construction; a
negative consensus remains conservative for subsequent groups in that
process. No vLLM source files are modified. Other host collective routes
remain subject to host eligibility and are not independently qualified
by this policy.

This leaves eager host custom AR eligible, preserves the tuned graph
configuration and does not change the separate QuickReduce protocol.
Physical verification of the new engine Python wheel, including TP2/TP4
graphs, eager control arms, actual collective routing, nonfinite counts
and numerical equivalence, remains required. See GPU_QUALIFICATION.md.

## QuickReduce

Lifecycle ABI 4 requires all ranks to agree on execution and topology policy
in addition to the ABI, device identity, capacity and threshold checks.
The experimental peer-link route requires four startup probe rounds after
IPC bind and before production stream binding or graph capture. These probes
use disjoint scratch and do not establish concurrent replay safety. By default vLLM native
QuickReduce requires an explicitly eager model configuration. It binds its
IPC communicator to the first submitting stream; subsequent different-stream
submissions or capture are rejected, not silently rerouted mid-collective.
Graph-capable or unknown vLLM serving configurations collectively retain the
host collective unless the operator explicitly sets:

    ALU_QR_SERIALIZED_GRAPH=1

Set this uniformly before startup only for an operator-qualified workload
whose capture, graph replay, eager submissions and teardown are strictly
ordered on every rank. Graph replay bypasses Python and native host dispatch;
no host lock can make arbitrary concurrent replay safe. Never run overlapping
graphs or streams against the same QuickReduce communicator, and never reuse
a destroyed communicator in a captured graph. Stop and destroy captured
graphs before collective teardown. All ranks must issue identical collective
order and payload metadata. Force and HSA compatibility controls do not waive
these requirements. See QUICKREDUCE.md.

## Validation and release gates

Run CPU checks from the checkout:

    python -m unittest discover -s tests -p 'test_concurrency_policy.py' -v
    python -m unittest discover -s tests -p 'test_quickreduce_protocol.py' -v

After building and installing the corrected engine, use an isolated gfx1030
device to run the opt-in GPU regressions:

    ALU_TEST_CONCURRENCY_GPU=1 python -m unittest discover -s tests -p 'test_concurrency_gpu.py' -v

These tests exercise independent W4A16 outputs and concurrent streams,
independent graph pools, cold skinny capture and valid GDN slots. Run
invalid-slot tests in disposable processes because device traps are fatal.
Qualify real TP2/TP4 serialized QuickReduce graph replay, eager/graph route
selection, graph lifetime, scheduler slot/page ownership, mixed prefill and
decode, speculative decode and memory reclamation. Measure peak VRAM
(including graph pools), capture time, latency and throughput against the
previous source and host baseline. Per-invocation dequantization may raise
peak memory and the new validation and allocation policy may change latency.
No physical GPU execution, full ROCm compilation, multi-rank graph replay or
performance qualification is implied by the CPU tests.
