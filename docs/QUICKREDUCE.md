# QuickReduce distributed lifecycle (development)

Correction 10 preserves the gfx1030 FP16 QuickReduce v5 reduction algorithms,
local TP2/TP4 scope and inclusive 327680-byte routing boundary. The native
lifecycle ABI is now 3 (Correction 11 adds execution policy agreement). Old bundled libraries are rejected by development
Python code; rebuild the entire engine before qualification. Existing release
wheels and launchers are unchanged.

## Collective initialization

Every member of a supported Gloo CPU group using ALUPlatform enters the same
handshake, including ranks whose local ALU policy is disabled, GPU is
ineligible, or native library is missing. The host communicator remains intact.

1. Prepare: vote on local capability, model dtype, selected visible device,
   native ABI, native capacity, two-shot threshold, and serialized graph policy. A local failure is a
   group-wide rejection. Require distinct physical identifiers and PCI BDFs,
   a common Linux kernel boot ID, and a fully connected peer clique. A common
   boot ID does not establish IPC namespace/access; the bind vote tests that.
2. Stage/export: allocate and initialize the uncached buffer on the explicitly
   selected visible GPU ordinal (not the distributed rank). Exchange the
   handle only after all ranks report their local outcome.
3. Bind: validate handle count/storage and import peers, tracking each
   successful mapping. Activate QuickReduce only after every bind succeeds.
4. When active, agree on PyNccl availability for the host complement at startup.
   If it is not available on all ranks, use the device process group's
   all-reduce on all ranks. Unexpected failure after selecting a route is fatal,
   never a reason to launch another collective on only one rank.

Force and HSA overrides still affect hardware eligibility only. They do not
waive distinct-device, topology, ABI, capacity, precision or consensus checks.
ALU_AR_2SHOT_THRESH is in half elements, defaults to 16384, and must be an
integer in [0,200000]; all ranks must agree. Other tuning defaults are unchanged.

## Runtime contract

FP16 payloads with positive element counts, byte counts divisible by 16, and
payloads <= 327680 bytes select QuickReduce in an active group. BF16, larger or unsupported
payloads select the host complement. Rank-local pointer alignment and strides
cannot determine the collective route: an eligible noncontiguous or unaligned
view is materialized as an aligned contiguous input before native execution.
The normal contiguous aligned path does not copy the input. The native
interface checks the owning device, storage layout, alignment, output shape,
non-aliasing, dtype, capacity and valid opaque communicator IDs. It uses the
current stream for the selected device.

Ranks **must** issue the same collectives in the same order, with matching
shape, dtype and payload size. The implementation does not exchange metadata
on each hot-path call. All ranks must use the same ALUPlatform and compatible
host communicator configuration before the handshake; it cannot rescue a
process that never enters it. Group transport failures require a worker-group
restart, not local fallback.

The native sequence is now per tile, so a workgroup cannot advance another
workgroup's sequence. Each tile alternates its own IPC parity regions; wrap
to the reserved zero flag is fatal. Peer flag waits use acquire ordering.
A wait timeout traps instead of allowing one lane to return before a
workgroup barrier. Such a trap is a fatal asynchronous GPU failure; diagnostics
are best effort and may be unavailable after a device fault. No additional
kernel launch or host/device synchronization is added per eligible aligned
collective. Cross-stream execution, simultaneous graph replay, memory ordering
on physical links and performance must still be qualified. The current
protocol assumes ordered execution per communicator. Development defaults
require eager serving and one owning stream; graph-capable serving retains
host collectives unless all ranks explicitly set ALU_QR_SERIALIZED_GRAPH=1.
That opt-in requires strictly serialized graph/eager use and graph destruction
before collective teardown. See [concurrency contract](CONCURRENCY.md).

## Rollback and shutdown

Every rank participates in rollback if staging or binding is rejected:

- Quiesce each owning device, then vote.
- Close all imported mappings, then vote.
- Only after every importer closes successfully, release local exporter,
  pointer table and diagnostic allocations.

Local native initialization failures before export are cleaned up best effort.
Partial import failures retain successful mappings for coordinated rollback.
A cleanup or agreement failure raises a fatal group error; do not free an
exporter while another process may still access it. In such a case, retained
allocations are left to process/driver termination. The native registry
rejects invalid or already-destroyed IDs. There is no Python destructor that
initiates collective teardown or frees an exporter unilaterally.

Call communicator destroy/QuickAllReduce.close collectively, before destroying
the CPU group, after stopping new submissions and graph replay, and in the
same group order on every participant. Device synchronization is confined to
initialization and teardown. Verify that vLLM 0.34 invokes the destroy hook
in this order during real-engine qualification.

## Validation

CPU-only tests (threaded simulated ranks, no GPU dependency):

    python -m unittest discover -s tests -p test_quickreduce_protocol.py -v

After building and installing the matching development wheel and vLLM,
run the opt-in smoke program on an isolated two- or four-GPU fully connected
gfx1030 group, with all other GPU work stopped:

    ALU_TEST_QR_GPU=1 torchrun --standalone --nproc-per-node=2 tests/quickreduce_gpu_smoke.py
    ALU_TEST_QR_GPU=1 ALU_QR_TEST_REVERSE=1 torchrun --standalone --nproc-per-node=4 tests/quickreduce_gpu_smoke.py

Use operator-approved visibility and HSA overrides as needed. The smoke program
checks both reduction modes, changing tile counts, boundary payloads,
rank-local strided/misaligned views, explicit close, and one-rank disable
consensus. This is not a substitute for the full distributed qualification:
test actual IPC failure injection in disposable processes, wrong-current-device
and restricted visibility, sustained replay and multiple streams, RCCL parity,
FP16 tolerances, and latency on each supported topology. CPU tests passed;
ROCm compilation and physical GPU execution have not been performed.
