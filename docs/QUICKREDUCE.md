# QuickReduce distributed lifecycle (development)

Correction 10 preserves the gfx1030 FP16 QuickReduce v5 reduction algorithms,
local TP2/TP4 scope and inclusive 327680-byte routing boundary. Correction 16.11
bumps the native lifecycle ABI to 4, adding a separately fenced experimental
peer-link specialization and startup IPC probes. Correction 11's execution
policy agreement is retained. Old bundled libraries are rejected by development
Python code; rebuild the entire engine before qualification. Existing release
wheels and launchers are unchanged.

## Collective initialization

Every member of a supported Gloo CPU group using ALUPlatform enters the same
handshake, including ranks whose local ALU policy is disabled, GPU is
ineligible, or native library is missing. The host communicator remains intact.

1. Prepare: vote on local capability, model dtype, selected visible device,
   native ABI, native capacity, two-shot threshold, and serialized graph policy. A local failure is a
   group-wide rejection. Require distinct physical identifiers and PCI BDFs,
   a common Linux kernel boot ID, and unanimous topology policy. The default
   still requires the host's fully-connected predicate. The explicit peer-link
   alternative requires each rank to check all outgoing HIP peer-access edges
   by exact visible PCI identity. A common boot ID does not establish IPC
   namespace/access; the bind vote tests that.
2. Stage/export: allocate and initialize the uncached buffer on the explicitly
   selected visible GPU ordinal (not the distributed rank). Exchange the
   handle only after all ranks report their local outcome.
3. Bind: validate handle count/storage and import peers, tracking each
   successful mapping. For the experimental peer-link route, also require all
   four real startup probe rounds on all ranks before activation.
4. When active, agree on PyNccl availability for the host complement at startup.
   If it is not available on all ranks, use the device process group's
   all-reduce on all ranks. Unexpected failure after selecting a route is fatal,
   never a reason to launch another collective on only one rank.

Force and HSA overrides still affect hardware eligibility only. They do not
waive distinct-device, topology, ABI, capacity, precision or consensus checks,
or enable the experimental peer-link route.
ALU_AR_2SHOT_THRESH is in half elements, defaults to 16384, and must be an
integer in [0,200000]; all ranks must agree. Other tuning defaults are unchanged.

## Correction 16.11: experimental peer-link / PCIe route

The host's fully-connected predicate can reject PCIe peer groups even when
directional GPU copies work. Do not weaken the default predicate. In a
reserved, disposable qualification worker only, set both startup flags
uniformly on every rank:

    ALU_CI_ISOLATED_RUNNER=1
    ALU_QR_ALLOW_PCIE=1

This explicitly requests the experimental specialization even on a host
where the old predicate would pass, allowing a fenced-vs-default XGMI
control. It is not a detected PCIe link type, an assertion that every PCIe
path works, or a performance-based choice. The vLLM integration limits
the experimental route to TP communicators; standalone smoke uses the
explicit local group. Master/compat/component disable, BF16, batch-invariant
mode, unsupported group sizes, ABI mismatch and graph policy still win.
A rank-local opt-in or failure to provide the isolated-runner marker
rejects the group's requested route.

Every rank checks HIP directional peer access from its owning visible
ordinal to every other member, resolving each member's PCI BDF in that
process's visible inventory. Hidden, ambiguous or unsupported peers reject
before staging; no guessing from global ordinals, global peer-enable,
ACS/IOMMU change, or skipped hardware check. Copy capability alone is not
proof of GPU-originated peer access or memory ordering.

After unanimous import, each rank executes four bounded rounds on its
actual uncached IPC allocation. Disjoint startup scratch holds peer-specific
seeds, rank/destination/round payloads and flags. A GPU kernel reads each
peer's seed, writes distinct vectors through the imported remote mappings
using the raw buffer access primitives, fences on every producer lane,
publishes release flags, acquires incoming flags with a bounded poll count,
and checks every received word. The group votes after each completed round.
A completed logical data/flag mismatch rejects after coordinated quiesce,
close and release. Diagnostic bits 1/2/4 indicate seed mismatch, flag
timeout, and payload mismatch respectively. A runtime/launch/transport
failure after probe submission is fatal; restart the isolated group rather
than attempting a different collective or freeing exporters with uncertain
peer state. A driver can still hang or fault: the external qualification
watchdog and disposable-worker reset remain necessary.

The native experimental entry refuses reduction before the four successful
local probe rounds. The probe does not bind the production stream or mutate
the production sequence/parity regions. Experimental reduction uses the same
FP16 algorithm, thresholds, tiling and routing size as the existing route,
with a separate compile-time specialization using per-producer
`__threadfence_system()` before each of the three remote publish sites.
Release/acquire flags and existing timeout/trap behavior are retained.
The startup test is a bounded observation, not a proof of compiler lowering,
arbitrary PCIe fabric ordering, all workloads, graph safety or performance.
Inspect target ISA/system scope and test sustained physical execution.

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
collective. The peer-link specialization does add device-side system fences
before flag publication; the default specialization retains its existing
fence-free algorithm. Cross-stream execution, simultaneous graph replay, memory ordering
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

    ALU_CI_ISOLATED_RUNNER=1 ALU_TEST_QR_GPU=1 torchrun --standalone --nproc-per-node=2 tests/quickreduce_gpu_smoke.py
    ALU_CI_ISOLATED_RUNNER=1 ALU_TEST_QR_GPU=1 ALU_QR_TEST_REVERSE=1 torchrun --standalone --nproc-per-node=4 tests/quickreduce_gpu_smoke.py

Use operator-approved visibility and HSA overrides as needed. The smoke program checks both reduction modes, changing tile counts, boundary
payloads, rank-local strided/misaligned views, explicit close, one-rank disable
and mixed peer-policy rejection. It compares 24 exact FP16 sums with RCCL
and the independent result, six seeded fractional cases with the ordered
CPU FP16 and FP64 references, and optional serialized graph replay. It
records per-rank observed GPU identities, actual successful probe counts,
and small latency observations; these are not serving benchmarks. Use the
verified-wheel controller with --qr-peer-link for experimental qualification
(see GPU_QUALIFICATION.md), not an inherited production flag. A directly
invoked experimental smoke additionally needs ALU_QR_ALLOW_PCIE=1 and
ALU_QR_TEST_PEER=1.

This is not a substitute for full distributed qualification: test actual
IPC failure injection in disposable processes, wrong-current-device and
restricted visibility, sustained replay and multiple streams, and both
numerical and latency behavior on each supported topology. Earlier native
build or GPU reports do not qualify this ABI 4 revision. Fresh ROCm compilation,
physical peer probes, smoke and serving verification are still required.

## C16.12 model and extended physical tests

The native controller's --qr-extended flag requires 256 queued changing
payload checks, 128 serialized graph output checks when requested, real
post-export/post-bind rollback, selected-device negative controls and fresh
group recovery on every rank. It is not actual mid-import driver fault or
lost-rank injection. Sealed QR serving/full-logit cells explicitly compare
qr-reference with qr-host-clique or qr-peer-link; host custom AR is off in
all these arms. Require observed TP rank initialization and actual route
submission, not capability banners. See DUAL_HOST_REQUALIFICATION.md;
physical execution, graph replay and real host teardown review remain open.
