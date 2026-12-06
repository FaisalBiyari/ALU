# Native validation and launch errors (development)

Correction 9 hardens the native interfaces of the development engine.
The source changes do not alter published wheels, versioned launchers, or
HSA/force/disable policies. Rebuild the complete engine before using them.

- Shared host helpers validate dimension ranges, tensor devices, packed
  layouts, vector alignment and K-split divisibility. Checked integer parsing
  rejects malformed and out-of-range W4A16/GEMV tuning settings rather than
  allowing invalid launch geometry. Defaults remain unchanged.
- RMSNorm validates residual and weight metadata and honors caller epsilon;
  SwiGLU validates the output buffer, alignment and device. Small-M GEMM
  accepts M=2..12; mid-M accepts M=13..24 (the compiled instantiations).
  Incomplete final GEMM workgroups participate in barriers without accessing
  invalid rows. GEMV uses the real N rather than the padded grid width and
  retains split scratch ownership through both launches.
- Attention dense/varlen wrappers validate metadata and options and report
  immediate launch failures; unsupported forward/backward configurations no
  longer call abort. GPU-resident sequence lengths, page tables, and other
  indexing values still require scheduler-contract validation.
- GDN recurrence validates dimensions and layout; native slot upper bounds
  trap before an invalid state access. Null slots retain their prior handling.
  A device trap is an asynchronous fatal error, not recoverable stock
  fallback: discard affected request state and restart the worker if needed.
  Correction 11 adds device-side duplicate/bounds checks before convolution
  and recurrence, and disables the experimental v3 spin barrier. Cross-call
  writable slot ownership and remaining alias combinations are scheduler
  contracts; see [concurrency contract](CONCURRENCY.md).
- Checked HIP return codes report immediate launch errors without adding a
  device-wide synchronization. Skinny autotuning waits are restricted to explicit warmup
  outside concurrent graph capture. Asynchronous memory faults may surface later;
  successful launch is not proof of execution or numerical correctness.

## Tests

Run host-only limits tests from the source tree:

    python -m unittest discover -s tests -p test_native_validation.py -v

After building and installing both matching development wheels into a separate
ROCm environment, run the opt-in GPU tests from a neutral import path:

    ALU_TEST_NATIVE_GPU=1 python -m unittest discover -s tests -p test_native_validation.py -v

The GPU tests cover selected valid and malformed norm, activation and GEMM
inputs. They do not exhaust all ten native interfaces. Before release, add
negative tests for attention scheduler metadata and GDN state indices
(in disposable processes for device traps), W4A16 format and tuning, output
overlap, wrong current device, nondefault streams and graph replay. Verify
precision against NUMERICS.md and measure dispatch overhead.

QuickReduce device selection, IPC ownership, rank agreement and cleanup are
Correction 10. Capture and cross-request ownership are Correction 11. Neither
is certified by these changes. No complete ROCm build or GPU execution has
been performed for this correction at commit time.

## Correction 16.2 — FP16 attention backward (C16-F01)

The physical report at 54493ed9 observed unwritten FP16 gradients for batch
size >=2 despite successful HIP launch checks. Device-wide synchronization
changed the result; stream synchronization did not. Profiling perturbed
batch-one results too. Static inspection identified a concrete undefined-
behavior defect: HIP BwdParams had a trailing benchmark probe field absent
in the host declaration; the parameter crossed translation units by value.
This does not establish that this mismatch alone caused C16-F01.

The host and HIP use one parameter/launcher declaration now. Production
initializes probe to zero, refuses ablation, and uses immutable stage/variant
choices. The FP16 candidate launches one batch at a time on the caller's
stream (grid.z=1), rebasing input/output and LSE/workspace pointers while
preserving strides, ALiBi and the forward dropout seed. No device-wide or
stream synchronization is added between forward and backward. FP32 grid
selection and forward dispatch are unchanged.

Until physical qualification, native FP16 backward at B>1 rejects before
allocating gradients, including with force or HSA overrides. The explicit
ALU_EXPERIMENTAL_FP16_BATCH_BACKWARD=1 is solely for isolated eager testing
of the candidate, not production. There is no implicit reference fallback
or zero-filled substitute. The public autograd wrapper requires the new
ATTENTION_BACKWARD_ABI marker before calling native backward. A new native
wheel with matching source identity is required. Host CI checks the shared
layout and pointer rebasing. GPU qualification retains the original numeric
thresholds and adds direct/public refusal, batch/stride/stream, masked and
zero-gradient cases. BF16 backward, dropout and backward graph capture remain
unqualified. No GPU results are claimed for this correction.
