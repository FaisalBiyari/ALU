# Validation — ALU Attention 0.7.1

What was checked, and how to re-run it. **TL;DR: the rebuild is verified equivalent to 0.7.0.**

## The 0.7.1 rebuild (this is the point)

0.7.0's source was lost. 0.7.1 is a rebuild against the 0.7.0 ABI. Verified:

- ✅ Decode **ABI** matches the 0.7.0 layout exactly (same `DecParams`, same `ns_row` slot).
- ✅ Kernel **symbol set** identical (all decode kernels present, none missing).
- ✅ **Bit-identical decode output** vs the 0.7.0 binary on the same inputs.
- ✅ **240K decode** within **0.3%** of the recorded 0.7.0 number (µs/layer).
- ✅ 4 GPU object comparisons: 3 byte-identical; the decode object differs by build-only
  metadata, not by kernel logic.

## Feature matrix (what 0.7.x adds over 0.6.2)

- `ALU_DEC_NSPLIT_SCHED` — context-aware decode split schedule.
- head_dim 512 (forward + decode).
- Packed continuous batching + request-local causal masking.
- GQA decode G ∈ {1, 2, 3, 4, 6, 8}.

## How to re-run

```bash
bash tools/build_rocm_linux.sh                    # build + install
ALU_TEST_DEVICE=0 bash tools/rebuild_compiler_hardened.sh   # full qualification
python tests/test_linux_host.py                    # host unit tests (no GPU)
```
MTP acceptance on the vLLM side is covered by the prior-stack (vLLM integration) work, not here.

## Reproduce the 240K number

Isolated decode microbench at 240K context, rank-local TP4 shape (Hq=6, Hk=1, D=256, blk=1024).
See `lab/` for the harness.
