# Validation

What was checked for this tree and how to reproduce it. Decode ABI is **3**.

## Build

- `tools/build_rocm_linux.sh` builds a warning-free wheel (`-Werror`) from a clean
  source snapshot. It does not upgrade PyTorch/vLLM/ROCm/drivers.
- The extension reports version **0.6.0**, ABI 3, and `COMPILER_POLICY_ID`/`CXX_STANDARD`;
  a stale binary is rejected by the build helper.

## Host / CPU checks

- Python unit and contract tests (`python -m unittest discover -s tests -p
  'test_*host.py' -v`).
- Compiler floating-point policy contract (12 runtime assertions per host compiler;
  deliberately incompatible fast-math/finite-only modes are rejected; Clang LLVM IR is
  audited for unsafe finite-value assumptions).
- Shared C++/Python request-index, mask, and split/scratch helpers are cross-checked
  against each other and a CPU oracle (see `validation/linux/`).

CPU checks establish host-side behavior; they do not establish GPU code generation or
device numerics.

## GPU (gfx1030)

Qualification ran on the target hardware (dual Radeon PRO W6800X Duo, four dies, TP4):

- **head_dim 512 forward + decode gates** against an fp64 oracle, plus a full
  D16…D256 regression sweep — zero regression on the existing dimensions.
- **Gemma-4 31B-it** served with all four TP ranks selecting ALU Attention; decode
  measured **1.23–1.46× faster than TRITON_ATTN** (the gap widens with context), with
  exact text parity.
- **Multi-model compatibility** across dense and MoE models (including Gemma-4),
  language-model-only serving.

The native ABI changed to 3, so an older extension must be rebuilt before the GPU
suite. Use a disposable ROCm environment, not a live production server.

## Reproduce

```bash
bash tools/build_rocm_linux.sh
python -m unittest discover -s tests -p 'test_*host.py' -v
bash tools/rebuild_compiler_hardened.sh          # + edge-case & concurrency canaries
python lab/concurrency_canary.py --device 0 --full --report qualification/full.json
```

Machine-readable results are in `validation/`.
