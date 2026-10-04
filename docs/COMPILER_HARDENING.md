# Compiler policy and Linux build

Complete source tree, version **0.6.0**, targeting **Linux, ROCm, gfx1030**. Decode ABI
is **3**. The native extension exports `COMPILER_POLICY_ID` and `CXX_STANDARD` so a build
helper can reject a stale binary.

## Floating-point and language policy

Every supported host and HIP build entry point uses:

```text
-O3 -std=c++20 -fno-fast-math -fno-finite-math-only -ffp-contract=on
```

This removes the blanket assumption that NaNs and infinities cannot occur. Real negative
infinity remains the empty-row LSE result (not a finite sentinel). Explicit HIP math
intrinsics are unchanged — this is not a claim that arbitrary NaN/Inf inputs are
IEEE-exact or that approximate intrinsics were eliminated. Optimizer output, rounding,
register use, and speed can change and must be measured.

`package/alu_build_policy.py` is shared by the extension and the standalone helpers. The
policy header rejects an older language standard, blanket fast-math, and finite-only
compilation; applicable Clang NaN/infinity diagnostics are errors. The build helper
enables `-Werror` and audits the full wheel build log for warnings. Unsafe environment
flags and command-line override hooks are rejected.

PyTorch keeps CUDA-spelling APIs and the `nvcc` argument key on ROCm — these are required
by its extension contract.

## Build and install

Python 3.11+, in the ROCm PyTorch environment, from the complete source root:

```bash
bash tools/build_rocm_linux.sh
```

Builds and installs only ALU Attention; does not upgrade PyTorch/vLLM/ROCm/drivers. Uses
PyTorch's packaged `_rocm_sdk_devel`/`_rocm_sdk_core` via
`tools/activate_pytorch_rocm_sdk.sh`; fails explicitly if that SDK is unavailable. Do not
replace the package in an environment used by a live production process. The build runs in
a clean snapshot under `qualification/`; generated HIP source and stale objects are
excluded. A standalone sdist containing only `package/` is **not** a supported build
artifact — native includes need `kernels/`.

For upstream-compatible import names, install the optional compatibility package after
ALU:

```bash
python -m pip install --no-deps --no-build-isolation ./compat
```

## Full qualification

```bash
ALU_TEST_DEVICE=0 bash tools/rebuild_compiler_hardened.sh
```

Builds/installs as above, then runs the HIP compiler probe, the prepared
empty-row/infinity configurations, and the smoke + full concurrency canaries; each failure
stops the run. Output is retained under
`qualification/compiler-hardening-<UTC timestamp>-<pid>/`.

Additional standalone/public-API coverage:

```bash
bash tools/build_kernel_gates.sh
python package/tests/run_checks.py
```

The single-rank numerical sweep tests TP-shaped local head geometries, not distributed
collectives. Use the serving framework to qualify actual TP1/2/4/8, MTP
accept/rollback, and RCCL/IFLB traffic.

## Host checks

```bash
python -m unittest discover -s tests -p 'test_*host.py' -v
python tools/verify_compiler_hardening.py --report qualification/host-compiler.json
```

The compiler probe runs floating-point assertions on each host compiler and checks that
deliberately incompatible modes fail. CPU checks do not establish HIP code generation or
GPU numerics.

## References

Compiler policy: https://clang.llvm.org/docs/UsersManual.html#controlling-floating-point-behavior
HIP allocator accounting: https://docs.pytorch.org/docs/main/notes/hip.html
