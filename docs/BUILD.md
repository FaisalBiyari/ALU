# Building ALU from source

This is the source-build recipe for Linux x86_64, CPython 3.12,
ROCm-enabled PyTorch matching the vLLM 0.34.0 environment, and the
gfx1030 device-code target. Other target architectures are not qualified
by this recipe. Source builds are still pending end-to-end ROCm validation.

## Prerequisites

Use the same Python and ROCm development/runtime stack that will load the
extensions. Install the build tools (setuptools, wheel and ninja) into that
environment. The add-on requires setuptools >=77 (for SPDX license metadata);
use a version compatible with the vLLM build environment, such as >=77,<80.
The release's vLLM build script documents the required SDK
layout. Activate the environment and ensure ROCM_HOME points to the
development SDK, not just the runtime. The host C++ compiler should be Clang
compatible with the installed PyTorch ABI.

From the root of a complete, clean checkout:

```bash
source /path/to/vllm-venv/bin/activate
export PYTORCH_ROCM_ARCH=gfx1030
# Set ROCM_HOME to the development SDK if activation did not set it.
test -x "$ROCM_HOME/bin/hipcc"
export PATH="$ROCM_HOME/bin:$ROCM_HOME/lib/llvm/bin:$PATH"
python scripts/build_engine_wheel.py --output-dir dist/source-build
python -m pip wheel --no-build-isolation --no-deps --no-index --no-cache-dir \
    --wheel-dir dist/source-build addons/alu_qwen3827
```

Use the source-only wrapper, rather than directly running setup.py in the
repository with tracked prebuilt libraries. The wrapper creates a new temporary
directory, copies only Python code, native inputs and required license/build
files, compiles all ten extensions through setuptools and PyTorch, verifies
the exact native member inventory and ELF signatures, and copies the resulting
wheel to the requested directory. It does not install anything or download
dependencies. It refuses to overwrite a wheel that already exists.

## Native targets

| Module | Main input |
| --- | --- |
| _C | csrc/dispatch.cpp and attention/GDN shims |
| fusednorm_ext | alu_fusednorm_hip.hip |
| gdn_decode_ext | alu_gdn_decode_ext.hip |
| gdn_fwd_h_ext | gdn_fwd_h_hip.hip |
| midsm_ext | alu_midsm_ext.hip |
| quickreduce/qr_gfx1030_vllm034.so | src/alu_ar/alu_ar_gfx1030_v5.cu |
| siluact_ext | alu_siluact_hip.hip |
| skinny | alu_skinny_v2_hip.hip |
| smallm_ext | alu_smallm_ext.hip |
| w4a16/alu_w4a16_ext.so | alu_w4a16.hip and alu_gemv.hip |

The full mapping and transitive quoted-include validation are in
`alu_build_manifest.py`. Eight modules use the normal CPython extension
suffix; QuickReduce and W4A16 use the exact names expected by their existing
explicit-path loaders. The engine build registers both existing vLLM entry
points. All native targets receive the existing precise-math compiler policy.

The two legacy GDN files were recovered byte-for-byte from ALU commit
`8d32828cb95e2aed574419da7bb609d26d9997bd`. This establishes their historical
source location, not that the currently distributed binary was built from
that exact revision or that all of its provenance is cleared. The legacy
decoder assumes FP16 state; do not force the legacy route for FP32 state.
Do not regard recovered legacy code as numerically qualified.

## Validation and release limitations

CPU-only checks:

```bash
python -m unittest discover -s tests -p 'test_build_manifest.py' -v
python -m unittest discover -s tests -p 'test_setup_contract.py' -v
python -m unittest discover -s tests -p 'test_version_metadata.py' -v
```

These tests use synthetic fixtures and mocked build configuration. ELF
signature and member checks do not prove that a library can load or execute.
On the target stack, build a wheel from a clean checkout and test native
imports, kernel correctness, graph capture and vLLM startup/serving before
declaring the source build qualified. The precise-math flags do not guarantee
byte-for-byte identical binaries or numerical equivalence.

The development engine is 0.14.0a1 and the matching add-on is 0.10.0a1.
Use a separate local qualification environment, install the two matching
wheels together, and do not replace the existing 0.13.3 release assets.
See [versioning](VERSIONING.md) for the release/version contract.
