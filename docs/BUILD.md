# Building ALU from source

This is the source-build recipe for Linux x86_64, CPython 3.12,
ROCm-enabled PyTorch matching the vLLM 0.34.0 environment, and the
gfx1030 device-code target. Other target architectures are not qualified
by this recipe. See [hardware compatibility](HARDWARE.md) for runtime gating. Source builds are still pending end-to-end ROCm validation.

## Prerequisites

Use the same Python and ROCm development/runtime stack that will load the
extensions. Install the build tools (setuptools, wheel, packaging and ninja) into that
environment. The add-on requires setuptools >=77 (for SPDX license metadata);
use a version compatible with the vLLM build environment, such as >=77,<80.
The pinned host build and reviewed dependency-lock workflow are described in
[deployment](DEPLOYMENT.md). Activate the environment and ensure ROCM_HOME points to the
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
python scripts/build_addon_wheel.py --output-dir dist/source-build
```

Use the source-only wrapper, rather than directly running setup.py in the
repository with tracked prebuilt libraries. The wrapper creates a new temporary
directory, copies only Python code, native inputs and required license/build
files, compiles all ten extensions through setuptools and PyTorch, verifies
the exact native member inventory and ELF signatures, and checks the full wheel contract before copying the resulting
wheel to the requested directory. It does not install anything or download
dependencies. It refuses to overwrite a wheel that already exists.
The add-on wrapper independently stages only the declared top-level Python
package and its build metadata, README and license. It does not reuse an old
build directory or native library. Both wrappers require the wheel contract
to pass before saving their output.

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

The two legacy GDN files were originally recovered byte-for-byte from ALU commit
`8d32828cb95e2aed574419da7bb609d26d9997bd`. This establishes their historical
source location, not that the currently distributed binary was built from
that exact revision or that all of its provenance is cleared. The legacy
decoder assumes FP16 state; do not force the legacy route for FP32 state.
The legacy wrapper now includes explicit dtype and layout guards. Do not regard recovered legacy code as numerically qualified.

## Wheel and plugin checks

The build wrappers enforce the strict source-build wheel contract. To recheck
an existing development wheel against its source checkout, run:

```bash
python alu_wheel_contract.py engine dist/source-build/alu_attn-0.14.0a1-cp312-cp312-linux_x86_64.whl
python alu_wheel_contract.py addon dist/source-build/alu_qwen3827-0.10.0a1-py3-none-any.whl
```

The verifier checks an exact inventory of Python modules and native libraries,
source and license bytes, every RECORD hash and size, package versions,
Python and dependency metadata, wheel tags, and the exact three declared
entry points. It rejects duplicate or unsafe archive paths and unexpected
files. The check does not prove compiled binary provenance or execution.

In a fresh target Python 3.12 / vLLM 0.34.0 environment, install the matching
development wheels using the checksum-verifying installer described in
[deployment](DEPLOYMENT.md). After installation, use the SDK runtime
environment to run these checks:

```bash
python scripts/check_installed_plugins.py
ALU_DISABLE=1 python scripts/check_installed_plugins.py --expect-platform inactive
python scripts/check_installed_plugins.py --expect-platform active
ALU_PLATFORM_COMPAT_ONLY=1 python scripts/check_installed_plugins.py --expect-platform active
```

The last command assumes visible ROCm devices and either automatic gfx1030
eligibility or an explicit compatibility choice. The historical
`HSA_OVERRIDE_GFX_VERSION=10.3.0` launcher setting remains supported.
See [hardware controls](HARDWARE.md); overrides/force are not proof of kernel correctness. The
script loads the installed entry-point callables and checks their versions,
origin paths, unique discovery names and import side effects. It optionally
invokes the platform factory, but never runs the general plugins outside
vLLM startup. Use `--engine-only` when the optional add-on is absent.
A real vLLM startup and kernel tests are still mandatory.

Importing `alu_attn` alone is now intentionally lightweight. It does not
load PyTorch, the native engine or vLLM. The public attention API loads on
first access; the compatibility alias still registers the optional Torch
operator. Consumers relying solely on import-side registration should call
`alu_attn.register_torch_op()` explicitly. The engine's general plugin also
registers that operator at runtime when the native backend is available.

## Validation and release limitations

See [native validation and launch errors](NATIVE_VALIDATION.md) for the native
metadata checks, checked tuning parameters, and opt-in GPU regression tests.

CPU-only checks:

```bash
python -m unittest discover -s tests -p 'test_build_manifest.py' -v
python -m unittest discover -s tests -p 'test_setup_contract.py' -v
python -m unittest discover -s tests -p 'test_version_metadata.py' -v
python -m unittest discover -s tests -p 'test_wheel_contract.py' -v
python -m unittest discover -s tests -p 'test_hardware_policy.py' -v
python -m unittest discover -s tests -p 'test_environment_policy.py' -v
python -m unittest discover -s tests -p 'test_numerical_policy.py' -v
```

These tests use synthetic fixtures and mocked build configuration. ELF
signature and member checks do not prove that a library can load or execute.
On the target stack, build a wheel from a clean checkout and test native
imports, kernel correctness, graph capture and vLLM startup/serving before
declaring the source build qualified. The precise-math flags do not guarantee
byte-for-byte identical binaries or numerical equivalence. See [numerical precision](NUMERICS.md) for the additional qualification matrix. Rebuild both matching wheels rather than pairing new Python with old native modules.

The development engine is 0.14.0a1 and the matching add-on is 0.10.0a1.
Use a separate local qualification environment, install the two matching
wheels together, and do not replace the existing 0.13.3 release assets.
See [versioning](VERSIONING.md) for the release/version contract.

## CI and native smoke qualification

See [automated testing and CI](CI.md). Hosted CPU CI checks the complete
source staging inventory and builds the real add-on wheel. Use the explicit
isolated ROCm qualification command to rebuild, install and smoke-test both
wheels on the target stack; this does not replace full serving qualification.

## Clean native build and ABI qualification (Correction 15)

The development engine must be built through the source-only wrapper. Each
of the ten native targets links a small common C++ build-identity export.
Its value identifies the exact native inputs and build configuration
(including transitive local headers), and the compiler policy. Changing
native inputs changes the expected identity; a documentation-only edit
does not. This is a consistency check, not cryptographic attestation of
the compiler, dependency provenance or the full build environment.

The wrapper also inspects real ELF64 x86-64 shared libraries, their Python
initializers, identity exports, dynamic dependencies and loader search
paths. Install-time validation compares the verified wheel member hashes
against the installed binaries and their RECORD entries, checks their
origin, reads the embedded identity and verifies the existing
component-specific ABI markers and exported callables. The two explicit
path loaders are checked under their actual initializer names. Importing
these extensions is not proof that the GPU kernels work.

Build output includes a private `*.build.json` report with source and
native member hashes and ELF inspection results. Do not publish reports
without reviewing them for sensitive environment details. The report
does not replace the trusted artifact digest or the qualification record.
Use GNU binutils (`readelf`) and a matching Linux x86-64 CPython 3.12
ROCm/PyTorch/vLLM 0.34.0 environment.

On an isolated, disposable ROCm worker, run the existing
`scripts/run_rocm_ci.py` qualification workflow as described in
[CI.md](CI.md). It requires an explicitly reviewed clean commit and a
fresh prepared virtual environment. Do not mark the clean build or ABI
qualification passed until this actually succeeds. GPU smoke results are
separate from comprehensive numerical and performance qualification.
Keep the historical prebuilt libraries and release assets unchanged
until the clean replacement artifacts have been independently verified.
