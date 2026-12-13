# Building ALU from source

This is the source-build recipe for Linux x86_64, CPython 3.12,
ROCm-enabled PyTorch matching the vLLM 0.34.0 environment, and the
gfx1030 device-code target. Other target architectures are not qualified
by this recipe. See [hardware compatibility](HARDWARE.md) for runtime gating. A clean native build and installed ABI checks have passed on one gfx1030 stack; see the dated qualification record below. Other stacks require qualification.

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

Use the source-only wrapper rather than directly running setup.py. The
development tree no longer tracks prebuilt libraries. The wrapper creates a new temporary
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
python -I alu_wheel_contract.py engine dist/source-build/alu_attn-0.14.0a1-cp312-cp312-linux_x86_64.whl
python -I alu_wheel_contract.py addon dist/source-build/alu_qwen3827-0.10.0a1-py3-none-any.whl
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
The ten historical prebuilt libraries are retired from the current development
tree after acceptance of the reported clean-build qualification. Historical
commits, tags and release assets remain unchanged. CI rejects tracked compiled
artifacts and wheels.


## Qualification record (2026-12-05)

The operator's submitted qualification report records the following physical
test results for reviewed commit `a685d3522cb618ab4b48c50adccc0ca52c0a6b43`
and tree `153c30f93b24ffffa1cc2cc77b7eb36c5e3bc020`. The report, raw logs
and resulting wheel files remain private. This is a bounded qualification
of the named revision on one stack, not a release-wide guarantee.

| Item | Reported configuration or result |
| --- | --- |
| Hardware | Four Radeon Pro W6800X, native gfx1030, nominal 32 GB each; 12/12 directional peer-access pairs |
| OS and Python | Ubuntu 26.04.1 LTS, Linux x86_64, CPython 3.12.16 |
| Host stack | vLLM 0.34.0+rocm100, PyTorch 2.13.0+rocm10.0.0, HIP 7.15.26333, TheRock 10.0.0, Triton 3.8.0+git669b31ac.rocm10.0.0 |
| Native build | 10/10 freshly compiled extensions; zero compiler warnings reported; gfx1030 code objects verified using LLVM |
| Wheel and ABI | Both wheel contracts passed; 10/10 native members matched installed hashes, RECORD, build identity, imports, ABI markers and callable interfaces |
| GPU smoke | 8/8 passed, zero skipped |
| QuickReduce | TP2 and TP4, normal and reversed ordering; all four standalone tests passed |
| Hardware policy | Native gfx1030 detection; no HSA override or ALU_FORCE in the baseline; standalone QR test explicitly selects its native route |
| Bounded serving | Qwen3.8-27B FP16 and GPTQ INT4, TP4 eager, 8192 context, 0.85 GPU utilization; inference passed after text-only launcher workaround |

Native source identity:
`5a6145dda5dbd174b68cd448ffe5f1921961fdbe2d9b6542ec441b1e38457222`.
The previously qualified engine wheel SHA-256 is
`dce8f90481e8700b429944c85a424b93d3522631c715347865672be28d400f70`;
the matching add-on wheel SHA-256 is
`5dcfbc11e78913912acd8965c89d8de694e671fad323d350709507bb8e8536db`.
These identify the private test artifacts, not published release assets.

The initial Qwen qualification launcher failed multimodal profiling (F1).
The operator reproduced successful bounded startup by adding
`--language-model-only` and `--skip-mm-profiling`. Commit
`810cd96b458b42659b3eda3242b1ab294433781e` adds these flags to both
versioned Qwen launchers in either profile and fixes isolated wheel CLI
imports (F2). Hosted CPU Run #5 passed both regression tests (133 applicable
tests passed, eight GPU-only skips). A fresh physical test of the corrected
launcher remains pending. The broken SDK roc-obj-ls tool (F3) was worked
around with LLVM device-code inspection; F4 was repeated logging of F1.

The closeout does not modify native compilation inputs or package Python
sources. Previously qualified wheels are not claimed to have been built
from the closeout commit. The operator used an independent copy of a
known-compatible host environment, not a from-scratch dependency installation;
network egress was not firewalled. Full attention and GDN numerical coverage,
BF16, production-scale TP and graph serving, authentication, benchmarks,
independent installation and final privacy/licensing review remain release
gates. See [NUMERICS.md](NUMERICS.md) and [CI.md](CI.md).


## Correction 16.5.1: separate LDS-compatible host build

The reviewed vLLM v0.34.0 commit is
`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`, with unified-attention
source blob `3cb96878b1246bdc94b9d8b2ed79b95804f83f4a`.
Build from a trusted local copy of that tag in a fresh build venv:

```bash
"$BUILD_VENV/bin/python" -I scripts/build_vllm_host.py \
  --source "$VLLM_SOURCE" --commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca \
  --gpu-arch gfx1030 --lds-fp16 \
  --output-dir "$NEW_PRIVATE_HOST_WHEEL_DIR"
```

Either --lds-fp16 or --lds-bf16 produces the same precision-selectable
host source variant; the selected build option is recorded in the build
report. The runtime option is separate and must match --dtype. No
option enables itself by default. The existing dependency-lock
requirements apply. This mode refuses source drift, an existing output
directory and --install. The disposable clone receives only two inserted
policy blocks in the approved upstream module; its license and copyright
notices remain intact. Inspect the wheel and vllm-lds-build.json, record
its SHA-256, and install without dependency resolution into a separate
disposable host qualification venv using trusted local wheel staging.
Do not replace the baseline wheel or production environment. Distinguish
the private variant by its digest and build evidence; the upstream
package version is unchanged. The previous BF16-only LDS host build is
not accepted by the revised verification policy. No LDS host wheel is
published by ALU.

### Correction 16.8 integrity update

The pinned upstream module is exactly 57487 bytes, SHA-256
`4f376e7a028866d3bff3c28839d0f9ea2e09257d1bfb2e0e666e2fd623bc2ff7`.
The Git blob, byte count and SHA-256 must all match. CPU CI downloads
only this public pinned source file and verifies the exact reversible
patch and Python compilation; it does not build vLLM. The revised host
variant is `c16.9-lds-v4`. Rebuild it; older LDS variants and privately
patched wheels do not establish this identity. Qualification requires
an approved wheel SHA-256, matching filename/metadata, installed package
bytes and RECORD, and an isolated SDK-prepared import-origin receipt.
The normal 0.34.0 local version label remains supported, including
`0.34.0+g62d4bc3c7.rocm100`. The later C16.13 correction addresses the dirty-tree version rejection
without weakening the host version contract.
The native D256 source change also requires a fresh engine build.


## Correction 16.7: native qualification receipts

The clean ROCm build/install runner retains each step's command, private
worker.log, exit code, duration and IPC receipt where applicable. It
executes the two installed-wheel GPU smoke modules directly rather than
nesting a separate process-group supervisor. All four tests per module
must pass with no skips. It stops at the first failed step, preserves
logs, and checks the approved checkout again before accepting smoke.
The runner uses the reserved idle host; it never kills unrelated GPU
clients. Use a newly provisioned venv without old import shims.

For standalone GPU smoke on an installed matching stack:

```bash
ALU_CI_ISOLATED_RUNNER=1 "$VENV/bin/python" -I scripts/run_ci_tests.py \
  --mode gpu --output-dir "$NEW_PRIVATE_SMOKE_REPORT"
```

The parent derives the SDK loader environment before starting each
isolated child; do not invoke the internal --module/--report mode without
the prepared startup environment. If --output-dir is omitted the runner
prints a private /tmp evidence directory; for durable evidence use an
explicit directory outside the checkout. It is not deleted by the runner.
Use the individual step log paths for detailed diagnostics. CPU CI remains
independent of ROCm.


## Correction 16.9: separately verified host compatibility builds

The pinned vLLM 0.34.0 ROCm platform reports gfx1030 as numeric
capability (10,3). CUDA-family predicates can confuse this with SM100.
The upstream kernel warmup invokes a CUDA-only BF16x3 router warmup
without an is_cuda() check, before even inspecting eligible layers.
The compatibility build adds an explicit CUDA guard at that call site
and before its import, and guards the adjacent CUDA-only ll_bf16 and
CuTeDSL warmups. The D256 large-head attention tuning is also guarded
by is_cuda(). No global platform predicate, installed-file patch,
CUDA dependency shim or blanket JIT warmup disable is used.

Build the guard-only host in a dedicated prepared build venv:

```bash
"$BUILD_VENV/bin/python" -I scripts/build_vllm_host.py \
  --source "$VLLM_SOURCE" --commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca \
  --gpu-arch gfx1030 --rocm-host-compat \
  --output-dir "$NEW_PRIVATE_GUARD_HOST_WHEEL_DIR"
```

This produces variant `c16.9-rocm-compat-v1` and
`vllm-rocm-host-build.json`. The original no-option host build retains the upstream SCM version path;
retain that wheel independently. See C16.13 for build-input validation. Guard-only modifies only
the pinned warmup and attention modules. It does not contain LDS tiling
or invariant GEMM changes. Either existing LDS build flag produces
`c16.9-lds-v4`, with the same guards plus the explicitly gated
LDS policies. Do not combine the guard-only option with an LDS option.
All source edits are checked against exact preimage byte counts,
Git blobs and SHA-256s and reversed/compiled in CPU CI. Wheel and
installed-module checks verify the complete changed-module inventory,
distribution identity, RECORD and isolated import origins. No new
host wheel is distributed or installed automatically. Separate
environments and verified digests are required for each variant.

## Correction 16.13: exact host variant version (F-15)

The reviewed guard and LDS source changes intentionally dirty the disposable
checkout. Upstream SCM then reports a development version outside the vLLM
0.34.0 wheel contract. The builder now verifies the ROCm target, PyTorch
import/distribution identity and the actual SDK core version before setting
the pinned upstream VLLM_VERSION_OVERRIDE hook for the wheel-build subprocess
only. The currently reviewed recipe requires ROCm 10.0.0 (PyTorch's local
version rocm10.0.0 and the ROCm core library's version 10.0.0). The HIP API
version is not used as a substitute for the ROCm release. Missing or
conflicting SDK identity, unsupported release or CPU/CUDA backend refuses the
variant; do not invent a replacement label. Stock builds do not receive
the override.

The exact variant version is 0.34.0+g62d4bc3c7.rocm100. The guard-only and
both LDS selectors can produce the same wheel filename; keep each artifact,
receipt and approved SHA-256 in a separate directory. The version is not an
artifact identity. The receipt records the requested version, actual wheel
version, verified SDK/PyTorch observations, source commit, variant and module
digests. No independent SCM override, manual persistent version override,
wheel renaming or METADATA/RECORD modification is permitted. Inherited
nonempty version, precompiled-wheel, unreviewed source/CMake and FetchContent
overrides are refused in this builder (including stock); false precompiled
and suffix switches are discarded. Use a separately reviewed recipe if
additional source selection is genuinely required. Existing ROCm SDK and
architecture controls, local lock and pip checks remain in effect.

CPU CI exercises real builder dispatch with mocked compiler/SDK boundaries,
and the exact pinned upstream version hook using a temporary tagged Git
repository and hash-pinned setuptools-scm 8.3.1. The latter dependency is
only for the isolated CPU version regression, not a new host build pin.
The ROCm suffix and identity inputs in this fixture are simulated. Neither
test produces a qualified host wheel. The historical temporary override
build is not a clean-builder pass. A fresh, authorized clean build of stock,
guard-only, FP16 LDS and BF16 LDS (as required by the supported scope) with
no manual version override, and exact installed/import/ABI/RECORD and
physical qualification receipts, remain required before closing F-15.

## Correction 20: pinned host build receipts

For the exact reviewed gfx1030 host commit, the source builder now emits a
stock wheel-specific `.build.json` receipt as well as the existing guard/LDS
receipt files. It records the upstream source tree, builder SHA-256, actual
wheel identity, preimages, version policy and SHA-256 of the canonical lock
actually passed to pip. A pinned stock build using a reviewed lock probes the
same ROCm 10.0.0 identity as the patched recipe but retains the upstream SCM
version path (no override). The stack probe records imported and distribution
versions of both Torch and Triton. A no-lock stock build remains usable for
separately reviewed diagnostics, but has no sealed dependency-lock or stack
receipt and is not a signed release candidate. None of these build receipts
prove the full native binary provenance or actual GPU execution; retain the
independent compiler, installed dependency, runtime and qualification evidence.
