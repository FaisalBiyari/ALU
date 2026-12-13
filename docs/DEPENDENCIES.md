# Dependency qualification and SBOM (Correction 19)

No approved production dependency lock is distributed yet. The previous
ROCm 10.0.0 observations are not a complete reproducible dependency closure.

## Exact upstream inputs and outstanding compatibility

The dependency verifier checks the reviewed vLLM 0.34.0 commit
`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` source blobs:
setup.py, requirements/common.txt, requirements/rocm.txt,
requirements/build/rock.txt, requirements/build/rust.txt and pyproject.toml.
The actual ROCm get_requirements path includes common + ROCm requirements
and, for TheRock gfx1030, device extras of torch, torchvision and rocm.

The pinned build/rock recipe declares ROCm 7.14.0 torch/vision/audio/Triton,
while pyproject declares generic torch 2.14.0. ALU's reviewed non-isolated
build uses an explicit prepared ROCm 10.0.0 stack. The checker replaces
only those generic/older build stack pins with the separately approved
exact ROCm stack; it retains all other runtime/build constraints. It
requires matching core/devel/libraries/gfx1030 SDK packages and the
selected device extras. Actual wheel metadata must agree; do not edit
METADATA, RECORD, dependency requirements or pretend a resolver conflict
is solved by no-deps. Review pip, pybind11, Rust/Cargo and all compiler
inputs separately.

The ROCm requirements constrain setuptools to >=78.1.1,<80.0.0.
[GHSA-h35f-9h28-mq5c](https://github.com/advisories/GHSA-h35f-9h28-mq5c)
is fixed in 83.0.0 (macOS normalization/sdist scope);
[GHSA-xmj3-9gf7-h52w](https://github.com/advisories/GHSA-xmj3-9gf7-h52w)
is fixed in 84.1.0 (Windows legacy wheel installation scope).
These are version-range findings, not evidence of exploitation on the
Linux target. Keep Linux-only source staging, exact wheel inventory and
no legacy installation. The constraints require a separately reviewed
upstream-compatible remediation or documented scoped risk decision;
do not silently increase the allowed version. TileLang 0.1.10 and
apache-tvm-ffi 0.1.11 are also exact pinned requirements, not arbitrary
upgrade candidates. Review native ABI and import compatibility before
any dependency substitution.

## Offline verification

Acquire one selected wheel per distribution from authenticated reviewed
publisher sources, including all transitive dependencies and extras.
Do not install any of them to inspect metadata. Retain exact publisher
metadata, release source/provenance and artifact hashes independently of
the downloaded directory. A local hash does not authenticate its publisher.

Prepare a private JSON plan with schema 1, host_commit (the exact pinned
SHA above), target (python_full_version, glibc_minor, platform_release and
platform_version of the intended Linux x86_64 CPython 3.12 environment),
stack (exact canonical versions for torch, torchvision, torchaudio,
triton and rocm) and additional_roots (approved extra PEP 508 requirements
for the selected build/use case). No local-version or compiler substitution
is automatic. The plan must represent the real target, not the CPU runner.

The approved inventory has schema 1, plan_sha256 and wheels (list of
objects with filename, size, sha256 and publisher_evidence_sha256).
The latter identifies the separately retained publisher evidence, not a
cryptographic verification of its contents by this checker. Hash and approve
both control files independently. Use a dedicated directory containing
exactly the approved wheels and no unreviewed alternatives.

```bash
python -I scripts/verify_dependency_wheelhouse.py \
  --plan "$PLAN" --plan-sha256 "$APPROVED_PLAN_SHA" \
  --inventory "$INVENTORY" --inventory-sha256 "$APPROVED_INVENTORY_SHA" \
  --upstream-source "$PINNED_VLLM_SOURCE" --wheelhouse "$WHEELHOUSE" \
  --output-dir "$NEW_PRIVATE_REVIEW_DIR"
```

The verifier checks the file bytes, exact distribution/version identity,
CPython/platform tags, Python requirements, ZIP/RECORD inventory and hashes,
direct URL rejection, transitive metadata/marker/extras closure and
unreferenced packages. It emits a candidate hash lock, a closure report
and CycloneDX 1.6 wheelhouse SBOM. It never installs or executes a wheel.
The generated lock is a research candidate pending review; check the
upstream builder's validate_lock contract and test it in a fresh isolated
environment before approving it. The checker uses the supplied target
marker environment and declared tags; only actual target execution can
verify native libc/ROCm/driver compatibility.

Screen all exact selected package identities against maintained advisory
databases, including local-version/vendor coverage limitations. Review
license texts and native shared libraries separately (ELF dependencies,
ROCm SDK, compiler, Rust/Cargo, CMake FetchContent and system packages).
The wheelhouse SBOM records declared metadata and artifact hashes; it is
not a complete installed/native SBOM or license conclusion. Retain
independent vulnerability/redistribution decisions, exact build receipt,
full runtime SBOM and install/rollback qualification before release.
Do not upload private manifests or supplier receipts to public CI.

## Public advisory screen

The separate hosted advisory workflow verifies the six exact pinned upstream
source files and queries OSV only for exact public upstream root requirements
and the CPU-test package pins (including the SCM test dependency). For a local
CPU Torch build it also screens the public base version. Results identify
advisory IDs, not exploitability or supplier-specific binary coverage. An
advisory match fails this independent review job; a network, pagination or
response-coverage error is not a clean result. Unresolved requirements and the
actual complete vendor/runtime/build closure still need their own audit.
No private wheelhouse manifests, host data, private package names or logs are
submitted to the service by the workflow.

## CPU test security remediation

The CPU-only pins were revised after the exact-identity advisory screen:
setuptools 84.1.0, wheel 0.46.2, filelock 4.5.2, fsspec 2026.6.0 and
Torch 2.13.0+cpu. The PyPI wheel digests come from the exact release file
pages (https://pypi.org/project/NAME/VERSION/); binary MarkupSafe and NumPy
pins select CPython 3.12 Linux x86_64 wheels. The CPU Torch digest candidate
was independently reported in [this public PyTorch forum discussion](https://discuss.pytorch.org/t/build-provenance-and-component-notice-evidence-for-one-exact-torch-cpu-wheel/225950).
The test workflow requires the official publisher index to corroborate it
before pip downloads and verifies the wheel. This is not a publisher build
attestation or production artifact approval. Verify the actual CPU and OSV
workflow outcomes after every change. These updates do not relax any
upstream production ROCm dependency constraint or qualify native ABI.
