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

## ROCm 10.0.0 publisher inventory and selector boundary (2026-12-13)

The official AMD stable split indexes were checked for Linux x86_64 CPython
3.12. These are observed filenames, not approved hashes or a resolved lock:

- [Torch](https://stable.repo.amd.com/rocm/pytorch/whl-next/torch/): 2.13.0+rocm10.0.0.
- [TorchVision](https://stable.repo.amd.com/rocm/pytorch/whl-next/torchvision/): 0.28.0+rocm10.0.0.
- [Triton](https://stable.repo.amd.com/rocm/pytorch/whl-next/triton/): both 3.8.0+git4cff872c.rocm10.0.0 and 3.8.0+git669b31ac.rocm10.0.0. The latter matches the earlier observed stack; each candidate must satisfy actual Torch metadata.
- [TorchAudio](https://stable.repo.amd.com/rocm/pytorch/whl-next/torchaudio/): separately versioned 2.11-series packages are listed for ROCm 10.0.0; do not infer a nonexistent 2.13.0 wheel or assume compatibility from the ROCm suffix. Inspect the exact Requires-Dist constraints first.
- [ROCm selector](https://stable.repo.amd.com/rocm/core/whl-next/rocm/): the 10.0.0 artifact is a source distribution, not a ready-made wheel. Core and gfx1030 device SDK packages are separately listed as Linux wheels.

The source selector must be independently acquired by approved publisher hash,
reviewed (including dynamic metadata and device selection), and built twice
with identical reviewed offline CPU build inputs for gfx1030; compare output
bytes and active wheel metadata, then approve the resulting wheel digest and
source/build provenance. Do not feed the source archive into the production
binary-only installer. No selector has been built or approved by this review.
See the [AMD 10.0 documentation](https://rocm.docs.amd.com/en/docs-10.0.0/install/rocm.html)
for the libraries/devel/device extras. The dependency checker requests all
three for the selector and records every selected transitive extra in the
schema-2 closure. The generated lock preserves them explicitly; the candidate
verifier rejects actual host metadata selecting an extra absent from that lock.
This is a new lock format; regenerate any earlier schema-1 research closure.

## Hosted AMD archive research

The separate read-only ROCm 10.0 public archive research workflow examines
the exact Torch, TorchVision, two TorchAudio and two Triton wheel candidates
plus the selector source archive. It reads publisher indexes, downloads
bounded archives to temporary storage, verifies SHA-256 against any publisher
index fragment, validates wheel RECORD and metadata, and inspects selector
source member identities and static build declarations without extracting or
executing source. SDK/device/bootstrap packages are cataloged separately;
large device archives are not downloaded in this first pass. The public root
matrix checks actual wheel-to-wheel version constraints, not complete
transitive compatibility. Its source hash inventory is for subsequent
independent TheRock source reconciliation and reproducible isolated builds.
No downloaded package is installed; no selector is executed; no release or
research wheel is uploaded. A missing publisher hash is explicitly recorded
rather than treated as independent authentication. A passing research run
is not a release gate or approval of a vendor dependency lock.

## Actual root archive results (2026-12-13)

[Public research run 49160693144](https://github.com/FaisalBiyari/ALU/actions/runs/49160693144)
verified all six requested wheels against their internal RECORD and inspected
the 24,780-byte selector source. The observed public package metadata, exact
archive digests, public selector member inventory and root comparison matrix
are recorded in `ci/rocm100-research-observations.json`. None of the AMD
index links supplied a SHA-256 fragment. These are independently measured
byte digests from HTTPS publisher downloads, not independently approved
publisher signatures or production wheel hashes.

The actual Torch 2.13.0+rocm10.0.0 wheel requires exactly
triton==3.8.0+git4cff872c.rocm10.0.0. The previously observed
3.8.0+git669b31ac.rocm10.0.0 is a different, intact archive but conflicts
with that declared edge. Neither TorchAudio candidate declares a Torch
requirement; its binary/ABI compatibility must be assessed separately.
Preserve separate historical and metadata-compatible research arms; do not
edit Torch metadata or automatically change the production compiler.
The additional six SDK/device and three bootstrap artifacts are listed, not
yet archive verified. Full transitive closure and licensing remain open.

The selector source-review workflow repeats the exact source acquisition,
requires the observed digest and complete member inventory, and compares
static source bytes with independently retrieved public TheRock Git blobs.
Generated distribution metadata is split from its template and parsed as
only reviewed literal assignments and target append calls; arbitrary Python
is refused. The template prefix must also match a public Git blob. The
reviewed generator comparison blob comes from TheRock 50dc7263a723e19ebc4a30f41fa9a845857c3869.
This comparison does not prove the historical build revision. Source review
is not execution permission or reproducibility evidence; no selector build
is performed by this workflow.

## Paired ROCm 10.0 selector build research

Static review run 49161019124 independently matched all eleven static files
and the generated distribution template prefix. The exact template is public
TheRock Git blob f76df7993d6a5ccb625924dd23f185789ad7fd02; the reviewed literal
trailer SHA-256 is 80b30ca2591d1d86f767b13afcdd00fa1bcb14b12099de138fcf36a5c6e900c1.
The source default is gfx1010, so explicit gfx1030 selection is mandatory.
The result is frozen in ci/rocm100-selector-review.json as research evidence.

The paired-build workflow reacquires the exact archive and repeats its
source reconciliation before executing the reviewed setup backend. It uses
a digest-pinned Python OCI image and hash-pinned packaging, setuptools
84.1.0 and wheel build tools. Both disposable build containers are nonroot,
network-disabled, read-only except for private scratch, capability-dropped
and have no GPU devices, Docker socket or repository credentials. Build
outputs must be identical, pure Python, match the source files and select
the exact ROCm 10.0.0 core, libraries, devel and gfx1030 device packages.
The output archive is not published. The isolated selector build uses
setuptools independently of the upstream vLLM runtime constraint; it does
not change the production host requirements or establish native compatibility.
A reproducible research result still needs separate publisher/provenance,
license, dependency closure and target qualification approval.

The first paired build run (49161250733) stopped before setup execution: the
container's unrelated nonroot UID could not traverse the private tool wheel
directory. The container now uses the hosted nonroot runner UID/GID and
mode-0700 writable scratch, without relaxing its network or read-only mount
restrictions. Root runners are refused. This is a build fixture correction,
not a change to selector source, tools, or production dependencies.

## Device and SDK archive research

The dedicated SDK research workflow independently rechecks the nine frozen
public supplemental identities (four SDK components, two gfx1030 framework
device overlays and three bootstrap alternatives), then downloads and checks
the actual wheel bytes, target tags, complete RECORD and dependency metadata.
At most two 2-GiB archives coexist; scratch and expansion limits fail closed.
The research job never installs these native wheels, chooses a bootstrap
release automatically or treats a download limit as package absence. A
blocked archive remains unverified. Native ELF, driver, compiler and license
review remain separate from this static archive result.

## Verified paired selector and SDK research results (2026-12-13)

[Paired selector run 49161450523](https://github.com/FaisalBiyari/ALU/actions/runs/49161450523)
produced two byte-identical rocm-10.0.0-py3-none-any.whl files (29,175 bytes,
SHA-256 4d1a8f8fa1ebe9bfdc4a7feb97cc90aa5b2a013fa0a87871a2e87578c59721dc).
The actual built wheel's selected core, libraries, devel and gfx1030 device
requirements all pin 10.0.0; the generic device extra also selects gfx1030,
not the source archive's default gfx1010. Both outputs pass RECORD and exact
Python-source inventory verification. The wheels were temporary, not uploaded
or distributed. Reacquire and reproduce the same bytes for any later review.

[SDK archive research run 49161535687](https://github.com/FaisalBiyari/ALU/actions/runs/49161535687)
verified all nine additional public archives (1.682 GB total), including four SDK components, both gfx1030 overlays and all
three bootstrap alternatives. The overlay metadata pins matching Torch or
TorchVision builds and the exact gfx1030 device SDK. The SDK device wheel
pins the exact libraries wheel. All three bootstrap candidates declare only
an optional dev dependency; no runtime choice is implied by this observation.
The full actual metadata, measured hashes and build evidence are retained in
ci/rocm100-selector-sdk-observations.json, explicitly not an install lock.

The reproduced selector and all nine supplemental archives have zero license
files detected under their dist-info license/notice areas. That observation
alone does not establish absence of licenses elsewhere in the archive or
noncompliance; review actual package-wide notices and corresponding source,
including embedded native payloads. No vendor metadata or wheel has been
modified. The AMD index links provided no publisher digest fragments; measured
archive hashes and public Git reconciliation are not vendor signatures.
Proceed with strict metadata-compatible closure research using the exact
Torch-required Triton revision; keep the historical compiler as a distinct,
non-installable-by-strict-metadata comparator until separately remediated.
