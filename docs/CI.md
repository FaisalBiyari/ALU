# Automated testing and CI

## CPU regression (automatic)

The active workflow, .github/workflows/cpu.yml, runs on GitHub-hosted
Ubuntu 24.04 x64 for pushes and pull requests targeting main, and manual
dispatches. It uses Python 3.12 and CPU-only PyTorch. GitHub Actions are
pinned to full commit SHAs; checkout has read-only contents permission and
does not persist credentials. No secrets, self-hosted runner, release
publication, package upload, or GPU access are needed.

The exact CPU test package pins in ci/cpu-requirements.txt and the separately
pinned CPU torch wheel in ci/cpu-torch-requirements.txt are installed from
PyPI and the official PyTorch CPU index, respectively. Both locks are for
CPython 3.12 Linux x86_64 only. Every selected wheel has an exact SHA-256,
and the Torch index digest is checked before installation. These are test-only
pins, not a production ROCm dependency set. Installation is binary-only,
with pip check and no fallback to CUDA or ROCm downloads. Update the
pins and validate CI together when changing the test stack.

The runner scripts/run_ci_tests.py enforces the source-only tracked tree
(rejecting compiled artifact filenames and renamed ELF/static archives),
then checks tracked Python syntax, active shell syntax, the complete native
source include graph and clean source-only staging. Untracked local build
outputs are permitted. This guard prevents accidental artifact commits; it
is not a comprehensive binary or privacy audit. It runs every tests/test_*.py module in a new
interpreter to avoid mock/registration contamination. Only the
NativeGpuChecks and NativeConcurrencyTests test classes may skip in CPU
mode. Unexpected skips, missing modules/reports, expected failures,
empty suites, import errors, timeouts and nonzero exit codes fail the gate.
A host C++ compiler is mandatory for the native header/parser tests.
The workflow separately builds and verifies the real pure-Python add-on
wheel without native compilation or a published artifact. The engine wheel
contract is checked using synthetic fixtures; those ELF fixtures cannot
execute.

Run locally in a dedicated Python 3.12 CPU test venv:

```bash
python -m pip install --index-url https://pypi.org/simple --only-binary=:all: --no-deps --require-hashes -r ci/cpu-requirements.txt
python -I scripts/verify_cpu_torch_index.py
python -m pip install --index-url https://download.pytorch.org/whl/cpu --only-binary=:all: --no-deps --require-hashes -r ci/cpu-torch-requirements.txt
python -m pip check
python -I scripts/run_ci_tests.py
python -I scripts/build_addon_wheel.py --output-dir /path/to/new-private-output
```

The CPU runner clears inherited GPU and ALU policies so a local operator
override cannot change the expected unit-test results. Test fixtures cover
hardware/environment policy, numerical guards, integration ownership,
collective protocol, concurrency contracts, package and source inventory,
metadata, synthetic privacy scans, deployment and CI failure behavior.
The existing source-only build wrappers are still the authoritative native
build path. CPU tests are not a release or hardware qualification.

## ROCm native build and GPU smoke (explicit opt-in)

ALU is intended to become public. Never attach a persistent home-lab runner
to a repository that accepts untrusted code. A pull request can change its
workflow YAML: an in-YAML branch or event condition is not a security
boundary. Accordingly, the public-ready active workflow is hosted CPU
only. ci/private-rocm.workflow.yml is an **inactive template**, not under
.github/workflows. No self-hosted runner or secret is registered by this
change. Keep the actual GPU qualification on a physically isolated,
disposable worker with no production credentials, data, mounts or
network access to production services.

The local command needs a reviewed clean checkout, disposable non-root
Python 3.12 venv with the matching TheRock SDK, vLLM 0.34.0, ROCm
PyTorch, compatible Triton and compiler/build tools already provisioned,
and a compatible gfx1030 GPU. Follow DEPLOYMENT.md for dependency
provisioning. The script honors operator-supplied GPU masks and HSA
compatibility overrides; global ALU_FORCE is not a substitute for
qualification. It clears ALU component overrides for baseline smoke tests.
Only enable the distributed test on an operator-qualified directly
connected local TP2 or TP4 clique.

```bash
export VENV=/path/to/disposable-rocm-venv
# Set REVIEWED_COMMIT to the independently reviewed full SHA.
ALU_CI_ISOLATED_RUNNER=1 "$VENV/bin/python" -I scripts/run_rocm_ci.py \
  --commit "$REVIEWED_COMMIT" --output-dir /path/to/new-private-output --qr-tp 0
```

Use --qr-tp 2 or --qr-tp 4 for the optional default host-clique QuickReduce
smoke (both normal and reversed rank/device ordering). Run separately for each
supported topology; default 0 explicitly records that QR was not requested.
For the new experimental PCIe/peer-link path, first build/install with
--qr-tp 0, then run scripts/run_gpu_qualification.py with --qr-peer-link and
approved host wheel digest as documented in GPU_QUALIFICATION.md. The
runner rebuilds all ten engine extensions from source-only staging, builds
the matching add-on, checks wheel contracts and SHA-256, installs into the
fresh venv, verifies installed entry points and ABI markers, and runs the
native and concurrency GPU test classes against the installed wheels.
Private compiler caches and wheel artifacts stay outside the checkout;
qualification.json records the reviewed commit, stack versions, wheel
hashes and step outcomes. No wheel upload or release is automatic.
Tests have bounded waits; timeouts are failures, not evidence of successful
GPU/IPC cleanup. Destroy or reset the disposable worker after any native
failure, timeout or cancellation, before reusing GPUs. Build tools may
access the network; the isolated environment must enforce network policy.

If GitHub-based scheduling is desired while ALU remains private, review
the template and configure it only under an externally enforced runner
group restricted to that exact reviewed workflow and trusted main branch,
with required environment review, no untrusted collaborators/PR execution,
ephemeral single-job runner and a fresh prepared venv per run. On systems
without those enforceable restrictions, use the local command instead.
The template additionally requires a private repo, manual dispatch at the
reviewed main SHA, and the opt-in variable ALU_ENABLE_PRIVATE_ROCM_CI=1.
Provision ALU_CI_VENV and ALU_CI_OUTPUT_ROOT in the runner environment.
Do not copy the template into an active workflow or register a runner just
because a local policy gate exists. Remove any enabled private workflow and
revoke the runner's repository access before changing visibility. A
separate restricted private qualification repository is preferable.
GitHub workflow logs may contain build paths and runtime details, so keep
native qualification logs private and inspect them before publication.

## Release gates

CPU CI, the native build and the GPU smoke are independent checks.
Passing the GPU smoke does not establish full vLLM serving, numerical
correctness, full topology/graph coverage or performance equivalence.
Corrections 15–17 must qualify actual wheels, real model serving,
FP16/BF16/GPTQ, TP1/2/4/8, native dispatch, eager/graph behavior and
benchmarks. The privacy CI tests use only synthetic fixtures; the real
history, refs, release assets and private terms must be audited locally as
described in PRIVACY_AUDIT.md. Do not upload private audit reports.

A configured workflow is not a passing run. Inspect Actions for actual
results and, if supported by the repository plan/settings, require the
hosted CPU check before merging. Branch protection and repository/runner
settings are administrative controls and are not changed by these files.
