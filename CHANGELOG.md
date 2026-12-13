# Changelog

This file tracks source changes, not evidence that an artifact or physical
configuration is qualified. Versions are described in [docs/VERSIONING.md](docs/VERSIONING.md).

## Unreleased — development engine 0.14.0a1 / add-on 0.10.0a1

- Consolidated source-only native builds, version/ABI and exact wheel contracts.
- Preserved explicit HSA compatibility and force/disable policy; tightened
  native shape, dtype, alignment, ownership and numerical checks.
- Added collective QuickReduce lifecycle ABI 4, unanimous startup/rollback,
  serialized graph opt-in and an isolated experimental peer-link candidate.
- Separated secure qualification and tuned deployment profiles; removed unsafe
  legacy bootstrap behavior from active source-tree launchers.
- Added strict hosted CPU tests, pinned host source preimage checks, explicit
  guarded/LDS host builds, physical qualification receipts and full-logit/state
  diagnostics. Fixed the scoped patched-host version path (F-15).
- Strengthened sealed evidence checks and privacy/asset verification; added
  reproducible benchmark analysis and public support/rollback guidance.

Current native ABI, model numerical failures, performance and full independent
installation remain release blockers. No current-revision performance
improvement is claimed. See [release readiness](docs/RELEASE_READINESS.md).

## Historical release 0.13.3 / add-on 0.9.16

The previously published version and its assets predate the development
security, ABI and numerical corrections. This changelog does not certify
their provenance or suitability for deployment. Do not mix historical
wheels, scripts or native libraries with the development pair.
