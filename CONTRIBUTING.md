# Contributing

ALU is a development project targeting AMD gfx1030 and the exact reviewed
vLLM/ROCm integration. Start with [release readiness](docs/RELEASE_READINESS.md),
[hardware policy](docs/HARDWARE.md), [numerical policy](docs/NUMERICS.md) and
[build instructions](docs/BUILD.md). Changes are accepted through the
repository owner's approved review process; no contribution grants release
or publication authority.

Keep changes small and attributable. Describe the exact problem, affected
files, compatibility scope, fallback behavior and test evidence. Use
synthetic fixtures rather than private models, prompts, logs or paths.
Do not submit binaries, wheels, generated build output or credentials.
Use the source-only build recipe. Preserve upstream copyright/license
notices and name the upstream repository, revision and files for any
adapted material. Do not label code as clean-room or independently authored
without evidence. Contributions must be compatible with the repository's
license; do not submit code you are not permitted to redistribute.

Run the strict CPU suite described in [CI](docs/CI.md). A CPU pass does not
qualify HIP execution. Native, route, graph, precision and numerical changes
require the exact affected physical regression under an approved isolated
reservation. Keep the frozen tolerances and force/disable precedence; do
not change precision or remove safety gates for speed. Benchmarks must
follow [the matched methodology](docs/PERFORMANCE.md). Report failures and
limitations, not just selected successes.

Use [private security reporting](SECURITY.md) for sensitive findings.
Never upload private qualification data or enable a self-hosted private
GPU runner in a public workflow.
