#!/usr/bin/env bash
# Build and install only; the full qualification helper also runs GPU tests.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -ne 0 ]]; then
    echo 'Usage: bash tools/build_rocm_linux.sh' >&2
    exit 2
fi
exec bash "$ROOT/tools/rebuild_compiler_hardened.sh" --build-only
