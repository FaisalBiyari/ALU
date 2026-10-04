#!/usr/bin/env bash
# Standalone forward/backward/decode checks. These are additional to the concurrency canary.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
for kernel in fa_forward backward fa_decode; do
    bash "$ROOT/tools/build_hip_tool.sh" "kernels/$kernel.hip" --run
done
