#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ALU_ROCM_PYTHON:-${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}}"
PY="${PY:-python}"
# shellcheck disable=SC1091
source "$ROOT/tools/activate_pytorch_rocm_sdk.sh"
exec "$PY" "$ROOT/tools/compile_hip.py" "$@"
