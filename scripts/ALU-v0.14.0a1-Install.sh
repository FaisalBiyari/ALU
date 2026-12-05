#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
set -euo pipefail
umask 077
DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
: "${VENV:?Set VENV to the dedicated Python 3.12 ROCm virtual environment}"
VENV=$(cd -- "$VENV" && pwd -P)
[[ -x "$VENV/bin/python" ]] || { echo "Missing venv Python" >&2; exit 1; }
exec env -u LD_PRELOAD -u LD_LIBRARY_PATH -u PYTHONPATH -u PYTHONHOME -u PYTHONSTARTUP "$VENV/bin/python" -I "$DIR/alu_deploy.py" install "$@"
