#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
set -euo pipefail
umask 077
DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
: "${VENV:?Set VENV to the dedicated Python 3.12 ROCm virtual environment}"
VENV=$(cd -- "$VENV" && pwd -P)
[[ -x "$VENV/bin/python" ]] || { echo "Missing venv Python" >&2; exit 1; }
# Preserve the old environment overrides without word splitting or eval.
ARGS=()
[[ ! -v MODEL ]] || ARGS+=(--model "$MODEL")
[[ ! -v TP ]] || ARGS+=(--tp "$TP")
[[ ! -v GU ]] || ARGS+=(--gpus "$GU")
[[ ! -v PORT ]] || ARGS+=(--port "$PORT")
[[ ! -v GMU ]] || ARGS+=(--gmu "$GMU")
[[ ! -v MAX_LEN ]] || ARGS+=(--max-len "$MAX_LEN")
[[ ! -v MAX_SEQS ]] || ARGS+=(--max-seqs "$MAX_SEQS")
[[ ! -v MBT ]] || ARGS+=(--mbt "$MBT")
[[ ! -v SMN ]] || ARGS+=(--served-name "$SMN")
# Additional options are explicit CLI arguments; last value wins.
exec env -u LD_PRELOAD -u LD_LIBRARY_PATH -u PYTHONPATH -u PYTHONHOME -u PYTHONSTARTUP "$VENV/bin/python" -I "$DIR/alu_deploy.py" serve --profile tuned --language-model-only --skip-mm-profiling --model Qwen/Qwen3.8-27B "${ARGS[@]}" "$@"
