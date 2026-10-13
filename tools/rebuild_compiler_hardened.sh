#!/usr/bin/env bash
# Build a clean snapshot, audit the wheel, then install only ALU in the active ROCm environment.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_ONLY=0
case "${1:-}" in
    --build-only) BUILD_ONLY=1; shift ;;
    --help|-h)
        echo 'Usage: bash tools/rebuild_compiler_hardened.sh [--build-only]'
        echo 'Default: build, install, compiler probes, edge cases, smoke and full concurrency qualification.'
        echo '--build-only: build and install; GPU tests remain pending.'
        exit 0 ;;
esac
if [[ $# -ne 0 ]]; then echo 'ERROR: unexpected arguments' >&2; exit 2; fi
PY="${ALU_ROCM_PYTHON:-${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}}"
PY="${PY:-python}"
DEVICE="${ALU_TEST_DEVICE:-0}"
unset PYTHONDONTWRITEBYTECODE
export ALU_WARNINGS_AS_ERRORS=1
# shellcheck disable=SC1091
source "$ROOT/tools/activate_pytorch_rocm_sdk.sh"
command -v flock >/dev/null || { echo 'ERROR: Linux flock is required' >&2; exit 1; }
exec 9>"$ROOT/.alu-build.lock"
flock -n 9 || { echo 'ERROR: another build is using this checkout' >&2; exit 1; }
STAMP="$(date -u +%Y%m%dT%H%M%S)-$$"
OUT="$ROOT/qualification/compiler-hardening-$STAMP"
mkdir -p "$OUT/wheels"
printf 'Source: %s\nReports: %s\nPython: %s\n' "$ROOT" "$OUT" "$PY"

"$PY" "$ROOT/tools/stage_linux_build.py" --source "$ROOT" --destination "$OUT/source" \
    --manifest "$OUT/source-manifest.json"
STAGE="$OUT/source"
"$PY" "$STAGE/tools/verify_compiler_hardening.py" --root "$STAGE" \
    --report "$OUT/host-compiler.json" 2>&1 | tee "$OUT/host-compiler.log"

# The installed environment is untouched until a new warning-free wheel exists.
"$PY" -m pip wheel --no-deps --no-build-isolation --no-cache-dir -v \
    --wheel-dir "$OUT/wheels" "$STAGE/package" 2>&1 | tee "$OUT/build.log"
"$PY" "$STAGE/tools/audit_compiler_log.py" --build-log "$OUT/build.log" \
    --report "$OUT/build-diagnostics.json" --require-wheel --fail-on-warning
shopt -s nullglob
wheels=("$OUT/wheels/alu_attn-0.7.1-"*.whl)
if [[ ${#wheels[@]} -ne 1 ]]; then
    printf 'ERROR: expected one new wheel, found %s\n' "${#wheels[@]}" >&2
    exit 1
fi
sha256sum "${wheels[0]}" | tee "$OUT/wheel-SHA256.txt"
"$PY" - "$OUT/previous-install" <<'PYBACKUP'
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
try:
    dist = importlib.metadata.distribution("alu_attn")
except importlib.metadata.PackageNotFoundError:
    print("No previous ALU installation to back up")
else:
    destination = Path(sys.argv[1])
    files = {}
    for entry in dist.files or []:
        if entry.parts[0] != "alu_attn" and not entry.parts[0].endswith(".dist-info"):
            continue
        if entry.is_absolute() or ".." in entry.parts:
            raise SystemExit("ERROR: unsafe distribution file record")
        source = Path(dist.locate_file(entry)).resolve()
        if not source.is_relative_to(Path(sys.prefix).resolve()):
            raise SystemExit("ERROR: existing ALU distribution is outside the active environment")
        if source.is_file():
            target = destination / str(entry)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            files[str(entry)] = hashlib.sha256(target.read_bytes()).hexdigest()
    if not any(name.startswith("alu_attn/") for name in files):
        raise SystemExit("ERROR: the previous ALU package is not a restorable regular wheel installation")
    record = {"version": dist.version, "site_packages": str(Path(dist.locate_file("")).resolve()),
              "files_sha256": files}
    (destination / "backup-manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    print("Previous installed ALU files saved to:", destination)
PYBACKUP
"$PY" -m pip install --no-deps --no-index --force-reinstall "${wheels[0]}" \
    2>&1 | tee "$OUT/install.log"
"$PY" - <<'PY'
import importlib.metadata
from pathlib import Path
import sys
import torch
import alu_attn
from alu_attn import _C
if importlib.metadata.version("alu_attn") != "0.7.1":
    raise SystemExit("ERROR: unexpected installed ALU version")
if not Path(_C.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
    raise SystemExit("ERROR: the installed extension is shadowed by another source path")
if not torch.version.hip or getattr(_C, "DECODE_ABI_VERSION", 0) != 3:
    raise SystemExit("ERROR: expected ROCm and native decode ABI 3")
if getattr(_C, "COMPILER_POLICY_ID", None) != "alu-linux-cxx20-precise-v2":
    raise SystemExit("ERROR: stale or differently compiled native extension")
print("ALU Attention:", importlib.metadata.version("alu_attn"))
print("Native extension:", _C.__file__)
print("Compiler policy:", _C.COMPILER_POLICY_ID)
print("Torch:", torch.__version__, "HIP:", torch.version.hip)
PY

if [[ "$BUILD_ONLY" == 1 ]]; then
    printf '\nALU_BUILD_INSTALL_PASS (GPU qualification NOT RUN)\nReports: %s\n' "$OUT"
    exit 0
fi
"$PY" "$STAGE/tools/verify_compiler_hardening.py" --root "$STAGE" --gpu --device "$DEVICE" \
    --report "$OUT/gpu-compiler.json" 2>&1 | tee "$OUT/gpu-compiler.log"
"$PY" "$STAGE/lab/compiler_edge_canary.py" --device "$DEVICE" \
    --report "$OUT/fp-edge-cases.json" 2>&1 | tee "$OUT/fp-edge-cases.log"
"$PY" "$STAGE/lab/concurrency_canary.py" --device "$DEVICE" \
    --report "$OUT/concurrency-smoke.json" 2>&1 | tee "$OUT/concurrency-smoke.log"
"$PY" "$STAGE/lab/concurrency_canary.py" --device "$DEVICE" --full \
    --report "$OUT/concurrency-full.json" 2>&1 | tee "$OUT/concurrency-full.log"
printf '\nALU_COMPILER_HARDENING_QUALIFICATION_PASS\nReports: %s\n' "$OUT"
