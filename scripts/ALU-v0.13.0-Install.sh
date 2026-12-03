#!/usr/bin/env bash
###############################################################################
# ALU-v0.13.0-Install.sh
#
# Install the ALU 0.13.0 general wheel (alu_attn) into the vLLM 0.34.0 /
# Python 3.12 venv built by vLLM-0.34.0-Build.sh.
#
# Usage:
#   VENV=/path/to/venv ./ALU-v0.13.0-Install.sh
#
#   VENV = the venv directory created by vLLM-0.34.0-Build.sh
#          (default: <where you ran the build>/vllm-0.34.0-rocm-build/.venv)
#
# The wheel is discovered next to this script, then in the current directory.
# Gates (refuse unless FORCE=1):
#   - venv Python must be 3.12.x
#   - venv vLLM must be 0.34.x   (importlib.metadata, not vllm.__version__)
#
# What it does:
#   1. pip install --no-deps --force-reinstall <alu wheel>
#   2. self-verify from a neutral cwd: imports, _C engine ops, all 7 kernel
#      extensions, QuickReduce vLLM-0.34 module, and prints the ALU
#      capability report (the same report vLLM prints at server boot).
#   3. prints the next step (serve script).
###############################################################################
set -uo pipefail
export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"

log() { echo "[$(date -u +%H:%M:%S)] $*"; }
die() { log "FATAL: $*"; exit 1; }

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# ------------------------------ parameters ---------------------------------
VENV="${VENV:-${1:-}}"
[ -n "$VENV" ] || die "set VENV to the venv path built by vLLM-0.34.0-Build.sh (e.g. VENV=$PWD/vllm-0.34.0-rocm-build/.venv)"
VENV=$(cd "$VENV" 2>/dev/null && pwd) || die "VENV path not found: $VENV"
[ -x "$VENV/bin/python" ] || die "$VENV/bin/python missing - is this the venv from the build script?"
FORCE="${FORCE:-0}"

# ------------------------------ wheel discovery ----------------------------
WHEEL=""
for d in "$SCRIPT_DIR" "$(pwd)"; do
  for c in "$d"/alu_attn-0.13.0-cp312-cp312-linux_x86_64.whl; do
    [ -f "$c" ] && { WHEEL="$c"; break 2; }
  done
done
[ -n "$WHEEL" ] || die "wheel not found: alu_attn-0.13.0-cp312-cp312-linux_x86_64.whl (looked in $SCRIPT_DIR and $(pwd))"
log "wheel: $WHEEL"
log "sha256: $(sha256sum "$WHEEL" | cut -d' ' -f1)"

# ------------------------------ target gates --------------------------------
log "checking target venv: $VENV"
SITE=$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])') \
  || die "venv python broken"

SDK_ENV="env -u LD_PRELOAD -u PYTHONPATH -u PYTHONHOME ROCM_HOME=$SITE/_rocm_sdk_devel LD_LIBRARY_PATH=$SITE/_rocm_sdk_devel/lib:$SITE/_rocm_sdk_core/lib:$SITE/lib"

PYVER=$($SDK_ENV "$VENV/bin/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
[ "$PYVER" = "3.12" ] || { [ "$FORCE" = "1" ] || die "venv Python is $PYVER, this wheel is cp312 (FORCE=1 to override)"; }
log "python: $PYVER OK"

VLLMVER=$($SDK_ENV "$VENV/bin/python" -c 'import importlib.metadata as m; print(m.version("vllm"))' 2>/dev/null) \
  || die "vLLM not installed in this venv (run vLLM-0.34.0-Build.sh first)"
case "$VLLMVER" in
  0.34*) log "vllm: $VLLMVER OK" ;;
  *)     [ "$FORCE" = "1" ] || die "venv vLLM is $VLLMVER, this release targets 0.34.x (FORCE=1 to override)" ;;
esac

# ------------------------------ install -------------------------------------
log "installing (pip --no-deps --force-reinstall)"
"$VENV/bin/pip" install --no-deps --force-reinstall "$WHEEL" >/dev/null \
  || die "pip install failed"

# ------------------------------ self-verify ---------------------------------
# from a neutral cwd so nothing on sys.path can fake the install
cd /tmp || die
log "self-verifying from /tmp"
SITE="$SITE" VENV="$VENV" "$VENV/bin/python" - <<'PY' || die "SELF-VERIFY FAILED"
import importlib, os, sys
site = os.environ["SITE"]
os.environ.setdefault("ROCM_HOME", site + "/_rocm_sdk_devel")
os.environ["LD_LIBRARY_PATH"] = (site + "/_rocm_sdk_devel/lib:"
                                 + site + "/_rocm_sdk_core/lib:" + site + "/lib")
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
os.environ.setdefault("PYTORCH_ROCM_ARCH", "gfx1030")

import alu_attn
print("  alu_attn import OK")

from alu_attn import _C
for op in ("fwd_varlen", "gdn_prefill", "gdn_dec_v4"):
    assert hasattr(_C, op), op
print("  _C engine ops OK (fwd_varlen, gdn_prefill, gdn_dec_v4)")

for m in ("skinny", "fusednorm_ext", "gdn_fwd_h_ext", "gdn_decode_ext",
          "smallm_ext", "midsm_ext", "siluact_ext"):
    importlib.import_module("alu_attn." + m)
print("  kernel extensions OK (skinny, fusednorm, gdn_fwd_h, gdn_decode, smallm, midsm, siluact)")
from alu_attn.w4a16 import plugin as _w4p
assert os.path.exists(_w4p.SO), f"w4a16 replacement ext missing: {_w4p.SO}"
print("  w4a16 GPTQ replacement ext present OK")

import alu_attn.platform as plat
assert plat._QR_SO_MAP.get("0.34") == "qr_gfx1030_vllm034.so", plat._QR_SO_MAP
import os as _os
so = _os.path.join(_os.path.dirname(plat.__file__), "quickreduce", "qr_gfx1030_vllm034.so")
assert _os.path.exists(so), so
from alu_attn.quickreduce import quick_all_reduce as q
qr = q._load_gfx1030_external_qr(so)
for a in ("qr_get_handle", "qr_open_handles", "qr_all_reduce", "qr_destroy"):
    assert hasattr(qr, a), a
print("  QuickReduce vLLM-0.34 module OK")

print("  ALU capability report (what the server will print at boot):")
try:
    cap = plat.resolve_capability()
    for k, v in sorted(cap.items()):
        if k == "_meta":
            continue
        print("    %-14s %s" % (k, v))
except Exception as e:
    print("    (capability report unavailable outside a GPU session: %s)" % e)
print("INSTALL-VERIFY-OK")
PY

log "installed and verified."
echo
echo "Next step - serve Qwen3.8-27B (fp16):"
echo "  VENV=$VENV $SCRIPT_DIR/vLLM-0.34.0-ALU-v0.13.0-Qwen3.8-27B-fp16-serve.sh"
echo
echo "(optional) Qwen3.8-specific add-on wheel, if present next to this script:"
ADDON_HINT=$(ls "$SCRIPT_DIR"/alu_qwen3827-*.whl 2>/dev/null | sort -V | tail -1)
if [ -n "$ADDON_HINT" ]; then
  echo "  $VENV/bin/pip install --no-deps $ADDON_HINT"
else
  echo "  (download alu_qwen3827-<ver>-py3-none-any.whl from the release, then:"
  echo "   $VENV/bin/pip install --no-deps alu_qwen3827-<ver>-py3-none-any.whl)"
fi
