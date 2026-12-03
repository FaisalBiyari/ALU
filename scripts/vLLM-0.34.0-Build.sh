#!/usr/bin/env bash
###############################################################################
# build-vllm-0.34.0-rocm.sh
#
# Build vLLM 0.34.0 from source for AMD GPUs (ROCm), without docker.
#
# Follows the official vLLM ROCm source-build procedure for v0.34.0:
#   - docs/getting_started/installation/gpu.rocm.inc.md,
#     "Full build (with compilation)"
#   - validated version pins from docker/Dockerfile.rocm_base @ v0.34.0
#     (ROCm SDK 10.0.0, torch 2.13.0+rocm10.0.0, ROCm Triton @ 669b31ac)
#
# Default target: gfx1030 (AMD RDNA2) - the GPU the ALU platform runs on.
# Override with GPU_ARCH=gfxXXXX for other AMD architectures.
#
# Usage:
#   ./build-vllm-0.34.0-rocm.sh               # full build
#   ./build-vllm-0.34.0-rocm.sh --preflight   # check prerequisites, no changes
#   GPU_ARCH=gfx1100 MAX_JOBS=16 ./build-vllm-0.34.0-rocm.sh
#
# Output:
#   $WORK_DIR/dist/vllm-0.34.0+...-cp312-...-linux_x86_64.whl (+ sha256)
#
# Prerequisites: Linux x86_64, glibc >= 2.35, ~30 GB free disk under
# $WORK_DIR, internet access. Python 3.12, uv and the Rust toolchain are
# auto-installed when missing (AUTO_INSTALL_UV / AUTO_INSTALL_RUST).
#
# The build venv's activate script is updated (idempotent append) so that
# `source $WORK_DIR/.venv/bin/activate` sets the TheRock SDK runtime
# environment automatically (uv venvs do not source bin/activate.d/).
#
# Notes:
#   - ROCm prebuilt vLLM wheels exist only for Python 3.12; this script
#     builds for 3.12 from source (no CUDA fallback pitfall).
#   - flash-attention / AITER / MORI are not installed: the official stack
#     does not build them for RDNA2, they are optional per the docs, and
#     vLLM runs without them on this target.
#   - `pip install .` does not work for vLLM ROCm source builds; the wheel
#     is produced with `python setup.py bdist_wheel` (per the docs).
###############################################################################
set -uo pipefail
export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"

# ------------------------------ configuration ------------------------------
VLLM_TAG=${VLLM_TAG:-v0.34.0}
ROCM_SDK_VERSION=${ROCM_SDK_VERSION:-10.0.0}
TORCH_VERSION=${TORCH_VERSION:-2.13.0+rocm10.0.0}
TORCHVISION_VERSION=${TORCHVISION_VERSION:-0.28.0+rocm10.0.0}
TORCHAUDIO_VERSION=${TORCHAUDIO_VERSION:-2.11.0+rocm10.0.0}
TRITON_BRANCH=${TRITON_BRANCH:-669b31ac}          # validated ROCm/triton branch
GPU_ARCH=${GPU_ARCH:-gfx1030}
MAX_JOBS=${MAX_JOBS:-8}                            # keep RAM in budget for kernel compiles
ROCM_INDEX=${ROCM_INDEX:-https://stable.repo.amd.com/rocm/whl-next/}
ROCM_NIGHTLY_INDEX=${ROCM_NIGHTLY_INDEX:-https://nightly.repo.amd.com/rocm/whl-next/}
WORK_DIR=${WORK_DIR:-$(pwd)/vllm-0.34.0-rocm-build}
AUTO_INSTALL_UV=${AUTO_INSTALL_UV:-1}
AUTO_INSTALL_RUST=${AUTO_INSTALL_RUST:-1}

# Environment from the validated docker stack (docker/Dockerfile.rocm_base):
export ROCPROFILER_QUEUE_INTERPOSITION=0   # avoid rocprofiler queue-interposition HSA teardown hangs
export HSA_NO_SCRATCH_RECLAIM=1            # required for RCCL stability
export MAX_JOBS

VENV="$WORK_DIR/.venv"
VP="$VENV/bin/python"
# venv bin on PATH for the whole script (cmake/ninja installed by step 4 are
# needed by setup.py when this runs under a minimal service PATH)
export PATH="$VENV/bin:$PATH"
SRC="$WORK_DIR/vllm-src"

ts()  { date -u +"%F %T"; }
step(){ echo; echo "===[$(ts)] $* ==="; }
die() { echo "FAILED:[$(ts)] $*"; echo "===[$(ts)] BUILD_FAILED"; exit 1; }

command -v git  >/dev/null 2>&1 || die "git not found"
command -v curl >/dev/null 2>&1 || die "curl not found"

# -------------------------------- preflight --------------------------------
preflight() {
  local ok=1
  [ "$(uname -m)" = "x86_64" ] || { echo "  [skip] non-x86_64 host (aarch64 wheel exists upstream)"; }

  local glibc
  glibc=$(ldd --version 2>/dev/null | head -1 | grep -oE '[0-9]+\.[0-9]+$' | head -1)
  if [ -n "$glibc" ]; then
    if printf '%s\n2.35\n' "$glibc" | sort -V | head -1 | grep -qx 2.35; then
      echo "  glibc $glibc (>= 2.35) OK"
    else
      echo "  glibc $glibc TOO OLD (need >= 2.35 for vLLM ROCm wheels)"; ok=0
    fi
  else
    echo "  glibc version could not be detected"; ok=0
  fi

  local base
  base=$WORK_DIR
  [ -d "$base" ] || base=$(dirname "$WORK_DIR")
  local free_gb
  free_gb=$(df -Pkg "$base" 2>/dev/null | awk 'NR==2 {print $4}')
  if [ -n "$free_gb" ]; then
    if [ "$free_gb" -ge 30 ]; then
      echo "  disk: ${free_gb} GB free under $base (>= 30) OK"
    else
      echo "  disk: only ${free_gb} GB free under $base (need ~30)"; ok=0
    fi
  fi

  local mem_gb
  mem_gb=$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo 2>/dev/null || echo 0)
  [ "$mem_gb" -ge 16 ] 2>/dev/null && echo "  memory: ${mem_gb} GB OK" \
                                  || echo "  memory: ${mem_gb:-?} GB (low; lower MAX_JOBS)"

  echo "  cpus: $(nproc)"
  if command -v rustc >/dev/null 2>&1 || [ -x "$HOME/.cargo/bin/rustc" ]; then
    echo "  rustc: $(rustc --version 2>/dev/null || $HOME/.cargo/bin/rustc --version) OK (needed for vllm-rs frontend)"
  else
    [ "$AUTO_INSTALL_RUST" = "1" ] && echo "  rustc: missing, will auto-install (rustup, minimal profile)" \
                                   || { echo "  rustc: missing (required for vllm-rs frontend)"; ok=0; }
  fi
  if command -v uv >/dev/null 2>&1; then
    echo "  uv: $(uv --version) OK"
  else
    [ "$AUTO_INSTALL_UV" = "1" ] && echo "  uv: missing, will auto-install" \
                                 || { echo "  uv: missing (required)"; ok=0; }
  fi
  local u
  for u in "$ROCM_INDEX" "$ROCM_NIGHTLY_INDEX" "https://github.com/" "https://pypi.org/simple/vllm/"; do
    local code
    code=$(timeout 20 curl -sL -o /dev/null -w "%{http_code}" "$u" 2>/dev/null || echo 000)
    if [ "$code" = "200" ]; then
      echo "  index $u OK"
    else
      echo "  index $u UNREACHABLE (http $code)"; ok=0
    fi
  done
  return $((1 - ok))
}

case "${1:-}" in
  --preflight)
    step "preflight (checks only, no changes)"
    preflight && echo "PREFLIGHT_OK" || { echo "PREFLIGHT_FAILED"; exit 1; }
    exit 0
    ;;
  -h|--help)
    sed -n '2,40p' "$0"; exit 0 ;;
esac

# --------------------------------- the build -------------------------------
step "preflight"
preflight || die "preflight failed (see above)"

mkdir -p "$WORK_DIR/dist"
cd "$WORK_DIR" || die "cannot cd $WORK_DIR"

step "1: Python 3.12 + virtualenv"
if ! command -v uv >/dev/null 2>&1; then
  [ "$AUTO_INSTALL_UV" = "1" ] || die "uv missing and AUTO_INSTALL_UV=0"
  echo "installing uv (astral.sh installer)"
  curl -LsSf https://astral.sh/uv/install.sh | sh || die "uv install failed"
  export PATH="$HOME/.local/bin:$PATH"
fi
command -v uv >/dev/null 2>&1 || export PATH="$HOME/.local/bin:$PATH"
uv python install 3.12 || die "uv python install 3.12"
if [ ! -x "$VP" ]; then
  uv venv "$VENV" --python 3.12 --seed --managed-python || die "uv venv"
fi
"$VP" --version || die "venv python"

step "2: ROCm SDK $ROCM_SDK_VERSION via TheRock (pip, no system ROCm, no docker)"
"$VP" -m pip install -U pip || die "pip upgrade"
"$VP" -m pip install --index-url "$ROCM_INDEX" --extra-index-url "$ROCM_NIGHTLY_INDEX" \
  "rocm[libraries,devel,device-$GPU_ARCH]==$ROCM_SDK_VERSION" || die "rocm sdk $ROCM_SDK_VERSION"
"$VENV/bin/rocm-sdk" init || die "rocm-sdk init"

step "3: torch $TORCH_VERSION / torchvision $TORCHVISION_VERSION / torchaudio $TORCHAUDIO_VERSION"
"$VP" -m pip install --index-url "$ROCM_INDEX" --extra-index-url "$ROCM_NIGHTLY_INDEX" \
  "torch[device-$GPU_ARCH]==$TORCH_VERSION" \
  "torchvision[device-$GPU_ARCH]==$TORCHVISION_VERSION" \
  "torchaudio[device-$GPU_ARCH]==$TORCHAUDIO_VERSION" || die "torch stack"

# Env block replicated from docker/Dockerfile.rocm_base @ v0.34.0 (pip-installed SDK layout)
SP="$("$VP" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
[ -d "$SP/_rocm_sdk_devel" ] || die "_rocm_sdk_devel missing in $SP"
[ -d "$SP/_rocm_sdk_core" ]  || die "_rocm_sdk_core missing in $SP"
export ROCM_PATH="$SP/_rocm_sdk_devel"
export ROCM_HOME="$SP/_rocm_sdk_devel"
export HIP_PATH="$SP/_rocm_sdk_devel"
export HIP_CLANG_PATH="$SP/_rocm_sdk_devel/lib/llvm/bin"
export HIP_DEVICE_LIB_PATH="$SP/_rocm_sdk_core/lib/llvm/amdgcn/bitcode"
export LD_LIBRARY_PATH="$SP/_rocm_sdk_devel/lib:$SP/_rocm_sdk_devel/lib/rocm_sysdeps/lib:$SP/_rocm_sdk_core/lib:$SP/_rocm_sdk_core/lib/rocm_sysdeps/lib"
export PATH="$SP/_rocm_sdk_devel/bin:$SP/_rocm_sdk_devel/lib/llvm/bin:$SP/_rocm_sdk_core/bin:$PATH"
export PYTORCH_ROCM_ARCH="$GPU_ARCH"
"$VP" -c "import torch; print('torch', torch.__version__)" || die "torch import"

step "4: build tools (validated pins) + Rust toolchain"
"$VP" -m pip install -U packaging 'cmake<4' ninja 'wheel==0.48.0' 'setuptools<80' pybind11==3.0.4 Cython || die "build tools"
if ! command -v rustc >/dev/null 2>&1 && [ ! -x "$HOME/.cargo/bin/rustc" ]; then
  [ "$AUTO_INSTALL_RUST" = "1" ] || die "rustc missing and AUTO_INSTALL_RUST=0"
  echo "installing rustup (minimal profile, stable)"
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal || die "rustup install"
  export PATH="$HOME/.cargo/bin:$PATH"
fi
command -v rustc >/dev/null 2>&1 || export PATH="$HOME/.cargo/bin:$PATH"
rustc --version || die "rustc"

step "5: AMD SMI (shipped as sources inside the ROCm SDK)"
SDK_CORE_DIR="$("$VP" -c 'import _rocm_sdk_core, os; print(os.path.dirname(_rocm_sdk_core.__file__))')"
"$VP" -m pip install "$SDK_CORE_DIR/share/amd_smi" || die "amd_smi"
export PYTHONPATH="$SDK_CORE_DIR/share/amd_smi"

step "6: ROCm Triton fork @ $TRITON_BRANCH (validated for vLLM 0.34.0)"
TRITON_WHL=""
TRITON_FROM=""
for IDX in "$ROCM_INDEX" "$ROCM_NIGHTLY_INDEX"; do
  W=$(timeout 60 curl -sL "${IDX%/}/triton/" 2>/dev/null \
    | grep -oE "triton-3\.8\.0%2Bgit${TRITON_BRANCH:0:8}[^\"<]*-cp312-cp312-[^\"]*linux[^\"<]*\.whl" | head -1)
  if [ -n "$W" ]; then TRITON_WHL=$W; TRITON_FROM=$IDX; break; fi
done
if [ -n "$TRITON_WHL" ]; then
  echo "using prebuilt triton wheel: $TRITON_WHL (from $TRITON_FROM)"
  "$VP" -m pip install "${TRITON_FROM%/}/triton/$TRITON_WHL" || die "triton wheel install"
else
  echo "WARN: no prebuilt wheel in stable/nightly; building from source."
  echo "      NOTE: a source-built libtriton can abort bare 'import vllm' with"
  echo "      LLVM option clashes; the step-11 smoke check is a hard gate."
  rm -rf "$WORK_DIR/triton"
  git clone https://github.com/ROCm/triton.git "$WORK_DIR/triton" || die "triton clone"
  ( cd "$WORK_DIR/triton" && git checkout "$TRITON_BRANCH" || exit 1
    D="."
    [ -f setup.py ] || D="python"
    cd "$D" || exit 1
    "$VP" setup.py bdist_wheel --dist-dir dist || exit 1
    ls dist/*.whl || exit 1
    "$VP" -m pip install dist/*.whl || exit 1 ) || die "triton source build"
fi
# Protect the fork triton from later pip calls re-resolving TheRock's triton
# (same METADATA guard as docker/Dockerfile.rocm_base @ v0.34.0)
TORCH_DI=$(ls -d "$SP"/torch-*.dist-info 2>/dev/null | head -1)
if [ -n "$TORCH_DI" ] && grep -q '^Requires-Dist: triton' "$TORCH_DI/METADATA"; then
  sed -i '/^Requires-Dist: triton/d' "$TORCH_DI/METADATA"
  sed -i "s|^\\(${TORCH_DI##*/}/METADATA\\),.*|\\1,," "$TORCH_DI/RECORD"
  echo "torch METADATA triton requirement removed (fork triton protected)"
fi
"$VP" -c "import triton; print('triton', triton.__version__)" || die "triton import"

step "7: vLLM $VLLM_TAG source"
if [ -d "$SRC/.git" ]; then
  echo "reusing existing clone at $SRC"
else
  rm -rf "$SRC"
  git clone --depth 1 --branch "$VLLM_TAG" https://github.com/vllm-project/vllm.git "$SRC" || die "vllm clone"
fi
cd "$SRC" || die "cd vllm-src"
echo "vllm commit: $(git rev-parse --short HEAD)"

step "8: requirements (rocm.txt + common.txt; no torch/triton pin -> step 2/3 stack is preserved)"
"$VP" -m pip install -r requirements/rocm.txt || die "requirements"

step "9: build wheel (PYTORCH_ROCM_ARCH=$GPU_ARCH, MAX_JOBS=$MAX_JOBS)"
"$VP" setup.py bdist_wheel -d "$WORK_DIR/dist" || die "vllm bdist_wheel"

step "10: artifacts"
ls -la "$WORK_DIR/dist"
WHL=$(ls -t "$WORK_DIR"/dist/vllm-0.34*.whl 2>/dev/null | head -1)
[ -n "$WHL" ] || die "no wheel produced"
echo "wheel: $WHL"
sha256sum "$WHL"

step "10b: install the built vLLM wheel into the venv"
"$VP" -m pip install --no-deps "$WHL" || die "pip install $WHL"
"$VP" -m pip show vllm >/dev/null 2>&1 || die "vllm not visible to pip after install"
echo "installed: $("$VP" -m pip show vllm | awk '/^Version/{print $2}')"

# Make the venv self-contained: uv's activate does not source bin/activate.d/,
# so append the TheRock SDK runtime env directly to the activate script
# (lab launcher pattern: devel lib before core). Idempotent on re-run.
if ! grep -q "TheRock ROCm SDK runtime env" "$VENV/bin/activate"; then
  cat >> "$VENV/bin/activate" <<'ACT'

# --- TheRock ROCm SDK runtime env (appended by build script) ---
_SITE="$(python -c "import sysconfig; print(sysconfig.get_paths()[\"purelib\"])")"
export ROCM_HOME="$_SITE/_rocm_sdk_devel"
export ROCM_PATH="$ROCM_HOME"
export HIP_PATH="$ROCM_HOME"
export LD_LIBRARY_PATH="$_SITE/_rocm_sdk_devel/lib:$_SITE/_rocm_sdk_core/lib:$_SITE/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ACT
  echo "activate updated: 'source $VENV/bin/activate' now sets the SDK runtime env"
fi

step "11: import smoke (neutral cwd + SDK env: TheRock libs must lead LD path)"
SITE_DIR=$("$VP" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
( cd / && env -u LD_PRELOAD -u PYTHONPATH -u PYTHONHOME \
    ROCM_HOME="$SITE_DIR/_rocm_sdk_devel" \
    LD_LIBRARY_PATH="$SITE_DIR/_rocm_sdk_devel/lib:$SITE_DIR/_rocm_sdk_core/lib:$SITE_DIR/lib" \
    "$VP" -c "import vllm, torch; print('vllm', vllm.__version__); print('torch', torch.__version__); print('cuda_available', torch.cuda.is_available())" ) \
  || die "import smoke FAILED - vllm is not usable from this venv"

step "stack summary"
echo "  vllm tag        : $VLLM_TAG ($(git -C "$SRC" rev-parse --short HEAD 2>/dev/null))"
echo "  python          : $("$VP" --version 2>&1)"
echo "  rocm sdk        : $ROCM_SDK_VERSION (TheRock, pip)"
echo "  torch           : $("$VP" -c 'import torch; print(torch.__version__)' 2>/dev/null)"
echo "  triton          : $("$VP" -c 'import triton; print(triton.__version__)' 2>/dev/null)"
echo "  gpu arch        : $GPU_ARCH"

echo
echo "===[$(ts)] BUILD_COMPLETE"
