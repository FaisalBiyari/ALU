#!/usr/bin/env bash
# Source this file from the same Python environment used by PyTorch and ALU Attention.
# It pins HIP/LLVM/COMGR to PyTorch's packaged ROCm SDK so /opt/rocm cannot be mixed into
# the process. Mixing the system SDK with the wheel SDK can create duplicate LLVM/COMGR state.

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "ERROR: source this script instead of executing it:" >&2
    echo "  source tools/activate_pytorch_rocm_sdk.sh" >&2
    exit 2
fi

_ALU_PYTHON="${ALU_ROCM_PYTHON:-${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}}"
_ALU_PYTHON="${_ALU_PYTHON:-python}"

_ALU_SITE="$("$_ALU_PYTHON" - <<'PY'
from pathlib import Path
import sys
if not sys.platform.startswith("linux"):
    raise SystemExit("ALU Attention supports Linux only")
import torch
if not torch.version.hip:
    raise SystemExit("The active PyTorch must be ROCm-enabled")
print(Path(torch.__file__).resolve().parent.parent)
PY
)" || return 1

_ALU_ROCM_ROOT="$_ALU_SITE/_rocm_sdk_devel"
_ALU_ROCM_CORE="$_ALU_SITE/_rocm_sdk_core"

if [[ ! -d "$_ALU_ROCM_ROOT" || ! -d "$_ALU_ROCM_CORE" ]]; then
    echo "ERROR: PyTorch packaged ROCm SDK was not found beside the active torch package." >&2
    echo "Expected: $_ALU_ROCM_ROOT and $_ALU_ROCM_CORE" >&2
    return 1
fi

export PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-gfx1030}"
export MAX_JOBS="${MAX_JOBS:-8}"

export ROCM_PATH="$_ALU_ROCM_ROOT"
export ROCM_HOME="$_ALU_ROCM_ROOT"
export ROCM_SOURCE_DIR="$_ALU_ROCM_ROOT"
export ROCM_BIN="$_ALU_ROCM_ROOT/bin"
export HIP_PATH="$_ALU_ROCM_ROOT"
export HIP_DEVICE_LIB_PATH="$_ALU_ROCM_CORE/lib/llvm/amdgcn/bitcode"

case ":${PATH:-}:" in
  *":$_ALU_ROCM_ROOT/llvm/bin:"*) ;;
  *) PATH="$_ALU_ROCM_ROOT/llvm/bin${PATH:+:$PATH}" ;;
esac
case ":${PATH:-}:" in
  *":$_ALU_ROCM_ROOT/bin:"*) ;;
  *) PATH="$_ALU_ROCM_ROOT/bin${PATH:+:$PATH}" ;;
esac
export PATH

# Deliberately replace this path instead of appending to it: the point is to use one ROCm stack.
export LD_LIBRARY_PATH="$_ALU_ROCM_ROOT/lib:$_ALU_ROCM_CORE/lib"
export CMAKE_PREFIX_PATH="$_ALU_ROCM_ROOT/lib/cmake:$_ALU_SITE/torch/share/cmake"

_ALU_AMDSMI="$_ALU_ROCM_CORE/share/amd_smi"
case ":${PYTHONPATH:-}:" in
  *":$_ALU_AMDSMI:"*) ;;
  *) PYTHONPATH="$_ALU_AMDSMI${PYTHONPATH:+:$PYTHONPATH}" ;;
esac
export PYTHONPATH

unset _ALU_SITE _ALU_ROCM_ROOT _ALU_ROCM_CORE _ALU_AMDSMI _ALU_PYTHON
hash -r 2>/dev/null || true
