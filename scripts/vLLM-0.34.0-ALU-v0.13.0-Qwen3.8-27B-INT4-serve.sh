#!/usr/bin/env bash
###############################################################################
# vLLM-0.34.0-ALU-v0.13.0-Qwen3.8-27B-INT4-serve.sh
#
# Serve Qwen3.8-27B GPTQ-4bit (bits=4, group_size=32; activations fp16) with
# stock vLLM 0.34.0 (ROCm) + ALU 0.13.0 on AMD RDNA2 (gfx1030) GPUs.
#
# Pre-requisites (see the package README):
#   1. vLLM-0.34.0-Build.sh  -> created the venv
#   2. ALU-v0.13.0-Install.sh -> installed the ALU wheel into that venv
#
# Usage:
#   VENV=/path/to/venv ./vLLM-0.34.0-ALU-v0.13.0-Qwen3.8-27B-fp16-serve.sh
#
# Environment overrides (all optional):
#   VENV    venv path (REQUIRED) from the build script
#   MODEL   path to the GPTQ-4bit model (REQUIRED - the GPTQ-4bit build of
#           Qwen3.8-27B is not public; point at your local copy)
#   TP      tensor-parallel size           (default: 4)
#   GU      visible GPU ids                (default: 0,1,2,3)
#   PORT    HTTP port                      (default: 8000)
#   GMU     GPU memory utilization         (default: 0.92)
#   MAX_LEN max model length               (default: 262144)
#   MAX_SEQS max concurrent sequences      (default: 3)
#   MBT     max batched tokens             (default: 8192)
#   SMN     served-model-name              (default: qwen3.8-27b)
#   LOG     log file                       (default: next to this script)
#
# The script self-daemonizes (survives terminal close), refuses to start if
# the port is busy, waits for the /health endpoint, then tails the log.
# Stop: kill $(cat <log>.pid)     (path printed at start)
###############################################################################
set -uo pipefail
export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"

log() { echo "[$(date -u +%H:%M:%S)] $*"; }
die() { log "FATAL: $*"; exit 1; }

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# ------------------------------ parameters ---------------------------------
VENV="${VENV:-}"
[ -n "$VENV" ] || die "set VENV to the venv path built by vLLM-0.34.0-Build.sh"
VENV=$(cd "$VENV" 2>/dev/null && pwd) || die "VENV path not found: $VENV"
[ -x "$VENV/bin/vllm" ] || die "$VENV/bin/vllm missing - run vLLM-0.34.0-Build.sh first"

MODEL="${MODEL:-}"
[ -n "$MODEL" ] || die "MODEL is required for the GPTQ-4bit build (local path or HF id of your Qwen3.8-27B-GPTQ-4bit model)"
TP="${TP:-4}"
GU="${GU:-0,1,2,3}"
PORT="${PORT:-8000}"
GMU="${GMU:-0.92}"
MAX_LEN="${MAX_LEN:-262144}"
MAX_SEQS="${MAX_SEQS:-3}"
MBT="${MBT:-8192}"
SMN="${SMN:-qwen3.8-27b-gptq-4bit}"
LOG="${LOG:-$SCRIPT_DIR/serve-qwen38-27b-int4-$PORT.log}"
PIDFILE="${LOG}.pid"

SITE=$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])') \
  || die "venv python broken"

# SDK runtime env for every pre-launch venv-python probe: alu_attn's import
# chain needs the TheRock lib dirs on LD_LIBRARY_PATH (same env the server
# itself gets in the launch block below).
SDK_ENV="env -u LD_PRELOAD -u PYTHONPATH -u PYTHONHOME ROCM_HOME=$SITE/_rocm_sdk_devel LD_LIBRARY_PATH=$SITE/_rocm_sdk_devel/lib:$SITE/_rocm_sdk_core/lib:$SITE/lib"

# ------------------------------ preflight ----------------------------------
# port-busy guard (never kill another server)
"$VENV/bin/python" - "$PORT" <<'PY' || die "port $PORT is already in use - stop the other server or set PORT=<other>"
import socket, sys
s = socket.socket()
rc = s.connect_ex(("127.0.0.1", int(sys.argv[1])))
s.close()
sys.exit(0 if rc != 0 else 1)
PY

# GPU count preflight
NGPU=$(env -u LD_PRELOAD -u PYTHONPATH -u PYTHONHOME \
  ROCM_HOME="$SITE/_rocm_sdk_devel" \
  LD_LIBRARY_PATH="$SITE/_rocm_sdk_devel/lib:$SITE/_rocm_sdk_core/lib:$SITE/lib" \
  "$VENV/bin/python" -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null) || die "torch/cuda check failed - is an AMD GPU visible?"
[ "${NGPU:-0}" -ge "$TP" ] || die "need >= $TP visible GPUs, torch sees ${NGPU:-0} (adjust TP or GU)"
log "GPUs visible: $NGPU (using GU=$GU, TP=$TP)"

# target gates (purity via importlib.metadata; vllm.__version__ strips local tags)
VLLMVER=$("$VENV/bin/python" -c 'import importlib.metadata as m; print(m.version("vllm"))' 2>/dev/null) \
  || die "vLLM not installed in this venv"
case "$VLLMVER" in
  0.34*) log "vllm: $VLLMVER OK" ;;
  *)     die "vLLM is $VLLMVER - this release is built for 0.34.x" ;;
esac

# ALU installed?
$SDK_ENV "$VENV/bin/python" -c 'import alu_attn; from alu_attn.w4a16 import plugin as _p; import os as _os; assert _os.path.exists(_p.SO)' 2>/dev/null \
  || die "alu_attn not installed in this venv - run ALU-v0.13.0-Install.sh first"

# Qwen3.8 add-on (shape-tuned kernels): auto-install if the wheel ships next
# to this script and is not present yet
if $SDK_ENV "$VENV/bin/python" -c 'import alu_qwen3827' 2>/dev/null; then
  log "Qwen3.8 add-on (alu_qwen3827) present"
else
  ADDON_WHL=""
  for w in alu_qwen3827-0.9.10-py3-none-any.whl alu_qwen3827-0.9.9-py3-none-any.whl alu_qwen3827-0.9.8-py3-none-any.whl; do
    if [ -f "$SCRIPT_DIR/$w" ]; then ADDON_WHL=$w; break; fi
  done
  if [ -n "$ADDON_WHL" ]; then
    log "installing Qwen3.8 add-on wheel from the package ($ADDON_WHL)"
    "$VENV/bin/pip" install --no-deps --force-reinstall \
      "$SCRIPT_DIR/$ADDON_WHL" >/dev/null \
      || log "WARN: add-on install failed (continuing with the general wheel only)"
  else
    log "NOTE: Qwen3.8 add-on wheel not found next to this script (general wheel only)"
  fi
fi

# ------------------------------ model --------------------------------------
if [ ! -d "$MODEL" ]; then
  log "MODEL=$MODEL is not a local directory - it will be downloaded from HuggingFace on first start"
fi
CHAT_TPL_ARGS=()
if [ -f "$MODEL/chat_template.jinja" ]; then
  CHAT_TPL_ARGS=(--chat-template "$MODEL/chat_template.jinja")
fi

mkdir -p "$(dirname "$LOG")"
: > "$LOG"

# ------------------------------ launch -------------------------------------
log "starting server (log: $LOG)"
nohup setsid env \
  -u ROCP_TOOL_ATTACH -u LD_PRELOAD -u PYTHONPATH -u PYTHONHOME \
  -u HIP_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL \
  -u HSA_DISABLE_CACHE -u PYTORCH_ALLOC_CONF -u PYTORCH_CUDA_ALLOC_CONF \
  -u VLLM_ROCM_TUNABLEOP_EXPLICIT_LOAD -u VLLM_ROCM_TUNABLEOP_EXPLICIT_FILE_PATTERN \
  -u PYTORCH_TUNABLEOP_FILENAME -u PYTORCH_TUNABLEOP_UNTUNED_FILENAME \
  PYTHONNOUSERSITE=1 \
  PYTHONUNBUFFERED=1 \
  ROCM_HOME="$SITE/_rocm_sdk_devel" \
  LD_LIBRARY_PATH="$SITE/_rocm_sdk_devel/lib:$SITE/_rocm_sdk_core/lib:$SITE/lib" \
  VLLM_TARGET_DEVICE=rocm \
  PYTORCH_ROCM_ARCH=gfx1030 \
  HSA_OVERRIDE_GFX_VERSION=10.3.0 \
  ROCR_VISIBLE_DEVICES="$GU" \
  HIP_FORCE_DEV_KERNARG=1 \
  NCCL_P2P_DISABLE=0 \
  VLLM_SKIP_P2P_CHECK=0 \
  TORCH_BLAS_PREFER_HIPBLASLT=0 \
  PYTORCH_TUNABLEOP_ENABLED=0 \
  PYTORCH_TUNABLEOP_TUNING=0 \
  PYTORCH_TUNABLEOP_RECORD_UNTUNED=0 \
  PYTORCH_TUNABLEOP_EXPLICIT_LOAD=0 \
  VLLM_USE_NCCL_SYMM_MEM=0 \
  VLLM_USE_DEEP_GEMM=0 \
  VLLM_USE_FLASHINFER_SAMPLER=0 \
  OMP_NUM_THREADS=8 \
  TOKENIZERS_PARALLELISM=false \
  TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE=0 \
  TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/vserve/alu0914-vllm034-int4/torchinductor.01" \
  TRITON_CACHE_DIR="$HOME/.cache/vserve/alu0914-vllm034-int4/triton.01" \
  "$VENV/bin/vllm" serve "$MODEL" \
  --served-model-name "$SMN" \
  --quantization gptq \
  --block-size 1024 \
  --dtype float16 \
  --kv-cache-dtype float16 \
  --tensor-parallel-size "$TP" \
  --enable-custom-all-reduce \
  --gpu-memory-utilization "$GMU" \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs "$MAX_SEQS" \
  --enable-prefix-caching \
  --mamba-cache-mode align \
  --prefix-match-unit 64 \
  --prefix-cache-retention-interval 1024 \
  --enable-mamba-shared-prefix-checkpoint \
  --enable-chunked-prefill \
  --max-num-batched-tokens "$MBT" \
  --trust-remote-code \
  --skip-mm-profiling \
  --language-model-only \
  --generation-config auto \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"preserve_thinking":true}' \
  --compilation-config '{"mode":3,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,3,4,5,6,7,8,9]}' \
  "${CHAT_TPL_ARGS[@]}" \
  --enable-per-request-metrics \
  --enable-force-include-usage \
  --enable-prompt-tokens-details \
  --host 0.0.0.0 \
  --port "$PORT" \
  >> "$LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$PIDFILE"

log "PID: $PID  (pidfile: $PIDFILE)"
log "stop:  kill \$(cat $PIDFILE)"
log "health: curl -s http://127.0.0.1:$PORT/health"

# ------------------------------ health wait ---------------------------------
DEADLINE=$(( $(date +%s) + 1800 ))   # up to 30 min: download + compile + capture
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  if ! kill -0 "$PID" 2>/dev/null; then
    log "server process DIED during startup - log tail:"
    tail -n 40 "$LOG"
    die "startup failed"
  fi
  if "$VENV/bin/python" -c "
import urllib.request, sys
try:
    r = urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=5)
    sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)
" 2>/dev/null; then
    log "server HEALTHY on port $PORT"
    log "ALU all-reduce status: $(grep -m1 -E 'QuickReduce|all.redu' "$LOG" | head -1 || echo '(no AR line in log yet)')"
    break
  fi
  sleep 10
done
kill -0 "$PID" 2>/dev/null || die "server is not running (see $LOG)"

log "following log (Ctrl-C stops the tail only; use the kill command to stop the server)"
tail -n 0 -F "$LOG"
