# Shared helpers for the job scripts.
source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/carc.env"
cd "$PROJ"
export PATH=$HOME/.local/bin:$PATH
source .venv/bin/activate
mkdir -p logs results
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv | tee "logs/gpu_${SLURM_JOB_ID:-local}.csv"
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
# name results after the GPU this job actually got (run_all lets Slurm pick any supported type)
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr 'A-Z' 'a-z' | grep -oE 'a100|a40|l40s|h100|v100|p100' | head -1 || true)
GPU=${GPU:-gpu}
echo "GPU for this job: $GPU"
# Current torch / SGLang wheels have no kernels for V100 (compute 7.0): stop with a clear message.
if [ "${CC%%.*}" -lt 8 ]; then
  echo "This GPU has compute capability $CC. SGLang needs 8.0+ (A100, A40, L40S). Set GPU in slurm/carc.env."
  exit 2
fi

# ---- CUDA toolkit (nvcc) for FlashInfer's JIT kernels -------------------------------------
# 1. already on PATH   2. a CARC module (CUDA_MODULE in carc.env, else the newest cuda/12.x)
# 3. the pip toolkit setup_env.sh puts in the venv.  None found: the server falls back to the
#    Triton attention backend, which needs no nvcc (see SERVER_FLAG_SETS).
find_cuda() {
  command -v nvcc >/dev/null && return 0
  if ! type module >/dev/null 2>&1; then
    for f in /etc/profile.d/lmod.sh /usr/share/lmod/lmod/init/bash; do [ -f "$f" ] && source "$f" && break; done
  fi
  if type module >/dev/null 2>&1; then
    local mods m
    mods="${CUDA_MODULE:-} $(module -t avail cuda 2>&1 | grep -E '^cuda/12' | sort -rV | tr '\n' ' ') $(module -t avail cuda 2>&1 | grep -E '^cuda/' | sort -rV | tr '\n' ' ')"
    for m in $mods; do
      module load "$m" >/dev/null 2>&1 && command -v nvcc >/dev/null && { echo "cuda: module $m"; return 0; }
    done
  fi
  local pip_nvcc
  pip_nvcc=$(python -c "import nvidia.cuda_nvcc as m, os; print(os.path.dirname(m.__file__) if m.__file__ else list(m.__path__)[0])" 2>/dev/null || true)
  if [ -n "$pip_nvcc" ] && [ -x "$pip_nvcc/bin/nvcc" ]; then
    export PATH=$pip_nvcc/bin:$PATH CUDA_HOME=$pip_nvcc
    echo "cuda: pip toolkit $pip_nvcc"; return 0
  fi
  return 1
}
if find_cuda; then
  export CUDA_HOME=${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}
  export CUDA_PATH=$CUDA_HOME
  echo "nvcc $(nvcc --version | grep -o 'release [0-9.]*')  CUDA_HOME=$CUDA_HOME"
  HAVE_NVCC=1
else
  echo "no nvcc found: servers will use the Triton attention backend"
  HAVE_NVCC=0
fi

# ---- SGLang server with fallbacks ----------------------------------------------------------
# Tried in order until one starts; the winner is remembered in logs/server_flags_ok.txt (shared
# by all jobs, so later jobs start with what worked). Results record the flags used.
SERVER_FLAG_SETS=(
  ""                                                                  # FlashInfer (needs nvcc)
  "--attention-backend triton --sampling-backend pytorch"             # no JIT compile
  "--attention-backend triton --sampling-backend pytorch --disable-cuda-graph --disable-piecewise-cuda-graph"
  "--attention-backend torch_native --sampling-backend pytorch --disable-cuda-graph --disable-piecewise-cuda-graph"
)
SERVER_START_TIMEOUT=${SERVER_START_TIMEOUT:-1200}
SERVER_FLAGS_USED=""

_try_server() {   # _try_server <log> <flagset> [extra flags...] ; 0 = up
  local log=$1 set=$2; shift 2
  # setsid: the server and its scheduler children share one process group we can kill.
  # shellcheck disable=SC2086
  setsid python -m sglang.launch_server --model-path "$MODEL" --port "$PORT" $set "$@" > "$log" 2>&1 &
  SERVER_PID=$!
  local t0=$SECONDS
  until curl -s "localhost:$PORT/health" >/dev/null; do
    if ! kill -0 $SERVER_PID 2>/dev/null; then return 1; fi
    if (( SECONDS - t0 > SERVER_START_TIMEOUT )); then echo "start timed out"; stop_server; return 1; fi
    sleep 5
  done
  return 0
}

start_server() {   # start_server <log> [extra sglang flags...]
  local log=$1; shift
  local order=() first="" i
  if [ -f logs/server_flags_ok.txt ]; then      # what worked before goes first
    local known; known=$(cat logs/server_flags_ok.txt)
    for i in "${!SERVER_FLAG_SETS[@]}"; do [ "${SERVER_FLAG_SETS[$i]}" = "$known" ] && first=$i; done
  fi
  [ -n "$first" ] && order+=("$first")
  for i in "${!SERVER_FLAG_SETS[@]}"; do
    [ "$i" = "$first" ] && continue
    [ "$HAVE_NVCC" = 0 ] && [ "$i" = 0 ] && continue    # FlashInfer can't JIT without nvcc
    order+=("$i")
  done
  for i in "${order[@]}"; do
    local set=${SERVER_FLAG_SETS[$i]}
    echo "starting SGLang [flags: ${set:-default}] $*" >&2
    if _try_server "$log" "$set" "$@"; then
      SERVER_FLAGS_USED=$set
      printf '%s' "$set" > logs/server_flags_ok.txt
      echo "server up [flags: ${set:-default}]" >&2
      grep -o "max_total_num_tokens=[0-9]*" "$log" | tail -1 || true
      return 0
    fi
    echo "server failed [flags: ${set:-default}]; last lines of $log:" >&2
    grep -E "Error|Exception" "$log" | grep -v "Ignore import" | tail -3 >&2 || true
    stop_server
    mv "$log" "${log%.log}_fail$i.log"
  done
  echo "server died with every flag set" >&2
  return 1
}

stop_server() {
  [ -n "${SERVER_PID:-}" ] || return 0
  kill -- -"$SERVER_PID" 2>/dev/null || kill "$SERVER_PID" 2>/dev/null || true
  for _ in $(seq 1 30); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
  kill -9 -- -"$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
  sleep 3   # let the port and GPU memory go
}
