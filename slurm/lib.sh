# Shared helpers for the job scripts.
# set -a exports every setting in carc.env, so Python sees them too (ZAGE_DIR was invisible to
# trace/run_zage_traced.py without it, and fc_trace7b failed with "No module named 'agents'").
set -a
source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/carc.env"
set +a
# One port per job. Several jobs can share a node; with one fixed port the second server failed
# to bind and its replay silently ran against the other job's server (run 20261213_0145).
PORT=$(python3 -c '
import socket, sys
base, job = int(sys.argv[1]), int(sys.argv[2])
for i in range(2000):
    p = base + (job + i) % 2000
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", p)); s.close(); print(p); break
    except OSError:
        s.close()
' "${PORT:-30000}" "${SLURM_JOB_ID:-0}")
export PORT
echo "SGLang port for this job: $PORT"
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
source slurm/gpumon.sh   # per-second GPU telemetry for this job (results/gpumon/)
# Current torch / SGLang wheels have no kernels for V100 (compute 7.0): stop with a clear message.
if [ "${CC%%.*}" -lt 8 ]; then
  echo "This GPU has compute capability $CC. SGLang needs 8.0+ (A100, A40, L40S). Set GPU in slurm/carc.env."
  exit 2
fi

# ---- CUDA toolchain for SGLang's JIT kernels -----------------------------------------------
# SGLang 0.5.10 compiles rope / KV-store / scheduler kernels with nvcc + a C++20 g++ on first
# use, whatever the attention backend. slurm/toolchain.sh (run by fc_setup) finds a working
# pair and writes .venv/toolchain.env; if a job runs before that, it searches quickly here.
[ -f .venv/toolchain.env ] || bash slurm/toolchain.sh || true
if [ -f .venv/toolchain.env ]; then
  source .venv/toolchain.env
  echo "toolchain: $TOOLCHAIN_LABEL"
  HAVE_NVCC=1
else
  echo "NO CUDA toolchain (see logs/toolchain_*.txt): SGLang servers cannot start in this job"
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
  if curl -s -m 2 "localhost:$PORT/health" >/dev/null; then
    echo "port $PORT is already served by another process; refusing to start" >&2; return 1
  fi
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
  # the server that answered must be ours: still alive and bound to this job's port
  sleep 2
  if ! kill -0 $SERVER_PID 2>/dev/null || grep -q "address already in use" "$log"; then
    echo "the server answering on port $PORT is not this job's server" >&2; stop_server; return 1
  fi
  return 0
}

server_ok() {   # server_ok <log>: 0 if this job's server is still the one serving (check after a replay)
  [ -n "${SERVER_PID:-}" ] && kill -0 "$SERVER_PID" 2>/dev/null && ! grep -q "address already in use" "$1"
}

start_server() {   # start_server <log> [extra sglang flags...]
  local log=$1; shift
  if [ "$HAVE_NVCC" = 0 ]; then echo "server not started: no CUDA toolchain" >&2; return 1; fi
  local order=() first="" i
  if [ -f logs/server_flags_ok.txt ]; then      # what worked before goes first
    local known; known=$(cat logs/server_flags_ok.txt)
    for i in "${!SERVER_FLAG_SETS[@]}"; do [ "${SERVER_FLAG_SETS[$i]}" = "$known" ] && first=$i; done
  fi
  [ -n "$first" ] && order+=("$first")
  for i in "${!SERVER_FLAG_SETS[@]}"; do
    [ "$i" = "$first" ] && continue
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
