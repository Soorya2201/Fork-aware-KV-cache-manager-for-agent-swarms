#!/bin/bash
#SBATCH --job-name=fc_probe
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
# Tries every server configuration once, then the eviction plugin and a short replay, and writes
# a pass/fail table to results/probe_<job>.txt. The fastest working flag set goes to
# logs/server_flags_ok.txt, so the long jobs start with it. Never fails the chain.
set -uo pipefail
source slurm/lib.sh
OUT="results/probe_${SLURM_JOB_ID}.txt"
SERVER_START_TIMEOUT=900
{ echo "probe $(date)  gpu: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
  echo "toolchain: ${TOOLCHAIN_LABEL:-NONE (see logs/toolchain_*.txt)}"
  python -c "import torch, sglang; print('torch', torch.__version__, 'sglang', sglang.__version__)"; } | tee "$OUT"
if [ "$HAVE_NVCC" = 0 ]; then
  echo "NO server configuration works: no CUDA toolchain for SGLang's JIT kernels" | tee -a "$OUT"; exit 0
fi

ask() {   # one ~2k-token prompt; prints seconds or FAIL
  python - "$PORT" <<'PY'
import sys, time, requests
t = time.time()
r = requests.post(f"http://127.0.0.1:{sys.argv[1]}/generate", timeout=300, json={
    "input_ids": list(range(100, 2100)), "sampling_params": {"max_new_tokens": 32, "temperature": 0}})
ok = r.ok and r.json().get("meta_info", {}).get("completion_tokens", 0) > 0
print(f"{time.time() - t:.2f}s" if ok else f"FAIL {r.status_code}")
PY
}

best="" best_t=1e9
for i in "${!SERVER_FLAG_SETS[@]}"; do
  set=${SERVER_FLAG_SETS[$i]}
  log="logs/sglang_probe${i}_${SLURM_JOB_ID}.log"
  if _try_server "$log" "$set"; then
    ask >/dev/null 2>&1                     # warm-up
    t=$(ask 2>&1 | tail -1)
    echo "flags[$i] ${set:-default}: server OK, 2k-token request $t" | tee -a "$OUT"
    s=${t%s}
    if [[ $s =~ ^[0-9.]+$ ]] && python -c "import sys; sys.exit(0 if $s < $best_t else 1)"; then best=$i; best_t=$s; fi
  else
    echo "flags[$i] ${set:-default}: server FAILED: $(grep -E 'Error|Exception' "$log" | grep -v 'Ignore import' | tail -1 | cut -c1-200)" | tee -a "$OUT"
  fi
  stop_server
done

if [ -z "$best" ]; then echo "NO server configuration works" | tee -a "$OUT"; exit 0; fi
printf '%s' "${SERVER_FLAG_SETS[$best]}" > logs/server_flags_ok.txt
echo "best: flags[$best] ${SERVER_FLAG_SETS[$best]:-default} ($best_t)" | tee -a "$OUT"

export PYTHONPATH=$PROJ/sglang_ext:${PYTHONPATH:-}
CURVE=$PRIVATE/results/prefill/v100_qwen7b_from_log_curve.json
for pol in skirental distaware; do
  if [ $pol = skirental ]; then
    cfg=$(python -c "import json;c=json.load(open('$CURVE'));print(json.dumps({'b':c['b'],'c':c['c'],'pool_tokens':$PRESSURE_TOKENS}))")
  else
    cfg='{"thresholds": [[1e12, 60.0]]}'
  fi
  log="logs/sglang_probe_${pol}_${SLURM_JOB_ID}.log"
  export FORKCACHE_EVICTION_CONFIG=$cfg
  if _try_server "$log" "${SERVER_FLAG_SETS[$best]}" \
       --radix-eviction-policy $pol --max-total-tokens "$PRESSURE_TOKENS" --enable-cache-report; then
    loaded=$(grep -c "\[forkcache\] radix eviction policy $pol" "$log")
    echo "plugin $pol: server OK, strategy loaded in $loaded process(es), request $(ask 2>&1 | tail -1)" | tee -a "$OUT"
    if [ $pol = distaware ]; then
      timeout 900 python bench/replay.py --backend sglang --url "http://127.0.0.1:$PORT" \
        --trace "$PRIVATE/trace/carc_v100_trace.jsonl" --schedule "$PRIVATE/results/schedule_carc_v100.json" \
        --limit-sessions 1 --time-scale 20 --label probe --out "results/probe_replay_${SLURM_JOB_ID}.json" \
        > "logs/probe_replay_${SLURM_JOB_ID}.txt" 2>&1 \
        && echo "replay smoke test (1 session, 20x speed, distaware): OK" | tee -a "$OUT" \
        || echo "replay smoke test: FAILED (exit $?), see logs/probe_replay_${SLURM_JOB_ID}.txt: $(tail -2 logs/probe_replay_${SLURM_JOB_ID}.txt | tr '\n' ' ')" | tee -a "$OUT"
    fi
  else
    echo "plugin $pol: server FAILED: $(grep -E 'Error|error:|Exception|forkcache' "$log" | grep -v 'Ignore import' | tail -2 | tr '\n' ' ' | cut -c1-300)" | tee -a "$OUT"
  fi
  stop_server
done
echo "probe done" | tee -a "$OUT"
