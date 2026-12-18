#!/bin/bash
#SBATCH --job-name=fc_policies
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00   # 4 replays took 4h54m in run 20261213_0145; 14 h never fit before CARC maintenance
#SBATCH --output=logs/%x_%j.out
# Phase 4.1: eviction policies inside SGLang, KV pool capped at PRESSURE_TOKENS so eviction
# decisions matter. RUNS picks the policies (run_all.sh submits two of these in parallel):
#   ours:      lru skirental distaware fadistaware      (fc_policies)
#   baselines: lfu slru continuum ttl                    (fc_sota: SGLang's built-in policies and
#              a Continuum-style TTL, Li et al. 2025, with and without its cost gate)
# Uses the newest prefill curve from prefill_curve.sbatch (falls back to the V100-log curve).
set -euo pipefail
source slurm/lib.sh
TRACE=${TRACE:-$PRIVATE/trace/carc_v100_trace.jsonl}
SCHEDULE=${SCHEDULE:-$PRIVATE/results/schedule_carc_v100.json}
TIME_SCALE=${TIME_SCALE:-1}
CURVE=${CURVE:-$(ls -t results/prefill/*_qwen7b_curve.json 2>/dev/null | head -1 || true)}   # no curve yet must not abort the job
CURVE=${CURVE:-$PRIVATE/results/prefill/v100_qwen7b_from_log_curve.json}
POOL_TOKENS=${POOL_TOKENS:-$PRESSURE_TOKENS}
echo "curve: $CURVE  pool: $POOL_TOKENS tokens"
python analysis/fit_thresholds.py --trace "$TRACE" --curve "$CURVE" --pool-tokens "$POOL_TOKENS" \
  --out "results/thresholds_cost_${SLURM_JOB_ID}.json"
# fixed (capped) pool = budget mode, paper/model.md 5.4: pin for 1.2 x the largest gap seen
python analysis/fit_thresholds.py --trace "$TRACE" --curve "$CURVE" --pool-tokens "$POOL_TOKENS" --budget \
  --out "results/thresholds_${SLURM_JOB_ID}.json" --keep-out "results/keep_${SLURM_JOB_ID}.json" \
  --ttl-out "results/ttl_${SLURM_JOB_ID}.json"
SKI_CFG=$(python -c "import json;c=json.load(open('$CURVE'));print(json.dumps({'b':c['b'],'c':c['c'],'pool_tokens':int('$POOL_TOKENS')}))")
export PYTHONPATH=$PROJ/sglang_ext:${PYTHONPATH:-}

run() {   # run <label> <plugin config json> [server flags]
  local label=$1; export FORKCACHE_EVICTION_CONFIG=$2; shift 2
  local log="logs/sglang_${label}_${SLURM_JOB_ID}.log"
  if ! start_server "$log" --enable-cache-report --enable-metrics --max-total-tokens "$POOL_TOKENS" "$@"; then
    echo "SKIPPED $label: server failed to start (see $log)"; return 0
  fi
  python bench/replay.py --backend sglang --url "http://127.0.0.1:$PORT" --trace "$TRACE" \
    --schedule "$SCHEDULE" --time-scale "$TIME_SCALE" --label "$label" \
    --out "results/policy_${label}_${SLURM_JOB_ID}.json" || echo "replay $label failed"
  if ! server_ok "$log"; then   # never keep numbers from another server
    echo "INVALID $label: this job's server was not serving the whole replay"
    mv "results/policy_${label}_${SLURM_JOB_ID}.json" "results/policy_${label}_${SLURM_JOB_ID}.json.invalid" 2>/dev/null || true
  fi
  echo "$label flags: ${SERVER_FLAGS_USED:-default}" >> "results/policy_flags_${SLURM_JOB_ID}.txt"
  stop_server
}
# plugin config goes in FORKCACHE_EVICTION_CONFIG (SGLang has no config flag); see sglang_ext/
TH=$(cat "results/thresholds_${SLURM_JOB_ID}.json"); KEEP=$(cat "results/keep_${SLURM_JOB_ID}.json")
TTL_CFG=$(cat "results/ttl_${SLURM_JOB_ID}.json")
for r in ${RUNS:-lru skirental distaware fadistaware}; do
  case $r in
    lru)         run lru '{}' ;;
    lfu|slru)    run "$r" '{}' --radix-eviction-policy "$r" ;;      # SGLang built-ins
    skirental)   run skirental "$SKI_CFG" --radix-eviction-policy skirental ;;
    distaware)   run distaware "{\"thresholds\": $TH}" --radix-eviction-policy distaware ;;
    fadistaware) run fadistaware "{\"thresholds\": $TH, \"keep\": $KEEP}" --radix-eviction-policy fadistaware ;;
    continuum|ttl) run "$r" "$TTL_CFG" --radix-eviction-policy "$r" ;;
    *) echo "unknown policy $r" ;;
  esac
done
