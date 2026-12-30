#!/bin/bash
#SBATCH --job-name=fc_rep
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00   # one replay: ~1.2 h at time scale 1, plus server start
#SBATCH --output=logs/%x_%j.out
# ONE replay of the V100 trace on its own SGLang server: POLICY (below) and REP (repeat number).
# One replay per job means no two replays can ever share a server (run 20261213_0145), and the
# repeats give confidence intervals. Submitted by slurm/campaign.sh; by hand:
#   sbatch --export=ALL,POLICY=lru,REP=1 --constraint=a40 ... slurm/replay_one.sbatch
#
#   noradix   radix cache off                          (uncapped pool)
#   radix     stock radix cache, LRU                   (uncapped pool)
#   lru       stock radix cache, LRU                   (pool capped at PRESSURE_TOKENS; from here on)
#   lfu slru  SGLang built-in policies
#   continuum ttl          Continuum-style TTL (Li et al. 2025), with / without its cost gate
#   skirental distaware fadistaware                    ours (sglang_ext/forkcache_strategy.py)
#
# Contamination check: the server's own prompt-token counter (/metrics) is read before and after
# the replay; the difference must equal what this replay sent (analysis/campaign_report.py).
set -euo pipefail
source slurm/lib.sh
: "${POLICY:?set POLICY}" "${REP:?set REP}"
TRACE=${TRACE:-$PRIVATE/trace/carc_v100_trace.jsonl}
SCHEDULE=${SCHEDULE:-$PRIVATE/results/schedule_carc_v100.json}
TIME_SCALE=${TIME_SCALE:-1}
OUT=${OUT:-results/campaign}; mkdir -p "$OUT"
TAG="${POLICY}_r${REP}_${SLURM_JOB_ID}"
CURVE=${CURVE:-$(ls -t results/prefill/*_qwen7b_curve.json 2>/dev/null | head -1 || true)}
CURVE=${CURVE:-$PRIVATE/results/prefill/v100_qwen7b_from_log_curve.json}
POOL_TOKENS=${POOL_TOKENS:-$PRESSURE_TOKENS}
export PYTHONPATH=$PROJ/sglang_ext:${PYTHONPATH:-}

cfg='{}'; flags=(--enable-cache-report --enable-metrics)
case $POLICY in
  noradix) flags+=(--disable-radix-cache) ;;
  radix)   ;;
  lru)     flags+=(--max-total-tokens "$POOL_TOKENS") ;;
  lfu|slru) flags+=(--max-total-tokens "$POOL_TOKENS" --radix-eviction-policy "$POLICY") ;;
  skirental|distaware|fadistaware|continuum|ttl)
    python analysis/fit_thresholds.py --trace "$TRACE" --curve "$CURVE" --pool-tokens "$POOL_TOKENS" --budget \
      --out "$OUT/thresholds_$TAG.json" --keep-out "$OUT/keep_$TAG.json" --ttl-out "$OUT/ttl_$TAG.json"
    case $POLICY in
      skirental) cfg=$(python -c "import json;c=json.load(open('$CURVE'));print(json.dumps({'b':c['b'],'c':c['c'],'pool_tokens':int('$POOL_TOKENS')}))") ;;
      distaware) cfg="{\"thresholds\": $(cat "$OUT/thresholds_$TAG.json")}" ;;
      fadistaware) cfg="{\"thresholds\": $(cat "$OUT/thresholds_$TAG.json"), \"keep\": $(cat "$OUT/keep_$TAG.json")}" ;;
      *) cfg=$(cat "$OUT/ttl_$TAG.json") ;;
    esac
    flags+=(--max-total-tokens "$POOL_TOKENS" --radix-eviction-policy "$POLICY") ;;
  *) echo "unknown POLICY $POLICY"; exit 2 ;;
esac
export FORKCACHE_EVICTION_CONFIG=$cfg
echo "policy $POLICY rep $REP curve $CURVE pool $POOL_TOKENS config $cfg"

LOG="logs/sglang_${TAG}.log"
start_server "$LOG" "${flags[@]}" > "$OUT/server_$TAG.txt" || { echo "FAILED $TAG: server did not start"; exit 1; }
echo "flags: ${SERVER_FLAGS_USED:-default} ${flags[*]}" >> "$OUT/server_$TAG.txt"
echo "gpu: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" >> "$OUT/server_$TAG.txt"
curl -s "localhost:$PORT/metrics" > "$OUT/metrics_before_$TAG.txt" || true
gpumon_mark replay_start "$TAG"
python bench/replay.py --backend sglang --url "http://127.0.0.1:$PORT" --trace "$TRACE" \
  --schedule "$SCHEDULE" --time-scale "$TIME_SCALE" --label "$POLICY" --out "$OUT/$TAG.json" \
  || echo "replay $TAG failed"
gpumon_mark replay_end "$TAG"
curl -s "localhost:$PORT/metrics" > "$OUT/metrics_after_$TAG.txt" || true
if [ "$POLICY" != noradix ] && [ "$POLICY" != radix ] && [ "$POLICY" != lru ] \
   && ! grep -q "radix eviction policy $POLICY" "$LOG" && ! grep -qi "eviction.*$POLICY" "$LOG"; then
  echo "WARNING $TAG: no log line shows the $POLICY strategy active" | tee -a "$OUT/server_$TAG.txt"
fi
if ! server_ok "$LOG"; then
  echo "INVALID $TAG: this job's server was not serving the whole replay"
  mv "$OUT/$TAG.json" "$OUT/$TAG.json.invalid" 2>/dev/null || true
fi
stop_server
