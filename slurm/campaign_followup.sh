#!/bin/bash
# Follow-up GPU campaign (docs/EXPERIMENTS.md, E7 and E8). Same job as E1 (slurm/replay_one.sbatch:
# one replay per job on its own SGLang server, A40, Qwen2.5-7B), new conditions:
#
#   E7  pool-size sweep, V100 trace (1,190 calls)       POOL_TOKENS 10000 and 40000
#       lru lfu ttl distaware fadistaware x 3 repeats = 30 jobs, ~1.2 h each   (~36 A40-hours)
#   E8  second workload, fresh 7B trace (1,560 calls)   POOL_TOKENS 10000 and 20000, + uncapped radix
#       lru lfu ttl distaware fadistaware x 3 x 2 pools + radix x 3 = 33 jobs, ~0.5 h each (~17 A40-hours)
#   report  fc_publish: analysis/followup_report.py (validity V1/V2, CIs, H15-H20) + push to the
#           private repo
#
# Every condition writes to its own folder, results/followup/<cond>/, so pools never mix.
# The 20K V100 numbers come from E1 (results/campaign/) and are not rerun.
#
# Run on a login node from the repo root:   bash slurm/campaign_followup.sh
#   ONLY="e7" or ONLY="e8"   REPS=3   DRY=1 (print the sbatch lines, submit nothing)
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/carc.env
[ -d "$PRIVATE/.git" ] || { echo "Private data repo missing at $PRIVATE"; exit 1; }
git -C "$PRIVATE" pull -q || echo "warning: could not pull the data repo"
mkdir -p logs
REPS=${REPS:-3}
GPU=${COMPARE_GPU:-a40}
POLICIES=${POLICIES:-"lru lfu ttl distaware fadistaware"}
# the prefill curve every E1 replay used (a40), so thresholds are fitted exactly as in E1
CURVE=${CURVE:-results/prefill/a40_qwen7b_curve.json}
[ -f "$CURVE" ] || CURVE=$PRIVATE/carc_runs/20261229_0847/results/prefill/a40_qwen7b_curve.json
V100=$PRIVATE/trace/carc_v100_trace.jsonl;           V100_S=$PRIVATE/results/schedule_carc_v100.json
T7B=$PRIVATE/trace/zage_trace_7b_a100_16507259.jsonl; T7B_S=$PRIVATE/results/schedule_7b_a100_16507259.json
for f in "$CURVE" "$V100" "$V100_S" "$T7B" "$T7B_S"; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
want() { [ -z "${ONLY:-}" ] || [[ " $ONLY " == *" $1 "* ]]; }
sub() {   # sub <name> <time> <exports> -> job id
  local args=(--parsable --account="$ACCOUNT" --job-name="$1" --partition="$PARTITION" --gres=gpu:1
              --constraint="$GPU" --time="$2" --export="ALL,$3")
  if [ -n "${DRY:-}" ]; then echo "<$1>"; echo "  sbatch ${args[*]} slurm/replay_one.sbatch" >&2; return; fi
  sbatch "${args[@]}" slurm/replay_one.sbatch
}
all=()
run() {   # run <exp> <trace-tag> <trace> <schedule> <pool|uncapped> <time> <policies...>
  local e=$1 tt=$2 tr=$3 sc=$4 pool=$5 tm=$6; shift 6
  local cond="${e}_${tt}_${pool}"
  for p in "$@"; do
    for r in $(seq 1 "$REPS"); do
      local ex="POLICY=$p,REP=$r,TRACE=$tr,SCHEDULE=$sc,CURVE=$CURVE,OUT=results/followup/$cond"
      [ "$pool" != uncapped ] && ex+=",POOL_TOKENS=$pool"
      j=$(sub "fc_${e}_${tt}_${pool}_${p}_r$r" "$tm" "$ex"); all+=("$j")
      echo "$cond $p r$r  $j"
    done
  done
}
if want e7; then
  for pool in 10000 40000; do run e7 v100 "$V100" "$V100_S" $pool 03:00:00 $POLICIES; done
fi
if want e8; then
  run e8 7b "$T7B" "$T7B_S" uncapped 01:30:00 radix
  for pool in 10000 20000; do run e8 7b "$T7B" "$T7B_S" $pool 01:30:00 $POLICIES; done
fi
[ ${#all[@]} -eq 0 ] && { echo "nothing submitted"; exit 0; }
pargs=(--parsable --account="$ACCOUNT" --job-name=fc_publish --partition="$CPU_PARTITION"
       "--dependency=afterany:$(IFS=:; echo "${all[*]}")")
if [ -n "${DRY:-}" ]; then echo "  sbatch ${pargs[*]} slurm/publish.sbatch" >&2; pub="<fc_publish>"; else pub=$(sbatch "${pargs[@]}" slurm/publish.sbatch); fi
echo "${#all[@]} replay jobs; fc_publish $pub (report + push when all end)"
echo "watch: squeue -u $USER"
