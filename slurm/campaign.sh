#!/bin/bash
# Submit the next CARC campaign (docs/EXPERIMENTS.md), staged so the baseline is measured first:
#
#   stage 0  fc_setup -> baselines: lru, radix, noradix (rep 1, one replay per job) + prefill curve
#            in parallel: E2 forkquant (kernel tests, benchmark vs FlashInfer, answers in SGLang)
#                         E6 GPU profiling (Nsight Compute per GPU type, SGLang decode profile)
#                         E3 more 7B agent sessions (trace_7b)
#   gate     CPU job: the stage-0 replays must be complete and alone on their server (V1, V2)
#   stage 1  every policy x REPS repeats, one replay per job, all on COMPARE_GPU
#            (starts only if the gate passed; cancelled otherwise)
#   report   fc_publish: campaign_report.py + hypotheses.py, results pushed to the private repo
#
# Run on a login node from the repo root:   bash slurm/campaign.sh
#   REPS=3  POLICIES="..."  SKIP="forkquant trace7b profile"  PROFILE_GPUS="a40 a100"  COMPARE_GPU=a40  DRY=1 (print, submit nothing)
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/carc.env
grep -q "CHANGE_ME" slurm/carc.env && { echo "Set ACCOUNT in slurm/carc.env first."; exit 1; }
[ -d "$PRIVATE/.git" ] || { echo "Private data repo missing at $PRIVATE"; exit 1; }
git -C "$PRIVATE" pull -q || echo "warning: could not pull the data repo"
mkdir -p logs
REPS=${REPS:-3}
POLICIES=${POLICIES:-"lru radix noradix lfu slru continuum ttl skirental distaware fadistaware"}
COMPARE_GPU=${COMPARE_GPU:-a40}
GPU_CHOICES=${GPU_CHOICES:-a100|a40|l40s}
skip() { [[ " ${SKIP:-} " == *" $1 "* ]]; }
sub() {   # sub <constraint|-> <name> <script> [sbatch args...] -> job id
  local c=$1 name=$2 s=$3; shift 3
  local args=(--parsable --account="$ACCOUNT" --job-name="$name")
  if [ "$c" = - ]; then args+=(--partition="$CPU_PARTITION"); else args+=(--partition="$PARTITION" --gres=gpu:1 --constraint="$c"); fi
  if [ -n "${DRY:-}" ]; then echo "<$name>"; echo "  sbatch ${args[*]} $* slurm/$s" >&2; return; fi
  sbatch "${args[@]}" "$@" "slurm/$s"
}
setup=$(sub "$GPU_CHOICES" fc_setup setup.sbatch); echo "fc_setup      $setup"
A="--dependency=afterany:$setup"
prefill=$(sub "$GPU_CHOICES" fc_prefill prefill_curve.sbatch "$A"); echo "fc_prefill    $prefill"
stage0=(); all=("$prefill")
for p in lru radix noradix; do
  j=$(sub "$COMPARE_GPU" "fc_${p}_r1" replay_one.sbatch "$A" --export=ALL,POLICY=$p,REP=1)
  stage0+=("$j"); all+=("$j"); echo "stage0 $p r1  $j"
done
skip forkquant || { j=$(sub "$GPU_CHOICES" fc_forkquant forkquant.sbatch "$A"); all+=("$j"); echo "E2 forkquant  $j"; }
skip trace7b   || { j=$(sub "$GPU_CHOICES" fc_trace7b trace_7b.sbatch "$A");   all+=("$j"); echo "E3 trace7b    $j"; }
# E6 profiling: the kernel profile on every GPU type the partition has (SGLang/Triton need
# compute 8.0+, so V100/P100 are left out), and one SGLang serving profile
if [ -z "${PROFILE_GPUS:-}" ]; then
  feats=$(sinfo -p "$PARTITION" -h -o "%f" 2>/dev/null | tr ',' '\n' | tr 'A-Z' 'a-z' | sort -u || true)
  for g in a40 a100 l40s h100 h200; do grep -qx "$g" <<< "$feats" && PROFILE_GPUS="${PROFILE_GPUS:-} $g"; done
  PROFILE_GPUS=${PROFILE_GPUS:-"a40 a100 l40s"}
fi
skip profile || {
  for g in $PROFILE_GPUS; do
    j=$(sub "$g" "fc_prof_$g" profile_kernels.sbatch "$A"); all+=("$j"); echo "E6 kernels $g  $j"
  done
  j=$(sub "$GPU_CHOICES" fc_prof_serve profile_serving.sbatch "$A"); all+=("$j"); echo "E6 serving    $j"
}
gate=$(sub - fc_gate gate.sbatch "--dependency=afterany:$(IFS=:; echo "${stage0[*]}")"); echo "gate          $gate"
for p in $POLICIES; do
  for r in $(seq 1 "$REPS"); do
    case " lru radix noradix " in *" $p "*) [ "$r" = 1 ] && continue ;; esac
    j=$(sub "$COMPARE_GPU" "fc_${p}_r$r" replay_one.sbatch "--dependency=afterok:$gate,afterany:$prefill" \
        --kill-on-invalid-dep=yes --export=ALL,POLICY=$p,REP=$r)
    all+=("$j"); echo "stage1 $p r$r  $j"
  done
done
pub=$(sub - fc_publish publish.sbatch "--dependency=afterany:$gate:$(IFS=:; echo "${all[*]}")")
echo "fc_publish    $pub   (report + push to the private repo when everything above ends)"
echo "watch: squeue -u $USER"
