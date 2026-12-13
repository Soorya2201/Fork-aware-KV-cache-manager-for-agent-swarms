#!/bin/bash
# Submit the whole CARC pipeline in order, then push results to the private data repo.
# Run on a login node from the repo root:   bash slurm/run_all.sh
#
#   fc_setup ──┬── fc_prefill ──┐
#              ├── fc_replay ───┼── fc_policies ──┐   (+ fc_sota: SGLang/Continuum baselines)
#              ├── fc_kernel    │                 │
#              ├── fc_compress  │                 ├── fc_publish (always runs last)
#              └── fc_trace7b ──┴─────────────────┘
#
# SKIP="trace7b kernel" leaves jobs out. Watch with: squeue -u $USER
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
ENV=slurm/carc.env
mkdir -p logs

if [ ! -f "$ENV" ]; then
  acct=$(sacctmgr -nP show assoc where user="$USER" format=account 2>/dev/null | sort -u | head -1)
  gres=$(sinfo -p gpu -h -o "%G" 2>/dev/null | tr ',' '\n')
  gpu=""
  for g in a100 a40 l40s h100; do echo "$gres" | grep -q "gpu:$g" && { gpu=$g; break; }; done
  [ -n "$acct" ] || { echo "Could not detect your SLURM account; run 'myaccount' and set ACCOUNT in $ENV"; }
  [ -n "$gpu" ] || { echo "No A100/A40/L40S/H100 found in 'sinfo -p gpu'; set GPU in $ENV"; gpu=a100; }
  sed -e "s|^ACCOUNT=.*|ACCOUNT=${acct:-CHANGE_ME}|" -e "s|^GPU=.*|GPU=$gpu|" \
      -e "s|^PROJ=.*|PROJ=$ROOT|" slurm/carc.env.example > "$ENV"
  echo "wrote $ENV (account=${acct:-?}, gpu=$gpu). Check it, then run this script again."
  exit 0
fi
source "$ENV"
grep -q "CHANGE_ME" "$ENV" && { echo "Set ACCOUNT in $ENV first (see 'myaccount')."; exit 1; }

[ -d "$PRIVATE/.git" ] || { echo "Private data repo missing at $PRIVATE. Clone it first:"
  echo "  git clone git@github-forkcache:Soorya2201/forkcache-data.git $PRIVATE"; exit 1; }
git -C "$PRIVATE" pull -q || echo "warning: could not pull the data repo"
[ -d "$ZAGE_DIR" ] || echo "warning: ZAGE_DIR=$ZAGE_DIR not found; fc_trace7b will fail"

# GPU: by default any GPU SGLang supports, whichever frees up first (the A100 queue alone can
# take days). GPU_CHOICES="a100" pins one type. Each job records the GPU it actually got.
GPU_CHOICES=${GPU_CHOICES:-a100|a40|l40s}
# Jobs whose latencies are compared with each other (replay, policies, sota) must run on the
# SAME GPU type, or TTFT differences would be GPU differences. A40: shortest queue on CARC.
COMPARE_GPU=${COMPARE_GPU:-a40}
sub() {  # sub <script> [sbatch args...]  -> prints job id
  local s=$1; shift
  local c=$GPU_CHOICES
  case $s in replay.sbatch|replay_policies.sbatch) c=$COMPARE_GPU ;; esac
  sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --gres=gpu:1 \
    --constraint="$c" "$@" "slurm/$s"
}
skip() { [[ " ${SKIP:-} " == *" $1 "* ]]; }

setup=$(sub setup.sbatch); echo "fc_setup     $setup"
after="--dependency=afterany:$setup"
ids=()
# fc_probe tries every server configuration and the plugin first (~30 min); the long jobs then
# start with the configuration that worked. They wait for it but run even if it fails.
if ! skip probe; then
  probe=$(sub probe.sbatch "$after"); ids+=("$probe"); echo "fc_probe     $probe"
  after="--dependency=afterany:$setup:$probe"
fi
skip prefill  || { prefill=$(sub prefill_curve.sbatch "$after"); ids+=("$prefill"); echo "fc_prefill   $prefill"; }
skip replay   || { replay=$(sub replay.sbatch "$after");         ids+=("$replay");  echo "fc_replay    $replay"; }
skip kernel   || { k=$(sub kernel.sbatch "$after");              ids+=("$k");       echo "fc_kernel    $k"; }
skip compress || { c=$(sub compression.sbatch "$after");         ids+=("$c");       echo "fc_compress  $c"; }
skip trace7b  || { t=$(sub trace_7b.sbatch "$after");            ids+=("$t");       echo "fc_trace7b   $t"; }
if ! skip policies; then
  dep=${after#--dependency=}; [ -n "${prefill:-}" ] && dep="$dep,afterany:$prefill"   # needs setup; runs even if prefill fails
  p=$(sub replay_policies.sbatch "--dependency=$dep"); ids+=("$p"); echo "fc_policies  $p"
  # SOTA baselines in parallel on another GPU (a crash in one job does not stop the other)
  skip sota || { q=$(RUNS="lfu slru continuum ttl" sub replay_policies.sbatch "--dependency=$dep" \
                     --job-name=fc_sota --export=ALL,RUNS="lfu slru continuum ttl"); ids+=("$q"); echo "fc_sota      $q"; }
fi
all=$(IFS=:; echo "${ids[*]:-$setup}")
pub=$(sbatch --parsable --account="$ACCOUNT" --partition="$CPU_PARTITION" \
      --dependency="afterany:$setup:$all" slurm/publish.sbatch)
echo "fc_publish   $pub   (pushes results to the private repo when everything above ends)"
echo "watch: squeue -u $USER     logs: ls logs/"
