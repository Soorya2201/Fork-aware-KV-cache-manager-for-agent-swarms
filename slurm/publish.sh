#!/bin/bash
# Copy this run's results and job logs into the private data repo and push them.
# Runs as the last job of run_all.sh; can also be run by hand on a login node:
#   bash slurm/publish.sh
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}/slurm/carc.env"
cd "$PROJ"
STAMP=$(date +%Y%m%d_%H%M)
DEST="$PRIVATE/carc_runs/$STAMP"
mkdir -p "$DEST/logs"
# verdict table for every hypothesis (analysis/hypotheses.py), saved as results/hypotheses.md
"$PROJ/.venv/bin/python" analysis/hypotheses.py --results results --private "$PRIVATE" \
  > "logs/hypotheses_$STAMP.out" 2>&1 || echo "hypothesis check failed, see logs/hypotheses_$STAMP.out"
# E1 campaign (one replay per job, repeats): validity checks + hypotheses -> results/campaign/report.md
"$PROJ/.venv/bin/python" analysis/campaign_report.py --results results \
  > "logs/campaign_report_$STAMP.out" 2>&1 || echo "campaign report failed, see logs/campaign_report_$STAMP.out"
# E7/E8 follow-up campaign (slurm/campaign_followup.sh) -> results/followup/report.md
[ -d results/followup ] && { "$PROJ/.venv/bin/python" analysis/followup_report.py --results results \
  > "logs/followup_report_$STAMP.out" 2>&1 || echo "follow-up report failed, see logs/followup_report_$STAMP.out"; }
# GPU-hours from SLURM accounting -> results/gpu_hours.md
bash slurm/gpu_hours.sh > "logs/gpu_hours_$STAMP.out" 2>&1 || echo "gpu-hours failed, see logs/gpu_hours_$STAMP.out"
# E6: Nsight Compute / torch.profiler / serving profiles + GPU telemetry -> results/profile/report.md
"$PROJ/.venv/bin/python" analysis/profile_report.py --results results \
  > "logs/profile_report_$STAMP.out" 2>&1 || echo "profile report failed, see logs/profile_report_$STAMP.out"
for f in results/kernel_quant_*_float16.json; do      # model vs measured for every GPU type
  [ -f "$f" ] && "$PROJ/.venv/bin/python" analysis/roofline.py --measured "$f" > "results/roofline_vs_measured_$(basename "$f" .json).md" 2>&1 || true
done
# raw profiler reports (.ncu-rep, .nsys-rep, torch traces) stay on scratch: results/profile_raw/
rsync -a --exclude 'private/' --exclude 'profile_raw/' results/ "$DEST/results/"
cp logs/*.out logs/*.csv "$DEST/logs/" 2>/dev/null || true
for f in logs/sglang_*.log; do      # server logs can be large: keep the start and the end
  [ -f "$f" ] && { head -200 "$f"; echo "... [trimmed] ..."; tail -300 "$f"; } > "$DEST/logs/$(basename "$f")"
done
squeue -u "$USER" -h -o "%i %j %T" > "$DEST/logs/queue_at_publish.txt" 2>/dev/null || true
sacct -u "$USER" -S "$(date -d '-3 days' +%F)" -o JobID,JobName%20,State,Elapsed,ExitCode -n \
  > "$DEST/logs/sacct.txt" 2>/dev/null || true
cd "$PRIVATE"
git add -A
git -c user.name="${GIT_NAME:-Soorya2201}" -c user.email="${GIT_EMAIL:-Soorya2201@users.noreply.github.com}" \
  commit -q -m "CARC run $STAMP" || echo "nothing new to commit"
git pull -q --rebase || true
git push -q && echo "pushed carc_runs/$STAMP"
