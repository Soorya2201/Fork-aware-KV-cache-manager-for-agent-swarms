#!/bin/bash
#SBATCH --job-name=fc_gate
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x_%j.out
# Stage-0 gate (CPU): the baseline replays (lru, radix, noradix) must be complete and alone on
# their server before any stage-1 GPU job may start. Exit 1 = stage 1 is cancelled
# (campaign.sh submits it with --dependency=afterok:<gate> --kill-on-invalid-dep=yes).
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/carc.env"
cd "$PROJ"
.venv/bin/python analysis/campaign_report.py --results results --gate
