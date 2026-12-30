#!/bin/bash
# GPU-hours used by this project, from SLURM's own accounting (login node, no job needed):
#   bash slurm/gpu_hours.sh            -> results/gpu_hours.md (+ the raw dump results/sacct_full.txt)
set -euo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/slurm/carc.env"
cd "$PROJ"
mkdir -p results
sacct -u "$USER" -A "$ACCOUNT" -S "${SINCE:-2026-11-01}" -X -P \
  --format=JobID,JobName,Partition,Start,ElapsedRaw,AllocTRES,State,NodeList > results/sacct_full.txt
.venv/bin/python analysis/gpu_hours.py --sacct results/sacct_full.txt --out results/gpu_hours.md
