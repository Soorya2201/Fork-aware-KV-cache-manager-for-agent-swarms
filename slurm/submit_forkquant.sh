#!/bin/bash
# Submit Phase 5.3 (low-bit shared-prefix attention) and publish its results afterwards.
# Run on a login node from the repo root:   bash slurm/submit_forkquant.sh
#   GPU_CHOICES="a100" pins the GPU type (default: whichever of A100 / A40 / L40S frees first;
#   the job records the GPU it got, and the A100's 40 MB L2 matters for the small shapes).
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/carc.env
mkdir -p logs
c=${GPU_CHOICES:-a100|a40|l40s}
fq=$(sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --gres=gpu:1 --constraint="$c" slurm/forkquant.sbatch)
echo "fc_forkquant $fq"
pub=$(sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --dependency=afterany:$fq slurm/publish.sbatch)
echo "fc_publish   $pub"
