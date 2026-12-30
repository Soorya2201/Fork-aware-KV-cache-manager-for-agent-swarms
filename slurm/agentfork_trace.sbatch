#!/bin/bash
#SBATCH --job-name=fc_agentfork
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# Phase 2, AgentFork-Trace (docs/AGENTFORK_TRACE.md), CPU only:
#   1. characterize every recorded trace -> results/agentfork/characterization.{md,json}
#   2. if AGENTFORK_KEY is set, write release copies to $PRIVATE/release/agentfork/ and check that
#      the characterization is identical on them. They stay in the private repo: nothing is made
#      public before the PI approves.
#   sbatch --account=$ACCOUNT --partition=main slurm/agentfork_trace.sbatch
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/carc.env"
cd "$PROJ"
TRACES=${TRACES:-"$PRIVATE/trace/carc_v100_trace.jsonl $PRIVATE/trace/zage_trace_7b_a100_16507259.jsonl"}
args=(); for t in $TRACES; do args+=(--trace "$t"); done
.venv/bin/python analysis/agentfork_characterize.py "${args[@]}" --out results/agentfork/characterization.md
if [ -n "${AGENTFORK_KEY:-}" ]; then
  for t in $TRACES; do
    .venv/bin/python analysis/agentfork_anonymize.py --trace "$t" --verify \
      --out "$PRIVATE/release/agentfork/$(basename "$t")"
  done
else
  echo "AGENTFORK_KEY not set: characterization only, no release copies"
fi
