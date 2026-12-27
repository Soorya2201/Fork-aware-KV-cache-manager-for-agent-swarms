#!/bin/bash
#SBATCH --job-name=fc_prof_serve
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# E6: SGLang decode profile per attention backend (bench/profile_serving.py): decode throughput
# for 4 groups x {4, 16, 32} forks, then a torch.profiler trace of 20 forward steps at 16 forks,
# with GPU telemetry (power, clocks) for each backend's window (gpumon_mark).
#   flashinfer_graph   SGLang default (FlashInfer, CUDA graphs): the production configuration
#   flashinfer         FlashInfer without CUDA graphs  \
#   triton             stock Triton backend             } same launch overhead as forkquant
#   fq16 fq8 fq4       forkquant at 16 / 8 / 4 bits    /
set -euo pipefail
source slurm/lib.sh
[ "$HAVE_NVCC" = 1 ] || { echo "no CUDA toolchain: SGLang cannot start"; exit 1; }
J=$SLURM_JOB_ID
OUT=results/profile/serving_${GPU}_${J}; RAW=results/profile_raw/serving_${GPU}_${J}
mkdir -p "$OUT" "$RAW"
export PYTHONPATH="$PROJ/sglang_ext:$PROJ/kernels:$PROJ/bench:${PYTHONPATH:-}"
NOGRAPH="--disable-cuda-graph --disable-piecewise-cuda-graph"
run() {   # run <label> <bits or ''> <sglang flags...>
  local label=$1 bits=$2; shift 2
  local log="logs/sglang_prof_${label}_${J}.log"
  if [ -n "$bits" ]; then export FORKQUANT_CONFIG="{\"bits\": $bits, \"log_every\": 50}"; else unset FORKQUANT_CONFIG; fi
  # shellcheck disable=SC2086
  if ! _try_server "$log" "" --enable-metrics --sampling-backend pytorch "$@"; then
    echo "SKIPPED $label: server failed"; grep -E "Error|Exception" "$log" | tail -5 || true; stop_server; return 0
  fi
  gpumon_mark "serve_start $label"
  python bench/profile_serving.py --url "http://127.0.0.1:$PORT" --label "$label" \
    --out "$OUT/$label.json" --trace-dir "$RAW/$label" || echo "profile $label failed"
  gpumon_mark "serve_end $label"
  server_ok "$log" || { echo "INVALID $label: server not ours"; mv "$OUT/$label.json" "$OUT/$label.json.invalid" 2>/dev/null || true; }
  grep "\[forkquant\] {" "$log" | tail -1 > "$OUT/${label}_forkquant_stats.txt" || true
  stop_server
}
# shellcheck disable=SC2086
run flashinfer_graph "" --attention-backend flashinfer
# shellcheck disable=SC2086
run flashinfer "" --attention-backend flashinfer $NOGRAPH
# shellcheck disable=SC2086
run triton "" --attention-backend triton $NOGRAPH
# shellcheck disable=SC2086
run fq16 16 --attention-backend forkquant $NOGRAPH
# shellcheck disable=SC2086
run fq8 8 --attention-backend forkquant $NOGRAPH
# shellcheck disable=SC2086
run fq4 4 --attention-backend forkquant $NOGRAPH
python analysis/profile_report.py --results results > "$OUT/report_preview.md" 2>&1 || true
echo "done: $OUT"
