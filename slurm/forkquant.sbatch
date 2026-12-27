#!/bin/bash
#SBATCH --job-name=fc_forkquant
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# Phase 5.3: shared-prefix attention with the prefix KV in INT8 / INT4.
#   1. kernel tests (Triton vs torch reference on the same quantized prefix)
#   2. kernel benchmark vs FlashInfer cascade (FP16 and FP8) and FlashInfer batch decode
#   3. inside SGLang: the forkquant backend vs the stock Triton backend on a fork workload
#      (accuracy, identical outputs, throughput), stock run twice for the noise floor
# Submit on its own:  sbatch --account=$ACCOUNT --partition=gpu --gres=gpu:1 --constraint=a100 slurm/forkquant.sbatch
set -euo pipefail
source slurm/lib.sh
python -c "import flashinfer" 2>/dev/null || uv pip install flashinfer-python >/dev/null 2>&1 \
  || echo "flashinfer install failed: its rows will show the error"
J=$SLURM_JOB_ID
python kernels/test_quant_prefix.py 2>&1 | tee "results/forkquant_kernel_test_${J}.txt"
for dt in float16 bfloat16; do
  python kernels/bench_quant_cascade.py --dtype $dt --out "results/kernel_quant_${GPU}_${J}_${dt}.json" \
    || echo "kernel benchmark ($dt) failed"
done

[ "$HAVE_NVCC" = 1 ] || { echo "no CUDA toolchain: SGLang part skipped"; exit 0; }
export PYTHONPATH="$PROJ/sglang_ext:$PROJ/kernels:${PYTHONPATH:-}"
COMMON="--sampling-backend pytorch --disable-cuda-graph --disable-piecewise-cuda-graph --enable-metrics"
serve() {   # serve <label> <bits or ''> <sglang flags...>
  local label=$1 bits=$2; shift 2
  local log="logs/sglang_fq_${label}_${J}.log"
  if [ -n "$bits" ]; then export FORKQUANT_CONFIG="{\"bits\": $bits, \"log_every\": 50}"; else unset FORKQUANT_CONFIG; fi
  # shellcheck disable=SC2086
  if ! _try_server "$log" "" "$@" $COMMON; then
    echo "SKIPPED $label: server failed"; grep -E "Error|Exception" "$log" | tail -5 || true; stop_server; return 0
  fi
  gpumon_mark "serve_start fq_$label"
  python bench/fork_answers.py --url "http://127.0.0.1:$PORT" --label "$label" \
    --out "results/forkquant_answers_${label}_${J}.json" || echo "answers $label failed"
  gpumon_mark "serve_end fq_$label"
  if ! server_ok "$log"; then
    echo "INVALID $label: this job's server was not serving the whole run"
    mv "results/forkquant_answers_${label}_${J}.json" "results/forkquant_answers_${label}_${J}.json.invalid" 2>/dev/null || true
  fi
  grep "\[forkquant\] {" "$log" | tail -1 > "results/forkquant_stats_${label}_${J}.txt" || true
  stop_server
}
serve triton_a "" --attention-backend triton
serve fq16 16 --attention-backend forkquant
serve fq8 8 --attention-backend forkquant
serve fq4 4 --attention-backend forkquant
serve triton_b "" --attention-backend triton
python analysis/forkquant_report.py --job "$J"
