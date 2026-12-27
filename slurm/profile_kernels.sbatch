#!/bin/bash
#SBATCH --job-name=fc_prof_kern
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# E6: hardware profile of the E2 kernels on whatever GPU this job got (submitted once per GPU
# type by slurm/campaign.sh: PROFILE_GPUS).
#   1. the E2 benchmark itself (timings, errors, memory) in FP16, so every GPU type has it
#   2. torch.profiler kernel breakdown of every method x shape (no counter permission needed)
#   3. Nsight Compute counters of every method x shape: DRAM bytes, L2 hit rate, achieved DRAM
#      and SM throughput, occupancy, registers / shared memory. ncu flushes the caches before each
#      kernel (--cache-control all, like the benchmark) and does not lock clocks
#      (--clock-control none), so its times compare with the benchmark's CUDA-event times.
#      If the cluster forbids counter access (ERR_NVGPUCTRPERM) that is recorded and step 3 skipped.
#   4. Nsight Systems timeline of one shape (launch gaps between our three kernels).
set -euo pipefail
source slurm/lib.sh
python -c "import flashinfer" 2>/dev/null || uv pip install flashinfer-python >/dev/null 2>&1 || true
J=$SLURM_JOB_ID
OUT=results/profile/${GPU}_${J}; mkdir -p "$OUT" "results/profile_raw/${GPU}_${J}"
RAW=results/profile_raw/${GPU}_${J}
python -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__, 'cuda', torch.version.cuda)" | tee "$OUT/versions.txt"
nvidia-smi --query-gpu=name,clocks.max.sm,clocks.max.mem,memory.total,power.limit --format=csv >> "$OUT/versions.txt"

gpumon_mark bench_start
python kernels/bench_quant_cascade.py --dtype float16 --out "results/kernel_quant_${GPU}_${J}_float16.json" \
  || echo "benchmark failed"
gpumon_mark bench_end torch_start
python kernels/profile_kernels.py --torch --out "$OUT/torchprof.json" || echo "torch profile failed"
gpumon_mark torch_end

# ---- Nsight Compute ----------------------------------------------------------------------
NCU=$(command -v ncu || true)
for d in "${CUDA_HOME:-}" /usr/local/cuda /usr/local/cuda-12*; do
  [ -n "$NCU" ] && break
  [ -n "$d" ] && NCU=$(ls "$d"/bin/ncu "$d"/nsight-compute*/ncu 2>/dev/null | head -1 || true)
done
if [ -z "$NCU" ]; then
  for m in nsight-compute cuda; do module load "$m" >/dev/null 2>&1 && NCU=$(command -v ncu || true) && [ -n "$NCU" ] && break; done
fi
echo "ncu: ${NCU:-not found}" | tee -a "$OUT/versions.txt"
NCU_OK=0
if [ -n "$NCU" ]; then
  "$NCU" --version | tail -1 >> "$OUT/versions.txt"
  "$NCU" --target-processes all --metrics dram__bytes_read.sum python -c \
    "import torch; x=torch.ones(1<<20,device='cuda'); (x*2).sum().item()" > "$OUT/ncu_permission_check.txt" 2>&1 || true
  if grep -q "ERR_NVGPUCTRPERM" "$OUT/ncu_permission_check.txt"; then
    echo "ncu: counter access denied on $(hostname) (ERR_NVGPUCTRPERM); hardware counters skipped" | tee -a "$OUT/versions.txt"
  elif grep -q "dram__bytes_read.sum" "$OUT/ncu_permission_check.txt"; then
    NCU_OK=1
  else
    echo "ncu permission check gave no metric; see ncu_permission_check.txt" | tee -a "$OUT/versions.txt"
  fi
fi
METRICS=dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,lts__t_sector_hit_rate.pct,gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,launch__shared_mem_per_block_dynamic,launch__grid_size,launch__block_size,launch__waves_per_multiprocessor
if [ "$NCU_OK" = 1 ]; then
  gpumon_mark ncu_start
  NCASES=$(python kernels/profile_kernels.py --list | wc -l)
  for i in $(seq 0 $((NCASES - 1))); do
    for m in fi_decode_fp16 fi_cascade_fp16 fi_cascade_fp8 ours_fp16 ours_int8 ours_int4; do
      rep="$RAW/ncu_c${i}_${m}"
      # a metric this GPU lacks makes ncu refuse the whole list: retry without the optional ones
      if ! timeout 900 "$NCU" --profile-from-start off --target-processes all --cache-control all \
             --clock-control none --metrics "$METRICS" -f -o "$rep" \
             python kernels/profile_kernels.py --case "$i" --method "$m" > "$rep.log" 2>&1; then
        timeout 900 "$NCU" --profile-from-start off --target-processes all --cache-control all \
          --clock-control none --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,gpu__time_duration.sum \
          -f -o "$rep" python kernels/profile_kernels.py --case "$i" --method "$m" >> "$rep.log" 2>&1 \
          || { echo "ncu failed: case $i $m"; tail -3 "$rep.log"; continue; }
      fi
      "$NCU" --import "$rep.ncu-rep" --csv --page raw --print-units base > "$OUT/ncu_c${i}_${m}.csv" 2>/dev/null \
        || echo "ncu export failed: case $i $m"
    done
  done
  gpumon_mark ncu_end
fi

# ---- Nsight Systems: one shape, our INT8 kernel and FlashInfer cascade ---------------------
NSYS=$(command -v nsys || ls "${CUDA_HOME:-/none}"/bin/nsys 2>/dev/null | head -1 || true)
if [ -n "$NSYS" ]; then
  for m in ours_int8 fi_cascade_fp16; do
    timeout 600 "$NSYS" profile -t cuda,nvtx --capture-range=cudaProfilerApi -f true -o "$RAW/nsys_c3_$m" \
      python kernels/profile_kernels.py --case 3 --method "$m" > "$RAW/nsys_c3_$m.log" 2>&1 || true
    "$NSYS" stats -r cuda_gpu_trace -f csv -o "$OUT/nsys_c3_$m" "$RAW/nsys_c3_$m.nsys-rep" >/dev/null 2>&1 || true
  done
else
  echo "nsys not found: timeline skipped" | tee -a "$OUT/versions.txt"
fi
python analysis/profile_report.py --results results > "$OUT/report_preview.md" 2>&1 || true
echo "done: $OUT"
