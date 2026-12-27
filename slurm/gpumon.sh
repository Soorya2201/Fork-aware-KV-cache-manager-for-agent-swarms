# GPU telemetry for every job (sourced by slurm/lib.sh, after `cd $PROJ`).
#
# Writes results/gpumon/<job name>_<job id>:
#   _info.txt     nvidia-smi -q (driver, clocks, power limit, ECC, PCIe) + topology, once
#   _smi.csv      one row per GPU every GPUMON_MS ms (default 1000): utilization, memory, power,
#                 SM / memory clocks, temperature, throttle reasons, PCIe link
#   _dcgm.txt     DCGM profiling counters if dcgmi works on the node (SM active, SM occupancy,
#                 tensor pipe active, DRAM active, PCIe bytes): the hardware's own view of
#                 how busy each unit was, sampled every second
#   _events.txt   "<epoch seconds> <label>" lines written by gpumon_mark (e.g. replay start/end),
#                 so analysis/profile_report.py can integrate power over exactly that window
# The sampler stops when the job's shell exits.
GPUMON_DIR=${GPUMON_DIR:-$PROJ/results/gpumon}
mkdir -p "$GPUMON_DIR"
GPUMON_TAG="${SLURM_JOB_NAME:-local}_${SLURM_JOB_ID:-$$}"
GPUMON_BASE="$GPUMON_DIR/$GPUMON_TAG"
{ nvidia-smi -q; echo; echo "## topology"; nvidia-smi topo -m; } > "${GPUMON_BASE}_info.txt" 2>&1 || true

_GPUMON_FULL="timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit,clocks.sm,clocks.mem,clocks.max.sm,temperature.gpu,clocks_event_reasons.active,pcie.link.gen.current,pcie.link.width.current"
_GPUMON_BASIC="timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit,clocks.sm,clocks.mem,temperature.gpu"
_gpumon_fields=$_GPUMON_FULL
# older drivers call the throttle field clocks_throttle_reasons.active; drop fields until a query works
for f in "$_GPUMON_FULL" "${_GPUMON_FULL/clocks_event_reasons/clocks_throttle_reasons}" "$_GPUMON_BASIC"; do
  if nvidia-smi --query-gpu="$f" --format=csv,nounits >/dev/null 2>&1; then _gpumon_fields=$f; break; fi
done
nvidia-smi --query-gpu="$_gpumon_fields" --format=csv,nounits -lms "${GPUMON_MS:-1000}" \
  > "${GPUMON_BASE}_smi.csv" 2>/dev/null &
GPUMON_PID=$!
DCGM_PID=""
# DCGM field ids: 1002 SM active, 1003 SM occupancy, 1004 tensor pipe active, 1005 DRAM active,
# 1009 PCIe TX bytes, 1010 PCIe RX bytes, 1007 FP32 pipe active, 1008 FP16 pipe active
if command -v dcgmi >/dev/null 2>&1 && timeout 10 dcgmi discovery -l >/dev/null 2>&1; then
  dcgmi dmon -e 1002,1003,1004,1005,1007,1008,1009,1010 -d 1000 > "${GPUMON_BASE}_dcgm.txt" 2>&1 &
  DCGM_PID=$!
else
  echo "dcgmi not available on $(hostname): no DCGM profiling counters (nvidia-smi telemetry only)" \
    > "${GPUMON_BASE}_dcgm.txt"
fi
gpumon_mark() { echo "$(date +%s.%N) $*" >> "${GPUMON_BASE}_events.txt"; }
_gpumon_stop() { kill $GPUMON_PID $DCGM_PID 2>/dev/null || true; }
trap _gpumon_stop EXIT
gpumon_mark job_start
echo "GPU telemetry: ${GPUMON_BASE}_smi.csv (every ${GPUMON_MS:-1000} ms)"
