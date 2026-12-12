#!/bin/bash
# Find a CUDA compiler + C++20 host compiler that can build SGLang's JIT kernels, and write
# them to .venv/toolchain.env (sourced by slurm/lib.sh in every job).
#
# Why: SGLang 0.5.10 compiles rope, KV-store and scheduler kernels with nvcc on first use
# (sglang/jit_kernel via tvm_ffi), with no fallback, using -std=c++20. Compute nodes have no
# nvcc on PATH, Rocky 8's g++ is 8.5 (no C++20), and the pip nvidia-cuda-nvcc-cu12 wheel ships
# only ptxas (run 20261211: every server config failed with "Could not find CUDA installation").
#
# Each candidate (nvcc, g++) pair is tested by building and running SGLang's own
# clamp_position kernel on this GPU, exactly the path the server takes. Candidates, in order:
#   1. nvcc already on PATH          2. CARC Lmod modules (gcc/* then cuda/*)
#   3. toolkits/compilers found on disk (spack trees, /usr/local/cuda*, gcc-toolset)
#   4. (--install only) conda-forge CUDA 12.8 + gcc 13 via micromamba into $PROJ/.cuda
# Usage: bash slurm/toolchain.sh [--install]     (run inside a GPU job; exits 0 either way)
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/carc.env"
cd "$PROJ"
ENV_OUT=.venv/toolchain.env
REPORT=logs/toolchain_${SLURM_JOB_ID:-local}.txt
mkdir -p logs
INSTALL=0; [ "${1:-}" = "--install" ] && INSTALL=1
PY=$PROJ/.venv/bin/python
log() { echo "$*" | tee -a "$REPORT"; }
log "toolchain search $(date)  host $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

gxx_major() { "$1" -dumpversion 2>/dev/null | cut -d. -f1; }

# try <nvcc> <g++> <label>: 0 if SGLang's JIT kernel builds and runs with this pair
try() {
  local nvcc=$1 cxx=$2 label=$3 home lib gm
  home=$(cd "$(dirname "$nvcc")/.." && pwd)
  gm=$(gxx_major "$cxx"); [ -n "$gm" ] && [ "$gm" -ge 10 ] || { log "  skip $label: $cxx is gcc ${gm:-?} (< 10, no C++20)"; return 1; }
  [ -f "$home/include/cuda_runtime.h" ] || { log "  skip $label: no $home/include/cuda_runtime.h"; return 1; }
  lib=$(dirname "$("$cxx" -print-file-name=libstdc++.so.6)")   # the newer libstdc++ the JIT .so needs
  local cache; cache=$(mktemp -d "${TMPDIR:-/tmp}/tvmffi.XXXXXX")
  log "  try $label: nvcc $("$nvcc" --version | grep -o 'release [0-9.]*')  g++ $("$cxx" -dumpfullversion 2>/dev/null)"
  if env PATH="$home/bin:$(dirname "$cxx"):$PATH" CUDA_HOME="$home" CUDA_PATH="$home" CXX="$cxx" \
       CC="$(dirname "$cxx")/gcc" NVCC_PREPEND_FLAGS="-ccbin $cxx" TVM_FFI_CACHE_DIR="$cache" \
       LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$home/lib64:$lib" \
       timeout 900 "$PY" - >>"$REPORT" 2>&1 <<'PY'
import torch
from sglang.jit_kernel.clamp_position import clamp_position_cuda
out = clamp_position_cuda(torch.tensor([0, 1, 5], device="cuda", dtype=torch.int64))
assert out.tolist() == [0, 0, 4], out
print("    JIT kernel ok:", out.tolist())
PY
  then
    { echo "# written by slurm/toolchain.sh $(date) on $(hostname): $label"
      echo "export CUDA_HOME=$home CUDA_PATH=$home CXX=$cxx CC=$(dirname "$cxx")/gcc"
      echo "export NVCC_PREPEND_FLAGS='-ccbin $cxx'"
      echo "export PATH=$home/bin:$(dirname "$cxx"):\$PATH"
      echo "export LD_LIBRARY_PATH=\${LD_LIBRARY_PATH:+\$LD_LIBRARY_PATH:}$home/lib64:$lib"
      echo "export TVM_FFI_CACHE_DIR=$PROJ/.cache/tvm-ffi"
      echo "TOOLCHAIN_LABEL='$label'"; } > "$ENV_OUT"
    log "  OK $label -> $ENV_OUT"
    return 0
  fi
  log "  failed $label (see $REPORT)"
  return 1
}

# host compilers that can do C++20, newest first
host_compilers() {
  local c
  for c in $(command -v g++ 2>/dev/null) \
           /opt/rh/gcc-toolset-1[0-4]/root/usr/bin/g++ \
           /apps/spack/*/apps/*/gcc-*/gcc-1[0-4]*/bin/g++ \
           /apps/spack/*/apps/*/*/gcc-1[0-4]*/bin/g++ \
           /spack/apps/gcc/1[0-4]*/bin/g++ /apps/generic/gcc/1[0-4]*/bin/g++; do
    [ -x "$c" ] && [ "$(gxx_major "$c")" -ge 10 ] 2>/dev/null && echo "$(gxx_major "$c") $c"
  done | sort -rn | awk '!seen[$2]++ {print $2}'
}
# CUDA 12 toolkits on disk, newest first (torch is cu128; 12.x nvcc matches its runtime)
cuda_toolkits() {
  local n
  for n in $(command -v nvcc 2>/dev/null) /usr/local/cuda-12*/bin/nvcc /usr/local/cuda/bin/nvcc \
           /apps/spack/*/apps/*/*/cuda-12*/bin/nvcc /apps/spack/*/apps/*/cuda-12*/bin/nvcc \
           /spack/apps/*/cuda-12*/bin/nvcc /spack/apps/cuda/12*/bin/nvcc /apps/generic/cuda*12*/bin/nvcc; do
    [ -x "$n" ] && echo "$("$n" --version | grep -o 'release [0-9.]*' | cut -d' ' -f2) $n"
  done | sort -rV | awk '!seen[$2]++ {print $2}'
}

found=0
# 1 + 3: anything on PATH or on disk
for n in $(cuda_toolkits); do
  for c in $(host_compilers); do try "$n" "$c" "disk: $n + $c" && { found=1; break 2; }; done
done

# 2: Lmod modules (CARC's tree is hierarchical: cuda appears after a gcc is loaded)
if [ $found = 0 ]; then
  type module >/dev/null 2>&1 || for f in /etc/profile.d/lmod.sh /usr/share/lmod/lmod/init/bash /etc/profile.d/modules.sh; do
    [ -f "$f" ] && source "$f" && break; done
  if type module >/dev/null 2>&1; then
    gccs=$(module -t avail gcc 2>&1 | grep -E '^gcc/1[0-4]' | sort -rV)
    log "  modules: gcc candidates: $(echo $gccs)"
    for g in ${CUDA_GCC_MODULE:-} $gccs; do
      cudas=$( (module load "$g" >/dev/null 2>&1; module -t avail cuda 2>&1 | grep -E '^cuda/12' | sort -rV) )
      log "  modules: with $g: $(echo $cudas)"
      for cm in ${CUDA_MODULE:-} $cudas; do
        pair=$( (module load "$g" "$cm" >/dev/null 2>&1 && echo "$(command -v nvcc) $(command -v g++)") )
        set -- $pair
        [ $# = 2 ] && try "$1" "$2" "module $g $cm" && { found=1; break 2; }
      done
    done
  else
    log "  no Lmod on this node"
  fi
fi

# 4: conda-forge toolkit (needs internet; only from setup)
if [ $found = 0 ] && [ $INSTALL = 1 ]; then
  P=$PROJ/.cuda
  if [ ! -x "$P/bin/nvcc" ]; then
    log "  installing conda-forge cuda-nvcc 12.8 + gcc 13 into $P"
    mkdir -p "$PROJ/.cache/mamba"
    [ -x "$PROJ/.cache/mamba/bin/micromamba" ] || \
      curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "$PROJ/.cache/mamba" bin/micromamba >/dev/null
    MAMBA_ROOT_PREFIX=$PROJ/.cache/mamba "$PROJ/.cache/mamba/bin/micromamba" create -y -q -p "$P" -c conda-forge \
      "cuda-nvcc=12.8" "cuda-cudart-dev=12.8" "cuda-cccl=12.8" "cuda-version=12.8" "gxx=13" "gcc=13" >>"$REPORT" 2>&1 \
      || log "  micromamba install failed (see $REPORT)"
  fi
  if [ -x "$P/bin/nvcc" ]; then
    # tvm_ffi wants CUDA_HOME/include and CUDA_HOME/lib64; conda keeps them under targets/
    T=$P/targets/x86_64-linux
    if [ -d "$T/include" ] && [ ! -f "$P/include/cuda_runtime.h" ]; then
      mkdir -p "$P/include"; for f in "$T"/include/*; do ln -sfn "$f" "$P/include/$(basename "$f")"; done
    fi
    [ -e "$P/lib64" ] || ln -sfn "$([ -d "$T/lib" ] && echo "$T/lib" || echo "$P/lib")" "$P/lib64"
    c=$(ls "$P"/bin/g++ "$P"/bin/x86_64-conda-linux-gnu-g++ 2>/dev/null | head -1)
    [ -n "$c" ] && try "$P/bin/nvcc" "$c" "conda-forge $P" && found=1
  fi
fi

if [ $found = 0 ]; then
  log "NO working CUDA toolchain: SGLang servers cannot start on this cluster setup"
  rm -f "$ENV_OUT"
  exit 0
fi
log "toolchain: $(grep TOOLCHAIN_LABEL "$ENV_OUT")"
