# CARC runbook

One script submits every GPU job in order. The last job pushes the results to the private
data repo (`Soorya2201/forkcache-data`). Nothing workload-derived goes to this public repo.

```
fc_setup ── fc_probe ──┬── fc_prefill ──┐
                       ├── fc_replay ───┼── fc_policies ──┐
                       ├── fc_kernel    │                 │
                       ├── fc_compress  │                 ├── fc_publish  -> private data repo
                       └── fc_trace7b ──┴─────────────────┘
```

| Job | What it produces | Time |
|---|---|---|
| fc_setup | uv venv, SGLang, Qwen2.5-7B weights (skipped once done) | ~30 min, once |
| fc_probe | tries every SGLang configuration (below), the eviction plugin and a 1-session replay; table in `results/probe_<job>.txt` | ~30 min |
| fc_prefill | prefill curve R(L), 512–32K tokens: `results/prefill/<gpu>_qwen7b_curve.json` | ~20 min |
| fc_replay | V100 trace replayed on SGLang: radix off, radix on, radix on with a capped pool | ~3 h |
| fc_policies | ours inside SGLang, capped pool: LRU, skirental, distaware, fadistaware (fork-aware) | ~4-6 h |
| fc_sota | state-of-the-art baselines, same pool, in parallel: SGLang LFU, SLRU, Continuum-style TTL with and without its cost gate | ~4-6 h |
| fc_kernel | Triton shared-prefix kernel vs FlashInfer cascade | ~15 min |
| fc_compress | INT8/FP8 idle-KV check on 7B | ~30 min |
| fc_trace7b | 20 more 7B sessions of the agent app (for tighter CIs) | ~2 h |
| fc_publish | copies `results/` and job logs to `carc_runs/<time>/` in the data repo, pushes | 1 min |

GPU: SGLang needs an A100, A40, L40S or H100. Current SGLang/torch builds have no V100 kernels.

## One-time setup (login node)

1. Key that can write to the data repo only:
   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/forkcache_data -N "" -C carc-forkcache
   cat ~/.ssh/forkcache_data.pub      # add it as a deploy key with write access
   cat >> ~/.ssh/config <<'CFG'
   Host github-forkcache
     HostName github.com
     User git
     IdentityFile ~/.ssh/forkcache_data
     IdentitiesOnly yes
   CFG
   chmod 600 ~/.ssh/config
   ```
2. Code and data:
   ```bash
   mkdir -p /scratch1/$USER && cd /scratch1/$USER
   git clone https://github.com/Soorya2201/Fork-aware-KV-cache-manager-for-agent-swarms.git forkcache
   cd forkcache
   git clone git@github-forkcache:Soorya2201/forkcache-data.git private
   bash slurm/run_all.sh            # first run only writes slurm/carc.env; check it
   ```

## Every run

```bash
cd /scratch1/$USER/forkcache && git pull
bash slurm/run_all.sh                     # or SKIP="trace7b kernel" bash slurm/run_all.sh
squeue -u $USER                           # watch; logs in logs/
```

When `fc_publish` finishes, the results are in the data repo under `carc_runs/<time>/`.
If it failed (for example no internet on the CPU node), run `bash slurm/publish.sh` on the login node.

## Hypotheses checked on every run

`fc_publish` runs `analysis/hypotheses.py` before pushing; the verdict table is
`carc_runs/<time>/results/hypotheses.md` (PASS / FAIL / NO DATA, with the numbers). Pass rules
are fixed in the script before the data exists. Simulator predictions for the replay come from
`private/results/sim/per_call_carc_v100.jsonl` (same schedule as the replay).

| id | hypothesis | pass rule |
|---|---|---|
| I1 | some SGLang configuration serves 7B on the CARC GPU | probe: a flag set answers a request |
| I2 | the eviction plugin loads in a live server | probe: `[forkcache]` line for both policies |
| H1 | agents re-send most of their context | radix on: >= 25% of prompt tokens cached (sim: 37%) |
| H2 | memory pressure wipes out reuse under LRU | capped cached fraction <= half of uncapped (sim: 9% vs 37%) |
| H3 | the simulator predicts real SGLang | cached tokens within 15% on every compared run |
| H4 | reuse lowers latency | TTFT P50 radix < no radix |
| H5 | ski rental (tau 3.7 s << 56 s gaps) acts like LRU | cached fraction within 2 points |
| H6 | distaware pinning beats LRU under pressure | >= 5 points more cached (sim: 20% vs 9%); H6b: lower TTFT |
| H7 | prefill cost is superlinear on the A100 | L^2 term >= 10% of R(32K) |
| H8 | INT8 idle KV is lossless | 0 flips, agreement >= 0.9; H8b FP8 per-token breaks (>= 3 flips); H8c per-channel key scales fix it (<= 1 flip); H8d mean-centred or outlier-in-bf16 keys fix it (<= 1 flip) |
| H9 | reading a shared prefix once beats per-fork attention | faster at >= 8 forks; H9b within 1.5x of FlashInfer cascade |
| H10 | the next prompt forks off the old context | mean reused fraction 20-80% on the new 7B sessions |
| H11 | fork-aware distaware beats the best SOTA baseline (SGLang LRU/LFU/SLRU, Continuum-style TTL) | >= 5 points more cached than the best baseline (sim, replayed schedule: 30.4% vs 9.2%); H11b lower TTFT P50 than all; H11c lower TTFT P90 than all |
| H12 | the fork point is what wins | fadistaware >= distaware + 3 points (sim: 30.4% vs 20.2%) |

Check a pulled run locally: `python analysis/hypotheses.py --results private/carc_runs/<time>/results --private private`

## CUDA toolchain (slurm/toolchain.sh)

SGLang 0.5.10 compiles its rope, KV-store and scheduler kernels with `nvcc` and a C++20
`g++` the first time they run, whatever attention backend is chosen. Compute nodes have no
`nvcc` on PATH, Rocky 8's `g++` is 8.5, and the pip `nvidia-cuda-nvcc-cu12` wheel only has
`ptxas`. `fc_setup` therefore runs `slurm/toolchain.sh --install`, which tests (nvcc, g++)
pairs by building and running SGLang's own `clamp_position` kernel on the GPU:

1. `nvcc` already on PATH, or CUDA 12 toolkits on disk (spack trees, `/usr/local/cuda*`),
   with any g++ >= 10 on disk (`gcc-toolset`, spack gcc)
2. CARC Lmod modules: each `gcc/1x` then the `cuda/12.x` modules it exposes
   (force one with `CUDA_GCC_MODULE` / `CUDA_MODULE` in `carc.env`)
3. conda-forge CUDA 12.8 + gcc 13 installed with micromamba into `$PROJ/.cuda`

The first pair that works goes to `.venv/toolchain.env`, which every job sources; the search
log is `logs/toolchain_<job>.txt`. Delete `.venv/toolchain.env` to search again.

## Server fallbacks (slurm/lib.sh)

Every server start then tries these flag sets until one comes up:

1. default (FlashInfer)
2. `--attention-backend triton --sampling-backend pytorch`
3. the same with CUDA graphs off
4. `--attention-backend torch_native`, CUDA graphs off

The working set is saved in `logs/server_flags_ok.txt` and tried first by later jobs; each
result file records the flags it ran with. With no toolchain, servers are not started at all.

## If something fails

- `logs/fc_<job>_<id>.out` has the error; `logs/sglang_*` has the server log.
- "compute capability 7.0": you got a V100. Set `GPU=a100` (or a40 / l40s) in `slurm/carc.env`.
- "Could not find CUDA installation" / "NO CUDA toolchain": see `logs/toolchain_*.txt`.
- Triton "out of resource: shared memory": the kernel retries with smaller tiles; A40/L40S have ~99 KB per SM vs 164 KB on A100.
- Server OOM: lower `--context-length` in `prefill_curve.sbatch`, or use a larger GPU.
- fc_policies "SKIPPED skirental/distaware": the installed SGLang has no pluggable radix eviction;
  see `sglang_ext/README.md`. The LRU run still gives the baseline.
- A job pends for long: `squeue -u $USER --start`; try another GPU type in `slurm/carc.env`.
