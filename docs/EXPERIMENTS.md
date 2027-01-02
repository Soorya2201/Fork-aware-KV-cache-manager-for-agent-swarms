# Next CARC campaign: pre-registered hypotheses

Written 2026-12-25, **before** any of these jobs ran. Each experiment gives the hypothesis, the
prediction (what we expect, and why), the pass rule (fixed here, coded in the report scripts), and
what we learn either way. A prediction can be wrong; the rule does not move after the data
arrives. Results land in the private data repo; verdict tables are generated, not written by hand.

```bash
bash slurm/campaign.sh          # on a CARC login node; DRY=1 prints the plan without submitting
```

How the campaign is staged:

| stage | jobs | why |
|---|---|---|
| 0 | `fc_setup`, then the **baselines** (stock SGLang: `lru` capped, `radix`, `noradix`), one replay per job, plus the prefill curve; E2, E3 and E6 in parallel | measure the reference first; everything else is a comparison against it |
| gate | `fc_gate` (CPU, minutes) | stage 1 starts only if every baseline replay is complete and was alone on its server; otherwise it is cancelled and no GPU hours are spent |
| 1 | every policy x 3 repeats, one replay per job, all on A40 | repeats give 95% intervals; one replay per job makes server sharing impossible |
| report | `fc_publish` | `analysis/campaign_report.py`, `analysis/forkquant_report.py`, `analysis/roofline.py --measured`, `analysis/profile_report.py`, `analysis/hypotheses.py`; pushes to the private repo |

## E0. Validity checks (apply to every replay)

The run of 2026-12-13 was invalid because replays shared servers. Two checks now decide whether a
replay counts at all (`analysis/campaign_report.py`):

- **V1 complete**: every call of the trace answered.
- **V2 alone**: SGLang's own counters (`sglang:num_requests_total`, `sglang:prompt_tokens_total`)
  moved by exactly what this replay sent (within 1%). Checked against the broken run: its servers
  counted 2,380-2,439 requests for a 1,190-call replay, so V2 would have rejected all of them.

## E1. Eviction policies on real SGLang (Qwen2.5-7B, A40, KV pool capped at 20,000 tokens)

Inputs: the V100 trace (1,190 calls, 2 sessions x 13 agents) and its seed-0 schedule. The repeats
use the same schedule, so the intervals measure run-to-run server noise, not workload variation.
"A beats B" requires the 95% Welch interval of the difference to exclude 0 and the margin to hold.

| id | hypothesis (pass rule) | prediction | reasoning |
|---|---|---|---|
| H1 | radix cache, uncapped pool: >= 25% of prompt tokens from cache | PASS, 35-40% | simulator 37%; the broken run measured 36.7% |
| H2 | capped LRU <= half of uncapped radix | PASS, LRU 17-22% | broken run 18.4% (the replay that ran first, least affected) |
| H4 | radix lowers median TTFT vs no-radix | PASS | reuse skips prefill |
| H5 | ski rental within 2 points of LRU | PASS | its break-even (3.7 s) is far below the ~56 s idle gaps |
| H6 | distaware beats LRU by >= 5 points | PASS, distaware 30-36% | clean fork-aware run gave 33.9%; distaware should be close |
| H6b | distaware lowers median TTFT vs LRU | uncertain | cache hits rose without a TTFT change in the clean SOTA runs |
| H11 | our best policy beats the best SOTA baseline (LRU, LFU, SLRU, Continuum, TTL) by >= 5 points | **FAIL** | clean run: fadistaware 33.9% vs LFU 34.5% |
| H11b | ... and lowers median TTFT | FAIL | same |
| H12 | fadistaware >= distaware + 3 points | FAIL | simulator predicted +10, but its capped-pool ranking disagreed with SGLang |
| H13 | clean distaware does not beat the simulator's oracle (36.8% + 2) | PASS | the 44.2% came from two replays sharing a server (first calls 83.6% cached vs 44.6% clean) |
| H14 | repeats agree: 95% CI half-width <= 1 point for every policy | PASS | same schedule, same server build |

What we learn: H13 passing confirms the contamination explanation and retires the 2.4x claim for
good; the README headline becomes the measured distaware-vs-LRU gain with its interval. If H11
fails again with intervals, the honest claim is "matches the best SOTA policy without its tuning",
and the research question moves to *why* LFU is as good as a return-time model on this workload
(E4 tests whether that survives a workload with tool calls).

## E2. Low-bit shared-prefix attention (`slurm/forkquant.sbatch`)

Methods: FlashInfer batch decode (fork-unaware), FlashInfer `MultiLevelCascadeAttentionWrapper`
in FP16 and FP8 (the SOTA), and our Triton kernel with the prefix in FP16, INT8, INT4. Seven shapes
(groups x forks x prefix x suffix), Qwen2.5-7B heads. Then inside SGLang: stock Triton backend
(run twice: the second run is the noise floor) vs `forkquant` at 16, 8 and 4 bits, on 4 shared
~6K-token contexts x 16 forks, greedy.

Predictions come from the roofline model, written before the run (`analysis/roofline.py`;
predictions in `docs/roofline_predictions.json`). On the A40 the model gives, against FlashInfer
cascade FP16: INT8 0.76-1.19x on six shapes and 1.75x on the many-groups shape (16 x 4); INT4
0.90-1.40x and 2.8x. Against FlashInfer's FP8 path, INT4 is predicted to lose except at 16 x 4.
The ranges span "every re-read of the prefix goes to HBM" to "re-reads hit L2" (the kernel orders
its grid so re-reads of a chunk run back to back).

| id | hypothesis (pass rule) | prediction |
|---|---|---|
| Q1 | prefix bytes: INT8 <= 0.53x FP16, INT4 <= 0.30x | PASS (layout: 0.523x, 0.297x) |
| Q2 | INT8 at least as fast as FlashInfer cascade FP16 on >= 4 of 7 shapes | uncertain (model: 2 of 7 if re-reads go to HBM, 5 of 7 if they hit L2) |
| Q3 | INT4 beats FlashInfer cascade FP8 on >= 1 shape | PASS, only at 16 groups x 4 forks |
| Q4 | INT4 faster than INT8 on >= 5 of 7 shapes | PASS (compute-bound only at 64 forks x 32K) |
| Q5 | error vs FP32 on synthetic KV with outlier key channels: INT8 <= 1e-2, INT4 <= 0.15 | PASS (CPU: 7e-3, 0.11) |
| Q6 | INT8 keeps answers: identical-output rate >= noise floor - 5 points, accuracy within 1 point | PASS |
| Q6b | the same for our kernel on the FP16 prefix (isolates kernel numerics from quantization) | PASS |
| Q7 | INT4 changes answers: identical-output rate < noise floor - 5 points | PASS |
| Q8 | the kernel is actually used: >= 90% of decode requests went through a fork group | PASS |
| Q9 | the roofline model is within 2x of every measured time (geometric mean) | PASS |

What we learn: if Q2 fails but Q8 passes, the kernel works but HBM bytes are not the bottleneck
at these sizes; the measured-vs-model table (Q9) then says whether launch overhead, re-reads or
dequantization cost is responsible, which decides the next kernel change. Memory: inside SGLang
the prototype adds the low-bit copy next to SGLang's FP16 prefix, so the saving is only claimed
at kernel level until the radix cache can free the FP16 slots.

## E3. More 7B agent sessions (`slurm/trace_7b.sbatch`)

20 sessions x 6 rounds of the negotiation app on SGLang, logged with `trace/logger.py`. Purpose:
tighter intervals for the trace statistics (idle gaps, fork depth) and a second trace for E1.
H10 (the next prompt reuses 20-80% of the old context) is checked on it by `analysis/hypotheses.py`.
The trace stays in the private repo; releasing it waits for the Zage PI.

## E4. A second workload with tool calls (not ready)

Planned: tau-bench agents (retail / airline) logged with `trace/logger.py`, replayed with the same
policies. Needs a traced tau-bench runner; it will get its own hypotheses here before it runs.

## E5. Hardware bridge (model only, no hardware)

`analysis/roofline.py --sram 32,64,128` estimates DRAM traffic per decode step when an on-chip
SRAM holds the low-bit shared prefix: for 32 forks x 16K tokens, 67 MB (INT8, GPU-like tiling) vs
16.8 MB with on-chip reuse. It is a traffic model to discuss accelerator design, not a design.

## E6. What the GPU itself reports (`slurm/profile_kernels.sbatch`, `slurm/profile_serving.sbatch`)

Every job now records GPU telemetry (`slurm/gpumon.sh`, sourced by `slurm/lib.sh`): utilization,
memory, power, clocks, temperature and throttle reasons every second, plus DCGM counters (SM
active, occupancy, tensor pipe, DRAM active, PCIe) where `dcgmi` works. Replays and serving runs
mark their start and end, so energy is integrated over exactly that window. On top of that:

- **Kernel profile, once per GPU type** (A40, A100, L40S, and H100 / H200 if the partition lists
  them; V100 and P100 cannot run SGLang's Triton kernels). The E2 benchmark on that GPU,
  torch.profiler time per kernel for every method x shape, Nsight Compute counters (DRAM bytes,
  L2 hit rate, DRAM and SM throughput, occupancy, registers, waves), and an Nsight Systems timeline
  of one shape. ncu flushes caches before each kernel and leaves clocks unlocked, so its times
  compare with the benchmark's. If the cluster blocks counter access (`ERR_NVGPUCTRPERM`), the job
  records that and P1-P3 read NO DATA. The torch.profiler and telemetry parts do not need it.
- **Serving profile** (SGLang, Qwen2.5-7B): decode tok/s for 4 groups x {4, 16, 32} forks and a
  torch.profiler trace of 20 decode steps at 16 forks, for six backends. FlashInfer with CUDA graphs
  is the production default. FlashInfer, Triton and forkquant at 16 / 8 / 4 bits all run without
  graphs.

| id | hypothesis (pass rule) | prediction | reasoning |
|---|---|---|---|
| P1 | our kernels' measured DRAM bytes lie within [0.85 x perfect-L2 bound, 1.15 x no-L2 bound] on every shape | PASS | the byte model counts every tensor the kernels touch |
| P2 | INT8 prefix re-reads mostly hit L2 (position <= 0.5 between the bounds) on at least half of the shapes where the bounds differ | A100 PASS, A40 uncertain | consecutive query blocks read the same chunk; A100's L2 is 40 MB vs 6 MB on the A40 |
| P3 | INT8 reaches >= 50% of peak DRAM throughput on >= 4 shapes the model calls memory-bound | uncertain | small shapes are launch-bound (3 kernels, ~5 us each) |
| P4 | stock Triton decode at 16 forks: attention >= 30% of decode-step GPU time | PASS, ~50-60% | 64 requests x ~6.3K tokens x 57 KB/token = 23 GB of KV per step vs 15 GB of weights; the 6 MB L2 cannot dedupe a 350 MB shared prefix |
| P5 | forkquant INT8 decode tok/s >= 1.2x stock Triton at 16 and 32 forks | PASS, 1.3-2.2x | KV per step drops to ~0.8 GB; the upper end is cut by the per-group Python loop and host syncs |
| P6 | (descriptive, no pass rule) GPU energy per replay for each E1 policy and per output token for each backend | | power x time from the telemetry; reported, not tested |

What we learn: P1/P2 tell us whether the roofline's byte accounting is right and which L2 bound
applies on each GPU, which fixes the model before it is used for the hardware bridge (E5). If P4
passes and P5 fails, attention is the bottleneck but our backend's overhead eats the gain: the
serving trace's launches per step and GPU busy fraction show whether CUDA graphs are the next fix.

## E7. Pool-size sweep, V100 trace (`slurm/campaign_followup.sh`, `ONLY=e7`)

Registered 2026-12-30, before any E7 job ran. E1 measured one pool (20,000 tokens, 1.07 GB). E7 asks
whether the E1 ranking holds when memory is scarcer (10,000 tokens, 0.53 GB) and when pressure is
nearly gone (40,000 tokens, 2.14 GB). Setup is exactly E1's: A40, Qwen2.5-7B, SGLang 0.5.10.post1,
one replay per job, V0-V2, 3 repeats, the same a40 prefill curve and schedule. Policies: lru, lfu,
ttl, distaware, fadistaware (30 jobs, about 36 A40-hours). Results: `results/followup/e7_v100_<pool>/`,
report `analysis/followup_report.py`.

Simulator predictions (budget mode, concurrency 2, 10 seeds; private repo `results/sim_followup/`):

| pool | lru | ttl | distaware | fadistaware | Belady oracle |
|---|---:|---:|---:|---:|---:|
| 10,000 tokens | 3.6% | 3.7% | 8.7% | 16.9% | 26.5% |
| 20,000 (E1, real in brackets) | 7.1 (7.9) | 7.2 (20.7) | 21.1 (21.6) | 30.6 (33.4) | 36.9 |
| 40,000 tokens | 33.2% | 33.3% | 35.7% | 36.6% | 37.1% |

| id | hypothesis (pass rule) | prediction | reasoning |
|---|---|---|---|
| H15 | simulator within 3 points of real for lru, distaware, fadistaware at 10K and at 40K | PASS | it was within 2.8 points for these at 20K |
| H16 | 10K: fadistaware beats LRU by >= 5 points (CI excludes 0) | PASS | LRU evicts the agent that speaks next; the gap grows as memory shrinks |
| H17 | 10K: fadistaware beats LFU by >= 5 points (CI excludes 0) | FAIL | LFU tied us at 20K (H11). We test whether scarcer memory separates them; we expect it does not |
| H18 | 40K: every policy within 4 points of uncapped radix (36.7%) | PASS | at 2.1 GB the pool holds almost every live context (peak keep-all KV is 1.67 GB) |
| H23 | 10K: fadistaware lowers median TTFT vs LRU (CI excludes 0) | PASS | more cached prefix, less prefill |

## E8. Second workload: the fresh 7B trace (`slurm/campaign_followup.sh`, `ONLY=e8`)

Registered 2026-12-30. E1 used one trace (2 sessions x 46 rounds). E8 replays the 7B trace from E3
(`zage_trace_7b_a100_16507259`, 1,560 calls, 20 sessions x 6 rounds, 13 agents, same-agent idle gap
median 23.5 s) on the same A40 setup. Its schedule comes from forkcache-sim `--schedule-out`
(concurrency 2), stored in the private repo as `results/schedule_7b_a100_16507259.json`. Pools 10,000
and 20,000 tokens plus uncapped radix; 33 jobs, about 17 A40-hours. TTL for `ttl` = 1.25 x mean gap
= 29.2 s (fitted by `analysis/fit_thresholds.py` from the trace, as in E1).

Simulator predictions: 10K: lru 8.9%, ttl 8.8%, distaware 13.4%, fadistaware 24.3%, oracle 31.6%.
20K: lru 17.5%, ttl 17.7%, distaware 28.5%, fadistaware 45.1%, oracle 47.2%. Unbounded cache 47.5%
(the trace characterization, `analysis/agentfork_characterize.py`, gives the same 47.5%).

| id | hypothesis (pass rule) | prediction | reasoning |
|---|---|---|---|
| H19 | 20K: fadistaware beats LRU by >= 20 points (CI excludes 0) | PASS | simulator: +27.6 points |
| H20 | fadistaware beats LFU by >= 5 points at 10K or at 20K (CI excludes 0) | FAIL | the replication of H11 on a second workload; LFU was as good as ours on E1 |
| H21 | 20K: real TTL exceeds the simulator's TTL by > 5 points | PASS | E1's TTL gap (+13.5) was unexplained; if it is systematic it comes from SGLang's node-level TTL, not the trace |
| H22 | uncapped radix within 2 points of the simulator's unbounded cache (47.5%) | PASS | E1: 36.7 real vs 36.9 oracle at 40 GB |

What we learn: H15/H18 decide whether the simulator can stand in for GPU runs at other pool sizes,
which the paper's pool-size figure needs. H17 and H20 decide the paper's claim about LFU: if both
fail, the honest statement is "fork-aware retention matches the best built-in policy and explains
why it works", not "beats SOTA".

## E7/E8 results (run 2026-12-30/31, jobs 17242013-17242076; added after the runs)

63 of 63 replays valid (V1, V2). Verdicts scored by `analysis/followup_report.py`; 3 of 9 came out
as predicted.

| ID | Predicted | Verdict | Evidence |
|---|---|---|---|
| H15 | PASS | FAIL | fork-aware at 10K: sim 16.9% vs GPU 13.0% (others within 1.7) |
| H16 | PASS | PASS | fork-aware - LRU at 10K = +8.9 [+7.7, +10.1] |
| H17 | FAIL | PASS | fork-aware - LFU at 10K = +6.2 [+5.2, +7.2] |
| H18 | PASS | FAIL | LRU at 40K = 31.5% vs ceiling 36.7% |
| H19 | PASS | FAIL | fork-aware - LRU, 7B trace 20K = +4.9 [+4.1, +5.8] |
| H20 | FAIL | FAIL | 10K: +0.1 [-1.1, +1.4]; 20K: -9.5 [-10.2, -8.9] |
| H21 | PASS | PASS | TTL 7B 20K: GPU 27.4% vs sim 17.7% |
| H22 | PASS | PASS | uncapped radix 7B: 47.4% vs sim 47.5% |
| H23 | PASS | FAIL | TTFT p50 fork-aware - LRU at 10K = -4 ms [-9, +1] |

Deviation noted after the run: E8 at 10K is overloaded (TTFT p50 2.7-2.9 s; server queue non-empty
64% of the time, KV pool at 100%, requests pre-empted), so its H20 component measures admission under
pool exhaustion rather than eviction policy. The 20K component decides H20 either way.

## Phase 2. AgentFork-Trace (CPU, `slurm/agentfork_trace.sbatch`)

See `docs/AGENTFORK_TRACE.md`. The characterization is descriptive (no pass rules). Release copies
are written only to the private repo, and nothing is published before the PI approves.
