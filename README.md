# Fork-Aware KV-Cache Management for Multi-Agent LLM Serving

**Soorya Narayanan V** · University of Southern California

[Technical report (work in progress)](paper/ForkKV_WIP_Report.pdf) ·
[Pre-registered experiments](docs/EXPERIMENTS.md) · [Reproduce on SLURM](docs/CARC_RUNBOOK.md) ·
[Citation](#citation)

## Overview

In multi-agent LLM applications, agents take turns. In our workload, the agent that has been idle
longest is usually the next to speak. That is the worst case for the least-recently-used (LRU)
eviction that serving engines use: under memory pressure, LRU throws away exactly the KV cache that
is about to be reused. Each agent's next prompt also *forks* off its old context, reusing a prefix
of it and not the rest. This project asks how a serving engine should treat an idle agent's KV
cache (keep it, compress it, or evict it) and builds and measures the answers inside SGLang on real
GPUs.

**Main result.** On SGLang serving Qwen2.5-7B on an NVIDIA A40, we replayed a recorded 13-agent
workload (1,190 calls, 2.56M prompt tokens) with the KV pool capped at 20K tokens. Keeping only the
prefix of each idle agent's context that its next call will reuse served **33.4% ± 0.8% of prompt
tokens from cache, against 7.9% for SGLang's default LRU (4.2x)**. It also cut median
time-to-first-token from 317 ms to 251 ms. With an uncapped pool, 36.7% is reachable. **It does not
beat SGLang's LFU policy** (34.5% ± 0.1%). This comparison was pre-registered as our main
hypothesis, and it failed. A pre-registered follow-up (63 more replays) found that it **does beat LFU
when memory is tighter**: 13.0% vs 6.9% at a 10K-token pool, +6.2 points [+5.2, +7.2]. **On a
second workload, LFU beats it** by 9.5 points (42.5% vs 33.0% at 20K tokens).

![Simulator and GPU results](docs/figures/headline.png)

*(a) Event-driven simulator, 20 replay seeds. (b) The same policies inside SGLang. Each bar is the
mean of 3 independent replays, each on its own server and GPU, with 95% t-intervals. The dashed
line is the uncapped-pool ceiling.*

### Findings

1. **Turn-based agents defeat recency-based eviction.** Under a 20K-token pool, LRU, SLRU, ski
   rental and a Continuum-style TTL all retain only 7.9-8.2% of prompt tokens. That is less than
   a quarter of what the uncapped cache reaches (36.7%).
2. **Fork-aware retention recovers most of the gap, and frequency-based eviction already does
   too.** Our fork-aware policy reaches 33.4% and LFU reaches 34.5%. Both come within 3.3 points of
   the uncapped ceiling and match it on median TTFT (249-251 ms vs 250 ms).
3. **Which of the two wins depends on memory and workload.** At a 10K-token pool, fork-aware
   retention beats LFU by 6.2 points (13.0% vs 6.9%). On a second trace of the same application
   (20 short sessions instead of 2 long ones), LFU beats it by 9.5 points at 20K tokens. At 40K
   tokens all predictive and frequency-based policies sit within 1.3 points of the ceiling.
4. **The simulator predicts the real server on the first workload, not the second.** On the
   original trace, for the policies both implement, the simulator lands within 2.8 points of the
   GPU mean at 20K tokens and within 3.9 points at 10K and 40K. Plain TTL pinning is an exception
   on both traces. On the second trace at 20K tokens it misses by 10-12 points in both directions
   (LRU 17.5% predicted vs 28.1% measured; fork-aware 45.1% vs 33.0%), although it predicts the
   uncapped ceiling exactly (47.5% vs 47.4%).
5. **Low-bit shared-prefix attention saves memory but not time on A100 or A40.** Our Triton kernel
   reads the shared prefix once per fork group in INT8 or INT4. That cuts prefix bytes to
   0.52x/0.30x of FP16 and keeps answers within the run-to-run noise floor at INT8. It is still
   slower than FlashInfer's cascade kernel overall: a geometric mean of 0.53x on A100, 0.73x on
   A40 and 0.95x on L40S. INT8 matches or beats it on 3 of 7 shapes on the L40S, INT4 on 2. On the
   A100 the prefix kernel takes 79% of INT8 kernel time at 32 forks while reading fewer bytes, so
   dequantization, not memory traffic, sets the speed.
6. **In end-to-end serving, launch overhead dominates.** Our prototype attention backend issues
   1,304 kernel launches per decode step against 340 for stock Triton. The GPU sits idle 64% of
   the step at INT8, and decode throughput is 0.52-0.68x of stock Triton at 16-32 forks.

## Results

All GPU results come from two pre-registered campaigns on USC CARC: the main campaign (E1-E6),
completed 2026-12-27, and a follow-up (E7/E8), completed 2026-12-31.
Software: SGLang 0.5.10.post1, PyTorch 2.9.1, Triton 3.5.1, FlashInfer 0.6.7.post3. The model is
Qwen2.5-7B-Instruct in bf16 unless noted. The pass/fail rule for every hypothesis was committed to
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) before the jobs were submitted.

### E1. Eviction policies under memory pressure

The workload is a recorded 13-agent trace (1,190 calls, 2.56M prompt tokens) replayed on its
original schedule. The KV pool is capped at 20,000 tokens (about 1.07 GB) on an NVIDIA A40. Each
replay runs alone on its own SGLang server. A replay counts only if every call was answered (V1)
and the server's own request and prompt-token counters match what the replay sent (V2). All 30 of
30 replays passed. The table gives the mean ± 95% CI half-width over 3 replays. The simulator
column uses the same pool and 10 seeds.

| Policy | Prompt tokens from cache | Simulator | TTFT p50 | TTFT p90 |
|---|---:|---:|---:|---:|
| No prefix cache | 0.0% | | 338 ± 4 ms | 438 ± 6 ms |
| SGLang radix cache, uncapped pool (reference ceiling) | 36.7% ± 0.0 | 36.9% (Belady) | 250 ± 4 ms | 324 ± 5 ms |
| SGLang LRU (default) | 7.9% ± 0.0 | 7.1% | 317 ± 2 ms | 412 ± 3 ms |
| SGLang SLRU | 8.2% ± 0.2 | | 314 ± 8 ms | 409 ± 13 ms |
| Ski rental, break-even threshold | 8.0% ± 0.1 | 7.1% | 315 ± 8 ms | 411 ± 11 ms |
| Continuum-style TTL with cost gate (our reimplementation) | 7.9% ± 0.0 | 7.1% | 313 ± 4 ms | 408 ± 5 ms |
| TTL pinning, 69 s, no cost gate | 20.7% ± 0.1 | 7.2% | 287 ± 6 ms | 410 ± 7 ms |
| SGLang LFU | **34.5% ± 0.1** | | **249 ± 6 ms** | **343 ± 8 ms** |
| Ours: distribution-aware pinning | 21.6% ± 0.9 | 21.1% | 284 ± 5 ms | 405 ± 8 ms |
| Ours: fork-aware (keep only the prefix the next call reuses) | 33.4% ± 0.8 | 30.6% | 251 ± 4 ms | 345 ± 6 ms |

Pre-registered hypotheses (9 pass, 2 fail):

| ID | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| H1 | Uncapped radix cache serves ≥ 25% of prompt tokens | PASS | 36.7% |
| H2 | Capped LRU ≤ half of uncapped radix | PASS | 7.9% vs 36.7% |
| H4 | Radix cache lowers median TTFT vs no cache | PASS | −87 ms [−91, −84] |
| H5 | Ski rental within 2 points of LRU | PASS | 8.0% vs 7.9% |
| H6 | Distribution-aware beats LRU by ≥ 5 points | PASS | +13.7 [+12.8, +14.5] |
| H6b | ... and lowers median TTFT | PASS | −33 ms [−37, −29] |
| H11 | Our best policy beats the best baseline by ≥ 5 points | **FAIL** | fork-aware vs LFU: −1.0 [−1.8, −0.3] |
| H11b | ... and lowers median TTFT | **FAIL** | −2 ms [−6, +3], not significant |
| H12 | Fork-aware ≥ distribution-aware + 3 points | PASS | +11.9 [+11.1, +12.6] |
| H13 | Distribution-aware does not exceed the simulator's oracle | PASS | 21.6% vs 36.8% |
| H14 | Repeats agree: CI half-width ≤ 1 point for every policy | PASS | max 0.87 points |

TTL pinning is the one policy where simulator and GPU disagree (7.2% vs 20.7%), and we have not
yet explained the gap. Both use one TTL for all contexts (1.25x the mean idle gap), because
SGLang's radix tree carries no agent ids. All replays use the prefill curve measured on the same
A40 in this campaign.

### E7/E8. Other pool sizes and a second workload

Same job as E1 (one replay per job, A40, Qwen2.5-7B, 3 repeats), run 2026-12-30/31. All 63 of 63
replays passed V1 and V2. E7 replays the E1 trace with the pool at 10K and 40K tokens. E8 replays a
second trace of the same application, recorded separately: 20 sessions of 6 rounds (1,560 calls,
2.90M prompt tokens) instead of 2 sessions of 46 rounds. The simulator's predictions were committed
before any job ran. Simulator column is blank for LFU, which the simulator does not implement.

| Policy | E7, 10K pool | sim | E7, 40K pool | sim | E8, 20K pool | sim |
|---|---:|---:|---:|---:|---:|---:|
| SGLang LRU | 4.2% ± 0.1 | 3.6% | 31.5% ± 0.1 | 33.2% | 28.1% ± 0.2 | 17.5% |
| TTL pinning, no cost gate | 8.1% ± 0.4 | 3.7% | 34.5% ± 0.9 | 33.3% | 27.4% ± 0.5 | 17.7% |
| SGLang LFU | 6.9% ± 0.6 | | 36.4% ± 0.0 | | **42.5% ± 0.4** | |
| Ours: distribution-aware | 8.3% ± 0.4 | 8.7% | 35.4% ± 0.6 | 35.7% | 29.7% ± 0.5 | 28.5% |
| Ours: fork-aware | **13.0% ± 1.2** | 16.9% | **36.6% ± 0.0** | 36.6% | 33.0% ± 0.8 | 45.1% |
| Uncapped radix (ceiling) | 36.7% (E1) | | 36.7% (E1) | | 47.4% ± 0.0 | 47.5% |

Pre-registered hypotheses (3 of 9 as predicted; 4 pass, 5 fail):

| ID | Hypothesis | Predicted | Verdict | Evidence |
|---|---|---|---|---|
| H15 | E7: simulator within 3 points of GPU for LRU, distribution-aware, fork-aware | PASS | **FAIL** | fork-aware at 10K over-predicted by 3.9 |
| H16 | E7 10K: fork-aware beats LRU by ≥ 5 points | PASS | PASS | +8.9 [+7.7, +10.1] |
| H17 | E7 10K: fork-aware beats LFU by ≥ 5 points | FAIL | **PASS** | +6.2 [+5.2, +7.2] |
| H18 | E7 40K: every policy within 4 points of the ceiling | PASS | **FAIL** | LRU 31.5% vs 36.7% |
| H19 | E8 20K: fork-aware beats LRU by ≥ 20 points | PASS | **FAIL** | +4.9 [+4.1, +5.8] |
| H20 | E8: fork-aware beats LFU by ≥ 5 points at 10K or 20K | FAIL | FAIL | 20K: −9.5 [−10.2, −8.9] |
| H21 | E8 20K: GPU TTL exceeds the simulator's by > 5 points | PASS | PASS | 27.4% vs 17.7% |
| H22 | E8: uncapped radix within 2 points of the simulator's unbounded cache | PASS | PASS | 47.4% vs 47.5% |
| H23 | E7 10K: fork-aware lowers median TTFT vs LRU | PASS | **FAIL** | −4 ms [−9, +1] |

Median TTFT follows the cache only where it separates the policies: at E8 20K, LFU's 228 ms vs
247 ms for fork-aware. At E7 10K every policy is at 314-320 ms, because 13% cached still leaves
most of each prompt to prefill.

**E8 at 10K tokens is overloaded and we do not use it to rank policies.** Median TTFT there is
2.7-2.9 s against about 0.25 s everywhere else. The server logs show requests waiting in the queue
64% of the time, the KV pool reaching 100% and requests being pre-empted, which never happens in the
other conditions. All five policies land within 2.1 points of each other (14.6-16.7%).

Why LFU wins on the second trace is not yet tested. One candidate: 9.0 of its 47.5 points of reuse
cross sessions (round-1 prompts repeat across its 20 sessions, against 2 sessions in the first
trace). Blocks shared by every session are the most frequently hit, which favours LFU, while our
policies predict each agent's own return.

### E2. Low-bit shared-prefix decode attention

When `F` agents fork from a `P`-token prefix, decode attention can read the prefix once per fork
group and merge each fork's private `S`-token suffix by log-sum-exp (cascade attention). We
implement this in Triton with the prefix stored in FP16, INT8 or INT4. Keys use per-channel scales
in the style of KIVI; values use per-token groups. The attention shape is Qwen2.5-7B's: 28 query
heads, 4 KV heads, head dim 128. We swept 7 shapes, from 1x4 forks at P = 4K to 1x64 forks at
P = 32K. Timings are kernel-only, with L2 flushed between calls.

Geometric-mean speedup over FlashInfer's cascade kernel in FP16 (higher is better). Brackets count
the shapes where a method is at least as fast:

| GPU | FlashInfer decode FP16 | FlashInfer cascade FP8 | Ours FP16 | Ours INT8 | Ours INT4 |
|---|---:|---:|---:|---:|---:|
| A100 80GB PCIe | 0.60x [2/7] | 0.74x [0/7] | 0.80x [2/7] | 0.53x [0/7] | 0.38x [0/7] |
| A40 | 0.60x [1/7] | 0.96x [3/7] | 0.91x [3/7] | 0.73x [1/7] | 0.55x [0/7] |
| L40S | 0.84x [4/7] | 1.15x [6/7] | 0.91x [3/7] | 0.95x [3/7] | 0.86x [2/7] |

At 16 fork groups of 4 forks over an 8K prefix on the L40S, our INT4 kernel is the fastest method
measured: 0.254 ms, against 0.355 ms for FlashInfer FP8 and 0.513 ms for FlashInfer FP16.

Answer quality was checked inside SGLang on an A100: 64 prompts, each asked for a short and a
long answer, with greedy decoding. 97% of decode requests went through a fork group. Two
identical runs of the stock backend set the noise floor at 97.7% identical outputs. The last
column averages both answer styles; on long answers alone, INT8 gives 93.8% and INT4 85.9%,
against a floor of 95.3%.

| Prefix format | Accuracy | Outputs identical to stock backend |
|---|---:|---:|
| Stock Triton backend | 96.9% | 97.7% (noise floor) |
| Ours, FP16 | 96.9% | 97.7% |
| Ours, INT8 | 96.9% | 96.9% |
| Ours, INT4 | 96.9% | 93.0% |

Pre-registered hypotheses (5 pass, 5 fail): prefix bytes INT8 ≤ 0.53x and INT4 ≤ 0.30x of FP16
(Q1, PASS: 0.523/0.297). INT8 at least as fast as FlashInfer cascade FP16 on 4 of 7 shapes (Q2,
FAIL on A100: 0/7). INT4 beats FlashInfer FP8 on at least one shape (Q3, FAIL on A100). INT4
faster than INT8 (Q4, FAIL). Kernel error bounds (Q5, PASS). INT8 and FP16 keep answers (Q6 and
Q6b, PASS). INT4 changes answers beyond the noise floor (Q7, FAIL: 93.0% vs a 92.7% threshold).
Kernel actually used (Q8, PASS). A roofline model within 2x of measured times (Q9: PASS on A40 at
1.86x and L40S at 1.75x, FAIL on A100 at 2.31x).

### E6. Where the time goes (profiling)

Kernel level (A100, torch.profiler, 1 fork group x 32 forks, 16K prefix):

| Method | GPU time | Prefix kernel | Launches |
|---|---:|---:|---:|
| FlashInfer cascade FP16 | 116.5 µs | | 6 |
| Ours FP16 | 180.6 µs | 64% | 3 |
| Ours INT8 | 313.7 µs | 79% | 3 |
| Ours INT4 | 476.8 µs | 86% | 3 |

The prefix kernel reads 2-3.4x fewer bytes and still takes 2.1-3.5x longer. Dequantization, not
DRAM traffic, is the bottleneck in the current kernel.

End-to-end decode (A100, SGLang, 4 fork groups x F forks, ~6K shared tokens each, output tokens/s):

| Attention backend | F = 4 | F = 16 | F = 32 | Launches / step | GPU busy | Energy / output token |
|---|---:|---:|---:|---:|---:|---:|
| FlashInfer | 632 | **1,507** | 1,903 | 346 | 82% | **0.36 J** |
| FlashInfer + CUDA graphs | 672 | 1,266 | **1,928** | 370 | 73% | 0.36 J |
| Triton (stock) | **700** | 1,423 | 1,743 | 340 | 97% | 0.43 J |
| Ours, FP16 prefix | 223 | 820 | 1,429 | 1,304 | 25% | 0.51 J |
| Ours, INT8 prefix | 223 | 740 | 1,185 | 1,304 | 36% | 0.53 J |
| Ours, INT4 prefix | 205 | 675 | 995 | 1,304 | 47% | 0.54 J |

Attention is 49% of the stock decode step (P4, PASS), so a faster shared-prefix path has room to
matter. Our backend loses because it launches one kernel triple per fork group from a Python loop
(P5, FAIL: 0.52x at F = 16, 0.68x at F = 32). Two changes follow directly from the profile: one
launch for all fork groups, and dequantizing each prefix tile once rather than once per query
block. Nsight Compute hardware counters are disabled on the cluster, so the pre-registered DRAM
byte checks (P1-P3) have no data.

### Supporting measurements

| Measurement | Result | Where |
|---|---|---|
| Prefill cost on A40, Qwen2.5-7B, 10 repetitions | R(L) = 0.043 + 1.18e-4 L + 2.13e-9 L² seconds; the quadratic term is 37% of R at 32K tokens | A40 |
| Fresh 7B agent trace (20 sessions x 6 rounds, 13 agents) | 1,560 calls, 2.90M prompt tokens; a call reuses a mean 44.7% of its parent's context; median same-agent idle gap 23.5 s | A100 |
| Idle-KV compression, INT8 one scale per token | 0 answer flips in 12 tasks, token agreement 0.76 | A40 |
| FP8 one scale per token / per-channel key scales | 6 / 9 answer flips | A40 |
| FP8 with mean-centred keys | 0 answer flips, agreement 0.70 | A40 |
| Energy per E1 replay (all 30 replays) | 1.02-1.09 MJ, 397-427 J per 1K prompt tokens; the GPU is 99-100% busy during every replay, so energy follows wall time and the policies do not separate | A40 |

Qwen2.5's keys carry a large per-channel offset. Plain FP8 breaks answers; FP8 is usable once the
offset is removed.

### Compute used

All GPU work ran on USC CARC (Discovery cluster), one GPU per job. Totals count every job that
started, including failed and cancelled ones. They come from the cluster's SLURM accounting
(`sacct`, pulled 2027-01-01 by `slurm/gpu_hours.sh`, which runs `analysis/gpu_hours.py`).

| Experiment | Jobs | GPU-hours |
|---|---:|---:|
| E7/E8 follow-up (pool sizes, second workload) | 63 | 55.6 |
| E1 eviction campaign (10 policies x 3 repeats, one replay per job) | 30 | 36.0 |
| Earlier replays, before the one-replay-per-job design (superseded, see [protocol](#experimental-protocol)) | 11 | 16.7 |
| E3 7B agent traces | 5 | 2.3 |
| Prefill curve and server probes | 7 | 1.0 |
| E2 low-bit shared-prefix attention (kernels, benchmark, answers) | 7 | 0.6 |
| E6 profiling (A100, A40, L40S, serving) | 4 | 0.3 |
| Environment setup jobs that were given a GPU | 6 | 0.2 |
| **Total** | **133** | **112.6** |

By GPU: 109.4 A40-hours, 2.9 A100-hours, 0.3 L40S-hours. The results on this page used about 96
of them; 16.7 went to the superseded runs. A first submission of the follow-up was cancelled
before any job started and used no GPU time. Recording the V100 trace predates these logs and is not
counted.

## Method

An idle agent holding `L` tokens of KV can keep them, paying memory "rent" for every second it
waits, or evict them, paying a one-time recompute R(L) from the measured prefill curve when it
returns. This is the ski-rental problem: a break-even threshold is 2-competitive and a randomized
threshold is e/(e−1)-competitive. The [report](paper/ForkKV_WIP_Report.pdf) builds three policies
on this:

1. **Distribution-aware threshold.** The threshold is fitted to the measured idle-gap
   distribution, and a clamp keeps a worst-case guarantee if the fit is wrong.
2. **Fork-aware retention.** The next prompt reuses only a prefix of the old context, so we keep
   that prefix and free the tail immediately. Choosing how much to keep is a newsvendor problem.
3. **Budget mode for a fixed pool.** We pin each idle agent until its predicted return and unpin
   the one predicted to return last. In turn-based workloads this approximates Belady's rule.

| Component | Description | Path |
|---|---|---|
| Trace logger | Per-call token counts, fork tree, idle gaps and chained block hashes. It never records prompt or output text. | `trace/` |
| Cost model | Ski-rental derivations and competitive bounds | `paper/model.md` |
| Simulator | Rust, event-driven radix-tree prefix cache, 14 policies, 7 known-answer tests | `sim/forkcache-sim/` |
| SGLang integration | `skirental`, `distaware`, `fadistaware`, `continuum`, `ttl` eviction strategies, loaded as plugins without forking SGLang | `sglang_ext/` |
| Shared-prefix attention | Triton prefix/suffix/merge kernels in FP16, INT8 and INT4, plus an SGLang attention backend (`--attention-backend forkquant`) | `kernels/`, `sglang_ext/forkquant_backend.py` |
| Idle-KV compression | INT8/FP8 answer-flip and token-agreement checks | `compression/` |
| Evaluation | Trace replay with validity checks, simulator-vs-GPU comparison, pre-registered hypothesis scoring | `bench/`, `analysis/` |
| GPU profiling | nvidia-smi/DCGM telemetry with event marks, torch.profiler kernel breakdowns, SGLang decode traces, roofline model | `slurm/gpumon.sh`, `kernels/profile_kernels.py`, `bench/profile_serving.py`, `analysis/profile_report.py`, `analysis/roofline.py` |

```
multi-agent app ──► trace/ (hashes only) ──► trace.jsonl
                                                 │
            bench/prefill_curve.py ──► R(L) ─────┤
                                                 ▼
                          sim/forkcache-sim (Rust) ── policies ──► analysis/
                                                 │
       bench/replay.py on SGLang ◄── schedule ───┘ ──► analysis/campaign_report.py
       sglang_ext/ (same policies and the forkquant backend inside SGLang)
```

## Experimental protocol

- **Pre-registration.** Each hypothesis, its prediction and its pass/fail rule is committed to
  [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) before the jobs run. The reports score the rules
  mechanically (`analysis/campaign_report.py`, `analysis/forkquant_report.py`,
  `analysis/profile_report.py`). Failed hypotheses are reported as failures.
- **Isolation and validity.** Each replay gets its own GPU, SGLang server and free port. A replay
  is kept only if it is complete (V1) and the server's Prometheus counters show it was the only
  client (V2).
- **Staging.** Three baselines (LRU, radix, no-radix) run first, and a CPU gate checks V1/V2
  before any policy job starts. Then every policy runs 3 times.
- **Retracted result.** An earlier version of this README reported 44.2% vs 18.4% for
  distribution-aware vs LRU. Those replays shared a server port with other jobs on the same node:
  servers counted 2,380-2,439 requests for a 1,190-call replay. The numbers were void. The
  isolation and V2 check above were added because of this, and every number on this page comes
  from the clean re-run.

## Reproducing

### Without a GPU or the private traces (about 5 minutes)

The real traces are not public (see [Data availability](#data-availability)). `examples/` holds a
synthetic trace in the same format, generated by `trace/make_synthetic_trace.py` from random token
ids. Requirements: [uv](https://docs.astral.sh/uv/) and Rust.

```bash
uv sync
cd sim/forkcache-sim && cargo test --release && cd ../..       # 7 known-answer tests
sim/forkcache-sim/target/release/forkcache-sim --trace examples/synthetic_trace.jsonl \
    --prefill-curve examples/prefill_curve_example.json --mode budget \
    --kv-budget-gb 0.25,0.5,1,4 --concurrency 2 --seeds 5 --ttl 60 \
    --policy lru,ttl,continuum_style,dist_aware_agent,fa_dist_aware_agent,oracle --out sim.jsonl
uv run python analysis/plot.py --results sim.jsonl --out sim_plots
uv run python kernels/test_shared_prefix.py                    # kernel math on CPU
```

On the synthetic trace at 1 GB, LRU serves 17% of prompt tokens from cache, the fork-aware policy
49% and the oracle 58%. These numbers describe the synthetic trace only.

### Recording your own trace

`trace/logger.py` (`TraceRecorder.record`) takes the messages of each LLM call, so any multi-agent
application can be traced by calling it from its own LLM wrapper. A local example with Ollama:

```bash
ollama pull qwen2.5:0.5b
uv run python bench/prefill_curve.py --backend ollama --url http://localhost:11434 \
    --model qwen2.5:0.5b --name mac_qwen05b --reps 5
uv run python compression/kv_int8_check.py
```

### Full GPU campaign (SLURM)

```bash
cp slurm/carc.env.example slurm/carc.env      # account, partitions, paths
DRY=1 bash slurm/campaign.sh                  # print the job graph, submit nothing
bash slurm/campaign.sh                        # E1 stage 0 → gate → stage 1, E2, E3, E6, then publish
```

The campaign submits about 40 jobs and needs about 37 A40-hours plus a few A100/L40S hours. Details:
[docs/CARC_RUNBOOK.md](docs/CARC_RUNBOOK.md).

The follow-up campaign (E7/E8, results above) is pre-registered in
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) (hypotheses H15-H23, with simulator predictions written
down before any job ran). `analysis/followup_report.py` scores it:

```bash
DRY=1 bash slurm/campaign_followup.sh         # E7: V100 trace at 10K and 40K tokens (30 jobs, ~36 A40-h)
bash slurm/campaign_followup.sh               # E8: 7B trace at 10K, 20K, uncapped (33 jobs, ~17 A40-h)
```

## Limitations

- **No consistent improvement over the strongest baseline.** Fork-aware retention ties LFU at
  20K tokens (H11), beats it at 10K on the first trace (H17) and loses to it on the second trace
  (H20). Which workload properties decide this is not yet tested.
- **One application.** Both traces come from one turn-based negotiation application with 13 agents
  and no external tool calls. Tool-heavy agents have different idle-gap distributions.
- **One model on the GPU.** All replays use Qwen2.5-7B on an A40, at pools of 10K-40K tokens.
- **The simulator is not yet trustworthy for new workloads.** It tracks the GPU on the first trace
  but misses by 10-12 points on the second (finding 4), so its predictions alone should not be
  used to choose a policy for a new workload.
- **Policies in SGLang see radix-tree nodes, not agents.** SGLang's radix tree carries no agent
  ids, so the in-engine policies use one fitted threshold for all contexts where the simulator
  can track each agent. The TTL gap between simulator and GPU repeats on the second trace (H21) and
  is not yet explained.
- **The low-bit kernel is a prototype.** It is slower than FlashInfer on A100 and A40. The SGLang
  backend keeps the FP16 prefix alongside the quantized copy, so its memory savings are
  kernel-level only, and it requires `--disable-cuda-graph`.
- **No hardware counters.** Nsight Compute is blocked on the cluster
  (`ERR_NVGPUCTRPERM`), so DRAM-traffic claims rest on the roofline model, not measurement.
- **Simulator idealizations.** The simulator assumes a perfect radix tree and the replayed
  schedule. It agrees with the GPU within 2.8 points for five policies, not for plain TTL.

## Data availability

The traces come from a multi-agent system used with real stakeholders. The agent application, the
traces and per-call results are kept out of this repository until the system's principal
investigator approves an anonymized release. This page shows only aggregate numbers. The logger
never records prompt or output text, only token counts, timing, and truncated SHA-256 hashes of
token blocks. `analysis/readme_figure.py` draws the figure from the private aggregate files.

Phase 2 prepares the traces for release as **AgentFork-Trace**: hash re-keying, renumbering and a
characterization that must be identical on the raw trace and the release copy. See
[docs/AGENTFORK_TRACE.md](docs/AGENTFORK_TRACE.md). Release copies stay private until the PI approves.

## Related work

- **InferCept** (Abhyankar et al., ICML 2024): preserve, swap or discard KV during tool-call pauses. [arXiv:2402.01869](https://arxiv.org/abs/2402.01869)
- **Continuum** (Li et al., 2025): KV time-to-live for multi-turn agents. `continuum` here is a reimplementation of the idea, not the authors' code. [arXiv:2511.02230](https://arxiv.org/abs/2511.02230)
- **KVFlow** (Pan et al., NeurIPS 2025): workflow-aware eviction by steps-to-execution, with prefetching. [arXiv:2507.07400](https://arxiv.org/abs/2507.07400)
- **Zhang et al.** (2026): learning agent execution for KV-cache management. [arXiv:2608.14624](https://arxiv.org/abs/2608.14624)
- **SGLang RadixAttention** (Zheng et al., NeurIPS 2024); **FlashInfer** cascade attention (Ye et al., MLSys 2025).
- **KIVI** (Liu et al., ICML 2024): per-channel key / per-token value KV quantization.
- **Ski rental**: Karlin, Manasse, McGeoch and Owicki (1994), randomized e/(e−1); Purohit, Svitkina and Kumar (NeurIPS 2018), learning-augmented.

## Citation

```bibtex
@techreport{narayanan2026forkkv,
  title       = {Keep, Compress, or Evict: Fork-Aware {KV}-Cache Management for Multi-Agent {LLM} Serving},
  author      = {Narayanan V, Soorya},
  institution = {University of Southern California},
  year        = {2026},
  type        = {Work-in-progress technical report},
  url         = {https://github.com/Soorya2201/Fork-aware-KV-cache-manager-for-agent-swarms}
}
```

## License

MIT. See [LICENSE](LICENSE).
