# Fork-aware KV-cache management for multi-agent LLM serving

**Problem.** When many LLM agents take turns, the agent that has been idle longest is usually the
next to speak, so the LRU eviction that serving engines use throws away exactly the KV cache that
is about to be reused.

> **Note (2026-12-18): the GPU numbers below are being re-measured.** In this run, jobs sharing a node also shared one server port, so the LRU baseline, distaware, no-radix and radix replays did not run alone on their own server (fixed in d2b2256). The LFU, SLRU, Continuum, TTL and fork-aware runs were not affected. The re-run and its pre-registered predictions: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

**Headline result (real GPU).** We replayed a recorded 13-agent workload (1,190 calls, 2.56M prompt
tokens) on SGLang with Qwen2.5-7B on an NVIDIA A40, with the KV pool capped at 20K tokens. Pinning
each idle agent until its predicted return served **44.2% of prompt tokens from cache, against 18.4%
for SGLang's LRU (2.4x)**, and cut median time-to-first-token from 319 ms to 253 ms (-21%).
The same idea, Belady's rule applied per agent, is analyzed as a ski-rental problem with
competitive guarantees in the [technical report](paper/ForkKV_WIP_Report.pdf).

![Simulator and GPU results](docs/figures/headline.png)

*Left: simulator, 20 replay seeds, 95% confidence intervals. Right: one replay inside SGLang on an
A40, every policy with the same 20K-token pool, schedule and GPU type. The two panels disagree in
places; see [Limitations](#limitations-and-what-is-not-done-yet).*

## Results

Every row names where it was measured. "GPU" rows are one replay of the same trace and schedule
on an NVIDIA A40 (SGLang 0.5.10.post1, Qwen2.5-7B-Instruct, bf16), run on USC CARC in December 2026.

### Eviction policies under memory pressure (KV pool capped at 20K tokens, about 1.07 GB)

| Policy | Prompt tokens from cache | TTFT p50 | TTFT p90 | Source |
|---|---:|---:|---:|---|
| No prefix cache | 0.0% | 340 ms | 442 ms | GPU |
| SGLang radix cache, uncapped pool (428K tokens) | 36.7% | 251 ms | 344 ms | GPU |
| SGLang LRU (default) | 18.4% | 319 ms | 413 ms | GPU |
| SGLang SLRU | 8.2% | 317 ms | 413 ms | GPU |
| Continuum-style TTL with cost gate (our reimplementation) | 7.9% | 317 ms | 413 ms | GPU |
| Fixed TTL, 69 s (1.25 x mean idle gap) | 21.2% | 288 ms | 411 ms | GPU |
| SGLang LFU | 34.5% | 250 ms | 345 ms | GPU |
| **Ours: distribution-aware pinning** | **44.2%** | 253 ms | 413 ms | GPU |
| **Ours: fork-aware (keeps only the prefix the next call reuses)** | 33.9% | 252 ms | 347 ms | GPU |
| LRU, 1 GB pool | 6.0% ± 1.6 | | | simulator, 20 seeds |
| Ours: distribution-aware, 1 GB | 19.8% ± 0.3 | | | simulator, 20 seeds |
| Ours: fork-aware, 1 GB | 29.9% ± 0.4 | | | simulator, 20 seeds |
| Belady oracle, 1 GB | 36.8% ± 0.0 | | | simulator, 20 seeds |

Turning the radix cache on serves 36.7% of prompt tokens from cache and lowers median TTFT by 26%;
the simulator predicted 37%, within 1.1% of the real count.

### Shared-prefix decode kernel (A40, fp16, Qwen2.5-7B attention shape: 28 query heads, 4 KV heads, head dim 128)

`G` fork groups, `F` forks per group sharing a `P`-token prefix, `S`-token private suffixes.

| G x F, P, S | Per-fork attention (PyTorch SDPA) | Ours (Triton) | FlashInfer cascade | Source |
|---|---:|---:|---:|---|
| 1 x 4, 4096, 256 | 1.27 ms | 0.76 ms | **0.37 ms** | GPU |
| 1 x 13, 6000, 300 | 5.24 ms | 1.58 ms | **0.90 ms** | GPU |
| 4 x 13, 6000, 300 | 20.14 ms | 4.47 ms | **3.37 ms** | GPU |
| 8 x 8, 2048, 128 | 8.23 ms | **2.53 ms** | 4.14 ms | GPU |
| 1 x 32, 16384, 512 | 32.96 ms | did not fit A40 shared memory | **2.03 ms** | GPU |

Reading the prefix once is 3.3x faster than per-fork attention for 13 agents, and 13x fewer prefix
bytes are read (11.7 MB instead of 152 MB). FlashInfer's cascade kernel is still 1.3-2.4x faster in
four of the five shapes; ours wins only with many small fork groups.

### Compressing idle KV (Qwen2.5-7B, 12 tasks, 256 new tokens, A40)

| Scheme | Answer flips vs bf16 | Token agreement | Source |
|---|---:|---:|---|
| INT8, one scale per token | 0 | 0.76 | GPU |
| FP8, one scale per token | 6 | 0.05 | GPU |
| FP8, per-channel key scales | 9 | 0.04 | GPU |
| FP8, mean-centred keys | **0** | 0.70 | GPU |
| FP8, 8 outlier key channels kept in bf16 | 1 | 0.56 | GPU |

Qwen2.5's keys carry a large per-channel offset; FP8 is usable only once that offset is removed.

## How it works

An idle agent holding `L` tokens of KV can keep it (paying memory "rent" every second) or evict it
(paying a one-time recompute when it returns, from a measured prefill curve). This is ski rental,
so a break-even threshold is 2-competitive and a randomized one is e/(e-1)-competitive. On top of
that the report adds:

1. **A distribution-aware threshold** fitted to the measured idle-gap distribution, with a clamp
   that keeps a worst-case guarantee if the fit is wrong.
2. **A fork-aware rule.** The next prompt reuses only a prefix of the old context (a median of 48%
   in our trace), so keep that prefix and free the tail now. This is a newsvendor problem.
3. **A budget mode** for a fixed pool: pin each idle agent until its predicted return and unpin the
   one predicted to return last, which approximates Belady's rule in turn-based workloads.

| Part | What it is | Where |
|---|---|---|
| Trace logger | Per-call token counts, fork tree, idle gaps and chained block hashes; never prompt text | `trace/` |
| Cost model | Ski-rental derivations and bounds | `paper/model.md`, [report](paper/ForkKV_WIP_Report.pdf) |
| Simulator | Rust, event-driven radix-tree prefix cache, 14 policies, 7 known-answer tests | `sim/forkcache-sim/` |
| SGLang integration | `skirental`, `distaware`, `fadistaware`, `continuum` and `ttl` eviction strategies, loaded without forking SGLang | `sglang_ext/` |
| Kernel | Triton decode attention that reads a shared prefix once per fork group and merges per-fork suffixes by log-sum-exp | `kernels/` |
| Compression | INT8 / FP8 idle-KV check: answer flips, token agreement, loops | `compression/` |
| Evaluation | Replay on SGLang, simulator-vs-real comparison, pre-registered pass/fail hypotheses | `bench/`, `analysis/` |

```
13-agent app ──► trace/run_zage_traced.py ──► trace.jsonl (hashes only)
                                                 │
            bench/prefill_curve.py ──► R(L) ─────┤
                                                 ▼
                          sim/forkcache-sim (Rust) ── policies ──► analysis/plot.py
                                                 │
            bench/replay.py on SGLang ◄── schedule ┘ ──► analysis/compare_sim_real.py
            sglang_ext/ (same policies inside SGLang)
```

## Run it

### Without a GPU or the private app (about 5 minutes)

The real traces are not public (see [Data](#data)), so `examples/` holds a synthetic trace in the
same format, made by `trace/make_synthetic_trace.py` from random token ids. Requirements:
[uv](https://docs.astral.sh/uv/) and Rust.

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

### Recording your own trace (Mac, Ollama)

```bash
ollama pull qwen2.5:0.5b
printf 'FROM qwen2.5:0.5b\nPARAMETER num_ctx 32768\n' > /tmp/Modelfile && ollama create qwen2.5-0.5b-32k -f /tmp/Modelfile
uv run python trace/run_zage_traced.py --sessions 20 --rounds 6      # needs the agent app in zage/
uv run python bench/prefill_curve.py --backend ollama --url http://localhost:11434 \
    --model qwen2.5-0.5b-32k --name mac_qwen05b --reps 5
uv run python compression/kv_int8_check.py
```

`trace/logger.py` (`TraceRecorder.record`) takes the messages of each call, so other multi-agent
apps can be traced by calling it from their own LLM wrapper. The SGLang strategy tests
(`sglang_ext/test_strategy.py`) need SGLang installed, which the GPU setup does.

### On GPUs (SLURM)

`bash slurm/run_all.sh` submits the whole chain: environment and CUDA toolchain, a probe of every
SGLang configuration, the prefill curve, the replay (radix off, on, capped), every eviction
policy, the kernel benchmark and the 7B compression check. It ends by scoring the hypotheses in
`analysis/hypotheses.py`, whose pass/fail rules were fixed before the data existed.
Details: [docs/CARC_RUNBOOK.md](docs/CARC_RUNBOOK.md).

## Limitations and what is not done yet

- **Our fork-aware policy does not beat SGLang's LFU on the GPU** (33.9% vs 34.5% of tokens from
  cache, 252 vs 250 ms median TTFT). The simulator predicted a 30-point lead over the best
  baseline; this was a pre-registered hypothesis and it failed.
- **The simulator and the GPU disagree under memory pressure.** They match within 1.1% with an
  uncapped pool but differ by 10-56% with a capped one, and the simulator ranks fork-aware above
  distribution-aware while SGLang ranks them the other way.
- **The 44.2% (above the simulator's 37% oracle) is explained, and it is not a real result.** The
  distribution-aware replay shared one server with the LRU replay of the same trace (the port bug
  in the note at the top). Its first call from each agent, which should mostly miss, was served
  83.6% from cache, against 44.6% for the clean fork-aware run: it was reusing the other replay's
  copy of the same contexts. So the "missing reuse path" was another client, not SGLang, and the
  2.4x headline should be treated as void until the clean re-run replaces it.
- **One replay per policy on the GPU**, so the GPU rows have no confidence intervals yet.
- **Tail latency did not improve** with distribution-aware pinning (p90 413 ms, same as LRU).
- Inside SGLang the policies key their thresholds on context length, not on agent identity, which
  the simulator uses; SGLang's eviction hook does not see which agent owns a cache entry.
- Prefill cost comes from a V100 log, linear only. The A40 prefill-curve job stopped on an HTTP 400
  from the server, so the quadratic term is still unmeasured.
- The kernel does not fit A40 shared memory at 16K-token prefixes with 32 forks, and loses to
  FlashInfer's cascade kernel in most shapes.
- One workload: a turn-based negotiation app with no external tool calls. Tool-heavy agents have
  different idle-gap distributions.

## Data

The traces come from a multi-agent system used with real stakeholders. The agent app, the traces
and per-call results are kept out of this repository until the system's principal investigator
approves an anonymized release. This page shows only aggregate numbers. The logger never records
prompt or output text, only token counts, timing, and truncated SHA-256 hashes of token blocks.
`analysis/readme_figure.py` draws the figure from the private aggregate files.

## Related work

- InferCept (Abhyankar et al., ICML 2024): preserve, swap or discard KV during tool-call pauses. [arXiv:2402.01869](https://arxiv.org/abs/2402.01869)
- Continuum (Li et al., 2025): KV time-to-live for multi-turn agents; `continuum` here is a reimplementation of the idea, not the authors' code. [arXiv:2511.02230](https://arxiv.org/abs/2511.02230)
- KVFlow (Pan et al., NeurIPS 2025): workflow-aware eviction by steps-to-execution, with prefetching. [arXiv:2507.07400](https://arxiv.org/abs/2507.07400)
- Zhang et al. (2026): learning agent execution for KV-cache management. [arXiv:2608.14624](https://arxiv.org/abs/2608.14624)
- Karlin, Manasse, McGeoch, Owicki (1994): randomized ski rental, e/(e-1).
- Purohit, Svitkina, Kumar (NeurIPS 2018): learning-augmented ski rental.
- SGLang RadixAttention (Zheng et al., NeurIPS 2024); FlashInfer cascade attention (Ye et al., MLSys 2025).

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

MIT licensed; see [LICENSE](LICENSE).
