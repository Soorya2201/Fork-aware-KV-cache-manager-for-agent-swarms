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
| 0 | `fc_setup`, then the **baselines** (stock SGLang: `lru` capped, `radix`, `noradix`), one replay per job, plus the prefill curve; E2 and E3 in parallel | measure the reference first; everything else is a comparison against it |
| gate | `fc_gate` (CPU, minutes) | stage 1 starts only if every baseline replay is complete and was alone on its server; otherwise it is cancelled and no GPU hours are spent |
| 1 | every policy x 3 repeats, one replay per job, all on A40 | repeats give 95% intervals; one replay per job makes server sharing impossible |
| report | `fc_publish` | `analysis/campaign_report.py`, `analysis/forkquant_report.py`, `analysis/roofline.py --measured`, `analysis/hypotheses.py`; pushes to the private repo |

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
