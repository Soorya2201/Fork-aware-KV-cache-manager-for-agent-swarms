# sglang_ext: idle-agent eviction strategies for SGLang (Phase 4.1)

Registers two radix eviction policies without forking SGLang:

| policy | behaviour |
|---|---|
| `skirental` | Pins a node for τ(L) = R(L)/(c_mem·L) after its last access, then plain LRU. Pinned nodes are evicted only when nothing unpinned is left, earliest deadline first. |
| `distaware` | Pins for a threshold θ(L) from a table fitted offline on the trace (θ = 0: never pin). |

```bash
PYTHONPATH=$PROJ/sglang_ext \
FORKCACHE_EVICTION_CONFIG='{"b": 5.1e-5, "c": 1.2e-10, "pool_tokens": 300000}' \
python -m sglang.launch_server --model-path Qwen/Qwen2.5-7B-Instruct \
  --port 30000 --enable-cache-report --enable-metrics --radix-eviction-policy skirental
```

How it plugs in (checked against SGLang 0.5.10): SGLang has no strategy registry and no
config flag; it matches the policy name inside `RadixCache.__init__`. `sitecustomize.py`
(loaded by every process with this folder on `PYTHONPATH`, including the scheduler
subprocesses) adds the two names to the `--radix-eviction-policy` choices and wraps
`RadixCache.__init__`: the cache is built as `lru`, then our strategy is swapped in. The
config comes from `FORKCACHE_EVICTION_CONFIG`. The server log shows
`[forkcache] radix eviction policy <name>` once it is active.

`test_strategy.py` checks the logic with stand-in nodes, and with SGLang installed it also
builds a real `RadixCache` with each policy and checks the eviction order. Both pass
locally against the SGLang 0.5.10 radix cache; `slurm/probe.sbatch` checks it in a live server.

Limitation: the server cannot tell which agent a node belongs to, so `distaware` uses a
threshold per context-length bucket, not the per-agent fit. Per-agent thresholds need a
request-level hint (for example `extra_body` passed through to the scheduler); that is the
next step.

## `--attention-backend forkquant` (Phase 5.3, not yet measured on a GPU)

`forkquant_backend.py` adds a decode attention backend for forks that share a prefix. With the
radix cache on, forks of one context point at the same KV slots; the backend groups the decode
batch by those slots, keeps an INT8 or INT4 copy of each shared prefix, and runs
`kernels/quant_prefix_attn.py`: the prefix is read once per group, in low bit, then each fork's
own suffix is attended in FP16/BF16 and the two are merged exactly (log-sum-exp).

```bash
FORKQUANT_CONFIG='{"bits": 8}' PYTHONPATH=$PROJ/sglang_ext:$PROJ/kernels \
python -m sglang.launch_server --model-path Qwen/Qwen2.5-7B-Instruct \
  --attention-backend forkquant --disable-cuda-graph --disable-piecewise-cuda-graph
```

`bits` 16 runs the same kernel on the unquantized prefix (isolates the storage format from the
kernel). The log prints `[forkquant] {...}` with how many decode requests went through a group.
Limits: the FP16 prefix stays in SGLang's pool, so the prototype adds the low-bit copy rather
than replacing it (the memory saving is measured at kernel level); it needs CUDA graphs off.
`test_forkquant.py` checks the grouping and gather logic on a CPU; `slurm/forkquant.sbatch`
runs the kernel tests, the benchmark against FlashInfer cascade, and the answer comparison.
