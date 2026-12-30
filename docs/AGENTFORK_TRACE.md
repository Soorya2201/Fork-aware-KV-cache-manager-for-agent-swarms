# AgentFork-Trace (Phase 2)

A dataset of what multi-agent LLM workloads look like to a KV cache: who calls the model, how
much of each prompt was already computed, how agents fork from each other, and how long each
agent sits idle before its next call. Serving papers usually test on single-user chat traces.
Agent swarms differ: many agents share prefixes, contexts fork, and agents wait on each other.

**Status: private.** The traces and release copies live only in the private data repo. Nothing is
published until the PI approves. This page and the aggregate numbers below are all that is public.

## What a record holds

One line per LLM call (schema: [`trace/SCHEMA.md`](../trace/SCHEMA.md)). There is no prompt or
output text. Token blocks are recorded only as 64-bit hashes, so prefix sharing can be measured
without the content.

## Making a release copy

[`analysis/agentfork_anonymize.py`](../analysis/agentfork_anonymize.py):

1. **Hashes are re-keyed** with HMAC-SHA256 under a secret key. A plain hash of a known prompt
   (a public system prompt, a benchmark question) could otherwise be matched. Equal blocks stay
   equal, so every sharing statistic is unchanged. Collisions are checked.
2. **Sessions and calls are renumbered** 0..n-1 in recorder order. Order is kept because `fork_of`
   may point to a call in an earlier session.
3. **Times become seconds since the session's first call**, rounded to 10 ms.
4. **Fields are allow-listed.** A field the recorder adds later is dropped, not released by accident.

`--verify` runs the characterization on the raw trace and on the copy, and fails unless every
number matches. Both current traces pass. The key is read from `AGENTFORK_KEY` and never written
anywhere.

## Characterization

From [`analysis/agentfork_characterize.py`](../analysis/agentfork_characterize.py), on the two
recorded traces (Qwen2.5-7B, 13 agents):

| quantity | V100 trace | 7B trace (A100) |
|---|---:|---:|
| calls / sessions / rounds per session | 1,190 / 2 / 46 | 1,560 / 20 / 6 |
| prompt tokens, P10 / P50 / P90 | 1,400 / 2,106 / 2,826 | 906 / 1,800 / 2,713 |
| share of a prompt reused from the same agent's previous call (mean) | 38.8% | 44.7% |
| unbounded cache, per session: prompt tokens served from cache | 36.2% | 38.5% |
| ... of which from another agent's KV | 0.0% | 0.1% |
| unbounded cache shared by all sessions | 37.1% | 47.5% |
| fork edges (prompt shares more with another lineage than with its parent) | 449 | 1,011 |
| same-agent idle gap, P10 / P50 / P90 | 51 / 56 / 59 s | 20.7 / 23.5 / 25.3 s |
| idle-gap coefficient of variation | 0.06 | 0.07 |
| peak KV if every idle agent keeps its context (median session) | 1.67 GB | 1.63 GB |

What this says for KV management:

- **Reuse is per agent, not across agents.** Inside a session almost no prompt tokens come from
  another agent's cache, because each agent's prompt starts with its own system prompt. The
  cross-session gain on the 7B trace (38.5% to 47.5%) comes from round-1 prompts repeating across
  sessions.
- **Idle gaps are nearly deterministic** (coefficient of variation under 0.1, turn-based agents).
  That is the increasing-hazard case of [`paper/model.md`](../paper/model.md) section 4: keep an
  agent's KV until it speaks again, or evict at once. Waiting for a timeout and then evicting is
  never right. It is also why predicting the return order works so well under a memory budget.
- **The keep-all footprint is small.** It is 1.6 to 1.7 GB per session for 13 agents. Pressure
  comes from many sessions sharing one GPU, which is the setting E1, E7 and E8 emulate with a
  capped pool.

## Next

- A workload with tool calls (E4: tau-bench agents through `trace/logger.py`), so that gaps
  include tool latency and are not just other agents' turns.
- Ask the PI about a public release (traces + release script + this characterization).
