"""
analysis/agentfork_characterize.py: what a multi-agent trace looks like to a KV cache (AgentFork-Trace).

For each trace (raw or release copy) it reports:
  shape       calls, sessions, agents and rounds per session, prompt/output token sizes
  sharing     how much of each prompt was already in KV somewhere:
                parent   share of the prompt that is a prefix of the same agent's previous call
                session  share of prompt blocks servable from an unbounded per-session cache
                         (prefix order: the first miss ends reuse), split into own-agent vs
                         other-agent hits
                global   the same with one cache shared by all sessions (recorder order), and the
                         share of distinct blocks that occur in two or more sessions
  forks       fork-tree depth and fan-out (edge = fork_of, else parent_call)
  gaps        same-agent idle gaps (what keep/evict decides on): percentiles, mean, CV, and the
              share of gaps longer than the median prefill time is not computed here (it needs a
              GPU curve); CV > 1 suggests a decreasing hazard (keep, then give up), CV < 1 an
              increasing one (keep iff mean gap < break-even, paper/model.md section 4)
  memory      peak KV held if every idle agent kept its whole context (Qwen2.5-7B, fp16)

Every number is invariant under analysis/agentfork_anonymize.py (re-keyed hashes, renumbered
sessions, shifted times), which --verify there checks.

  python analysis/agentfork_characterize.py --trace private/trace/A.jsonl [--trace B.jsonl] \
      --out results/agentfork/characterization.md
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np

KV_BYTES = 2 * 28 * 4 * 128 * 2       # Qwen2.5-7B fp16: 57,344 bytes per token


def r4(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


def pcts(a):
    a = np.asarray(a, dtype=float)
    if not len(a):
        return {}
    return {"n": int(len(a)), "p10": r4(np.percentile(a, 10)), "p50": r4(np.percentile(a, 50)),
            "p90": r4(np.percentile(a, 90)), "mean": r4(a.mean()),
            "cv": r4(a.std() / a.mean()) if a.mean() > 0 else None}


def characterize(recs):
    by_s = defaultdict(list)
    for r in recs:
        by_s[r["session"]].append(r)
    prompt = sum(r["prompt_tokens"] for r in recs)
    # sharing inside a session, unbounded cache, calls in time order
    hit_own = hit_other = 0
    for s, rs in by_s.items():
        rs = sorted(rs, key=lambda r: (r["t_start"], r["call_id"]))
        owner = {}
        for r in rs:
            bs = r["block_size"]
            for h in r["block_hashes"][: r["prompt_tokens"] // bs]:
                if h not in owner:
                    break
                if r["agent"] in owner[h]:
                    hit_own += bs
                else:
                    hit_other += bs
            for h in r["block_hashes"]:
                owner.setdefault(h, set()).add(r["agent"])
    seen, hit_global = set(), 0               # unbounded cache shared by all sessions, recorder order
    for r in sorted(recs, key=lambda r: r["call_id"]):
        bs = r["block_size"]
        for h in r["block_hashes"][: r["prompt_tokens"] // bs]:
            if h not in seen:
                break
            hit_global += bs
        seen.update(r["block_hashes"])
    sess_of = defaultdict(set)
    for r in recs:
        for h in r["block_hashes"]:
            sess_of[h].add(r["session"])
    # fork tree
    tpar = {r["call_id"]: (r["fork_of"] if r.get("fork_of") is not None else r.get("parent_call")) for r in recs}
    depth, kids = {}, Counter()
    for r in sorted(recs, key=lambda r: r["call_id"]):
        p = tpar[r["call_id"]]
        depth[r["call_id"]] = 0 if p is None else depth.get(p, 0) + 1
        if p is not None:
            kids[p] += 1
    fan = [kids[c] for c in kids]
    # memory if every agent keeps its last context while idle
    peak = []
    for rs in by_s.values():
        ev = []
        for r in rs:
            ev.append((r["t_end"], r["agent"], r["prompt_tokens"] + r["output_tokens"]))
        live, best = {}, 0
        for t, a, n in sorted(ev):
            live[a] = n
            best = max(best, sum(live.values()))
        peak.append(best * KV_BYTES / 2**30)
    gaps = [r["next_call_same_agent_gap_s"] for r in recs if r.get("next_call_same_agent_gap_s") is not None]
    by_wait = defaultdict(list)
    for r in recs:
        if r.get("next_call_same_agent_gap_s") is not None:
            by_wait[r.get("waiting_on", "?")].append(r["next_call_same_agent_gap_s"])
    parent_share = [r["shared_with_parent_tokens"] / r["prompt_tokens"] for r in recs
                    if r.get("parent_call") is not None and r["prompt_tokens"]]
    return {
        "calls": len(recs),
        "sessions": len(by_s),
        "agents_per_session": pcts([len({r["agent"] for r in rs}) for rs in by_s.values()]),
        "rounds_per_session": pcts([len({r["round"] for r in rs}) for rs in by_s.values()]),
        "prompt_tokens": pcts([r["prompt_tokens"] for r in recs]),
        "output_tokens": pcts([r["output_tokens"] for r in recs]),
        "total_prompt_tokens": int(prompt),
        "parent_prefix_share": pcts(parent_share),
        "session_cache_hit": r4((hit_own + hit_other) / prompt),
        "session_cache_hit_own_agent": r4(hit_own / prompt),
        "session_cache_hit_other_agent": r4(hit_other / prompt),
        "global_cache_hit": r4(hit_global / prompt),
        "blocks_distinct": len(sess_of),
        "blocks_in_2plus_sessions": r4(sum(len(v) > 1 for v in sess_of.values()) / max(len(sess_of), 1)),
        "fork_edges": sum(1 for r in recs if r.get("fork_of") is not None),
        "fork_depth": pcts(list(depth.values())),
        "fan_out": pcts(fan),
        "idle_gap_s": pcts(gaps),
        "idle_gap_s_by_wait": {k: pcts(v) for k, v in sorted(by_wait.items())},
        "peak_kv_keep_all_gb": pcts(peak),
    }


def md(name, c):
    g, p = c["idle_gap_s"], c["prompt_tokens"]
    fmt = lambda d, k: "" if not d or d.get(k) is None else f"{d[k]:g}"  # noqa: E731
    rows = [
        ("calls / sessions", f"{c['calls']} / {c['sessions']}"),
        ("agents per session (median)", fmt(c["agents_per_session"], "p50")),
        ("rounds per session (median)", fmt(c["rounds_per_session"], "p50")),
        ("prompt tokens P10 / P50 / P90", f"{fmt(p, 'p10')} / {fmt(p, 'p50')} / {fmt(p, 'p90')}"),
        ("output tokens (mean)", fmt(c["output_tokens"], "mean")),
        ("share of prompt reused from the parent call (mean)", fmt(c["parent_prefix_share"], "mean")),
        ("unbounded per-session cache hit (own agent + other agents)",
         f"{c['session_cache_hit']:.3f} ({c['session_cache_hit_own_agent']:.3f} + {c['session_cache_hit_other_agent']:.3f})"),
        ("unbounded cache shared across sessions, hit", f"{c['global_cache_hit']:.3f}"),
        ("distinct blocks seen in 2+ sessions", f"{c['blocks_in_2plus_sessions']:.3f}"),
        ("fork edges / max fork depth / mean fan-out",
         f"{c['fork_edges']} / {c['fork_depth'].get('p90', '')} (P90) / {fmt(c['fan_out'], 'mean')}"),
        ("idle gap s P10 / P50 / P90 (CV)", f"{fmt(g, 'p10')} / {fmt(g, 'p50')} / {fmt(g, 'p90')} ({fmt(g, 'cv')})"),
        ("peak KV if every idle agent keeps its context, GB (median session)", fmt(c["peak_kv_keep_all_gb"], "p50")),
    ]
    return [f"## {name}", "", "| quantity | value |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows] + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", action="append", required=True)
    ap.add_argument("--out", default="results/agentfork/characterization.md")
    a = ap.parse_args()
    out, js = ["# AgentFork-Trace characterization", ""], {}
    for t in a.trace:
        recs = [json.loads(l) for l in open(t) if l.strip()]
        c = characterize(recs)
        js[os.path.basename(t)] = c
        out += md(os.path.basename(t), c)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w").write("\n".join(out))
    json.dump(js, open(a.out.replace(".md", ".json"), "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
