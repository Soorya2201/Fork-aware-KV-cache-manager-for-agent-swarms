"""Write a synthetic trace in the same format as the real one (trace/SCHEMA.md).

The real traces stay private until the source system's PI approves release. This file lets anyone
run the simulator and the analysis end to end. It contains no workload data: token ids are random,
and the shape follows the published summary statistics of the real workload (13 agents speaking in
a fixed order each round, the next prompt reusing a median of about half of the agent's previous
context, round-1 prompts identical across sessions).

    python trace/make_synthetic_trace.py --sessions 6 --rounds 6 --out examples/synthetic_trace.jsonl
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from logger import BLOCK_SIZE as BLOCK, chained_block_hashes as block_hashes  # same hashing as real traces


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sessions", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--agents", type=int, default=13)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefill-tok-s", type=float, default=5400.0, help="for call durations")
    ap.add_argument("--decode-tok-s", type=float, default=40.0)
    ap.add_argument("--out", default="examples/synthetic_trace.jsonl")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    tok = lambda n: [rng.randrange(100, 150000) for _ in range(n)]

    system = [tok(rng.randint(500, 900)) for _ in range(a.agents)]   # one system prompt per agent
    shared_brief = tok(1200)                                          # round-1 brief, same every session
    calls, t, cid = [], 0.0, 0
    for s in range(1, a.sessions + 1):
        last = {}            # agent -> (call index, prompt + output tokens)
        for r in range(1, a.rounds + 1):
            for ag in range(a.agents):
                if r == 1:
                    prompt = system[ag] + shared_brief
                else:
                    _, ctx = last[ag]
                    keep = int(len(ctx) * min(0.95, max(0.2, rng.gauss(0.48, 0.15))))
                    keep = max(keep, len(system[ag]))
                    prompt = ctx[:keep] + tok(rng.randint(300, 900))   # windowed history + new turns
                out = tok(rng.randint(120, 320))
                dur = len(prompt) / a.prefill_tok_s + len(out) / a.decode_tok_s
                parent = last.get(ag, (None,))[0]
                shared = max((common_prefix(prompt, c["_seq"]) for c in calls), default=0)
                shared_parent = common_prefix(prompt, calls[parent]["_seq"]) if parent is not None else 0
                calls.append({"call_id": cid, "session": s, "agent": ag, "round": r,
                              "parent_call": parent, "fork_of": None, "t_start": round(t, 3),
                              "t_end": round(t + dur, 3), "prompt_tokens": len(prompt),
                              "output_tokens": len(out), "shared_prefix_tokens": shared,
                              "shared_with_parent_tokens": shared_parent,
                              "next_call_same_agent_gap_s": None, "waiting_on": "none",
                              "block_size": BLOCK, "block_hashes": block_hashes(prompt + out),
                              "synthetic": True, "_seq": prompt + out})
                last[ag] = (cid, prompt + out)
                cid += 1
                t += dur + rng.uniform(0.05, 0.3)
        t += 5.0
    # idle gap of each call = start of the same agent's next call in the session - this call's end
    nxt = {}
    for c in reversed(calls):
        k = (c["session"], c["agent"])
        if k in nxt:
            c["next_call_same_agent_gap_s"] = round(nxt[k]["t_start"] - c["t_end"], 3)
            c["waiting_on"] = "agent"
        nxt[k] = c
    with open(a.out, "w") as f:
        for c in calls:
            c.pop("_seq")
            f.write(json.dumps(c) + "\n")
    print(f"wrote {len(calls)} synthetic calls to {a.out}")


if __name__ == "__main__":
    main()
