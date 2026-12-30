"""
analysis/agentfork_anonymize.py: make a release copy of a recorded agent trace (AgentFork-Trace).

The recorded traces hold no prompt text, but three things could still identify the workload:
  - block hashes are truncated SHA-256 of token blocks, so anyone holding a candidate prompt
    (a public system prompt, a benchmark question) can hash it and look for a match;
  - session numbers and absolute times reveal when and in what order sessions ran;
  - extra fields (server URLs, model paths) may leak setup details.

What this script does, all deterministic for a given key:
  1. Every block hash is re-keyed with HMAC-SHA256(key, hash), truncated to 64 bits. Equal blocks
     stay equal and different blocks stay different (collisions are checked), so every
     prefix-sharing statistic is unchanged, but a dictionary attack needs the key.
  2. Sessions are renumbered 0..n-1 and call ids 0..N-1, both in recorder order (fork_of may point
     to a call of an earlier session, so the order is kept); parent_call / fork_of are remapped.
  3. Times become seconds since the session's first call, rounded to 10 ms.
  4. Only the fields in KEEP survive. Anything else is dropped, so a new recorder field is never
     released by accident.

The key never enters the output. Keep it out of every repository (use an environment variable).
After anonymizing, analysis/agentfork_characterize.py run on the raw and on the release copy must
print the same numbers; --verify does that check.

  AGENTFORK_KEY=... python analysis/agentfork_anonymize.py --trace private/trace/X.jsonl \
      --out private/release/agentfork/X.jsonl --verify
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import sys

SCHEMA = "agentfork-trace/0.1"
KEEP = ("call_id", "session", "agent", "round", "parent_call", "fork_of", "t_start", "t_end",
        "prompt_tokens", "output_tokens", "shared_prefix_tokens", "shared_with_parent_tokens",
        "next_call_same_agent_gap_s", "waiting_on", "block_size", "block_hashes")


def rekey(key: bytes, h: str) -> str:
    return hmac.new(key, h.encode(), hashlib.sha256).hexdigest()[:16]


def anonymize(recs, key: bytes):
    sessions = sorted({r["session"] for r in recs})
    smap = {s: i for i, s in enumerate(sessions)}   # order kept: fork_of may point to an earlier session
    t0 = {}
    for r in recs:
        t0[r["session"]] = min(t0.get(r["session"], r["t_start"]), r["t_start"])
    recs = sorted(recs, key=lambda r: (smap[r["session"]], r["call_id"]))   # recorder order: parents first
    cmap = {r["call_id"]: i for i, r in enumerate(recs)}
    hmap, out = {}, []
    for r in recs:
        o = {k: r[k] for k in KEEP if k in r}
        o["call_id"] = cmap[r["call_id"]]
        o["session"] = smap[r["session"]]
        for k in ("parent_call", "fork_of"):
            if o.get(k) is not None:
                o[k] = cmap[o[k]]
        for k in ("t_start", "t_end"):
            o[k] = round(r[k] - t0[r["session"]], 2)
        hs = []
        for h in r["block_hashes"]:
            if h not in hmap:
                hmap[h] = rekey(key, h)
            hs.append(hmap[h])
        o["block_hashes"] = hs
        out.append(o)
    if len(set(hmap.values())) != len(hmap):
        sys.exit("hash collision after re-keying: use a different key")
    # parents must still come before children for the replay and the fork-tree code
    for o in out:
        for k in ("parent_call", "fork_of"):
            if o.get(k) is not None and o[k] >= o["call_id"]:
                sys.exit(f"call {o['call_id']}: {k} points forward after renumbering")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    key = os.environ.get("AGENTFORK_KEY", "").encode()
    if len(key) < 16:
        sys.exit("set AGENTFORK_KEY (16+ characters) in the environment; it must not be committed")
    recs = [json.loads(l) for l in open(a.trace) if l.strip()]
    out = anonymize(recs, key)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        for o in out:
            f.write(json.dumps(o, separators=(",", ":")) + "\n")
    meta = {"schema": SCHEMA, "calls": len(out), "sessions": len({o["session"] for o in out}),
            "fields": list(KEEP), "hash": "HMAC-SHA256(secret key, recorder block hash)[:64 bits]",
            "times": "seconds since the session's first call, 10 ms resolution"}
    json.dump(meta, open(a.out.replace(".jsonl", "_meta.json"), "w"), indent=2)
    print(f"wrote {a.out}: {len(out)} calls, {meta['sessions']} sessions")
    if a.verify:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from agentfork_characterize import characterize
        x, y = characterize(recs), characterize(out)
        bad = [k for k in x if k != "per_session" and x[k] != y[k]]
        if bad:
            sys.exit(f"verify FAILED: {bad} differ between raw and release copy")
        print("verify ok: every characterization number is identical on the release copy")


if __name__ == "__main__":
    main()
