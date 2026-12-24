"""
bench/fork_answers.py: do forks still give the same answers when their shared prefix is read
from INT8 / INT4? Client for a running SGLang server (Phase 5.3).

Workload: G groups. Each group shares one long context (a list of ~240 synthetic reservoir
facts, ~6K tokens) and fans out into F forks, each asking about a different fact. One warm-up
request per group puts the context in the radix cache, then all G*F forks are sent at once so
they decode together and share the cached prefix slots (what the forkquant backend groups on).
Two styles: "short" (the number only, 24 tokens) and "long" (two sentences then the number,
160 tokens: longer decodes are where small numeric changes show up as divergence).

Greedy decoding (temperature 0). Each answer is checked against the fact; outputs are saved so
analysis/forkquant_report.py can compare them with the stock backend's outputs.

  python bench/fork_answers.py --url http://127.0.0.1:30000 --label int8 --out results/x.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

RIVERS = ["Colorado", "Gila", "Green", "San Juan", "Yampa", "Gunnison", "Dolores", "Virgin"]
NAMES = ["Alvarez", "Begay", "Chen", "Dubois", "Eriksen", "Fofanah", "Gupta", "Haddad", "Ito",
         "Jovanovic", "Kowalski", "Lindqvist", "Mensah", "Nakamura", "Okafor", "Petrov"]


def make_group(gid: int, n_facts: int, n_forks: int, rng: random.Random):
    facts = []
    for i in range(n_facts):
        rid = f"R{gid}{i:03d}"
        facts.append({"id": rid, "river": rng.choice(RIVERS), "af": rng.randrange(1000, 99999),
                      "op": rng.choice(NAMES), "year": rng.randrange(1905, 2020)})
    doc = "Basin ledger, group %d. Each line is one reservoir.\n" % gid + "\n".join(
        f"Reservoir {f['id']} on the {f['river']} River holds {f['af']} acre-feet, was built in "
        f"{f['year']} and is operated by the {f['op']} district." for f in facts)
    asked = rng.sample(facts, n_forks + 1)          # +1: the warm-up question
    return doc, asked


def question(f, style):
    if style == "short":
        return f"How many acre-feet does reservoir {f['id']} hold? Reply with the number only."
    return (f"Describe reservoir {f['id']} in two sentences (river, year, operator), then give how "
            f"many acre-feet it holds as the last number.")


def call(url, doc, q, max_tokens):
    body = {"model": "default", "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": doc}, {"role": "user", "content": q}]}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        out = json.loads(r.read())
    return out["choices"][0]["message"]["content"], out["usage"]["completion_tokens"], time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", type=int, default=4)
    ap.add_argument("--forks", type=int, default=16)
    ap.add_argument("--facts", type=int, default=240)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    groups = [make_group(g, args.facts, args.forks, rng) for g in range(args.groups)]
    rows, summary = [], {"label": args.label, "groups": args.groups, "forks": args.forks}
    for style, max_tokens in (("short", 24), ("long", 160)):
        for doc, asked in groups:                   # warm the radix cache, one group at a time
            call(args.url, doc, question(asked[-1], style), 8)
        jobs = [(g, j, f) for g, (doc, asked) in enumerate(groups) for j, f in enumerate(asked[:-1])]
        t0 = time.time()
        with ThreadPoolExecutor(len(jobs)) as ex:
            res = list(ex.map(lambda x: call(args.url, groups[x[0]][0], question(x[2], style), max_tokens), jobs))
        wall = time.time() - t0
        toks = 0
        for (g, j, f), (text, n, lat) in zip(jobs, res):
            nums = re.findall(r"\d[\d,]*", text)
            last = int(nums[-1].replace(",", "")) if nums else None
            rows.append({"style": style, "group": g, "fork": j, "id": f["id"], "expected": f["af"],
                         "text": text, "correct": last == f["af"], "tokens": n, "latency_s": lat})
            toks += n
        sr = [r for r in rows if r["style"] == style]
        summary[style] = {"accuracy": sum(r["correct"] for r in sr) / len(sr), "wall_s": wall,
                          "output_tokens": toks, "output_tok_per_s": toks / wall,
                          "mean_latency_s": sum(r["latency_s"] for r in sr) / len(sr)}
        print(json.dumps({"style": style, **summary[style]}), flush=True)
    json.dump({"summary": summary, "rows": rows}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
