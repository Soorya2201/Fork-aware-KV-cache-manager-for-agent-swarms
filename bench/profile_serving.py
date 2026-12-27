"""
bench/profile_serving.py: where a decode step's GPU time goes inside SGLang, and how decode
throughput scales with the number of forks (E6). Client for a running server.

Workload: the bench/fork_answers.py contexts (G groups, each one ~6K-token shared context) with F
forks per group, long answers (max_tokens 160, greedy).

  1. sweep: for each F in --forks (default 4,16,32): warm the radix cache with one request per
     group, then send all G*F forks at once and measure output tokens / s (no profiler running).
  2. profile: at F = --profile-forks, once every fork is decoding (sglang:num_running_reqs from
     /metrics), ask the server for a torch.profiler trace of --steps forward steps
     (POST /start_profile, SGLang stops it by itself). analysis/profile_report.py splits the
     trace's GPU kernel time into attention / GEMM / norm+activation / other per step.

  python bench/profile_serving.py --url http://127.0.0.1:30000 --label fq8 --out results/x.json \
      --trace-dir results/profile_raw/serving_fq8
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from fork_answers import call, make_group, question


def running(url):
    try:
        with urllib.request.urlopen(url + "/metrics", timeout=5) as r:
            for line in r.read().decode().splitlines():
                m = re.match(r"^sglang:num_running_reqs(\{[^}]*\})? ([0-9.e+]+)", line)
                if m:
                    return float(m.group(2))
    except OSError:
        pass
    return None


def post(url, path, body):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read().decode()


def run_forks(url, groups, F, max_tokens, on_running=None):
    for doc, asked in groups:
        call(url, doc, question(asked[-1], "long"), 8)
    jobs = [(g, f) for g, (doc, asked) in enumerate(groups) for f in asked[:F]]
    done = threading.Event()
    if on_running:
        def watch():
            t0 = time.time()
            while not done.is_set() and time.time() - t0 < 120:
                n = running(url)
                if n is not None and n >= 0.9 * len(jobs):
                    on_running(n)
                    return
                time.sleep(0.2)
            on_running(None)          # metrics unavailable: profile anyway, after the wait
        threading.Thread(target=watch, daemon=True).start()
    t0 = time.time()
    with ThreadPoolExecutor(len(jobs)) as ex:
        res = list(ex.map(lambda x: call(url, groups[x[0]][0], question(x[1], "long"), max_tokens), jobs))
    done.set()
    wall = time.time() - t0
    toks = sum(n for _, n, _ in res)
    return {"forks": F, "requests": len(jobs), "wall_s": wall, "output_tokens": toks,
            "output_tok_per_s": toks / wall, "mean_latency_s": sum(l for _, _, l in res) / len(res)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--groups", type=int, default=4)
    ap.add_argument("--forks", default="4,16,32")
    ap.add_argument("--profile-forks", type=int, default=16)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    fl = [int(x) for x in args.forks.split(",")]
    rng = random.Random(args.seed)
    groups = [make_group(g, 240, max(fl + [args.profile_forks]), rng) for g in range(args.groups)]
    out = {"label": args.label, "groups": args.groups, "sweep": [], "profile": None}
    for F in fl:
        r = run_forks(args.url, groups, F, args.max_tokens)
        out["sweep"].append(r)
        print(json.dumps(r), flush=True)
    os.makedirs(args.trace_dir, exist_ok=True)
    trace_dir = os.path.abspath(args.trace_dir)
    started = {}

    def start(n):
        started["running_at_start"] = n
        started["t"] = time.time()
        try:
            post(args.url, "/start_profile", {"output_dir": trace_dir, "num_steps": args.steps,
                                              "activities": ["CPU", "GPU"], "profile_prefix": args.label})
            started["ok"] = True
        except OSError as e:
            started["error"] = str(e)
    r = run_forks(args.url, groups, args.profile_forks, args.max_tokens, on_running=start)
    time.sleep(5)                                       # trace export finishes after the steps
    traces = sorted(glob.glob(os.path.join(trace_dir, "*.trace.json.gz")), key=os.path.getmtime)
    out["profile"] = {**r, **started, "steps": args.steps, "trace": traces[-1] if traces else None,
                      "note": "throughput of this run includes profiler overhead"}
    print(json.dumps(out["profile"]), flush=True)
    json.dump(out, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
