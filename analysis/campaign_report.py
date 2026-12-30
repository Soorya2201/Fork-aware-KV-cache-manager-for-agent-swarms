"""
analysis/campaign_report.py: the E1 eviction campaign (docs/EXPERIMENTS.md), one replay per job.

Inputs: results/campaign/<policy>_r<rep>_<job>.json (+ metrics_before_/metrics_after_ files).

1. Validity, per replay (fixed before the data):
   V1 complete: every trace call answered (1190 for the V100 trace).
   V2 alone: the server's own counters moved by exactly what this replay sent
      (sglang:num_requests_total, sglang:prompt_tokens_total, after - before, within 1%).
      Run 20261213_0145 fails this check: its servers counted 2380-2439 requests for a 1190-call
      replay. A replay failing V1 or V2 is dropped from everything below.
2. Per policy: mean and 95% t-interval over the valid repeats.
3. Hypotheses: the rules in docs/EXPERIMENTS.md. "A beats B" needs the 95% Welch interval of
   (A - B) to exclude 0 AND the stated margin on the means; with fewer than 2 valid repeats on
   either side the verdict is NO DATA.

  python analysis/campaign_report.py --results results          # report
  python analysis/campaign_report.py --results results --gate   # stage-0 gate (exit 1 = stop)
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

ORACLE_CAP = 0.368            # forkcache-sim Belady oracle, 1.07 GB pool, 20 seeds (README)
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 8: 2.306, 10: 2.228}
STAGE0 = ("lru", "radix", "noradix")
SOTA = ("lru", "lfu", "slru", "continuum", "ttl")


def t95(df):
    return T95.get(df, 1.96 if df > 10 else T95[min(T95, key=lambda k: abs(k - df))])


def metric(path, name):
    try:
        for line in open(path):
            m = re.match(rf"^sglang:{name}(\{{[^}}]*\}})? ([0-9.e+]+)", line)
            if m:
                return float(m.group(2))
    except OSError:
        pass
    return None


def check(path):
    """(valid, reason, summary) for one replay result file."""
    d = json.load(open(path))
    calls = d["calls"]
    ok_calls = [c for c in calls if c.get("ttft_s") is not None]
    base = os.path.basename(path)[:-5]
    folder = os.path.dirname(path)
    sent_req = len(ok_calls)
    sent_tok = sum(c.get("server_prompt_tokens") or 0 for c in ok_calls)
    why = []
    if sent_req < len(calls) or len(calls) == 0:
        why.append(f"V1: {len(calls) - sent_req} of {len(calls)} calls unanswered")
    b, a = (os.path.join(folder, f"metrics_{w}_{base}.txt") for w in ("before", "after"))
    dr = [metric(a, "num_requests_total"), metric(b, "num_requests_total")]
    dt = [metric(a, "prompt_tokens_total"), metric(b, "prompt_tokens_total")]
    if None in dr or None in dt:
        why.append("V2: server metrics missing")
    else:
        req, tok = dr[0] - dr[1], dt[0] - dt[1]
        if abs(req - sent_req) > 0.01 * sent_req or abs(tok - sent_tok) > 0.01 * max(sent_tok, 1):
            why.append(f"V2: server saw {req:.0f} requests / {tok:.0f} prompt tokens, replay sent "
                       f"{sent_req} / {sent_tok}")
    return (not why), "; ".join(why) or "ok", d["summary"]


def collect(R, sub="campaign"):
    runs = defaultdict(list)       # policy -> [(rep, job, summary)]
    rows = []
    for p in sorted(glob.glob(f"{R}/{sub}/*_r*_*.json")):
        m = re.match(r"(\w+?)_r(\d+)_(\d+)\.json$", os.path.basename(p))
        if not m:
            continue
        try:                       # keep_* / thresholds_* are the policies' decision logs, not replays
            d = json.load(open(p))
        except (OSError, ValueError):
            d = None
        if not isinstance(d, dict) or "calls" not in d:
            continue
        valid, why, s = check(p)
        rows.append((m.group(1), int(m.group(2)), m.group(3), valid, why, s))
        if valid:
            runs[m.group(1)].append(s)
    for p in sorted(glob.glob(f"{R}/{sub}/*_r*_*.json.invalid")):
        m = re.match(r"(\w+?)_r(\d+)_(\d+)\.json\.invalid$", os.path.basename(p))
        if m:
            rows.append((m.group(1), int(m.group(2)), m.group(3), False, "server died or was not this job's", None))
    return runs, rows


def stat(xs):
    n = len(xs)
    if n == 0:
        return None
    mu = sum(xs) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1)) if n > 1 else float("nan")
    half = t95(n - 1) * sd / math.sqrt(n) if n > 1 else float("nan")
    return {"n": n, "mean": mu, "sd": sd, "ci": half}


def welch(a, b):
    """95% interval of mean(a) - mean(b); None if either side has < 2 values."""
    if len(a) < 2 or len(b) < 2:
        return None
    sa, sb = stat(a), stat(b)
    va, vb = sa["sd"] ** 2 / sa["n"], sb["sd"] ** 2 / sb["n"]
    diff = sa["mean"] - sb["mean"]
    se = math.sqrt(va + vb)
    if se == 0:
        return diff, diff, diff
    df = (va + vb) ** 2 / ((va ** 2 / (sa["n"] - 1) if va else 0) + (vb ** 2 / (sb["n"] - 1) if vb else 0) or 1e-30)
    h = t95(max(1, round(df))) * se
    return diff, diff - h, diff + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--gate", action="store_true")
    args = ap.parse_args()
    runs, rows = collect(args.results)
    out = [f"# E1 eviction campaign ({args.results})", "", "## Validity (V1 complete, V2 alone on its server)", "",
           "| policy | rep | job | valid | check |", "|---|---|---|---|---|"]
    out += [f"| {p} | {r} | {j} | {'yes' if v else 'NO'} | {w} |" for p, r, j, v, w, _ in sorted(rows)]

    if args.gate:
        missing = [p for p in STAGE0 if not runs.get(p)]
        msg = "PASS" if not missing else f"FAIL: no valid stage-0 replay for {', '.join(missing)}"
        out += ["", f"## Stage-0 gate: {msg}"]
        print("\n".join(out))
        os.makedirs(f"{args.results}/campaign", exist_ok=True)
        open(f"{args.results}/campaign/gate.md", "w").write("\n".join(out) + "\n")
        sys.exit(0 if not missing else 1)

    val = lambda p, k: [s[k] for s in runs.get(p, []) if s.get(k) is not None]  # noqa: E731
    out += ["", "## Per policy (mean +- 95% CI over valid repeats)", "",
            "| policy | n | cached token fraction | TTFT P50 (s) | TTFT P90 (s) |", "|---|---:|---:|---:|---:|"]
    for p in sorted(runs):
        cells = []
        for k in ("cached_token_frac", "ttft_p50_s", "ttft_p90_s"):
            s = stat(val(p, k))
            cells.append(f"{s['mean']:.3f} +- {s['ci']:.3f}" if s and s["n"] > 1 else (f"{s['mean']:.3f}" if s else ""))
        out.append(f"| {p} | {len(runs[p])} | " + " | ".join(cells) + " |")

    V = []

    def v(hid, text, ok, ev):
        V.append((hid, text, "NO DATA" if ok is None else ("PASS" if ok else "FAIL"), ev))

    cf = lambda p: val(p, "cached_token_frac")  # noqa: E731
    t50 = lambda p: val(p, "ttft_p50_s")  # noqa: E731
    mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731

    def beats(a, b, margin=0.0, lower_is_better=False):
        w = welch(b, a) if lower_is_better else welch(a, b)
        if w is None:
            return None, ""
        d, lo, hi = w
        return (lo > 0 and d >= margin), f"diff {d:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    x = mean(cf("radix"))
    v("H1", "radix (uncapped) serves >= 25% of prompt tokens from cache", None if x is None else x >= 0.25,
      "" if x is None else f"{x:.3f}")
    xr, xl = mean(cf("radix")), mean(cf("lru"))
    v("H2", "capped LRU <= half of uncapped radix", None if None in (xr, xl) else xl <= 0.5 * xr,
      "" if None in (xr, xl) else f"lru {xl:.3f} vs radix {xr:.3f}")
    ok, ev = beats(t50("radix"), t50("noradix"), lower_is_better=True)
    v("H4", "radix lowers median TTFT vs no-radix (CI excludes 0)", ok, ev)
    s, l = mean(cf("skirental")), mean(cf("lru"))
    v("H5", "skirental within 2 points of LRU", None if None in (s, l) else abs(s - l) <= 0.02,
      "" if None in (s, l) else f"skirental {s:.3f}, lru {l:.3f}")
    ok, ev = beats(cf("distaware"), cf("lru"), 0.05)
    v("H6", "distaware beats LRU by >= 5 points (CI excludes 0)", ok, ev)
    ok, ev = beats(t50("distaware"), t50("lru"), lower_is_better=True)
    v("H6b", "distaware lowers median TTFT vs LRU (CI excludes 0)", ok, ev)
    base = {p: mean(cf(p)) for p in SOTA if cf(p)}
    best = max(base, key=base.get) if base else None
    ours = {p: mean(cf(p)) for p in ("distaware", "fadistaware") if cf(p)}
    top = max(ours, key=ours.get) if ours else None
    if best and top:
        ok, ev = beats(cf(top), cf(best), 0.05)
        v("H11", "our best policy beats the best SOTA baseline by >= 5 points (CI excludes 0)", ok,
          f"{top} vs {best}: {ev}")
        ok, ev = beats(t50(top), t50(best), lower_is_better=True)
        v("H11b", "... and lowers median TTFT (CI excludes 0)", ok, f"{top} vs {best}: {ev}")
    else:
        v("H11", "our best policy beats the best SOTA baseline by >= 5 points", None, "")
    ok, ev = beats(cf("fadistaware"), cf("distaware"), 0.03)
    v("H12", "fadistaware >= distaware + 3 points (CI excludes 0)", ok, ev)
    d = mean(cf("distaware"))
    v("H13", f"clean distaware does not beat the simulator's oracle ({ORACLE_CAP:.3f} + 0.02)",
      None if d is None else d <= ORACLE_CAP + 0.02, "" if d is None else f"distaware {d:.3f}")
    halves = {p: stat(cf(p))["ci"] for p in runs if len(cf(p)) > 1}
    v("H14", "repeats agree: 95% CI half-width of cached fraction <= 0.01 for every policy",
      None if not halves else max(halves.values()) <= 0.01,
      ", ".join(f"{p} {h:.4f}" for p, h in sorted(halves.items())))

    out += ["", "## Hypotheses (rules fixed in docs/EXPERIMENTS.md before the run)", "",
            "| id | hypothesis | verdict | evidence |", "|---|---|---|---|"]
    out += [f"| {a} | {b} | **{c}** | {e} |" for a, b, c, e in V]
    text = "\n".join(out) + "\n"
    print(text)
    os.makedirs(f"{args.results}/campaign", exist_ok=True)
    open(f"{args.results}/campaign/report.md", "w").write(text)


if __name__ == "__main__":
    main()
