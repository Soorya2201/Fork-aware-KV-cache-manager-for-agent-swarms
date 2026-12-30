"""
analysis/followup_report.py: E7 (pool-size sweep) and E8 (second workload) of docs/EXPERIMENTS.md.

Inputs: results/followup/<cond>/<policy>_r<rep>_<job>.json, written by slurm/campaign_followup.sh.
The validity checks (V1 complete, V2 alone on its server), the per-policy 95% t-intervals and the
Welch rule for "A beats B" are those of analysis/campaign_report.py, imported unchanged.

SIM holds the simulator's predictions, computed before any of these jobs ran
(forkcache-sim --mode budget --concurrency 2 --seeds 10, A40 prefill curve, pools in tokens x
57,344 bytes; outputs in the private repo, results/sim_followup/). The simulator has no LFU.

  python analysis/followup_report.py --results results
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from campaign_report import collect, stat, welch  # noqa: E402

# cond -> (trace, pool tokens, {policy: simulator cached fraction})
SIM = {
    "e7_v100_10000": ("V100 trace", 10000, {"lru": .036, "ttl": .037, "distaware": .087, "fadistaware": .169, "oracle": .265}),
    "e7_v100_40000": ("V100 trace", 40000, {"lru": .332, "ttl": .333, "distaware": .357, "fadistaware": .366, "oracle": .371}),
    "e8_7b_10000":   ("7B trace", 10000, {"lru": .089, "ttl": .088, "distaware": .134, "fadistaware": .243, "oracle": .316}),
    "e8_7b_20000":   ("7B trace", 20000, {"lru": .175, "ttl": .177, "distaware": .285, "fadistaware": .451, "oracle": .472}),
    "e8_7b_uncapped": ("7B trace", None, {"radix": .475}),
}
E1_RADIX = 0.367          # uncapped radix on the V100 trace, E1 (README)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    R = {}
    out = ["# E7 / E8 follow-up campaign", "", "## Validity (V1 complete, V2 alone on its server)", "",
           "| condition | policy | rep | job | valid | check |", "|---|---|---|---|---|---|"]
    for cond in SIM:
        runs, rows = collect(a.results, f"followup/{cond}")
        R[cond] = runs
        out += [f"| {cond} | {p} | {r} | {j} | {'yes' if v else 'NO'} | {w} |" for p, r, j, v, w, _ in sorted(rows)]

    def val(cond, p, k="cached_token_frac"):
        return [s[k] for s in R[cond].get(p, []) if s.get(k) is not None]

    out += ["", "## Per condition and policy (mean +- 95% CI over valid repeats; simulator prediction)", "",
            "| condition | policy | n | cached fraction | simulator | TTFT P50 (s) |", "|---|---|---:|---:|---:|---:|"]
    for cond, (tr, pool, sim) in SIM.items():
        for p in sorted(set(R[cond]) | set(sim) - {"oracle"}):
            s, t = stat(val(cond, p)), stat(val(cond, p, "ttft_p50_s"))
            f = lambda x: "" if not x else (f"{x['mean']:.3f} +- {x['ci']:.3f}" if x["n"] > 1 else f"{x['mean']:.3f}")  # noqa: E731
            out.append(f"| {cond} | {p} | {s['n'] if s else 0} | {f(s)} | "
                       f"{sim[p]:.3f} | {f(t)} |" if p in sim else f"| {cond} | {p} | {s['n'] if s else 0} | {f(s)} |  | {f(t)} |")

    V = []

    def v(hid, text, pred, ok, ev):
        V.append((hid, text, pred, "NO DATA" if ok is None else ("PASS" if ok else "FAIL"), ev))

    def beats(cond, x, y, margin, key="cached_token_frac", lower=False):
        w = welch(val(cond, x, key), val(cond, y, key))
        if w is None:
            return None, ""
        d, lo, hi = w
        ok = (hi < 0 and -d >= margin) if lower else (lo > 0 and d >= margin)
        return ok, f"{x} - {y} = {d:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    def mean(cond, p):
        s = stat(val(cond, p))
        return None if not s else s["mean"]

    # H15 simulator fidelity across pools
    errs, miss = [], False
    for cond in ("e7_v100_10000", "e7_v100_40000"):
        for p in ("lru", "distaware", "fadistaware"):
            m = mean(cond, p)
            if m is None:
                miss = True
            else:
                errs.append((cond, p, m - SIM[cond][2][p]))
    v("H15", "E7: simulator within 3 points of real for lru, distaware, fadistaware at 10K and 40K", "PASS",
      None if miss else all(abs(e) <= 0.03 for _, _, e in errs),
      "; ".join(f"{c[-5:]} {p} {e:+.3f}" for c, p, e in errs))
    ok, ev = beats("e7_v100_10000", "fadistaware", "lru", 0.05)
    v("H16", "E7 10K: fadistaware beats LRU by >= 5 points (CI excludes 0)", "PASS", ok, ev)
    ok, ev = beats("e7_v100_10000", "fadistaware", "lfu", 0.05)
    v("H17", "E7 10K: fadistaware beats LFU by >= 5 points (CI excludes 0)", "FAIL (LFU tied us at 20K in E1)", ok, ev)
    ms = {p: mean("e7_v100_40000", p) for p in ("lru", "lfu", "ttl", "distaware", "fadistaware")}
    v("H18", f"E7 40K: every policy within 4 points of uncapped radix ({E1_RADIX:.3f})", "PASS",
      None if None in ms.values() else all(E1_RADIX - m <= 0.04 for m in ms.values()),
      ", ".join(f"{p} {m:.3f}" for p, m in ms.items() if m is not None))
    ok, ev = beats("e8_7b_20000", "fadistaware", "lru", 0.20)
    v("H19", "E8 20K: fadistaware beats LRU by >= 20 points on the 7B trace (CI excludes 0)", "PASS", ok, ev)
    r10, e10 = beats("e8_7b_10000", "fadistaware", "lfu", 0.05)
    r20, e20 = beats("e8_7b_20000", "fadistaware", "lfu", 0.05)
    v("H20", "E8: fadistaware beats LFU by >= 5 points at 10K or 20K on the 7B trace (CI excludes 0)",
      "FAIL (LFU is strong on E1)", None if r10 is None and r20 is None else bool(r10 or r20), f"10K: {e10}; 20K: {e20}")
    m = mean("e8_7b_20000", "ttl")
    v("H21", "E8 20K: real TTL exceeds the simulator's TTL by > 5 points (E1's TTL gap is systematic)", "PASS",
      None if m is None else m - SIM["e8_7b_20000"][2]["ttl"] > 0.05,
      "" if m is None else f"real {m:.3f} vs simulator {SIM['e8_7b_20000'][2]['ttl']:.3f}")
    m = mean("e8_7b_uncapped", "radix")
    v("H22", "E8: uncapped radix on the 7B trace within 2 points of the simulator's unbounded cache (0.475)", "PASS",
      None if m is None else abs(m - 0.475) <= 0.02, "" if m is None else f"real {m:.3f}")
    ok, ev = beats("e7_v100_10000", "fadistaware", "lru", 0.0, key="ttft_p50_s", lower=True)
    v("H23", "E7 10K: fadistaware lowers median TTFT vs LRU (CI excludes 0)", "PASS", ok, ev)

    out += ["", "## Hypotheses (pre-registered in docs/EXPERIMENTS.md, E7/E8)", "",
            "| id | hypothesis | predicted | verdict | evidence |", "|---|---|---|---|---|"]
    out += [f"| {h} | {t} | {p} | {r} | {e} |" for h, t, p, r, e in V]
    txt = "\n".join(out) + "\n"
    print(txt)
    path = a.out or f"{a.results}/followup/report.md"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write(txt)


if __name__ == "__main__":
    main()
