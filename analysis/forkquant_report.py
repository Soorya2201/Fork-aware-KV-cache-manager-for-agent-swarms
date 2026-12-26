"""
analysis/forkquant_report.py: one table for Phase 5.3 (low-bit shared-prefix attention).

Reads, for one Slurm job:
  results/kernel_quant_<gpu>_<job>_<dtype>.json      kernel benchmark (bench_quant_cascade.py)
  results/forkquant_answers_<label>_<job>.json        answers per server (bench/fork_answers.py)
  results/forkquant_stats_<label>_<job>.txt           last "[forkquant] {...}" line of the log

Hypotheses: E2 in docs/EXPERIMENTS.md (Q1-Q9, rules fixed before the run); the verdicts are
computed at the end of this report.

  python analysis/forkquant_report.py --job 12345 [--results results]
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import os

LABELS = ["triton_a", "triton_b", "fq16", "fq8", "fq4"]


def load(path):
    try:
        return json.load(open(path))
    except (OSError, json.JSONDecodeError):
        return None


def compare(a, b):
    """Fraction of identical outputs and mean common-prefix length (chars) between two runs."""
    key = lambda r: (r["style"], r["group"], r["fork"])  # noqa: E731
    bm = {key(r): r for r in b["rows"]}
    same, pref, n = 0, 0, 0
    for r in a["rows"]:
        o = bm.get(key(r))
        if o is None:
            continue
        n += 1
        same += r["text"] == o["text"]
        i = 0
        while i < min(len(r["text"]), len(o["text"])) and r["text"][i] == o["text"][i]:
            i += 1
        pref += i
    return (same / n if n else float("nan")), (pref / n if n else float("nan")), n


def verdicts(R, J, runs):
    """E2 hypotheses (docs/EXPERIMENTS.md). Kernel ones use the float16 benchmark file."""
    V = []
    v = lambda h, t, ok, e: V.append(f"| {h} | {t} | **{'NO DATA' if ok is None else ('PASS' if ok else 'FAIL')}** | {e} |")  # noqa: E731
    k = next(iter(sorted(glob.glob(f"{R}/kernel_quant_*_{J}_float16.json"))), None)
    rows = (load(k) or {}).get("rows", []) if k else []
    ratio = lambda r, a, b: r[b + "_ms"] / r[a + "_ms"] if a + "_ms" in r and b + "_ms" in r else None  # noqa: E731
    pm = [(r["ours_int8_prefix_MB"] / r["ours_fp16_prefix_MB"], r["ours_int4_prefix_MB"] / r["ours_fp16_prefix_MB"])
          for r in rows if all(f"ours_{b}_prefix_MB" in r for b in ("fp16", "int8", "int4"))]
    v("Q1", "prefix bytes: INT8 <= 0.53x FP16 and INT4 <= 0.30x", None if not pm else
      all(a <= 0.53 and b <= 0.30 for a, b in pm), ", ".join(f"{a:.3f}/{b:.3f}" for a, b in pm))
    s8 = [x for r in rows if (x := ratio(r, "ours_int8", "fi_cascade_fp16")) is not None]
    v("Q2", "INT8 at least as fast as FlashInfer cascade FP16 on >= 4 of 7 shapes",
      None if len(s8) < 7 else sum(x >= 1.0 for x in s8) >= 4, ", ".join(f"{x:.2f}x" for x in s8))
    s48 = [x for r in rows if (x := ratio(r, "ours_int4", "fi_cascade_fp8")) is not None]
    v("Q3", "INT4 beats FlashInfer cascade FP8 (its own low-bit path) on >= 1 shape",
      None if not s48 else any(x > 1.0 for x in s48), ", ".join(f"{x:.2f}x" for x in s48))
    s44 = [x for r in rows if (x := ratio(r, "ours_int4", "ours_int8")) is not None]
    v("Q4", "INT4 faster than INT8 on >= 5 of 7 shapes", None if len(s44) < 7 else sum(x > 1.0 for x in s44) >= 5,
      ", ".join(f"{x:.2f}x" for x in s44))
    e8 = [r["ours_int8_rel_err"] for r in rows if "ours_int8_rel_err" in r]
    e4 = [r["ours_int4_rel_err"] for r in rows if "ours_int4_rel_err" in r]
    v("Q5", "kernel error vs FP32 (synthetic, outlier key channels): INT8 <= 1e-2, INT4 <= 0.15",
      None if not e8 or not e4 else max(e8) <= 1e-2 and max(e4) <= 0.15,
      f"max INT8 {max(e8):.2e}, INT4 {max(e4):.2e}" if e8 and e4 else "")
    base, ctl = runs.get("triton_a"), runs.get("triton_b")
    def ident(d):
        return compare(d, base)[0] if d and base else None
    floor = ident(ctl)
    acc = lambda d: sum(r["correct"] for r in d["rows"]) / len(d["rows"]) if d else None  # noqa: E731
    for hid, lb, txt in (("Q6", "fq8", "INT8 keeps answers"), ("Q6b", "fq16", "our kernel on FP16 keeps answers")):
        i, a0, a1 = ident(runs.get(lb)), acc(base), acc(runs.get(lb))
        v(hid, f"{txt}: identical rate >= noise floor - 5 points and accuracy within 1 point",
          None if None in (i, floor, a0, a1) else i >= floor - 0.05 and abs(a1 - a0) <= 0.01,
          "" if None in (i, floor, a0, a1) else f"identical {i:.1%} (floor {floor:.1%}), accuracy {a1:.1%} vs {a0:.1%}")
    i4 = ident(runs.get("fq4"))
    v("Q7", "INT4 changes answers: identical rate < noise floor - 5 points",
      None if None in (i4, floor) else i4 < floor - 0.05, "" if None in (i4, floor) else f"{i4:.1%} vs floor {floor:.1%}")
    fr = []
    for lb in ("fq16", "fq8", "fq4"):
        try:
            s = open(f"{R}/forkquant_stats_{lb}_{J}.txt").read()
            d = ast.literal_eval(s.split("[forkquant] ", 1)[1])
            fr.append(d["grouped_reqs"] / max(d["reqs"], 1))
        except (OSError, ValueError, SyntaxError, IndexError, KeyError):
            pass
    v("Q8", "the kernel is used: >= 90% of decode requests went through a fork group",
      None if len(fr) < 3 else min(fr) >= 0.9, ", ".join(f"{x:.0%}" for x in fr))
    return ["", "## Hypotheses (docs/EXPERIMENTS.md, E2)", "", "| id | hypothesis | verdict | evidence |",
            "|---|---|---|---|"] + V + ["", "Q9 (roofline model error) is in results/roofline_vs_measured_*.md."]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    R, J = args.results, args.job
    lines = [f"# Phase 5.3: low-bit shared-prefix attention (job {J})", ""]

    for path in sorted(glob.glob(f"{R}/kernel_quant_*_{J}_*.json")):
        d = load(path)
        if not d:
            continue
        lines += [f"## Kernel: {d['gpu']}, {os.path.basename(path)}", "",
                  f"versions: {d.get('versions')}", "",
                  "| G | F | P | S | method | ms | speedup vs FI cascade fp16 | prefix+suffix MB | rel err |",
                  "|---|---|---|---|---|---:|---:|---:|---:|"]
        for r in d["rows"]:
            for m in ("fi_decode_fp16", "fi_cascade_fp16", "fi_cascade_fp8", "ours_fp16", "ours_int8", "ours_int4"):
                if m + "_ms" in r:
                    sp = r.get(m + "_speedup_vs_fi_cascade")
                    lines.append(f"| {r['G']} | {r['F']} | {r['P']} | {r['S']} | {m} | {r[m + '_ms']:.3f} | "
                                 f"{'' if sp is None else f'{sp:.2f}x'} | {r.get(m + '_kv_MB', float('nan')):.1f} | "
                                 f"{r.get(m + '_rel_err', float('nan')):.2e} |")
                elif m + "_error" in r:
                    lines.append(f"| {r['G']} | {r['F']} | {r['P']} | {r['S']} | {m} | error: {r[m + '_error'][:80]} | | | |")
        lines.append("")

    runs = {lb: load(f"{R}/forkquant_answers_{lb}_{J}.json") for lb in LABELS}
    base = runs.get("triton_a")
    lines += ["## Answers (Qwen2.5-7B, greedy)", "",
              "| server | style | accuracy | identical to triton_a | mean common prefix (chars) | output tok/s | grouped reqs |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for lb, d in runs.items():
        if not d:
            lines.append(f"| {lb} | missing | | | | | |")
            continue
        st = ""
        try:
            s = open(f"{R}/forkquant_stats_{lb}_{J}.txt").read().strip()
            s = ast.literal_eval(s.split("[forkquant] ", 1)[1]) if "[forkquant] " in s else None
            if s and s.get("reqs"):
                st = f"{s['grouped_reqs'] / s['reqs']:.0%}"
        except (OSError, ValueError, SyntaxError, IndexError):
            pass
        for style in ("short", "long"):
            sub = {"rows": [r for r in d["rows"] if r["style"] == style]}
            same, pref, _ = compare(sub, {"rows": [r for r in base["rows"] if r["style"] == style]}) if base else (float("nan"),) * 3
            sm = d["summary"][style]
            lines.append(f"| {lb} | {style} | {sm['accuracy']:.1%} | {same:.1%} | {pref:.0f} | "
                         f"{sm['output_tok_per_s']:.0f} | {st} |")
    lines += ["", "triton_b vs triton_a is the noise floor: two runs of the stock backend with identical "
              "settings (batching order changes floating-point sums)."]
    lines += verdicts(R, J, runs)
    out = f"{R}/forkquant_report_{J}.md"
    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
