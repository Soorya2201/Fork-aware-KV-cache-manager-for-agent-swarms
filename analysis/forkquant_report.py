"""
analysis/forkquant_report.py: one table for Phase 5.3 (low-bit shared-prefix attention).

Reads, for one Slurm job:
  results/kernel_quant_<gpu>_<job>_<dtype>.json      kernel benchmark (bench_quant_cascade.py)
  results/forkquant_answers_<label>_<job>.json        answers per server (bench/fork_answers.py)
  results/forkquant_stats_<label>_<job>.txt           last "[forkquant] {...}" line of the log

Hypotheses (numbered, with the prediction made before the run):
  Q1  INT8 prefix: >= 1.3x faster than FlashInfer cascade FP16 once the prefix is >= 16K tokens
      (half the bytes; decode attention is memory bound).
  Q2  INT4 prefix: faster than INT8 at the same shapes (a further ~1.8x fewer bytes).
  Q3  INT8 keeps answers: accuracy within 1 point of the stock backend, and as many identical
      outputs as two runs of the stock backend agree with each other (the noise floor).
  Q4  INT4 changes answers: identical-output rate clearly below the noise floor.
  Q5  The kernel is used: >= 90% of decode requests in the answers run went through a group.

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
    out = f"{R}/forkquant_report_{J}.md"
    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
