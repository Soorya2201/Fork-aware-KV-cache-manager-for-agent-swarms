"""Draw the README figure: simulator hit rate vs KV pool (left) and the SGLang GPU replay (right).

Both panels use only aggregate numbers. The inputs live in the private data repository:
    python analysis/readme_figure.py --sim private/results/sim/carc_v100.jsonl \
        --gpu private/carc_runs/20261229_0847/results --out docs/figures/headline.png
Panel (b) reads the E1 campaign replays (results/campaign/<policy>_r<rep>_<job>.json) and plots
the mean and 95% CI over repeats.
"""
import argparse
import glob
import json
import math
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, AQUA, ORANGE, GRAY = "#2a78d6", "#1baf7a", "#eb6834", "#9a9893"

SIM = [  # policy, label, color, style
    ("lru", "LRU (SGLang default)", GRAY, "-"),  # Continuum-style overlaps it exactly
    ("continuum_style", "Continuum-style TTL (same as LRU here)", ORANGE, ":"),
    ("dist_aware_agent", "Ours: distribution-aware", BLUE, "-"),
    ("fa_dist_aware_agent", "Ours: fork-aware", AQUA, "-"),
    ("oracle", "Belady oracle", INK, "--"),
]
GPU = [  # campaign policy, label, bar color
    ("lru", "LRU (SGLang default)", GRAY),
    ("skirental", "Ski rental, break-even", GRAY),
    ("slru", "SLRU (SGLang)", GRAY),
    ("continuum", "Continuum-style TTL", GRAY),
    ("ttl", "TTL 69 s", GRAY),
    ("distaware", "Ours: distribution-aware", BLUE),
    ("fadistaware", "Ours: fork-aware", AQUA),
    ("lfu", "LFU (SGLang)", GRAY),
]
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}


def campaign(folder, policy):
    """Summaries of every replay of one policy in the E1 campaign."""
    out = []
    for f in sorted(glob.glob(os.path.join(folder, "campaign", f"{policy}_r*_*.json"))):
        d = json.load(open(f))
        if isinstance(d, dict) and "summary" in d:
            out.append(d["summary"])
    return out


def mean_ci(v):
    if len(v) < 2:
        return st.mean(v), 0.0
    return st.mean(v), T95.get(len(v), 1.96) * st.stdev(v) / math.sqrt(len(v))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--out", default="docs/figures/headline.png")
    a = ap.parse_args()

    rows = [json.loads(line) for line in open(a.sim)]
    rows = [r for r in rows if r["mode"] == "budget"]
    pools = sorted({round(r["pool_gb"], 2) for r in rows})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.05]})
    fig.patch.set_facecolor("white")
    for pol, label, color, ls in SIM:
        m, ci = [], []
        for p in pools:
            v = [100 * r["hit_rate"] for r in rows if r["policy"] == pol and abs(r["pool_gb"] - p) < 0.01]
            m.append(st.mean(v))
            ci.append(1.96 * st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0)
        wide = pol == "lru"
        ax1.errorbar(pools, m, yerr=ci, color=color, ls=ls, lw=5 if wide else 2, marker="o",
                     ms=8 if wide else 5, capsize=3, label=label, zorder=2 if wide else 3)
    n_seeds = len({r["seed"] for r in rows})
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(pools, [f"{p:g}" for p in pools])
    ax1.set_xlabel("KV-cache pool (GB)", color=MUTED)
    ax1.set_ylabel("Prompt tokens served from cache (%)", color=MUTED)
    ax1.set_title(f"(a) Simulator: mean and 95% CI over {n_seeds} replay seeds",
                  fontsize=10, color=INK, loc="left")
    ax1.legend(frameon=False, fontsize=8.5, loc="lower right")
    style(ax1)

    labels, vals, errs, colors, p50, n = [], [], [], [], [], []
    for pol, label, color in GPU:
        runs = campaign(a.gpu, pol)
        if not runs:
            continue
        m, ci = mean_ci([100 * r["cached_token_frac"] for r in runs])
        labels.append(label)
        vals.append(m)
        errs.append(ci)
        p50.append(st.mean(r["ttft_p50_s"] for r in runs))
        colors.append(color)
        n.append(len(runs))
    radix = campaign(a.gpu, "radix")
    y = range(len(labels))
    ax2.barh(y, vals, xerr=errs, color=colors, height=0.62, edgecolor="white", linewidth=2,
             error_kw={"ecolor": INK, "capsize": 3, "lw": 1})
    col = max(max(v + e for v, e in zip(vals, errs)), 100 * st.mean(x["cached_token_frac"] for x in radix) if radix else 0) + 2
    for i, (v, e, t) in enumerate(zip(vals, errs, p50)):   # one text column right of every bar and the reference line
        ax2.text(col, i, f"{v:.1f} ± {e:.1f}%   TTFT p50 {t * 1000:.0f} ms", va="center", fontsize=8.5, color=INK)
    if radix:
        r = 100 * st.mean(x["cached_token_frac"] for x in radix)
        ax2.axvline(r, color=INK, ls="--", lw=1.2)
        ax2.text(r, len(labels) - 0.45, f"uncapped pool {r:.1f}% ", fontsize=8, color=MUTED, va="bottom", ha="right")
    ax2.set_yticks(list(y), labels, fontsize=9)
    ax2.set_xlim(0, col + 26)
    ax2.set_ylim(-0.6, len(labels) + 0.1)
    ax2.set_xlabel("Prompt tokens served from cache (%)", color=MUTED)
    reps = f"{min(n)} replays" if min(n) == max(n) else f"{min(n)}-{max(n)} replays"
    ax2.set_title(f"(b) SGLang on A40, Qwen2.5-7B, 20K-token pool: mean, 95% CI, {reps}",
                  fontsize=10, color=INK, loc="left")
    style(ax2)
    ax2.grid(axis="y", visible=False)

    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=160)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
