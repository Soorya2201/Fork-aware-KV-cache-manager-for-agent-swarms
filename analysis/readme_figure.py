"""Draw the README figure: simulator hit rate vs KV pool (left) and the SGLang GPU replay (right).

Both panels use only aggregate numbers. The inputs live in the private data repository:
    python analysis/readme_figure.py --sim private/results/sim/carc_v100.jsonl \
        --gpu private/carc_runs/20261213_0145/results --out docs/figures/headline.png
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
GPU = [  # file glob, label, bar color
    ("replay_radix_cap_*.json", "LRU (SGLang default)", GRAY),
    ("policy_slru_*.json", "SLRU (SGLang)", GRAY),
    ("policy_continuum_*.json", "Continuum-style TTL", GRAY),
    ("policy_ttl_*.json", "TTL 69 s", GRAY),
    ("policy_lfu_*.json", "LFU (SGLang)", GRAY),
    ("policy_fadistaware_*.json", "Ours: fork-aware", AQUA),
    ("policy_distaware_*.json", "Ours: distribution-aware", BLUE),
]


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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1, 1.05]})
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

    labels, vals, colors, p50 = [], [], [], []
    for pat, label, color in GPU:
        f = sorted(glob.glob(os.path.join(a.gpu, pat)))
        if not f:
            continue
        s = json.load(open(f[-1]))["summary"]
        labels.append(label)
        vals.append(100 * s["cached_token_frac"])
        p50.append(s["ttft_p50_s"])
        colors.append(color)
    y = range(len(labels))
    ax2.barh(y, vals, color=colors, height=0.62, edgecolor="white", linewidth=2)
    for i, (v, t) in enumerate(zip(vals, p50)):
        ax2.text(v + 0.8, i, f"{v:.1f}%   TTFT p50 {t * 1000:.0f} ms", va="center", fontsize=8.5, color=INK)
    ax2.set_yticks(list(y), labels, fontsize=9)
    ax2.set_xlim(0, max(vals) * 1.6)
    ax2.set_xlabel("Prompt tokens served from cache (%)", color=MUTED)
    ax2.set_title("(b) Real SGLang, A40, Qwen2.5-7B, 20K-token pool (1 replay)",
                  fontsize=10, color=INK, loc="left")
    style(ax2)
    ax2.grid(axis="y", visible=False)

    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=160)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
