"""
analysis/hypotheses.py — check the project's hypotheses against whatever a CARC run produced.

Each hypothesis has its pass rule fixed here, before the data exists. Missing inputs give
NO DATA, never a guess. Runs at the end of every CARC run (slurm/publish.sh), so the verdict
table lands in the data repo next to the results; also runs locally on a pulled run:

  python analysis/hypotheses.py --results private/carc_runs/<stamp>/results --private private

Simulator predictions for the replay (H3, H6) come from private/results/sim/per_call_carc_v100.jsonl:
forkcache-sim, budget mode, seed-0 schedule (identical to the replay's), pools 1.068 GiB
(= the 20,000-token cap) and 40 GiB (uncapped).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

CAP_GB, FULL_GB, BLOCK = 1.068115234375, 40.0, 16
rows: list[tuple[str, str, str, str]] = []   # (id, hypothesis, verdict, evidence)


def newest(pattern: str, job_id: bool = False):
    """Newest file for a pattern whose last '*' is a job id (so replay_radix_* skips replay_radix_cap_*)."""
    head, _, tail = pattern.rpartition("*")
    rx = re.compile(re.escape(os.path.basename(head)) + r"\d+" + re.escape(tail) + "$")
    files = sorted((f for f in glob.glob(pattern) if not job_id or rx.match(os.path.basename(f))),
                   key=os.path.getmtime)
    return files[-1] if files else None


def load(path):
    return json.load(open(path)) if path else None


def verdict(hid, text, ok, evidence):
    rows.append((hid, text, "NO DATA" if ok is None else ("PASS" if ok else "FAIL"), evidence))


def gpu_of(path):
    """GPU name of the job that wrote a result file (logs/gpu_<job>.csv next to results/)."""
    m = re.search(r"_(\d+)\.json$", path or "")
    f = m and os.path.join(os.path.dirname(os.path.abspath(path)), "..", "logs", f"gpu_{m.group(1)}.csv")
    if not f or not os.path.exists(f):
        return None
    lines = [l for l in open(f).read().splitlines() if l.strip()]
    return lines[-1].split(",")[0].strip() if len(lines) > 1 else None


def summ(d, key):
    return None if d is None else d["summary"].get(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--private", default="private")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    R = a.results

    # ---------- infrastructure ----------
    probe = newest(f"{R}/probe_*.txt")
    ptxt = open(probe).read() if probe else ""
    ok_sets = re.findall(r"flags\[(\d)\] (.*?): server OK, 2k-token request ([\d.]+)s", ptxt)
    verdict("I1", "Some SGLang configuration serves Qwen2.5-7B on the CARC GPU",
            None if not probe else bool(ok_sets),
            "; ".join(f"[{i}] {f}: {t}s" for i, f, t in ok_sets) or (ptxt.strip().splitlines()[-1] if ptxt else "no probe file"))
    loaded = re.findall(r"plugin (\w+): server OK, strategy loaded in (\d+)", ptxt)
    verdict("I2", "The skirental/distaware plugin loads inside a live SGLang server",
            None if not probe else (len(loaded) == 2 and all(int(n) > 0 for _, n in loaded)),
            ", ".join(f"{p}: loaded in {n} process(es)" for p, n in loaded) or "plugin lines missing")

    # ---------- replay on real SGLang ----------
    rep = {lab: load(newest(f"{R}/replay_{lab}_*.json", job_id=True)) for lab in ("noradix", "radix", "radix_cap")}
    SOTA = ("lru", "lfu", "slru", "continuum", "ttl")          # SGLang built-ins + Continuum-style TTL
    pol_f = {lab: newest(f"{R}/policy_{lab}_*.json", job_id=True)
             for lab in SOTA + ("skirental", "distaware", "fadistaware")}
    pol = {lab: load(f) for lab, f in pol_f.items()}
    pol_gpu = {lab: gpu_of(f) for lab, f in pol_f.items() if f}
    cf = lambda d: summ(d, "cached_token_frac")
    t50 = lambda d: summ(d, "ttft_p50_s")

    x = cf(rep["radix"])
    verdict("H1", "Agents re-send most of their context: with the radix cache on, >= 25% of prompt "
            "tokens are served from cache (sim predicts 37%)", None if x is None else x >= 0.25,
            f"cached fraction {x:.3f}" if x is not None else "")

    xr, xc = cf(rep["radix"]), cf(rep["radix_cap"]) if rep["radix_cap"] else cf(pol["lru"])
    verdict("H2", "Memory pressure wipes out reuse under LRU: capped-pool cached fraction <= half "
            "of the uncapped one (sim: 9% vs 37%)", None if None in (xr, xc) else xc <= 0.5 * xr,
            f"uncapped {xr:.3f}, capped {xc:.3f}" if None not in (xr, xc) else "")

    tn, tr = t50(rep["noradix"]), t50(rep["radix"])
    verdict("H4", "Reusing KV lowers latency: median TTFT radix < no-radix", None if None in (tn, tr) else tr < tn,
            f"TTFT P50 no-radix {tn:.3f}s, radix {tr:.3f}s" if None not in (tn, tr) else "")

    # simulator vs server, per call
    simf = os.path.join(a.private, "results/sim/per_call_carc_v100.jsonl")
    sim = defaultdict(dict)
    for f in (simf, simf.replace(".jsonl", "_sota.jsonl")):
        if os.path.exists(f):
            for l in open(f):
                r = json.loads(l)
                sim[(r["policy"], round(r["pool_gb"], 3))][r["call_id"]] = r["hit_tokens"]
    pairs = [("radix (uncapped) vs sim lru", rep["radix"], ("lru", round(FULL_GB, 3))),
             ("radix_cap vs sim lru", rep["radix_cap"] or pol["lru"], ("lru", round(CAP_GB, 3))),
             ("distaware vs sim dist_aware_agent", pol["distaware"], ("dist_aware_agent", round(CAP_GB, 3))),
             ("fadistaware vs sim fa_dist_aware_agent", pol["fadistaware"], ("fa_dist_aware_agent", round(CAP_GB, 3))),
             ("ttl vs sim ttl_69.1s", pol["ttl"], ("ttl_69.1s", round(CAP_GB, 3)))]
    errs, ev = [], []
    for name, real, key in pairs:
        if real is None or key not in sim:
            continue
        rc = {c["call_id"]: (c["cached_tokens"] or 0) for c in real["calls"] if c.get("cached_tokens") is not None}
        ids = sorted(set(rc) & set(sim[key]))
        if not ids:
            continue
        r_blk = sum((rc[i] // BLOCK) * BLOCK for i in ids)
        s = sum(sim[key][i] for i in ids)
        e = (s - r_blk) / max(r_blk, 1)
        errs.append(abs(e)); ev.append(f"{name}: real {r_blk:,} vs sim {s:,} cached tokens ({100 * e:+.1f}%)")
    verdict("H3", "The simulator predicts real SGLang: aggregate cached tokens within 15% for every "
            "compared run", None if not errs else max(errs) <= 0.15, "; ".join(ev))

    # ---------- policies inside SGLang (capped pool) ----------
    l, s_, d = cf(pol["lru"]), cf(pol["skirental"]), cf(pol["distaware"])
    verdict("H5", "Ski rental's break-even time (3.7 s at this pool) is far below the ~56 s idle gaps, "
            "so it behaves like LRU: cached fraction within 2 points", None if None in (l, s_) else abs(s_ - l) <= 0.02,
            f"lru {l:.3f}, skirental {s_:.3f}" if None not in (l, s_) else "")
    verdict("H6", "Pinning idle agents for their predicted return (distaware, budget mode) beats LRU "
            "under pressure by >= 5 points of cached tokens (sim: 20% vs 9%)",
            None if None in (l, d) else d >= l + 0.05, f"lru {l:.3f}, distaware {d:.3f}" if None not in (l, d) else "")
    tl, td = t50(pol["lru"]), t50(pol["distaware"])
    verdict("H6b", "... and lowers median TTFT", None if None in (tl, td) else td < tl,
            f"TTFT P50 lru {tl:.3f}s, distaware {td:.3f}s" if None not in (tl, td) else "")

    # ---------- against the state of the art (same capped pool, same schedule) ----------
    # Baselines: SGLang's own policies (LRU default, LFU, SLRU) and a Continuum-style TTL
    # (Li et al. 2025) with and without its cost gate. Ours must beat the BEST of them.
    base = {k: cf(pol[k]) for k in SOTA if cf(pol[k]) is not None}
    fa = cf(pol["fadistaware"])
    best_k = max(base, key=base.get) if base else None
    verdict("H11", "Fork-aware distaware beats the best state-of-the-art baseline (SGLang LRU/LFU/SLRU, "
            "Continuum-style TTL) by >= 5 points of cached tokens (sim, replayed schedule: 30.4% vs 9.2%)",
            None if fa is None or not base else fa >= base[best_k] + 0.05,
            (f"fadistaware {fa:.3f} vs best baseline {best_k} {base[best_k]:.3f}; all: "
             + ", ".join(f"{k} {v:.3f}" for k, v in base.items())) if fa is not None and base else "")
    # latency only compares on one GPU type (run_all.sh pins COMPARE_GPU); otherwise NO DATA
    gpus = {pol_gpu.get(k) for k in SOTA + ("fadistaware",) if pol[k] is not None}
    same_gpu = len(gpus - {None}) <= 1
    gnote = "" if same_gpu else f" [not compared: runs on different GPUs {sorted(g for g in gpus if g)}]"
    bt = {k: t50(pol[k]) for k in SOTA if t50(pol[k]) is not None} if same_gpu else {}
    tf = t50(pol["fadistaware"]) if same_gpu else None
    verdict("H11b", "... and has lower median TTFT than every baseline",
            None if tf is None or not bt else tf < min(bt.values()),
            (f"fadistaware {tf:.3f}s vs " + ", ".join(f"{k} {v:.3f}s" for k, v in bt.items())) if tf is not None and bt else gnote)
    p90 = lambda d: summ(d, "ttft_p90_s")
    b9 = {k: p90(pol[k]) for k in SOTA if p90(pol[k]) is not None} if same_gpu else {}
    f9 = p90(pol["fadistaware"]) if same_gpu else None
    verdict("H11c", "... and lower P90 TTFT than every baseline (tail latency)",
            None if f9 is None or not b9 else f9 < min(b9.values()),
            (f"fadistaware {f9:.3f}s vs " + ", ".join(f"{k} {v:.3f}s" for k, v in b9.items())) if f9 is not None and b9 else gnote)
    verdict("H12", "Knowing the fork point is what wins: fadistaware >= distaware + 3 points (sim: 30.4% vs 20.2%)",
            None if None in (fa, d) else fa >= d + 0.03, f"distaware {d:.3f}, fadistaware {fa:.3f}" if None not in (fa, d) else "")

    # ---------- prefill cost ----------
    cur = load(newest(f"{R}/prefill/*_qwen7b_curve.json"))
    if cur:
        L = 32768
        quad = cur["c"] * L * L / (cur["a"] + cur["b"] * L + cur["c"] * L * L)
        verdict("H7", "Prefill cost is superlinear: the L^2 term is >= 10% of R(32K) on the A100",
                quad >= 0.10, f"a={cur['a']:.4g} b={cur['b']:.4g} c={cur['c']:.4g}; L^2 share at 32K {100 * quad:.1f}%")
    else:
        verdict("H7", "Prefill cost is superlinear: the L^2 term is >= 10% of R(32K) on the A100", None, "")

    # ---------- idle-KV compression (7B) ----------
    comp = load(newest(f"{R}/compression/kv_check_7b_*.json"))
    sm = comp["summary"] if comp else {}
    g = lambda s, k: sm.get(s, {}).get(k)
    verdict("H8", "INT8 idle KV is lossless in practice: 0 answer flips, token agreement >= 0.9",
            None if "int8" not in sm else (g("int8", "answer_flips") == 0 and g("int8", "mean_token_agreement") >= 0.9),
            f"flips {g('int8', 'answer_flips')}, agreement {g('int8', 'mean_token_agreement'):.3f}" if "int8" in sm else "")
    verdict("H8b", "FP8 with one scale per token breaks Qwen2.5 (key outlier channels): >= 3 answer flips",
            None if "fp8" not in sm else g("fp8", "answer_flips") >= 3,
            f"flips {g('fp8', 'answer_flips')}, agreement {g('fp8', 'mean_token_agreement'):.3f}" if "fp8" in sm else "")
    verdict("H8c", "Per-channel key scales fix FP8: fp8_kc has <= 1 answer flip",
            None if "fp8_kc" not in sm else g("fp8_kc", "answer_flips") <= 1,
            f"flips {g('fp8_kc', 'answer_flips')}, agreement {g('fp8_kc', 'mean_token_agreement'):.3f}" if "fp8_kc" in sm else "")

    fz = [k for k in ("fp8_kz", "fp8_ko") if k in sm]
    verdict("H8d", "FP8 keys work once the large per-channel offset is handled (mean-centred keys "
            "fp8_kz, or the 8 largest channels kept in bf16 fp8_ko): best of the two has <= 1 answer flip "
            "(added after run 20261211 showed per-channel scales cannot help FP8)",
            None if not fz else min(g(k, "answer_flips") for k in fz) <= 1,
            "; ".join(f"{k}: flips {g(k, 'answer_flips')}, agreement {g(k, 'mean_token_agreement'):.3f}" for k in fz))

    # ---------- shared-prefix kernel ----------
    ker = load(newest(f"{R}/kernel_*.json"))
    if ker:
        many = [r for r in ker["rows"] if r["F"] >= 8 and "ours_triton_ms" in r and "naive_sdpa_ms" in r]
        ok = bool(many) and all(r["ours_triton_ms"] < r["naive_sdpa_ms"] for r in many)
        verdict("H9", "Reading the shared prefix once beats per-fork attention when >= 8 forks share it",
                ok if many else None, "; ".join(f"F={r['F']} P={r['P']}: ours {r['ours_triton_ms']:.3f} ms vs naive "
                                               f"{r['naive_sdpa_ms']:.3f} ms" for r in many))
        fi = [r for r in many if "flashinfer_cascade_ms" in r]
        verdict("H9b", "... and is within 1.5x of FlashInfer's cascade kernel",
                None if not fi else all(r["ours_triton_ms"] <= 1.5 * r["flashinfer_cascade_ms"] for r in fi),
                "; ".join(f"F={r['F']}: ours {r['ours_triton_ms']:.3f} vs cascade {r['flashinfer_cascade_ms']:.3f} ms" for r in fi))
    else:
        verdict("H9", "Reading the shared prefix once beats per-fork attention when >= 8 forks share it", None, "")

    # ---------- fork structure on new 7B sessions ----------
    tr = newest(f"{R}/trace_7b/zage_trace_7b_*.jsonl")
    if tr:
        recs = [json.loads(l) for l in open(tr) if l.strip()]
        ctx = {r["call_id"]: r["prompt_tokens"] + r["output_tokens"] for r in recs}
        fr = [r["shared_with_parent_tokens"] / ctx[r["parent_call"]] for r in recs
              if r.get("parent_call") is not None and ctx.get(r["parent_call"])]
        m = float(np.mean(fr)) if fr else None
        verdict("H10", "The next prompt forks off the old context (reuses 20-80% of it, not all), so "
                "keeping the whole context wastes memory", None if m is None else 0.2 <= m <= 0.8,
                f"{len(recs)} calls, {len(set(r['session'] for r in recs))} sessions; mean reused fraction {m:.3f}"
                if m is not None else "")
    else:
        verdict("H10", "The next prompt forks off the old context (reuses 20-80% of it, not all)", None, "")

    lines = ["| id | hypothesis | verdict | evidence |", "|---|---|---|---|"]
    lines += [f"| {i} | {h} | **{v}** | {e} |" for i, h, v, e in rows]
    n = {v: sum(1 for r in rows if r[2] == v) for v in ("PASS", "FAIL", "NO DATA")}
    text = "# Hypothesis check\n\n" + "\n".join(lines) + f"\n\n{n['PASS']} pass, {n['FAIL']} fail, {n['NO DATA']} no data\n"
    print(text)
    out = a.out or os.path.join(R, "hypotheses.md")
    with open(out, "w") as f:
        f.write(text)


if __name__ == "__main__":
    main()
