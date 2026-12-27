"""
analysis/profile_report.py: E6, what the GPUs themselves say (docs/EXPERIMENTS.md).

Reads whatever is present under --results and writes results/profile/report.md:

  1. Nsight Compute (results/profile/<gpu>_<job>/ncu_c<case>_<method>.csv): per method x shape
     the DRAM bytes the kernels really moved, next to analysis/roofline.py's two bounds
     (every prefix re-read from HBM / re-reads hit L2); achieved DRAM throughput, L2 hit rate,
     occupancy.
  2. torch.profiler kernel breakdown (torchprof.json): where each method's GPU time goes.
  3. SGLang serving (results/profile/serving_<gpu>_<job>/<label>.json + the trace it points to):
     decode tok/s vs forks per backend, and a decode step's GPU kernel time split into attention,
     GEMM, norm/activation/rope, other; GPU busy fraction inside the profiled window.
  4. GPU telemetry (results/gpumon/*_smi.csv): per job mean utilization, power, energy; energy
     per replay (E1, windows from *_events.txt) and per serving backend.
  5. Verdicts P1-P6 (rules fixed in docs/EXPERIMENTS.md before the run).

  python analysis/profile_report.py --results results
"""

from __future__ import annotations

import argparse
import csv
import glob
import gzip
import json
import math
import os
import re
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from roofline import GPUS, SHAPES, model  # noqa: E402

METHODS = ["fi_decode_fp16", "fi_cascade_fp16", "fi_cascade_fp8", "ours_fp16", "ours_int8", "ours_int4"]


def num(x):
    try:
        return float(str(x).replace(",", ""))
    except ValueError:
        return None


# ----------------------------------------------------------------------------- Nsight Compute
def read_ncu(path):
    """Kernels of one ncu --csv --page raw --print-units base export -> list of {metric: value}."""
    rows = list(csv.reader(open(path, newline="")))
    hdr = next((i for i, r in enumerate(rows) if "Kernel Name" in r), None)
    if hdr is None:
        return []
    names = rows[hdr]
    out = []
    for r in rows[hdr + 1:]:
        if len(r) != len(names) or r[names.index("ID")] in ("", "ID") or not r[0].strip().isdigit():
            continue                                       # the units row and junk lines
        out.append({n: (v if n == "Kernel Name" else num(v)) for n, v in zip(names, r)})
    return out


def ncu_section(R, V):
    lines = []
    for d in sorted(glob.glob(f"{R}/profile/*_*/")):
        tag = os.path.basename(d.rstrip("/"))
        if tag.startswith("serving_"):
            continue
        gpu = tag.split("_")[0]
        files = glob.glob(f"{d}ncu_c*_*.csv")
        if not files:
            continue
        lines += [f"### {tag}: Nsight Compute", "",
                  "Model bounds from analysis/roofline.py: `none` = every prefix re-read goes to HBM, `perfect` "
                  "= re-reads hit L2. position = (measured - perfect) / (none - perfect): 0 means full L2 reuse.", "",
                  "| G | F | P | method | kernels | time us | DRAM MB | model MB perfect / none | position | "
                  "DRAM % peak | L2 hit % | warps active % |", "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        res = {}
        for f in sorted(files):
            m = re.search(r"ncu_c(\d+)_(\w+)\.csv$", f)
            i, meth = int(m.group(1)), m.group(2)
            ks = read_ncu(f)
            if not ks or i >= len(SHAPES):
                continue
            G, F, P, S = SHAPES[i]
            g = lambda k: [x.get(k) for x in ks if x.get(k) is not None]  # noqa: E731
            t = sum(g("gpu__time_duration.sum")) / 1e3                      # ns -> us
            dram = (sum(g("dram__bytes_read.sum")) + sum(g("dram__bytes_write.sum"))) / 2**20
            wt = [(x.get("gpu__time_duration.sum") or 0) for x in ks]
            wavg = lambda k: (sum((x.get(k) or 0) * w for x, w in zip(ks, wt)) / sum(wt)) if sum(wt) else None  # noqa: E731
            lb = sum((x.get("lts__t_bytes.sum") or 0) for x in ks)
            l2 = (sum((x.get("lts__t_sector_hit_rate.pct") or 0) * (x.get("lts__t_bytes.sum") or 0) for x in ks) / lb
                  if lb else wavg("lts__t_sector_hit_rate.pct"))
            mn = mp = pos = None
            if gpu in GPUS:
                mn = model(G, F, P, S, meth, gpu)["bytes_MB"]
                mp = model(G, F, P, S, meth, gpu, "perfect")["bytes_MB"]
                pos = (dram - mp) / (mn - mp) if mn - mp > 1e-9 else None
            res[(i, meth)] = {"dram": dram, "mn": mn, "mp": mp, "pos": pos, "bw": wavg("dram__throughput.avg.pct_of_peak_sustained_elapsed"),
                              "bound": model(G, F, P, S, meth, gpu)["bound"] if gpu in GPUS else None}
            fmt = lambda x, p=1: "" if x is None else f"{x:.{p}f}"  # noqa: E731
            lines.append(f"| {G} | {F} | {P} | {meth} | {len(ks)} | {t:.1f} | {dram:.1f} | "
                         f"{fmt(mp)} / {fmt(mn)} | {fmt(pos, 2)} | {fmt(res[(i, meth)]['bw'])} | {fmt(l2)} | "
                         f"{fmt(wavg('sm__warps_active.avg.pct_of_peak_sustained_active'))} |")
        lines.append("")
        ours = [(k, v) for k, v in res.items() if k[1].startswith("ours_") and v["mn"] is not None]
        if ours:
            ok = all(0.85 * v["mp"] <= v["dram"] <= 1.15 * v["mn"] for _, v in ours)
            V.append(("P1", f"{tag}: our kernels' DRAM bytes within [0.85 x perfect-L2, 1.15 x no-L2] model bound on every shape",
                      ok, f"{sum(0.85 * v['mp'] <= v['dram'] <= 1.15 * v['mn'] for _, v in ours)} of {len(ours)}"))
        i8 = [v for k, v in res.items() if k[1] == "ours_int8" and v["pos"] is not None]
        if i8:
            n = sum(v["pos"] <= 0.5 for v in i8)
            V.append(("P2", f"{tag}: INT8 prefix re-reads mostly hit L2 (position <= 0.5) on at least half of the "
                      "shapes where the two model bounds differ", n >= math.ceil(len(i8) / 2), f"{n} of {len(i8)}"))
        mb = [v for k, v in res.items() if k[1] == "ours_int8" and v["bound"] == "memory" and v["bw"] is not None]
        if mb:
            n = sum(v["bw"] >= 50 for v in mb)
            V.append(("P3", f"{tag}: INT8 reaches >= 50% of peak DRAM throughput on >= 4 memory-bound shapes",
                      n >= min(4, len(mb)), f"{n} of {len(mb)} memory-bound shapes"))
    return lines


# ----------------------------------------------------------------------------- torch.profiler
def torch_section(R):
    lines = []
    for f in sorted(glob.glob(f"{R}/profile/*_*/torchprof.json")):
        d = json.load(open(f))
        tag = os.path.basename(os.path.dirname(f))
        lines += [f"### {tag}: GPU time per call by kernel (torch.profiler, L2 flushed, {d['gpu']})", "",
                  "| G | F | P | method | GPU us | launches | top kernels (share of GPU time) |", "|---|---|---|---|---:|---:|---|"]
        for r in d["rows"]:
            if "error" in r:
                lines.append(f"| {r['G']} | {r['F']} | {r['P']} | {r['method']} | | | error: {r['error'][:80]} |")
                continue
            tot = r["gpu_us_per_call"] or 1e-9
            top = ", ".join(f"{k[:40]} {v['us_per_call'] / tot:.0%}" for k, v in list(r["kernels"].items())[:3])
            nl = sum(v["launches_per_call"] for v in r["kernels"].values())
            lines.append(f"| {r['G']} | {r['F']} | {r['P']} | {r['method']} | {tot:.1f} | {nl:.0f} | {top} |")
        lines.append("")
    return lines


# ----------------------------------------------------------------------------- serving
# first match wins. norm/act/rope goes first: FlashInfer's fused norm kernel is named
# "kernel_cutlass_kernel_flashinfernormkernels..." and would otherwise land in gemm or attention.
# SGLang's Triton decode kernels are _fwd_grouped_kernel_stage1 / _fwd_kernel_stage2.
CATS = [("norm/act/rope", r"norm|rms|silu|act_and_mul|gelu|rotary|rope"),
        ("attention", r"attn|attention|_fwd_\w*kernel|prefix_kernel|suffix_kernel|merge_kernel|cascade|sdpa|"
                      r"BatchPrefill|BatchDecode|PersistentVariableLength|MergeStates"),
        ("gemm", r"gemm|cutlass|xmma|cublas|wgmma|splitK|matmul|sm\d\d_|ampere_|ada_|Kernel2"),
        ("sampling", r"sampl|softmax|topk|argmax|multinomial")]


def categorize(name):
    for c, rx in CATS:
        if re.search(rx, name, re.I):
            return c
    return "other"


def trace_split(path, steps):
    d = json.load(gzip.open(path))
    ev = [e for e in d.get("traceEvents", []) if e.get("cat") == "kernel" and "dur" in e]
    if not ev:
        return None
    by = defaultdict(float)
    for e in ev:
        by[categorize(e["name"])] += e["dur"]
    busy = sum(by.values())
    span = max(e["ts"] + e["dur"] for e in ev) - min(e["ts"] for e in ev)
    union, end = 0.0, -1e30                      # time with >= 1 kernel running (streams can overlap)
    for e in sorted(ev, key=lambda e: e["ts"]):
        a, b = e["ts"], e["ts"] + e["dur"]
        if b > end:
            union += b - max(a, end)
            end = b
    return {"per_step_us": busy / steps, "launches_per_step": len(ev) / steps,
            "share": {c: v / busy for c, v in by.items()}, "busy_frac": union / span if span else None}


def serving_section(R, V):
    lines = []
    for d in sorted(glob.glob(f"{R}/profile/serving_*/")):
        tag = os.path.basename(d.rstrip("/"))
        runs = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(f"{d}*.json"))}
        if not runs:
            continue
        forks = sorted({s["forks"] for r in runs.values() for s in r["sweep"]})
        lines += [f"### {tag}: decode output tokens / s (4 groups x F forks, ~6K shared tokens each)", "",
                  "| backend | " + " | ".join(f"F={f}" for f in forks) + " |", "|---|" + "---:|" * len(forks)]
        tps = {}
        for lab, r in runs.items():
            tps[lab] = {s["forks"]: s["output_tok_per_s"] for s in r["sweep"]}
            lines.append(f"| {lab} | " + " | ".join(f"{tps[lab].get(f, float('nan')):.0f}" for f in forks) + " |")
        lines += ["", f"Decode step GPU time by kernel class ({next(iter(runs.values()))['profile']['steps'] if next(iter(runs.values())).get('profile') else '?'} profiled steps):", "",
                  "| backend | GPU ms / step | launches / step | GPU busy | attention | gemm | norm/act/rope | sampling | other |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        split = {}
        for lab, r in runs.items():
            p = r.get("profile") or {}
            tr = p.get("trace")
            if tr and not os.path.exists(tr):          # moved with the results folder
                tr = next(iter(glob.glob(f"{R}/profile_raw/{tag}/{lab}/*.trace.json.gz")), None)
            s = trace_split(tr, p["steps"]) if tr and os.path.exists(tr) else None
            if s is None:
                lines.append(f"| {lab} | no trace | | | | | | | |")
                continue
            split[lab] = s
            sh = s["share"]
            lines.append(f"| {lab} | {s['per_step_us'] / 1e3:.2f} | {s['launches_per_step']:.0f} | "
                         f"{(s['busy_frac'] or 0):.0%} | " + " | ".join(f"{sh.get(c, 0):.0%}" for c in
                                                                       ("attention", "gemm", "norm/act/rope", "sampling", "other")) + " |")
        lines.append("")
        if "triton" in split:
            a = split["triton"]["share"].get("attention", 0)
            V.append(("P4", f"{tag}: stock Triton, 16 forks: attention >= 30% of decode-step GPU time", a >= 0.30, f"{a:.0%}"))
        if "triton" in tps and "fq8" in tps:
            hi = [f for f in forks if f >= 16 and f in tps["triton"] and f in tps["fq8"]]
            if hi:
                r = {f: tps["fq8"][f] / tps["triton"][f] for f in hi}
                V.append(("P5", f"{tag}: forkquant INT8 decode tok/s >= 1.2x stock Triton at F >= 16",
                          all(x >= 1.2 for x in r.values()), ", ".join(f"F={f} {x:.2f}x" for f, x in r.items())))
    return lines


# ----------------------------------------------------------------------------- telemetry
def read_smi(path):
    rows = list(csv.reader(open(path, newline="")))
    if len(rows) < 2:
        return []
    hdr = [h.strip().split(" [")[0] for h in rows[0]]
    out = []
    for r in rows[1:]:
        if len(r) != len(hdr):
            continue
        x = dict(zip(hdr, (v.strip() for v in r)))
        try:
            ts = x["timestamp"]
            x["t"] = time.mktime(time.strptime(ts.split(".")[0], "%Y/%m/%d %H:%M:%S")) + float("0." + ts.split(".")[1]) if "." in ts \
                else time.mktime(time.strptime(ts, "%Y/%m/%d %H:%M:%S"))
        except (KeyError, ValueError, IndexError):
            continue
        for k in ("utilization.gpu", "utilization.memory", "power.draw", "memory.used", "clocks.sm", "temperature.gpu"):
            x[k] = num(x.get(k))
        out.append(x)
    return out


def energy(samples, t0=None, t1=None):
    s = [x for x in samples if x["power.draw"] is not None and (t0 is None or t0 <= x["t"] <= t1)]
    if len(s) < 2:
        return None
    e = sum((b["t"] - a["t"]) * (a["power.draw"] + b["power.draw"]) / 2 for a, b in zip(s, s[1:]))
    mean = lambda k: sum(x[k] for x in s if x[k] is not None) / max(1, sum(x[k] is not None for x in s))  # noqa: E731
    return {"J": e, "s": s[-1]["t"] - s[0]["t"], "W": mean("power.draw"), "util": mean("utilization.gpu"),
            "mem_util": mean("utilization.memory"), "sm_MHz": mean("clocks.sm"),
            "mem_GB_max": max((x["memory.used"] or 0) for x in s) / 1024}


def telemetry_section(R):
    lines = ["### GPU telemetry per job (nvidia-smi, 1 s samples)", "",
             "| job | GPU | minutes | mean util % | mean mem-bw util % | mean W | energy kJ | max memory GB |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    windows = []
    for f in sorted(glob.glob(f"{R}/gpumon/*_smi.csv")):
        tag = os.path.basename(f)[:-8]
        s = read_smi(f)
        e = energy(s)
        if not e:
            continue
        lines.append(f"| {tag} | {s[0].get('name', '')} | {e['s'] / 60:.1f} | {e['util']:.0f} | {e['mem_util']:.0f} | "
                     f"{e['W']:.0f} | {e['J'] / 1e3:.1f} | {e['mem_GB_max']:.1f} |")
        ev = f[:-8] + "_events.txt"
        if os.path.exists(ev):
            open_ = {}
            for line in open(ev):
                p = line.split()
                if len(p) < 2:
                    continue
                t, kind, lab = float(p[0]), p[1], (p[2] if len(p) > 2 else "")
                if kind.endswith("_start"):
                    open_[(kind[:-6], lab)] = t
                elif kind.endswith("_end") and (kind[:-4], lab) in open_:
                    w = energy(s, open_.pop((kind[:-4], lab)), t)
                    if w:
                        windows.append((kind[:-4], lab, w))
    lines.append("")
    rep = [w for w in windows if w[0] == "replay"]
    if rep:
        lines += ["### Energy per E1 replay (GPU only, replay window)", "",
                  "| replay | minutes | mean W | mean util % | kJ | J per call | J per 1K prompt tokens |", "|---|---:|---:|---:|---:|---:|---:|"]
        for _, lab, w in sorted(rep, key=lambda x: x[1]):
            res = glob.glob(f"{R}/campaign/{lab}.json")
            calls = toks = None
            if res:
                c = json.load(open(res[0]))["calls"]
                calls, toks = len(c), sum(x.get("server_prompt_tokens") or 0 for x in c)
            lines.append(f"| {lab} | {w['s'] / 60:.1f} | {w['W']:.0f} | {w['util']:.0f} | {w['J'] / 1e3:.1f} | "
                         f"{w['J'] / calls if calls else float('nan'):.1f} | {w['J'] / toks * 1e3 if toks else float('nan'):.2f} |")
        lines.append("")
    srv = [w for w in windows if w[0] == "serve"]
    if srv:
        lines += ["### Energy per serving backend (E6 window: sweep + profiled run)", "",
                  "| backend | minutes | mean W | mean util % | kJ | J per output token |", "|---|---:|---:|---:|---:|---:|"]
        for _, lab, w in srv:
            toks = 0
            for f in glob.glob(f"{R}/profile/serving_*/{lab}.json"):
                d = json.load(open(f))
                toks = sum(s["output_tokens"] for s in d["sweep"]) + (d.get("profile") or {}).get("output_tokens", 0)
            lines.append(f"| {lab} | {w['s'] / 60:.1f} | {w['W']:.0f} | {w['util']:.0f} | {w['J'] / 1e3:.1f} | "
                         f"{w['J'] / toks if toks else float('nan'):.3f} |")
        lines.append("")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    R = args.results
    V = []
    out = [f"# E6 GPU profile ({R})", ""]
    out += ncu_section(R, V) + torch_section(R) + serving_section(R, V) + telemetry_section(R)
    out += ["## Verdicts (rules fixed in docs/EXPERIMENTS.md before the run)", "", "| id | hypothesis | verdict | evidence |", "|---|---|---|---|"]
    out += [f"| {a} | {b} | **{'PASS' if c else 'FAIL'}** | {e} |" for a, b, c, e in V] or []
    if not V:
        out.append("| - | no profile data yet | NO DATA | |")
    text = "\n".join(out) + "\n"
    print(text)
    os.makedirs(f"{R}/profile", exist_ok=True)
    open(f"{R}/profile/report.md", "w").write(text)


if __name__ == "__main__":
    main()
