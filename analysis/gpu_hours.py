"""
analysis/gpu_hours.py: GPU-hours this project used on CARC, by GPU type and by experiment.

Two inputs, either works:
  1. The sacct.txt files every publish job saves (private/carc_runs/*/logs/sacct.txt, columns
     JobID JobName State Elapsed ExitCode). The GPU type is read from the job's own log
     (logs/<name>_<jobid>.out prints nvidia-smi), else from the job name, else "unknown".
  2. A full sacct dump with GPU types (slurm/gpu_hours.sh writes it):
     sacct -X -P --format=JobID,JobName,Partition,Start,ElapsedRaw,AllocTRES,State,NodeList

Only forkcache jobs (names fc_*) are counted. CPU-only jobs (setup, gate, publish) are listed
separately. Every job counts, failed and cancelled ones included: that is what was spent.

  python analysis/gpu_hours.py --runs private/carc_runs                  # from saved logs
  python analysis/gpu_hours.py --sacct private/results/sacct_full.txt    # from a full dump
"""

from __future__ import annotations

import argparse
import glob
import os
import re
from collections import defaultdict

CPU_JOBS = ("fc_setup", "fc_gate", "fc_publish")
GPU_RE = re.compile(r"\b(A100|A40|L40S|V100|H100|H200|A6000|P100)\b")


def secs(t):
    """sacct Elapsed: [D-]HH:MM:SS."""
    d, _, hms = t.rpartition("-")
    h, m, s = (int(x) for x in hms.split(":"))
    return (int(d) if d else 0) * 86400 + h * 3600 + m * 60 + s


def experiment(name, jobid):
    if re.match(r"fc_(lru|radix|noradix|lfu|slru|continuum|ttl|skirental|distaware|fadistaware)_r\d", name):
        return "E1 eviction campaign (one replay per job)"
    if name.startswith("fc_e7_") or name.startswith("fc_e8_"):
        return "E7/E8 follow-up campaign"
    if name in ("fc_forkquant", "fc_kernel", "fc_compress"):
        return "E2 low-bit shared-prefix attention"
    if name.startswith("fc_prof_"):
        return "E6 GPU profiling"
    if name == "fc_trace7b":
        return "E3 7B agent traces"
    if name in ("fc_prefill", "fc_probe"):
        return "Prefill curve and probes"
    if name in ("fc_replay", "fc_policies", "fc_sota"):
        return "Earlier replays (before the one-replay-per-job design)"
    if name == "fc_setup":
        return "Environment setup"
    return "Other"


def gpu_from_logs(roots, name, jobid):
    for root in roots:
        for p in glob.glob(f"{root}/*/logs/{name}_{jobid}.out"):
            m = GPU_RE.search(open(p, errors="ignore").read(200_000))
            if m:
                return m.group(1)
    m = re.search(r"(a100|a40|l40s|v100)", name)
    return m.group(1).upper() if m else "unknown"


def from_runs(root):
    jobs = {}
    for f in sorted(glob.glob(f"{root}/*/logs/sacct.txt")):
        for line in open(f):
            p = line.split()
            if len(p) < 4 or "." in p[0] or not p[1].startswith("fc_"):
                continue
            jid, name, state, el = p[0], p[1], p[2], p[3]
            if state == "RUNNING":            # the publish job seeing itself; its final time is elsewhere
                if jid in jobs:
                    continue
            jobs[jid] = dict(id=jid, name=name, state=state, s=secs(el))
    for j in jobs.values():
        j["gpu"] = None if j["name"] in CPU_JOBS else gpu_from_logs([root], j["name"], j["id"])
    return list(jobs.values())


def from_sacct(path):
    jobs = []
    rows = [l.rstrip("\n").split("|") for l in open(path) if "|" in l]
    head, rows = rows[0], rows[1:]
    ix = {k: i for i, k in enumerate(head)}
    for r in rows:
        name = r[ix["JobName"]]
        if not name.startswith("fc_"):
            continue
        tres = r[ix["AllocTRES"]]
        m = re.search(r"gres/gpu:(\w+)=(\d+)", tres) or re.search(r"gres/gpu=(\d+)", tres)
        if m and m.lastindex == 2:
            gpu, n = m.group(1).upper(), int(m.group(2))
        elif m:
            gpu, n = "unknown", int(m.group(1))
        else:
            gpu, n = None, 0
        jobs.append(dict(id=r[ix["JobID"]], name=name, state=r[ix["State"]],
                         s=int(r[ix["ElapsedRaw"]] or 0) * max(n, 1), gpu=gpu))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="private/carc_runs")
    ap.add_argument("--sacct", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    jobs = from_sacct(a.sacct) if a.sacct else from_runs(a.runs)
    gpu = [j for j in jobs if j["gpu"]]
    cpu = [j for j in jobs if not j["gpu"]]
    by_gpu, by_exp, by_exp_n = defaultdict(float), defaultdict(float), defaultdict(int)
    for j in gpu:
        by_gpu[j["gpu"]] += j["s"] / 3600
        by_exp[experiment(j["name"], j["id"])] += j["s"] / 3600
        by_exp_n[experiment(j["name"], j["id"])] += 1
    ok = sum(j["s"] for j in gpu if j["state"] == "COMPLETED") / 3600
    total = sum(by_gpu.values())
    out = [f"# GPU-hours on CARC ({'sacct dump' if a.sacct else 'saved publish logs'})", "",
           f"{len(gpu)} GPU jobs, {total:.1f} GPU-hours in total ({ok:.1f} in jobs that completed); "
           f"{len(cpu)} CPU-only jobs, {sum(j['s'] for j in cpu) / 3600:.1f} core-job-hours.", "",
           "| GPU | GPU-hours |", "|---|---:|"]
    out += [f"| {g} | {h:.1f} |" for g, h in sorted(by_gpu.items(), key=lambda x: -x[1])]
    out += ["", "| experiment | jobs | GPU-hours |", "|---|---:|---:|"]
    out += [f"| {e} | {by_exp_n[e]} | {h:.1f} |" for e, h in sorted(by_exp.items(), key=lambda x: -x[1])]
    txt = "\n".join(out)
    print(txt)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
