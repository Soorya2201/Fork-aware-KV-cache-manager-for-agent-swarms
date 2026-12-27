"""
kernels/profile_kernels.py: hardware profile of every method x shape of the E2 kernel benchmark.

Same inputs, shapes and methods as kernels/bench_quant_cascade.py (and analysis/roofline.py).
Two modes:

  --case I --method M     build case I, warm up, then run M exactly once between
                          cudaProfilerStart / cudaProfilerStop. Meant to run under Nsight Compute
                          with --profile-from-start off, so the report holds only that call's
                          kernels (DRAM bytes, L2 hit rate, achieved bandwidth, occupancy...).
                          slurm/profile_kernels.sbatch loops over all cases and methods.
  --torch --out F.json    torch.profiler over 20 calls of every case and method (the L2 is
                          flushed before each call, as in the benchmark): GPU time per kernel,
                          so the prefix / suffix / merge split of our kernel and FlashInfer's own
                          split are visible. Needs no counter permission.

  python kernels/profile_kernels.py --list
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "analysis"))
from bench_quant_cascade import PAGE, fi_cascade, fi_decode, ours  # noqa: E402
from roofline import SHAPES  # noqa: E402

HQ, HK, D = 28, 4, 128
METHODS = ["fi_decode_fp16", "fi_cascade_fp16", "fi_cascade_fp8", "ours_fp16", "ours_int8", "ours_int4"]


def inputs(i, dt):
    G, F, P, S = SHAPES[i]
    P = (P // PAGE) * PAGE
    torch.manual_seed(0)
    q = torch.randn(G, F, HQ, D, device="cuda", dtype=dt)
    kp = torch.randn(G, P, HK, D, device="cuda", dtype=dt)
    kp[..., :4] += 8.0
    vp = torch.randn(G, P, HK, D, device="cuda", dtype=dt)
    ks, vs = (torch.randn(G, F, S, HK, D, device="cuda", dtype=dt) for _ in range(2))
    sl = torch.full((G, F), S, device="cuda", dtype=torch.int32)
    return (G, F, P, S), (q, kp, vp, ks, vs, sl)


def build(method, a, dt):
    if method == "fi_decode_fp16":
        return fi_decode(a)[0]
    if method == "fi_cascade_fp16":
        return fi_cascade(a, dt)[0]
    if method == "fi_cascade_fp8":
        return fi_cascade(a, torch.float8_e4m3fn)[0]
    return ours(a, {"ours_fp16": 16, "ours_int8": 8, "ours_int4": 4}[method])[0]


def one(i, method, dt):
    """For Nsight Compute: one call of `method` on case i inside the profiler range."""
    _, a = inputs(i, dt)
    fn = build(method, a, dt)
    for _ in range(5):                  # compile (Triton), autotune fallbacks, FlashInfer warm-up
        fn()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    fn()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


FLUSH_REPS = 20


def _dev_us(e):
    t = getattr(e, "device_time", None)
    return t if t is not None else e.cuda_time


def torch_profile(dt, out):
    from torch.profiler import ProfilerActivity, profile
    flush = torch.empty(256 * 2**20, dtype=torch.uint8, device="cuda")
    flush.zero_()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:   # the flush alone, to subtract it
        for _ in range(FLUSH_REPS):
            flush.zero_()
        torch.cuda.synchronize()
    flush_k = defaultdict(lambda: [0.0, 0])
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            flush_k[e.name][0] += _dev_us(e)
            flush_k[e.name][1] += 1
    rows = []
    for i in range(len(SHAPES)):
        shape, a = inputs(i, dt)
        for m in METHODS:
            row = {"case": i, "G": shape[0], "F": shape[1], "P": shape[2], "S": shape[3], "method": m}
            try:
                fn = build(m, a, dt)
                for _ in range(5):
                    fn()
                torch.cuda.synchronize()
                n = 20
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    for _ in range(n):
                        flush.zero_()
                        fn()
                    torch.cuda.synchronize()
                per = defaultdict(lambda: [0.0, 0])
                for e in prof.events():
                    if e.device_type == torch.autograd.DeviceType.CUDA:
                        per[e.name][0] += _dev_us(e)
                        per[e.name][1] += 1
                for k, (us, cnt) in flush_k.items():      # the L2 flush is ours, not the method's
                    if k in per:
                        per[k][0] -= us * n / FLUSH_REPS
                        per[k][1] -= cnt * n // FLUSH_REPS
                kern = {k: {"us_per_call": v[0] / n, "launches_per_call": v[1] / n}
                        for k, v in per.items() if v[1] > 0}
                row["kernels"] = dict(sorted(kern.items(), key=lambda kv: -kv[1]["us_per_call"]))
                row["gpu_us_per_call"] = sum(v["us_per_call"] for v in kern.values())
                del fn
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"[:300]
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "kernels"}), flush=True)
        del a
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump({"gpu": torch.cuda.get_device_name(0), "dtype": str(dt), "rows": rows}, open(out, "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--case", type=int)
    ap.add_argument("--method", choices=METHODS)
    ap.add_argument("--torch", action="store_true")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    ap.add_argument("--out")
    args = ap.parse_args()
    dt = getattr(torch, args.dtype)
    if args.list:
        for i, s in enumerate(SHAPES):
            print(i, *s)
    elif args.torch:
        torch_profile(dt, args.out)
    else:
        one(args.case, args.method, dt)


if __name__ == "__main__":
    main()
