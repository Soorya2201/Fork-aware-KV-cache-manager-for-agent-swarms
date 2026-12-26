"""
analysis/roofline.py: roofline model of shared-prefix decode attention (predictions for E2).

For every shape and method in kernels/bench_quant_cascade.py, count the bytes moved from HBM
and the FLOPs, then predict the time as

    t = max(bytes / (eta_bw * BW),  tensor_flops / (eta_tc * TC) + dequant_ops / (eta_cc * CC))
        + launches * 5 us

This is a model written BEFORE the GPU run, so the run tests the model as well as the kernel:
`--measured` puts the measured times next to the predictions and reports the model error.

Byte accounting (L2 reuse is ignored, so traffic is an upper bound):
  fi_decode_fp16   every fork reads prefix + suffix                  (fork-unaware)
  fi_cascade_*     prefix read once per query tile of 128 rows (FlashInfer's prefill tile;
                   rows = forks x query heads per KV head), suffix once per fork
  ours_*           prefix read once per query block of 64 rows, plus the fp32 partial results
                   (m, l, o per chunk) written and read back by the merge kernel
Bytes per K/V element: fp16 2, fp8 1, int8 1 + scales (K 4 B per channel per 64 tokens, V 4 B
per token per head), int4 0.5 + scales (V groups of 32 channels).

Hardware bridge (`--sram`): an accelerator whose on-chip SRAM holds the low-bit prefix reads it
from DRAM once per decode step no matter how many query tiles use it. This is a traffic model,
not a design: it says how much DRAM traffic on-chip reuse of a shared prefix could remove.

  python analysis/roofline.py                       # predictions, all GPUs
  python analysis/roofline.py --measured results/kernel_quant_a40_<job>_float16.json
"""

from __future__ import annotations

import argparse
import json
import math

GPUS = {   # HBM B/s, dense fp16 tensor FLOP/s (fp32 accumulate), fp32 CUDA-core FLOP/s, SMs
    "a40":  {"bw": 696e9,  "tc": 149.7e12, "cc": 37.4e12, "sms": 84},
    "a100": {"bw": 1555e9, "tc": 312e12,   "cc": 19.5e12, "sms": 108},   # 40 GB PCIe; 80 GB: 1935e9
    "l40s": {"bw": 864e9,  "tc": 362e12,   "cc": 91.6e12, "sms": 142},
}
ETA_BW, ETA_TC, ETA_CC, LAUNCH_S = 0.8, 0.5, 0.5, 5e-6
HQ, HK, D = 28, 4, 128
R = HQ // HK
SHAPES = [(1, 4, 4096, 256), (1, 13, 6000, 304), (4, 13, 6000, 304), (1, 32, 16384, 512),
          (8, 8, 2048, 128), (1, 64, 32000, 256), (16, 4, 8192, 64)]
BYTES = {  # bytes per element (K, V) of the prefix, scales included
    "fp16": (2.0, 2.0), "fp8": (1.0, 1.0),
    "int8": (1.0 + 4 / 64, 1.0 + 4 / D), "int4": (0.5 + 4 / 64, 0.5 + 4 / 32),
}


def cdiv(a, b):
    return -(-a // b)


def model(G, F, P, S, method, gpu, l2="none"):
    """l2='none': every re-read of the prefix goes to HBM; 'perfect': re-reads hit L2."""
    hw = GPUS[gpu]
    P = (P // 16) * 16
    FR = F * R
    flops = 4.0 * G * F * HQ * (P + S) * D                 # QK^T and PV, 2 FLOPs per MAC
    suffix = G * F * S * HK * D * 2 * 2.0
    deq = 0.0
    if method == "fi_decode_fp16":
        nbytes = G * F * (P + S) * HK * D * 2 * 2.0
        launches = 1
    elif method.startswith("fi_cascade"):
        fmt = method.split("_")[-1]
        kb, vb = BYTES[fmt]
        nbytes = G * P * HK * D * (kb + vb) * (1 if l2 == "perfect" else cdiv(FR, 128)) + suffix * (0.5 if fmt == "fp8" else 1)
        launches = 3
    else:
        fmt = method.split("_")[-1]
        kb, vb = BYTES[fmt]
        bq = max(16, min(64, 2 ** math.ceil(math.log2(FR))))
        nqb = cdiv(FR, bq)
        chunks = max(1, min(cdiv(P, 64), (2 * hw["sms"]) // max(1, G * HK * nqb)))
        partial = G * HK * (chunks + 1) * FR * (D + 2) * 4 * 2.0
        nbytes = G * P * HK * D * (kb + vb) * (1 if l2 == "perfect" else nqb) + suffix + partial
        if fmt != "fp16":
            deq = 3.0 * G * P * HK * D * 2 * nqb             # convert + scale + zero per element
        launches = 3
    t_mem = nbytes / (ETA_BW * hw["bw"])
    t_cmp = flops / (ETA_TC * hw["tc"]) + deq / (ETA_CC * hw["cc"])
    return {"bytes_MB": nbytes / 2**20, "intensity_flop_per_B": flops / nbytes,
            "bound": "memory" if t_mem >= t_cmp else "compute",
            "ms": (max(t_mem, t_cmp) + launches * LAUNCH_S) * 1e3}


def sram_bridge(G, F, P, S, fmt, sram_mb):
    """DRAM bytes with and without on-chip reuse of the prefix (one decode step)."""
    kb, vb = BYTES[fmt]
    prefix = G * P * HK * D * (kb + vb)
    tiles = cdiv(F * R, 64)
    fits = prefix / G <= sram_mb * 2**20                  # one group's prefix at a time
    gpu_like = prefix * tiles
    acc = prefix if fits else gpu_like
    return gpu_like / 2**20, acc / 2**20, fits


METHODS = ["fi_decode_fp16", "fi_cascade_fp16", "fi_cascade_fp8", "ours_fp16", "ours_int8", "ours_int4"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="a40,a100,l40s")
    ap.add_argument("--measured", nargs="*", default=[])
    ap.add_argument("--sram", default="32,64,128")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = {"assumptions": {"eta_bw": ETA_BW, "eta_tc": ETA_TC, "eta_cc": ETA_CC, "launch_s": LAUNCH_S,
                           "gpus": GPUS, "bytes_per_element": BYTES}, "predictions": []}
    for gpu in args.gpus.split(","):
        print(f"\n## {gpu.upper()}: predicted ms (no L2 reuse / perfect L2 reuse) and speedup ranges\n")
        print("| G | F | P | S | " + " | ".join(METHODS) +
              " | INT8 vs FI fp16 | INT4 vs FI fp16 | INT4 vs FI fp8 |")
        print("|---|---|---|---|" + "---:|" * (len(METHODS) + 3))
        for G, F, P, S in SHAPES:
            m = {k: model(G, F, P, S, k, gpu) for k in METHODS}
            mp = {k: model(G, F, P, S, k, gpu, "perfect") for k in METHODS}
            sp = lambda a, b, mm: mm[a]["ms"] / mm[b]["ms"]  # noqa: E731
            out["predictions"].append({"gpu": gpu, "G": G, "F": F, "P": P, "S": S, "no_l2": m, "perfect_l2": mp})
            rng = lambda a, b: f"{min(sp(a, b, m), sp(a, b, mp)):.2f}-{max(sp(a, b, m), sp(a, b, mp)):.2f}x"  # noqa: E731
            print(f"| {G} | {F} | {P} | {S} | " + " | ".join(f"{m[k]['ms']:.3f}/{mp[k]['ms']:.3f}" for k in METHODS) +
                  f" | {rng('fi_cascade_fp16', 'ours_int8')} | {rng('fi_cascade_fp16', 'ours_int4')} |"
                  f" {rng('fi_cascade_fp8', 'ours_int4')} |")
    print("\n## Hardware bridge: DRAM MB per decode step for the shared prefix (GPU-like tiling vs on-chip reuse)\n")
    print("| G | F | P | format | GPU-like MB | " + " | ".join(f"SRAM {s} MB" for s in args.sram.split(",")) + " |")
    print("|---|---|---|---|---:|" + "---:|" * len(args.sram.split(",")))
    for G, F, P, S in SHAPES:
        for fmt in ("fp16", "int8", "int4"):
            cells, gl = [], None
            for s in args.sram.split(","):
                gl, acc, fits = sram_bridge(G, F, P, S, fmt, float(s))
                cells.append(f"{acc:.1f}{'' if fits else ' (no fit)'}")
            print(f"| {G} | {F} | {P} | {fmt} | {gl:.1f} | " + " | ".join(cells) + " |")
    for path in args.measured:
        d = json.load(open(path))
        gpu = next((g for g in GPUS if g in d["gpu"].lower()), None)
        if gpu is None:
            print(f"\n{path}: GPU {d['gpu']} not in the model"); continue
        print(f"\n## Measured vs model: {d['gpu']} ({path})\n")
        print("| G | F | P | method | measured ms | model ms | model / measured |")
        print("|---|---|---|---|---:|---:|---:|")
        errs = []
        for r in d["rows"]:
            for k in METHODS:
                if k + "_ms" in r:
                    p = model(r["G"], r["F"], r["P"], r["S"], k, gpu)["ms"]
                    errs.append(math.log(p / r[k + "_ms"]))
                    print(f"| {r['G']} | {r['F']} | {r['P']} | {k} | {r[k + '_ms']:.3f} | {p:.3f} | {p / r[k + '_ms']:.2f} |")
        if errs:
            gm = math.exp(sum(abs(e) for e in errs) / len(errs))
            print(f"\ngeometric mean model error: {gm:.2f}x over {len(errs)} measurements")
    if args.out:
        json.dump(out, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
