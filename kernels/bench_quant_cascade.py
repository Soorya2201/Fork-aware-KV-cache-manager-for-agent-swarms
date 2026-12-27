"""
kernels/bench_quant_cascade.py: low-bit shared-prefix decode attention vs FlashInfer (Phase 5.3).

Methods (all compute decode attention for G groups x F forks, shared P-token prefix + S-token
private suffix per fork, Qwen2.5-7B heads: 28 query, 4 KV, head dim 128):

  fi_decode_fp16     FlashInfer BatchDecodeWithPagedKVCacheWrapper: the forks point at the same
                     prefix pages but every fork reads them (fork-unaware engine)
  fi_cascade_fp16    FlashInfer MultiLevelCascadeAttentionWrapper, 2 levels: prefix once per
                     group, then each fork's suffix (the SOTA this is measured against)
  fi_cascade_fp8     the same with the paged KV in FP8 e4m3 (FlashInfer's own low-bit path)
  ours_fp16 / ours_int8 / ours_int4   kernels/quant_prefix_attn.py

Per method: median latency over 100 runs with the L2 cache flushed before each (CUDA events),
bytes the prefix occupies, max abs error and relative error vs FP32 attention on the FP16
inputs. Quantizing the prefix happens once (a shared prefix never changes) and is timed
separately. Planning (FlashInfer's plan()) is outside the timed region for the same reason:
SGLang plans once per step for all layers. Errors are recorded, not hidden.

  python kernels/bench_quant_cascade.py --out results/kernel_quant_a100.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quant_prefix_attn import (prefix_nbytes, quant_shared_prefix_attention,  # noqa: E402
                               quantize_prefix)
from shared_prefix_attn import attention_reference  # noqa: E402

PAGE = 16
_FLUSH = None


def timeit(fn, iters=100, warmup=10):
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.empty(256 * 2**20, dtype=torch.uint8, device="cuda")
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        _FLUSH.zero_()                          # evict the prefix from L2 (A100 L2 is 40 MB)
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times) // 2]


# ----------------------------------------------------------------------------- FlashInfer setup
def paged_cache(k_pre, v_pre, k_suf, v_suf, suf_len, dtype):
    """One paged KV cache [pages, 2, PAGE, Hk, D] holding each group's prefix once and each
    fork's suffix. Returns the cache and the page lists."""
    G, P, Hk, D = k_pre.shape
    F = k_suf.shape[1]
    npp = (P + PAGE - 1) // PAGE
    pages, pre_pages, suf_pages = [], [], []

    def add(k, v):
        n = k.shape[0]
        npg = (n + PAGE - 1) // PAGE
        kp = torch.zeros(npg * PAGE, Hk, D, device=k.device, dtype=k.dtype)
        vp = torch.zeros_like(kp)
        kp[:n], vp[:n] = k, v
        start = sum(x.shape[0] for x in pages)
        pages.append(torch.stack([kp.view(npg, PAGE, Hk, D), vp.view(npg, PAGE, Hk, D)], 1))
        return list(range(start, start + npg)), n - (npg - 1) * PAGE

    for g in range(G):
        pre_pages.append(add(k_pre[g], v_pre[g]))
        for f in range(F):
            n = max(1, int(suf_len[g, f]))          # FlashInfer needs >= 1 token per request
            suf_pages.append(add(k_suf[g, f, :n], v_suf[g, f, :n]))
    cache = torch.cat(pages).to(dtype).contiguous()
    assert all(len(p) == npp for p, _ in pre_pages)
    return cache, pre_pages, suf_pages


def _indptr(lists, dev):
    lens = [len(p) for p, _ in lists]
    ind = torch.tensor([0] + lens, dtype=torch.int32).cumsum(0).to(torch.int32).to(dev)
    idx = torch.tensor([i for p, _ in lists for i in p], dtype=torch.int32, device=dev)
    last = torch.tensor([lp for _, lp in lists], dtype=torch.int32, device=dev)
    return ind, idx, last


def fi_cascade(a, kv_dtype):
    import flashinfer
    q, kp, vp, ks, vs, sl = a
    G, F, Hq, D = q.shape
    Hk = kp.shape[2]
    dev = q.device
    cache, pre, suf = paged_cache(kp, vp, ks, vs, sl, kv_dtype)
    ws = torch.empty(256 * 2**20, dtype=torch.uint8, device=dev)
    w = flashinfer.MultiLevelCascadeAttentionWrapper(2, ws, "NHD")
    qo0 = (torch.arange(G + 1, dtype=torch.int32, device=dev) * F)
    qo1 = torch.arange(G * F + 1, dtype=torch.int32, device=dev)
    i0, x0, l0 = _indptr(pre, dev)
    i1, x1, l1 = _indptr(suf, dev)
    kw = {} if kv_dtype in (torch.float16, torch.bfloat16) else {"kv_data_type": kv_dtype}
    w.plan([qo0, qo1], [i0, i1], [x0, x1], [l0, l1], Hq, Hk, D, PAGE,
           q_data_type=q.dtype, **kw)
    qf = q.reshape(G * F, Hq, D).contiguous()
    return (lambda: w.run(qf, cache)), cache.numel() * cache.element_size()


def fi_decode(a):
    import flashinfer
    q, kp, vp, ks, vs, sl = a
    G, F, Hq, D = q.shape
    Hk = kp.shape[2]
    dev = q.device
    cache, pre, suf = paged_cache(kp, vp, ks, vs, sl, q.dtype)
    per_fork = []
    for g in range(G):
        for f in range(F):
            sp, lp = suf[g * F + f]
            per_fork.append((pre[g][0] + sp, lp))      # same prefix pages, read by every fork
    # the prefix's last page may be partial; for the decode wrapper the prefix must fill whole
    # pages, so use P a multiple of PAGE in the shapes below
    ws = torch.empty(256 * 2**20, dtype=torch.uint8, device=dev)
    # tensor-core path: the CUDA-core decode kernel rejects GQA group size 7 (Qwen2.5-7B: 28/4)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD", use_tensor_cores=True)
    ind, idx, last = _indptr(per_fork, dev)
    w.plan(ind, idx, last, Hq, Hk, D, PAGE, q_data_type=q.dtype, kv_data_type=q.dtype)
    qf = q.reshape(G * F, Hq, D).contiguous()
    return (lambda: w.run(qf, cache)), cache.numel() * cache.element_size()


def ours(a, bits):
    q, kp, vp, ks, vs, sl = a
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    qp = quantize_prefix(kp, vp, bits)
    e.record()
    torch.cuda.synchronize()
    suffix_bytes = 2 * int(sl.sum()) * kp.shape[2] * kp.shape[3] * kp.element_size()
    fn = lambda: quant_shared_prefix_attention(q, qp, ks, vs, sl)  # noqa: E731
    return fn, prefix_nbytes(qp) + suffix_bytes, s.elapsed_time(e), prefix_nbytes(qp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    args = ap.parse_args()
    dev, dt = "cuda", getattr(torch, args.dtype)
    Hq, Hk, D = 28, 4, 128
    shapes = [(1, 4, 4096, 256), (1, 13, 6000, 304), (4, 13, 6000, 304), (1, 32, 16384, 512),
              (8, 8, 2048, 128), (1, 64, 32000, 256), (16, 4, 8192, 64)]
    rows = []
    for G, F, P, S in shapes:
        P = (P // PAGE) * PAGE
        torch.manual_seed(0)
        q = torch.randn(G, F, Hq, D, device=dev, dtype=dt)
        kp = torch.randn(G, P, Hk, D, device=dev, dtype=dt)
        kp[..., :4] += 8.0                               # outlier key channels (k_proj bias)
        vp = torch.randn(G, P, Hk, D, device=dev, dtype=dt)
        ks, vs = (torch.randn(G, F, S, Hk, D, device=dev, dtype=dt) for _ in range(2))
        sl = torch.full((G, F), S, device=dev, dtype=torch.int32)
        a = (q, kp, vp, ks, vs, sl)
        exact = attention_reference(*a) if G * F * P <= 8 * 2**20 else None
        row = {"G": G, "F": F, "P": P, "S": S, "dtype": args.dtype,
               "kv_fp16_prefix_MB": 2 * G * P * Hk * D * 2 / 2**20}
        methods = [("fi_decode_fp16", lambda: fi_decode(a)),
                   ("fi_cascade_fp16", lambda: fi_cascade(a, dt)),
                   ("fi_cascade_fp8", lambda: fi_cascade(a, torch.float8_e4m3fn)),
                   ("ours_fp16", lambda: ours(a, 16)), ("ours_int8", lambda: ours(a, 8)),
                   ("ours_int4", lambda: ours(a, 4))]
        for name, build in methods:
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                built = build()
                fn, nbytes = built[0], built[1]
                if len(built) > 2:
                    row[name + "_quantize_ms"] = built[2]
                    row[name + "_prefix_MB"] = built[3] / 2**20
                out = fn().float().reshape(G, F, Hq, D)
                row[name + "_kv_MB"] = nbytes / 2**20
                if exact is not None:
                    row[name + "_max_err"] = (out - exact).abs().max().item()
                    row[name + "_rel_err"] = ((out - exact).norm() / exact.norm()).item()
                row[name + "_ms"] = timeit(fn)
                row[name + "_peak_MB"] = (torch.cuda.max_memory_allocated() - base) / 2**20
                del built, fn, out
            except Exception as e:     # FlashInfer missing, API change, no FP8 on this GPU...
                row[name + "_error"] = f"{type(e).__name__}: {e}"[:300]
        if "fi_cascade_fp16_ms" in row:
            for m in ("ours_fp16", "ours_int8", "ours_int4", "fi_cascade_fp8"):
                if m + "_ms" in row:
                    row[m + "_speedup_vs_fi_cascade"] = row["fi_cascade_fp16_ms"] / row[m + "_ms"]
        rows.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}),
              flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    import importlib.metadata as md
    vers = {}
    for p in ("torch", "triton", "flashinfer-python"):
        try:
            vers[p] = md.version(p)
        except md.PackageNotFoundError:
            vers[p] = None
    json.dump({"gpu": torch.cuda.get_device_name(0), "versions": vers, "rows": rows},
              open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
