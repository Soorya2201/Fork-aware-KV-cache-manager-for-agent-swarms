"""
SGLang attention backend "forkquant": decode attention for forks that share a prefix, with the
shared prefix read once per group from an INT8 / INT4 copy (Phase 5.3).

  FORKQUANT_CONFIG='{"bits": 8}' PYTHONPATH=$PROJ/sglang_ext:$PROJ/kernels \
  python -m sglang.launch_server --model-path Qwen/Qwen2.5-7B-Instruct \
    --attention-backend forkquant --disable-cuda-graph --disable-piecewise-cuda-graph

How it works (checked against SGLang 0.5.10):
  * Subclass of TritonAttnBackend; prefill (extend) is unchanged.
  * With the radix cache on, forks of the same context point at the SAME KV slots for the
    shared part (req_to_token rows agree). init_forward_metadata groups the decode batch by
    those rows: requests whose first min_prefix slots agree form a group, and the common
    prefix length L is rounded down to a multiple of 64.
  * Each group's prefix is quantized once per layer (a shared radix prefix never changes) and
    kept in an LRU side cache keyed by its slot list; later decode steps reuse it.
  * forward_decode: the KV write is unchanged, then for each group one call of
    quant_shared_prefix_attention (prefix: low-bit, once for the group; suffix: the fork's own
    slots from the normal pool). If any request in the batch is not in a group, the stock
    Triton decode runs for the whole batch and the grouped rows are overwritten.

Limitations (honest):
  * Memory: the FP16 prefix stays in SGLang's pool (the radix cache owns it), so this
    prototype adds the low-bit copy instead of replacing it. The kernel benchmark reports the
    bytes the low-bit layout would need; freeing the FP16 slots needs radix-cache changes.
  * Needs --disable-cuda-graph (grouping is decided on the host every step) and the
    grouping costs a few host syncs per step. Compare with the Triton backend run the same way.
  * Groups are handled one kernel call each; no sliding window, logit cap or sinks (those
    batches fall back to the stock kernel).

FORKQUANT_CONFIG keys: bits (16, 8, 4; 16 = our kernel on the unquantized prefix),
min_prefix (256), min_group (2), max_cached (prefix copies per layer, 8), log_every (200 steps).
"""

from __future__ import annotations

import json
import os
import sys
from collections import OrderedDict

import torch

from sglang.srt.layers.attention.triton_backend import TritonAttnBackend

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kernels"))

QB = 64


class ForkQuantAttnBackend(TritonAttnBackend):
    def __init__(self, model_runner, *args, **kwargs):
        super().__init__(model_runner, *args, **kwargs)
        if not model_runner.server_args.disable_cuda_graph:
            raise ValueError("--attention-backend forkquant needs --disable-cuda-graph")
        cfg = json.loads(os.environ.get("FORKQUANT_CONFIG", "{}"))
        self.bits = int(cfg.get("bits", 8))
        self.min_prefix = int(cfg.get("min_prefix", 256))
        self.min_group = int(cfg.get("min_group", 2))
        self.max_cached = int(cfg.get("max_cached", 8))
        self.log_every = int(cfg.get("log_every", 200))
        from quant_prefix_attn import quant_shared_prefix_attention, quantize_prefix
        self._attn, self._quantize = quant_shared_prefix_attention, quantize_prefix
        self.cache: dict[int, OrderedDict] = {}       # layer -> {key: (slots, qp)}
        self.plan = None
        self.stats = {"decode_steps": 0, "grouped_steps": 0, "fallback_steps": 0,
                      "grouped_reqs": 0, "reqs": 0, "quantized": 0, "reused": 0}
        print(f"[forkquant] backend on: bits={self.bits} min_prefix={self.min_prefix}", flush=True)

    # ------------------------------------------------------------------ grouping (once per step)
    def init_forward_metadata(self, forward_batch):
        super().init_forward_metadata(forward_batch)
        self.plan = None
        fm = forward_batch.forward_mode
        if not fm.is_decode() or forward_batch.spec_info is not None:
            return
        self.stats["decode_steps"] += 1
        bs = forward_batch.batch_size
        self.stats["reqs"] += bs
        if bs >= self.min_group:
            self.plan = self._make_plan(forward_batch)
        if self.plan is not None:
            self.stats["grouped_steps"] += 1
            self.stats["grouped_reqs"] += sum(len(g["members"]) for g in self.plan["groups"])
            if not self.plan["all"]:
                self.stats["fallback_steps"] += 1
        if self.log_every and self.stats["decode_steps"] % self.log_every == 0:
            print(f"[forkquant] {self.stats}", flush=True)

    def _make_plan(self, fb):
        seq = fb.seq_lens_cpu.tolist() if fb.seq_lens_cpu is not None else fb.seq_lens.tolist()
        rpi = fb.req_pool_indices
        maxlen = max(seq)
        rows = self.req_to_token[rpi, :maxlen]                       # [bs, maxlen] slot ids
        first = rows[:, :self.min_prefix].tolist() if min(seq) > self.min_prefix else None
        if first is None:
            return None
        buckets: dict[tuple, list[int]] = {}
        for i, r in enumerate(first):                                # same first min_prefix slots
            if seq[i] > self.min_prefix:
                buckets.setdefault(tuple(r), []).append(i)
        groups = []
        for members in buckets.values():
            if len(members) < self.min_group:
                continue
            lmin = min(seq[i] for i in members) - 1                 # each fork keeps >= 1 own token
            sub = rows[members, :lmin]
            same = (sub == sub[:1]).all(0)
            L = int(same.int().cumprod(0).sum())
            L = (L // QB) * QB
            if L < self.min_prefix:
                continue
            slots = rows[members[0], :L].to(torch.int64)
            suf = [seq[i] - L for i in members]
            smax = max(suf)
            idx = torch.arange(smax, device=rows.device)
            srows = rows[members][:, L:L + smax].to(torch.int64)
            srows = torch.where(idx[None] < torch.tensor(suf, device=rows.device)[:, None], srows, 0)
            groups.append({"members": torch.tensor(members, device=rows.device), "L": L,
                           "slots": slots, "key": (int(slots[0]), int(slots[-1]), L),
                           "suf_slots": srows, "suf_len": torch.tensor([suf], dtype=torch.int32,
                                                                       device=rows.device)})
        if not groups:
            return None
        covered = sum(len(g["members"]) for g in groups)
        return {"groups": groups, "all": covered == len(seq)}

    # ------------------------------------------------------------------ prefix copies
    def _prefix(self, layer_id, grp, kbuf, vbuf):
        lc = self.cache.setdefault(layer_id, OrderedDict())
        hit = lc.get(grp["key"])
        if hit is not None and hit[0].shape == grp["slots"].shape and torch.equal(hit[0], grp["slots"]):
            lc.move_to_end(grp["key"])
            self.stats["reused"] += 1
            return hit[1]
        s = grp["slots"]
        qp = self._quantize(kbuf[s][None], vbuf[s][None], self.bits)
        lc[grp["key"]] = (s.clone(), qp)
        self.stats["quantized"] += 1
        while len(lc) > self.max_cached:
            lc.popitem(last=False)
        return qp

    # ------------------------------------------------------------------ decode
    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True, sinks=None):
        plan = self.plan
        unsupported = (sinks is not None or (layer.sliding_window_size is not None
                                             and layer.sliding_window_size > -1)
                       or (layer.logit_cap or 0) > 0 or layer.qk_head_dim != layer.v_head_dim
                       or layer.k_scale is not None)
        if plan is None or unsupported:
            return super().forward_decode(q, k, v, layer, forward_batch, save_kv_cache, sinks)
        if plan["all"]:
            if save_kv_cache:
                forward_batch.token_to_kv_pool.set_kv_buffer(
                    layer, forward_batch.out_cache_loc, k, v, layer.k_scale, layer.v_scale)
            o = torch.empty_like(q.reshape(-1, layer.tp_q_head_num * layer.qk_head_dim))
        else:   # stock kernel for everyone (it also writes the KV), then overwrite the groups
            o = super().forward_decode(q, k, v, layer, forward_batch, save_kv_cache, sinks)
        H, D = layer.tp_q_head_num, layer.qk_head_dim
        qv = q.reshape(-1, H, D)
        ov = o.view(-1, H, D)
        kbuf = forward_batch.token_to_kv_pool.get_key_buffer(layer.layer_id)
        vbuf = forward_batch.token_to_kv_pool.get_value_buffer(layer.layer_id)
        for grp in plan["groups"]:
            qp = self._prefix(layer.layer_id, grp, kbuf, vbuf)
            ks = kbuf[grp["suf_slots"]][None]                        # [1, F, Smax, Hk, D]
            vs = vbuf[grp["suf_slots"]][None]
            out = self._attn(qv[grp["members"]][None], qp, ks, vs, grp["suf_len"],
                             sm_scale=layer.scaling)
            ov[grp["members"]] = out[0].to(ov.dtype)
        return o

