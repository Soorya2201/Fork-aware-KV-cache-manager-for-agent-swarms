"""
CPU test for the forkquant backend's grouping and gather logic (no GPU, no SGLang needed).

SGLang's TritonAttnBackend is replaced by a stand-in whose decode is naive attention over each
request's slots; the Triton kernel is replaced by its torch reference (same quantized prefix).
A batch with one 3-fork group (shared slots) and one lone request must give the same output as
naive attention for every request: exactly with bits=16, approximately with 8 and 4.

  python sglang_ext/test_forkquant.py
"""

import math
import os
import sys
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "kernels"))


def naive(qv, kbuf, vbuf, rows, seq, scale, R):
    out = torch.empty_like(qv, dtype=torch.float32)
    for i, n in enumerate(seq):
        s = rows[i, :n].long()
        K = kbuf[s].float().repeat_interleave(R, 1)              # [n, Hq, D]
        V = vbuf[s].float().repeat_interleave(R, 1)
        p = (torch.einsum("hd,nhd->hn", qv[i].float(), K) * scale).softmax(-1)
        out[i] = torch.einsum("hn,nhd->hd", p, V)
    return out


class StubTriton:
    def __init__(self, model_runner, *a, **k):
        self.req_to_token = model_runner.req_to_token_pool.req_to_token

    def init_forward_metadata(self, fb):
        pass

    def forward_decode(self, q, k, v, layer, fb, save_kv_cache=True, sinks=None):
        H, D = layer.tp_q_head_num, layer.qk_head_dim
        kb = fb.token_to_kv_pool.get_key_buffer(0)
        o = naive(q.view(-1, H, D), kb, fb.token_to_kv_pool.get_value_buffer(0),
                  self.req_to_token[fb.req_pool_indices], fb.seq_lens_cpu.tolist(),
                  layer.scaling, H // kb.shape[1])
        return o.to(q.dtype).reshape(-1, H * D)


def install_stub():
    mod = types.ModuleType("sglang.srt.layers.attention.triton_backend")
    mod.TritonAttnBackend = StubTriton
    for name in ("sglang", "sglang.srt", "sglang.srt.layers", "sglang.srt.layers.attention"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules[mod.__name__] = mod


def main():
    install_stub()
    import forkquant_backend as fq
    from quant_prefix_attn import quant_attention_torch

    torch.manual_seed(0)
    Hq, Hk, D, slots = 4, 2, 64, 3000
    kbuf, vbuf = torch.randn(slots, Hk, D), torch.randn(slots, Hk, D)
    kbuf[..., :3] += 6.0
    r2t = torch.zeros(8, 2048, dtype=torch.int32)
    shared = torch.arange(10, 310)                                 # 300 shared prefix slots
    seq = []
    nxt = 1000
    for i, n_own in enumerate([5, 40, 17]):                        # 3 forks
        own = torch.arange(nxt, nxt + n_own)
        nxt += n_own
        row = torch.cat([shared, own])
        r2t[i, :len(row)] = row.int()
        seq.append(len(row))
    lone = torch.arange(2000, 2400)                                # a request on its own
    r2t[3, :400] = lone.int()
    seq.append(400)
    bs = len(seq)
    q = torch.randn(bs, Hq * D)

    pool = types.SimpleNamespace(get_key_buffer=lambda i: kbuf, get_value_buffer=lambda i: vbuf,
                                 set_kv_buffer=lambda *a, **k: None)
    fb = types.SimpleNamespace(
        forward_mode=types.SimpleNamespace(is_decode=lambda: True), spec_info=None, batch_size=bs,
        seq_lens_cpu=torch.tensor(seq), seq_lens=torch.tensor(seq),
        req_pool_indices=torch.arange(bs), token_to_kv_pool=pool, out_cache_loc=None)
    layer = types.SimpleNamespace(tp_q_head_num=Hq, qk_head_dim=D, v_head_dim=D,
                                  scaling=1 / math.sqrt(D), logit_cap=0.0, sliding_window_size=-1,
                                  k_scale=None, v_scale=None, layer_id=0)
    runner = types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(req_to_token=r2t),
                                   server_args=types.SimpleNamespace(disable_cuda_graph=True))
    ref = naive(q.view(bs, Hq, D), kbuf, vbuf, r2t, seq, layer.scaling, Hq // Hk)

    for bits, tol in ((16, 1e-5), (8, 0.03), (4, 0.25)):
        os.environ["FORKQUANT_CONFIG"] = f'{{"bits": {bits}, "log_every": 0}}'
        be = fq.ForkQuantAttnBackend(runner)
        be._attn = lambda qq, qp, ks, vs, sl, sm_scale=None: quant_attention_torch(qq, qp, ks, vs, sl, sm_scale)
        be.init_forward_metadata(fb)
        plan = be.plan
        assert plan is not None and len(plan["groups"]) == 1 and not plan["all"], plan
        g = plan["groups"][0]
        assert g["members"].tolist() == [0, 1, 2] and g["L"] == 256, (g["members"], g["L"])
        assert g["suf_len"].tolist() == [[49, 84, 61]], g["suf_len"]
        for step in range(2):                                     # second step reuses the copy
            o = be.forward_decode(q, None, None, layer, fb).view(bs, Hq, D)
        rel = ((o.float() - ref).norm(dim=-1) / ref.norm(dim=-1)).max().item()
        assert rel < tol, (bits, rel)
        assert be.stats["quantized"] == 1 and be.stats["reused"] == 1, be.stats
        print(f"bits={bits:>2}: group [0,1,2] L=256, lone request fell back; "
              f"max rel err vs naive {rel:.2e}; prefix quantized once, reused once")

        all_fb = types.SimpleNamespace(**{**fb.__dict__, "batch_size": 3,
                                          "seq_lens_cpu": torch.tensor(seq[:3]),
                                          "seq_lens": torch.tensor(seq[:3]),
                                          "req_pool_indices": torch.arange(3)})
        be.init_forward_metadata(all_fb)
        assert be.plan["all"]
        o = be.forward_decode(q[:3], None, None, layer, all_fb).view(3, Hq, D)
        rel = ((o.float() - ref[:3]).norm(dim=-1) / ref[:3].norm(dim=-1)).max().item()
        assert rel < tol, (bits, rel)
    print("forkquant backend wiring OK")


if __name__ == "__main__":
    main()
