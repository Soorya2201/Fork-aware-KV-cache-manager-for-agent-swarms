"""
kernels/quant_prefix_attn.py: shared-prefix decode attention with the prefix KV stored in
INT8 or INT4 (Phase 5.3).

Same problem as shared_prefix_attn.py: G fork groups, F forks per group that share a P-token
prefix, a private suffix per fork, one decode query per fork. The prefix is read once per
group for all F forks (cascade attention). Here the prefix K/V is also stored in low bit, so
the one read moves 2x (INT8) or ~3.5x (INT4) fewer bytes than FP16.

Quantization (asymmetric, chosen so that the kernel never dequantizes K):

  K: per channel, over blocks of QB = 64 tokens (KIVI's layout; keys have outlier channels,
     e.g. Qwen2.5's k_proj bias, so a per-token scale wastes most of the grid on them).
       k[n, d] = ks[b, d] * kc[n, d] + kz[b, d]          b = n // QB
     so  q . k[n] = (q * ks[b]) . kc[n] + q . kz[b]
     The scale folds into the query once per block and q . kz[b] is one number per (query,
     block): the inner product runs on the integer codes directly (as fp16, exact).
  V: per token, in groups of GV channels (GV = D for INT8, 32 for INT4).
       v[n, d] = vs[n, d // GV] * vc[n, d] + vz[n, d // GV]
     dequantized in registers after the load.

Codes are unsigned (0..255 or 0..15). INT4 packs channel d in the low nibble and channel
d + D/2 in the high nibble of byte d, so the kernel works on two D/2 halves and never has to
interleave. Scales and zeros are fp16, counted in the byte totals (`prefix_nbytes`).

Kernels (CUDA + Triton, so CARC only):
  _prefix_kernel  grid (query blocks, G*Hk, prefix chunks): partial softmax over one chunk
                  for up to BLOCK_Q (fork, head) query rows. Query rows are tiled, so 32
                  forks x 7 heads no longer need a 224-row tile (that ran out of shared
                  memory on the A40 in run 20261213_0145).
  _suffix_kernel  grid (G*F, Hk): each fork's private suffix, fp16/bf16.
  _merge_kernel   grid (G*Hk, query blocks): log-sum-exp merge of all partials.

BITS = 16 runs the same kernels on the unquantized prefix, so FP16 vs INT8 vs INT4 isolates
the effect of the storage format from the kernel itself.

`quantize_prefix`, `dequantize_prefix` and `quant_attention_torch` run on a Mac CPU.
"""

from __future__ import annotations

import math

import torch

QB = 64          # tokens per K scale block


def _cdiv(a, b):
    return (a + b - 1) // b


# ----------------------------------------------------------------------------- quantization
def quantize_prefix(k: torch.Tensor, v: torch.Tensor, bits: int, v_group: int | None = None) -> dict:
    """k, v: [G, P, Hk, D] (fp16 / bf16 / fp32). Returns the packed prefix (see module doc).

    bits = 16 keeps the tensors as they are (the FP16 arm of the comparison).
    """
    assert bits in (4, 8, 16), bits
    G, P, Hk, D = k.shape
    assert D % 2 == 0 and v.shape == k.shape
    if bits == 16:
        return {"bits": 16, "P": P, "D": D, "kc": k.contiguous(), "vc": v.contiguous()}
    levels = (1 << bits) - 1
    GV = v_group or (D if bits == 8 else 32)
    assert D % GV == 0 and (GV <= D // 2 or GV == D), GV
    nb = _cdiv(P, QB)
    Pp = nb * QB
    kf, vf = k.float(), v.float()
    if Pp > P:     # pad with copies of the last token: min/max of the last block are unchanged
        kf = torch.cat([kf, kf[:, -1:].expand(G, Pp - P, Hk, D)], 1)
        vf = torch.cat([vf, vf[:, -1:].expand(G, Pp - P, Hk, D)], 1)

    kb = kf.view(G, nb, QB, Hk, D)
    kmin, kmax = kb.amin(2), kb.amax(2)                                   # [G, nb, Hk, D]
    ks = ((kmax - kmin) / levels).clamp(min=1e-6).half()
    kz = kmin.half()
    kc = torch.round((kb - kz.float()[:, :, None]) / ks.float()[:, :, None]).clamp(0, levels)
    kc = kc.to(torch.uint8).view(G, Pp, Hk, D)

    vg = vf.view(G, Pp, Hk, D // GV, GV)
    vmin, vmax = vg.amin(-1), vg.amax(-1)                                 # [G, Pp, Hk, D/GV]
    vs = ((vmax - vmin) / levels).clamp(min=1e-6).half()
    vz = vmin.half()
    vc = torch.round((vg - vz.float()[..., None]) / vs.float()[..., None]).clamp(0, levels)
    vc = vc.to(torch.uint8).view(G, Pp, Hk, D)

    if bits == 4:  # byte d = channel d (low nibble) | channel d + D/2 (high nibble)
        kc = kc[..., : D // 2] | (kc[..., D // 2:] << 4)
        vc = vc[..., : D // 2] | (vc[..., D // 2:] << 4)
    return {"bits": bits, "P": P, "D": D, "GV": GV,
            "kc": kc.contiguous(), "ks": ks.contiguous(), "kz": kz.contiguous(),
            "vc": vc.contiguous(), "vs": vs.contiguous(), "vz": vz.contiguous()}


def _unpack(c: torch.Tensor, bits: int, D: int) -> torch.Tensor:
    if bits == 8:
        return c.float()
    return torch.cat([(c & 15).float(), (c >> 4).float()], -1)[..., :D]


def dequantize_prefix(qp: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Back to [G, P, Hk, D] fp32 (what the kernel computes with, up to fp16 rounding)."""
    if qp["bits"] == 16:
        return qp["kc"].float(), qp["vc"].float()
    bits, P, D, GV = qp["bits"], qp["P"], qp["D"], qp["GV"]
    kc = _unpack(qp["kc"], bits, D)                                       # [G, Pp, Hk, D]
    G, Pp, Hk, _ = kc.shape
    nb = Pp // QB
    k = kc.view(G, nb, QB, Hk, D) * qp["ks"].float()[:, :, None] + qp["kz"].float()[:, :, None]
    vc = _unpack(qp["vc"], bits, D).view(G, Pp, Hk, D // GV, GV)
    v = vc * qp["vs"].float()[..., None] + qp["vz"].float()[..., None]
    return k.view(G, Pp, Hk, D)[:, :P], v.view(G, Pp, Hk, D)[:, :P]


def prefix_nbytes(qp: dict) -> int:
    """Bytes the prefix occupies on the GPU: codes + scales + zeros (K and V)."""
    return sum(t.numel() * t.element_size() for name, t in qp.items()
               if isinstance(t, torch.Tensor))


def folded_scores_torch(q: torch.Tensor, qp: dict, sm_scale: float) -> torch.Tensor:
    """The kernel's score algebra in torch: (q * ks[b]) . codes + q . kz[b], no K dequant.

    q [G, F, Hq, D] -> scores [G, F, Hq, P]. Used by the tests to check the folding identity.
    """
    bits, P, D = qp["bits"], qp["P"], qp["D"]
    G, F, Hq, _ = q.shape
    kc = _unpack(qp["kc"], bits, D)                                       # [G, Pp, Hk, D]
    Hk = kc.shape[2]
    R = Hq // Hk
    blk = torch.arange(kc.shape[1]) // QB
    ks = qp["ks"].float()[:, blk]                                         # [G, Pp, Hk, D]
    kz = qp["kz"].float()[:, blk]
    qh = q.float().view(G, F, Hk, R, D) * sm_scale
    s = torch.einsum("gfhrd,gphd,gphd->gfhrp", qh, ks, kc) + torch.einsum("gfhrd,gphd->gfhrp", qh, kz)
    return s.reshape(G, F, Hq, -1)[..., :P]


def quant_attention_torch(q, qp, k_suf, v_suf, suf_len, sm_scale=None):
    """Reference for the quantized kernels: dequantized prefix + fp32 attention. [G, F, Hq, D]."""
    from shared_prefix_attn import attention_reference
    k_pre, v_pre = dequantize_prefix(qp)
    D = q.shape[-1]
    # attention_reference scales by 1/sqrt(D); pre-scaling q turns that into sm_scale
    out = attention_reference(q.float() * ((sm_scale or 1 / math.sqrt(D)) * math.sqrt(D)),
                              k_pre, v_pre, k_suf.float(), v_suf.float(), suf_len)
    return out


# ----------------------------------------------------------------------------- Triton
try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:  # Mac: no Triton wheel
    HAS_TRITON = False

if HAS_TRITON:

    @triton.jit
    def _prefix_kernel(Q, KC, KS, KZ, VC, VS, VZ, M_out, L_out, O_out,
                       P, FR, HK, CHUNK, C1,
                       sq_g, sq_f, sq_h,
                       sc_g, sc_p, sc_h,
                       sks_g, sks_b, sks_h,
                       svs_g, svs_p, svs_h,
                       sm_scale,
                       D: tl.constexpr, R: tl.constexpr, BITS: tl.constexpr, GV: tl.constexpr,
                       QBLK: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_N: tl.constexpr):
        HALF: tl.constexpr = D // 2
        # query block is the fastest grid axis: the programs that read the same prefix chunk run
        # back to back, so the 2nd..nth reads of that chunk come from L2 instead of HBM
        qb = tl.program_id(0)
        gh = tl.program_id(1)
        c = tl.program_id(2)
        g = gh // HK
        h = gh % HK
        rq = qb * BLOCK_Q + tl.arange(0, BLOCK_Q)            # query row = fork * R + head-in-group
        qmask = rq < FR
        rd = tl.arange(0, HALF)
        qrow = Q + g * sq_g + (rq // R)[:, None] * sq_f + (h * R + rq % R)[:, None] * sq_h
        q_lo = tl.load(qrow + rd[None, :], mask=qmask[:, None], other=0.0).to(tl.float32) * sm_scale
        q_hi = tl.load(qrow + HALF + rd[None, :], mask=qmask[:, None], other=0.0).to(tl.float32) * sm_scale

        m_i = tl.full([BLOCK_Q], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_Q], tl.float32)
        acc_lo = tl.zeros([BLOCK_Q, HALF], tl.float32)
        acc_hi = tl.zeros([BLOCK_Q, HALF], tl.float32)
        start = c * CHUNK
        end = tl.minimum(start + CHUNK, P)
        for n0 in range(start, end, BLOCK_N):
            rn = n0 + tl.arange(0, BLOCK_N)
            nmask = rn < end
            row = g * sc_g + rn[:, None] * sc_p + h * sc_h
            # ---- scores
            if BITS == 16:
                k_lo = tl.load(KC + row + rd[None, :], mask=nmask[:, None], other=0.0)
                k_hi = tl.load(KC + row + HALF + rd[None, :], mask=nmask[:, None], other=0.0)
                s = tl.dot(q_lo.to(k_lo.dtype), tl.trans(k_lo)) + tl.dot(q_hi.to(k_hi.dtype), tl.trans(k_hi))
            else:
                kbase = g * sks_g + (n0 // QBLK) * sks_b + h * sks_h
                ks_lo = tl.load(KS + kbase + rd).to(tl.float32)
                ks_hi = tl.load(KS + kbase + HALF + rd).to(tl.float32)
                kz_lo = tl.load(KZ + kbase + rd).to(tl.float32)
                kz_hi = tl.load(KZ + kbase + HALF + rd).to(tl.float32)
                qz = tl.sum(q_lo * kz_lo[None, :], 1) + tl.sum(q_hi * kz_hi[None, :], 1)
                if BITS == 8:
                    kc_lo = tl.load(KC + row + rd[None, :], mask=nmask[:, None], other=0)
                    kc_hi = tl.load(KC + row + HALF + rd[None, :], mask=nmask[:, None], other=0)
                else:
                    kp = tl.load(KC + row + rd[None, :], mask=nmask[:, None], other=0)
                    kc_lo = kp & 15
                    kc_hi = kp >> 4
                s = tl.dot((q_lo * ks_lo[None, :]).to(tl.float16), tl.trans(kc_lo.to(tl.float16)))
                s += tl.dot((q_hi * ks_hi[None, :]).to(tl.float16), tl.trans(kc_hi.to(tl.float16)))
                s += qz[:, None]
            s = tl.where(nmask[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.exp(s - m_new[:, None])
            alpha = tl.exp(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 1)
            # ---- values
            if BITS == 16:
                v_lo = tl.load(VC + row + rd[None, :], mask=nmask[:, None], other=0.0)
                v_hi = tl.load(VC + row + HALF + rd[None, :], mask=nmask[:, None], other=0.0)
                pp = p.to(v_lo.dtype)
            else:
                if BITS == 8:
                    vc_lo = tl.load(VC + row + rd[None, :], mask=nmask[:, None], other=0)
                    vc_hi = tl.load(VC + row + HALF + rd[None, :], mask=nmask[:, None], other=0)
                else:
                    vp = tl.load(VC + row + rd[None, :], mask=nmask[:, None], other=0)
                    vc_lo = vp & 15
                    vc_hi = vp >> 4
                vrow = VS + g * svs_g + rn[:, None] * svs_p + h * svs_h
                zrow = VZ + g * svs_g + rn[:, None] * svs_p + h * svs_h
                g_lo = (rd // GV)[None, :]
                g_hi = ((rd + HALF) // GV)[None, :]
                vs_lo = tl.load(vrow + g_lo, mask=nmask[:, None], other=0.0).to(tl.float32)
                vs_hi = tl.load(vrow + g_hi, mask=nmask[:, None], other=0.0).to(tl.float32)
                vz_lo = tl.load(zrow + g_lo, mask=nmask[:, None], other=0.0).to(tl.float32)
                vz_hi = tl.load(zrow + g_hi, mask=nmask[:, None], other=0.0).to(tl.float32)
                v_lo = (vc_lo.to(tl.float32) * vs_lo + vz_lo).to(tl.float16)
                v_hi = (vc_hi.to(tl.float32) * vs_hi + vz_hi).to(tl.float16)
                pp = p.to(tl.float16)
            acc_lo = acc_lo * alpha[:, None] + tl.dot(pp, v_lo)
            acc_hi = acc_hi * alpha[:, None] + tl.dot(pp, v_hi)
            m_i = m_new
        base = (gh * C1 + c) * FR + rq
        tl.store(M_out + base, m_i, mask=qmask)
        tl.store(L_out + base, l_i, mask=qmask)
        inv = 1.0 / l_i
        tl.store(O_out + base[:, None] * D + rd[None, :], acc_lo * inv[:, None], mask=qmask[:, None])
        tl.store(O_out + base[:, None] * D + HALF + rd[None, :], acc_hi * inv[:, None], mask=qmask[:, None])

    @triton.jit
    def _suffix_kernel(Q, K, V, SL, M_out, L_out, O_out,
                       F, HK, FR, C_IDX, C1,
                       sq_g, sq_f, sq_h, sk_g, sk_f, sk_s, sk_h,
                       sm_scale,
                       D: tl.constexpr, R: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_N: tl.constexpr):
        gf = tl.program_id(0)
        h = tl.program_id(1)
        g = gf // F
        f = gf % F
        rr = tl.arange(0, BLOCK_R)
        rmask = rr < R
        rd = tl.arange(0, D)
        q = tl.load(Q + g * sq_g + f * sq_f + (h * R + rr)[:, None] * sq_h + rd[None, :],
                    mask=rmask[:, None], other=0.0).to(tl.float32) * sm_scale
        n = tl.load(SL + gf)
        m_i = tl.full([BLOCK_R], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_R], tl.float32)
        acc = tl.zeros([BLOCK_R, D], tl.float32)
        for n0 in range(0, n, BLOCK_N):
            rn = n0 + tl.arange(0, BLOCK_N)
            nmask = rn < n
            off = g * sk_g + f * sk_f + rn[:, None] * sk_s + h * sk_h + rd[None, :]
            k = tl.load(K + off, mask=nmask[:, None], other=0.0)
            v = tl.load(V + off, mask=nmask[:, None], other=0.0)
            s = tl.dot(q.to(k.dtype), tl.trans(k))
            s = tl.where(nmask[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.exp(s - m_new[:, None])
            alpha = tl.exp(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new
        base = ((g * HK + h) * C1 + C_IDX) * FR + f * R + rr
        tl.store(M_out + base, m_i, mask=rmask)          # empty suffix: m = -inf, l = 0, o = 0
        tl.store(L_out + base, l_i, mask=rmask)
        o = acc / tl.maximum(l_i, 1e-30)[:, None]
        tl.store(O_out + base[:, None] * D + rd[None, :], o, mask=rmask[:, None])

    @triton.jit
    def _merge_kernel(M, L, O, Out, C1, HK, FR, so_g, so_f, so_h,
                      D: tl.constexpr, R: tl.constexpr, BLOCK_Q: tl.constexpr):
        gh = tl.program_id(0)
        qb = tl.program_id(1)
        g = gh // HK
        h = gh % HK
        rq = qb * BLOCK_Q + tl.arange(0, BLOCK_Q)
        qmask = rq < FR
        rd = tl.arange(0, D)
        m = tl.full([BLOCK_Q], float("-inf"), tl.float32)
        l = tl.zeros([BLOCK_Q], tl.float32)
        acc = tl.zeros([BLOCK_Q, D], tl.float32)
        for c in range(0, C1):
            base = (gh * C1 + c) * FR + rq
            mc = tl.load(M + base, mask=qmask, other=float("-inf"))
            lc = tl.load(L + base, mask=qmask, other=0.0)
            oc = tl.load(O + base[:, None] * D + rd[None, :], mask=qmask[:, None], other=0.0)
            m_new = tl.maximum(m, mc)
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            a = tl.exp(m - m_safe)
            b = lc * tl.exp(mc - m_safe)
            acc = acc * a[:, None] + oc * b[:, None]
            l = l * a + b
            m = m_new
        out = acc / tl.maximum(l, 1e-30)[:, None]
        ptr = Out + g * so_g + (rq // R)[:, None] * so_f + (h * R + rq % R)[:, None] * so_h + rd[None, :]
        tl.store(ptr, out.to(Out.dtype.element_ty), mask=qmask[:, None])

_GOOD_CFG: dict = {}


def _num_sms(device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def quant_shared_prefix_attention(q, qp, k_suf, v_suf, suf_len, sm_scale=None, chunk=None,
                                  block_n=None):
    """Decode attention for G groups of F forks; the prefix comes from `quantize_prefix`.

    q [G, F, Hq, D]; k_suf, v_suf [G, F, S_max, Hk, D] (fp16/bf16); suf_len [G, F] int32.
    Returns [G, F, Hq, D] in q's dtype. chunk: prefix tokens per program (a multiple of 64);
    by default chosen so the grid covers about two waves of SMs.
    """
    assert HAS_TRITON and q.is_cuda, "needs CUDA + Triton"
    G, F, Hq, D = q.shape
    bits, P = qp["bits"], qp["P"]
    Hk = qp["kc"].shape[2]
    R = Hq // Hk
    FR = F * R
    sm_scale = sm_scale or 1.0 / math.sqrt(D)
    Smax = k_suf.shape[2]
    dev = q.device
    q = q.contiguous()

    key = (bits, D, R, str(q.dtype), torch.cuda.get_device_name(dev))
    cfgs = [_GOOD_CFG[key]] if key in _GOOD_CFG else \
        [(bq, bn, st) for bq in (64, 32, 16) for bn, st in ((64, 2), (32, 2), (32, 1), (16, 1))]
    if block_n:
        cfgs = [(bq, block_n, st) for bq, _, st in cfgs]
    cfgs = [(max(16, min(bq, triton.next_power_of_2(FR))), bn, st) for bq, bn, st in cfgs]

    if chunk is None:
        n_qb = _cdiv(FR, cfgs[0][0])
        want = max(1, (2 * _num_sms(dev)) // max(1, G * Hk * n_qb))
        n_chunks = max(1, min(_cdiv(P, QB), want))
        chunk = _cdiv(_cdiv(P, n_chunks), QB) * QB
    assert chunk % QB == 0, "chunk must be a multiple of 64"
    n_chunks = _cdiv(P, chunk)
    C1 = n_chunks + (1 if Smax > 0 else 0)
    M = torch.empty(G * Hk, C1, FR, device=dev, dtype=torch.float32)
    L = torch.empty_like(M)
    O = torch.empty(G * Hk, C1, FR, D, device=dev, dtype=torch.float32)
    out = torch.empty(G, F, Hq, D, device=dev, dtype=q.dtype)

    kc, vc = qp["kc"], qp["vc"]
    if bits == 16:
        ks = kz = vs = vz = kc                                   # unused
        sks = (0, 0, 0)
        svs = (0, 0, 0)
        GV = D
    else:
        ks, kz, vs, vz, GV = qp["ks"], qp["kz"], qp["vs"], qp["vz"], qp["GV"]
        sks = ks.stride()[:3]
        svs = vs.stride()[:3]

    last = None
    for bq, bn, st in cfgs:
        if QB % bn:
            continue
        try:
            n_qb = _cdiv(FR, bq)
            _prefix_kernel[(n_qb, G * Hk, n_chunks)](
                q, kc, ks, kz, vc, vs, vz, M, L, O,
                P, FR, Hk, chunk, C1,
                q.stride(0), q.stride(1), q.stride(2),
                kc.stride(0), kc.stride(1), kc.stride(2),
                *sks, *svs, sm_scale,
                D=D, R=R, BITS=bits, GV=GV, QBLK=QB, BLOCK_Q=bq, BLOCK_N=bn, num_stages=st)
            _GOOD_CFG[key] = (bq, bn, st)
            break
        except Exception as e:                       # triton OutOfResources on smaller GPUs
            if "out of resource" not in str(e).lower():
                raise
            last = e
    else:
        raise RuntimeError(f"no kernel config fits this GPU: {last}")
    bq = _GOOD_CFG[key][0]

    if Smax > 0:
        ks_, vs_ = k_suf.contiguous(), v_suf.contiguous()
        _suffix_kernel[(G * F, Hk)](
            q, ks_, vs_, suf_len.to(torch.int32).contiguous(), M, L, O,
            F, Hk, FR, n_chunks, C1,
            q.stride(0), q.stride(1), q.stride(2),
            ks_.stride(0), ks_.stride(1), ks_.stride(2), ks_.stride(3), sm_scale,
            D=D, R=R, BLOCK_R=max(16, triton.next_power_of_2(R)), BLOCK_N=32, num_stages=1)
    _merge_kernel[(G * Hk, _cdiv(FR, bq))](
        M, L, O, out, C1, Hk, FR, out.stride(0), out.stride(1), out.stride(2),
        D=D, R=R, BLOCK_Q=bq)
    return out
