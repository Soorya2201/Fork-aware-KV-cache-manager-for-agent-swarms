"""
Tests for the low-bit shared-prefix kernel (kernels/quant_prefix_attn.py).

Mac (CPU): quantize/dequantize error bound, INT4 packing, the score-folding identity the
kernel relies on, and FP16-mode == naive attention.
CARC (CUDA + Triton): the Triton kernels against the torch reference on the same quantized
prefix, including the 32-fork x 16K shape that ran out of shared memory before.

  python kernels/test_quant_prefix.py
"""

import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quant_prefix_attn import (HAS_TRITON, QB, _unpack, dequantize_prefix,  # noqa: E402
                               folded_scores_torch, prefix_nbytes, quant_attention_torch,
                               quant_shared_prefix_attention, quantize_prefix)
from shared_prefix_attn import attention_reference  # noqa: E402


def make(G, F, Hq, Hk, D, P, Smax, device, dtype, seed=0, outlier=True):
    g = torch.Generator(device="cpu").manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    k = r(G, P, Hk, D)
    if outlier:   # a few large constant key channels, as Qwen2.5's k_proj bias produces
        k[..., :4] += 8.0
    suf_len = torch.randint(0, Smax + 1, (G, F), generator=g, dtype=torch.int32)
    t = [r(G, F, Hq, D), k, r(G, P, Hk, D), r(G, F, Smax, Hk, D), r(G, F, Smax, Hk, D)]
    return [x.to(device=device, dtype=dtype) for x in t] + [suf_len.to(device)]


def cpu_tests():
    for bits in (8, 4):
        q, kp, vp, ks, vs, sl = make(2, 3, 8, 2, 64, 200, 9, "cpu", torch.float32)
        qp = quantize_prefix(kp, vp, bits)
        k2, v2 = dequantize_prefix(qp)
        # error <= half a quantization step (+ fp16 rounding of the scale and zero)
        blk = torch.arange(kp.shape[1]) // QB
        kstep = qp["ks"].float()[:, blk]
        assert ((k2 - kp).abs() <= 0.5 * kstep + 2e-3 * kp.abs().clamp(min=1) + 1e-4).all(), bits
        vstep = qp["vs"].float().repeat_interleave(qp["GV"], -1)[:, :kp.shape[1]]
        assert ((v2 - vp).abs() <= 0.5 * vstep + 2e-3 * vp.abs().clamp(min=1) + 1e-4).all(), bits
        # packing: unpack(pack(c)) == c
        if bits == 4:
            c = torch.randint(0, 16, (5, 64), dtype=torch.uint8)
            packed = c[:, :32] | (c[:, 32:] << 4)
            assert torch.equal(_unpack(packed, 4, 64).to(torch.uint8), c)
        # folding: (q * ks) . codes + q . kz == q . dequant(k)
        sm = 1 / math.sqrt(64)
        s_fold = folded_scores_torch(q, qp, sm)
        s_deq = torch.einsum("gfhd,gphd->gfhp", q * sm, k2.repeat_interleave(4, 2))
        err = (s_fold - s_deq).abs().max().item()
        assert err < 1e-3, (bits, err)
        exact = attention_reference(q, kp, vp, ks, vs, sl)
        quant = quant_attention_torch(q, qp, ks, vs, sl)
        rel = ((quant - exact).norm() / exact.norm()).item()
        print(f"INT{bits}: folding identity err {err:.1e}; attention rel err vs FP32 {rel:.2e}; "
              f"prefix {prefix_nbytes(qp) / (2 * kp.numel() * 2):.3f}x the FP16 bytes")
        assert rel < (0.02 if bits == 8 else 0.15), rel
    q, kp, vp, ks, vs, sl = make(1, 4, 4, 2, 32, 100, 17, "cpu", torch.float32)
    qp = quantize_prefix(kp, vp, 16)
    err = (quant_attention_torch(q, qp, ks, vs, sl) - attention_reference(q, kp, vp, ks, vs, sl)).abs().max()
    assert err < 1e-5, err
    print("FP16 mode == naive attention")


def gpu_tests():
    cases = [  # G, F, Hq, Hk, D, P, Smax
        (1, 4, 4, 2, 64, 100, 17),          # P not a multiple of 64
        (2, 8, 28, 4, 128, 1000, 40),       # Qwen2.5-7B heads
        (3, 3, 8, 8, 64, 64, 0),            # no suffix at all
        (4, 13, 28, 4, 128, 6000, 300),
        (1, 32, 28, 4, 128, 16384, 512),    # ran out of shared memory in the FP16 kernel
    ]
    for dtype in (torch.float16, torch.bfloat16):
        for c in cases:
            q, kp, vp, ks, vs, sl = make(*c, device="cuda", dtype=dtype)
            exact = attention_reference(q, kp, vp, ks, vs, sl)
            for bits in (16, 8, 4):
                qp = quantize_prefix(kp, vp, bits)
                ref = quant_attention_torch(q, qp, ks, vs, sl)   # same quantized prefix
                out = quant_shared_prefix_attention(q, qp, ks, vs, sl).float()
                err = (out - ref).abs().max().item()
                rel = ((out - exact).norm() / exact.norm()).item()
                tol = 3e-2 if dtype == torch.float16 else 6e-2
                assert err < tol, (c, bits, dtype, err)
                print(f"{str(dtype)[6:]:>8} INT{bits:<2} {c}: kernel vs torch {err:.1e}, vs FP32 rel {rel:.2e}")


def main():
    cpu_tests()
    if HAS_TRITON and torch.cuda.is_available():
        gpu_tests()
    else:
        print("Triton/CUDA not available: kernel tests skipped (run on CARC)")


if __name__ == "__main__":
    main()
