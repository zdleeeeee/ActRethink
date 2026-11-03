"""Four-token GDN gate/norm with the original per-head arithmetic."""
import torch
import triton
import triton.language as tl


@triton.jit
def _norm4(O01, O23, Z, W, OUT, SZ,
           H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr):
    tok, h = tl.program_id(0), tl.program_id(1)
    source = tl.where(tok < 2, O01, O23)
    cols = tl.arange(0, BLOCK)
    ok = cols < D
    x = tl.load(source + (tok % 2) * H * D + h * D + cols, ok, other=0.).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x) / D + EPS)
    w = tl.load(W + cols, ok, other=0.).to(tl.float32)
    z = tl.load(Z + tok * SZ + h * D + cols, ok, other=0.).to(tl.float32)
    normalized = (x * inv).to(tl.bfloat16) * w.to(tl.bfloat16)
    silu = (z / (1.0 + tl.exp(-z))).to(tl.bfloat16)
    tl.store(OUT + tok * H * D + h * D + cols, (normalized * silu).to(tl.bfloat16), ok)


def fused_rms_norm_gated_t4(out01, out23, z, w, eps=1e-6):
    assert out01.shape[:2] == (1, 2) and out23.shape == out01.shape
    assert out01.is_contiguous() and out23.is_contiguous()
    h, d = out01.shape[-2:]
    block = triton.next_power_of_2(d)
    out = torch.empty(4, h * d, dtype=torch.bfloat16, device=w.device)
    _norm4[(4, h)](out01, out23, z, w, out, z.stride(-2),
                   H=h, D=d, BLOCK=block, EPS=eps,
                   num_warps=max(1, min(16, block // 64)))
    return out
