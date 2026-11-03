"""Fused sliding copy and BF16 RoPE rotation with an overlap-safe scratch buffer."""
import torch
import triton
import triton.language as tl


@triton.jit
def _gather_rotate(P, S, C, SN, n, offset, drop,
                   CAP: tl.constexpr, WIDTH: tl.constexpr, HD: tl.constexpr,
                   RD: tl.constexpr, LAYERS: tl.constexpr, BLOCK: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    group = tl.program_id(1)
    ptr = tl.load(P + group).to(tl.pointer_type(tl.bfloat16))
    src = pos + (offset + drop) * WIDTH
    valid = pos < n * WIDTH
    val = tl.load(ptr + src, valid, 0).to(tl.float32)
    if group < LAYERS:
        d = pos % HD
        partner = tl.where(d < RD // 2, d + RD // 2, d - RD // 2)
        other = tl.load(ptr + src - d + partner, valid & (d < RD), 0).to(tl.float32)
        other = tl.where(d < RD // 2, -other, other)
        cos = tl.load(C + d, d < RD, 0).to(tl.float32)
        sin = tl.load(SN + d, d < RD, 0).to(tl.float32)
        # Eager PyTorch rounds EACH BF16 multiply, then rounds the subtraction.
        left = (val * cos).to(tl.bfloat16).to(tl.float32)
        right = (other * sin).to(tl.bfloat16).to(tl.float32)
        val = tl.where(d < RD, left - right, val)
    tl.store(S + group * CAP * WIDTH + pos, val, valid)


@triton.jit
def _scatter(P, S, n, offset, CAP: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    group = tl.program_id(1)
    ptr = tl.load(P + group).to(tl.pointer_type(tl.bfloat16))
    valid = pos < n * WIDTH
    val = tl.load(S + group * CAP * WIDTH + pos, valid, 0)
    tl.store(ptr + pos + offset * WIDTH, val, valid)


def fused_slide(ex, offset, seq, drop, rope_count):
    layers = list(ex.kv.values())
    kc = layers[0][0]
    assert kc.dtype == torch.bfloat16 and kc.is_contiguous() and kc.shape[0] == 1
    capacity, heads, dim = kc.shape[1:]
    if not hasattr(ex, "_slide_ptrs"):
        tensors = [pair[0] for pair in layers] + [pair[1] for pair in layers]
        assert all(t.is_contiguous() and t.shape == kc.shape for t in tensors)
        ex._slide_ptrs = torch.tensor([t.data_ptr() for t in tensors], device=kc.device, dtype=torch.int64)
        ex._slide_scratch = torch.empty((len(tensors), capacity, heads, dim), device=kc.device, dtype=kc.dtype)
    n = seq - drop - offset
    if n <= 0:
        return
    cos, sin = ex._spinback_factors(rope_count)
    grid = (triton.cdiv(n * heads * dim, 2048), len(layers) * 2)
    _gather_rotate[grid](ex._slide_ptrs, ex._slide_scratch, cos, sin, n, offset, drop,
                        capacity, heads * dim, dim, cos.numel(), len(layers), 2048,
                        enable_fp_fusion=False)
    _scatter[grid](ex._slide_ptrs, ex._slide_scratch, n, offset, capacity, heads * dim, 2048)
