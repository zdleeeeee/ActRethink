"""Hopper M=4 GEMM configurations selected with cold L2 and CUDA Graph replay."""
import torch
import triton
from kernels import fp8w_bf16a_gemm as _original, _fp8w_bf16a_kernel


def fp8w_bf16a_gemm(x, w_fp8, w_scale):
    orig = x.shape
    k = orig[-1]
    m = x.numel() // k
    n = w_fp8.shape[0]
    if m != 4 or n != 4096 or k not in (4096, 12288):
        return _original(x, w_fp8, w_scale)
    x2d = x.reshape(m, k).contiguous()
    out = torch.empty(m, n, dtype=torch.bfloat16, device=x.device)
    _fp8w_bf16a_kernel.fn[(triton.cdiv(n, 32),)](
        x2d, w_fp8, w_scale.flatten(), out, m, n, k,
        x2d.stride(0), x2d.stride(1), w_fp8.stride(0), w_fp8.stride(1),
        out.stride(0), out.stride(1), BLOCK_M=16, BLOCK_N=32, BLOCK_K=512,
        num_warps=4, num_stages=3)
    return out.reshape(*orig[:-1], n)
