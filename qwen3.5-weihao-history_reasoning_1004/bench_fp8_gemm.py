"""
FP8 GEMM benchmark for small-M decode (M=1–8).

Compares:
  1. _scaled_mm baseline  (ATen FP8 dispatch, current engine path)
  2. Triton kernel: A in BF16, B in FP8 E4M3, dequant B on load → BF16 MMA
     — eliminates per-row aten::max + activation quantization entirely

9B decode shapes:
  q_proj   : [M, 4096] × [4096, 4096]
  k_proj   : [M, 4096] × [4096, 1024]
  v_proj   : [M, 4096] × [4096, 1024]
  o_proj   : [M, 4096] × [4096, 4096]
  gate_up  : [M, 4096] × [4096, 8192]   (merged gate+up, Step 17)
  down_proj: [M, 8192] × [8192, 4096]
  lm_head  : [M, 4096] × [4096, 32000]  (BF16 in vLLM, FP8 in ours)

All M=1 shapes are strictly bandwidth-bound on a 5090 (1800 GB/s):
  e.g. gate_up weights 4096×8192 FP8 = 32 MB → 17.8 µs at peak BW
"""
import torch
import triton
import triton.language as tl
import argparse
from typing import Optional

# ── dtype helpers ─────────────────────────────────────────────────────────────
FP8 = torch.float8_e4m3fn
BF16 = torch.bfloat16
FP32 = torch.float32


def get_device_info():
    props = torch.cuda.get_device_properties(0)
    name = props.name
    bw_GBs = {"RTX 5090": 1800.0, "RTX 4070": 256.0, "H100": 3350.0, "A100": 2000.0}
    tf_BF16 = {"RTX 5090": 838.0, "RTX 4070": 82.6, "H100": 1979.0, "A100": 312.0}
    bw = next((v for k, v in bw_GBs.items() if k in name), None)
    tf = next((v for k, v in tf_BF16.items() if k in name), None)
    return name, bw, tf


_l2_bytes = torch.cuda.get_device_properties(0).L2_cache_size
_cache    = torch.empty(_l2_bytes, dtype=torch.uint8, device="cuda")
_dummy_a  = torch.randn(512, 512, dtype=torch.float32, device="cuda")
_dummy_b  = torch.randn(512, 512, dtype=torch.float32, device="cuda")

def median_ms(fn, warmup=20, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends   = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for s, e in zip(starts, ends):
        _cache.zero_()          # flush L2
        s.record()
        fn()
        _dummy_a @ _dummy_b     # keep GPU busy so end-event lands correctly
        e.record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return times[iters // 2]


# ── Triton kernel: BF16-A × FP8-B → BF16-C ──────────────────────────────────
# B stored as [N, K] (output-major).  scale_b: [N] per output-row, precomputed.
# No activation quantization — A stays BF16.

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=nw, num_stages=ns)
        for bn in [64, 128, 256]
        for bk in [64, 128, 256]
        for nw in [4, 8]
        for ns in [2, 3, 4]
        if bn * bk <= 256 * 256  # cap shared memory
    ],
    key=["N", "K"],
)
@triton.jit
def fp8_gemm_bf16a_kernel(
    A_ptr, B_ptr, scale_b_ptr, C_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,   # fixed at call site = next_pow2(M), min 16
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """
    A : [M,  K]  BF16  — activations (not quantized)
    B : [N,  K]  FP8   — weights, output-major
    scale_b : [N] FP32 — per output-row static scale (weight_scale / FP8_MAX)
    C : [M,  N]  BF16  — output
    """
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    A_base = A_ptr + offs_m[:, None] * stride_am
    B_base = B_ptr + offs_n[:, None] * stride_bn

    for k in range(0, tl.cdiv(K, BLOCK_K)):
        offs_k = k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_m = offs_m[:, None] < M
        mask_k = offs_k[None, :] < K
        mask_n = offs_n[:, None] < N

        # A tile: [BLOCK_M, BLOCK_K] BF16
        a = tl.load(A_base + offs_k[None, :] * stride_ak,
                    mask=mask_m & mask_k, other=0.0)

        # B tile: [BLOCK_N, BLOCK_K] FP8 — dequant to BF16 on load
        b_fp8 = tl.load(B_base + offs_k[None, :] * stride_bk,
                        mask=mask_n & mask_k, other=0.0)
        b = b_fp8.to(tl.bfloat16)   # FP8 → BF16, no multiply yet (scale at end)

        # MMA: [BLOCK_M, BLOCK_K] × [BLOCK_K, BLOCK_N]
        acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.float32)

    # Apply per-output-row scale (broadcast over M)
    scale = tl.load(scale_b_ptr + offs_n, mask=offs_n < N, other=1.0)
    acc = acc * scale[None, :]

    # Store [BLOCK_M, BLOCK_N] → C
    c_m = offs_m[:, None]
    c_n = offs_n[None, :]
    tl.store(C_ptr + c_m * stride_cm + c_n * stride_cn,
             acc.to(tl.bfloat16),
             mask=(c_m < M) & (c_n < N))


def fp8_gemm_bf16a(a_bf16: torch.Tensor, b_fp8: torch.Tensor,
                   scale_b: torch.Tensor) -> torch.Tensor:
    """
    a_bf16 : [M, K]  BF16
    b_fp8  : [N, K]  FP8 E4M3   (weights stored output-major)
    scale_b: [N]     FP32
    returns: [M, N]  BF16
    """
    M, K = a_bf16.shape
    N, K2 = b_fp8.shape
    assert K == K2
    assert a_bf16.is_contiguous()
    assert b_fp8.is_contiguous()

    BLOCK_M = max(16, triton.next_power_of_2(M))
    C = torch.empty(M, N, dtype=BF16, device=a_bf16.device)

    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), triton.cdiv(M, BLOCK_M))
    fp8_gemm_bf16a_kernel[grid](
        a_bf16, b_fp8, scale_b, C,
        M, N, K,
        a_bf16.stride(0), a_bf16.stride(1),
        b_fp8.stride(0),  b_fp8.stride(1),
        C.stride(0),      C.stride(1),
        BLOCK_M=BLOCK_M,
    )
    return C


# ── _scaled_mm baseline ───────────────────────────────────────────────────────

def scaled_mm_baseline(a_bf16: torch.Tensor, b_fp8: torch.Tensor,
                       scale_b: torch.Tensor) -> torch.Tensor:
    """
    Mimics the current engine path:
      1. Quantize A to FP8 with per-row scale (aten::max + cast)
      2. _scaled_mm(A_fp8, B_fp8.T, scale_a, scale_b)
    B stored [N, K] so we pass B.T [K, N] to _scaled_mm.
    """
    M, K = a_bf16.shape
    # per-row quantization (the expensive part we want to eliminate)
    a_abs_max = a_bf16.abs().max(dim=1, keepdim=True).values.clamp(min=1e-12)
    FP8_MAX = 448.0  # E4M3
    scale_a = (a_abs_max / FP8_MAX).to(FP32)
    a_fp8 = (a_bf16 / scale_a).to(FP8)
    # _scaled_mm: B must be [K, N] with stride(0)==1 (column-major)
    # b_fp8 is [N, K] row-major → .T gives [K, N] with strides [1, K] ✓
    b_t = b_fp8.T   # [K, N], stride(0)=1
    out = torch._scaled_mm(a_fp8, b_t,
                           scale_a=scale_a,
                           scale_b=scale_b.unsqueeze(0),
                           out_dtype=BF16)
    return out


# ── BW-bound SOL helper ───────────────────────────────────────────────────────

def sol_str(ms, M, N, K, peak_bw, peak_tf):
    weight_bytes = N * K        # FP8 = 1 byte/element
    act_bytes    = M * K * 2    # BF16 = 2 bytes
    out_bytes    = M * N * 2    # BF16
    bw_bytes     = weight_bytes + act_bytes + out_bytes
    flops        = 2 * M * N * K

    parts = [f"{ms*1e3:.1f} µs"]
    if peak_bw:
        parts.append(f"BW-SOL {bw_bytes / (peak_bw*1e9) / (ms/1e3) * 100:.0f}%")
    if peak_tf:
        parts.append(f"FLOP-SOL {flops / (peak_tf*1e12) / (ms/1e3) * 100:.0f}%")
    parts.append(f"peak-BW {weight_bytes/(peak_bw*1e9)*1e6:.1f} µs" if peak_bw else "")
    return "  ".join(p for p in parts if p)


# ── numerical check ───────────────────────────────────────────────────────────

def check_close(name, ref, out, atol=1e-1):
    diff = (ref.float() - out.float()).abs()
    ok = diff.max().item() < atol
    print(f"  {name}: max_diff={diff.max().item():.4f}  mean_diff={diff.mean().item():.5f}  {'OK' if ok else 'FAIL'}")


# ── main benchmark ────────────────────────────────────────────────────────────

SHAPES_9B = [
    ("q_proj",    4096, 4096),
    ("k_proj",    4096, 1024),
    ("o_proj",    4096, 4096),
    ("gate_up",   4096, 8192),   # merged, Step 17
    ("down_proj", 8192, 4096),
    ("lm_head",   4096, 32000),
]

SHAPES_08B = [
    ("q_proj",    1536, 1536),
    ("k_proj",    1536,  256),
    ("o_proj",    1536, 1536),
    ("gate_up",   1536, 8960),
    ("down_proj", 8960, 1536),
    ("lm_head",   1536, 32000),
]


def bench_shape(M, K, N, name, peak_bw, peak_tf):
    a_bf16  = torch.randn(M, K, dtype=BF16, device="cuda")
    b_fp8   = torch.randn(N, K, dtype=FP32, device="cuda").clamp(-1, 1).to(FP8)
    scale_b = torch.rand(N, dtype=FP32, device="cuda") * 0.01 + 0.001  # [N]

    # correctness: both vs BF16 reference (a @ dequant(b) * scale_b)
    b_ref = b_fp8.to(BF16) * scale_b[:, None]          # dequantized weights [N, K]
    ref   = (a_bf16.float() @ b_ref.T.float()).to(BF16) # [M, N]
    out   = fp8_gemm_bf16a(a_bf16, b_fp8, scale_b)
    check_close("triton vs ref", ref, out)

    ms_ref    = median_ms(lambda: scaled_mm_baseline(a_bf16, b_fp8, scale_b))
    ms_triton = median_ms(lambda: fp8_gemm_bf16a(a_bf16, b_fp8, scale_b))

    print(f"\n  {name:12s}  M={M} K={K} N={N}")
    print(f"    _scaled_mm : {sol_str(ms_ref,    M, N, K, peak_bw, peak_tf)}")
    print(f"    triton     : {sol_str(ms_triton, M, N, K, peak_bw, peak_tf)}  ({ms_ref/ms_triton:.2f}×)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["9B", "0.8B"], default="9B")
    parser.add_argument("--m-values", type=int, nargs="+", default=[1, 2, 4, 8])
    args = parser.parse_args()

    name, peak_bw, peak_tf = get_device_info()
    print(f"Device: {name}  BW={peak_bw} GB/s  BF16={peak_tf} TFLOPS")

    shapes = SHAPES_9B if args.model == "9B" else SHAPES_08B

    for M in args.m_values:
        print(f"\n{'═'*70}")
        print(f"M = {M}  (batch / spec tokens)")
        print(f"{'═'*70}")
        for sname, K, N in shapes:
            bench_shape(M, K, N, sname, peak_bw, peak_tf)


if __name__ == "__main__":
    main()
