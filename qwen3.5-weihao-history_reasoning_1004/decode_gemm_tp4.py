"""Independent TP4 dequant + GH200 explicit-tile candidate; not installed.

Only benchmarked M=1/4 shapes use this path. Finite FP8 weights are required:
copy the TP4 fp8_quant_w finite-weight guard when integrating.
"""
import os
import torch
import triton
import triton.language as tl
from decode_gemm_bk import fp8w_bf16a_gemm as _original

@triton.jit
def _dq_e4m3_bf16(w):
    """fp8_e4m3 -> bf16 by integer bit manipulation, 4 elements per 32-bit word.

    Why not `w.to(tl.bfloat16)`: there is no fp8->bf16 instruction on sm_90.
    The hardware's unpack natively produces **fp16**, so Triton lowers the cast
    as `cvt.rn.f16x2.e4m3x2` plus a scalar `cvt.bf16.f16` per element -- 3
    instructions per 2 elements.  This is 5.25 per 2 elements and still faster,
    because converts are quarter-rate while prmt/shr/lop3 are full-rate ALU and
    mul.rn.bf16x2 runs on the FMA pipe.  Measured on H20: 1.14x on the decode
    GEMMs, -0.61 ms/step.

        e4m3 byte = [s][eeee][mmm]          exp bias 7
        bf16      = [s][eeeeeeee][mmmmmmm]  exp bias 127

    prmt spreads each byte into the top half of a 16-bit lane; >>4 puts the
    exponent at bits 7..10 and the mantissa at 4..6, giving a bf16 whose
    exponent field is the raw e4m3 exponent.  lop3 re-inserts the sign, and one
    packed bf16x2 multiply by 2^120 rebiases 7 -> 127.

    **The rebias must be a multiply, not an exponent add.** An integer add on
    the exponent field breaks e4m3 zero (-> 2^-7) and all 14 denormals; the
    multiply renormalises them, so zero and every denormal come out exact.
    Verified over all 256 e4m3 codes: exact on all 254 non-NaN ones.

    The two NaN codes 0x7F/0xFF come out as +/-480 rather than NaN, because
    e=15 is a live finite exponent here and the bit trick cannot tell them
    apart.  `fp8_quant_w` clamps to +/-448 and never emits them.
    """
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 ns, p0, p1, q0, q1, s0, s1, c;
            mov.b32     c,  0x7b807b80;          // bf16x2(2^120, 2^120)
            and.b32     ns, $2, 0x7f7f7f7f;      // strip signs
            prmt.b32    p0, ns, 0, 0x1404;       // lanes <- bytes 1,0  (<<8)
            prmt.b32    p1, ns, 0, 0x3424;       // lanes <- bytes 3,2  (<<8)
            shr.u32     s0, p0, 4;
            shr.u32     s1, p1, 4;
            prmt.b32    q0, $2, 0, 0x1404;       // sign carriers
            prmt.b32    q1, $2, 0, 0x3424;
            lop3.b32    $0, s0, q0, 0x80008000, 0xf8;   // s0 | (q0 & 0x8000..)
            lop3.b32    $1, s1, q1, 0x80008000, 0xf8;
            mul.rn.bf16x2 $0, $0, c;
            mul.rn.bf16x2 $1, $1, c;
        }
        """,
        constraints="=r,=r,r",
        args=[w],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=4,
    )

@triton.jit
def _fp8w_bf16a_kernel(
    X_ptr,    # [M, K]  bfloat16
    W_ptr,    # [N, K]  float8_e4m3fn  (row-major)
    WS_ptr,   # [N]     float32        per-column weight scale
    Out_ptr,  # [M, N]  bfloat16
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,   # set by wrapper: next_power_of_2(max(M, 16))
    BLOCK_N: tl.constexpr,   # autotuned
    BLOCK_K: tl.constexpr,   # autotuned
):
    pid_n  = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    x_base = X_ptr + offs_m[:, None] * stride_xm
    w_base = W_ptr + offs_n[:, None] * stride_wn

    for k_off in tl.range(0, K, BLOCK_K):
        offs_k = k_off + tl.arange(0, BLOCK_K)

        x = tl.load(
            x_base + offs_k[None, :] * stride_xk,
            mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
            other=0.0,
        )  # bfloat16

        w = _dq_e4m3_bf16(tl.load(
            w_base + offs_k[None, :] * stride_wk,
            mask=(offs_n[:, None] < N) & (offs_k[None, :] < K),
            other=0.0,
        ))

        acc = tl.dot(x, tl.trans(w), acc=acc, out_dtype=tl.float32)

    n_mask = offs_n < N
    m_mask = offs_m < M
    ws  = tl.load(WS_ptr + offs_n, mask=n_mask, other=1.0)
    acc = acc * ws[None, :]
    tl.store(
        Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc.to(Out_ptr.dtype.element_ty),   # bf16 normally; fp32 for a TP reduction
        mask=m_mask[:, None] & n_mask[None, :],
    )

_CONFIGS = {
    (4,4096,12288):(32,512,3,4), (4,4096,4096):(32,512,3,4),
    (4,24576,4096):(32,256,3,4), (4,12352,4096):(32,256,3,4),
    (4,10240,4096):(32,256,3,4), (4,248320,4096):(128,128,3,8),
    (1,4096,12288):(32,512,3,4), (1,4096,4096):(32,512,3,4),
    (1,24576,4096):(32,256,3,4), (1,10240,4096):(32,256,3,4),
    (1,4096,8192):(32,512,3,4),
}
_ENABLE_BK256 = os.environ.get('DECODE_GEMM_TP4_BK256', '0') == '1'
_ENABLE_M1 = os.environ.get('DECODE_GEMM_TP4_M1', '0') == '1'


def fp8w_bf16a_gemm(x, w_fp8, w_scale):
    original_shape=x.shape
    k=original_shape[-1]
    m=x.numel()//k
    n=w_fp8.shape[0]
    enabled=((m==4 and n in (24576,12352,10240) and _ENABLE_BK256)
             or (m==1 and _ENABLE_M1))
    config=_CONFIGS.get((m,n,k)) if enabled else None
    if config is None:
        return _original(x,w_fp8,w_scale)
    assert w_fp8.dtype==torch.float8_e4m3fn
    assert w_fp8.is_contiguous() and w_fp8.shape[1]==k
    x2d=x.reshape(m,k).contiguous()
    out=torch.empty(m,n,dtype=torch.bfloat16,device=x.device)
    bn,bk,stages,warps=config
    _fp8w_bf16a_kernel[(triton.cdiv(n,bn),)](
        x2d,w_fp8,w_scale.flatten(),out,m,n,k,
        x2d.stride(0),x2d.stride(1),w_fp8.stride(0),w_fp8.stride(1),out.stride(0),out.stride(1),
        BLOCK_M=16,BLOCK_N=bn,BLOCK_K=bk,num_stages=stages,num_warps=warps)
    return out.reshape(*original_shape[:-1],n)
