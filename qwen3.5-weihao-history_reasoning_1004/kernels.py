"""
Custom Triton kernels for the Qwen3.5 inference stack.

Kernels
-------
gemma_rms_norm(x, w)
    Fused GemmaRMSNorm: out = (x / rms(x)) * (1 + w).
    fp32 RMS accumulation; intermediate bf16 cast before weight multiply
    matches the original eager formula's cast order exactly (bit-exact).
    Handles non-contiguous input strides (q/k head tensors after chunk()).

spec_sample_t4(p_f, q_f, draft_ids, log_rand_accept, seed)
    Fused speculative sampling for T=4 spec decode.  Grid [4]; 2 passes per slot:
    online LSE then Gumbel-argmax.  Accept decisions computed inline.  Returns
    (accept [3] int32, sampled_ids [4] int32) — one GPU→CPU sync total.

fused_rms_norm_gated(out, z, w)
    FusedRMSNormGated: RMSNorm(out) * silu(z), per head.
    Used in DeltaNet _gate_norm. Replaces the eager multi-kernel path
    (pow2 + mean + rsqrt + mul + cast + mul + silu + mul = 8 kernels -> 1).

fused_rms_norm_fp8(x, w) -> (fp8_out, scale_a)
    GemmaRMSNorm + FP8 quantise in one kernel. Eliminates BF16 intermediate.
    For decode (T=1). scale_a is the activation scale for torch._scaled_mm.

fused_add_rms_norm_fp8(x, r, w) -> (fp8_out, scale_a)
    x += r in-place, then GemmaRMSNorm + FP8 quant. Fuses the residual add
    that sits between every pair of matmuls in the transformer decode loop.

fused_silu_mul_fp8(gate, up) -> (fp8_out, scale_a)
    silu(gate) * up + FP8 quantise. Replaces 3 eager kernels (silu, mul,
    quant_act) between FFN gate/up projections and down projection.

fused_sigmoid_mul_fp8(out, gate) -> (fp8_out, scale_a)
    out * sigmoid(gate) + FP8 quantise. Replaces 3 eager kernels between
    flash_attn output and o_proj.

fused_rms_norm_gated_fp8(out, z, w) -> (fp8_out, scale_a)
    Per-head RMSNorm(out) * w * silu(z), then FP8 quantise over the full
    concatenated inner dimension per token. Used for DeltaNet output before
    out_proj. out/z: [tokens, H, D]; w: [D]. fp8_out: [tokens, H*D].

fused_qk_norm_rope(qkv, qn, kn, cos, sin) -> (q, k)
    GemmaRMSNorm + RoPE for q and k heads in one kernel, reading directly
    from the QKV projection output. Replaces 2x gemma_rms_norm + apply_rope
    (5-6 kernels -> 1). q/k: [B*T, Q/KV_HEADS, HEAD_DIM].

fused_qk_norm_rope_prefill(qkv, qn, kn, cos, sin) -> (q, k, gate)
    Prefill variant: BLOCK_T tiling along T for weight-load amortisation.
    Also extracts gate contiguously, eliminating the implicit reshape copy.
    cos/sin: [T, ROT_HALF]. Returns q [B*T, Q_HEADS, HEAD_DIM],
    k [B*T, KV_HEADS, HEAD_DIM], gate [B*T, Q_HEADS, HEAD_DIM].

Run unit tests:
    python kernels.py
"""
import torch
import triton
import triton.language as tl
from decode_dequant import _dq_e4m3_bf16

_DEVICE = "cuda"


# ══════════════════════════════════════════════════════════════════════════════
# § 1  GemmaRMSNorm
# ══════════════════════════════════════════════════════════════════════════════

@triton.jit
def _gemma_rms_norm_kernel(
    X_ptr, W_ptr, O_ptr,
    stride_x_row,
    D:     tl.constexpr,
    BLOCK: tl.constexpr,
    EPS:   tl.constexpr,
):
    row   = tl.program_id(0)
    X_ptr = X_ptr + row * stride_x_row
    O_ptr = O_ptr + row * D

    ss = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, D, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        x    = tl.load(X_ptr + cols, mask=cols < D, other=0.0).to(tl.float32)
        ss  += x * x
    rms_inv = tl.rsqrt(tl.sum(ss) / D + EPS)

    for off in range(0, D, BLOCK):
        cols   = off + tl.arange(0, BLOCK)
        mask   = cols < D
        x      = tl.load(X_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        w      = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        normed = (x * rms_inv).to(tl.bfloat16)
        tl.store(O_ptr + cols, normed * (1.0 + w).to(tl.bfloat16), mask=mask)


def gemma_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """GemmaRMSNorm: out = (x / rms(x)) * (1 + w).  x: [..., D]  w: [D]."""
    orig_shape = x.shape
    x2d  = x.reshape(-1, orig_shape[-1])
    rows, D = x2d.shape
    out  = torch.empty(rows, D, dtype=x.dtype, device=x.device)
    BLOCK = triton.next_power_of_2(D)
    _gemma_rms_norm_kernel[(rows,)](
        x2d, w, out,
        x2d.stride(0),
        D=D, BLOCK=BLOCK, EPS=eps,
        num_warps=max(1, min(16, BLOCK // 64)),
    )
    return out.reshape(orig_shape)


# ══════════════════════════════════════════════════════════════════════════════
# § 2  FusedRMSNormGated
# ══════════════════════════════════════════════════════════════════════════════

@triton.jit
def _fused_rms_norm_gated_kernel(
    X_ptr, Z_ptr, W_ptr, O_ptr,
    stride_x_row, stride_z_row,
    D:     tl.constexpr,
    BLOCK: tl.constexpr,
    EPS:   tl.constexpr,
):
    row   = tl.program_id(0)
    X_ptr = X_ptr + row * stride_x_row
    Z_ptr = Z_ptr + row * stride_z_row
    O_ptr = O_ptr + row * D

    ss = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, D, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        x    = tl.load(X_ptr + cols, mask=cols < D, other=0.0).to(tl.float32)
        ss  += x * x
    rms_inv = tl.rsqrt(tl.sum(ss) / D + EPS)

    for off in range(0, D, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < D
        x    = tl.load(X_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        w    = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        z    = tl.load(Z_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        normed = (x * rms_inv).to(tl.bfloat16)
        silu_z = (z / (1.0 + tl.exp(-z))).to(tl.bfloat16)
        tl.store(O_ptr + cols, normed * w.to(tl.bfloat16) * silu_z, mask=mask)


def fused_rms_norm_gated(
    x: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """RMSNorm(x) * w * silu(z).  x, z: [..., D]  w: [D].  Output: same shape as x."""
    orig_shape = x.shape
    D    = orig_shape[-1]
    x2d  = x.reshape(-1, D)
    z2d  = z.reshape(-1, D)
    rows = x2d.shape[0]
    out  = torch.empty(rows, D, dtype=x.dtype, device=x.device)
    BLOCK = triton.next_power_of_2(D)
    _fused_rms_norm_gated_kernel[(rows,)](
        x2d, z2d, w, out,
        x2d.stride(0), z2d.stride(0),
        D=D, BLOCK=BLOCK, EPS=eps,
        num_warps=max(1, min(16, BLOCK // 64)),
    )
    return out.reshape(orig_shape)


# ══════════════════════════════════════════════════════════════════════════════
# § 2b  GemmaRMSNorm + FP8 quantise
# ══════════════════════════════════════════════════════════════════════════════

_FP8MAX_TRITON = 448.0

@triton.jit
def _rms_norm_fp8_kernel(
    X_ptr, W_ptr, FP8_ptr, SCALE_ptr,
    stride_x_row,
    D:       tl.constexpr,
    BLOCK:   tl.constexpr,
    EPS:     tl.constexpr,
    FP8MAX:  tl.constexpr,
):
    row   = tl.program_id(0)
    X_ptr = X_ptr + row * stride_x_row

    ss = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, D, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        x    = tl.load(X_ptr + cols, mask=cols < D, other=0.0).to(tl.float32)
        ss  += x * x
    rms_inv = tl.rsqrt(tl.sum(ss) / D + EPS)

    amax = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, D, BLOCK):
        cols   = off + tl.arange(0, BLOCK)
        mask   = cols < D
        x      = tl.load(X_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        w      = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        normed = (x * rms_inv).to(tl.bfloat16) * (1.0 + w).to(tl.bfloat16)
        amax   = tl.maximum(amax, tl.abs(normed.to(tl.float32)))
    amax_val  = tl.maximum(tl.max(amax), 1e-12)
    scale     = amax_val / FP8MAX
    inv_scale = FP8MAX / amax_val
    tl.store(SCALE_ptr + row, scale.to(tl.float32))

    for off in range(0, D, BLOCK):
        cols   = off + tl.arange(0, BLOCK)
        mask   = cols < D
        x      = tl.load(X_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        w      = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        normed = (x * rms_inv).to(tl.bfloat16) * (1.0 + w).to(tl.bfloat16)
        q      = tl.clamp(normed.to(tl.float32) * inv_scale, -FP8MAX, FP8MAX).to(tl.float8e4nv)
        tl.store(FP8_ptr + row * D + cols, q, mask=mask)


def fused_rms_norm_fp8(
    x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """GemmaRMSNorm + FP8 quantise, per-token scales. Returns (fp8_out [...,D], scale_a [rows,1])."""
    orig_shape = x.shape
    x2d  = x.reshape(-1, orig_shape[-1])
    rows, D = x2d.shape
    fp8_out  = torch.empty(rows, D, dtype=torch.float8_e4m3fn, device=x.device)
    scale_a  = torch.empty(rows, 1, dtype=torch.float32, device=x.device)
    BLOCK    = triton.next_power_of_2(D)
    _rms_norm_fp8_kernel[(rows,)](
        x2d, w, fp8_out, scale_a,
        x2d.stride(0),
        D=D, BLOCK=BLOCK, EPS=eps, FP8MAX=_FP8MAX_TRITON,
        num_warps=max(1, min(16, BLOCK // 64)),
    )
    return fp8_out.reshape(*orig_shape[:-1], D), scale_a


# ══════════════════════════════════════════════════════════════════════════════
# § 2c  Residual add + GemmaRMSNorm + FP8 quantise
# ══════════════════════════════════════════════════════════════════════════════
#
# Fuses: x += r  (in-place)  →  GemmaRMSNorm(x, w)  →  FP8 quant
# Eliminates the standalone residual-add kernel that sits between every
# matmul pair in the transformer decode loop.
#
# Three passes per row:
#   Pass 1: new_x = x + r; write to X in-place; accumulate SS for rms_inv.
#   Pass 2: load updated X; apply norm; track amax → scale.
#   Pass 3: load updated X; write FP8.
# All three passes fit in L1 cache for D=1024 (3×2KB per row).

@triton.jit
def _fused_add_rms_norm_fp8_kernel(
    X_ptr, R_ptr, W_ptr, FP8_ptr, SCALE_ptr,
    stride_x_row, stride_r_row,
    D:      tl.constexpr,
    BLOCK:  tl.constexpr,
    EPS:    tl.constexpr,
    FP8MAX: tl.constexpr,
):
    row   = tl.program_id(0)
    X_ptr = X_ptr + row * stride_x_row
    R_ptr = R_ptr + row * stride_r_row

    # Pass 1: x += r in-place; accumulate SS on the updated value
    ss = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, D, BLOCK):
        cols  = off + tl.arange(0, BLOCK)
        mask  = cols < D
        x     = tl.load(X_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        r     = tl.load(R_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        new_x = x + r
        tl.store(X_ptr + cols, new_x.to(tl.bfloat16), mask=mask)
        ss   += new_x * new_x
    rms_inv = tl.rsqrt(tl.sum(ss) / D + EPS)

    # Pass 2: compute normed, track amax
    amax = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, D, BLOCK):
        cols   = off + tl.arange(0, BLOCK)
        mask   = cols < D
        x      = tl.load(X_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        w      = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        normed = (x * rms_inv).to(tl.bfloat16) * (1.0 + w).to(tl.bfloat16)
        amax   = tl.maximum(amax, tl.abs(normed.to(tl.float32)))
    amax_val  = tl.maximum(tl.max(amax), 1e-12)
    inv_scale = FP8MAX / amax_val
    tl.store(SCALE_ptr + row, (amax_val / FP8MAX).to(tl.float32))

    # Pass 3: write FP8
    for off in range(0, D, BLOCK):
        cols   = off + tl.arange(0, BLOCK)
        mask   = cols < D
        x      = tl.load(X_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        w      = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        normed = (x * rms_inv).to(tl.bfloat16) * (1.0 + w).to(tl.bfloat16)
        q      = tl.clamp(normed.to(tl.float32) * inv_scale, -FP8MAX, FP8MAX).to(tl.float8e4nv)
        tl.store(FP8_ptr + row * D + cols, q, mask=mask)


def fused_add_rms_norm_fp8(
    x: torch.Tensor, r: torch.Tensor, w: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """Add r to x in-place, then GemmaRMSNorm + FP8 quant.

    x : [..., D]  bf16  modified in-place (x += r)
    r : [..., D]  bf16  residual
    w : [D]       bf16  norm weight
    Returns: (fp8_out [..., D], scale_a [rows, 1])
    """
    orig_shape = x.shape
    D   = orig_shape[-1]
    x2d = x.reshape(-1, D)
    r2d = r.reshape(-1, D)
    rows    = x2d.shape[0]
    fp8_out = torch.empty(rows, D, dtype=torch.float8_e4m3fn, device=x.device)
    scale_a = torch.empty(rows, 1, dtype=torch.float32, device=x.device)
    BLOCK   = triton.next_power_of_2(D)
    _fused_add_rms_norm_fp8_kernel[(rows,)](
        x2d, r2d, w, fp8_out, scale_a,
        x2d.stride(0), r2d.stride(0),
        D=D, BLOCK=BLOCK, EPS=eps, FP8MAX=_FP8MAX_TRITON,
        num_warps=max(1, min(16, BLOCK // 64)),
    )
    return fp8_out.reshape(*orig_shape[:-1], D), scale_a


# ══════════════════════════════════════════════════════════════════════════════
# § 2d  silu(gate) * up + FP8 quantise
# ══════════════════════════════════════════════════════════════════════════════
#
# Fuses the FFN sequence between gate/up projections and down projection:
#   F.silu(gate) * up  ->  fp8_quant_act(result)

@triton.jit
def _fused_silu_mul_fp8_kernel(
    GATE_ptr, UP_ptr, FP8_ptr, SCALE_ptr,
    stride_row,
    D:      tl.constexpr,
    BLOCK:  tl.constexpr,
    FP8MAX: tl.constexpr,
):
    row      = tl.program_id(0)
    GATE_ptr = GATE_ptr + row * stride_row
    UP_ptr   = UP_ptr   + row * stride_row

    amax = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, D, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < D
        g    = tl.load(GATE_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        u    = tl.load(UP_ptr   + cols, mask=mask, other=0.0).to(tl.float32)
        act  = (g / (1.0 + tl.exp(-g))) * u
        amax = tl.maximum(amax, tl.abs(act))
    amax_val  = tl.maximum(tl.max(amax), 1e-12)
    inv_scale = FP8MAX / amax_val
    tl.store(SCALE_ptr + row, (amax_val / FP8MAX).to(tl.float32))

    for off in range(0, D, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < D
        g    = tl.load(GATE_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        u    = tl.load(UP_ptr   + cols, mask=mask, other=0.0).to(tl.float32)
        act  = (g / (1.0 + tl.exp(-g))) * u
        q    = tl.clamp(act * inv_scale, -FP8MAX, FP8MAX).to(tl.float8e4nv)
        tl.store(FP8_ptr + row * D + cols, q, mask=mask)


def fused_silu_mul_fp8(
    gate: torch.Tensor, up: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """silu(gate) * up + FP8 quant. gate, up: [..., D]. Returns (fp8_out, scale_a [rows,1])."""
    orig_shape = gate.shape
    D       = orig_shape[-1]
    gate2d  = gate.reshape(-1, D)
    up2d    = up.reshape(-1, D)
    rows    = gate2d.shape[0]
    fp8_out = torch.empty(rows, D, dtype=torch.float8_e4m3fn, device=gate.device)
    scale_a = torch.empty(rows, 1, dtype=torch.float32, device=gate.device)
    BLOCK   = triton.next_power_of_2(D)
    _fused_silu_mul_fp8_kernel[(rows,)](
        gate2d, up2d, fp8_out, scale_a,
        gate2d.stride(0),
        D=D, BLOCK=BLOCK, FP8MAX=_FP8MAX_TRITON,
        num_warps=max(1, min(16, BLOCK // 64)),
    )
    return fp8_out.reshape(*orig_shape[:-1], D), scale_a


# ══════════════════════════════════════════════════════════════════════════════
# § 2e  out * sigmoid(gate) + FP8 quantise
# ══════════════════════════════════════════════════════════════════════════════
#
# Fuses the sequence between flash_attn and o_proj:
#   out.reshape(B,T,-1) * torch.sigmoid(gate)  ->  fp8_quant_act(result)

@triton.jit
def _fused_sigmoid_mul_fp8_kernel(
    OUT_ptr, GATE_ptr, FP8_ptr, SCALE_ptr,
    stride_row,
    D:      tl.constexpr,
    BLOCK:  tl.constexpr,
    FP8MAX: tl.constexpr,
):
    row      = tl.program_id(0)
    OUT_ptr  = OUT_ptr  + row * stride_row
    GATE_ptr = GATE_ptr + row * stride_row

    amax = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, D, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < D
        o    = tl.load(OUT_ptr  + cols, mask=mask, other=0.0).to(tl.float32)
        g    = tl.load(GATE_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        act  = o * (1.0 / (1.0 + tl.exp(-g)))
        amax = tl.maximum(amax, tl.abs(act))
    amax_val  = tl.maximum(tl.max(amax), 1e-12)
    inv_scale = FP8MAX / amax_val
    tl.store(SCALE_ptr + row, (amax_val / FP8MAX).to(tl.float32))

    for off in range(0, D, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < D
        o    = tl.load(OUT_ptr  + cols, mask=mask, other=0.0).to(tl.float32)
        g    = tl.load(GATE_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        act  = o * (1.0 / (1.0 + tl.exp(-g)))
        q    = tl.clamp(act * inv_scale, -FP8MAX, FP8MAX).to(tl.float8e4nv)
        tl.store(FP8_ptr + row * D + cols, q, mask=mask)


def fused_sigmoid_mul_fp8(
    out: torch.Tensor, gate: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """out * sigmoid(gate) + FP8 quant. out, gate: [..., D]. Returns (fp8_out, scale_a [rows,1])."""
    orig_shape = out.shape
    D       = orig_shape[-1]
    out2d   = out.reshape(-1, D)
    gate2d  = gate.reshape(-1, D)
    rows    = out2d.shape[0]
    fp8_out = torch.empty(rows, D, dtype=torch.float8_e4m3fn, device=out.device)
    scale_a = torch.empty(rows, 1, dtype=torch.float32, device=out.device)
    BLOCK   = triton.next_power_of_2(D)
    _fused_sigmoid_mul_fp8_kernel[(rows,)](
        out2d, gate2d, fp8_out, scale_a,
        out2d.stride(0),
        D=D, BLOCK=BLOCK, FP8MAX=_FP8MAX_TRITON,
        num_warps=max(1, min(16, BLOCK // 64)),
    )
    return fp8_out.reshape(*orig_shape[:-1], D), scale_a


# ══════════════════════════════════════════════════════════════════════════════
# § 2f  Per-head RMSNorm * silu(z) + FP8 quantise  (DeltaNet output)
# ══════════════════════════════════════════════════════════════════════════════
#
# Fuses the DeltaNet output sequence (between GDR recurrent and out_proj):
#   rms_norm(out, w) per head  ->  * silu(z)  ->  fp8_quant_act over inner dim
#
# Each CTA = one token. RMSNorm is per head (D=128); FP8 quant is per token
# (over H*D=2048). Two passes: pass 1 tracks global amax, pass 2 writes FP8.
#
# Inputs : out   [tokens, H, D]  bf16  contiguous
#          z     [tokens, H, D]  bf16  contiguous
#          w     [D]             bf16
# Outputs: fp8   [tokens, H*D]  fp8e4m3fn
#          scale [tokens, 1]    f32

@triton.jit
def _fused_rms_norm_gated_fp8_kernel(
    OUT_ptr, Z_ptr, W_ptr, FP8_ptr, SCALE_ptr,
    stride_out_tok, stride_out_head,
    stride_z_tok,   stride_z_head,
    H:      tl.constexpr,
    D:      tl.constexpr,
    BLOCK:  tl.constexpr,
    EPS:    tl.constexpr,
    FP8MAX: tl.constexpr,
):
    tok      = tl.program_id(0)
    base_out = OUT_ptr + tok * stride_out_tok
    base_z   = Z_ptr   + tok * stride_z_tok

    # Pass 1: per-head norm + gate, accumulate token-wide amax
    amax = tl.zeros([BLOCK], dtype=tl.float32)
    for h in range(H):
        o_ptr = base_out + h * stride_out_head
        z_ptr = base_z   + h * stride_z_head
        ss = tl.zeros([BLOCK], dtype=tl.float32)
        for off in range(0, D, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            x    = tl.load(o_ptr + cols, mask=cols < D, other=0.0).to(tl.float32)
            ss  += x * x
        rms_inv = tl.rsqrt(tl.sum(ss) / D + EPS)
        for off in range(0, D, BLOCK):
            cols   = off + tl.arange(0, BLOCK)
            mask   = cols < D
            x      = tl.load(o_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            w      = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            z      = tl.load(z_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            normed = (x * rms_inv).to(tl.bfloat16) * w.to(tl.bfloat16)
            silu_z = (z / (1.0 + tl.exp(-z))).to(tl.bfloat16)
            val    = (normed * silu_z).to(tl.float32)
            amax   = tl.maximum(amax, tl.abs(val))

    amax_val  = tl.maximum(tl.max(amax), 1e-12)
    inv_scale = FP8MAX / amax_val
    tl.store(SCALE_ptr + tok, (amax_val / FP8MAX).to(tl.float32))

    # Pass 2: re-compute + write FP8 to flat [tok, H*D] output
    for h in range(H):
        o_ptr   = base_out + h * stride_out_head
        z_ptr   = base_z   + h * stride_z_head
        fp8_ptr = FP8_ptr + tok * H * D + h * D
        ss = tl.zeros([BLOCK], dtype=tl.float32)
        for off in range(0, D, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            x    = tl.load(o_ptr + cols, mask=cols < D, other=0.0).to(tl.float32)
            ss  += x * x
        rms_inv = tl.rsqrt(tl.sum(ss) / D + EPS)
        for off in range(0, D, BLOCK):
            cols   = off + tl.arange(0, BLOCK)
            mask   = cols < D
            x      = tl.load(o_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            w      = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            z      = tl.load(z_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            normed = (x * rms_inv).to(tl.bfloat16) * w.to(tl.bfloat16)
            silu_z = (z / (1.0 + tl.exp(-z))).to(tl.bfloat16)
            val    = (normed * silu_z).to(tl.float32)
            q      = tl.clamp(val * inv_scale, -FP8MAX, FP8MAX).to(tl.float8e4nv)
            tl.store(fp8_ptr + cols, q, mask=mask)


def fused_rms_norm_gated_fp8(
    out: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head RMSNorm(out)*w*silu(z) + FP8 quant over inner dim per token.

    out, z : [tokens, H, D]  bf16  contiguous
    w      : [D]             bf16
    Returns: fp8_out [tokens, H*D], scale_a [tokens, 1].
    """
    tokens, H, D = out.shape
    fp8_out = torch.empty(tokens, H * D, dtype=torch.float8_e4m3fn, device=out.device)
    scale_a = torch.empty(tokens, 1,     dtype=torch.float32,        device=out.device)
    BLOCK   = triton.next_power_of_2(D)
    _fused_rms_norm_gated_fp8_kernel[(tokens,)](
        out, z, w, fp8_out, scale_a,
        out.stride(0), out.stride(1),
        z.stride(0),   z.stride(1),
        H=H, D=D, BLOCK=BLOCK, EPS=eps, FP8MAX=_FP8MAX_TRITON,
        num_warps=max(1, min(16, BLOCK // 64)),
    )
    return fp8_out, scale_a


# ══════════════════════════════════════════════════════════════════════════════
# § 2g  fused_gdn_gate  (GDN beta/g projections)
# ══════════════════════════════════════════════════════════════════════════════
#
# beta = sigmoid(b)
# g    = -exp(A_log) * softplus(a + dt)
#
# b, a: [B, T, H] bf16, non-contiguous (stride_tok = full in_proj row width)
# A_log, dt: [H] bf16 (per-head scalars)
# Outputs: beta, g [B, T, H] bf16 contiguous

@triton.jit
def _fused_gdn_gate_kernel(
    B_ptr, A_ptr, ALOG_ptr, DT_ptr, BETA_ptr, G_ptr,
    stride_tok,
    H: tl.constexpr,
):
    tok  = tl.program_id(0)
    offs = tl.arange(0, H)
    b    = tl.load(B_ptr    + tok * stride_tok + offs).to(tl.float32)
    a    = tl.load(A_ptr    + tok * stride_tok + offs).to(tl.float32)
    alog = tl.load(ALOG_ptr + offs).to(tl.float32)
    dt   = tl.load(DT_ptr   + offs).to(tl.float32)
    beta = tl.sigmoid(b)
    x    = a + dt
    sp   = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))  # softplus, stable for large x
    g    = -tl.exp(alog) * sp
    tl.store(BETA_ptr + tok * H + offs, beta.to(tl.bfloat16))
    tl.store(G_ptr    + tok * H + offs, g.to(tl.bfloat16))


def fused_gdn_gate(
    b: torch.Tensor, a: torch.Tensor, A_log: torch.Tensor, dt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """beta = sigmoid(b);  g = -exp(A_log) * softplus(a + dt).

    b, a   : [B, T, H]  bf16  (may be non-contiguous, stride_tok = b.stride(-2))
    A_log, dt : [H]     bf16
    Returns beta, g : [B, T, H]  bf16  contiguous.
    """
    B, T, H = b.shape
    tokens = B * T
    beta = torch.empty(tokens, H, dtype=b.dtype, device=b.device)
    g    = torch.empty(tokens, H, dtype=b.dtype, device=b.device)
    _fused_gdn_gate_kernel[(tokens,)](
        b, a, A_log, dt, beta, g,
        stride_tok=b.stride(-2),
        H=H,
        num_warps=1,
    )
    return beta.view(B, T, H), g.view(B, T, H)


# ══════════════════════════════════════════════════════════════════════════════
# § 2h  fused_rms_norm_gated_fp8_spec  (spec-decode 2-token variant)
# ══════════════════════════════════════════════════════════════════════════════
#
# Variant of fused_rms_norm_gated_fp8 for T=2 speculative decode that:
#   - takes out0/out1 as separate [H, D] tensors (avoids torch.cat)
#   - accepts non-contiguous z via stride_z_tok (avoids .contiguous())

@triton.jit
def _fused_rms_norm_gated_fp8_spec_kernel(
    OUT0_ptr, OUT1_ptr, Z_ptr, W_ptr, FP8_ptr, SCALE_ptr,
    stride_z_tok, stride_head,
    H:      tl.constexpr,
    D:      tl.constexpr,
    BLOCK:  tl.constexpr,
    EPS:    tl.constexpr,
    FP8MAX: tl.constexpr,
):
    tok      = tl.program_id(0)
    base_out = tl.where(tok == 0, OUT0_ptr, OUT1_ptr)
    base_z   = Z_ptr + tok * stride_z_tok

    # Pass 1: per-head norm + gate, accumulate token-wide amax
    amax = tl.zeros([BLOCK], dtype=tl.float32)
    for h in range(H):
        o_ptr = base_out + h * stride_head
        z_ptr = base_z   + h * D
        ss = tl.zeros([BLOCK], dtype=tl.float32)
        for off in range(0, D, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            x    = tl.load(o_ptr + cols, mask=cols < D, other=0.0).to(tl.float32)
            ss  += x * x
        rms_inv = tl.rsqrt(tl.sum(ss) / D + EPS)
        for off in range(0, D, BLOCK):
            cols   = off + tl.arange(0, BLOCK)
            mask   = cols < D
            x      = tl.load(o_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            w      = tl.load(W_ptr  + cols, mask=mask, other=0.0).to(tl.float32)
            z      = tl.load(z_ptr  + cols, mask=mask, other=0.0).to(tl.float32)
            normed = (x * rms_inv).to(tl.bfloat16) * w.to(tl.bfloat16)
            silu_z = (z / (1.0 + tl.exp(-z))).to(tl.bfloat16)
            val    = (normed * silu_z).to(tl.float32)
            amax   = tl.maximum(amax, tl.abs(val))

    amax_val  = tl.maximum(tl.max(amax), 1e-12)
    inv_scale = FP8MAX / amax_val
    tl.store(SCALE_ptr + tok, (amax_val / FP8MAX).to(tl.float32))

    # Pass 2: re-compute + write FP8
    for h in range(H):
        o_ptr   = base_out + h * stride_head
        z_ptr   = base_z   + h * D
        fp8_ptr = FP8_ptr  + tok * H * D + h * D
        ss = tl.zeros([BLOCK], dtype=tl.float32)
        for off in range(0, D, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            x    = tl.load(o_ptr + cols, mask=cols < D, other=0.0).to(tl.float32)
            ss  += x * x
        rms_inv = tl.rsqrt(tl.sum(ss) / D + EPS)
        for off in range(0, D, BLOCK):
            cols   = off + tl.arange(0, BLOCK)
            mask   = cols < D
            x      = tl.load(o_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            w      = tl.load(W_ptr  + cols, mask=mask, other=0.0).to(tl.float32)
            z      = tl.load(z_ptr  + cols, mask=mask, other=0.0).to(tl.float32)
            normed = (x * rms_inv).to(tl.bfloat16) * w.to(tl.bfloat16)
            silu_z = (z / (1.0 + tl.exp(-z))).to(tl.bfloat16)
            val    = (normed * silu_z).to(tl.float32)
            q      = tl.clamp(val * inv_scale, -FP8MAX, FP8MAX).to(tl.float8e4nv)
            tl.store(fp8_ptr + cols, q, mask=mask)


def fused_rms_norm_gated_fp8_spec(
    out0: torch.Tensor, out1: torch.Tensor, z: torch.Tensor, w: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Spec-decode variant: two separate out tensors + non-contiguous z.

    out0, out1 : [1, 1, H, D]  bf16  contiguous (from fused_recurrent)
    z          : [1, T, H*D]   bf16  (stride(-2) = in_proj row width)
    w          : [D]            bf16
    Returns: fp8_out [2, H*D], scale_a [2, 1].
    """
    H, D = out0.shape[-2], out0.shape[-1]
    tokens = 2
    fp8_out = torch.empty(tokens, H * D, dtype=torch.float8_e4m3fn, device=w.device)
    scale_a = torch.empty(tokens, 1,     dtype=torch.float32,        device=w.device)
    BLOCK   = triton.next_power_of_2(D)
    _fused_rms_norm_gated_fp8_spec_kernel[(tokens,)](
        out0.reshape(H, D), out1.reshape(H, D), z, w, fp8_out, scale_a,
        stride_z_tok=z.stride(-2), stride_head=D,
        H=H, D=D, BLOCK=BLOCK, EPS=eps, FP8MAX=_FP8MAX_TRITON,
        num_warps=max(1, min(16, BLOCK // 64)),
    )
    return fp8_out, scale_a


@triton.jit
def _fused_rms_norm_gated_spec_bf16_kernel(
    OUT0_ptr, OUT1_ptr, Z_ptr, W_ptr, BF16_ptr,
    stride_z_tok, stride_head,
    H:      tl.constexpr,
    D:      tl.constexpr,
    BLOCK:  tl.constexpr,
    EPS:    tl.constexpr,
):
    # One program per (token, head).  This used to be one program per token with a
    # serial `for h in range(H)` inside, i.e. 2 blocks on the whole GPU — it ran at
    # ~3.6 GB/s and was ~7% of the decode graph for ~50 KB of traffic.
    # BLOCK == next_power_of_2(D) >= D by construction, so one head is one vector op.
    tok      = tl.program_id(0)
    h        = tl.program_id(1)
    base_out = tl.where(tok == 0, OUT0_ptr, OUT1_ptr)
    o_ptr    = base_out + h * stride_head
    z_ptr    = Z_ptr + tok * stride_z_tok + h * D
    bf16ptr  = BF16_ptr + tok * H * D + h * D

    cols = tl.arange(0, BLOCK)
    mask = cols < D
    x    = tl.load(o_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rms_inv = tl.rsqrt(tl.sum(x * x) / D + EPS)
    w      = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    z      = tl.load(z_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    normed = (x * rms_inv).to(tl.bfloat16) * w.to(tl.bfloat16)
    silu_z = (z / (1.0 + tl.exp(-z))).to(tl.bfloat16)
    tl.store(bf16ptr + cols, (normed * silu_z).to(tl.bfloat16), mask=mask)


def fused_rms_norm_gated_spec(
    out0: torch.Tensor, out1: torch.Tensor, z: torch.Tensor, w: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """BF16-output spec-decode variant of fused_rms_norm_gated.

    out0, out1 : [1, 1, H, D]  bf16  (from fused_recurrent, contiguous)
    z          : [1, T, H*D]   bf16  (non-contiguous stride ok)
    w          : [D]            bf16
    Returns: bf16 [2, H*D]
    """
    H, D = out0.shape[-2], out0.shape[-1]
    tokens  = 2
    bf16_out = torch.empty(tokens, H * D, dtype=torch.bfloat16, device=w.device)
    BLOCK    = triton.next_power_of_2(D)
    # num_warps is deliberately unchanged from the pre-parallelisation version: it
    # fixes the intra-block tl.sum reduction tree, so the output stays bit-identical.
    _fused_rms_norm_gated_spec_bf16_kernel[(tokens, H)](
        out0.reshape(H, D), out1.reshape(H, D), z, w, bf16_out,
        stride_z_tok=z.stride(-2), stride_head=D,
        H=H, D=D, BLOCK=BLOCK, EPS=eps,
        num_warps=max(1, min(16, BLOCK // 64)),
    )
    return bf16_out


# ══════════════════════════════════════════════════════════════════════════════
# § 2i  causal_conv1d_spec  (T=2 spec-decode causal conv with rollback state)
# ══════════════════════════════════════════════════════════════════════════════
#
# Processes two tokens in one kernel. Saves conv state after tok-0 to `mid`
# (for rejection rollback), updates `state` in-place after tok-1.
# Hardcoded width=4 (DN_CONV=4), state layout [B, DIM, 3] stride (DIM*3, 1, DIM).

@triton.jit
def _causal_conv1d_spec_kernel(
    x, state, mid, weight, out,
    stride_x_tok,   # x.stride(1) — may differ from DIM for split views
    stride_s_w,     # state.stride(2) = DIM
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < DIM

    # state/mid [B, DIM, 3]: element [b, d, j] at b*DIM*3 + d + j*stride_s_w
    ps = state + pid_b * DIM * 3 + offs_d
    pm = mid   + pid_b * DIM * 3 + offs_d
    s0 = tl.load(ps + 0 * stride_s_w, mask=mask_d).to(tl.float32)
    s1 = tl.load(ps + 1 * stride_s_w, mask=mask_d).to(tl.float32)
    s2 = tl.load(ps + 2 * stride_s_w, mask=mask_d).to(tl.float32)

    # weight [DIM, 4] contiguous: element [d, j] at d*4 + j
    pw = weight + offs_d * 4
    w0 = tl.load(pw + 0, mask=mask_d).to(tl.float32)
    w1 = tl.load(pw + 1, mask=mask_d).to(tl.float32)
    w2 = tl.load(pw + 2, mask=mask_d).to(tl.float32)
    w3 = tl.load(pw + 3, mask=mask_d).to(tl.float32)

    # x [B, 2, DIM]: element [b, t, d] at b*2*stride_x_tok + t*stride_x_tok + d
    px = x + pid_b * 2 * stride_x_tok + offs_d
    x0 = tl.load(px,                mask=mask_d).to(tl.float32)
    x1 = tl.load(px + stride_x_tok, mask=mask_d).to(tl.float32)

    # tok-0: dot([s0, s1, s2, x0], w) + silu
    y0 = w0*s0 + w1*s1 + w2*s2 + w3*x0
    y0 = y0 * tl.sigmoid(y0)

    # save mid state after tok-0: [s1, s2, x0]
    tl.store(pm + 0 * stride_s_w, s1.to(tl.bfloat16), mask=mask_d)
    tl.store(pm + 1 * stride_s_w, s2.to(tl.bfloat16), mask=mask_d)
    tl.store(pm + 2 * stride_s_w, x0.to(tl.bfloat16), mask=mask_d)

    # tok-1: dot([s1, s2, x0, x1], w) + silu
    y1 = w0*s1 + w1*s2 + w2*x0 + w3*x1
    y1 = y1 * tl.sigmoid(y1)

    # update state after tok-1: [s2, x0, x1]
    tl.store(ps + 0 * stride_s_w, s2.to(tl.bfloat16), mask=mask_d)
    tl.store(ps + 1 * stride_s_w, x0.to(tl.bfloat16), mask=mask_d)
    tl.store(ps + 2 * stride_s_w, x1.to(tl.bfloat16), mask=mask_d)

    # out [B, 2, DIM] contiguous
    po = out + pid_b * 2 * DIM + offs_d
    tl.store(po,        y0.to(tl.bfloat16), mask=mask_d)
    tl.store(po + DIM,  y1.to(tl.bfloat16), mask=mask_d)


def causal_conv1d_spec(
    x: torch.Tensor, state: torch.Tensor, mid: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """T=2 spec-decode depthwise causal conv1d (width=4) with rollback state.

    x:      [B, 2, DIM]  bf16  (tok dim may be non-contiguous)
    state:  [B, DIM, 3]  bf16  stride (DIM*3, 1, DIM); updated in-place after tok-1
    mid:    [B, DIM, 3]  bf16  written with state after tok-0 for rollback
    weight: [DIM, 4]     bf16  contiguous
    Returns out: [B, 2, DIM]  bf16  contiguous
    """
    B, _, DIM = x.shape
    BLOCK_D = min(256, triton.next_power_of_2(DIM))
    out = torch.empty(B, 2, DIM, dtype=x.dtype, device=x.device)
    _causal_conv1d_spec_kernel[(B, triton.cdiv(DIM, BLOCK_D))](
        x=x, state=state, mid=mid, weight=weight, out=out,
        stride_x_tok=x.stride(1),
        stride_s_w=state.stride(2),
        DIM=DIM, BLOCK_D=BLOCK_D,
        num_warps=4,
    )
    return out


# ══════════════════════════════════════════════════════════════════════════════
# § 3a  gdn_spec_fused  (T=2 GDN with gate computation fused in)
# ══════════════════════════════════════════════════════════════════════════════
#
# Replaces fused_gdn_gate + 2x fused_recurrent_gated_delta_rule with one kernel.
# Reads h0[1,HV,K,V]; writes ht1[HV,K,V] after tok-0, ht2[HV,K,V] after tok-1.
# Gate: g = -exp(A_log) * softplus(a + dt_bias),  beta = sigmoid(b).

@triton.jit
def _gdn_spec_fused_kernel(
    A_log, a, b, dt_bias,
    q, k, v, o,
    h0, ht1, ht2,
    scale,
    stride_qkv_tok,  # q/k/v token stride (may differ from H*K due to split views)
    stride_ab_tok,   # a/b token stride (may differ from HV due to split views)
    B: tl.constexpr, H: tl.constexpr, HV: tl.constexpr,
    K: tl.constexpr, V: tl.constexpr,
    BK: tl.constexpr, BV: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    bos = i_n * 2  # T=2

    o_k    = tl.arange(0, BK)
    o_v    = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    # base pointers for token 0 (bos=0 for B=1)
    p_q = q + i_h  * K + o_k
    p_k = k + i_h  * K + o_k
    p_v = v + i_hv * V + o_v
    p_a = a + i_hv
    p_b = b + i_hv
    p_o = o + i_hv * V + o_v  # o is always contiguous [B,2,HV,V]

    b_A_log = tl.load(A_log   + i_hv).to(tl.float32)
    b_dt    = tl.load(dt_bias + i_hv).to(tl.float32)

    # load initial state
    p_h0 = h0 + i_hv * K * V + o_k[:, None] * V + o_v[None, :]
    b_h = tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    for i_t in tl.static_range(2):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_a = tl.load(p_a).to(tl.float32)
        b_b = tl.load(p_b).to(tl.float32)

        # fused gate
        x   = b_a + b_dt
        sp  = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        b_g = -tl.exp(b_A_log) * sp
        b_beta = tl.sigmoid(b_b)

        # l2 norm + scale
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6) * scale
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)

        # delta rule update
        b_h  *= tl.exp(b_g)
        b_v   = b_beta * (b_v - tl.sum(b_h * b_k[:, None], 0))
        b_h  += b_k[:, None] * b_v
        b_o   = tl.sum(b_h * b_q[:, None], 0)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        # save state after each token for rollback
        p_ht = (ht1 if i_t == 0 else ht2) + i_hv * K * V + o_k[:, None] * V + o_v[None, :]
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)

        p_q += stride_qkv_tok
        p_k += stride_qkv_tok
        p_v += stride_qkv_tok
        p_o += HV * V          # o is contiguous
        p_a += stride_ab_tok
        p_b += stride_ab_tok


def gdn_spec_fused(
    A_log: torch.Tensor, a: torch.Tensor, b: torch.Tensor, dt_bias: torch.Tensor,
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    h0: torch.Tensor,
    scale: float = 1.0,
) -> tuple:
    """T=2 spec-decode GDR with fused gate.

    A_log, dt_bias: [HV]   bf16
    a, b:           [B, 2, HV]  bf16
    q, k:           [B, 2, H, K]  bf16
    v:              [B, 2, HV, V] bf16
    h0:             [1, HV, K, V] float32  (initial state)
    Returns (o, rec0, rec1):
      o:    [B, 2, HV, V] bf16
      rec0: [1, HV, K, V] float32  (state after tok-0, for rollback)
      rec1: [1, HV, K, V] float32  (state after tok-1)
    """
    B, _, H, K = k.shape
    V  = v.shape[-1]
    HV = v.shape[2]
    BK = triton.next_power_of_2(K)
    BV = min(8, triton.next_power_of_2(V))
    o    = torch.empty(B, 2, HV, V, dtype=v.dtype, device=v.device)
    rec0 = torch.empty(1, HV, K, V, dtype=torch.float32, device=v.device)
    rec1 = torch.empty(1, HV, K, V, dtype=torch.float32, device=v.device)
    _gdn_spec_fused_kernel[(triton.cdiv(V, BV), B * HV)](
        A_log=A_log, a=a, b=b, dt_bias=dt_bias,
        q=q, k=k, v=v, o=o,
        h0=h0.view(HV, K, V),
        ht1=rec0.view(HV, K, V),
        ht2=rec1.view(HV, K, V),
        scale=scale,
        stride_qkv_tok=q.stride(1),
        stride_ab_tok=a.stride(1),
        B=B, H=H, HV=HV, K=K, V=V, BK=BK, BV=BV,
        num_warps=1, num_stages=1,
    )
    return o, rec0, rec1


# ══════════════════════════════════════════════════════════════════════════════
# § 3b  fused_qk_norm_rope
# ══════════════════════════════════════════════════════════════════════════════

@triton.jit
def _fused_qk_norm_rope_kernel(
    QKV_ptr, QN_ptr, KN_ptr, COS_ptr, SIN_ptr, Q_ptr, K_ptr,
    stride_qkv_tok, stride_cs_tok,
    Q_HEADS:    tl.constexpr,
    KV_HEADS:   tl.constexpr,
    HEAD_DIM:   tl.constexpr,
    ROT_HALF:   tl.constexpr,
    REST_BLOCK: tl.constexpr,
    EPS:        tl.constexpr,
):
    pid_tok  = tl.program_id(0)
    pid_head = tl.program_id(1)
    is_q = pid_head < Q_HEADS
    h_q  = pid_head
    h_k  = pid_head - Q_HEADS

    # q head h_q: q part at h_q*2*HEAD_DIM (gate follows at +HEAD_DIM)
    # k head h_k: at Q_HEADS*2*HEAD_DIM + h_k*HEAD_DIM
    qkv_base = tl.where(is_q,
        pid_tok * stride_qkv_tok + h_q * 2 * HEAD_DIM,
        pid_tok * stride_qkv_tok + Q_HEADS * 2 * HEAD_DIM + h_k * HEAD_DIM)

    # Pass 1: accumulate SS for RMSNorm
    x = tl.load(QKV_ptr + qkv_base + tl.arange(0, HEAD_DIM)).to(tl.float32)
    rms_inv = tl.rsqrt(tl.sum(x * x) / HEAD_DIM + EPS)

    out_q = pid_tok * Q_HEADS * HEAD_DIM + h_q * HEAD_DIM
    out_k = pid_tok * KV_HEADS * HEAD_DIM + h_k * HEAD_DIM

    # Pass 2a: lo/hi [0:2*ROT_HALF] — norm + RoPE
    offs_r = tl.arange(0, ROT_HALF)
    lo  = tl.load(QKV_ptr + qkv_base            + offs_r).to(tl.float32)
    hi  = tl.load(QKV_ptr + qkv_base + ROT_HALF + offs_r).to(tl.float32)
    wlo = tl.where(is_q, tl.load(QN_ptr + offs_r),            tl.load(KN_ptr + offs_r)           )
    whi = tl.where(is_q, tl.load(QN_ptr + ROT_HALF + offs_r), tl.load(KN_ptr + ROT_HALF + offs_r))
    # Match gemma_rms_norm cast order: (x*rms).to(bf16) * (1+w).to(bf16) → f32 for RoPE
    lo_n = ((lo * rms_inv).to(tl.bfloat16) * (1.0 + wlo).to(tl.bfloat16)).to(tl.float32)
    hi_n = ((hi * rms_inv).to(tl.bfloat16) * (1.0 + whi).to(tl.bfloat16)).to(tl.float32)
    cs  = tl.load(COS_ptr + pid_tok * stride_cs_tok + offs_r).to(tl.float32)
    sn  = tl.load(SIN_ptr + pid_tok * stride_cs_tok + offs_r).to(tl.float32)
    r_lo = (lo_n * cs - hi_n * sn).to(tl.bfloat16)
    r_hi = (hi_n * cs + lo_n * sn).to(tl.bfloat16)
    tl.store(Q_ptr + out_q            + offs_r, r_lo, mask=is_q)
    tl.store(Q_ptr + out_q + ROT_HALF + offs_r, r_hi, mask=is_q)
    tl.store(K_ptr + out_k            + offs_r, r_lo, mask=~is_q)
    tl.store(K_ptr + out_k + ROT_HALF + offs_r, r_hi, mask=~is_q)

    # Pass 2b: rest [2*ROT_HALF:HEAD_DIM] — norm only
    REST   = HEAD_DIM - 2 * ROT_HALF
    offs_b = tl.arange(0, REST_BLOCK)
    mask_b = offs_b < REST
    xb = tl.load(QKV_ptr + qkv_base + 2*ROT_HALF + offs_b, mask=mask_b, other=0.0).to(tl.float32)
    wb = tl.where(is_q,
            tl.load(QN_ptr + 2*ROT_HALF + offs_b, mask=mask_b, other=0.0),
            tl.load(KN_ptr + 2*ROT_HALF + offs_b, mask=mask_b, other=0.0))
    xb_n = (xb * rms_inv).to(tl.bfloat16) * (1.0 + wb).to(tl.bfloat16)
    tl.store(Q_ptr + out_q + 2*ROT_HALF + offs_b, xb_n, mask=is_q & mask_b)
    tl.store(K_ptr + out_k + 2*ROT_HALF + offs_b, xb_n, mask=(~is_q) & mask_b)


def fused_qk_norm_rope(
    qkv: torch.Tensor, qn: torch.Tensor, kn: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor,
    Q_HEADS: int = 8, KV_HEADS: int = 2, HEAD_DIM: int = 256, ROT_HALF: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GemmaRMSNorm + RoPE for q and k, reading directly from QKV projection output.

    qkv : [B, T, Q_HEADS*(2*HEAD_DIM) + 2*KV_HEADS*HEAD_DIM]  bf16
    qn, kn : [HEAD_DIM]  bf16
    cos, sin : [T, ROT_HALF]  bf16   (first-half frequencies only; symmetric)
    Returns: q [B*T, Q_HEADS, HEAD_DIM], k [B*T, KV_HEADS, HEAD_DIM]  bf16
    """
    B, T, _ = qkv.shape
    tokens = B * T
    q_out = torch.empty(tokens, Q_HEADS, HEAD_DIM, dtype=qkv.dtype, device=qkv.device)
    k_out = torch.empty(tokens, KV_HEADS, HEAD_DIM, dtype=qkv.dtype, device=qkv.device)
    REST_BLOCK = triton.next_power_of_2(HEAD_DIM - 2 * ROT_HALF)
    _fused_qk_norm_rope_kernel[(tokens, Q_HEADS + KV_HEADS)](
        qkv, qn, kn, cos, sin, q_out, k_out,
        qkv.stride(1), cos.stride(0),
        Q_HEADS=Q_HEADS, KV_HEADS=KV_HEADS,
        HEAD_DIM=HEAD_DIM, ROT_HALF=ROT_HALF,
        REST_BLOCK=REST_BLOCK,
        EPS=1e-6,
        num_warps=4,
    )
    return q_out, k_out


@torch.inference_mode()
def _test_fused_qk_norm_rope():
    torch.manual_seed(42)
    Q_HEADS = 8; KV_HEADS = 2; HEAD_DIM = 256; ROT_HALF = 32; ROT_DIMS = 64
    for B, T in [(1, 1), (1, 2)]:
        qkv = torch.randn(B, T, Q_HEADS*2*HEAD_DIM + 2*KV_HEADS*HEAD_DIM,
                          dtype=torch.bfloat16, device=_DEVICE)
        qn  = torch.randn(HEAD_DIM, dtype=torch.bfloat16, device=_DEVICE) * 0.1
        kn  = torch.randn(HEAD_DIM, dtype=torch.bfloat16, device=_DEVICE) * 0.1
        # Build symmetric cos/sin: kernel reads [0:ROT_HALF], apply_rope uses both halves
        half = torch.randn(T, ROT_HALF, dtype=torch.bfloat16, device=_DEVICE)
        cos_full = torch.cat([half, half], dim=-1)  # [T, ROT_DIMS]
        sin_full = torch.cat([half * 0.5, half * 0.5], dim=-1)
        cos_half = cos_full[:, :ROT_HALF]            # [T, ROT_HALF] — what kernel reads

        # Reference: gemma_rms_norm + apply_rope
        q_raw = qkv[..., :Q_HEADS*2*HEAD_DIM].view(B*T, Q_HEADS, 2*HEAD_DIM)[..., :HEAD_DIM].reshape(-1, HEAD_DIM)
        k_raw = qkv[..., Q_HEADS*2*HEAD_DIM:(Q_HEADS*2+KV_HEADS)*HEAD_DIM].reshape(-1, HEAD_DIM)
        q_n = gemma_rms_norm(q_raw, qn).view(B*T, Q_HEADS, HEAD_DIM)
        k_n = gemma_rms_norm(k_raw, kn).view(B*T, KV_HEADS, HEAD_DIM)
        def _rot(x):  # x: [B*T, H, HEAD_DIM]
            lo_f = x[..., :ROT_HALF].float()
            hi_f = x[..., ROT_HALF:ROT_DIMS].float()
            c = cos_full.unsqueeze(1).float()   # [T, 1, ROT_DIMS]
            s = sin_full.unsqueeze(1).float()
            r_lo = (lo_f * c[..., :ROT_HALF] - hi_f * s[..., :ROT_HALF]).to(torch.bfloat16)
            r_hi = (hi_f * c[..., ROT_HALF:] + lo_f * s[..., ROT_HALF:]).to(torch.bfloat16)
            return torch.cat([r_lo, r_hi, x[..., ROT_DIMS:]], dim=-1)
        q_ref = _rot(q_n)
        k_ref = _rot(k_n)

        # Fused (kernel reads cos/sin[:, :ROT_HALF])
        q_out, k_out = fused_qk_norm_rope(qkv, qn, kn, cos_half, sin_full[:, :ROT_HALF])
        err_q = (q_out - q_ref).abs().max().item()
        err_k = (k_out - k_ref).abs().max().item()
        assert err_q < 0.01 and err_k < 0.01, f"B={B},T={T}: q_err={err_q:.4f}, k_err={err_k:.4f}"
        print(f"  B={B},T={T}: q_err={err_q:.4f}  k_err={err_k:.4f}  PASS")


# ══════════════════════════════════════════════════════════════════════════════
# § 3b-prefill  fused_qk_norm_rope_prefill
# ══════════════════════════════════════════════════════════════════════════════
# Like § 3b but tiled along T (BLOCK_T tokens per program) so the norm-weight
# vectors qn/kn [HEAD_DIM] are loaded once and reused across BLOCK_T tokens.
# Also outputs gate contiguously, avoiding the implicit non-contiguous reshape
# that the eager path triggers for every attention layer.
#
# Grid: (ceil(B*T / BLOCK_T), Q_HEADS + KV_HEADS)
#   axis-0 programs: tile T-dimension
#   axis-1 programs: each head (Q heads first, then KV heads)

@triton.jit
def _fused_qk_norm_rope_prefill_kernel(
    QKV_ptr, QN_ptr, KN_ptr, COS_ptr, SIN_ptr,
    Q_ptr, K_ptr, G_ptr,
    T, stride_qkv_tok, stride_cs_tok,
    Q_HEADS:    tl.constexpr,
    KV_HEADS:   tl.constexpr,
    HEAD_DIM:   tl.constexpr,
    ROT_HALF:   tl.constexpr,
    REST_BLOCK: tl.constexpr,
    BLOCK_T:    tl.constexpr,
    EPS:        tl.constexpr,
):
    pid_tb   = tl.program_id(0)
    pid_head = tl.program_id(1)
    is_q = pid_head < Q_HEADS
    h_q  = pid_head                 # used only when is_q
    h_k  = pid_head - Q_HEADS       # used only when ~is_q

    offs_r = tl.arange(0, ROT_HALF)
    offs_b = tl.arange(0, REST_BLOCK)
    mask_b = offs_b < (HEAD_DIM - 2 * ROT_HALF)

    # load norm weights once per (head, token-block)
    wlo = tl.where(is_q, tl.load(QN_ptr + offs_r),            tl.load(KN_ptr + offs_r)           ).to(tl.float32)
    whi = tl.where(is_q, tl.load(QN_ptr + ROT_HALF + offs_r), tl.load(KN_ptr + ROT_HALF + offs_r)).to(tl.float32)
    wb  = tl.where(is_q,
            tl.load(QN_ptr + 2*ROT_HALF + offs_b, mask=mask_b, other=0.0),
            tl.load(KN_ptr + 2*ROT_HALF + offs_b, mask=mask_b, other=0.0)).to(tl.float32)

    d_offs = tl.arange(0, HEAD_DIM)
    t_base = pid_tb * BLOCK_T

    for i in tl.static_range(BLOCK_T):
        t     = t_base + i
        valid = t < T

        # q heads: base at h_q * 2 * HEAD_DIM (gate follows at +HEAD_DIM)
        # k heads: base after all q_gate slots
        qkv_base = tl.where(is_q,
            t * stride_qkv_tok + h_q * 2 * HEAD_DIM,
            t * stride_qkv_tok + Q_HEADS * 2 * HEAD_DIM + h_k * HEAD_DIM)

        # Pass 1: load all HEAD_DIM for SS — single tl.sum matches PyTorch's .pow(2).mean(-1)
        x_all   = tl.load(QKV_ptr + qkv_base + d_offs, mask=valid, other=0.0).to(tl.float32)
        rms_inv = tl.rsqrt(tl.sum(x_all * x_all) / HEAD_DIM + EPS)

        # Pass 2: split loads for norm + RoPE
        lo  = tl.load(QKV_ptr + qkv_base            + offs_r, mask=valid, other=0.0).to(tl.float32)
        hi  = tl.load(QKV_ptr + qkv_base + ROT_HALF + offs_r, mask=valid, other=0.0).to(tl.float32)
        xb  = tl.load(QKV_ptr + qkv_base + 2*ROT_HALF + offs_b, mask=valid & mask_b, other=0.0).to(tl.float32)

        lo_n = ((lo * rms_inv).to(tl.bfloat16) * (1.0 + wlo).to(tl.bfloat16)).to(tl.float32)
        hi_n = ((hi * rms_inv).to(tl.bfloat16) * (1.0 + whi).to(tl.bfloat16)).to(tl.float32)
        xb_n = ((xb * rms_inv).to(tl.bfloat16) * (1.0 + wb ).to(tl.bfloat16))

        cs   = tl.load(COS_ptr + t * stride_cs_tok + offs_r, mask=valid, other=0.0).to(tl.float32)
        sn   = tl.load(SIN_ptr + t * stride_cs_tok + offs_r, mask=valid, other=0.0).to(tl.float32)
        r_lo = (lo_n * cs - hi_n * sn).to(tl.bfloat16)
        r_hi = (hi_n * cs + lo_n * sn).to(tl.bfloat16)

        out_q = t * Q_HEADS  * HEAD_DIM + h_q * HEAD_DIM
        out_k = t * KV_HEADS * HEAD_DIM + h_k * HEAD_DIM

        tl.store(Q_ptr + out_q            + offs_r, r_lo, mask=is_q & valid)
        tl.store(Q_ptr + out_q + ROT_HALF + offs_r, r_hi, mask=is_q & valid)
        tl.store(Q_ptr + out_q + 2*ROT_HALF + offs_b, xb_n, mask=is_q & valid & mask_b)
        tl.store(K_ptr + out_k            + offs_r, r_lo, mask=(~is_q) & valid)
        tl.store(K_ptr + out_k + ROT_HALF + offs_r, r_hi, mask=(~is_q) & valid)
        tl.store(K_ptr + out_k + 2*ROT_HALF + offs_b, xb_n, mask=(~is_q) & valid & mask_b)

        # gate: raw (un-normed) values at qkv_base + HEAD_DIM, q heads only
        gate_base = t * stride_qkv_tok + h_q * 2 * HEAD_DIM + HEAD_DIM
        g_lo = tl.load(QKV_ptr + gate_base            + offs_r, mask=is_q & valid, other=0.0)
        g_hi = tl.load(QKV_ptr + gate_base + ROT_HALF + offs_r, mask=is_q & valid, other=0.0)
        gb   = tl.load(QKV_ptr + gate_base + 2*ROT_HALF + offs_b, mask=is_q & valid & mask_b, other=0.0)
        out_g = t * Q_HEADS * HEAD_DIM + h_q * HEAD_DIM
        tl.store(G_ptr + out_g            + offs_r, g_lo, mask=is_q & valid)
        tl.store(G_ptr + out_g + ROT_HALF + offs_r, g_hi, mask=is_q & valid)
        tl.store(G_ptr + out_g + 2*ROT_HALF + offs_b, gb,  mask=is_q & valid & mask_b)


def fused_qk_norm_rope_prefill(
    qkv: torch.Tensor,
    qn: torch.Tensor, kn: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor,
    Q_HEADS: int = 16, KV_HEADS: int = 4, HEAD_DIM: int = 256, ROT_HALF: int = 32,
    BLOCK_T: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GemmaRMSNorm + RoPE for prefill, tiled along T.

    qkv  : [B, T, Q_HEADS*(2*HEAD_DIM) + (KV_HEADS+KV_HEADS)*HEAD_DIM]  bf16
    qn, kn : [HEAD_DIM]  bf16
    cos, sin : [T, ROT_HALF]  bf16  (first-half frequencies only)
    Returns q [B*T, Q_HEADS, HEAD_DIM], k [B*T, KV_HEADS, HEAD_DIM],
            gate [B*T, Q_HEADS, HEAD_DIM]  all bf16.
    """
    B, T, _ = qkv.shape
    tokens   = B * T
    q_out    = torch.empty(tokens, Q_HEADS,  HEAD_DIM, dtype=qkv.dtype, device=qkv.device)
    k_out    = torch.empty(tokens, KV_HEADS, HEAD_DIM, dtype=qkv.dtype, device=qkv.device)
    gate_out = torch.empty(tokens, Q_HEADS,  HEAD_DIM, dtype=qkv.dtype, device=qkv.device)
    REST_BLOCK = triton.next_power_of_2(HEAD_DIM - 2 * ROT_HALF)
    grid = (triton.cdiv(tokens, BLOCK_T), Q_HEADS + KV_HEADS)
    _fused_qk_norm_rope_prefill_kernel[grid](
        qkv.contiguous(), qn, kn, cos, sin, q_out, k_out, gate_out,
        tokens, qkv.stride(1), cos.stride(0),
        Q_HEADS=Q_HEADS, KV_HEADS=KV_HEADS,
        HEAD_DIM=HEAD_DIM, ROT_HALF=ROT_HALF,
        REST_BLOCK=REST_BLOCK, BLOCK_T=BLOCK_T,
        EPS=1e-6,
        num_warps=8,
    )
    return q_out, k_out, gate_out


# ══════════════════════════════════════════════════════════════════════════════
# § 3c  fp8_quant_tensor  (per-tensor FP8 quant for large-N prefill)
# ══════════════════════════════════════════════════════════════════════════════
# Two-phase: (1) atomic-max reduction → scalar amax, (2) elementwise quantise.
# Returns (fp8_out, scale[1]) where scale = amax/FP8MAX, matching the
# tensor-wise _scaled_mm convention (scale_a must be a 1-element float32).

_FP8MAX_VAL = 448.0

@triton.jit
def _fp8_quant_amax_kernel(X_ptr, Amax_ptr, N, BLOCK: tl.constexpr):
    pid  = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x    = tl.load(X_ptr + offs, mask=offs < N, other=0.0).to(tl.float32)
    tl.atomic_max(Amax_ptr, tl.max(tl.abs(x)))

@triton.jit
def _fp8_quant_apply_kernel(X_ptr, Out_ptr, Amax_ptr, N,
                             FP8MAX: tl.constexpr, BLOCK: tl.constexpr):
    pid   = tl.program_id(0)
    offs  = pid * BLOCK + tl.arange(0, BLOCK)
    amax  = tl.maximum(tl.load(Amax_ptr), 1e-12)
    scale = FP8MAX / amax
    x     = tl.load(X_ptr + offs, mask=offs < N, other=0.0).to(tl.float32)
    q     = tl.clamp(x * scale, -FP8MAX, FP8MAX).to(tl.float8e4nv)
    tl.store(Out_ptr + offs, q, mask=offs < N)

def fp8_quant_tensor(x: torch.Tensor):
    """Per-tensor FP8 quant. Returns (fp8_out, scale[1]) for tensor-wise _scaled_mm."""
    flat  = x.reshape(-1)
    N     = flat.shape[0]
    out   = torch.empty(N, dtype=torch.float8_e4m3fn, device=x.device)
    amax  = torch.zeros(1, dtype=torch.float32, device=x.device)
    BLOCK = 1024
    grid  = (triton.cdiv(N, BLOCK),)
    _fp8_quant_amax_kernel[grid](flat, amax, N, BLOCK=BLOCK)
    _fp8_quant_apply_kernel[grid](flat, out, amax, N, FP8MAX=_FP8MAX_VAL, BLOCK=BLOCK)
    return out.reshape(x.shape), (amax / _FP8MAX_VAL)


# ══════════════════════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════════════════════
# § 3d  fused_layer_norm_fp8_tensor  (LayerNorm + per-tensor FP8 quant)
# ══════════════════════════════════════════════════════════════════════════════
# Kernel 1: per-row LayerNorm in registers → BF16 output + tl.atomic_max for
#           global amax.  2 passes over data (read BF16 input, write BF16 norm).
# Kernel 2: reuses _fp8_quant_apply_kernel — read BF16, write FP8.
# Total: 2 launches, 3 memory passes vs 3 launches + 4 passes (F.layer_norm +
#        2×fp8_quant_tensor).  BLOCK must be a power of 2 ≥ D.

@triton.jit
def _layer_norm_fp8_amax_kernel(
    X_ptr, W_ptr, B_ptr, Out_ptr, Amax_ptr,
    stride_row, D: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr,
):
    row  = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D

    x = tl.load(X_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(B_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    mean   = tl.sum(tl.where(mask, x, 0.0), axis=0) / D
    diff   = tl.where(mask, x - mean, 0.0)
    var    = tl.sum(diff * diff, axis=0) / D
    rstd   = tl.rsqrt(var + EPS)
    normed = diff * rstd * w + b

    tl.store(Out_ptr + row * D + cols, normed.to(tl.bfloat16), mask=mask)
    tl.atomic_max(Amax_ptr, tl.max(tl.where(mask, tl.abs(normed), 0.0)))

def fused_layer_norm_fp8_tensor(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor,
                                 eps: float = 1e-6):
    """LayerNorm + per-tensor FP8 quant. Returns (fp8_out, scale[1])."""
    x2d   = x.reshape(-1, x.shape[-1])
    rows, D = x2d.shape
    BLOCK = triton.next_power_of_2(D)
    bf16  = torch.empty(rows, D, dtype=torch.bfloat16, device=x.device)
    amax  = torch.zeros(1, dtype=torch.float32, device=x.device)
    _layer_norm_fp8_amax_kernel[(rows,)](
        x2d, w, b, bf16, amax,
        x2d.stride(0), D=D, BLOCK=BLOCK, EPS=eps,
    )
    N    = rows * D
    fp8  = torch.empty(N, dtype=torch.float8_e4m3fn, device=x.device)
    _fp8_quant_apply_kernel[(triton.cdiv(N, 1024),)](
        bf16.reshape(-1), fp8, amax, N, FP8MAX=_FP8MAX_VAL, BLOCK=1024,
    )
    return fp8.reshape(x.shape), amax / _FP8MAX_VAL


# ══════════════════════════════════════════════════════════════════════════════
# § 3e  vit_rope  (fused ViT RoPE for q and k, handles non-contiguous input)
# ══════════════════════════════════════════════════════════════════════════════
# q, k: [N, HEADS, HDIM] (possibly non-contiguous after qkv.unbind)
# cos, sin: [N, HALF]  (HALF = HDIM//2; second half is a duplicate)
# Returns q_out, k_out: [N, HEADS, HDIM] contiguous

@triton.jit
def _vit_rope_kernel(
    Q_ptr, K_ptr, Cos_ptr, Sin_ptr, QO_ptr, KO_ptr,
    stride_qn, stride_qh,   # Q (and K) strides along N and heads dims
    stride_cn,               # Cos/Sin stride along N
    N_HEADS: tl.constexpr, HALF: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)   # one program per (n, h) pair
    n   = pid // N_HEADS
    h   = pid %  N_HEADS

    q_base  = Q_ptr  + n * stride_qn + h * stride_qh
    k_base  = K_ptr  + n * stride_qn + h * stride_qh
    cs_base = Cos_ptr + n * stride_cn
    ss_base = Sin_ptr + n * stride_cn
    qo_base = QO_ptr + pid * (2 * HALF)   # output is contiguous [N*HEADS, HDIM]
    ko_base = KO_ptr + pid * (2 * HALF)

    idx  = tl.arange(0, BLOCK)
    mask = idx < HALF
    q1  = tl.load(q_base + idx,        mask=mask, other=0.0).to(tl.float32)
    q2  = tl.load(q_base + HALF + idx, mask=mask, other=0.0).to(tl.float32)
    k1  = tl.load(k_base + idx,        mask=mask, other=0.0).to(tl.float32)
    k2  = tl.load(k_base + HALF + idx, mask=mask, other=0.0).to(tl.float32)
    c   = tl.load(cs_base + idx,       mask=mask, other=0.0).to(tl.float32)
    s   = tl.load(ss_base + idx,       mask=mask, other=0.0).to(tl.float32)

    tl.store(qo_base + idx,        (q1 * c - q2 * s).to(tl.bfloat16), mask=mask)
    tl.store(qo_base + HALF + idx, (q2 * c + q1 * s).to(tl.bfloat16), mask=mask)
    tl.store(ko_base + idx,        (k1 * c - k2 * s).to(tl.bfloat16), mask=mask)
    tl.store(ko_base + HALF + idx, (k2 * c + k1 * s).to(tl.bfloat16), mask=mask)

def vit_rope(q: torch.Tensor, k: torch.Tensor,
             cos: torch.Tensor, sin: torch.Tensor) -> tuple:
    """Fused ViT RoPE. q, k: [N, HEADS, HDIM]; cos, sin: [N, HALF]. Returns contiguous q, k."""
    N, HEADS, HDIM = q.shape
    HALF  = HDIM // 2
    BLOCK = triton.next_power_of_2(HALF)
    q_out = torch.empty(N, HEADS, HDIM, dtype=q.dtype, device=q.device)
    k_out = torch.empty_like(q_out)
    _vit_rope_kernel[(N * HEADS,)](
        q, k, cos, sin, q_out, k_out,
        q.stride(0), q.stride(1),
        cos.stride(0),
        N_HEADS=HEADS, HALF=HALF, BLOCK=BLOCK,
    )
    return q_out, k_out


# ══════════════════════════════════════════════════════════════════════════════
# § 3f  fused_bias_gelu_fp8q  (ViT MLP fc1 output: bias + GELU + fp8 quant)
# ══════════════════════════════════════════════════════════════════════════════
# Kernel 1: per-tile (2D grid over [N, D]) loads GEMM output + broadcasts bias,
#           applies tanh-GELU, writes BF16 result, atomically updates global amax.
# Kernel 2: reuses _fp8_quant_apply_kernel from §3c.
# Net: bias_add + gelu + quant_amax (3 separate kernels) → 1 kernel + shared apply.

@triton.jit
def _fused_bias_gelu_fp8_amax_kernel(
    X_ptr, Bias_ptr, Out_ptr, Amax_ptr,
    N, D,
    stride_xn,           # x.stride(0)
    BLOCK_D: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs  = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask  = offs < D

    x    = tl.load(X_ptr    + pid_n * stride_xn + offs, mask=mask).to(tl.float32)
    bias = tl.load(Bias_ptr + offs,                      mask=mask).to(tl.float32)
    v    = x + bias

    # Tanh-approximate GELU  (matches F.gelu(..., approximate='tanh'))
    SQRT2OPI = 0.7978845608028654  # sqrt(2/pi)
    COEFF    = 0.044715
    arg  = SQRT2OPI * (v + COEFF * v * v * v)
    tanh = 2.0 * tl.sigmoid(2.0 * arg) - 1.0   # tanh via sigmoid identity
    out  = 0.5 * v * (1.0 + tanh)

    tl.store(Out_ptr + pid_n * D + offs, out.to(tl.bfloat16), mask=mask)
    tl.atomic_max(Amax_ptr, tl.max(tl.where(mask, tl.abs(out), 0.0)))


def fused_bias_gelu_fp8q(x: torch.Tensor, bias: torch.Tensor):
    """bias + tanh-GELU + per-tensor FP8 quant.

    x:    [N, D]  bf16  (fc1 GEMM output, contiguous)
    bias: [D]     bf16
    Returns (fp8_out [N, D], scale [1] float32).
    """
    N, D    = x.shape
    BLOCK_D = min(512, triton.next_power_of_2(D))
    bf16    = torch.empty(N, D, dtype=torch.bfloat16, device=x.device)
    amax    = torch.zeros(1, dtype=torch.float32, device=x.device)
    _fused_bias_gelu_fp8_amax_kernel[(N, triton.cdiv(D, BLOCK_D))](
        x, bias, bf16, amax,
        N, D, x.stride(0), BLOCK_D=BLOCK_D,
    )
    Nflat = N * D
    fp8   = torch.empty(Nflat, dtype=torch.float8_e4m3fn, device=x.device)
    _fp8_quant_apply_kernel[(triton.cdiv(Nflat, 1024),)](
        bf16.reshape(-1), fp8, amax, Nflat, FP8MAX=_FP8MAX_VAL, BLOCK=1024,
    )
    return fp8.reshape(N, D), amax / _FP8MAX_VAL


# ══════════════════════════════════════════════════════════════════════════════
# § 3g  fused_add_bias_  (ViT residual + bias, inplace)
# ══════════════════════════════════════════════════════════════════════════════
# Computes x = x + y + bias inplace; replaces two elementwise passes.

@triton.jit
def _fused_add_bias_inplace_kernel(
    X_ptr, Y_ptr, Bias_ptr,
    N, D,
    stride_n,
    BLOCK_D: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs  = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask  = offs < D

    x    = tl.load(X_ptr    + pid_n * stride_n + offs, mask=mask).to(tl.float32)
    y    = tl.load(Y_ptr    + pid_n * stride_n + offs, mask=mask).to(tl.float32)
    bias = tl.load(Bias_ptr + offs,                    mask=mask).to(tl.float32)

    tl.store(X_ptr + pid_n * stride_n + offs, (x + y + bias).to(tl.bfloat16), mask=mask)


def fused_add_bias_(x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor):
    """Inplace: x = x + y + bias.  All bf16, bias broadcast over rows."""
    assert x.is_contiguous() and y.is_contiguous()
    N, D    = x.shape
    BLOCK_D = min(512, triton.next_power_of_2(D))
    _fused_add_bias_inplace_kernel[(N, triton.cdiv(D, BLOCK_D))](
        x, y, bias, N, D, x.stride(0), BLOCK_D=BLOCK_D,
    )


# ══════════════════════════════════════════════════════════════════════════════
# § FP8-weight × BF16-activation GEMV  (decode path, M ≤ 8)
# ══════════════════════════════════════════════════════════════════════════════
#
# For the decode GEMV regime (M=1-8) the weight matrix dominates BW cost
# (~99 % of bytes).  Quantising activations to FP8 before _scaled_mm:
#   • creates a data-dependency (aten::max per token row)
#   • adds an extra kernel dispatch inside the CUDA graph
#
# This kernel instead:
#   • accepts activations as BF16 (direct norm output, no quant step)
#   • loads weights as FP8 from HBM, dequants to BF16 in registers
#   • executes BF16 MMA (tl.dot)
#   • applies the per-column weight scale in the epilogue (one FP32 multiply)
#
# CTA saturation: 1D grid (ceil(N, BLOCK_N)) gives only 32 CTAs for N=4096,
# BLOCK_N=128 → 19 % of 170 SMs → 19 % peak BW.  Split-K 2D grid fixes this:
#   grid = (ceil(N, BLOCK_N), SPLIT_K)
#   each CTA owns K_chunk = ceil(K, SPLIT_K) elements of the K dimension
#   partial sums accumulated via FP32 atomicAdd → no second pass needed
# For N=4096, BLOCK_N=32, SPLIT_K=8 → 1024 CTAs → fully saturates 170 SMs.
# x [M, K] (~16 KB for M=2, K=4096) fits in L2 and reuses across all CTAs.

@triton.autotune(
    configs=[
        # Small BLOCK_N → more CTAs → SM saturation for small N (e.g. N=4096)
        # BLOCK_N=16, N=4096 → 256 CTAs on 170 SMs → ~150% utilisation → near-peak BW
        triton.Config({'BLOCK_N': 16,  'BLOCK_K': 128, 'num_stages': 3}, num_warps=2),
        triton.Config({'BLOCK_N': 16,  'BLOCK_K':  64, 'num_stages': 4}, num_warps=2),
        triton.Config({'BLOCK_N': 32,  'BLOCK_K': 128, 'num_stages': 3}, num_warps=4),
        triton.Config({'BLOCK_N': 32,  'BLOCK_K':  64, 'num_stages': 4}, num_warps=4),
        triton.Config({'BLOCK_N': 64,  'BLOCK_K': 128, 'num_stages': 3}, num_warps=4),
        triton.Config({'BLOCK_N': 64,  'BLOCK_K':  64, 'num_stages': 4}, num_warps=4),
        triton.Config({'BLOCK_N': 128, 'BLOCK_K': 128, 'num_stages': 3}, num_warps=8),
        triton.Config({'BLOCK_N': 128, 'BLOCK_K':  64, 'num_stages': 4}, num_warps=8),
        triton.Config({'BLOCK_N': 256, 'BLOCK_K': 128, 'num_stages': 3}, num_warps=8),
    ],
    key=['M', 'N', 'K'],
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
        acc.to(tl.bfloat16),
        mask=m_mask[:, None] & n_mask[None, :],
    )


def fp8w_bf16a_gemm(x: torch.Tensor,
                    w_fp8: torch.Tensor,
                    w_scale: torch.Tensor) -> torch.Tensor:
    """FP8-weight × BF16-activation GEMM/GEMV.

    Single-pass: 1D grid (ceil(N, BLOCK_N)) with small BLOCK_N options so
    that enough CTAs are launched to saturate the SM array even for small N.
    For N=4096, BLOCK_N=16 → 256 CTAs on 170 SMs → ~150% utilisation.

    Args:
        x:       [..., K] bfloat16  — activations straight from norm, no quant
        w_fp8:   [N, K]  float8_e4m3fn
        w_scale: [1, N]  float32    per-column weight scale from fp8_quant_w()

    Returns:
        [..., N] bfloat16
    """
    orig = x.shape
    x2d  = x.reshape(-1, x.shape[-1]).contiguous()
    M, K = x2d.shape
    N    = w_fp8.shape[0]
    assert w_fp8.shape[1] == K
    assert w_fp8.is_contiguous()

    BLOCK_M = max(triton.next_power_of_2(M), 16)
    out = torch.empty(M, N, dtype=torch.bfloat16, device=x.device)

    grid = lambda meta: (triton.cdiv(N, meta['BLOCK_N']),)
    _fp8w_bf16a_kernel[grid](
        x2d, w_fp8, w_scale.flatten(), out,
        M, N, K,
        x2d.stride(0), x2d.stride(1),
        w_fp8.stride(0), w_fp8.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M,
    )
    return out.reshape(*orig[:-1], N)


# ══════════════════════════════════════════════════════════════════════════════
# § GDN prefill preprocessing
# ══════════════════════════════════════════════════════════════════════════════
#
# Fuses 9–10 eager kernel dispatches per GDN layer into one:
#   l2_norm(q)  per key-head  →  repeat_interleave by ratio  →  q_out [T,H_VAL,D]
#   l2_norm(k)  per key-head  →  repeat_interleave by ratio  →  k_out [T,H_VAL,D]
#   sigmoid(b)                                               →  beta  [T,H_VAL]
#   -exp(A_log) * softplus(a + dt)                           →  g     [T,H_VAL]
#
# Grid: (T, H_VAL).  Each program handles one (t, h_val) pair.
# h_key = h_val // RATIO; both key heads map to the same normalised vector so
# we load once and write twice (ratio times).
#

@triton.jit
def _gdn_preprocess_kernel(
    Q_ptr, K_ptr,             # [T, H_KEY, D]  bf16
    B_ptr, A_ptr,             # [T, H_VAL]     bf16
    ALOG_ptr, DT_ptr,         # [H_VAL]        fp32
    QO_ptr, KO_ptr,           # [T, H_VAL, D]  bf16  (output)
    GO_ptr, BO_ptr,           # [T, H_VAL]     bf16  (output)
    H_KEY:  tl.constexpr,
    H_VAL:  tl.constexpr,
    RATIO:  tl.constexpr,
    D:      tl.constexpr,
    EPS:    tl.constexpr,
):
    pid_t  = tl.program_id(0)   # time step
    pid_hv = tl.program_id(1)   # value-head index
    h_key  = pid_hv // RATIO

    d_offs = tl.arange(0, D)

    # ── Q: load key-head slice, l2-normalise, write to val-head slot ──────────
    q = tl.load(Q_ptr + pid_t * H_KEY * D + h_key * D + d_offs).to(tl.float32)
    q_inv = tl.rsqrt(tl.sum(q * q) + EPS)
    tl.store(QO_ptr + pid_t * H_VAL * D + pid_hv * D + d_offs,
             (q * q_inv).to(tl.bfloat16))

    # ── K: same ───────────────────────────────────────────────────────────────
    k = tl.load(K_ptr + pid_t * H_KEY * D + h_key * D + d_offs).to(tl.float32)
    k_inv = tl.rsqrt(tl.sum(k * k) + EPS)
    tl.store(KO_ptr + pid_t * H_VAL * D + pid_hv * D + d_offs,
             (k * k_inv).to(tl.bfloat16))

    # ── beta = sigmoid(b) ─────────────────────────────────────────────────────
    b_f = tl.load(B_ptr + pid_t * H_VAL + pid_hv).to(tl.float32)
    tl.store(BO_ptr + pid_t * H_VAL + pid_hv,
             (1.0 / (1.0 + tl.exp(-b_f))).to(tl.bfloat16))

    # ── g = -exp(A_log) * softplus(a + dt) ───────────────────────────────────
    a_f    = tl.load(A_ptr    + pid_t * H_VAL + pid_hv).to(tl.float32)
    alog_f = tl.load(ALOG_ptr + pid_hv).to(tl.float32)
    dt_f   = tl.load(DT_ptr   + pid_hv).to(tl.float32)
    x      = a_f + dt_f
    sp     = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))   # stable softplus
    tl.store(GO_ptr + pid_t * H_VAL + pid_hv,
             (-tl.exp(alog_f) * sp).to(tl.bfloat16))


def gdn_prefill_preprocess(
    q_raw:  torch.Tensor,   # [B, T, H_KEY, D]  bf16
    k_raw:  torch.Tensor,   # [B, T, H_KEY, D]  bf16
    b:      torch.Tensor,   # [B, T, H_VAL]     bf16
    a:      torch.Tensor,   # [B, T, H_VAL]     bf16
    A_log:  torch.Tensor,   # [H_VAL]           fp32
    dt:     torch.Tensor,   # [H_VAL]           fp32
    ratio:  int  = 2,
    eps:    float = 1e-6,
) -> tuple:
    """
    Returns (q_out, k_out, g, beta) with shapes [B,T,H_VAL,D], [B,T,H_VAL,D],
    [B,T,H_VAL], [B,T,H_VAL] all in bfloat16.
    Replaces: l2norm×2, repeat_interleave×2, sigmoid, exp+softplus+mul (~9 kernels) → 1.
    Pass the returned q,k to chunk_gated_delta_rule with use_qk_l2norm_in_kernel=False.
    """
    B, T, H_KEY, D = q_raw.shape
    H_VAL = H_KEY * ratio
    assert H_VAL == b.shape[-1], "H_VAL mismatch"
    assert D & (D - 1) == 0,     "D must be a power of 2"

    q_raw  = q_raw.contiguous()
    k_raw  = k_raw.contiguous()
    b      = b.contiguous().view(B * T, H_VAL)
    a      = a.contiguous().view(B * T, H_VAL)
    A_log  = A_log.float().contiguous()
    dt     = dt.float().contiguous()
    qk_2d  = q_raw.view(B * T, H_KEY, D)
    kk_2d  = k_raw.view(B * T, H_KEY, D)

    q_out   = torch.empty(B * T, H_VAL, D, dtype=torch.bfloat16, device=q_raw.device)
    k_out   = torch.empty_like(q_out)
    g_out   = torch.empty(B * T, H_VAL,    dtype=torch.bfloat16, device=q_raw.device)
    beta_out = torch.empty_like(g_out)

    _gdn_preprocess_kernel[(B * T, H_VAL)](
        qk_2d, kk_2d, b, a, A_log, dt,
        q_out, k_out, g_out, beta_out,
        H_KEY=H_KEY, H_VAL=H_VAL, RATIO=ratio, D=D, EPS=eps,
    )

    return (q_out.view(B, T, H_VAL, D),
            k_out.view(B, T, H_VAL, D),
            g_out.view(B, T, H_VAL),
            beta_out.view(B, T, H_VAL))


# ══════════════════════════════════════════════════════════════════════════════
# § 4  Unit tests
# ══════════════════════════════════════════════════════════════════════════════

@torch.inference_mode()
def _test_gemma_rms_norm():
    torch.manual_seed(42)
    for D in (256, 1024):
        w = torch.randn(D, dtype=torch.bfloat16, device=_DEVICE) * 0.1
        x = torch.randn(4, 1, D, dtype=torch.bfloat16, device=_DEVICE)
        xf  = x.float()
        rms = xf.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
        ref = (xf * rms).to(torch.bfloat16) * (1.0 + w)
        out  = gemma_rms_norm(x, w)
        diff = (ref - out).abs().max().item()
        assert diff == 0.0, f"D={D}: max diff {diff:.2e}"
        print(f"  D={D}: max_diff={diff:.2e}  PASS")
    D = 256
    w = torch.randn(D, dtype=torch.bfloat16, device=_DEVICE) * 0.1
    base = torch.randn(8, 512, dtype=torch.bfloat16, device=_DEVICE)
    x_nc = base[:, :256]
    assert not x_nc.is_contiguous()
    xf   = x_nc.float()
    rms  = xf.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
    ref  = (xf * rms).to(torch.bfloat16) * (1.0 + w)
    out  = gemma_rms_norm(x_nc, w)
    diff = (ref - out).abs().max().item()
    assert diff == 0.0, f"non-contiguous: max diff {diff:.2e}"
    print(f"  non-contiguous (stride={x_nc.stride(0)}): max_diff={diff:.2e}  PASS")


@torch.inference_mode()
def _test_fused_rms_norm_fp8():
    torch.manual_seed(42)
    _FP8MAX = 448.0
    for D in (1024, 4096):
        x = torch.randn(1, D, dtype=torch.bfloat16, device=_DEVICE)
        w = torch.randn(D, dtype=torch.bfloat16, device=_DEVICE) * 0.1
        xf = x.float()
        rms_inv = (xf.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt()
        normed = (xf * rms_inv).to(torch.bfloat16) * (1.0 + w)
        amax = normed.abs().max().clamp(min=1e-12)
        ref_fp8   = (normed.float() * (_FP8MAX / amax)).clamp(-_FP8MAX, _FP8MAX).to(torch.float8_e4m3fn)
        ref_scale = (amax / _FP8MAX).to(torch.float32)
        fp8_out, scale_a = fused_rms_norm_fp8(x, w)
        assert scale_a.shape == (1, 1), f"D={D}: scale shape {scale_a.shape}"
        scale_diff = (scale_a[0, 0] - ref_scale).abs().item()
        fp8_diff   = (fp8_out.float() - ref_fp8.float()).abs()
        n_wrong    = (fp8_diff > 32.0).sum().item()
        assert n_wrong == 0, f"D={D}: {n_wrong} elements off by >1 ULP"
        assert scale_diff < 1e-4, f"D={D}: scale diff {scale_diff:.2e}"
        print(f"  D={D}: max_ulp_diff={fp8_diff.max():.1f}  scale_diff={scale_diff:.2e}  PASS")


def _test_fused_rms_norm_gated():
    torch.manual_seed(7)
    for D in (128, 256):
        B, H = 1, 4
        x = torch.randn(B, 1, H, D, dtype=torch.bfloat16, device=_DEVICE)
        z = torch.randn(B, 1, H, D, dtype=torch.bfloat16, device=_DEVICE)
        w = torch.ones(D, dtype=torch.bfloat16, device=_DEVICE)
        flat = x.reshape(-1, D).float()
        rms  = flat.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
        normed = (flat * rms).to(torch.bfloat16) * w
        ref  = (normed * torch.nn.functional.silu(z.reshape(-1, D))).reshape(B, 1, H, D)
        out  = fused_rms_norm_gated(x, z, w)
        diff = (ref - out).abs().max().item()
        assert diff == 0.0, f"D={D}: max diff {diff:.2e}"
        print(f"  D={D}: max_diff={diff:.2e}  PASS")


@torch.inference_mode()
def _test_fused_add_rms_norm_fp8():
    torch.manual_seed(19)
    _FP8MAX = 448.0
    for D in (1024, 3584):
        rows = 2
        x   = torch.randn(rows, D, dtype=torch.bfloat16, device=_DEVICE)
        r   = torch.randn(rows, D, dtype=torch.bfloat16, device=_DEVICE)
        w   = torch.randn(D, dtype=torch.bfloat16, device=_DEVICE) * 0.1
        # Reference: x += r, then GemmaRMSNorm, then FP8 quant
        x_ref = (x + r)
        xf = x_ref.float()
        rms_inv = (xf.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt()
        normed = (xf * rms_inv).to(torch.bfloat16) * (1.0 + w)
        amax = normed.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        ref_fp8   = (normed.float() * (_FP8MAX / amax)).clamp(-_FP8MAX, _FP8MAX).to(torch.float8_e4m3fn)
        ref_scale = (amax / _FP8MAX).to(torch.float32)
        # x is modified in-place by the kernel
        x_copy = x.clone()
        fp8_out, scale_a = fused_add_rms_norm_fp8(x_copy, r, w)
        # x_copy should now equal x + r
        add_diff   = (x_copy - x_ref).abs().max().item()
        scale_diff = (scale_a - ref_scale).abs().max().item()
        fp8_diff   = (fp8_out.float() - ref_fp8.float()).abs()
        n_wrong    = (fp8_diff > 32.0).sum().item()
        assert add_diff == 0.0, f"D={D}: in-place add diff {add_diff:.2e}"
        assert n_wrong == 0,    f"D={D}: {n_wrong} elements off by >1 ULP"
        assert scale_diff < 1e-4, f"D={D}: scale diff {scale_diff:.2e}"
        print(f"  D={D}: add_diff=0  max_ulp_diff={fp8_diff.max():.1f}  scale_diff={scale_diff:.2e}  PASS")


@torch.inference_mode()
def _test_fused_silu_mul_fp8():
    torch.manual_seed(11)
    _FP8MAX = 448.0
    for D in (3584, 2048):
        rows = 2
        gate = torch.randn(rows, D, dtype=torch.bfloat16, device=_DEVICE)
        up   = torch.randn(rows, D, dtype=torch.bfloat16, device=_DEVICE)
        act  = torch.nn.functional.silu(gate.float()) * up.float()
        amax = act.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        ref_fp8   = (act * (_FP8MAX / amax)).clamp(-_FP8MAX, _FP8MAX).to(torch.float8_e4m3fn)
        ref_scale = (amax / _FP8MAX).to(torch.float32)
        fp8_out, scale_a = fused_silu_mul_fp8(gate, up)
        assert scale_a.shape == (rows, 1)
        scale_diff = (scale_a - ref_scale).abs().max().item()
        fp8_diff   = (fp8_out.float() - ref_fp8.float()).abs()
        n_wrong    = (fp8_diff > 32.0).sum().item()
        assert n_wrong == 0, f"D={D}: {n_wrong} elements off by >1 ULP"
        assert scale_diff < 1e-4, f"D={D}: scale diff {scale_diff:.2e}"
        print(f"  D={D}: max_ulp_diff={fp8_diff.max():.1f}  scale_diff={scale_diff:.2e}  PASS")


@torch.inference_mode()
def _test_fused_sigmoid_mul_fp8():
    torch.manual_seed(13)
    _FP8MAX = 448.0
    for D in (2048, 4096):
        rows = 2
        out  = torch.randn(rows, D, dtype=torch.bfloat16, device=_DEVICE)
        gate = torch.randn(rows, D, dtype=torch.bfloat16, device=_DEVICE)
        act  = out.float() * torch.sigmoid(gate.float())
        amax = act.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        ref_fp8   = (act * (_FP8MAX / amax)).clamp(-_FP8MAX, _FP8MAX).to(torch.float8_e4m3fn)
        ref_scale = (amax / _FP8MAX).to(torch.float32)
        fp8_out, scale_a = fused_sigmoid_mul_fp8(out, gate)
        assert scale_a.shape == (rows, 1)
        scale_diff = (scale_a - ref_scale).abs().max().item()
        fp8_diff   = (fp8_out.float() - ref_fp8.float()).abs()
        n_wrong    = (fp8_diff > 32.0).sum().item()
        assert n_wrong == 0, f"D={D}: {n_wrong} elements off by >1 ULP"
        assert scale_diff < 1e-4, f"D={D}: scale diff {scale_diff:.2e}"
        print(f"  D={D}: max_ulp_diff={fp8_diff.max():.1f}  scale_diff={scale_diff:.2e}  PASS")


@torch.inference_mode()
def _test_fused_rms_norm_gated_fp8():
    torch.manual_seed(17)
    _FP8MAX = 448.0
    H, D = 16, 128
    for tokens in (1, 2):
        out = torch.randn(tokens, H, D, dtype=torch.bfloat16, device=_DEVICE).contiguous()
        z   = torch.randn(tokens, H, D, dtype=torch.bfloat16, device=_DEVICE).contiguous()
        w   = torch.randn(D, dtype=torch.bfloat16, device=_DEVICE)
        inner = H * D
        ref_vals = torch.zeros(tokens, inner, dtype=torch.float32, device=_DEVICE)
        for t in range(tokens):
            for h in range(H):
                x_h = out[t, h].float()
                z_h = z[t, h].float()
                rms_inv = (x_h.pow(2).mean() + 1e-6).rsqrt()
                normed  = (x_h * rms_inv).to(torch.bfloat16) * w
                sg_z    = torch.nn.functional.silu(z_h.to(torch.bfloat16).float())
                ref_vals[t, h*D:(h+1)*D] = normed.float() * sg_z
        amax      = ref_vals.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        ref_fp8   = (ref_vals * (_FP8MAX / amax)).clamp(-_FP8MAX, _FP8MAX).to(torch.float8_e4m3fn)
        ref_scale = (amax / _FP8MAX).to(torch.float32)
        fp8_out, scale_a = fused_rms_norm_gated_fp8(out, z, w)
        assert fp8_out.shape == (tokens, inner)
        assert scale_a.shape == (tokens, 1)
        scale_diff = (scale_a - ref_scale).abs().max().item()
        fp8_diff   = (fp8_out.float() - ref_fp8.float()).abs()
        n_wrong    = (fp8_diff > 32.0).sum().item()
        assert n_wrong == 0, f"tokens={tokens}: {n_wrong} elements off by >1 ULP"
        assert scale_diff < 1e-4, f"tokens={tokens}: scale diff {scale_diff:.2e}"
        print(f"  tokens={tokens}: max_ulp_diff={fp8_diff.max():.1f}  scale_diff={scale_diff:.2e}  PASS")


@torch.inference_mode()
def _test_fused_gdn_gate():
    torch.manual_seed(7)
    import torch.nn.functional as F
    H = 16
    for B, T in [(1, 1), (1, 2)]:
        # Simulate non-contiguous b/a from in_proj split (stride_tok = full_width)
        full_width = 8224
        raw = torch.randn(B, T, full_width, dtype=torch.bfloat16, device=_DEVICE)
        b = raw[..., 6176:6192]   # [B, T, H] non-contiguous
        a = raw[..., 6192:6208]
        A_log = torch.randn(H, dtype=torch.bfloat16, device=_DEVICE)
        dt    = torch.randn(H, dtype=torch.bfloat16, device=_DEVICE)

        beta_ref = torch.sigmoid(b.float()).to(torch.bfloat16)
        g_ref    = (-A_log.float().exp() * F.softplus(a.float() + dt.float())).to(torch.bfloat16)

        beta_out, g_out = fused_gdn_gate(b, a, A_log, dt)
        err_beta = (beta_out - beta_ref).abs().max().item()
        err_g    = (g_out    - g_ref   ).abs().max().item()
        assert err_beta < 0.01 and err_g < 0.01, \
            f"B={B},T={T}: beta_err={err_beta:.4f} g_err={err_g:.4f}"
        print(f"  B={B},T={T}: beta_err={err_beta:.4f}  g_err={err_g:.4f}  PASS")


@torch.inference_mode()
def _test_fused_rms_norm_gated_fp8_spec():
    torch.manual_seed(19)
    _FP8MAX = 448.0
    H, D = 16, 128
    full_width = 8224
    for T in (2,):
        # out0/out1: contiguous [1, 1, H, D] from recurrent
        out0 = torch.randn(1, 1, H, D, dtype=torch.bfloat16, device=_DEVICE)
        out1 = torch.randn(1, 1, H, D, dtype=torch.bfloat16, device=_DEVICE)
        # z: non-contiguous [1, T, H*D] (slice of wider in_proj output)
        raw  = torch.randn(1, T, full_width, dtype=torch.bfloat16, device=_DEVICE)
        z    = raw[..., :H * D]   # [1, T, H*D], stride(-2)=full_width
        w    = torch.randn(D, dtype=torch.bfloat16, device=_DEVICE)

        # Reference using existing fused_rms_norm_gated_fp8 with cat + contiguous
        out_cat = torch.cat([out0, out1], dim=1).view(T, H, D).contiguous()
        z_cont  = z.view(T, H, D).contiguous()
        ref_fp8, ref_scale = fused_rms_norm_gated_fp8(out_cat, z_cont, w)

        fp8_out, scale_a = fused_rms_norm_gated_fp8_spec(out0, out1, z, w)
        scale_diff = (scale_a - ref_scale).abs().max().item()
        fp8_diff   = (fp8_out.float() - ref_fp8.float()).abs()
        n_wrong    = (fp8_diff > 0.0).sum().item()
        assert n_wrong == 0, f"T={T}: {n_wrong} elements differ"
        assert scale_diff < 1e-6, f"T={T}: scale_diff={scale_diff:.2e}"
        print(f"  T={T}: max_fp8_diff={fp8_diff.max():.1f}  scale_diff={scale_diff:.2e}  PASS")

@torch.inference_mode()
def _test_causal_conv1d_spec():
    from causal_conv1d import causal_conv1d_update
    torch.manual_seed(42)
    B, DIM, W = 1, 3 * 16 * 128, 4
    full_width = 8224
    # x: non-contiguous [B, 2, DIM] as a slice of a wider tensor
    raw = torch.randn(B, 2, full_width, dtype=torch.bfloat16, device=_DEVICE)
    x   = raw[..., :DIM]  # [B, 2, DIM], stride(-1)=1 but stride(-2)=full_width

    weight = torch.randn(DIM, W, dtype=torch.bfloat16, device=_DEVICE)
    # state layout: [B, DIM, W-1] non-contiguous with strides (DIM*(W-1), 1, DIM) — mirrors infer.py
    state_ref = torch.zeros(B, W - 1, DIM, dtype=torch.bfloat16, device=_DEVICE).permute(0, 2, 1)

    # reference: two sequential causal_conv1d_update calls
    ref_state = state_ref.clone()
    ref_y0 = causal_conv1d_update(x[:, 0, :].contiguous(), ref_state, weight, bias=None, activation="silu")
    mid_ref = ref_state.clone()
    ref_y1 = causal_conv1d_update(x[:, 1, :].contiguous(), ref_state, weight, bias=None, activation="silu")

    # kernel under test
    state_tst = state_ref.clone()
    mid_tst   = torch.empty_like(state_tst)
    out = causal_conv1d_spec(x, state_tst, mid_tst, weight)

    err_y0  = (out[:, 0, :] - ref_y0).abs().max().item()
    err_y1  = (out[:, 1, :] - ref_y1).abs().max().item()
    err_mid = (mid_tst - mid_ref).abs().max().item()
    err_st  = (state_tst - ref_state).abs().max().item()
    assert err_y0  < 0.01, f"y0 err={err_y0:.4f}"
    assert err_y1  < 0.01, f"y1 err={err_y1:.4f}"
    assert err_mid < 0.01, f"mid err={err_mid:.4f}"
    assert err_st  < 0.01, f"state err={err_st:.4f}"
    print(f"  y0={err_y0:.4f}  y1={err_y1:.4f}  mid={err_mid:.4f}  state={err_st:.4f}  PASS")


@torch.inference_mode()
def _test_gdn_spec_fused():
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
    torch.manual_seed(99)
    H, K, V = 16, 128, 128
    full_width = 8224

    A_log  = torch.randn(H, dtype=torch.bfloat16, device=_DEVICE)
    dt     = torch.randn(H, dtype=torch.bfloat16, device=_DEVICE)
    raw    = torch.randn(1, 2, full_width, dtype=torch.bfloat16, device=_DEVICE)
    a = raw[..., :H]      # [1, 2, H]  non-contiguous
    b = raw[..., H:2*H]   # [1, 2, H]  non-contiguous
    q = torch.randn(1, 2, H, K, dtype=torch.bfloat16, device=_DEVICE)
    k = torch.randn(1, 2, H, K, dtype=torch.bfloat16, device=_DEVICE)
    v = torch.randn(1, 2, H, V, dtype=torch.bfloat16, device=_DEVICE)
    h0 = torch.randn(1, H, K, V, dtype=torch.float32, device=_DEVICE)
    scale = K ** -0.5

    # reference: fused_gdn_gate + 2x fused_recurrent_gated_delta_rule
    import torch.nn.functional as F
    beta_ref = torch.sigmoid(b.float()).to(torch.bfloat16)
    g_ref    = (-A_log.float().exp() * F.softplus(a.float() + dt.float())).to(torch.bfloat16)
    # fused_gdn_gate shape convention: [B, T, H]

    out0_ref, h1_ref = fused_recurrent_gated_delta_rule(
        q[:, 0:1, :, :], k[:, 0:1, :, :], v[:, 0:1, :, :],
        g=g_ref[:, 0:1, :], beta=beta_ref[:, 0:1, :],
        use_qk_l2norm_in_kernel=True, initial_state=h0, output_final_state=True,
        scale=scale,
    )
    out1_ref, h2_ref = fused_recurrent_gated_delta_rule(
        q[:, 1:2, :, :], k[:, 1:2, :, :], v[:, 1:2, :, :],
        g=g_ref[:, 1:2, :], beta=beta_ref[:, 1:2, :],
        use_qk_l2norm_in_kernel=True, initial_state=h1_ref, output_final_state=True,
        scale=scale,
    )

    out, ht1, ht2 = gdn_spec_fused(A_log, a, b, dt, q, k, v, h0, scale=scale)

    # output shape: [1, 2, H, V]
    err_o0  = (out[:, 0, :, :] - out0_ref[:, 0, :, :]).abs().max().item()
    err_o1  = (out[:, 1, :, :] - out1_ref[:, 0, :, :]).abs().max().item()
    err_ht1 = (ht1[0] - h1_ref[0]).abs().max().item()
    err_ht2 = (ht2[0] - h2_ref[0]).abs().max().item()
    assert err_o0  < 0.05, f"out0 err={err_o0:.4f}"
    assert err_o1  < 0.05, f"out1 err={err_o1:.4f}"
    assert err_ht1 < 0.01, f"ht1  err={err_ht1:.4f}"
    assert err_ht2 < 0.01, f"ht2  err={err_ht2:.4f}"
    print(f"  out0={err_o0:.4f}  out1={err_o1:.4f}  ht1={err_ht1:.4f}  ht2={err_ht2:.4f}  PASS")


@torch.inference_mode()
def _test_fused_layer_norm_fp8_tensor():
    torch.manual_seed(3)
    for D in [768, 1152]:
        N = 3520
        x = torch.randn(N, D, dtype=torch.bfloat16, device=_DEVICE)
        w = torch.randn(D, dtype=torch.bfloat16, device=_DEVICE)
        b = torch.randn(D, dtype=torch.bfloat16, device=_DEVICE)
        import torch.nn.functional as F
        ref_bf16 = F.layer_norm(x, [D], w, b)
        amax_ref  = ref_bf16.float().abs().max().clamp(1e-12)
        ref_fp8   = (ref_bf16.float() * (448.0 / amax_ref)).clamp(-448, 448).to(torch.float8_e4m3fn)
        scale_ref = (amax_ref / 448.0).to(torch.float32)
        fp8_out, scale = fused_layer_norm_fp8_tensor(x, w, b)
        # BF16 intermediate check (should be close to F.layer_norm)
        err_bf16 = (fp8_out.float() / _FP8MAX_VAL * scale.item() * _FP8MAX_VAL - ref_bf16.float()).abs().max().item()
        # FP8 error: allow 1 step at max (step size at fp8 max ~32); BF16 rounding
        # in the kernel causes at most 1 FP8 boundary crossing
        err_fp8 = (fp8_out.float() - ref_fp8.float()).abs().max().item()
        err_s   = (scale - scale_ref).abs().item()
        assert err_fp8 <= 33.0, f"D={D} fp8 err={err_fp8}"  # 1 FP8 step at max
        assert err_s < 1e-4,    f"D={D} scale err={err_s}"
        print(f"  D={D}  fp8_err={err_fp8:.1f}  scale_err={err_s:.2e}  PASS")

@torch.inference_mode()
def _test_fp8_quant_tensor():
    torch.manual_seed(42)
    x = torch.randn(3520, 768, dtype=torch.bfloat16, device=_DEVICE)
    fp8_out, scale = fp8_quant_tensor(x)
    # reference: per-tensor eager
    amax_ref = x.float().abs().max().clamp(1e-12)
    x_ref = (x.float() * (448.0 / amax_ref)).clamp(-448, 448).to(torch.float8_e4m3fn)
    scale_ref = (amax_ref / 448.0).to(torch.float32)
    err = (fp8_out.float() - x_ref.float()).abs().max().item()
    err_s = (scale - scale_ref).abs().item()
    assert err <= 1.0, f"fp8 err={err}"   # quantisation rounding ≤ 1 ULP
    assert err_s < 1e-5, f"scale err={err_s}"
    print(f"  fp8_err={err:.3f}  scale_err={err_s:.2e}  PASS")

@torch.inference_mode()
def _test_vit_rope():
    torch.manual_seed(7)
    N, HEADS, HDIM = 3520, 12, 64
    HALF = HDIM // 2
    q   = torch.randn(N, HEADS, HDIM, dtype=torch.bfloat16, device=_DEVICE)
    k   = torch.randn(N, HEADS, HDIM, dtype=torch.bfloat16, device=_DEVICE)
    cos = torch.randn(N, HALF,  dtype=torch.bfloat16, device=_DEVICE)
    sin = torch.randn(N, HALF,  dtype=torch.bfloat16, device=_DEVICE)
    # reference: float32 arithmetic + BF16 store (matches kernel)
    c = cos.float().unsqueeze(1); s = sin.float().unsqueeze(1)
    q1, q2 = q[..., :HALF].float(), q[..., HALF:].float()
    k1, k2 = k[..., :HALF].float(), k[..., HALF:].float()
    q_ref = torch.cat([(q1*c - q2*s).to(torch.bfloat16),
                        (q2*c + q1*s).to(torch.bfloat16)], dim=-1)
    k_ref = torch.cat([(k1*c - k2*s).to(torch.bfloat16),
                        (k2*c + k1*s).to(torch.bfloat16)], dim=-1)
    q_out, k_out = vit_rope(q, k, cos, sin)
    eq = (q_out - q_ref).abs().max().item()
    ek = (k_out - k_ref).abs().max().item()
    assert eq < 0.01, f"q err={eq}"
    assert ek < 0.01, f"k err={ek}"
    print(f"  q_err={eq:.4f}  k_err={ek:.4f}  PASS")

@torch.inference_mode()
def _test_fp8w_bf16a_gemm():
    """Numerical correctness: fp8w_bf16a_gemm vs reference BF16 GEMM."""
    torch.manual_seed(0)
    _FP8MAX = 448.0

    for M, N, K, desc in [
        (2, 4096,  4096,  "o_proj / GDN-out [4096×4096]  T=2"),
        (2, 4096,  12288, "FFN-down         [4096×12288] T=2"),
        (2, 24576, 4096,  "FFN-gateup       [24576×4096] T=2"),
        (2, 10240, 4096,  "attn-qkv         [10240×4096] T=2"),
        (1, 4096,  4096,  "single-token     [4096×4096]  T=1"),
    ]:
        x_bf  = torch.randn(M, K, dtype=torch.bfloat16, device=_DEVICE) * 0.1

        # build FP8 weight with per-row (= per-output-column) scale
        w_raw = torch.randn(N, K, dtype=torch.float32, device=_DEVICE) * 0.1
        amax  = w_raw.abs().max().clamp(min=1e-12)
        w_fp8 = (w_raw * (_FP8MAX / amax)).clamp(-_FP8MAX, _FP8MAX).to(torch.float8_e4m3fn)
        w_s   = (amax / _FP8MAX).to(torch.float32).view(1, 1).expand(1, N).contiguous()
        # effective weight in BF16: w_fp8.float() * w_s[0,n] per row n
        w_eff = w_fp8.float() * w_s.squeeze(0)[:, None]  # [N, K]

        # reference: plain BF16 GEMM + scale already baked into w_eff
        ref = (x_bf.float() @ w_eff.T).to(torch.bfloat16)

        out = fp8w_bf16a_gemm(x_bf, w_fp8, w_s)

        # FP8 quantisation error is ~1/448; BF16 has 7 mantissa bits → tol ~1%
        atol = ref.abs().max().item() * 0.02
        diff = (out - ref).abs().max().item()
        assert diff <= atol, f"{desc}: max_diff={diff:.3e} > tol={atol:.3e}"
        print(f"  {desc}: max_diff={diff:.3e}  PASS")


@torch.inference_mode()
def _test_gdn_prefill_preprocess():
    """Compare kernel outputs against eager PyTorch reference for each sub-op."""
    import torch.nn.functional as F
    torch.manual_seed(7)
    T, H_KEY, H_VAL, D, RATIO = 880, 16, 32, 128, 2
    q_raw = torch.randn(1, T, H_KEY, D,  dtype=torch.bfloat16, device=_DEVICE)
    k_raw = torch.randn(1, T, H_KEY, D,  dtype=torch.bfloat16, device=_DEVICE)
    b     = torch.randn(1, T, H_VAL,     dtype=torch.bfloat16, device=_DEVICE)
    a     = torch.randn(1, T, H_VAL,     dtype=torch.bfloat16, device=_DEVICE)
    A_log = torch.randn(H_VAL,           dtype=torch.float32,  device=_DEVICE)
    dt    = torch.randn(H_VAL,           dtype=torch.float32,  device=_DEVICE)

    # ── eager reference ────────────────────────────────────────────────────────
    q_f  = q_raw.float()
    k_f  = k_raw.float()
    q_n  = (q_f / (q_f.norm(dim=-1, keepdim=True) + 1e-6)).bfloat16()
    k_n  = (k_f / (k_f.norm(dim=-1, keepdim=True) + 1e-6)).bfloat16()
    q_ref   = q_n.repeat_interleave(RATIO, dim=2)
    k_ref   = k_n.repeat_interleave(RATIO, dim=2)
    beta_ref = torch.sigmoid(b)
    g_ref    = (-A_log.exp() * F.softplus(a.float() + dt)).bfloat16()

    # ── fused kernel ───────────────────────────────────────────────────────────
    q_out, k_out, g_out, beta_out = gdn_prefill_preprocess(
        q_raw, k_raw, b, a, A_log, dt, ratio=RATIO)

    def check(name, got, ref, atol=2e-2):
        diff = (got.float() - ref.float()).abs()
        assert diff.max().item() < atol, \
            f"{name}: max_diff={diff.max().item():.3e} (atol={atol})"
        print(f"  {name}: max_diff={diff.max().item():.3e}  PASS")

    check("q_out",   q_out,   q_ref)
    check("k_out",   k_out,   k_ref)
    check("beta_out", beta_out, beta_ref)
    check("g_out",   g_out,   g_ref)


@torch.inference_mode()
def _test_gdn_prefill_oracle():
    """Compare full dn_prefill output: original eager path vs fused-preprocess path."""
    import torch.nn.functional as F
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from infer import (load_weights, GraphExecutor, MODEL_PATH,
                       N_LAYERS, ATTN_LAYERS, HIDDEN, DTYPE, DN_KEY_HEADS,
                       DN_VAL_HEADS, DN_DIM, DN_CONV, fp8_linear,
                       fused_rms_norm_gated_fp8)
    from causal_conv1d import causal_conv1d_fn

    w  = load_weights(MODEL_PATH)
    ex = GraphExecutor(w)
    gdn_idx = [i for i in range(N_LAYERS) if i not in ATTN_LAYERS][0]
    lw = w.layers[gdn_idx]

    torch.manual_seed(3)
    T    = 880
    h_fp8 = torch.randn(1, T, HIDDEN, dtype=DTYPE, device=_DEVICE).to(torch.float8_e4m3fn)
    sa    = torch.ones(T, 1, dtype=torch.float32, device=_DEVICE)

    # Both paths share the same in_proj + conv output; only the preprocess differs.
    out_proj = fp8_linear(h_fp8, sa, lw.in_fp8, lw.in_s)
    iqkv, iz, ib = lw.in_split
    qkv, z, b, a = out_proj.split([iqkv, iz, ib, ib], dim=-1)
    qkv_inner = (DN_KEY_HEADS * 2 + DN_VAL_HEADS) * DN_DIM
    conv_st   = torch.zeros(1, DN_CONV - 1, qkv_inner, dtype=DTYPE, device=_DEVICE).permute(0, 2, 1)
    qkv_conv  = causal_conv1d_fn(qkv.transpose(1, 2), lw.conv_w, bias=None, activation="silu",
                                  initial_states=conv_st).transpose(1, 2)
    qk_inner  = DN_KEY_HEADS * DN_DIM
    v_inner   = DN_VAL_HEADS * DN_DIM
    q_raw, k_raw, v_raw = qkv_conv.split([qk_inner, qk_inner, v_inner], dim=-1)
    v = v_raw.view(1, T, DN_VAL_HEADS, DN_DIM)
    ratio = DN_VAL_HEADS // DN_KEY_HEADS

    # ── original path ─────────────────────────────────────────────────────────
    rec_ref = torch.zeros(1, DN_VAL_HEADS, DN_DIM, DN_DIM, dtype=torch.float32, device=_DEVICE)
    q1 = q_raw.view(1, T, DN_KEY_HEADS, DN_DIM).repeat_interleave(ratio, dim=2)
    k1 = k_raw.view(1, T, DN_KEY_HEADS, DN_DIM).repeat_interleave(ratio, dim=2)
    beta1 = torch.sigmoid(b)
    g1    = (-lw.A_log.float().exp() * F.softplus(a.float() + lw.dt.float())).to(DTYPE)
    out_ref, state_ref = chunk_gated_delta_rule(
        q1, k1, v.clone(), g=g1, beta=beta1,
        use_qk_l2norm_in_kernel=True, output_final_state=True, initial_state=rec_ref)

    # ── fused path ────────────────────────────────────────────────────────────
    rec_fus = torch.zeros(1, DN_VAL_HEADS, DN_DIM, DN_DIM, dtype=torch.float32, device=_DEVICE)
    q2, k2, g2, beta2 = gdn_prefill_preprocess(
        q_raw.reshape(1, T, DN_KEY_HEADS, DN_DIM),
        k_raw.reshape(1, T, DN_KEY_HEADS, DN_DIM),
        b, a, lw.A_log, lw.dt, ratio=ratio)
    out_fus, state_fus = chunk_gated_delta_rule(
        q2, k2, v.clone(), g=g2, beta=beta2,
        use_qk_l2norm_in_kernel=False, output_final_state=True, initial_state=rec_fus)

    # Compare recurrence output (BF16) — before fp8 quant, so no rounding noise
    out_diff   = (out_fus.float() - out_ref.float()).abs()
    state_diff = (state_fus - state_ref).abs()
    print(f"  recurrence out: max_diff={out_diff.max().item():.3e}  mean={out_diff.mean().item():.3e}")
    print(f"  rec_state:      max_diff={state_diff.max().item():.3e}")
    assert out_diff.max().item()   < 1e-2, f"recurrence diff: {out_diff.max().item():.3e}"
    assert state_diff.max().item() < 1e-2, f"state diff: {state_diff.max().item():.3e}"


# ══════════════════════════════════════════════════════════════════════════════
# § D  fused_decode_attn — single-pass T=4 GQA decode attention with causal tail
# ══════════════════════════════════════════════════════════════════════════════
#
# One flash-attention-style kernel over the whole live range [0, kv_seq + T), rather
# than an unmasked flash call plus a second kernel merging a causal tail into its
# output.  Two properties this buys:
#
#   * the GQA group is packed into the query tile -- T positions x G group members
#     become M = T*G rows against KV_HEADS heads -- so each K/V byte is read once per
#     step instead of the ~1.5-1.9x flash costs at seqlen_q=4;
#   * one fp32 accumulator from start to finish.  The causal mask is applied only
#     where the key index reaches kv_seq, so the newly appended tokens need no
#     separate pass and there are no partial outputs to merge.
#
# Split-K is still needed for occupancy (only KV_HEADS=4 heads), but the splits
# exchange fp32 (out, lse) partials, which is a different thing from merging a
# rounded bf16 output.  The combine also emits the unpacked [1, T, QH, D] layout
# directly, so no reshape copies bracket the kernel.
#
# k_new/v_new must already be written into the cache at [kv_seq, kv_seq+T).

@triton.jit
def _decode_attn_split_kernel(
    Q, KC, VC, KVSEQ, OPART, OLSE,
    sq_m, sq_h, sk_n, sk_h, sv_n, sv_h, sp_s, sp_h, sp_m, sl_s, sl_h,
    SCALE,
    T: tl.constexpr, G: tl.constexpr, M: tl.constexpr, D: tl.constexpr,
    BLOCK_N: tl.constexpr, NSPLIT: tl.constexpr,
):
    h  = tl.program_id(0)
    sp = tl.program_id(1)
    kv = tl.load(KVSEQ).to(tl.int32)
    total = kv + T

    nblk  = tl.cdiv(total, BLOCK_N)
    per   = tl.cdiv(nblk, NSPLIT)
    b0    = sp * per
    b1    = tl.minimum(b0 + per, nblk)

    m_idx = tl.arange(0, M)
    d     = tl.arange(0, D)
    offn  = tl.arange(0, BLOCK_N)
    tpos  = m_idx // G                      # query position of each packed row

    q = tl.load(Q + m_idx[:, None] * sq_m + h * sq_h + d[None, :])
    acc = tl.zeros([M, D], dtype=tl.float32)
    m_i = tl.full([M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([M], dtype=tl.float32)

    for b in range(b0, b1):
        key = b * BLOCK_N + offn
        # row t may attend keys [0, kv + t]; for keys below kv this is always true,
        # so the mask only bites on the final block.
        valid = key[None, :] <= (kv + tpos)[:, None]
        kt = tl.load(KC + h * sk_h + key[None, :] * sk_n + d[:, None],
                     mask=(key < total)[None, :], other=0.0)
        s  = tl.dot(q, kt) * SCALE
        s  = tl.where(valid, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, 1))
        # A block can be entirely masked for some rows but not others -- with T=4 and
        # kv_seq just under a block boundary, keys [kv, kv+t] land in the next block and
        # row t=0 sees nothing.  Then m_i and m_new are both -inf and exp(-inf - -inf)
        # is NaN.  Those rows have acc = l_i = 0, so any finite alpha is correct.
        alpha = tl.where(m_new == float("-inf"), 1.0, tl.exp(m_i - m_new))
        p     = tl.exp(s - m_new[:, None])
        p     = tl.where(valid, p, 0.0)
        v = tl.load(VC + h * sv_h + key[:, None] * sv_n + d[None, :],
                    mask=(key < total)[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new

    # Empty split (b0 >= b1, or every key masked): contribute nothing.
    empty = l_i == 0.0
    out   = tl.where(empty[:, None], 0.0, acc / tl.where(empty, 1.0, l_i)[:, None])
    lse   = tl.where(empty, float("-inf"), m_i + tl.log(tl.where(empty, 1.0, l_i)))
    tl.store(OPART + sp * sp_s + h * sp_h + m_idx[:, None] * sp_m + d[None, :], out)
    tl.store(OLSE  + sp * sl_s + h * sl_h + m_idx, lse)


@triton.jit
def _decode_attn_combine_kernel(
    OPART, OLSE, OUT,
    sp_s, sp_h, sp_m, sl_s, sl_h, so_t, so_h,
    G: tl.constexpr, M: tl.constexpr, D: tl.constexpr, NSPLIT: tl.constexpr,
):
    h = tl.program_id(0)
    j = tl.program_id(1)                    # packed row: j = t*G + mm
    d = tl.arange(0, D)
    s = tl.arange(0, NSPLIT)

    lse = tl.load(OLSE + s * sl_s + h * sl_h + j)
    mx  = tl.max(lse, 0)
    w   = tl.where(lse == float("-inf"), 0.0, tl.exp(lse - mx))
    den = tl.sum(w, 0)

    acc = tl.zeros([D], dtype=tl.float32)
    for i in range(NSPLIT):
        wi = tl.load(OLSE + i * sl_s + h * sl_h + j)
        wi = tl.where(wi == float("-inf"), 0.0, tl.exp(wi - mx))
        acc += wi * tl.load(OPART + i * sp_s + h * sp_h + j * sp_m + d)
    o = acc / den

    # unpack: packed row j of kv head h is query head h*G + (j % G) at position j // G
    t  = j // G
    qh = h * G + (j % G)
    tl.store(OUT + t * so_t + qh * so_h + d, o.to(OUT.dtype.element_ty))


def fused_decode_attn(q, kc, vc, kv_seq, n_kv_heads, scale, nsplit=32,
                      block_n=64, _ws={}):
    """T=4 GQA decode attention in one pass, causal tail included.

    q      : [1, T, QH, D]  bf16 -- k_new/v_new must already be in kc/vc at kv_seq
    kc, vc : [1, MAXLEN, KVH, D] bf16
    kv_seq : int32 [1] on device (cache length BEFORE the new tokens)
    Returns: [1, T, QH, D] bf16
    """
    _, T, QH, D = q.shape
    G = QH // n_kv_heads
    M = T * G
    qp = (q.view(1, T, n_kv_heads, G, D).permute(0, 1, 3, 2, 4)
           .reshape(M, n_kv_heads, D).contiguous())
    key = (nsplit, n_kv_heads, M, D, q.device)
    ws = _ws.get(key)
    if ws is None:
        ws = (torch.empty(nsplit, n_kv_heads, M, D, dtype=torch.float32, device=q.device),
              torch.empty(nsplit, n_kv_heads, M,    dtype=torch.float32, device=q.device))
        _ws[key] = ws
    part, lse = ws
    out = torch.empty_like(q)
    _decode_attn_split_kernel[(n_kv_heads, nsplit)](
        qp, kc, vc, kv_seq, part, lse,
        qp.stride(0), qp.stride(1), kc.stride(1), kc.stride(2),
        vc.stride(1), vc.stride(2),
        part.stride(0), part.stride(1), part.stride(2), lse.stride(0), lse.stride(1),
        SCALE=scale, T=T, G=G, M=M, D=D, BLOCK_N=block_n, NSPLIT=nsplit,
        num_warps=4, num_stages=2)
    _decode_attn_combine_kernel[(n_kv_heads, M)](
        part, lse, out,
        part.stride(0), part.stride(1), part.stride(2), lse.stride(0), lse.stride(1),
        out.stride(1), out.stride(2),
        G=G, M=M, D=D, NSPLIT=nsplit, num_warps=4)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# § N  spec_sample_t4 — fused speculative sampling for T=4 spec decode
# ══════════════════════════════════════════════════════════════════════════════
#
# Grid [4]: slot 0-2 handle verify positions (corrected distribution),
#           slot 3 handles the bonus token (direct Gumbel-argmax of p[3]).
#
# Each block does two passes over VOCAB:
#   Pass 1 — online logsumexp for p[slot] and q[slot] in one sweep.
#             Accept decision written immediately after (uses only scalar reads
#             of p[dk] / q[dk] fetched before the loop).
#   Pass 2 — Gumbel-argmax:
#             slot < 3: argmax of log(max(0, exp(p-lse_p) - exp(q-lse_q))) + G
#             slot = 3: argmax of p[3] + G   (lse not needed for correctness)
#           Gumbel noise G generated inline via tl.rand(seed+slot, v).
#
# Returns: accept [3] int32 (1=accept), sampled_ids [4] int32.

@triton.jit
def _spec_sample_t4_kernel(
    P_ptr,            # [4, VOCAB] float32 row-major
    Q_ptr,            # [3, VOCAB] float32 row-major
    DRAFT_IDS_ptr,    # [3] int32
    LOG_RAND_ACC_ptr, # [3] float32   log(U) for accept test
    SEED,             # int32         per-call Gumbel seed
    ACCEPT_ptr,       # [3] int32     output
    SAMPLED_ptr,      # [4] int32     output
    VOCAB: tl.constexpr,
    BLOCK: tl.constexpr,
):
    slot    = tl.program_id(0)
    is_ver  = slot < 3   # verify slot (corrected dist); slot 3 is bonus

    # Scalar reads for accept test (only used for slot < 3)
    dk   = tl.load(DRAFT_IDS_ptr + slot).to(tl.int32) if is_ver else 0
    p_dk = tl.load(P_ptr + slot * VOCAB + dk).to(tl.float32) if is_ver else 0.0
    q_dk = tl.load(Q_ptr + slot * VOCAB + dk).to(tl.float32) if is_ver else 0.0

    # ── Pass 1: online LSE for p[slot] (and q[slot] for slot < 3) ────────
    NEG_INF = float('-inf')
    m_p = tl.full([1], NEG_INF, dtype=tl.float32)
    s_p = tl.zeros([1], dtype=tl.float32)
    m_q = tl.full([1], NEG_INF, dtype=tl.float32)
    s_q = tl.zeros([1], dtype=tl.float32)
    for start in range(0, VOCAB, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < VOCAB
        p_v  = tl.load(P_ptr + slot * VOCAB + offs, mask=mask, other=NEG_INF).to(tl.float32)
        p_msk = tl.where(mask, p_v, NEG_INF)
        new_m_p = tl.maximum(m_p, tl.max(p_msk))
        s_p     = s_p * tl.exp(m_p - new_m_p) + tl.sum(tl.where(mask, tl.exp(p_v - new_m_p), 0.0))
        m_p     = new_m_p
        if is_ver:
            q_v    = tl.load(Q_ptr + slot * VOCAB + offs, mask=mask, other=NEG_INF).to(tl.float32)
            q_msk  = tl.where(mask, q_v, NEG_INF)
            new_m_q = tl.maximum(m_q, tl.max(q_msk))
            s_q     = s_q * tl.exp(m_q - new_m_q) + tl.sum(tl.where(mask, tl.exp(q_v - new_m_q), 0.0))
            m_q     = new_m_q
    # Squeeze [1] accumulators to scalars for downstream arithmetic and stores
    lse_p = tl.sum(m_p + tl.log(s_p))   # scalar
    lse_q = tl.sum(m_q + tl.log(s_q))   # scalar

    # Accept decision (slot < 3 only)
    if is_ver:
        log_ratio = (p_dk - lse_p) - (q_dk - lse_q)
        log_rand  = tl.load(LOG_RAND_ACC_ptr + slot).to(tl.float32)
        tl.store(ACCEPT_ptr + slot, (log_rand < log_ratio).to(tl.int32))

    # ── Pass 2: Gumbel-argmax over sampling distribution ──────────────────
    # Use Python-float init so best_score/best_v stay as Triton scalars
    # (avoids [1]-tensor vs scalar shape conflicts when tl.max(axis=0) returns scalars)
    best_score = NEG_INF
    best_v     = 0
    seed_k     = (SEED + slot).to(tl.uint32)
    for start in range(0, VOCAB, BLOCK):
        offs  = (start + tl.arange(0, BLOCK)).to(tl.int32)
        mask  = offs < VOCAB
        p_v   = tl.load(P_ptr + slot * VOCAB + offs, mask=mask, other=NEG_INF).to(tl.float32)
        if is_ver:
            q_v        = tl.load(Q_ptr + slot * VOCAB + offs, mask=mask, other=NEG_INF).to(tl.float32)
            diff       = tl.maximum(0.0, tl.exp(p_v - lse_p) - tl.exp(q_v - lse_q))
            score_base = tl.where(diff > 1e-30, tl.log(diff), NEG_INF)
        else:
            score_base = p_v
        gumbel = -tl.log(-tl.log(tl.rand(seed_k, offs.to(tl.uint32))))
        score  = tl.where(mask, score_base + gumbel, NEG_INF)
        chunk_max, local_idx = tl.max(score, axis=0, return_indices=True)
        global_idx = start + local_idx
        update     = chunk_max > best_score
        best_score = tl.where(update, chunk_max, best_score)
        best_v     = tl.where(update, global_idx, best_v)

    tl.store(SAMPLED_ptr + slot, best_v)


def spec_sample_t4(
    p_f: torch.Tensor,          # [4, VOCAB] float32
    q_f: torch.Tensor,          # [3, VOCAB] float32
    draft_ids: torch.Tensor,    # [3] int64
    log_rand_accept: torch.Tensor,  # [3] float32  (precomputed log(U))
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused speculative sampling for T=4 spec decode.

    One GPU→CPU sync (on the returned accept/sampled tensors).  Two VOCAB passes
    per slot (online LSE + Gumbel-argmax), all 4 slots in parallel.

    Returns:
        accept     : [3] int32 (1 = accepted)
        sampled_ids: [4] int32 (corr0, corr1, corr2, bonus)
    """
    VOCAB = p_f.shape[1]
    BLOCK = 4096
    accept      = torch.empty(3, dtype=torch.int32,  device=p_f.device)
    sampled_ids = torch.empty(4, dtype=torch.int32,  device=p_f.device)
    draft_ids32 = draft_ids.to(torch.int32)
    _spec_sample_t4_kernel[(4,)](
        p_f, q_f, draft_ids32, log_rand_accept, seed,
        accept, sampled_ids,
        VOCAB=VOCAB, BLOCK=BLOCK,
        num_warps=4,
    )
    return accept, sampled_ids


def _test_spec_sample_t4():
    torch.manual_seed(0)
    VOCAB = 150528   # Qwen3.5 vocab
    B = 1
    p_f = torch.randn(4, VOCAB, device=_DEVICE)
    q_f = torch.randn(3, VOCAB, device=_DEVICE)
    # Reference: greedy (seed 0 makes gumbel deterministic enough for a sanity check)
    draft_ids = torch.randint(0, VOCAB, (3,), device=_DEVICE)

    # Reference accept decisions
    p_lse = torch.logsumexp(p_f[:3], dim=-1)  # [3]
    q_lse = torch.logsumexp(q_f,     dim=-1)  # [3]
    idx   = torch.arange(3, device=_DEVICE)
    log_ratios = (p_f[idx, draft_ids] - p_lse) - (q_f[idx, draft_ids] - q_lse)

    # Accept test with fixed randoms
    log_rand = torch.full((3,), -0.1, device=_DEVICE)  # log(~0.905) → accept when ratio > -0.1
    ref_accept = (log_rand < log_ratios).to(torch.int32)

    accept, sampled_ids = spec_sample_t4(p_f, q_f, draft_ids, log_rand, seed=42)
    assert (accept == ref_accept).all(), f"accept mismatch: {accept} vs {ref_accept}"

    # Sampled ids should be valid token indices
    assert sampled_ids.shape == (4,)
    assert (sampled_ids >= 0).all() and (sampled_ids < VOCAB).all()

    # Statistical test: sampled bonus (slot 3) should be ~argmax(p[3]) under low-temp
    # Use very peaked logits and verify high-prob token is returned most of the time
    p_peaked = torch.full((4, VOCAB), -1e6, device=_DEVICE)
    argmax_tok = 12345
    p_peaked[:, argmax_tok] = 0.0
    q_peaked = torch.full((3, VOCAB), -1e6, device=_DEVICE)
    q_peaked[:, draft_ids] = torch.zeros(3, device=_DEVICE)  # draft is very likely under q
    log_rand_accept = torch.full((3,), 0.0, device=_DEVICE)  # always accept
    _, sids = spec_sample_t4(p_peaked, q_peaked, draft_ids, log_rand_accept, seed=1)
    assert sids[3].item() == argmax_tok, f"bonus token wrong: {sids[3].item()} != {argmax_tok}"
    print(f"  accept={accept.tolist()}  sampled_ids={sampled_ids.tolist()}")


if __name__ == "__main__":
    print("=== gemma_rms_norm ===")
    _test_gemma_rms_norm()
    print("PASS\n")

    print("=== fused_rms_norm_fp8 ===")
    _test_fused_rms_norm_fp8()
    print("PASS\n")

    print("=== fused_add_rms_norm_fp8 ===")
    _test_fused_add_rms_norm_fp8()
    print("PASS\n")

    print("=== fused_rms_norm_gated ===")
    _test_fused_rms_norm_gated()
    print("PASS\n")

    print("=== fused_silu_mul_fp8 ===")
    _test_fused_silu_mul_fp8()
    print("PASS\n")

    print("=== fused_sigmoid_mul_fp8 ===")
    _test_fused_sigmoid_mul_fp8()
    print("PASS\n")

    print("=== fused_rms_norm_gated_fp8 ===")
    _test_fused_rms_norm_gated_fp8()
    print("PASS\n")

    print("=== fused_qk_norm_rope ===")
    _test_fused_qk_norm_rope()
    print("PASS\n")

    print("=== fused_gdn_gate ===")
    _test_fused_gdn_gate()
    print("PASS\n")

    print("=== fused_rms_norm_gated_fp8_spec ===")
    _test_fused_rms_norm_gated_fp8_spec()
    print("PASS\n")

    print("=== causal_conv1d_spec ===")
    _test_causal_conv1d_spec()
    print("PASS\n")

    print("=== gdn_spec_fused ===")
    _test_gdn_spec_fused()
    print("PASS\n")

    print("=== fused_layer_norm_fp8_tensor ===")
    _test_fused_layer_norm_fp8_tensor()
    print("PASS\n")

    print("=== fp8_quant_tensor ===")
    _test_fp8_quant_tensor()
    print("PASS\n")

    print("=== vit_rope ===")
    _test_vit_rope()
    print("PASS\n")

    print("=== fp8w_bf16a_gemm ===")
    _test_fp8w_bf16a_gemm()
    print("PASS\n")

    print("=== gdn_prefill_preprocess — intermediate tensors ===")
    _test_gdn_prefill_preprocess()
    print("PASS\n")

    print("=== gdn_prefill_preprocess — oracle (full dn_prefill roundtrip) ===")
    _test_gdn_prefill_oracle()
    print("PASS\n")

    print("=== spec_sample_t4 ===")
    _test_spec_sample_t4()
    print("PASS\n")
