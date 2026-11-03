#!/usr/bin/env python3
"""
Unified profiler: decode, prefill, and ViT timing + SOL + trace export.

Usage:
    python profile.py                              # all phases
    python profile.py --phase decode
    python profile.py --phase prefill
    python profile.py --phase vit [--hf-compare]
    python profile.py --phase all --trace          # also export Chrome traces to /tmp/
"""
import argparse, collections, os, re, statistics
import torch
import torch.nn.functional as F
from flash_attn import flash_attn_with_kvcache
from causal_conv1d import causal_conv1d_update
from fla.ops.gated_delta_rule import (fused_recurrent_gated_delta_rule,
                                       chunk_gated_delta_rule)

import infer
from infer import (load_weights, GraphExecutor, Req, DEVICE, MODEL_PATH, DTYPE,
                   HIDDEN, INTER, Q_HEADS, KV_HEADS, HEAD_DIM,
                   DN_DIM, DN_CONV, N_LAYERS, ATTN_LAYERS, MAX_LEN,
                   fp8_linear, fp8_quant_act, gemma_norm,
                   layer_decode, _prefill)
from kernels import (fused_add_rms_norm_fp8,
                     fused_silu_mul_fp8, fused_sigmoid_mul_fp8,
                     fused_rms_norm_gated_fp8_spec, fused_qk_norm_rope,
                     fused_gdn_gate)

DN_KEY_HEADS = getattr(infer, "DN_KEY_HEADS", infer.DN_HEADS)
DN_VAL_HEADS = getattr(infer, "DN_VAL_HEADS", infer.DN_HEADS)
vit_forward  = getattr(infer, "vit_forward", None)

T_DECODE = 4        # spec-decode batch size — must match the captured graph (setup_graph T=4)
T_FRAME  = 880      # tokens per 1280×720 frame (44×80 / merge²=4)
SEQLEN   = 23_480   # game-agent KV-cache length (25×history + current frame)

N_WARM   = 20
N_REP    = 50
N_ACTIVE = 5        # profiler capture passes

# Theoretical ceilings (spec sheet, dense / no sparsity).  Memory bandwidth is
# SKU-specific — both parts run GDDR7 at 28 Gbps but differ in bus width:
#   RTX 5090        32 GB, 512-bit -> 1792 GB/s
#   RTX 5090 D v2   24 GB, 384-bit -> 1344 GB/s
# Override via BW_THEORY env. A pure streaming read reaches ~91% of these; a
# read+write copy only ~83%, so do not calibrate against copy throughput.
BW_THEORY   = float(os.environ.get("BW_THEORY", 1792.0))   # GB/s   GDDR7 512-bit 28 Gbps
FP8_THEORY  =  838.0   # TFLOPS FP8  tensor, FP32 accumulate
BF16_THEORY =  209.5   # TFLOPS BF16 tensor, FP32 accumulate (419 TFLOPS with FP16 acc)

# ── benchmarking primitives ───────────────────────────────────────────────────

_L2    = torch.cuda.get_device_properties(0).L2_cache_size
_CACHE = torch.empty(_L2, dtype=torch.uint8, device=DEVICE)
_DA    = torch.randn(512, 512, device=DEVICE)
_DB    = torch.randn(512, 512, device=DEVICE)


def do_bench(fn, n_warm=N_WARM, n_rep=N_REP):
    """Median µs — cold L2 flush + dummy matmul for end-event stability."""
    for _ in range(n_warm): fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(n_rep)]
    ends   = [torch.cuda.Event(enable_timing=True) for _ in range(n_rep)]
    for s, e in zip(starts, ends):
        _CACHE.zero_()
        s.record(); fn(); e.record(); _DA @ _DB
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) * 1e3 for s, e in zip(starts, ends))


def do_bench_ms(fn, n_warm=N_WARM, n_rep=N_REP, flush_l2=False):
    """Median ms — dummy matmul keeps GPU busy so end-event lands after fn()."""
    for _ in range(n_warm): fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(n_rep)]
    ends   = [torch.cuda.Event(enable_timing=True) for _ in range(n_rep)]
    for s, e in zip(starts, ends):
        if flush_l2: _CACHE.zero_()
        s.record(); fn(); e.record(); _DA @ _DB
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) for s, e in zip(starts, ends))


def measure_peak_bw(n=2048 * 1024 * 1024):
    """Peak *streaming read* bandwidth — the right ceiling for weight-bound kernels.

    Uses a 2 GiB working set (L2 is 96 MiB here) and a read-only reduction.  A
    read+write copy lands ~10% lower and understates what a weight-streaming GEMM
    can reach, which makes such kernels look closer to roofline than they are.
    """
    src = torch.randn(n // 2, dtype=torch.bfloat16, device=DEVICE)
    for _ in range(10): src.sum()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(N_REP)]
    ends   = [torch.cuda.Event(enable_timing=True) for _ in range(N_REP)]
    for s, e in zip(starts, ends):
        s.record(); src.sum(); e.record()
    torch.cuda.synchronize()
    ms = statistics.median(s.elapsed_time(e) for s, e in zip(starts, ends))
    del src
    torch.cuda.empty_cache()
    return n / (ms * 1e-3) / 1e9


def _bench_gemm_tflops(fn, M, N, K):
    """Measure GEMM TFLOPS with L2 flush (cold weights each iteration)."""
    for _ in range(10): fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(N_REP)]
    ends   = [torch.cuda.Event(enable_timing=True) for _ in range(N_REP)]
    for s, e in zip(starts, ends):
        _CACHE.zero_()
        s.record(); fn(); e.record()
    torch.cuda.synchronize()
    ms = statistics.median(s.elapsed_time(e) for s, e in zip(starts, ends))
    return 2 * M * N * K / (ms * 1e-3) / 1e12


def measure_peak_fp8_tflops():
    M = N = K = 8192
    a  = torch.randn(M, K, device=DEVICE).to(torch.float8_e4m3fn)
    b  = torch.randn(N, K, device=DEVICE).to(torch.float8_e4m3fn)
    sa = torch.ones(1, dtype=torch.float32, device=DEVICE)
    sb = torch.ones(1, dtype=torch.float32, device=DEVICE)
    return _bench_gemm_tflops(
        lambda: torch._scaled_mm(a, b.T, scale_a=sa, scale_b=sb, out_dtype=DTYPE),
        M, N, K)


def measure_peak_bf16_tflops():
    M = N = K = 8192
    a = torch.randn(M, K, dtype=torch.bfloat16, device=DEVICE)
    b = torch.randn(K, N, dtype=torch.bfloat16, device=DEVICE)
    return _bench_gemm_tflops(lambda: torch.mm(a, b), M, N, K)


def _depths(seqlen):
    """Cache depths to sweep for a run targeting `seqlen`."""
    return sorted({0, 4096, seqlen // 8, seqlen // 4, seqlen // 2, seqlen})


# ── SOL helpers (use theoretical ceilings) ───────────────────────────────────

def sol_bw_us(n_bytes):
    return n_bytes / BW_THEORY / 1e3

def sol_cmp_us(flops, tflops=FP8_THEORY):
    return flops / (tflops * 1e12) * 1e6

def sol_matmul_bw(N_out, N_in, t):
    """BW-bound SOL for weight-stationary FP8 matmul (small-M, decode)."""
    return sol_bw_us(N_out * N_in + t * (N_in + N_out) * 2)

def sol_matmul(M, N_out, N_in, fp8=True):
    """max(BW, compute) SOL for FP8 matmul."""
    tflops = FP8_THEORY if fp8 else BF16_THEORY
    return max(sol_bw_us(N_out * N_in + M * (N_in + N_out) * 2),
               sol_cmp_us(2 * M * N_out * N_in, tflops))

def sol_flash(q_len, kv_len):
    bw_bytes = (2 * KV_HEADS * (kv_len + q_len) * HEAD_DIM * 2
              + (Q_HEADS + KV_HEADS) * q_len * HEAD_DIM * 2
              + Q_HEADS * q_len * HEAD_DIM * 2)
    eff_kv = kv_len + q_len / 2
    flops  = 4 * Q_HEADS * q_len * eff_kv * HEAD_DIM
    return max(sol_bw_us(bw_bytes), sol_cmp_us(flops, BF16_THEORY))

def sol_recurrent(dn_heads, dn_dim, n_calls):
    return sol_bw_us(2 * n_calls * dn_heads * dn_dim * dn_dim * 4)


# ── trace helpers ─────────────────────────────────────────────────────────────

_CATEGORIES = [
    ("flash_attn",  re.compile(r"flash|fmha|fwd_kernel")),
    ("gemm_fp8",    re.compile(r"fp8|e4m3|scaled_mm|cutlass.*gemm|gemm.*fp8")),
    ("gemm_bf16",   re.compile(r"gemm|cublas|volta_.*_gemm|ampere_.*gemm|hopper.*gemm")),
    ("recurrent",   re.compile(r"gated_delta|fused_recurrent|chunk_gated")),
    ("triton",      re.compile(r"triton_|jit_")),
    ("elementwise", re.compile(r"vectorized_elementwise|_kernel.*elementwise")),
    ("copy_memset", re.compile(r"memcpy|memset|copy_kernel|at::native::copy")),
]

def _classify(name):
    n = name.lower()
    for cat, pat in _CATEGORIES:
        if pat.search(n): return cat
    return "other"


def run_trace(fn, n_warm, n_active, output, label):
    """Profile fn, export Chrome trace, print kernel-category breakdown."""
    for _ in range(n_warm): fn()
    torch.cuda.synchronize()
    with torch.autograd.profiler.profile(use_cuda=True, use_kineto=True) as prof:
        for _ in range(n_active):
            fn()
            torch.cuda.synchronize()
    if output:
        prof.export_chrome_trace(output)
        print(f"  trace → {output}")
    events   = prof.key_averages()
    total_us = sum(ev.self_device_time_total for ev in events if ev.self_device_time_total > 0)
    by_cat   = collections.defaultdict(float)
    for ev in events:
        if ev.self_device_time_total > 0:
            by_cat[_classify(ev.key)] += ev.self_device_time_total
    print(f"\n  {label}  GPU kernel sum: {total_us/n_active/1e3:.2f} ms  (n={n_active})")
    for cat, us in sorted(by_cat.items(), key=lambda x: -x[1]):
        print(f"    {cat:<14}  {us/n_active/1e3:>7.2f} ms  {us/total_us*100:>5.1f}%")


# ── table helper ──────────────────────────────────────────────────────────────

def print_op_table(rows):
    HDR = f"  {'Operation':<44} {'N':>3}  {'µs/call':>8}  {'total µs':>10}  {'SOL µs':>8}  {'Util':>5}"
    SEP = "  " + "─" * (len(HDR) - 2)
    print("\n" + HDR + "\n" + SEP)
    for label, cnt, t_call, t_tot, sol_s, util in rows:
        print(f"  {label:<44} {cnt:>3}  {t_call:>8.1f}  {t_tot:>10.1f}  {sol_s:>8}  {util:>5}")
    print(SEP)
    print(f"  {'TOTAL (kernel sum)':<44}       {sum(r[3] for r in rows):>10.1f}")


# ═════════════════════════════════════════════════════════════════════════════
# DECODE phase
# ═════════════════════════════════════════════════════════════════════════════

@torch.inference_mode()
def _profile_fn(fn, n_warm=N_WARM):
    """Run fn once under torch.profiler; return sorted (name, count, total_us) rows."""
    from torch.profiler import profile, ProfilerActivity
    for _ in range(n_warm): fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
    torch.cuda.synchronize()
    evts = [(e.key, e.count, e.device_time_total)
            for e in prof.key_averages() if e.device_time_total > 0]
    evts.sort(key=lambda x: x[2], reverse=True)
    return evts


def _print_kernel_table(evts, wall_us):
    W = 68
    print(f"  {'Kernel':<{W-28}}  {'N':>4}  {'µs/call':>8}  {'total µs':>9}  {'%':>5}")
    print(f"  {'─'*W}")
    shown_us = 0
    for name, count, total_us in evts:
        shown_us += total_us
        short = name if len(name) <= W - 28 else name[:W-31] + "..."
        print(f"  {short:<{W-28}}  {count:>4}  {total_us/count:>8.1f}  {total_us:>9.1f}  "
              f"{total_us/wall_us*100:>4.1f}%")
    print(f"  {'─'*W}")
    print(f"  {'kernel sum':>{W-28}}        {'':>8}  {shown_us:>9.1f}  "
          f"{shown_us/wall_us*100:>4.1f}%")
    print(f"  {'wall clock (graph replay)':>{W-28}}        {'':>8}  {wall_us:>9.1f}  100.0%")


def phase_decode(w, ex, args):
    T = T_DECODE
    print(f"\n{'═'*72}")
    print(f"  DECODE  T={T}  seqlen={args.seqlen}")
    print(f"{'═'*72}")

    N_A  = len(ATTN_LAYERS)
    lwa  = next(w.layers[i] for i in ATTN_LAYERS)

    # ── flash_attn T=2 vs 2×T=1 sweep ────────────────────────────────────────
    q_fa  = torch.zeros(1, T, Q_HEADS,  HEAD_DIM, dtype=DTYPE, device=DEVICE)
    k_fa  = torch.zeros(1, T, KV_HEADS, HEAD_DIM, dtype=DTYPE, device=DEVICE)
    v_fa  = torch.zeros_like(k_fa)

    print(f"\n  flash_attn T=2 vs 2×T=1  (Q={Q_HEADS}, KV={KV_HEADS}, HEAD={HEAD_DIM})")
    print(f"  {'seqlen':>8}  {'T=2 µs':>8}  {'2×T=1 µs':>10}  {'speedup':>8}  {'SOL µs':>8}")
    for sl in [512, 1920, 4096, 8192, 32768]:
        kc_sl = torch.zeros(1, sl, KV_HEADS, HEAD_DIM, dtype=DTYPE, device=DEVICE)
        vc_sl = torch.zeros_like(kc_sl)
        sq_   = torch.tensor([sl], dtype=torch.int32, device=DEVICE)
        t2    = do_bench(lambda: flash_attn_with_kvcache(
                    q_fa, kc_sl, vc_sl, k=k_fa, v=v_fa, cache_seqlens=sq_, causal=True))
        t1x2  = do_bench(lambda: (
                    flash_attn_with_kvcache(q_fa[:, 0:1], kc_sl, vc_sl,
                        k=k_fa[:, 0:1], v=v_fa[:, 0:1], cache_seqlens=sq_, causal=True),
                    flash_attn_with_kvcache(q_fa[:, 1:2], kc_sl, vc_sl,
                        k=k_fa[:, 1:2], v=v_fa[:, 1:2], cache_seqlens=sq_, causal=True)))
        s_fa = sol_flash(T, sl)
        print(f"  {sl:>8}  {t2:>8.1f}  {t1x2:>10.1f}  {t2/t1x2:>8.2f}x  {s_fa:>8.1f}")

    # ── CUDA graph wall-clock timing ──────────────────────────────────────────
    # The graphs read kv_seq/mtp_seq as device tensors, so the cache depth has to be
    # set here or every replay below measures an empty cache and the attention share
    # of the breakdown reads as ~0.
    # mtp_seq is step-granular, not token-granular: ~26 entries per turn against ~913
    # KV tokens, so it tracks kv_seq/35 (matches the p99 of 3695 at kv~123k in a real
    # sawtooth run).  Setting it equal to kv_seq would overstate MTP attention 35x.
    kv_set  = min(args.seqlen, ex.max_len - T)
    mtp_set = min(args.seqlen // 35, ex.mtp_max_len - 1)
    ex.kv_seq.fill_(kv_set)
    ex.mtp_seq.fill_(mtp_set)
    print(f"\n  CUDA graph replay (N={N_REP}, no L2 flush, kv_seq={kv_set} mtp_seq={mtp_set})")
    g1_ms  = do_bench_ms(lambda: ex.graph.replay(),      flush_l2=False)
    g2_ms  = do_bench_ms(lambda: ex.mtp_graph.replay(),  flush_l2=False)
    def _g1_g2(): ex.graph.replay(); ex.mtp_graph.replay()
    g12_ms = do_bench_ms(_g1_g2, flush_l2=False)
    print(f"  g1 replay:       {g1_ms:.3f} ms")
    print(f"  g2 (mtp) replay: {g2_ms:.3f} ms")
    print(f"  g1+g2 combined:  {g12_ms:.3f} ms")

    # ── per-kernel breakdown (profiler on graph replay) ───────────────────────
    print(f"\n  Per-kernel breakdown — g1 (torch.profiler on graph replay)")
    g1_evts = _profile_fn(ex.graph.replay)
    _print_kernel_table(g1_evts, g1_ms * 1e3)

    print(f"\n  Per-kernel breakdown — g2 / mtp (torch.profiler on graph replay)")
    g2_evts = _profile_fn(ex.mtp_graph.replay)
    _print_kernel_table(g2_evts, g2_ms * 1e3)

    # ── trace ─────────────────────────────────────────────────────────────────
    if args.trace:
        def eager_g1():
            x = F.embedding(ex.tok, ex.w.embed)
            down = None
            for i, lw in enumerate(ex.w.layers):
                x, down = layer_decode(x, down, lw, ex, i, ex.cos, ex.sin)
            x.add_(down)
            fp8_linear(*fp8_quant_act(gemma_norm(x, ex.w.norm)), ex.w.lm_fp8, ex.w.lm_s)
        run_trace(eager_g1, args.n_warmup, args.n_active,
                  "/tmp/decode_trace.json", "decode g1 (eager)")


# ═════════════════════════════════════════════════════════════════════════════
# PREFILL phase
# ═════════════════════════════════════════════════════════════════════════════

@torch.inference_mode()
def phase_prefill(w, ex, args):
    T   = T_FRAME
    N_A = len(ATTN_LAYERS)

    print(f"\n{'═'*72}")
    print(f"  PREFILL  T={T}")
    print(f"{'═'*72}")

    ids = torch.zeros(1, T, dtype=torch.long, device=DEVICE)

    def _set_kv(kv_len):
        ex.kv_seq.fill_(kv_len)
        if hasattr(ex, 'mtp_seq'):
            ex.mtp_seq.fill_(kv_len)

    # ── flash_attn kv_len sweep ───────────────────────────────────────────────
    q_fa = torch.zeros(1, T, Q_HEADS,  HEAD_DIM, dtype=DTYPE, device=DEVICE)
    k_fa = torch.zeros(1, T, KV_HEADS, HEAD_DIM, dtype=DTYPE, device=DEVICE)
    v_fa = torch.zeros_like(k_fa)
    # Depths span the requested cache size so the sweep covers the range the eval
    # actually walks, rather than a fixed ladder that stops short of --seqlen.
    kv_vals = [kv for kv in _depths(args.seqlen) if kv + T <= MAX_LEN]
    print(f"\n  flash_attn  q_len={T}  (Q={Q_HEADS}, KV={KV_HEADS}, HEAD={HEAD_DIM})")
    print(f"  {'kv_len':>8}  {'µs':>8}  {'BW SOL':>8}  {'cmp SOL':>9}  {'BW%':>5}  {'cmp%':>6}")
    for kv in kv_vals:
        kc = torch.zeros(1, kv + T, KV_HEADS, HEAD_DIM, dtype=DTYPE, device=DEVICE)
        vc = torch.zeros_like(kc)
        sq = torch.tensor([kv], dtype=torch.int32, device=DEVICE)
        t  = do_bench(lambda: flash_attn_with_kvcache(
                q_fa, kc, vc, k=k_fa, v=v_fa, cache_seqlens=sq, causal=True))
        bw_bytes = (2 * KV_HEADS * (kv + T) * HEAD_DIM * 2
                  + Q_HEADS * T * HEAD_DIM * 2 * 2)
        s_bw  = sol_bw_us(bw_bytes)
        s_cmp = sol_cmp_us(4 * Q_HEADS * T * (kv + T / 2) * HEAD_DIM, BF16_THEORY)
        print(f"  {kv:>8}  {t:>8.1f}  {s_bw:>8.1f}  {s_cmp:>9.1f}  {s_bw/t*100:>5.0f}%  {s_cmp/t*100:>6.0f}%")

    # ── end-to-end wall-clock (CUDA events) ───────────────────────────────────
    print(f"\n  End-to-end prefill  T={T}  (CUDA events, median of {N_REP})")
    print(f"  {'kv_before':>10}  {'wall ms':>9}")
    for kv_before in [kv for kv in _depths(args.seqlen) if kv + T <= MAX_LEN]:
        def do_prefill():
            ex.reset(); req = Req(); req.pos = kv_before
            _set_kv(kv_before); _prefill(ids, ex, req)
        wall_ms = do_bench_ms(do_prefill, n_warm=N_WARM, n_rep=N_REP, flush_l2=False)
        print(f"  {kv_before:>10}  {wall_ms:>9.1f}")

    # ── per-kernel breakdown (profiler on one prefill pass) ──────────────────
    for kv_prof in [0, args.seqlen]:
        if kv_prof + T > MAX_LEN:
            continue
        req_p = Req()
        def _prefill_reset(kv=kv_prof):
            req_p.pos = kv; ex.reset(); _set_kv(kv); _prefill(ids, ex, req_p)
        print(f"\n  Per-kernel breakdown — prefill T={T}  kv_before={kv_prof}  (torch.profiler)")
        wall_p_ms = do_bench_ms(_prefill_reset, n_warm=2, n_rep=N_REP, flush_l2=False)
        ex.reset(); req_p.pos = kv_prof; _set_kv(kv_prof)
        evts = _profile_fn(_prefill_reset, n_warm=2)
        _print_kernel_table(evts, wall_p_ms * 1e3)

    # ── trace ─────────────────────────────────────────────────────────────────
    if args.trace:
        ex.reset(); req0 = Req(); _set_kv(0)
        run_trace(lambda: (_prefill(ids, ex, Req()), ex.reset(), _set_kv(0)),
                  args.n_warmup, args.n_active,
                  "/tmp/prefill_trace.json", f"LLM prefill T={T}")


# ═════════════════════════════════════════════════════════════════════════════
# VIT phase
# ═════════════════════════════════════════════════════════════════════════════

@torch.inference_mode()
def phase_vit(w, args):
    print(f"\n{'═'*72}")
    print(f"  ViT  1280×720 → {T_FRAME} tokens")
    print(f"{'═'*72}")

    if vit_forward is None or not hasattr(w, 'vit') or w.vit is None:
        print("  (ViT not available — 0.8B / no vision encoder)")
        return 0.0

    from infer import fp8_linear_tensor
    from kernels import fp8_quant_tensor, fused_layer_norm_fp8_tensor

    vit_w   = w.vit
    PH, PW  = 44, 80
    N_pat   = PH * PW
    N_mer   = (PH // vit_w.merge) * (PW // vit_w.merge)
    in_dim  = vit_w.patch_w.shape[1]   # 3*T_patch*P*P (flattened at load time)

    pv  = torch.zeros(N_pat, in_dim, dtype=DTYPE, device=DEVICE)
    thw = torch.tensor([[1, PH, PW]], dtype=torch.int32, device=DEVICE)

    t_ms = do_bench_ms(lambda: vit_forward(pv, thw, vit_w), flush_l2=False)

    depth    = len(vit_w.blocks)
    H        = vit_w.hidden
    heads    = vit_w.heads
    hdim     = H // heads
    inter    = vit_w.blocks[0].fc1_fp8.shape[0]
    M        = vit_w.merge
    mfc1_out = vit_w.mfc1_fp8.shape[0]
    mfc2_out = vit_w.mfc2_fp8.shape[0]
    mfc1_in  = M * M * H

    flops_block  = 2 * N_pat * H * (3 * H + H + 2 * inter) + 4 * N_pat * N_pat * heads * hdim
    flops_merger = 2 * N_mer * (mfc1_in * mfc1_out + mfc1_out * mfc2_out)
    flops_total  = flops_block * depth + flops_merger
    sol_fp8_ms   = flops_total / (FP8_THEORY  * 1e12) * 1e3
    achieved     = flops_total / (t_ms * 1e-3) / 1e12

    print(f"  hidden={H}  heads={heads}  inter={inter}  depth={depth}  merge={M}")
    print(f"  FLOPs:    {flops_total/1e12:.2f} T  "
          f"(blocks {flops_block*depth/1e12:.2f}T + merger {flops_merger/1e9:.0f}G)")
    print(f"  Wall:     {t_ms:.2f} ms   SOL(FP8): {sol_fp8_ms:.2f} ms   "
          f"MFU: {sol_fp8_ms/t_ms*100:.0f}%   achieved: {achieved:.2f} TFLOPS")

    # ── per-kernel breakdown (profiler on one vit_forward pass) ──────────────
    print(f"\n  Per-kernel breakdown  (torch.profiler on vit_forward)")
    evts = _profile_fn(lambda: vit_forward(pv, thw, vit_w))
    _print_kernel_table(evts, t_ms * 1e3)

    if args.hf_compare:
        print("\n  Loading HF model for BF16 baseline comparison …")
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
        hf     = Qwen3_5ForConditionalGeneration.from_pretrained(
                     MODEL_PATH, torch_dtype=torch.bfloat16, device_map=DEVICE).eval()
        pv_bf  = pv.to(torch.bfloat16)
        t_hf   = do_bench_ms(lambda: hf.model.visual(pv_bf, thw), flush_l2=False)
        ach_hf = flops_total / (t_hf * 1e-3) / 1e12
        print(f"  HF BF16:   {t_hf:.2f} ms   SOL(BF16): {sol_bf16_ms:.2f} ms   "
              f"MFU: {sol_bf16_ms/t_hf*100:.0f}%")
        print(f"  Speedup (custom FP8 vs HF BF16): {t_hf/t_ms:.2f}×")

    if args.trace:
        run_trace(lambda: vit_forward(pv, thw, vit_w),
                  args.n_warmup, args.n_active,
                  "/tmp/vit_trace.json", "ViT 1280×720")

    return t_ms


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase",      choices=["decode", "prefill", "vit", "all"],
                   default="all")
    p.add_argument("--seqlen",     type=int, default=SEQLEN,
                   help=f"KV-cache seqlen for decode benchmarks (default {SEQLEN})")
    p.add_argument("--n-warmup",   type=int, default=N_WARM,
                   help=f"warmup iterations (default {N_WARM})")
    p.add_argument("--n-rep",      type=int, default=N_REP,
                   help=f"timing repetitions (default {N_REP})")
    p.add_argument("--n-active",   type=int, default=N_ACTIVE,
                   help=f"profiler capture passes (default {N_ACTIVE})")
    p.add_argument("--trace",      action="store_true",
                   help="export Chrome traces to /tmp/<phase>_trace.json")
    p.add_argument("--hf-compare", action="store_true",
                   help="(vit) compare vs HF BF16 baseline")
    return p.parse_args()


@torch.inference_mode()
def main():
    args = parse_args()
    global N_WARM, N_REP, N_ACTIVE
    N_WARM, N_REP, N_ACTIVE = args.n_warmup, args.n_rep, args.n_active

    print("Loading model …")
    w  = load_weights(MODEL_PATH)
    ex = GraphExecutor(w)
    ex.setup_graph()

    # SOL uses theoretical ceilings; print measured as footnote
    bw_meas   = measure_peak_bw()
    fp8_meas  = measure_peak_fp8_tflops()
    bf16_meas = measure_peak_bf16_tflops()
    print(f"  Theoretical ceilings (RTX 5090 spec):  "
          f"BW {BW_THEORY:.0f} GB/s  FP8 {FP8_THEORY:.0f} TFLOPS  BF16 {BF16_THEORY:.0f} TFLOPS")
    print(f"  Measured (this run, cold L2):           "
          f"BW {bw_meas:.0f} GB/s  FP8 {fp8_meas:.0f} TFLOPS  BF16 {bf16_meas:.0f} TFLOPS  "
          f"({bw_meas/BW_THEORY*100:.0f}% / {fp8_meas/FP8_THEORY*100:.0f}% / {bf16_meas/BF16_THEORY*100:.0f}% of spec)")

    phases = ["vit", "decode", "prefill"] if args.phase == "all" else [args.phase]

    t_vit_ms = 0.0
    if "vit"     in phases: t_vit_ms = phase_vit(w, args)
    if "decode"  in phases: phase_decode(w, ex, args)
    if "prefill" in phases: phase_prefill(w, ex, args)

    if args.phase == "all" and t_vit_ms > 0:
        print(f"\n  Summary: ViT {t_vit_ms:.1f} ms  +  LLM prefill: see table above")


if __name__ == "__main__":
    main()
