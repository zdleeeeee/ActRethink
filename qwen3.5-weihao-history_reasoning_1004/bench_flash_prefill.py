"""
Standalone flash_attn prefill SOL benchmark — 9B model shape.
Tests different calling conventions to isolate the vLLM vs our-engine gap.

9B config: H_Q=16, H_KV=4, HEAD_DIM=256, 8 attn layers
Prefill:   T_Q=880 new tokens attending to T_KV=23480 total context
"""
import torch
import argparse
from flash_attn import flash_attn_func
from flash_attn.flash_attn_interface import flash_attn_varlen_func

# ── 9B model config ───────────────────────────────────────────────────────────
H_Q, H_KV, D = 16, 4, 256
N_ATTN_LAYERS = 8

def get_device_info():
    props = torch.cuda.get_device_properties(0)
    name  = props.name
    sm    = f"sm_{props.major}{props.minor}"
    # rough BF16 tensor-core peak per known GPU
    peak_tflops = {
        "RTX 5090":       838.0,
        "RTX 4070":       82.6,   # laptop
        "H100":          1979.0,
        "A100":           312.0,
    }
    bw_GBs = {
        "RTX 5090":      1800.0,
        "RTX 4070":       256.0,
        "H100":          3350.0,
        "A100":          2000.0,
    }
    tf = next((v for k, v in peak_tflops.items() if k in name), None)
    bw = next((v for k, v in bw_GBs.items()    if k in name), None)
    return name, sm, tf, bw


def median_ms(fn, warmup=5, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(enable_timing=True),
               torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    for s, e in events:
        s.record(); fn(); e.record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in events)
    return times[iters // 2]


def sol_str(ms, flops, bw_bytes, peak_tf, peak_bw):
    lines = [f"{ms:.3f} ms"]
    if peak_tf:
        # peak_tf in TFLOPS = 1e12 FLOP/s; ms -> s = /1e3
        lines.append(f"FLOP-SOL {flops / (peak_tf * 1e12) / (ms / 1e3) * 100:.0f}%")
    if peak_bw:
        # peak_bw in GB/s = 1e9 B/s
        lines.append(f"BW-SOL {bw_bytes / (peak_bw * 1e9) / (ms / 1e3) * 100:.0f}%")
    return "  ".join(lines)


def bench(T_Q, T_KV, peak_tf, peak_bw, causal=True):
    B = 1
    q = torch.randn(B, T_Q,  H_Q,  D, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(B, T_KV, H_KV, D, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(B, T_KV, H_KV, D, dtype=torch.bfloat16, device="cuda")

    # FLOPs: QK + AV, each 2*T_Q*T_KV*H_Q*D ops (causal ~same for large T_KV >> T_Q)
    flops    = 2 * 2 * T_Q * T_KV * H_Q * D
    bw_bytes = (T_Q * H_Q * D + T_KV * H_KV * D * 2 + T_Q * H_Q * D) * 2  # Q+KV+O BF16

    print(f"\n{'─'*60}")
    print(f"T_Q={T_Q}  T_KV={T_KV}  causal={causal}")
    print(f"FLOPs: {flops/1e9:.1f} GFLOP   BW-bound: {bw_bytes/1e6:.0f} MB")
    print(f"{'─'*60}")

    # ── 1. Standard flash_attn_func (our engine path) ─────────────────────────
    ms = median_ms(lambda: flash_attn_func(q, k, v, causal=causal))
    print(f"flash_attn_func (contiguous KV):       {sol_str(ms, flops, bw_bytes, peak_tf, peak_bw)}")
    base_ms = ms

    # ── 2. varlen (vLLM uses this for paged attention) ────────────────────────
    # Simulate a single sequence (no actual paging — tests dispatch overhead only)
    cu_q  = torch.tensor([0, T_Q],  dtype=torch.int32, device="cuda")
    cu_kv = torch.tensor([0, T_KV], dtype=torch.int32, device="cuda")
    q_flat = q.squeeze(0)    # [T_Q,  H_Q,  D]
    k_flat = k.squeeze(0)    # [T_KV, H_KV, D]
    v_flat = v.squeeze(0)

    ms = median_ms(lambda: flash_attn_varlen_func(
        q_flat, k_flat, v_flat, cu_q, cu_kv, T_Q, T_KV, causal=causal))
    print(f"flash_attn_varlen_func (single seq):   {sol_str(ms, flops, bw_bytes, peak_tf, peak_bw)}  ({ms/base_ms:.2f}×)")

    # ── 3. varlen with window_size (sliding window — future opportunity) ──────
    for win in [4096, 8192]:
        if win < T_KV:
            ms = median_ms(lambda: flash_attn_varlen_func(
                q_flat, k_flat, v_flat, cu_q, cu_kv, T_Q, T_KV,
                causal=causal, window_size=(win, 0)))
            flops_win    = 2 * 2 * T_Q * min(win, T_KV) * H_Q * D
            bw_bytes_win = (T_Q * H_Q * D + min(win, T_KV) * H_KV * D * 2 + T_Q * H_Q * D) * 2
            print(f"flash_attn_varlen window={win}:         {sol_str(ms, flops_win, bw_bytes_win, peak_tf, peak_bw)}  ({ms/base_ms:.2f}×)")

    # ── 3b. splitkv sweep via flash_attn_with_kvcache num_splits ─────────────
    from flash_attn import flash_attn_with_kvcache
    # Preallocate kv cache in the shape flash_attn_with_kvcache expects
    # k_cache: [batch, seqlen, nheads_k, headdim] — same as k
    k_cache = k.clone()
    v_cache = v.clone()
    cache_seqlens = torch.tensor([T_KV], dtype=torch.int32, device="cuda")
    for ns in [0, 1, 2, 4, 8, 16, 32]:
        ms = median_ms(lambda: flash_attn_with_kvcache(
            q, k_cache, v_cache,
            cache_seqlens=cache_seqlens,
            causal=causal,
            num_splits=ns,
        ))
        label = "auto" if ns == 0 else f"{ns:2d}"
        print(f"flash_attn_with_kvcache num_splits={label}:  {sol_str(ms, flops, bw_bytes, peak_tf, peak_bw)}  ({ms/base_ms:.2f}×)")

    # ── 4. Paged KV simulation: scattered k/v blocks (mimic vLLM page layout) ─
    PAGE = 16  # vLLM default page size
    n_pages = (T_KV + PAGE - 1) // PAGE
    # Allocate k/v in non-contiguous page pool and gather → contiguous
    k_pool = torch.randn(n_pages * 2, PAGE, H_KV, D, dtype=torch.bfloat16, device="cuda")
    v_pool = torch.randn(n_pages * 2, PAGE, H_KV, D, dtype=torch.bfloat16, device="cuda")
    # Shuffle page order to simulate non-sequential allocation
    page_idx = torch.randperm(n_pages * 2, device="cuda")[:n_pages]
    k_paged  = k_pool[page_idx].reshape(1, n_pages * PAGE, H_KV, D)[:, :T_KV]
    v_paged  = v_pool[page_idx].reshape(1, n_pages * PAGE, H_KV, D)[:, :T_KV]

    # Run flash_attn on gathered (contiguous) paged KV — not the same as true
    # block-sparse paged attention but shows the gather cost
    def paged_gather_attn():
        k_cont = k_paged.contiguous()
        v_cont = v_paged.contiguous()
        return flash_attn_func(q, k_cont, v_cont, causal=causal)

    ms_gather = median_ms(paged_gather_attn)
    # gather alone
    ms_gather_only = median_ms(lambda: (k_paged.contiguous(), v_paged.contiguous()))
    ms_attn_only   = ms_gather - ms_gather_only
    print(f"paged KV (gather+attn):                {sol_str(ms_gather, flops, bw_bytes, peak_tf, peak_bw)}  ({ms_gather/base_ms:.2f}×)  [gather={ms_gather_only:.2f} ms]")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--t-q",  type=int, default=880)
    parser.add_argument("--t-kv", type=int, default=23480)
    args = parser.parse_args()

    name, sm, peak_tf, peak_bw = get_device_info()
    print(f"Device: {name} ({sm})")
    print(f"Peak BF16: {peak_tf} TFLOPS   BW: {peak_bw} GB/s" if peak_tf else "Peak: unknown")

    # Main 9B prefill config
    bench(args.t_q, args.t_kv, peak_tf, peak_bw, causal=True)

    # Sweep T_Q to understand scaling
    print("\n\n── T_Q sweep (T_KV=23480, causal=True) ──")
    q_flat = torch.randn(args.t_q,  H_Q,  D, dtype=torch.bfloat16, device="cuda")
    k_flat = torch.randn(args.t_kv, H_KV, D, dtype=torch.bfloat16, device="cuda")
    v_flat = torch.randn(args.t_kv, H_KV, D, dtype=torch.bfloat16, device="cuda")
    cu_kv  = torch.tensor([0, args.t_kv], dtype=torch.int32, device="cuda")

    print(f"{'T_Q':>6}  {'std (ms)':>10}  {'varlen (ms)':>12}  {'ratio':>6}")
    for tq in [55, 110, 220, 440, 880, 1760]:
        q_t   = q_flat[:tq]
        cu_q  = torch.tensor([0, tq], dtype=torch.int32, device="cuda")
        ms_std = median_ms(lambda: flash_attn_func(
            q_t.unsqueeze(0), k_flat.unsqueeze(0), v_flat.unsqueeze(0), causal=True))
        ms_var = median_ms(lambda: flash_attn_varlen_func(
            q_t, k_flat, v_flat, cu_q, cu_kv, tq, args.t_kv, causal=True))
        print(f"{tq:>6}  {ms_std:>10.3f}  {ms_var:>12.3f}  {ms_var/ms_std:>6.2f}×")


if __name__ == "__main__":
    main()
