#!/usr/bin/env python3
"""Speed-of-light harness: measures this GPU's ceilings, then every phase of a
turn against them.  Everything in the "Current state" section of progress.md
comes from this file — re-run it instead of trusting the numbers written there.

    MODEL_PATH=/path/to/ckpt python3 bench_sol.py ceilings
    MODEL_PATH=... python3 bench_sol.py decode-gemm      # M=4, L2-cold
    MODEL_PATH=... python3 bench_sol.py decode-kernels   # GDN recurrent + conv
    MODEL_PATH=... python3 bench_sol.py attn             # prefill + decode attention
    MODEL_PATH=... python3 bench_sol.py prefill-gemm     # M=892, row vs tensor scales
    MODEL_PATH=... MAX_LEN=131072 TRAIN_LEN=131072 \
        python3 bench_sol.py phases                      # loads weights (~15 GB)

Two methodology points that materially change the answers:

  * L2 on a 5090 is 101 MB, which is larger than most single weight tensors here.
    Timing one tensor in a loop leaves it resident and reports up to 2.7 TB/s —
    above the physical limit.  Every GEMM below cycles over a pool of distinct
    weights totalling >4x L2, matching the real step where each weight is read
    once.  Without this, decode GEMMs measure 117% of SOL instead of 81%.

  * Weight-bandwidth SOL, not FLOPs, is the right bound for decode: at T=4 the
    GEMMs are GEMVs.  Prefill at T=892 is the opposite — bound by FP8 compute.

  * A single timing of one of these kernels carries ±25% run-to-run noise, so
    every number is a median over `reps` passes.  Quote a range, not a digit:
    reading single-shot noise as signal is how this file briefly claimed the
    Triton autotuner was unstable.  It is not — its picks are identical across
    processes and match the L2-cold optimum.
"""
import argparse, json, os, statistics as st, sys
import torch

MODEL_PATH = os.environ.get("MODEL_PATH", "/mnt/e/gi_llava_bc700_mix_5epoch/step-400/")
F8, BF, DEV = torch.float8_e4m3fn, torch.bfloat16, "cuda"


def geometry():
    cfg = json.load(open(os.path.join(MODEL_PATH, "config.json")))
    t = cfg.get("text_config", cfg)
    g = dict(
        H=t["hidden_size"], I=t["intermediate_size"], NL=t["num_hidden_layers"],
        QH=t["num_attention_heads"], KVH=t["num_key_value_heads"],
        D=t["head_dim"], V=t["vocab_size"],
        DKH=t["linear_num_key_heads"], DVH=t["linear_num_value_heads"],
        DKD=t["linear_key_head_dim"], DVD=t["linear_value_head_dim"],
    )
    g["NATT"] = sum(1 for x in t["layer_types"] if x == "full_attention")
    g["NGDN"] = g["NL"] - g["NATT"]
    g["CONV_DIM"] = 2 * g["DKH"] * g["DKD"] + g["DVH"] * g["DVD"]
    return g


def timeit(fn, warm=10, it=50, reps=3, agg="median"):
    """ms per call over `reps` independent timings, CUDA events.

    These kernels run 20-900 us and are bandwidth-bound, so a single timing
    carries +-25% run-to-run noise -- enough to invent a 2x "config instability"
    that is not there.  Median of several passes, and quote a range, not a digit.

    agg="min" for the ceiling measurements: interference can only ever make a
    ceiling look slower, so the fastest pass is the best estimate of it.  Using
    a median there let the BW denominator wander 1137-1257 GB/s and pushed
    lm_head to a nonsensical 108% of SOL.
    """
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(it):
            fn()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b) / it)
    return min(out) if agg == "min" else st.median(out)


def measure_bw():
    """Achieved read bandwidth on a buffer far larger than L2."""
    buf = torch.randn(1 << 29, device=DEV, dtype=BF)          # 1.07 GB
    ms = timeit(lambda: buf.sum(), 3, 10, reps=5, agg="min")
    bw = buf.numel() * 2 / ms / 1e6
    del buf
    torch.cuda.empty_cache()
    return bw


def gemm_peak(dtype):
    if dtype == "fp8":
        a = torch.randn(8192, 8192, device=DEV).to(F8)
        b = torch.randn(8192, 8192, device=DEV).to(F8).t().contiguous().t()
        s = torch.tensor(1.0, device=DEV)
        fn = lambda: torch._scaled_mm(a, b, scale_a=s, scale_b=s, out_dtype=BF)
    else:
        a = torch.randn(8192, 8192, device=DEV, dtype=BF)
        b = torch.randn(8192, 8192, device=DEV, dtype=BF)
        fn = lambda: a @ b
    ms = timeit(fn, 5, 20, reps=5, agg="min")
    del a, b
    torch.cuda.empty_cache()
    return 2 * 8192 ** 3 / ms / 1e9


_POOL_BUDGET = 2.5e9        # VRAM we are willing to spend on one shape's pool

def _pool(n, k, l2):
    """Distinct weight copies totalling >4x L2, so no call reuses the last one's
    residency.

    Sized purely by L2, NOT by the layer count.  An earlier version capped this
    at the number of calls per step, which gave low-count shapes like attn o
    (8 calls x 16.8 MB = 1.3x L2) a pool small enough to stay partly resident.
    Those shapes then swung 19.9-74.0 us between runs, which read like an
    unstable autotuner and is not -- the autotuner's picks are deterministic
    across processes and match the L2-cold optimum.
    """
    want = -(-4 * l2 // (n * k))                       # ceil
    return max(2, min(int(want), max(2, int(_POOL_BUDGET // (n * k)))))


def decode_shapes(g):
    """(name, N, K, calls per decode step).

    decode_step_spec4 replays mtp_graph THREE times (infer.py:1114, 1122, 1188)
    and graph once (:1133), and _mtp_body ends in a full-vocab lm_head (:725).
    So lm_head runs 4x per step and every other MTP shape 3x.  The four passes
    are a serial chain -- mtp#1 -> d1 -> mtp#2 -> d2 -> g1 -> hidden -> mtp#3 --
    so none of them is redundant work.
    """
    return [
        ("attn qkv",   g["QH"] * 2 * g["D"] + 2 * g["KVH"] * g["D"], g["H"], g["NATT"]),
        ("attn o",     g["H"], g["QH"] * g["D"],                             g["NATT"]),
        ("gdn in",     2 * g["DKH"] * g["DKD"] + 2 * g["DVH"] * g["DVD"] + 2 * g["DVH"],
                       g["H"],                                               g["NGDN"]),
        ("gdn out",    g["H"], g["DVH"] * g["DVD"],                          g["NGDN"]),
        ("ffn gateup", 2 * g["I"], g["H"],                                   g["NL"]),
        ("ffn down",   g["H"], g["I"],                                       g["NL"]),
        ("lm_head",    g["V"], g["H"],                                       4),
        ("mtp fc",     g["H"], 2 * g["H"],                                   3),
        ("mtp qkv",    g["QH"] * 2 * g["D"] + 2 * g["KVH"] * g["D"], g["H"], 3),
        ("mtp o",      g["H"], g["QH"] * g["D"],                             3),
        ("mtp gateup", 2 * g["I"], g["H"],                                   3),
        ("mtp down",   g["H"], g["I"],                                       3),
    ]


def cmd_ceilings(g):
    p = torch.cuda.get_device_properties(0)
    print(f"GPU {p.name}   L2 {p.L2_cache_size/1e6:.0f} MB   VRAM {p.total_memory/1e9:.1f} GB")
    print(f"stream read (1.07 GB): {measure_bw():.0f} GB/s")
    print(f"GEMM 8192^3 bf16:      {gemm_peak('bf16'):.0f} TFLOPS")
    print(f"GEMM 8192^3 fp8:       {gemm_peak('fp8'):.0f} TFLOPS")


def cmd_decode_gemm(g):
    """Decode GEMMs at M=4 through the kernel infer.py actually calls."""
    from kernels import fp8w_bf16a_gemm
    bw = measure_bw()
    l2 = torch.cuda.get_device_properties(0).L2_cache_size
    M = 4
    print(f"M={M}, bf16 act x fp8 weight (kernels.fp8w_bf16a_gemm), BW {bw:.0f} GB/s\n")
    print(f"{'gemm':>11} {'[N,K]':>15} {'cnt':>4} {'us/call':>8} {'tot us':>8} "
          f"{'SOL us':>7} {'MBU':>6} {'MB':>7}")
    tot_us = tot_sol = tot_mb = 0.0
    for nm, n, k, cnt in decode_shapes(g):
        pool = _pool(n, k, l2)
        x = torch.randn(1, M, k, device=DEV, dtype=BF)
        ws = torch.ones(1, n, device=DEV, dtype=torch.float32)
        W = [torch.randn(n, k, device=DEV, dtype=BF).to(F8) for _ in range(pool)]
        i = [0]

        def call():
            w = W[i[0] % pool]
            i[0] += 1
            return fp8w_bf16a_gemm(x, w, ws)

        us = timeit(call, pool, max(20, pool * 3), reps=5) * 1e3
        mb = n * k / 1e6
        sol = mb / bw * 1e3
        tot_us += us * cnt
        tot_sol += sol * cnt
        tot_mb += mb * cnt
        print(f"{nm:>11} {f'[{n},{k}]':>15} {cnt:>4} {us:>8.1f} {us*cnt:>8.0f} "
              f"{sol*cnt:>7.0f} {sol/us*100:>5.0f}% {mb*cnt:>7.0f}")
        del W, x, ws
        torch.cuda.empty_cache()
    print(f"{'TOTAL':>11} {'':>15} {'':>4} {'':>8} {tot_us:>8.0f} {tot_sol:>7.0f} "
          f"{tot_sol/tot_us*100:>5.0f}% {tot_mb:>7.0f}")
    print(f"\n-> {tot_us/1e3:.2f} ms/step of GEMM, SOL {tot_sol/1e3:.2f} ms, "
          f"{tot_mb/1e3:.2f} GB of weights per step")


def cmd_decode_kernels(g):
    """The non-GEMM GDN kernels: 2 calls each per GDN layer on a T=4 step."""
    from kernels import gdn_spec_fused, causal_conv1d_spec
    bw = measure_bw()
    n = 2 * g["NGDN"]
    HV, DK, DV, HK = g["DVH"], g["DKD"], g["DVD"], g["DKH"]

    A = torch.randn(HV, device=DEV, dtype=BF)
    dt = torch.randn(HV, device=DEV, dtype=BF)
    a_ = torch.randn(1, 2, HV, device=DEV, dtype=BF)
    b_ = torch.randn(1, 2, HV, device=DEV, dtype=BF)
    q = torch.randn(1, 2, HK, DK, device=DEV, dtype=BF)
    k = torch.randn(1, 2, HK, DK, device=DEV, dtype=BF)
    v = torch.randn(1, 2, HV, DV, device=DEV, dtype=BF)
    h0 = torch.randn(1, HV, DK, DV, device=DEV, dtype=torch.float32)
    us = timeit(lambda: gdn_spec_fused(A, a_, b_, dt, q, k, v, h0, scale=DV ** -0.5),
                10, 100) * 1e3
    state_mb = h0.numel() * 4 / 1e6
    sol = state_mb * 3 / bw * 1e3          # read h0, write two states
    print(f"gdn_spec_fused  {us:>7.1f} us x {n:>3} = {us*n:>7.0f} us   "
          f"SOL {sol*n:>6.0f} us   MBU {sol/us*100:>3.0f}%   ({state_mb:.1f} MB state)")

    CD = g["CONV_DIM"]
    x = torch.randn(1, 2, CD, device=DEV, dtype=BF)
    stt = torch.zeros(1, 3, CD, device=DEV, dtype=BF).transpose(1, 2)
    mid = torch.zeros(1, 3, CD, device=DEV, dtype=BF).transpose(1, 2)
    cw = torch.randn(CD, 4, device=DEV, dtype=BF)
    us_c = timeit(lambda: causal_conv1d_spec(x, stt, mid, cw), 10, 100) * 1e3
    sol_c = CD * (3 * 2 * 2 + 4 * 2 + 2 * 2 * 2) / 1e6 / bw * 1e3
    print(f"causal_conv1d   {us_c:>7.1f} us x {n:>3} = {us_c*n:>7.0f} us   "
          f"SOL {sol_c*n:>6.0f} us   MBU {sol_c/us_c*100:>3.0f}%")
    print(f"\n-> GDN non-GEMM {(us+us_c)*n/1e3:.2f} ms/step "
          f"(SOL {(sol+sol_c)*n/1e3:.2f} ms)")


def cmd_attn(g):
    """Prefill attention (892 queries) and decode attention (T=4), vs ceilings."""
    from flash_attn import flash_attn_with_kvcache
    from kernels import fused_decode_attn
    bw, peak = measure_bw(), gemm_peak("bf16")
    NATT, QH, KVH, D, SQ = g["NATT"], g["QH"], g["KVH"], g["D"], 892

    print(f"prefill attention: {SQ} new queries x {NATT} layers, "
          f"vs bf16 peak {peak:.0f} TFLOPS")
    print(f"  {'kv':>9} {'ms/turn':>9} {'TFLOPS':>8} {'% peak':>7}")
    for K in (8192, 32768, 65536, 98304, 131072):
        q = torch.randn(1, SQ, QH, D, device=DEV, dtype=BF)
        kc = torch.randn(1, K + SQ, KVH, D, device=DEV, dtype=BF)
        vc = torch.randn(1, K + SQ, KVH, D, device=DEV, dtype=BF)
        kn = torch.randn(1, SQ, KVH, D, device=DEV, dtype=BF)
        vn = torch.randn(1, SQ, KVH, D, device=DEV, dtype=BF)
        sq = torch.full((1,), K, dtype=torch.int32, device=DEV)
        ms = timeit(lambda: flash_attn_with_kvcache(q, kc, vc, k=kn, v=vn,
                                                    cache_seqlens=sq, causal=True),
                    5, 20) * NATT
        fl = NATT * 4 * SQ * (K + SQ / 2) * D * QH
        print(f"  {K:>9} {ms:>9.2f} {fl/ms/1e9:>8.0f} {fl/ms/1e9/peak*100:>6.0f}%")
        del q, kc, vc, kn, vn
        torch.cuda.empty_cache()

    print(f"\ndecode attention (T=4, fused_decode_attn) vs BW {bw:.0f} GB/s")
    print(f"  {'kv':>9} {'us/layer':>9} {'tot us':>8} {'SOL us':>7} {'MBU':>6} {'GB':>6}")
    for K in (8192, 32768, 65536, 131072):
        q = torch.randn(1, 4, QH, D, device=DEV, dtype=BF)
        kc = torch.randn(1, K + 8, KVH, D, device=DEV, dtype=BF)
        vc = torch.randn(1, K + 8, KVH, D, device=DEV, dtype=BF)
        sq = torch.full((1,), K, dtype=torch.int32, device=DEV)
        us = timeit(lambda: fused_decode_attn(q, kc, vc, sq, KVH, D ** -0.5,
                                              nsplit=32)) * 1e3
        gb = NATT * K * KVH * D * 2 * 2 / 1e9
        sol = gb * 1e6 / bw
        print(f"  {K:>9} {us:>9.1f} {us*NATT:>8.0f} {sol:>7.0f} "
              f"{sol/(us*NATT)*100:>5.0f}% {gb:>6.2f}")
        del q, kc, vc
        torch.cuda.empty_cache()


def cmd_prefill_gemm(g):
    """Prefill GEMMs at M=892: per-row activation scales (current) vs per-tensor."""
    peak = gemm_peak("fp8")
    l2 = torch.cuda.get_device_properties(0).L2_cache_size
    M = 892
    shapes = [s for s in decode_shapes(g) if s[0] in
              ("attn qkv", "attn o", "gdn in", "gdn out", "ffn gateup", "ffn down")]
    print(f"M={M}, torch._scaled_mm, vs fp8 peak {peak:.0f} TFLOPS\n")
    print(f"{'gemm':>11} {'cnt':>4} {'row us':>8} {'tens us':>8} {'row tot':>9} "
          f"{'tens tot':>9} {'row%':>6} {'tens%':>6}")
    tr = tt = 0.0
    for nm, n, k, cnt in shapes:
        pool = _pool(n, k, l2)
        x = torch.randn(M, k, device=DEV).to(F8)
        sa_row = torch.rand(M, 1, device=DEV, dtype=torch.float32)
        sb_col = torch.rand(1, n, device=DEV, dtype=torch.float32)
        one = torch.tensor(1.0, device=DEV)
        W = [torch.randn(n, k, device=DEV).to(F8).t() for _ in range(pool)]
        i = [0]

        def run(sa, sb):
            w = W[i[0] % pool]
            i[0] += 1
            return torch._scaled_mm(x, w, scale_a=sa, scale_b=sb, out_dtype=BF)

        us_r = timeit(lambda: run(sa_row, sb_col), pool, max(20, pool * 3), reps=5) * 1e3
        us_t = timeit(lambda: run(one, one), pool, max(20, pool * 3), reps=5) * 1e3
        fl = 2 * M * n * k
        tr += us_r * cnt
        tt += us_t * cnt
        print(f"{nm:>11} {cnt:>4} {us_r:>8.1f} {us_t:>8.1f} {us_r*cnt:>9.0f} "
              f"{us_t*cnt:>9.0f} {fl/us_r/1e6/peak*100:>5.0f}% {fl/us_t/1e6/peak*100:>5.0f}%")
        del W, x
        torch.cuda.empty_cache()
    print(f"{'TOTAL':>11} {'':>4} {'':>8} {'':>8} {tr:>9.0f} {tt:>9.0f}")
    print(f"\n-> row-wise {tr/1e3:.2f} ms   tensor-wise {tt/1e3:.2f} ms   "
          f"delta {(tr-tt)/1e3:.2f} ms/turn")
    print("   NOTE: prefill quantises inside fused kernels (fused_rms_norm_fp8), not\n"
          "   via fp8_quant_act.  Realising this delta needs a fused PER-TENSOR\n"
          "   norm+quant, whose global reduction is not costed here.")


def cmd_phases(g):
    """ViT / LLM prefill / decode step, swept over real KV depth."""
    os.environ.setdefault("MAX_LEN", "131072")
    os.environ.setdefault("TRAIN_LEN", "131072")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import infer
    from infer import GraphExecutor, Req, load_weights, vit_forward

    TURN, PATCHES, GRID = 892, 3520, [[1, 44, 80]]      # 1280x720 -> 880 tokens
    print("loading weights...")
    w = load_weights(infer.MODEL_PATH)
    ex = GraphExecutor(w)
    print(f"resident: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    pv = torch.randn(PATCHES, 1536, device=DEV, dtype=infer.DTYPE)
    thw = torch.tensor(GRID, device=DEV)
    with torch.inference_mode():
        t_vit = timeit(lambda: vit_forward(pv, thw, w.vit), 3, 20)
    print(f"\nViT 1280x720 ({PATCHES} patches -> 880 tokens): {t_vit:.2f} ms")

    torch.manual_seed(0)
    ids = torch.randint(1000, 40000, (1, TURN), device=DEV, dtype=torch.long)
    ex.reset()
    req = Req()
    probes = {8192, 24576, 40960, 57344, 73728, 90112, 106496, 122880}
    rows = []
    print(f"\n{'kv_before':>10} {'prefill_ms':>11} {'step_ms':>9}")
    with torch.inference_mode():
        while req.pos + TURN < ex.max_len - 4096:
            kv0 = req.pos
            torch.cuda.synchronize()
            a, b = torch.cuda.Event(True), torch.cuda.Event(True)
            a.record()
            logits, draft = ex.prefill(req, ids)
            b.record()
            torch.cuda.synchronize()
            p_ms = a.elapsed_time(b)
            if not any(abs(kv0 - t) < TURN for t in probes):
                continue
            tok, d = torch.tensor([[1234]], device=DEV, dtype=torch.long), draft
            for _ in range(3):
                emitted, _, d = ex.decode_step_spec4(req, tok, d)
                tok = emitted[-1]
            torch.cuda.synchronize()
            a2, b2 = torch.cuda.Event(True), torch.cuda.Event(True)
            N = 30
            a2.record()
            for _ in range(N):
                emitted, _, d = ex.decode_step_spec4(req, tok, d)
                tok = emitted[-1]
            b2.record()
            torch.cuda.synchronize()
            s_ms = a2.elapsed_time(b2) / N
            rows.append((kv0, p_ms, s_ms))
            print(f"{kv0:>10} {p_ms:>11.2f} {s_ms:>9.2f}")

    def fit(xs, ys):
        mx, my = st.fmean(xs), st.fmean(ys)
        bb = (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
              / sum((x - mx) ** 2 for x in xs))
        return my - bb * mx, bb

    kvs = [r[0] for r in rows]
    ap, bp = fit(kvs, [r[1] for r in rows])
    ad, bd = fit(kvs, [r[2] for r in rows])
    print(f"\npeak VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    print(f"LLM prefill ({TURN} tok, no image) = {ap:.1f} + {bp*32768:.2f} ms per 32k kv")
    print(f"  + ViT => prefill_ms = {ap+t_vit:.1f} + {bp*32768:.2f} per 32k")
    print(f"decode step = {ad:.2f} + {bd*32768:.3f} ms per 32k kv")
    print(f"  x 8.77 steps/turn => decode_ms = {ad*8.77:.1f} + {bd*32768*8.77:.2f} per 32k")
    print("  compare against the fit over a real server.jsonl (see progress.md)")


def cmd_graphs(g):
    """g1 vs g2 replay, and the CPU gap between them, swept over KV depth.

    Better than summing isolated GEMMs: it measures the two CUDA graphs the
    server actually replays, and exposes the host-side work between them --
    3x _gumbel_argmax, spec_sample_t4's .tolist() sync, the state copies -- which
    no kernel-level benchmark can see.
    """
    os.environ.setdefault("MAX_LEN", "131072")
    os.environ.setdefault("TRAIN_LEN", "131072")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import infer
    from infer import GraphExecutor, Req, load_weights

    bw = measure_bw()
    # g1 reads the main model once; each g2 reads the MTP layer plus a full lm_head.
    g1_mb = (g["NATT"] * ((g["QH"] * 2 * g["D"] + 2 * g["KVH"] * g["D"]) * g["H"]
                          + g["H"] * g["QH"] * g["D"])
             + g["NGDN"] * ((2 * g["DKH"] * g["DKD"] + 2 * g["DVH"] * g["DVD"]
                             + 2 * g["DVH"]) * g["H"] + g["H"] * g["DVH"] * g["DVD"])
             + g["NL"] * (2 * g["I"] * g["H"] + g["H"] * g["I"])
             + g["V"] * g["H"]) / 1e6
    g2_body_mb = (g["H"] * 2 * g["H"] + (g["QH"] * 2 * g["D"] + 2 * g["KVH"] * g["D"]) * g["H"]
                  + g["H"] * g["QH"] * g["D"] + 2 * g["I"] * g["H"] + g["H"] * g["I"]) / 1e6

    print("loading weights...")
    w = load_weights(infer.MODEL_PATH)
    # The draft head is a gathered [K, HIDDEN] shortlist when draft_vocab.json is
    # loaded, so billing g2 for a full-vocab lm_head overstates its SOL by ~4x.
    draft_v = w.draft_lm_fp8.shape[0] if w.draft_ids is not None else g["V"]
    g2_mb = g2_body_mb + draft_v * g["H"] / 1e6
    ex = GraphExecutor(w)
    torch.manual_seed(0)
    ids = torch.randint(1000, 40000, (1, 892), device=DEV, dtype=torch.long)
    ex.reset()
    req = Req()
    print(f"\nweights/step: g1 {g1_mb/1e3:.2f} GB + 3x g2 {g2_mb/1e3:.2f} GB "
          f"= {(g1_mb + 3*g2_mb)/1e3:.2f} GB   SOL {(g1_mb + 3*g2_mb)/bw:.2f} ms "
          f"@ {bw:.0f} GB/s   (draft head vocab {draft_v})\n")
    print(f"{'kv':>8} {'g1 ms':>7} {'g2 ms':>7} {'g1+3g2':>8} {'step ms':>8} "
          f"{'cpu gap':>8} {'MBU':>6}")
    with torch.inference_mode():
        for target in (892, 32768, 65536, 131072 - 4096):
            # at least one prefill: it is what primes _prev_mtp_logits / draft_id
            while req.pos == 0 or req.pos + 892 < target:
                logits, draft = ex.prefill(req, ids)
            t1 = timeit(lambda: ex.graph.replay(), 5, 50)
            t2 = timeit(lambda: ex.mtp_graph.replay(), 5, 50)
            tok, d = torch.tensor([[1234]], device=DEV, dtype=torch.long), ex.draft_id.clone()
            for _ in range(3):
                em, _, d = ex.decode_step_spec4(req, tok, d)
                tok = em[-1]
            torch.cuda.synchronize()
            a, b = torch.cuda.Event(True), torch.cuda.Event(True)
            a.record()
            for _ in range(30):
                em, _, d = ex.decode_step_spec4(req, tok, d)
                tok = em[-1]
            b.record()
            torch.cuda.synchronize()
            step = a.elapsed_time(b) / 30
            gpu = t1 + 3 * t2
            sol = (g1_mb + 3 * g2_mb) / bw     # MB / (GB/s) is already ms
            print(f"{req.pos:>8} {t1:>7.2f} {t2:>7.2f} {gpu:>8.2f} {step:>8.2f} "
                  f"{step-gpu:>8.2f} {sol/step*100:>5.0f}%")


CMDS = {
    "ceilings": cmd_ceilings, "decode-gemm": cmd_decode_gemm,
    "decode-kernels": cmd_decode_kernels, "attn": cmd_attn,
    "prefill-gemm": cmd_prefill_gemm, "phases": cmd_phases, "graphs": cmd_graphs,
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=sorted(CMDS))
    args = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    g = geometry()
    print(f"{MODEL_PATH}\ngeometry: H={g['H']} I={g['I']} layers={g['NL']} "
          f"({g['NATT']} attn / {g['NGDN']} gdn) QH={g['QH']} KVH={g['KVH']} "
          f"D={g['D']} vocab={g['V']} gdn k={g['DKH']}x{g['DKD']} v={g['DVH']}x{g['DVD']}\n")
    CMDS[args.cmd](g)
