#!/usr/bin/env python3
"""
Compare our custom vit_forward vs HF visual model side by side.
Uses actual model weights (0.8B has ViT: hidden=768, heads=12, depth=12).
Input: 1×44×80 patches → 880 merged tokens (1280×720 frame).
"""
import statistics
import torch
import torch.nn.functional as F
import infer
from infer import load_weights, vit_forward, DEVICE, DTYPE
MODEL_PATH = "/home/byronyi/.cache/modelscope/hub/models/Qwen/Qwen3___5-0___8B"

N_WARM = 10
N_REP  = 50
PH, PW = 44, 80   # patch grid for 1280×720 at patch_size=16


def measure_bw_tflops():
    # BW: copy large tensor
    buf = torch.empty(512 * 1024 * 1024 // 2, dtype=torch.float16, device=DEVICE)
    src = torch.empty_like(buf); torch.cuda.synchronize()
    events = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(20)]
    for s, e in events: s.record(); buf.copy_(src); e.record()
    torch.cuda.synchronize()
    t_ms = statistics.median(s.elapsed_time(e) for s, e in events)
    bw = buf.nbytes * 2 / (t_ms * 1e-3) / 1e9

    M = N = K = 8192
    # BF16 TFLOPS
    a_bf16 = torch.randn(M, K, dtype=torch.bfloat16, device=DEVICE)
    b_bf16 = torch.randn(N, K, dtype=torch.bfloat16, device=DEVICE)
    for _ in range(5): torch.mm(a_bf16, b_bf16.t())
    torch.cuda.synchronize()
    ev = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(20)]
    for s, e in ev: s.record(); torch.mm(a_bf16, b_bf16.t()); e.record()
    torch.cuda.synchronize()
    bf16_tflops = 2*M*N*K / (statistics.median(s.elapsed_time(e) for s, e in ev) * 1e-3) / 1e12
    # FP8 tensor-wise TFLOPS
    from infer import _FP8MAX
    a_fp8 = a_bf16.float().clamp(-_FP8MAX, _FP8MAX).to(torch.float8_e4m3fn)
    b_fp8 = b_bf16.float().clamp(-_FP8MAX, _FP8MAX).to(torch.float8_e4m3fn)
    sa = torch.ones(1, dtype=torch.float32, device=DEVICE)
    sb = torch.ones(1, dtype=torch.float32, device=DEVICE)
    for _ in range(5): torch._scaled_mm(a_fp8, b_fp8.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
    torch.cuda.synchronize()
    ev = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(20)]
    for s, e in ev: s.record(); torch._scaled_mm(a_fp8, b_fp8.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16); e.record()
    torch.cuda.synchronize()
    fp8_tflops = 2*M*N*K / (statistics.median(s.elapsed_time(e) for s, e in ev) * 1e-3) / 1e12
    return bw, bf16_tflops, fp8_tflops


def do_bench(fn):
    for _ in range(N_WARM): fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(True) for _ in range(N_REP)]
    ends   = [torch.cuda.Event(True) for _ in range(N_REP)]
    for s, e in zip(starts, ends): s.record(); fn(); e.record()
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) for s, e in zip(starts, ends))


def vit_flops(vit_w):
    H     = vit_w.hidden
    heads = vit_w.heads
    hdim  = H // heads
    inter = vit_w.blocks[0].fc1_fp8.shape[0]
    M     = vit_w.merge
    N_pat = PH * PW
    N_mer = (PH // M) * (PW // M)

    flops_proj = 2 * N_pat * H * (3 * H + H + 2 * inter)
    flops_attn = 4 * N_pat * N_pat * heads * hdim
    flops_per  = flops_proj + flops_attn

    mfc1_out = vit_w.mfc1_fp8.shape[0]
    mfc2_out = vit_w.mfc2_fp8.shape[0]
    flops_merger = 2 * N_mer * (M * M * H * mfc1_out + mfc1_out * mfc2_out)
    return flops_per * len(vit_w.blocks) + flops_merger


def main():
    print("Loading weights...")
    w = load_weights(MODEL_PATH)
    if w.vit is None:
        print("No ViT in this model"); return
    vit_w = w.vit
    print(f"ViT: hidden={vit_w.hidden}  heads={vit_w.heads}  depth={len(vit_w.blocks)}  merge={vit_w.merge}")

    bw, bf16_tflops, fp8_tflops = measure_bw_tflops()
    print(f"HW:  BW={bw:.0f} GB/s   BF16={bf16_tflops:.0f} TFLOPS   FP8(tensor-wise)={fp8_tflops:.0f} TFLOPS\n")

    T_patch = vit_w.patch_w.shape[2]
    P       = vit_w.patch_w.shape[3]
    pv  = torch.randn(PH * PW, 3 * T_patch * P * P, dtype=DTYPE, device=DEVICE)
    thw = torch.tensor([[1, PH, PW]], dtype=torch.int32, device=DEVICE)

    flops = vit_flops(vit_w)
    sol_fp8_ms  = flops / (fp8_tflops * 1e12) * 1e3
    sol_bf16_ms = flops / (bf16_tflops * 1e12) * 1e3
    print(f"FLOPs: {flops/1e9:.1f} GFLOPS   SOL(FP8)={sol_fp8_ms:.2f} ms   SOL(BF16)={sol_bf16_ms:.2f} ms\n")

    # ── our custom FP8 vit_forward ────────────────────────────────────────────
    with torch.inference_mode():
        t_ours = do_bench(lambda: vit_forward(pv, thw, vit_w))
    ach_ours = flops / (t_ours * 1e-3) / 1e12
    print(f"Custom FP8:  {t_ours:.2f} ms   {ach_ours:.2f} TFLOPS   MFU(FP8)={sol_fp8_ms/t_ours*100:.1f}%   MFU(BF16)={sol_bf16_ms/t_ours*100:.1f}%")

    # ── HF visual model (BF16) ────────────────────────────────────────────────
    print("\nLoading HF model...")
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
    hf = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, device_map=DEVICE).eval()
    visual = hf.model.visual

    pv_bf16  = pv.to(torch.bfloat16)
    thw_hf   = torch.tensor([[1, PH, PW]], dtype=torch.int32, device=DEVICE)

    with torch.inference_mode():
        t_hf = do_bench(lambda: visual(pv_bf16, thw_hf))
    ach_hf = flops / (t_hf * 1e-3) / 1e12
    print(f"HF BF16:     {t_hf:.2f} ms   {ach_hf:.2f} TFLOPS   MFU(BF16)={sol_bf16_ms/t_hf*100:.1f}%")

    print(f"\nSpeedup (ours / HF): {t_hf/t_ours:.2f}×")

if __name__ == "__main__":
    main()
