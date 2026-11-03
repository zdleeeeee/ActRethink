#!/usr/bin/env python3
"""Per-stage latency breakdown for one eval turn, at several context fill levels.

Reproduces the shape of a non-streaming sawtooth turn — 1280x720 image (880 image
tokens + ~10 text tokens of prefill), ~21 generated tokens over ~8 speculative decode
iterations — and reports where the GPU time goes as the KV cache fills up.

Run standalone (no game on the GPU) or the numbers are contention-noise:

    MAX_LEN=131072 TRAIN_LEN=131072 MODEL_PATH=/path/to/ckpt python3 bench_turn.py

Columns:
  vit       vit_forward() alone
  prefill   full prefill: ViT + 32 layers + lm_head on the last token
  llm_pf    the same prefill with no image — isolates the LLM half
  main_g    one bare replay of the T=4 main decode graph
  mtp_g     one bare replay of the MTP T=1 graph
  step      one decode_step_spec4 (1 main + 3 MTP replays + eager glue)
  turn_est  prefill + 7.95 * step, the mean iteration count from a real 57k-request run
"""
import os, sys, time, statistics
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import infer
from infer import (GraphExecutor, Req, load_weights, DEVICE, DTYPE,
                   IMAGE_TOKEN_ID, VISION_START_ID, VISION_END_ID,
                   vit_forward, _prefill)

# Mean speculative iterations per turn, measured over the logged sawtooth run.
ITERS_PER_TURN = 7.95
FILLS = [1024, 8192, 32768, 65536, 98304, 122880]


def sync_bench(fn, reps=10, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        s = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - s) * 1000)
    return statistics.median(ts)


def build_image_batch(model_path):
    """Preprocess one 1280x720 frame exactly as server._fast_image_preprocess does."""
    from transformers import AutoProcessor
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    import torchvision.transforms.v2.functional as TF

    ip = AutoProcessor.from_pretrained(model_path).image_processor
    ps, ms, tps = ip.patch_size, ip.merge_size, ip.temporal_patch_size

    img = Image.effect_noise((1280, 720), 32).convert("RGB")
    t = (torch.from_numpy(np.array(img, dtype=np.uint8))
              .permute(2, 0, 1).unsqueeze(0).to(DEVICE, torch.float32))
    rh, rw = smart_resize(720, 1280, factor=ps * ms,
                          min_pixels=ip.size["shortest_edge"],
                          max_pixels=ip.size["longest_edge"])
    t = TF.resize(t, [rh, rw], interpolation=TF.InterpolationMode.BICUBIC, antialias=True)
    mean = torch.tensor(ip.image_mean, device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor(ip.image_std, device=DEVICE).view(1, 3, 1, 1)
    t = (t / 255.0 - mean) / std

    nH, nW = rh // ps, rw // ps
    pv = (t.reshape(1, 3, nH // ms, ms, ps, nW // ms, ms, ps)
           .permute(0, 2, 5, 3, 6, 1, 4, 7).unsqueeze(6)
           .expand(-1, -1, -1, -1, -1, -1, tps, -1, -1)
           .reshape(1, nH * nW, 3 * tps * ps * ps)[0].to(DTYPE))
    thw = torch.tensor([[1, nH, nW]], dtype=torch.long, device=DEVICE)
    return pv, thw, (nH * nW) // (ms ** 2), rw, rh


def main():
    print(f"MAX_LEN={infer.MAX_LEN}  TRAIN_LEN={infer.TRAIN_LEN}  theta={infer.RUNTIME_THETA:g}")
    t0 = time.time()
    w = load_weights(infer.MODEL_PATH)
    print(f"weights loaded in {time.time() - t0:.1f}s")
    ex = GraphExecutor(w, max_len=infer.MAX_LEN)
    print(f"graph ready, vram {torch.cuda.memory_allocated() / 2**30:.2f} GiB, "
          f"mtp_kv_len={ex.mtp_max_len}")

    pv, thw, n_img_tok, rw, rh = build_image_batch(infer.MODEL_PATH)
    print(f"image {rw}x{rh} -> {n_img_tok} tokens ({pv.shape[0]} patches)")

    # <|vision_start|> + N image pads + <|vision_end|> + filler text
    ids = torch.full((1, n_img_tok + 10), 1000, dtype=torch.long, device=DEVICE)
    ids[0, 0] = VISION_START_ID
    ids[0, 1:1 + n_img_tok] = IMAGE_TOKEN_ID
    ids[0, 1 + n_img_tok] = VISION_END_ID
    ids_txt = torch.full_like(ids, 1000)
    print(f"prefill tokens: {ids.shape[1]}\n")

    req = Req()
    print(f"{'kv_fill':>8s} {'vit':>7s} {'prefill':>8s} {'llm_pf':>7s} {'main_g':>7s} "
          f"{'mtp_g':>6s} {'step':>7s} {'turn_est':>8s}")

    for fill in FILLS:
        ex.reset()
        # Fill the cache by fiat: contents are garbage but every shape and every byte
        # of memory traffic matches a real cache at this depth.
        ex.kv_seq.fill_(fill)
        req.pos = fill
        ex.mtp_seq.fill_(min(fill // 30, ex.mtp_max_len - 8))

        def _reset_pos():
            ex.kv_seq.fill_(fill)
            req.pos = fill

        vit_ms = sync_bench(lambda: vit_forward(pv, thw, w.vit))

        def _pf(t=ids, p=pv, g=thw):
            _reset_pos()
            with torch.inference_mode():
                _prefill(t, ex, req, p, g)
        pf_ms = sync_bench(_pf, reps=8)
        pf_txt_ms = sync_bench(lambda: _pf(ids_txt, None, None), reps=8)

        _reset_pos()
        main_ms = sync_bench(lambda: ex.graph.replay(), reps=30, warmup=5)
        mtp_ms = sync_bench(lambda: ex.mtp_graph.replay(), reps=30, warmup=5)

        _reset_pos()
        with torch.inference_mode():
            logits, draft = ex.prefill(req, ids, pixel_values=pv, grid_thw=thw)
        tok = torch.tensor([[1000]], dtype=torch.long, device=DEVICE)
        base_pos, base_kv, base_mtp = req.pos, ex.kv_seq.item(), ex.mtp_seq.item()

        def _step():
            req.pos = base_pos
            ex.kv_seq.fill_(base_kv)
            ex.mtp_seq.fill_(base_mtp)
            with torch.inference_mode():
                ex.decode_step_spec4(req, tok, draft)
        step_ms = sync_bench(_step, reps=20, warmup=5)

        print(f"{fill:>8d} {vit_ms:7.2f} {pf_ms:8.2f} {pf_txt_ms:7.2f} {main_ms:7.2f} "
              f"{mtp_ms:6.2f} {step_ms:7.2f} {pf_ms + ITERS_PER_TURN * step_ms:8.1f}")

    print(f"\nturn_est = prefill + {ITERS_PER_TURN} decode steps")


if __name__ == "__main__":
    main()
