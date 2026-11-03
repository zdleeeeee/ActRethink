#!/usr/bin/env python3
"""
Benchmark image preprocessing pipeline:
  base64 decode  →  PIL open+convert  →  processor resize+patch

Compares HF image_processor() vs fast_preprocess (CPU) vs gpu_preprocess (nvJPEG).
Runs on GPU when available (needed for nvJPEG path).
"""
import argparse, base64, io, os, statistics, time
import numpy as np
import torch
import torchvision.io as tio
import torchvision.transforms.v2.functional as TF
from PIL import Image
from transformers import AutoProcessor
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

parser = argparse.ArgumentParser()
parser.add_argument("--model", default=os.environ.get(
    "MODEL_PATH",
    "/home/ubuntu/.cache/huggingface/hub/models--zhiyuanhucs--sft/snapshots/fb8ec76349a072cec7b6b00bcc5f2cd3e9bcc54e",
))
args   = parser.parse_args()
WARMUP = 5
REPS   = 50
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

proc = AutoProcessor.from_pretrained(args.model)
ip   = proc.image_processor
ps   = ip.patch_size
ms   = ip.merge_size
tps  = ip.temporal_patch_size
factor  = ps * ms
min_px  = ip.size['shortest_edge']
max_px  = ip.size['longest_edge']
mean    = torch.tensor(ip.image_mean, device=DEVICE, dtype=torch.float32).view(3, 1, 1)
std     = torch.tensor(ip.image_std,  device=DEVICE, dtype=torch.float32).view(3, 1, 1)
mean_cpu = mean.cpu()
std_cpu  = std.cpu()

# Check nvJPEG availability
use_nvjpeg = (
    DEVICE == "cuda"
    and hasattr(tio, "decode_jpeg")
    and "device" in __import__("inspect").signature(tio.decode_jpeg).parameters
)
print(f"device={DEVICE}  nvJPEG={'yes' if use_nvjpeg else 'no'}\n")


def _patch_extract(t, rh, rw):
    nH, nW = rh // ps, rw // ps
    pv = (t.reshape(1, 3, nH // ms, ms, ps, nW // ms, ms, ps)
           .permute(0, 2, 5, 3, 6, 1, 4, 7)
           .unsqueeze(6)
           .expand(-1, -1, -1, -1, -1, -1, tps, -1, -1)
           .reshape(1, nH * nW, 3 * tps * ps * ps)[0])
    thw = torch.tensor([[1, nH, nW]], dtype=torch.long, device=t.device)
    return pv, thw


def cpu_preprocess(pil_img):
    rh, rw = smart_resize(pil_img.height, pil_img.width,
                           factor=factor, min_pixels=min_px, max_pixels=max_px)
    t = torch.from_numpy(np.array(pil_img, dtype=np.uint8)).permute(2, 0, 1).unsqueeze(0).float()
    t = TF.resize(t, [rh, rw], interpolation=TF.InterpolationMode.BICUBIC, antialias=True)
    t = (t / 255.0 - mean_cpu) / std_cpu
    return _patch_extract(t, rh, rw)


def gpu_preprocess(jpeg_bytes: bytes):
    buf = torch.frombuffer(jpeg_bytes, dtype=torch.uint8)
    t = tio.decode_jpeg(buf, device=DEVICE).float().unsqueeze(0)   # (1, C, H, W) on GPU
    _, _, H, W = t.shape
    rh, rw = smart_resize(H, W, factor=factor, min_pixels=min_px, max_pixels=max_px)
    if rh != H or rw != W:
        t = TF.resize(t, [rh, rw], interpolation=TF.InterpolationMode.BICUBIC, antialias=True)
    t = (t / 255.0 - mean) / std
    return _patch_extract(t, rh, rw)


def tbench(fn, sync=False):
    for _ in range(WARMUP):
        fn()
        if sync: torch.cuda.synchronize()
    t = []
    for _ in range(REPS):
        s = time.perf_counter()
        fn()
        if sync: torch.cuda.synchronize()
        t.append((time.perf_counter()-s)*1000)
    return statistics.mean(t), statistics.stdev(t)


def make_jpeg_bytes(w, h):
    img = Image.new("RGB", (w, h), color=(64, 128, 192))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


sync = DEVICE == "cuda"
hdr  = f"\n{'label':>6}  {'b64+PIL':>8}  {'ip()':>8}  {'cpu_fast':>9}  "
if use_nvjpeg:
    hdr += f"{'gpu_nvjpeg':>11}  {'gpu_speedup':>11}"
hdr += f"  {'patches':>8}"
print(hdr)
print("-" * (len(hdr) - 1))

for label, w, h in [("360p",640,360), ("720p",1280,720), ("1080p",1920,1080)]:
    jpeg_bytes = make_jpeg_bytes(w, h)
    data_url = "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode()

    def decode():
        enc = data_url.split(",", 1)[1]
        return Image.open(io.BytesIO(base64.b64decode(enc))).convert("RGB")

    pil_ms, _ = tbench(decode)
    img = decode()

    ip_ms,  _ = tbench(lambda i=img: ip(images=[i], return_tensors="pt"))
    cpu_ms, _ = tbench(lambda i=img: cpu_preprocess(i))

    ref = ip(images=[img], return_tensors="pt")
    pv_cpu, thw_cpu = cpu_preprocess(img)
    ok_cpu = "✓" if torch.allclose(pv_cpu, ref.pixel_values, atol=1e-3) and torch.equal(thw_cpu.cpu(), ref.image_grid_thw) else "✗"
    n_patches = pv_cpu.shape[0]

    row = f"{label:>6}  {pil_ms:>6.1f}ms  {ip_ms:>6.1f}ms  {cpu_ms:>7.1f}ms{ok_cpu}  "

    if use_nvjpeg:
        gpu_ms, _ = tbench(lambda b=jpeg_bytes: gpu_preprocess(b), sync=True)
        pv_gpu, thw_gpu = gpu_preprocess(jpeg_bytes)
        ok_gpu = "✓" if torch.allclose(pv_gpu.cpu(), ref.pixel_values, atol=1e-3) and torch.equal(thw_gpu.cpu(), ref.image_grid_thw) else "✗"
        row += f"{gpu_ms:>9.1f}ms{ok_gpu}  {ip_ms/gpu_ms:>10.1f}x"

    row += f"  {n_patches:>8}"
    print(row)

print()
