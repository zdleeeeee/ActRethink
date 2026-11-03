"""A synthetic competing GPU context, to stand in for the game.

Not a D3D game — it is another CUDA process — but to the host WDDM scheduler it is
what matters here: a second GPU context submitting continuously. Used to test
whether our contention penalty scales with our GPU *time* or with our submission
*count*.  Sized to leave the model plenty of VRAM.
"""
import os, sys, time
import torch

DEV = "cuda"
# Moderate GEMMs, submitted back to back. Small enough to leave VRAM for the model.
N = int(os.environ.get("COMP_N", "2048"))
a = torch.randn(N, N, device=DEV, dtype=torch.bfloat16)
b = torch.randn(N, N, device=DEV, dtype=torch.bfloat16)
print(f"competitor up: {N}x{N} bf16 gemm loop, pid {os.getpid()}", flush=True)
stop = float(os.environ.get("COMP_SECS", "600"))
t0 = time.time()
while time.time() - t0 < stop:
    for _ in range(50):
        a @ b
    torch.cuda.synchronize()
