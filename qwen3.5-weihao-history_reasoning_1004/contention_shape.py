"""Does the contention penalty scale with our GPU time, or with our submission count?

Three workloads with very different submissions-per-GPU-millisecond:

    g2 replay alone   1 submission,  ~0.29 ms GPU   -> 3.4 submissions/ms
    g1 replay alone   1 submission,  ~8.2  ms GPU   -> 0.12 submissions/ms
    full decode step  4 submissions, ~9.0  ms GPU   -> 0.44 submissions/ms

If the penalty is proportional to GPU time, all three show the same ratio under a
competing context, and restructuring *when* we submit cannot help.  If it is
per-submission, g2 is hit far harder in relative terms and the step is hit harder
than g1 — which would mean folding the four replays into fewer is worth real time
in deployment, over and above its idle-GPU value.

Run once with no competitor, once with competitor.py running.
"""
import os, sys
os.environ.setdefault("MAX_LEN", "131072")
os.environ.setdefault("TRAIN_LEN", "131072")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import infer
from infer import GraphExecutor, Req, load_weights

DEV = "cuda"
TAG = sys.argv[1] if len(sys.argv) > 1 else "run"

def timeit(fn, warm=10, it=60):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(it):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / it

w = load_weights(infer.MODEL_PATH)
ex = GraphExecutor(w)
torch.manual_seed(0)
ids = torch.randint(1000, 40000, (1, 892), device=DEV, dtype=torch.long)
with torch.inference_mode():
    ex.reset()
    req = Req()
    while req.pos + 892 < 32768:
        logits, draft = ex.prefill(req, ids)
    tok = infer._gumbel_argmax(logits[0, -1].float()).view(1, 1)
    d = ex.draft_id.clone()

    t_g2 = timeit(lambda: ex.mtp_graph.replay())
    t_g1 = timeit(lambda: ex.graph.replay())

    for _ in range(6):
        em, _, d2 = ex.decode_step_spec4(req, tok, d)
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    dd = d
    a.record()
    for _ in range(60):
        em, _, dd = ex.decode_step_spec4(req, tok, dd)
        tok = em[-1]
    b.record()
    torch.cuda.synchronize()
    t_step = a.elapsed_time(b) / 60

print(f"RESULT {TAG} kv={req.pos} g2={t_g2:.4f} g1={t_g1:.4f} step={t_step:.4f}")
