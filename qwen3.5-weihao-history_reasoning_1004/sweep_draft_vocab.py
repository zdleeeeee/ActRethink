"""Sweep the MTP draft-vocab size K offline, from one full-vocab reference run.

    MODEL_PATH=... MAX_LEN=32768 TRAIN_LEN=32768 DRAFT_VOCAB=0 \
        TURNS=60 python3 sweep_draft_vocab.py

Expected acceptance at a slot is  sum_x min(p(x), q_K(x)),  which already
integrates over which token the drafter picks.  So every K can be scored from one
run's (p, q) pairs -- no generation per K, no divergence between arms, no sampling
noise.  Generating with each K instead gives arms that produce different text once
acceptance differs, and on this 2-frame loop that run-to-run swing (+-0.07 accept)
is far larger than the K effect being measured.  Do not A/B this by generation.

Validated against the reference run it is derived from: offline slot0 0.9880 vs
measured 0.989, offline tok/step 2.7549 vs measured 2.754.
"""
import base64, io, json, os, statistics, sys, torch
from pathlib import Path
from PIL import Image
sys.path.insert(0, "/home/dministrator/qwen3.5")
os.chdir("/home/dministrator/qwen3.5")
import infer, server
from server import _handle_chat, _state, _do_reset
from kernels import fp8w_bf16a_gemm

TURNS = int(os.environ.get("TURNS", "60"))
MAXCAP = int(os.environ.get("MAXCAP", "400"))       # (p,q) triples kept, CPU fp16
KS = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]
V = infer.VOCAB

ex = server._executor
assert ex.w.draft_ids is None, "run with DRAFT_VOCAB=0 (need full-vocab q)"

# One tagged event stream, because prefill() ALSO replays mtp_graph (infer.py:1234),
# so replays are not a clean 3-per-step.  For a g1 event at index i the three draft
# distributions are events[i-3]=q0, [i-2]=q1, [i-1]=q2 -- which holds both for the
# first step of a turn (where i-3 is prefill's replay) and for every later step
# (where it is the previous step's third replay).
events = []
massacc = torch.zeros(V, dtype=torch.float64, device="cuda")
nq = [0]

# prefill() sets _prev_mtp_logits from _mtp_prefill and THEN replays mtp_graph
# once more only to prime mtp_h_out_ (infer.py:1229-1234).  That replay's logits
# are never used as q0, so tag it and drop those windows -- otherwise the first
# step of every turn pairs p against a garbage q0 (21% of steps here).
in_prefill = [False]
_prefill_orig = type(ex).prefill
def prefill_wrap(self, *a, **k):
    in_prefill[0] = True
    try:
        return _prefill_orig(self, *a, **k)
    finally:
        in_prefill[0] = False
type(ex).prefill = prefill_wrap

_mtp_replay, _g1_replay = ex.mtp_graph.replay, ex.graph.replay
def mtp_rec():
    _mtp_replay()
    if in_prefill[0]:
        if len(events) < MAXCAP * 4:
            events.append(("qpf", None))
        return
    q = ex.mtp_logits_out[0, 0].float()
    massacc.add_(torch.softmax(q, -1).double()); nq[0] += 1
    if len(events) < MAXCAP * 4:
        events.append(("q", q.half().cpu()))
def g1_rec():
    _g1_replay()
    if len(events) < MAXCAP * 4:
        events.append(("p", ex.out_logits[0, :3].float().half().cpu()))
ex.mtp_graph.replay, ex.graph.replay = mtp_rec, g1_rec

SHOTS = [Path("test_data/screenshots/eval_find_car.png"),
         Path("test_data/screenshots/eval_pick_up_item.png")]
def b64(p):
    img = Image.open(p).convert("RGB").resize((1280, 720), Image.LANCZOS)
    buf = io.BytesIO(); img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()
frames = [b64(p) for p in SHOTS]
sys_msg = {"role": "system", "content": infer.SYSTEM_PROMPT}

_do_reset(); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
stats = []
for t in range(TURNS):
    user = {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frames[t % 2]}"}}]}
    reply, extras = _handle_chat([sys_msg] + list(_state.history) + [user], max_tokens=512)
    _state.history.append(user); _state.history.append({"role": "assistant", "content": reply})
    stats.append(extras)
ex.mtp_graph.replay, ex.graph.replay = _mtp_replay, _g1_replay

base_accept = statistics.mean(s["accept_rate"] for s in stats)
base_slots = [statistics.mean(s["slot_accept_rates"][i] for s in stats) for i in range(3)]
base_tps = (statistics.mean(s["n_generated"] for s in stats)
            / statistics.mean(s["n_steps"] / 3 for s in stats))
print(f"reference (full vocab): accept={base_accept:.4f} slots={[round(x,3) for x in base_slots]} "
      f"tok/step={base_tps:.3f}  captured {len(events)} events, {nq[0]} draft dists")

# rankings
mass_rank = torch.argsort(massacc, descending=True)
freq_ids = json.load(open("draft_vocab.json"))["ids"]

trip = []
for i, (tag, val) in enumerate(events):
    if tag != "p" or i < 3:
        continue
    if any(events[i - k][0] != "q" for k in (1, 2, 3)):
        continue                      # malformed window, skip
    q0, q1, q2 = events[i - 3][1], events[i - 2][1], events[i - 1][1]
    trip.append((val, torch.stack([q0, q1, q2])))
print(f"scoring {len(trip)} steps from {len(events)} events\n")

def score(sel):
    """mean over steps/slots of sum_x min(p, q_K) -- expected acceptance."""
    keep = torch.zeros(V, dtype=torch.bool, device="cuda"); keep[sel] = True
    tot = [0.0, 0.0, 0.0]
    for p16, q16 in trip:
        p = torch.softmax(p16.cuda().float(), -1)          # [3, V]
        ql = q16.cuda().float().masked_fill(~keep, -1e30)
        q = torch.softmax(ql, -1)                          # renormalised over K
        m = torch.minimum(p, q).sum(-1)                    # [3]
        for i in range(3):
            tot[i] += m[i].item()
    return [x / len(trip) for x in tot]

# g2 cost model: measured g2 minus its lm_head, plus the shortlisted lm_head
h = torch.randn(1, 1, infer.HIDDEN, device="cuda", dtype=infer.DTYPE)
def lm_ms(K):
    W = [torch.randn(K, infer.HIDDEN, device="cuda", dtype=infer.DTYPE).to(torch.float8_e4m3fn)
         for _ in range(max(2, int(4 * 101e6 / (K * infer.HIDDEN)) + 1))]
    s = torch.ones(1, K, device="cuda", dtype=torch.float32)
    i = [0]
    def c():
        w = W[i[0] % len(W)]; i[0] += 1; fp8w_bf16a_gemm(h, w, s)
    for _ in range(20): c()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True); a.record()
    for _ in range(100): c()
    b.record(); torch.cuda.synchronize()
    del W; torch.cuda.empty_cache()
    return a.elapsed_time(b) / 100

G2_FULL, LM_FULL = 1.088, lm_ms(V)
print(f"g2(full)={G2_FULL:.3f} ms of which lm_head={LM_FULL:.3f}; "
      f"fixed MTP part={G2_FULL-LM_FULL:.3f}\n")

print(f"{'K':>8} {'rank':>5} {'slot0':>7} {'slot1':>7} {'slot2':>7} {'tok/step':>9} "
      f"{'g2 ms':>7} {'step ms':>8} {'ms/tok':>7} {'vs full':>8}")
STEP_FULL = 14.03      # measured implied step at this context in bench_draft_vocab
for K in KS:
    for name, sel in (("mass", mass_rank[:K]),):
        a = score(sel)
        tps = 1 + a[0] + a[0]*a[1] + a[0]*a[1]*a[2]
        g2 = (G2_FULL - LM_FULL) + lm_ms(K)
        step = STEP_FULL - 3 * (G2_FULL - g2)
        mstok = step / tps
        print(f"{K:>8} {name:>5} {a[0]:>7.4f} {a[1]:>7.4f} {a[2]:>7.4f} {tps:>9.4f} "
              f"{g2:>7.3f} {step:>8.2f} {mstok:>7.3f} {(mstok/(STEP_FULL/ (1+base_slots[0]+base_slots[1]+base_slots[2]))-1)*100:>7.1f}%")
# baseline row
a = score(torch.arange(V, device="cuda"))
tps = 1 + a[0] + a[0]*a[1] + a[0]*a[1]*a[2]
print(f"{'full':>8} {'-':>5} {a[0]:>7.4f} {a[1]:>7.4f} {a[2]:>7.4f} {tps:>9.4f} "
      f"{G2_FULL:>7.3f} {STEP_FULL:>8.2f} {STEP_FULL/tps:>7.3f}")
print("\nfreq-ranked K=4096 (what is committed today):")
a = score(torch.tensor(freq_ids, device='cuda'))
tps = 1 + a[0] + a[0]*a[1] + a[0]*a[1]*a[2]
g2 = (G2_FULL - LM_FULL) + lm_ms(4096)
print(f"  slots={[round(x,4) for x in a]} tok/step={tps:.4f} "
      f"ms/tok={(STEP_FULL - 3*(G2_FULL-g2))/tps:.3f}")
