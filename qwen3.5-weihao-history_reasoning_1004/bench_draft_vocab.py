"""A/B the MTP draft-vocab shortlist on real game frames.

    MODEL_PATH=... MAX_LEN=32768 TRAIN_LEN=32768 TURNS=40 \
        python3 bench_draft_vocab.py                 # shortlist arm
    ... DRAFT_VOCAB=0 python3 bench_draft_vocab.py   # full-vocab arm

Two processes, because the draft head is baked into the g2 CUDA graph at capture
and cannot be switched at call time the way MTP_ROLLBACK can.

CAVEATS, both of which matter:
  * Like bench_decode_ab, this drives two frames on repeat, so ABSOLUTE acceptance
    runs far above production (0.71 here vs 0.585 on the real eval).
  * The arms are NOT paired.  Once acceptance differs the replies diverge, so the
    two runs generate different text (14.8 vs 17.3 tokens/turn observed).  ms/tok
    is the only comparable metric, and a 40-turn run cannot separate a true
    acceptance effect from that divergence.  Confirm on a real eval before
    trusting the delta.
"""
import base64, io, json, os, statistics, sys, torch
from pathlib import Path
from PIL import Image
sys.path.insert(0, "/home/dministrator/qwen3.5")
os.chdir("/home/dministrator/qwen3.5")
import infer, server
from server import _handle_chat, _state, _do_reset

TURNS = int(os.environ.get("TURNS", "40"))
SHOTS = [Path("test_data/screenshots/eval_find_car.png"),
         Path("test_data/screenshots/eval_pick_up_item.png")]

def b64(p):
    img = Image.open(p).convert("RGB").resize((1280, 720), Image.LANCZOS)
    buf = io.BytesIO(); img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()

frames = [b64(p) for p in SHOTS]
sys_msg = {"role": "system", "content": infer.SYSTEM_PROMPT}
ids = torch.tensor(json.load(open("draft_vocab.json"))["ids"], device="cuda")

_do_reset()
torch.manual_seed(0); torch.cuda.manual_seed_all(0)
ex = server._executor
stats, mass = [], []
for t in range(TURNS):
    user = {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frames[t % 2]}"}}]}
    reply, extras = _handle_chat([sys_msg] + list(_state.history) + [user], max_tokens=512)
    _state.history.append(user)
    _state.history.append({"role": "assistant", "content": reply})
    stats.append(extras)
    if ex.w.draft_ids is None:                     # full-vocab arm: how much draft
        q = ex._prev_mtp_logits[0, 0].float()      # probability mass lands inside
        mass.append(torch.softmax(q, -1)[ids].sum().item())   # the shortlist?

on = ex.w.draft_ids is not None
print(f"shortlist={'ON' if on else 'OFF'}  turns={TURNS}")
print(f"  accept      {statistics.mean(s['accept_rate'] for s in stats):.4f}")
print(f"  slots       {[round(statistics.mean(s['slot_accept_rates'][i] for s in stats),3) for i in range(3)]}")
print(f"  tok/step    {statistics.mean(s['n_generated'] for s in stats)/statistics.mean(s['n_steps']/3 for s in stats):.4f}")
print(f"  decode_ms   {statistics.mean(s['decode_ms'] for s in stats):.2f}")
print(f"  ms/tok      {statistics.mean(s['decode_ms'] for s in stats)/statistics.mean(s['n_generated'] for s in stats):.3f}")
if mass:
    print(f"  draft mass inside shortlist: mean={statistics.mean(mass):.6f} "
          f"min={min(mass):.6f}   (1.0 => renormalisation is a no-op)")
