"""What turn-wise MTP eviction is worth, against the two things it could be.

The three-arm pause-task run measured acceptance falling 0.580 -> 0.402 on the
single turn a 15-frame sliding window starts evicting, because
`evict_oldest_turn` zeroed the MTP draft cache.  This drives a long sliding-window
session under three eviction policies and reports acceptance before and after the
window closes:

  zero         what it did before — drop the whole draft cache every eviction
  shift-only   evict turn-wise but skip the RoPE spin-back on the retained keys
  turn-wise    evict turn-wise and spin the keys back (the fix)

`shift-only` is the control that keeps the fix honest.  Retained MTP keys were
encoded at absolute M-RoPE positions, so after an eviction they sit rope_count
positions too far away unless they are rotated.  If `turn-wise` and `shift-only`
score the same, the rotation is doing nothing and the implementation is wrong
even if the number looks good.

Acceptance is the right instrument here and the only one: the draft head only
proposes, and g1's full-vocab lm_head verifies every token, so a mis-evicted MTP
cache can never change what is emitted.  It can only make drafting worse.

Run:  MODEL_PATH=... MAX_LEN=131072 TRAIN_LEN=131072 python3 bench_mtp_evict.py
"""
import argparse, base64, io, statistics, sys
from pathlib import Path

from PIL import Image
import torch

import infer
import server
from infer import GraphExecutor
from server import _handle_chat, _record_history, _advance_context_window, _do_reset, _state, _executor

# The live harness, not the ~/evaluation clone: that clone is a separate checkout
# and nothing keeps it current.  Fall back to the repo-local copy, which infer.py
# also reads, so this stays runnable without the E: mount.
_PROMPT_PY = Path("/mnt/e/evaluation/GC-Hui/evaluation/eval/genshin/prompt.py")
_PROMPT_TXT = Path(__file__).resolve().parent / "prompts_genshin_v4.txt"
if _PROMPT_PY.exists():
    _ns: dict = {}
    exec(_PROMPT_PY.read_text(encoding="utf-8"), _ns)
    SYSTEM = _ns["SYSTEM_PROMPT"].replace("<thinking_mode>", "Instant").replace(
        "<instruction>", "前往蒙德城喷泉")
else:
    SYSTEM = "You are a video game AI agent. Output the next action."
    print(f"[warn] {_PROMPT_PY} not found — using a short stand-in system prompt")

SOURCES = [Path("test_data/screenshots/eval_find_car.png"),
           Path("test_data/screenshots/eval_pick_up_item.png"),
           Path("demo.jpeg")]

WINDOW = 15

_real_evict_turn = GraphExecutor.evict_oldest_turn
_real_evict_mtp  = GraphExecutor.evict_oldest_mtp


def _evict_zero(self, req, evict_count, system_prefix_len, rope_count=None, mtp_count=None):
    """The old policy: never pass a count through, so the cache is dropped."""
    return _real_evict_turn(self, req, evict_count, system_prefix_len,
                            rope_count=rope_count, mtp_count=None)


def _evict_mtp_noshift(self, mtp_count, rope_count):
    """Turn-wise, but with the spin-back suppressed (rope_count=0 skips it)."""
    return _real_evict_mtp(self, mtp_count, 0)


def _frames(n: int) -> list[str]:
    """n distinct 1280x720 frames, deterministically cropped from the sources.

    A repeating loop of three stills builds a context so self-similar that the
    draft head does well on it whatever the cache holds, which would hide the
    effect being measured.  The crop walk keeps every turn's frame different.
    """
    out = []
    for i in range(n):
        src = Image.open(SOURCES[i % len(SOURCES)]).convert("RGB")
        w, h = src.size
        f = 0.85 + 0.15 * ((i * 7) % 11) / 10.0
        cw, ch = int(w * f), int(h * f)
        x = int((w - cw) * ((i * 5) % 7) / 6.0)
        y = int((h - ch) * ((i * 3) % 5) / 4.0)
        buf = io.BytesIO()
        src.crop((x, y, x + cw, y + ch)).resize((1280, 720), Image.LANCZOS).save(
            buf, format="JPEG", quality=90)
        out.append(base64.b64encode(buf.getvalue()).decode())
    return out


def _user_msg(b64: str) -> dict:
    return {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}


def run_arm(label: str, frames: list[str], max_tokens: int) -> list[dict]:
    server._context_scheme       = "sliding"
    server._max_context_images   = WINDOW
    server._stateless            = False
    server._idle_secs            = 1e9
    server._force_thinking_steps = -1

    _do_reset(source="api")
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    sys_msg = {"role": "system", "content": SYSTEM}

    rows = []
    for i, b64 in enumerate(frames, 1):
        cur_user = _user_msg(b64)
        messages = [sys_msg] + [dict(m) for m in _state.history] + [dict(cur_user)]
        reply, ex = _handle_chat(messages, max_tokens=max_tokens)
        rows.append({
            "turn": i, "accept": ex["accept_rate"], "drafted": ex["n_steps"],
            "gen": ex["n_generated"], "decode_ms": ex["decode_ms"],
            "evicted": ex["n_evicted"], "mtp_seq": _executor.mtp_seq.item(),
        })
        _record_history(cur_user, reply)
        _advance_context_window()
    return rows


def _agg(rows: list[dict]) -> dict:
    """Acceptance weighted by drafts, not a mean of per-turn rates.

    A turn that drafted 9 tokens and one that drafted 60 are not equal evidence,
    and the short ones are exactly the turns whose rate is noisiest.
    """
    drafted = sum(r["drafted"] for r in rows)
    if not drafted:
        return {"accept": float("nan"), "steps_turn": float("nan"),
                "tok_step": float("nan"), "decode_ms": float("nan"), "mtp": 0}
    steps = drafted / 3.0
    return {
        "accept":     sum(r["accept"] * r["drafted"] for r in rows) / drafted,
        "steps_turn": steps / len(rows),
        "tok_step":   sum(r["gen"] for r in rows) / steps,
        "decode_ms":  statistics.mean(r["decode_ms"] for r in rows),
        "mtp":        statistics.median(r["mtp_seq"] for r in rows),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=220,
                    help="episode length; must exceed the 15-frame window by a lot, "
                         "since only the post-eviction turns carry the signal")
    ap.add_argument("--max-tokens", type=int, default=64)
    args = ap.parse_args()

    missing = [p for p in SOURCES if not p.exists()]
    if missing:
        print(f"missing frames: {missing}")
        return 1
    if args.turns <= WINDOW + 20:
        print(f"--turns {args.turns} leaves too few post-eviction turns to measure")
        return 2

    frames = _frames(args.turns)
    arms = [
        ("zero (old)",   _evict_zero,      _real_evict_mtp),
        ("shift-only",   _real_evict_turn, _evict_mtp_noshift),
        ("turn-wise",    _real_evict_turn, _real_evict_mtp),
    ]

    results = {}
    for label, evict_turn, evict_mtp in arms:
        GraphExecutor.evict_oldest_turn = evict_turn
        GraphExecutor.evict_oldest_mtp  = evict_mtp
        print(f"\n=== {label}: {args.turns} turns, {WINDOW}-frame sliding window ===")
        rows = run_arm(label, frames, args.max_tokens)
        warm  = [r for r in rows if r["turn"] <= WINDOW]      # window still filling
        after = [r for r in rows if r["turn"] > WINDOW + 1]   # evicting every turn
        results[label] = (_agg(warm), _agg(after))
        a, b = results[label]
        print(f"  before eviction (turns 1-{WINDOW}):   accept={a['accept']:.3f}  "
              f"mtp_seq={a['mtp']:.0f}  steps/turn={a['steps_turn']:.2f}")
        print(f"  after  eviction (turns {WINDOW+2}-{args.turns}): accept={b['accept']:.3f}  "
              f"mtp_seq={b['mtp']:.0f}  steps/turn={b['steps_turn']:.2f}")
    GraphExecutor.evict_oldest_turn = _real_evict_turn
    GraphExecutor.evict_oldest_mtp  = _real_evict_mtp

    print(f"\n=== steady state, turns {WINDOW+2}-{args.turns} ===")
    print(f"{'policy':<14}{'mtp_seq':>9}{'accept':>9}{'tok/step':>10}"
          f"{'steps/turn':>12}{'decode ms':>11}")
    for label, (_, b) in results.items():
        print(f"{label:<14}{b['mtp']:>9.0f}{b['accept']:>9.3f}{b['tok_step']:>10.3f}"
              f"{b['steps_turn']:>12.2f}{b['decode_ms']:>11.1f}")

    base = results["zero (old)"][1]
    fix  = results["turn-wise"][1]
    ctl  = results["shift-only"][1]
    print(f"\n  turn-wise vs zero:        accept {base['accept']:.3f} -> {fix['accept']:.3f}, "
          f"decode {base['decode_ms']:.1f} -> {fix['decode_ms']:.1f} ms/turn "
          f"({fix['decode_ms'] - base['decode_ms']:+.1f})")
    print(f"  spin-back is worth:       accept {ctl['accept']:.3f} -> {fix['accept']:.3f} "
          f"over shift-only")
    if abs(fix["accept"] - ctl["accept"]) < 0.01:
        print("  [WARN] the spin-back changes nothing measurable — either the retained "
              "keys do not need it,\n         or it is not being applied. Do not claim it works.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
