"""Does incremental KV reproduce what a clean re-prefill of the same context gives?

recompute@15 re-prefills its whole 15-frame history every turn, so it is a cold
prefill by construction and is the reference the other two arms are measured
against.  streaming@15 reuses KV across turns and evicts the oldest turn each
step, which shifts the GQA buffers and spins every retained key back by the
evicted turn's M-RoPE span.  sawtooth@30 reuses KV but never evicts, so it
isolates plain incremental-prefill numerics from the damage eviction can do:
if sawtooth drifts too, the cause is not eviction.

Method, two passes over one episode so the contexts are identical:

  pass 1  run the arm normally and record, for every turn, the server-owned
          history as it stood before the turn, the frame, and the prefill's
          last-position logits (the distribution the first token is drawn from)
  pass 2  for each of those turns, reset, restore that exact history, and
          re-prefill it cold — same logical context, no reuse — and take the
          same logits

Reported in the units the Qwen3.5 migration was accepted on (progress.md,
"Step 17"): top-1 agreement and KL against the reference, where that migration
measured top1 0.955 / KL 0.006 against the HF oracle.

Run:  MODEL_PATH=... MAX_LEN=131072 TRAIN_LEN=131072 python3 drift_vs_recompute.py
"""
import argparse, base64, io, statistics, sys
from pathlib import Path

from PIL import Image
import torch

import server
from server import _handle_chat, _record_history, _advance_context_window, _do_reset, _state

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

# Captured out of _sample_first_token: the logits the turn's first token is drawn
# from, i.e. the model's whole opinion at the end of prefill.  Comparing sampled
# replies instead would measure the sampler's noise, which is far larger than the
# effect being looked for.
_captured: list[torch.Tensor] = []
_real_sample_first_token = server._sample_first_token


def _capturing_sample_first_token(logits, *a, **kw):
    _captured.append(logits[0, -1].detach().float().clone())
    return _real_sample_first_token(logits, *a, **kw)


def _frames(n: int) -> list[str]:
    """n distinct 1280x720 frames, deterministically cropped from the sources.

    A repeating 3-frame loop builds a context that is nearly self-similar, which
    would flatter any scheme that drops parts of it.  The crop walk keeps every
    turn's frame different.
    """
    out = []
    for i in range(n):
        src = Image.open(SOURCES[i % len(SOURCES)]).convert("RGB")
        w, h = src.size
        # Deterministic walk over crop windows: 85-100% of the frame, panning.
        f  = 0.85 + 0.15 * ((i * 7) % 11) / 10.0
        cw, ch = int(w * f), int(h * f)
        x  = int((w - cw) * ((i * 5) % 7) / 6.0)
        y  = int((h - ch) * ((i * 3) % 5) / 4.0)
        buf = io.BytesIO()
        src.crop((x, y, x + cw, y + ch)).resize((1280, 720), Image.LANCZOS).save(
            buf, format="JPEG", quality=90)
        out.append(base64.b64encode(buf.getvalue()).decode())
    return out


def _user_msg(b64: str) -> dict:
    return {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}


def _configure(scheme: str, cycle_images: int, max_context_images: int, stateless: bool):
    server._context_scheme       = scheme
    server._cycle_images         = cycle_images
    server._max_context_images   = max_context_images
    server._stateless            = stateless
    server._idle_secs            = 1e9
    server._force_thinking_steps = -1


def run_pass1(label: str, frames: list[str], *, scheme: str, cycle_images: int,
              max_context_images: int, stateless: bool, max_tokens: int) -> list[dict]:
    """Run the arm and record each turn's context and prefill logits."""
    _configure(scheme, cycle_images, max_context_images, stateless)
    _do_reset(source="api")
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    sys_msg = {"role": "system", "content": SYSTEM}

    turns = []
    for i, b64 in enumerate(frames, 1):
        cur_user = _user_msg(b64)
        history  = [dict(m) for m in _state.history]      # context as the turn saw it
        messages = [sys_msg] + [dict(m) for m in history] + [dict(cur_user)]

        _captured.clear()
        reply, ex = _handle_chat(messages, max_tokens=max_tokens)
        assert len(_captured) == 1, (
            f"{label} turn {i}: captured {len(_captured)} prefills, expected 1 — a "
            f"retry (KV overflow, system-prompt change) makes the logits ambiguous")
        turns.append({"turn": i, "history": history, "cur_user": cur_user,
                      "logits": _captured[0], "n_evicted": ex["n_evicted"],
                      "cold_start": ex["cold_start"], "kv": ex["kv_before"]})

        _record_history(cur_user, reply)
        _advance_context_window()
    return turns


def run_pass2(turns: list[dict], max_tokens: int) -> list[torch.Tensor]:
    """Re-prefill each recorded context cold.  No reuse, no eviction, no spin-back."""
    _configure("sliding", 30, 10 ** 9, False)   # window large enough never to trim
    sys_msg = {"role": "system", "content": SYSTEM}
    refs = []
    for t in turns:
        _do_reset(source="api")                 # clears history too — restore it after
        _state.history = [dict(m) for m in t["history"]]
        messages = [sys_msg] + [dict(m) for m in t["history"]] + [dict(t["cur_user"])]
        _captured.clear()
        _handle_chat(messages, max_tokens=max_tokens)
        assert len(_captured) == 1, f"turn {t['turn']}: reference prefill retried"
        refs.append(_captured[0])
    return refs


def compare(arm_logits: torch.Tensor, ref_logits: torch.Tensor) -> dict:
    """KL(reference || arm) in nats, plus what the disagreement costs in practice."""
    p = torch.softmax(ref_logits, dim=-1)       # the distribution we want
    q = torch.softmax(arm_logits, dim=-1)       # the one the arm produced
    kl = torch.sum(p * (torch.log(p + 1e-12) - torch.log(q + 1e-12))).item()
    ref_top = int(ref_logits.argmax())
    arm_top = int(arm_logits.argmax())
    # Where the reference's own choice ranks under the arm — a top-1 flip between
    # two near-tied tokens is harmless, one that buries it is not.
    rank = int((arm_logits > arm_logits[ref_top]).sum()) + 1
    return {"kl": kl, "agree": ref_top == arm_top, "ref_top": ref_top,
            "arm_top": arm_top, "ref_top_rank_in_arm": rank,
            "p_ref_top": p[ref_top].item(), "q_ref_top": q[ref_top].item()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=30,
                    help="episode length; needs to exceed 15 for streaming to evict")
    ap.add_argument("--max-tokens", type=int, default=32)
    args = ap.parse_args()

    missing = [p for p in SOURCES if not p.exists()]
    if missing:
        print(f"missing frames: {missing}")
        return 1

    server._sample_first_token = _capturing_sample_first_token
    frames = _frames(args.turns)

    arms = [
        ("streaming@15", dict(scheme="sliding",  cycle_images=30, max_context_images=15,
                              stateless=False)),
        ("sawtooth@30",  dict(scheme="sawtooth", cycle_images=30, max_context_images=15,
                              stateless=False)),
        ("recompute@15", dict(scheme="sliding",  cycle_images=30, max_context_images=15,
                              stateless=True)),
    ]

    results = {}
    for label, kw in arms:
        print(f"\n=== {label}: running the arm ===")
        turns = run_pass1(label, frames, max_tokens=args.max_tokens, **kw)
        print(f"=== {label}: re-prefilling {len(turns)} contexts cold ===")
        refs  = run_pass2(turns, max_tokens=args.max_tokens)

        rows = []
        for t, ref in zip(turns, refs):
            row = compare(t["logits"], ref)
            row.update(turn=t["turn"], n_evicted=t["n_evicted"], kv=t["kv"])
            rows.append(row)
        results[label] = rows

        for r in rows:
            flag = "" if r["agree"] else f"  <-- top-1 flip, ref choice at rank {r['ref_top_rank_in_arm']}"
            print(f"  turn {r['turn']:>3}  kv={r['kv']:>6}  evict={r['n_evicted']}  "
                  f"KL={r['kl']:.5f}  p(ref_top)={r['p_ref_top']:.3f} -> "
                  f"q={r['q_ref_top']:.3f}{flag}")

    print("\n=== drift against a cold re-prefill of the same context ===")
    print(f"{'arm':<14}{'turns':>7}{'top-1':>9}{'KL mean':>11}{'KL p50':>10}"
          f"{'KL max':>10}{'evictions':>11}")
    for label, rows in results.items():
        kls = [r["kl"] for r in rows]
        agree = sum(r["agree"] for r in rows) / len(rows)
        print(f"{label:<14}{len(rows):>7}{agree:>9.3f}{statistics.mean(kls):>11.5f}"
              f"{statistics.median(kls):>10.5f}{max(kls):>10.5f}"
              f"{sum(r['n_evicted'] for r in rows):>11}")
    print("\nrecompute@15 is a cold prefill by construction: its row is the harness's\n"
          "own noise floor, and the other two are only meaningful against it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
