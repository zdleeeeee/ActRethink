#!/usr/bin/env python3
"""A/B the MTP KV rollback (infer.MTP_ROLLBACK) on speculative acceptance.

Background
----------
On a rejected draft the main model rewinds its KV (`kv_seq -= (3 - k)` in
decode_step_spec4), but the MTP draft head does not: `_mtp_attn` advances mtp_seq
inside the captured graph with no counterpart.  The draft head therefore attends to
a cache that accumulates every rejected draft for the whole episode — mtp_seq peaked
at 6109 over a 57k-request logged run.  MTP_ROLLBACK=1 drops the entries that were
conditioned on rejected drafts.  Whether that actually helps acceptance is an
empirical question, hence this script.

MTP_ROLLBACK is read at call time inside decode_step_spec4 (not baked into a CUDA
graph), so both arms run in one process against one set of weights.  Arms are
interleaved in blocks so GPU clock drift cannot favour one of them.

    MAX_LEN=131072 TRAIN_LEN=131072 MODEL_PATH=/path/to/ckpt \
        python3 bench_decode_ab.py [--turns 60] [--blocks 4]

CAVEAT: this drives the two frames in test_data/screenshots/ on repeat, which is far
more predictable than live gameplay, so ABSOLUTE acceptance here runs high.  Only the
DELTA between arms is meaningful, and it should be confirmed on a real game run
before MTP_ROLLBACK is made the default.
"""
import argparse, base64, io, os, statistics, sys, time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import infer
import server
from server import _handle_chat, _do_reset, _state

SCREENSHOTS = [
    Path("test_data/screenshots/eval_find_car.png"),
    Path("test_data/screenshots/eval_pick_up_item.png"),
]


def _img_b64(path: Path) -> str:
    img = Image.open(path).convert("RGB").resize((1280, 720), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def run_arm(rollback: bool, turns: int, frames: list[str], sys_msg: dict, seed: int) -> dict:
    infer.MTP_ROLLBACK = rollback
    _do_reset()
    # Both arms of a block start from the same RNG state.  Replies still diverge once
    # acceptance differs, but pairing removes most of the run-to-run swing, which is
    # otherwise several times larger than the effect being measured.
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    stats = []
    for t in range(turns):
        user = {"role": "user", "content": [
            {"type": "image_url",
             "image_url": {"url": f"data:image/jpeg;base64,{frames[t % len(frames)]}"}}]}
        messages = [sys_msg] + list(_state.history) + [user]
        reply, extras = _handle_chat(messages, max_tokens=512)
        _state.history.append(user)
        _state.history.append({"role": "assistant", "content": reply})
        stats.append(extras)
    return {
        "accept":    statistics.mean(s["accept_rate"] for s in stats),
        "slots":     [statistics.mean(s["slot_accept_rates"][i] for s in stats) for i in range(3)],
        "tok_pass":  (statistics.mean(s["n_generated"] for s in stats)
                      / statistics.mean(s["n_steps"] / 3 for s in stats)),
        "iters":     statistics.mean(s["n_steps"] / 3 for s in stats),
        "decode_ms": statistics.mean(s["decode_ms"] for s in stats),
        "mtp_seq":   server._executor.mtp_seq.item(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns",  type=int, default=60, help="turns per arm per block")
    ap.add_argument("--blocks", type=int, default=4, help="interleaved A/B blocks")
    args = ap.parse_args()

    # Grow context the way the sawtooth eval does, and never reset mid-arm: the whole
    # point is whether MTP cache pollution compounds over an episode.
    server._context_scheme = "sawtooth"
    server._cycle_images   = 10 ** 9
    server._idle_secs      = 10 ** 9

    frames  = [_img_b64(p) for p in SCREENSHOTS]
    sys_msg = {"role": "system", "content": infer.SYSTEM_PROMPT}

    print(f"turns/arm/block={args.turns}  blocks={args.blocks}  "
          f"mtp_kv_len={server._executor.mtp_max_len}\n")
    runs = {False: [], True: []}
    for b in range(args.blocks):
        # Alternate which arm goes first so any within-block drift cancels too.
        order = (False, True) if b % 2 == 0 else (True, False)
        for rollback in order:
            t0 = time.perf_counter()
            r = run_arm(rollback, args.turns, frames, sys_msg, seed=1000 + b)
            runs[rollback].append(r)
            print(f"  block {b} rollback={int(rollback)}  accept={r['accept']:.3f}  "
                  f"slots=[{'/'.join(f'{v:.2f}' for v in r['slots'])}]  "
                  f"tok/pass={r['tok_pass']:.3f}  iters/turn={r['iters']:.2f}  "
                  f"decode={r['decode_ms']:.1f}ms  ({time.perf_counter()-t0:.0f}s)")

    def _stderr(xs):
        return statistics.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else 0.0

    print()
    print(f"{'metric':<14s} {'rollback=0':>12s} {'rollback=1':>12s} "
          f"{'delta':>10s} {'paired mean±se':>18s}")
    for key, label, fmt in (("accept", "accept_rate", "{:.4f}"),
                            ("tok_pass", "tokens/pass", "{:.4f}"),
                            ("iters", "iters/turn", "{:.3f}"),
                            ("decode_ms", "decode_ms", "{:.2f}")):
        xa = [r[key] for r in runs[False]]
        xb = [r[key] for r in runs[True]]
        a, b = statistics.mean(xa), statistics.mean(xb)
        pairs = [y - x for x, y in zip(xa, xb)]
        print(f"{label:<14s} {fmt.format(a):>12s} {fmt.format(b):>12s} "
              f"{(b - a) / a * 100:>9.2f}% {statistics.mean(pairs):>10.3f}±{_stderr(pairs):<7.3f}")
    for i in range(3):
        xa = [r["slots"][i] for r in runs[False]]
        xb = [r["slots"][i] for r in runs[True]]
        a, b = statistics.mean(xa), statistics.mean(xb)
        pairs = [y - x for x, y in zip(xa, xb)]
        print(f"{'slot' + str(i):<14s} {a:>12.4f} {b:>12.4f} "
              f"{(b - a) / max(a, 1e-9) * 100:>9.2f}% {statistics.mean(pairs):>10.3f}±{_stderr(pairs):<7.3f}")
    print("\nA delta is only believable if it is a couple of standard errors clear of zero.")

    print("\nCAVEAT: two frames on repeat inflates absolute acceptance — only the delta "
          "is meaningful.\nConfirm on a live game run before flipping the default.")


if __name__ == "__main__":
    main()
