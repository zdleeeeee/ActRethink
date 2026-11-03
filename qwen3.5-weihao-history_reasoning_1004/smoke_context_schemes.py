"""Pre-flight for the three context-scheme arms, without the game.

The pause-task eval costs hours of real playtime per arm, and a misconfigured
server only shows up as a bad success rate afterwards.  This drives the exact
code path `chat_completions` takes — assemble `sys + _state.history + [frame]`,
`_handle_chat`, `_record_history`, `_advance_context_window` — for each arm and
asserts the per-scheme behaviour *and* the KV/M-RoPE accounting invariants that
test_server.py checks on the sliding path only.

    streaming@15   --context-scheme sliding  --max-context-images 15
    sawtooth@30    --context-scheme sawtooth --cycle-images 30
    recompute@15   --stateless               --max-context-images 15

Run:  MODEL_PATH=... MAX_LEN=131072 TRAIN_LEN=131072 python3 smoke_context_schemes.py
"""
import base64, io, sys, time
from pathlib import Path

from PIL import Image
import torch

import server
from server import _handle_chat, _record_history, _advance_context_window, _do_reset, _state, _executor

# The real evaluation system prompt — its length sets system_prefix (1332 tokens in
# the eval logs), which is the part eviction must never touch.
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
elif _PROMPT_TXT.exists():
    SYSTEM = _PROMPT_TXT.read_text(encoding="utf-8").rstrip("\n").replace(
        "<thinking_mode>", "Instant").replace("<instruction>", "前往蒙德城喷泉")
else:                                      # keep the script runnable without either
    SYSTEM = "You are a video game AI agent. Output the next action."
    print(f"[warn] {_PROMPT_PY} not found — using a short stand-in system prompt")

FRAMES = [Path("test_data/screenshots/eval_find_car.png"),
          Path("test_data/screenshots/eval_pick_up_item.png"),
          Path("demo.jpeg")]


def _frame_b64(path: Path) -> str:
    """One 1280x720 frame, encoded the way the eval client encodes them."""
    buf = io.BytesIO()
    Image.open(path).convert("RGB").resize((1280, 720), Image.LANCZOS).save(
        buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def _user_msg(b64: str) -> dict:
    return {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}


def _check_invariants(turn: int, ex: dict, kv_before: int, kv_after: int) -> None:
    """The accounting must close in both token and M-RoPE space, every turn.

    A turn_rope_counts entry that does not match what was encoded silently
    corrupts every key the next eviction spins back, so it is checked separately
    rather than inferred from the token count.
    """
    if not ex["n_evicted"]:
        expected = ex["n_prefill_tok"] + ex["n_generated"] - int(ex["tail_unbacked"])
        assert kv_after - kv_before == expected, (
            f"turn {turn}: cache grew {kv_after - kv_before}, expected {expected}")
    booked = _state.system_prefix + sum(_state.turn_kv_counts)
    assert booked == _state.req.pos, (
        f"turn {turn}: turn_kv_counts sum to {booked} but req.pos is {_state.req.pos}")
    assert _state.req.pos == kv_after, (
        f"turn {turn}: req.pos {_state.req.pos} != kv_seq {kv_after}")
    booked_rope = _state.system_prefix + sum(_state.turn_rope_counts)
    assert booked_rope == _state.req.rope_pos, (
        f"turn {turn}: turn_rope_counts sum to {booked_rope} but req.rope_pos "
        f"is {_state.req.rope_pos}")
    # The MTP book drives eviction of the draft cache, so it has to match what the
    # cache actually holds — an entry over- or under-counted here shifts the draft
    # cache by that much on the next eviction, silently and for ever.  No system
    # prefix: the MTP cache summarises draft steps, not prompt tokens.
    booked_mtp = sum(_state.turn_mtp_counts)
    assert booked_mtp == _executor.mtp_seq.item(), (
        f"turn {turn}: turn_mtp_counts sum to {booked_mtp} but mtp_seq is "
        f"{_executor.mtp_seq.item()} (counts={list(_state.turn_mtp_counts)})")
    assert len(_state.turn_mtp_counts) == len(_state.turn_kv_counts), (
        f"turn {turn}: {len(_state.turn_mtp_counts)} MTP turns booked against "
        f"{len(_state.turn_kv_counts)} KV turns — the books have desynced")
    assert _state.req.rope_pos < _state.req.pos, (
        f"turn {turn}: rope_pos {_state.req.rope_pos} not below req.pos {_state.req.pos} "
        f"— image positions are not being compressed")


def run_arm(label: str, *, scheme: str, cycle_images: int, max_context_images: int,
            stateless: bool, n_turns: int, max_tokens: int = 64) -> list[dict]:
    """Drive n_turns through the route's exact sequence and return per-turn rows."""
    server._context_scheme     = scheme
    server._cycle_images       = cycle_images
    server._max_context_images = max_context_images
    server._stateless          = stateless
    server._idle_secs          = 1e9          # isolate the scheme from the idle reset
    server._force_thinking_steps = -1

    _do_reset(source="api")
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    frames = [_frame_b64(p) for p in FRAMES]
    sys_msg = {"role": "system", "content": SYSTEM}

    print(f"\n=== {label} ===")
    rows = []
    for turn in range(1, n_turns + 1):
        cur_user = _user_msg(frames[turn % len(frames)])
        # The route assembles from server-owned history; the client sends one frame.
        messages = [sys_msg] + [dict(m) for m in _state.history] + [dict(cur_user)]

        t0 = time.perf_counter()
        reply, ex = _handle_chat(messages, max_tokens=max_tokens)
        total_ms  = (time.perf_counter() - t0) * 1000
        kv_after  = _executor.kv_seq.item()
        # _run_turn captures its baseline *after* any reset, which is the only
        # correct one on the recompute arm: --stateless zeroes the cache inside
        # _handle_chat, so a baseline read before the call measures the old episode.
        kv_before = ex["kv_before"]

        _record_history(cur_user, reply)
        turn_idx = _state.episode_turns
        # Check before advancing: a sawtooth boundary zeroes req.pos and the books,
        # so the accounting can only be verified against the state the turn left.
        _check_invariants(turn, ex, kv_before, kv_after)
        rope_pos     = _state.req.rope_pos          # snapshot: the boundary zeroes these
        cached_turns = len(_state.turn_kv_counts)
        cycle_reset  = _advance_context_window()

        rows.append({
            "turn": turn, "episode_turn": turn_idx, "cycle_reset": cycle_reset,
            "cold_start": ex["cold_start"], "n_evicted": ex["n_evicted"],
            "n_prefill_tok": ex["n_prefill_tok"], "n_generated": ex["n_generated"],
            "kv_after": kv_after, "rope_pos": rope_pos,
            "mtp_seq": _executor.mtp_seq.item(),
            "accept": ex.get("accept_rate", float("nan")),
            "cached_turns": cached_turns,
            "history_pairs": len(_state.history) // 2,
            "prefill_ms": ex["prefill_ms"], "decode_ms": ex["decode_ms"],
            "total_ms": round(total_ms, 1),
        })
        print(f"  turn {turn:>3}  kv={kv_after:>6}  mtp={rows[-1]['mtp_seq']:>5}  "
              f"acc={rows[-1]['accept']:.2f}  "
              f"prefill={ex['n_prefill_tok']:>5}tok  cached={cached_turns:>2}  "
              f"hist={len(_state.history)//2:>2}  "
              f"{'[cold]' if ex['cold_start'] else '      '}"
              f"{'[evict]' if ex['n_evicted'] else '       '}"
              f"{'[CYCLE]' if cycle_reset else '       '}  "
              f"{total_ms:>7.1f}ms  {reply[:40]!r}")
    return rows


def check_streaming(rows: list[dict], window: int) -> None:
    """Steady state: the window holds `window` turns and one is evicted per turn."""
    steady = [r for r in rows if r["turn"] > window + 1]
    assert steady, "not enough turns to reach steady state"
    for r in steady:
        assert r["cached_turns"] == window, (
            f"turn {r['turn']}: cached_turns={r['cached_turns']}, want {window}")
        assert r["n_evicted"] == 1, (
            f"turn {r['turn']}: n_evicted={r['n_evicted']}, want 1 in steady state")
        assert not r["cold_start"], f"turn {r['turn']}: unexpected cold start"
    # Depth must plateau — that is the whole point of the scheme, and it is what
    # the RoPE spin-back at eviction exists to make safe.
    span = max(r["kv_after"] for r in steady) - min(r["kv_after"] for r in steady)
    assert span < 4000, f"kv depth still moving by {span} tokens in steady state"
    print(f"  OK  steady at {steady[-1]['cached_turns']} turns, "
          f"kv≈{steady[-1]['kv_after']}, depth span {span} tok over {len(steady)} turns")


def check_sawtooth(rows: list[dict], cycle: int) -> None:
    """Context grows 1..cycle, then a hard reset; eviction never fires."""
    resets = [r["turn"] for r in rows if r["cycle_reset"]]
    assert resets, f"no cycle boundary in {len(rows)} turns (cycle_images={cycle})"
    assert resets[0] == cycle, f"first cycle reset at turn {resets[0]}, want {cycle}"
    for r in rows:
        assert r["n_evicted"] == 0, (
            f"turn {r['turn']}: sawtooth evicted {r['n_evicted']} — KV should never "
            f"outlive a cycle, so RoPE spin-back must never fire here")
    after = [r for r in rows if r["turn"] == resets[0] + 1]
    if after:
        assert after[0]["cold_start"], "turn after the cycle boundary did not cold-start"
        assert after[0]["cached_turns"] == 1, (
            f"after the boundary cached_turns={after[0]['cached_turns']}, want 1")
    peak = max(r["kv_after"] for r in rows)
    print(f"  OK  cycle boundary at turn {resets[0]}, peak kv={peak}, no eviction")


def check_recompute(rows: list[dict], window: int) -> None:
    """Every turn rebuilds the cache from the retained history."""
    for r in rows:
        assert r["cold_start"], f"turn {r['turn']}: recompute arm did not cold-start"
        assert r["cached_turns"] == 1, (
            f"turn {r['turn']}: cached_turns={r['cached_turns']} after a stateless "
            f"reset, want 1")
    steady = [r for r in rows if r["turn"] > window + 1]
    assert steady, "not enough turns to reach steady state"
    for r in steady:
        assert r["history_pairs"] == window - 1, (
            f"turn {r['turn']}: history_pairs={r['history_pairs']}, "
            f"want {window - 1} ({window} images including the current frame)")
    span = max(r["n_prefill_tok"] for r in steady) - min(r["n_prefill_tok"] for r in steady)
    assert span < 2000, f"prefill size still moving by {span} tokens in steady state"
    print(f"  OK  re-prefills {steady[-1]['n_prefill_tok']} tok/turn from "
          f"{steady[-1]['history_pairs']} stored turns + the current frame")


def main() -> int:
    missing = [p for p in FRAMES if not p.exists()]
    if missing:
        print(f"missing frames: {missing}")
        return 1

    summary = []
    for label, kw, check in [
        ("streaming@15  (--context-scheme sliding  --max-context-images 15)",
         dict(scheme="sliding", cycle_images=30, max_context_images=15,
              stateless=False, n_turns=22), lambda r: check_streaming(r, 15)),
        ("sawtooth@30   (--context-scheme sawtooth --cycle-images 30)",
         dict(scheme="sawtooth", cycle_images=30, max_context_images=15,
              stateless=False, n_turns=33), lambda r: check_sawtooth(r, 30)),
        ("recompute@15  (--stateless --max-context-images 15)",
         dict(scheme="sliding", cycle_images=30, max_context_images=15,
              stateless=True, n_turns=20), lambda r: check_recompute(r, 15)),
    ]:
        rows = run_arm(label, **kw)
        check(rows)
        steady = rows[len(rows) // 2:]
        summary.append((label.split()[0], rows[-1]["kv_after"],
                        sum(r["n_prefill_tok"] for r in steady) / len(steady),
                        sum(r["prefill_ms"] for r in steady) / len(steady),
                        sum(r["decode_ms"] for r in steady) / len(steady),
                        sum(r["total_ms"] for r in steady) / len(steady)))

    print("\n=== steady-state cost per arm (idle GPU, 3-frame loop — indicative only) ===")
    print(f"{'arm':<14}{'kv end':>8}{'prefill tok':>13}{'prefill ms':>12}"
          f"{'decode ms':>11}{'total ms':>10}")
    for name, kv, ptok, pms, dms, tms in summary:
        print(f"{name:<14}{kv:>8}{ptok:>13.0f}{pms:>12.1f}{dms:>11.1f}{tms:>10.1f}")
    print("\nall arms OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
