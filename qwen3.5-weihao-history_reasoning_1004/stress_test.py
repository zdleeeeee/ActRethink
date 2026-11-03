"""
Long-running stress test for server.py.

Drives the server over HTTP across five scenarios designed to surface
durability failures:

  1. Bounded-KV invariant     — many turns with sliding window; kv_seq
                                must stay within [system_prefix + W * max_turn_kv].
  2. req.pos past max_len     — window=1 eviction keeps kv_fill bounded even
                                as req.pos grows past max_len; server must
                                never return 507 in this scenario.
  3. Reset cycle durability   — N cycles of (K turns + /reset); turn-1
                                reply must be identical every cycle.
  4. Latency stability        — 200 turns with window=5; p99 must stay
                                within 4× of the median.
  5. Genuine KV overflow      — send the full growing history (no window trim)
                                until the buffer is genuinely exhausted;
                                server must return 507, then recover after /reset.

Usage:
    python server.py &
    python stress_test.py [--base-url http://localhost:8000] [--quick]
"""

import argparse
import base64
import io
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image
import infer
SYSTEM_PROMPT = infer.SYSTEM_PROMPT

# ── config ─────────────────────────────────────────────────────────────────────

SCREENSHOTS = [
    Path("test_data/screenshots/eval_find_car.png"),
    Path("test_data/screenshots/eval_pick_up_item.png"),
]

# Each game-agent user turn is image-only — no text — matching training format.
# Images are resized to 1280×720 to match training resolution.
# KV cost per turn: ~890 image tokens + ~10 framing tokens + ~30 reply + 2 close = ~930 tokens.
TOKENS_PER_TURN = 950   # conservative estimate for ceiling assertions

MAX_TOKENS = 32   # keep short so each turn is fast

# ── HTTP helpers ───────────────────────────────────────────────────────────────

def _post(base_url: str, path: str, payload: dict | None = None, timeout: float = 120.0) -> dict:
    url  = base_url.rstrip("/") + path
    data = json.dumps(payload).encode() if payload else b""
    req  = urllib.request.Request(url, data=data,
                                  headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        return {"_http_error": exc.code, "_body": body}


def _get(base_url: str, path: str) -> dict:
    url = base_url.rstrip("/") + path
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read())


def _reset(base_url: str):
    _post(base_url, "/reset")


def _health(base_url: str) -> dict:
    return _get(base_url, "/health")


def _img_b64(path: Path) -> str:
    buf = io.BytesIO()
    Image.open(path).convert("RGB").resize((1280, 720)).save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


# ── turn builder ───────────────────────────────────────────────────────────────

_IMG_CACHE: dict[Path, str] = {}

def _cached_b64(path: Path) -> str:
    if path not in _IMG_CACHE:
        _IMG_CACHE[path] = _img_b64(path)
    return _IMG_CACHE[path]


def _user_msg(turn_idx: int) -> dict:
    """Image-only user turn — matches the SFT training data format."""
    img = _cached_b64(SCREENSHOTS[turn_idx % len(SCREENSHOTS)])
    return {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}},
        ],
    }


def _complete(base_url: str, messages: list[dict]) -> tuple[str | None, float, int | None]:
    """Returns (reply, latency_s, http_status_or_None_on_success)."""
    t0   = time.perf_counter()
    resp = _post(base_url, "/v1/chat/completions", {
        "model":                "qwen3.5",
        "messages":             messages,
        "max_completion_tokens": MAX_TOKENS,
        "temperature":          0.0,
        "stream":               False,
    })
    latency = time.perf_counter() - t0
    if "_http_error" in resp:
        return None, latency, resp["_http_error"]
    try:
        reply = resp["choices"][0]["message"]["content"]
        return reply, latency, None
    except (KeyError, IndexError):
        return None, latency, -1


# ── test helpers ───────────────────────────────────────────────────────────────

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

def _check(condition: bool, msg: str) -> bool:
    tag = PASS if condition else FAIL
    print(f"  [{tag}] {msg}")
    return condition


# ── scenario 1: bounded KV invariant ──────────────────────────────────────────

def test_bounded_kv(base_url: str, n_turns: int, window: int) -> bool:
    print(f"\n=== Scenario 1: bounded KV ({n_turns} turns, window={window}) ===")
    _reset(base_url)

    sys_msg  = {"role": "system", "content": SYSTEM_PROMPT}
    history  = []   # list of (user_msg, asst_msg)
    kv_seqs  = []
    failures = 0

    for i in range(n_turns):
        u_msg     = _user_msg(i)
        hist_win  = history[-window:]
        flat_hist = [m for pair in hist_win for m in pair]
        messages  = [sys_msg] + flat_hist + [u_msg]

        reply, latency, err = _complete(base_url, messages)
        h  = _health(base_url)
        kv = h.get("kv_seq", -1)
        kv_seqs.append(kv)

        if err:
            print(f"  turn {i+1:>4}: HTTP {err} — UNEXPECTED")
            failures += 1
            break

        history.append((u_msg, {"role": "assistant", "content": reply}))

        evicted = len(history) - 1 > window
        print(
            f"  turn {i+1:>4}: kv={kv:>5}  cached={h.get('cached_turns',0):>2}  "
            f"{'[evict]' if evicted else '       '}  {latency*1000:6.0f}ms  "
            f"{(reply or '')[:60]}"
        )
        sys.stdout.flush()

    if not kv_seqs:
        return False

    kv_max  = max(kv_seqs[-max(1, n_turns // 4):])   # last quarter (steady-state)
    h_final = _health(base_url)
    ceiling = h_final.get("system_prefix", 450) + (window + 1) * TOKENS_PER_TURN
    ok  = _check(failures == 0,      "no unexpected errors")
    ok &= _check(kv_max <= ceiling,  f"kv_seq bounded: max={kv_max} ≤ ceiling={ceiling}")
    ok &= _check(all(k > 0 for k in kv_seqs), "kv_seq always positive")
    return ok


# ── scenario 2: req.pos grows past max_len with window=1 ─────────────────────

def test_pos_past_max_len(base_url: str, n_turns: int) -> bool:
    """
    With window=1 the client trims history every turn, so kv_fill stays
    bounded at ~2 * avg_turn_tokens regardless of how large req.pos gets.
    The server must never return 507.  We run enough turns that req.pos
    would have crossed max_len under the old (broken) positional check.
    """
    h0      = _health(base_url)
    max_len = h0.get("max_len", 32768)
    # With ~TOKENS_PER_TURN per turn and window=1, req.pos grows linearly.
    # Self-size to guarantee req.pos > max_len in full mode.
    turns_needed = n_turns if n_turns > 0 else max_len // TOKENS_PER_TURN + 5
    print(f"\n=== Scenario 2: req.pos past max_len (window=1, {turns_needed} turns, max_len={max_len}) ===")
    _reset(base_url)

    sys_msg  = {"role": "system", "content": SYSTEM_PROMPT}
    history  = []
    n_ok     = 0
    kv_seqs  = []

    for i in range(turns_needed):
        u_msg     = _user_msg(i)
        hist_win  = history[-1:]
        flat_hist = [m for pair in hist_win for m in pair]
        messages  = [sys_msg] + flat_hist + [u_msg]

        reply, latency, err = _complete(base_url, messages)
        h  = _health(base_url)
        kv = h.get("kv_seq", -1)
        kv_seqs.append(kv)

        if err:
            print(f"  turn {i+1:>4}: unexpected HTTP {err} after {n_ok} good turns — FAIL")
            break

        n_ok += 1
        if i < 5 or (i + 1) % 10 == 0:
            print(
                f"  turn {i+1:>4}: kv={kv:>5}  req_pos={h.get('req_pos','?'):>7}  "
                f"{latency*1000:6.0f}ms  {(reply or '')[:40]}"
            )
        history.append((u_msg, {"role": "assistant", "content": reply}))
        sys.stdout.flush()

    ok      = _check(n_ok == turns_needed, f"all {turns_needed} turns succeeded — no 507 from pos overflow")
    kv_max  = max(kv_seqs) if kv_seqs else 0
    ceiling = h0.get("system_prefix", 450) + 3 * TOKENS_PER_TURN
    ok &= _check(kv_max <= ceiling, f"kv_seq bounded: max={kv_max} ≤ ceiling={ceiling}")
    return ok


# ── scenario 3: reset cycle durability ────────────────────────────────────────

def test_reset_cycles(base_url: str, n_cycles: int, turns_per_cycle: int) -> bool:
    print(f"\n=== Scenario 3: reset durability ({n_cycles} cycles × {turns_per_cycle} turns) ===")

    sys_msg            = {"role": "system", "content": SYSTEM_PROMPT}
    first_turn_replies = []

    for cycle in range(n_cycles):
        _reset(base_url)
        h = _health(base_url)
        if h.get("kv_seq") != 0:
            print(f"  cycle {cycle+1}: kv_seq not zero after reset — FAIL")
            return False

        history = []
        for i in range(turns_per_cycle):
            u_msg     = _user_msg(i)
            hist_win  = history[-3:]
            flat_hist = [m for pair in hist_win for m in pair]
            messages  = [sys_msg] + flat_hist + [u_msg]
            reply, _, err = _complete(base_url, messages)
            if err:
                print(f"  cycle {cycle+1} turn {i+1}: HTTP {err} — FAIL")
                return False
            if i == 0:
                first_turn_replies.append(reply)
            history.append((u_msg, {"role": "assistant", "content": reply}))

        if (cycle + 1) % max(1, n_cycles // 5) == 0:
            print(f"  cycle {cycle+1}/{n_cycles} complete, kv={_health(base_url).get('kv_seq')}")
        sys.stdout.flush()

    ok = _check(True, f"all {n_cycles} cycles completed without crash")
    unique_replies = set(first_turn_replies)
    ok &= _check(len(unique_replies) == 1,
                 f"turn-1 reply identical across all cycles ({len(unique_replies)} unique)")
    return ok


# ── scenario 4: latency stability ─────────────────────────────────────────────

def test_latency_stability(base_url: str, n_turns: int, window: int) -> bool:
    print(f"\n=== Scenario 4: latency stability ({n_turns} turns, window={window}) ===")
    _reset(base_url)

    sys_msg   = {"role": "system", "content": SYSTEM_PROMPT}
    history   = []
    latencies = []

    for i in range(n_turns):
        u_msg     = _user_msg(i)
        hist_win  = history[-window:]
        flat_hist = [m for pair in hist_win for m in pair]
        messages  = [sys_msg] + flat_hist + [u_msg]

        reply, latency, err = _complete(base_url, messages)
        if err:
            print(f"  turn {i+1}: HTTP {err} — stopping")
            break

        latencies.append(latency)
        history.append((u_msg, {"role": "assistant", "content": reply}))

        if (i + 1) % 10 == 0:
            w = latencies[-10:]
            print(
                f"  turns {i-8:>3}–{i+1}: "
                f"p50={statistics.median(w)*1000:.0f}ms  "
                f"p95={sorted(w)[int(0.95*len(w))]*1000:.0f}ms  "
                f"max={max(w)*1000:.0f}ms"
            )
        sys.stdout.flush()

    if len(latencies) < 10:
        return _check(False, "not enough data points")

    p50  = statistics.median(latencies)
    p99  = sorted(latencies)[int(0.99 * len(latencies))]
    lmax = max(latencies)
    print(f"\n  Overall: p50={p50*1000:.0f}ms  p99={p99*1000:.0f}ms  max={lmax*1000:.0f}ms")

    ok  = _check(p99  < p50 * 4,  f"p99 ({p99*1000:.0f}ms) < 4× p50 ({p50*1000:.0f}ms)")
    ok &= _check(lmax < p50 * 8,  f"max ({lmax*1000:.0f}ms) < 8× p50 ({p50*1000:.0f}ms)")
    return ok


# ── scenario 5: genuine KV overflow (no history trim) ─────────────────────────

def test_genuine_overflow(base_url: str, max_turns: int) -> bool:
    """
    Send the full growing history on every turn (no sliding window).
    kv_fill grows monotonically until the buffer is genuinely exhausted.
    The server must return 507 with a kv_fill-based message, then recover
    cleanly after /reset.
    """
    print(f"\n=== Scenario 5: genuine KV overflow (no window, up to {max_turns} turns) ===")
    _reset(base_url)

    sys_msg  = {"role": "system", "content": SYSTEM_PROMPT}
    history  = []
    hit_507  = False
    n_ok     = 0

    for i in range(max_turns):
        u_msg     = _user_msg(i)
        flat_hist = [m for pair in history for m in pair]
        messages  = [sys_msg] + flat_hist + [u_msg]

        reply, latency, err = _complete(base_url, messages)
        h = _health(base_url)

        if err == 507:
            print(f"  turn {i+1:>4}: 507 after {n_ok} turns — expected genuine overflow")
            hit_507 = True
            break
        elif err:
            print(f"  turn {i+1:>4}: unexpected HTTP {err} — FAIL")
            break

        n_ok += 1
        kv = h.get("kv_seq", "?")
        if i < 5 or (i + 1) % 5 == 0:
            print(
                f"  turn {i+1:>4}: kv={kv:>5}  req_pos={h.get('req_pos','?'):>7}  "
                f"{latency*1000:6.0f}ms  {(reply or '')[:50]}"
            )
        history.append((u_msg, {"role": "assistant", "content": reply}))
        sys.stdout.flush()

    ok  = _check(hit_507, f"server returned 507 when KV buffer genuinely full (after {n_ok} turns)")
    ok &= _check(n_ok >= 2, f"at least 2 successful turns before overflow (got {n_ok})")

    # Verify server recovers cleanly after /reset
    _reset(base_url)
    h_after = _health(base_url)
    ok &= _check(h_after.get("kv_seq") == 0,      "kv_seq=0 after reset")
    ok &= _check(h_after.get("cached_turns") == 0, "cached_turns=0 after reset")

    reply, _, err = _complete(base_url, [sys_msg, _user_msg(0)])
    ok &= _check(err is None and bool(reply), "first turn succeeds after recovery reset")
    return ok


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--quick", action="store_true",
                        help="Smaller turn counts for a fast sanity check")
    args = parser.parse_args()

    try:
        h = _health(args.base_url)
        print(f"Server reachable: kv_seq={h.get('kv_seq')}  max_len={h.get('max_len')}")
    except Exception as exc:
        sys.exit(f"Cannot reach server at {args.base_url}: {exc}")

    if args.quick:
        # s2_turns=20: smoke test (req.pos won't cross max_len but checks no crash)
        s1_turns, s2_turns, s3_cycles, s3_per, s4_turns, s5_max = 15, 20, 3, 3, 20, 40
    else:
        # s2_turns=0: self-sizes to max_len // TOKENS_PER_TURN + 5
        s1_turns, s2_turns, s3_cycles, s3_per, s4_turns, s5_max = 50, 0, 10, 5, 50, 200

    results = {}
    t_start = time.perf_counter()

    results["bounded_kv"]       = test_bounded_kv(args.base_url, s1_turns, window=3)
    results["pos_past_max_len"] = test_pos_past_max_len(args.base_url, s2_turns)
    results["reset_durability"] = test_reset_cycles(args.base_url, s3_cycles, s3_per)
    results["latency_stability"]= test_latency_stability(args.base_url, s4_turns, window=5)
    results["genuine_overflow"] = test_genuine_overflow(args.base_url, s5_max)

    elapsed = time.perf_counter() - t_start
    print(f"\n{'='*60}")
    print(f"STRESS TEST RESULTS  ({elapsed:.0f}s total)")
    print(f"{'='*60}")
    all_pass = True
    for name, passed in results.items():
        tag = PASS if passed else FAIL
        print(f"  [{tag}] {name}")
        all_pass &= passed
    print(f"{'='*60}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
