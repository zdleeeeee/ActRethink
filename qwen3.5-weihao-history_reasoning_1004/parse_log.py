"""
Parse and summarise a server.jsonl log file.

Usage:
    python parse_log.py server.jsonl              # full summary
    python parse_log.py server.jsonl --tail 50    # last 50 request events
    python parse_log.py server.jsonl --errors     # errors + overflows only
    python parse_log.py server.jsonl --kv         # kv_seq / req_pos timeline
"""

import argparse
import json
import statistics
import sys
from pathlib import Path


def _load(path: str) -> list[dict]:
    records = []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"  [warn] line {lineno}: {exc}", file=sys.stderr)
    return records


def _slot_rates(r: dict) -> str:
    rates = r.get("slot_accept_rates")
    if not rates:
        return ""
    return " [" + "/".join(f"{v:.2f}" for v in rates) + "]"


def _ts(r: dict) -> str:
    import datetime
    return datetime.datetime.fromtimestamp(r.get("ts", 0)).strftime("%H:%M:%S")


def _fmt(r: dict) -> str:
    ev = r.get("event", "?")
    if ev == "startup":
        return (
            f"[{_ts(r)}] STARTUP  model={r.get('model_path','?')}  "
            f"max_len={r.get('max_len')}  pid={r.get('pid')}"
        )
    if ev == "request":
        img = f"img={r['image_wh'][0]}x{r['image_wh'][1]}" if r.get("image_wh") else "no-img"
        return (
            f"[{_ts(r)}] turn={r['turn']:>4}  kv={r['kv_before']:>5}→{r['kv_after']:>5}  "
            f"pos={r['req_pos_before']:>5}→{r['req_pos_after']:>5}  "
            f"ev={r['n_evicted']}  {img}  "
            f"prefill={r['n_prefill_tok']}tok  gen={r['n_generated']}tok  "
            f"acc={r['accept_rate']:.2f}{_slot_rates(r)}  "
            f"tok={r['tokenise_ms']:.0f}+{r['prefill_ms']:.0f}+{r['decode_ms']:.0f}ms  "
            f"| {r.get('reply_preview','')[:60]}"
        )
    if ev == "evict":
        return (
            f"[{_ts(r)}] EVICT    kv={r['kv_before']:>5}→{r['kv_after']:>5}  "
            f"evict_count={r['evict_count']}  "
            f"cached={r['cached_turns_before']}→{r['cached_turns_after']}"
        )
    if ev == "reset":
        return (
            f"[{_ts(r)}] RESET    source={r['source']}  "
            f"kv_before={r['kv_before']}  pos={r['req_pos']}  "
            f"cached={r['cached_turns']}"
        )
    if ev == "overflow":
        return (
            f"[{_ts(r)}] OVERFLOW req_pos={r['req_pos']}  "
            f"n_new={r['n_new_tokens']}  max_len={r['max_len']}  "
            f"kv={r['kv_seq']}"
        )
    if ev == "fallback_reset":
        return (
            f"[{_ts(r)}] FALLBACK_RESET  "
            f"n_history={r['n_history']}  n_cached={r['n_cached']}  "
            f"reason={r['reason']}"
        )
    if ev == "error":
        tb = r.get("tb", "").strip().splitlines()
        tb_tail = tb[-1] if tb else ""
        return f"[{_ts(r)}] ERROR    {r.get('exc_type')}: {r.get('msg')}  |  {tb_tail}"
    return f"[{_ts(r)}] {ev}  {r.get('_summary', '')}"


def _summary(records: list[dict]):
    reqs    = [r for r in records if r.get("event") == "request"]
    evicts  = [r for r in records if r.get("event") == "evict"]
    resets  = [r for r in records if r.get("event") == "reset"]
    errors  = [r for r in records if r.get("event") == "error"]
    oflows  = [r for r in records if r.get("event") == "overflow"]
    startup = next((r for r in records if r.get("event") == "startup"), None)

    print("=" * 70)
    print("SERVER LOG SUMMARY")
    print("=" * 70)

    if startup:
        print(f"  Model:      {startup.get('model_path')}")
        print(f"  max_len:    {startup.get('max_len')}")
        print(f"  PID:        {startup.get('pid')}")
        print(f"  Started:    {_ts(startup)}")

    print(f"\n  Total records:  {len(records)}")
    print(f"  Requests:       {len(reqs)}")
    print(f"  Evictions:      {len(evicts)}")
    print(f"  Resets:         {len(resets)}")
    print(f"  Overflows:      {len(oflows)}")
    print(f"  Errors:         {len(errors)}")

    if reqs:
        totals   = [r["total_ms"]   for r in reqs]
        prefills = [r["prefill_ms"] for r in reqs]
        decodes  = [r["decode_ms"]  for r in reqs]
        kv_seqs  = [r["kv_after"]   for r in reqs]
        pos_vals = [r["req_pos_after"] for r in reqs]
        accs     = [r["accept_rate"] for r in reqs]

        def pct(lst, p):
            return sorted(lst)[int(p * len(lst))]

        print(f"\n  Latency (total_ms):")
        print(f"    p50={pct(totals,.50):.0f}  p90={pct(totals,.90):.0f}  "
              f"p99={pct(totals,.99):.0f}  max={max(totals):.0f}")
        print(f"  Prefill ms:   p50={pct(prefills,.50):.0f}  max={max(prefills):.0f}")
        print(f"  Decode ms:    p50={pct(decodes,.50):.0f}   max={max(decodes):.0f}")
        print(f"  kv_seq:       min={min(kv_seqs)}  max={max(kv_seqs)}  "
              f"final={kv_seqs[-1]}")
        print(f"  req_pos:      min={min(pos_vals)}  max={max(pos_vals)}  "
              f"final={pos_vals[-1]}")
        print(f"  accept_rate:  p50={pct(accs,.50):.3f}  min={min(accs):.3f}")
        slot_data = [r.get("slot_accept_rates") for r in reqs if r.get("slot_accept_rates")]
        if slot_data:
            for slot in range(3):
                vals = [s[slot] for s in slot_data]
                print(f"  slot{slot}_accept: p50={pct(vals,.50):.3f}  mean={sum(vals)/len(vals):.3f}")

        with_img  = sum(1 for r in reqs if r.get("has_image"))
        cold      = sum(1 for r in reqs if r.get("cold_start"))
        print(f"  With image:   {with_img}/{len(reqs)}")
        print(f"  Cold starts:  {cold}")

    if errors:
        print(f"\n  ── Errors ──────────────────────────────────────")
        for r in errors:
            print(f"  {_fmt(r)}")
    if oflows:
        print(f"\n  ── Overflows ────────────────────────────────────")
        for r in oflows:
            print(f"  {_fmt(r)}")

    print("=" * 70)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log_file")
    parser.add_argument("--tail",   type=int, default=0,
                        help="Print last N request events")
    parser.add_argument("--errors", action="store_true",
                        help="Print only errors, overflows, and fallback-resets")
    parser.add_argument("--kv",     action="store_true",
                        help="Print kv_seq / req_pos timeline for all requests")
    parser.add_argument("--all",    action="store_true",
                        help="Print every log record")
    args = parser.parse_args()

    records = _load(args.log_file)
    if not records:
        sys.exit(f"No records found in {args.log_file}")

    if args.errors:
        bad = [r for r in records if r.get("event") in ("error", "overflow", "fallback_reset")]
        if not bad:
            print("No errors, overflows, or fallback-resets found.")
        for r in bad:
            print(_fmt(r))
            if r.get("event") == "error" and r.get("tb"):
                print(r["tb"])
        return

    if args.kv:
        reqs = [r for r in records if r.get("event") == "request"]
        print(f"{'turn':>6}  {'kv_before':>9}  {'kv_after':>8}  {'req_pos':>7}  "
              f"{'n_evict':>7}  {'n_prefill':>9}  {'n_gen':>5}  total_ms")
        for r in reqs:
            print(
                f"{r['turn']:>6}  {r['kv_before']:>9}  {r['kv_after']:>8}  "
                f"{r['req_pos_after']:>7}  {r['n_evicted']:>7}  "
                f"{r['n_prefill_tok']:>9}  {r['n_generated']:>5}  "
                f"{r['total_ms']:>8.0f}"
            )
        return

    if args.all:
        for r in records:
            print(_fmt(r))
        return

    if args.tail:
        reqs = [r for r in records if r.get("event") == "request"]
        for r in reqs[-args.tail:]:
            print(_fmt(r))
        return

    _summary(records)


if __name__ == "__main__":
    main()
