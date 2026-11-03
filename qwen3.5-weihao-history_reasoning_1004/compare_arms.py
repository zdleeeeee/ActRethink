"""Compare the three context-scheme arms of a pause-task run.

    python3 compare_arms.py eval_stream15.jsonl eval_sawtooth30.jsonl eval_recompute15.jsonl \
        [--tasks task_results/streaming.jsonl task_results/sawtooth.jsonl task_results/recompute.jsonl]

Server logs give latency, acceptance and the context-depth profile; the harness's
task_results give the success rate, which is the thing the comparison is actually
for.  Pass them in the same order as the server logs.

Two guards run before anything is reported, because both confounds have already
produced retracted numbers in progress.md:

  * all three arms must come from the same build (`git_commit`), and
  * all three must agree on whether the game was running (`run_note`),

since comparing a game-paused run against a game-running one measures the game
(a flat 1.216x) and not the arm.  Older logs carry neither field; the guard says
so rather than assuming.

`n_steps` in the log is `drafted`, which is 3x the real step count — divide by 3
before quoting anything per-step.  That is done here, once, in _steps().
"""
import argparse, json, math, statistics, sys
from collections import defaultdict
from pathlib import Path


def _load(path: Path) -> tuple[dict, list[dict], list[dict]]:
    startup, requests, resets = {}, [], []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"  [warn] {path.name} line {lineno}: {exc}", file=sys.stderr)
                continue
            ev = r.get("event")
            if ev == "startup" and not startup:
                startup = r
            elif ev == "request":
                requests.append(r)
            elif ev == "reset":
                resets.append(r)
    return startup, requests, resets


def _steps(r: dict) -> float:
    """Real speculative steps for one request.

    GraphExecutor.run returns `drafted` (3 per step) and the log has always
    stored that under `n_steps`; every existing eval_*.jsonl carries the old
    meaning, so it is corrected on read rather than at the source.
    """
    return r.get("n_steps", 0) / 3.0


def _p95(xs: list) -> float:
    """Nearest-rank 95th percentile.

    `sorted(xs)[int(0.95 * (n - 1))]` truncates to index 0 for n == 2, which
    reports a p95 below the median on a short probe run.
    """
    ordered = sorted(xs)
    return ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]


def _depth(r: dict) -> int:
    """Context depth for one turn, on an axis the three arms share.

    `kv_before` is the natural one for a reusing arm, but the recompute arm
    drops its cache before the baseline is taken, so it logs 0 on every turn and
    a profile built on it collapses.  `kv_after` is the context the turn actually
    ran against, in all three schemes; for streaming and sawtooth it differs from
    `kv_before` by one turn (~910 tokens), which is nothing against the 15k-131k
    range the profile spans.
    """
    return r.get("kv_after", 0)


def _decoded(requests: list[dict]) -> list[dict]:
    """Requests that actually ran a decode step.

    A turn whose first sampled token is already a stop token logs n_steps=0 and
    decode_ms=0.1.  There is one such turn per ~47k in the existing evals, and
    dividing by it moves a mean ms/step from 11.4 to 8589 — so per-step figures
    are taken over this subset, never over every request.
    """
    return [r for r in requests if r.get("n_steps", 0) > 0]


def _arm_label(startup: dict, path: Path) -> str:
    scheme = startup.get("context_scheme", "?")
    if startup.get("stateless"):
        return f"recompute@{startup.get('max_context_images', '?')}"
    if scheme == "sawtooth":
        return f"sawtooth@{startup.get('cycle_images', '?')}"
    if scheme == "sliding":
        return f"streaming@{startup.get('max_context_images', '?')}"
    return path.stem


def check_comparable(startups: list[dict], paths: list[Path]) -> None:
    commits = {s.get("git_commit", "") for s in startups}
    notes   = {s.get("run_note", "")   for s in startups}
    if commits == {""}:
        print("  [warn] no git_commit in any log — predates --run-note; the build "
              "behind each arm cannot be verified from the log")
    elif len(commits) > 1:
        print(f"  [WARN] arms were produced by different builds: {sorted(commits)}")
        print("         a latency difference here is not attributable to the arm")
    else:
        print(f"  build: {commits.pop() or '(unrecorded)'}")

    if notes == {""}:
        print("  [warn] no run_note in any log — whether the game was running is "
              "unrecorded, and a game-running arm runs 1.216x slower than a paused one")
    else:
        games = {n.split("game=")[-1].split()[0] if "game=" in n else "?" for n in notes}
        if len(games) > 1:
            print(f"  [WARN] arms disagree on the game's state: {sorted(games)} — "
                  f"their latencies are not comparable")
        else:
            print(f"  game: {games.pop()}")


def summarise(label: str, requests: list[dict], resets: list[dict]) -> dict:
    """Latency, acceptance and context depth for one arm.

    Episodes come from the harness's own `/reset` calls, not from `cold_start`:
    on the recompute arm every turn is a cold start by construction, so counting
    those would report one episode per request.
    """
    ok = [r for r in requests if r.get("total_ms") is not None]
    if not ok:
        return {"label": label, "n": 0}
    total   = [r["total_ms"] for r in ok]
    kv      = [_depth(r) for r in ok]
    spec    = _decoded(ok)
    steps   = [_steps(r) for r in spec]
    gen     = [r["n_generated"] for r in spec]
    ms_step = [r["decode_ms"] / s for r, s in zip(spec, steps)]
    return {
        "label":       label,
        "n":           len(ok),
        "n_nostep":    len(ok) - len(spec),
        "episodes":    sum(1 for r in resets if r.get("source") == "api"),
        "cycle_resets": sum(1 for r in ok if r.get("cycle_reset")),
        "evictions":   sum(r.get("n_evicted", 0) for r in ok),
        "total_p50":   statistics.median(total),
        "total_mean":  statistics.mean(total),
        "total_p95":   _p95(total),
        "preprocess":  statistics.mean(r["preprocess_ms"] for r in ok),
        "prefill":     statistics.mean(r["prefill_ms"] for r in ok),
        "decode":      statistics.mean(r["decode_ms"] for r in ok),
        "prefill_tok": statistics.mean(r["n_prefill_tok"] for r in ok),
        "kv_p50":      statistics.median(kv),
        "kv_mean":     statistics.mean(kv),
        "kv_p95":      _p95(kv),
        "accept":      statistics.mean(r["accept_rate"] for r in spec if "accept_rate" in r),
        "tok_step":    sum(gen) / sum(steps),
        "ms_step":     statistics.mean(ms_step),
        "steps_turn":  statistics.mean(steps),
    }


def depth_profile(requests: list[dict], n_buckets: int = 6) -> list[tuple]:
    """Latency against context depth — the shape, not just the mean.

    The arms sit at different depths by construction, so a difference in mean
    latency is mostly a difference in where they sit on this ramp.  Bucketing
    separates the ramp from any genuine per-turn difference.
    """
    ok = [r for r in requests if r.get("total_ms") is not None and r.get("kv_after") is not None]
    if not ok:
        return []
    lo, hi = min(_depth(r) for r in ok), max(_depth(r) for r in ok)
    if hi <= lo:
        return []
    width = (hi - lo) / n_buckets
    buckets = defaultdict(list)
    for r in ok:
        b = min(int((_depth(r) - lo) / width), n_buckets - 1)
        buckets[b].append(r)
    rows = []
    for b in sorted(buckets):
        rs   = buckets[b]
        spec = _decoded(rs)
        rows.append((
            int(statistics.mean(_depth(r) for r in rs)),
            len(rs),
            statistics.mean(r["prefill_ms"] for r in rs),
            statistics.mean(r["decode_ms"] / _steps(r) for r in spec) if spec else float("nan"),
            statistics.mean(r["total_ms"] for r in rs),
        ))
    return rows


def task_summary(path: Path) -> dict:
    """Success rate from the harness's task_results jsonl.

    The harness runs `test_rounds` passes over the task list, so a task name
    appears once per round.  Keying a dict on the name would silently keep only
    the last round; rows are kept in file order instead, which is also what makes
    the arms pairable.
    """
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        return {"n": 0, "rows": []}
    done = [r for r in rows if r.get("done")]
    per_task = defaultdict(lambda: [0, 0])
    for r in rows:
        per_task[r["task"]][0] += bool(r.get("done"))
        per_task[r["task"]][1] += 1
    return {
        "n":        len(rows),
        "done":     len(done),
        "rate":     len(done) / len(rows),
        "steps_ok": statistics.mean(r["steps"] for r in done) if done else float("nan"),
        "steps_all": statistics.mean(r["steps"] for r in rows),
        "rows":     rows,
        "seq":      [r["task"] for r in rows],
        "outcomes": [bool(r.get("done")) for r in rows],
        "per_task": dict(per_task),
    }


def _mcnemar(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    """Exact two-sided McNemar on paired runs.  Returns (b_only, c_only, p).

    Runs that both arms won or both lost carry no information about which arm is
    better, so only the discordant pairs are counted.  Exact rather than the
    chi-square approximation: the discordant counts here are small enough that
    the approximation is not safe.
    """
    b_only = sum(1 for x, y in zip(a, b) if x and not y)
    c_only = sum(1 for x, y in zip(a, b) if y and not x)
    n = b_only + c_only
    if n == 0:
        return b_only, c_only, 1.0
    k = min(b_only, c_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return b_only, c_only, min(1.0, 2 * tail)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+", type=Path, help="server JSONL, one per arm")
    ap.add_argument("--tasks", nargs="*", type=Path, default=[],
                    help="harness task_results JSONL, in the same order as logs")
    args = ap.parse_args()

    if args.tasks and len(args.tasks) != len(args.logs):
        print("--tasks must list one file per server log, in the same order")
        return 2

    startups, arms = [], []
    for p in args.logs:
        if not p.exists():
            print(f"missing: {p}")
            return 1
        s, reqs, resets = _load(p)
        startups.append(s)
        arms.append([_arm_label(s, p), p, reqs, resets])

    # Two logs can carry the same config — re-runs of one arm, or a set of older
    # logs — and a table with three identical row labels is unreadable.
    seen = defaultdict(int)
    for a in arms:
        seen[a[0]] += 1
    for a in arms:
        if seen[a[0]] > 1:
            a[0] = f"{a[0]}:{a[1].stem}"

    print("=== comparability ===")
    check_comparable(startups, args.logs)

    summaries = [summarise(label, reqs, resets) for label, _, reqs, resets in arms]
    summaries = [s for s in summaries if s["n"]]
    if not summaries:
        print("\nno request events in any log")
        return 1

    if args.tasks:
        print("\n=== task success (pause tasks) ===")
        print(f"{'arm':<40}{'tasks':>7}{'done':>7}{'rate':>8}{'steps(done)':>13}{'steps(all)':>12}")
        tstats = {}
        for (label, _, _, _), tp in zip(arms, args.tasks):
            if not tp.exists():
                print(f"{label:<40}  missing: {tp}")
                continue
            t = task_summary(tp)
            tstats[label] = t
            print(f"{label:<40}{t['n']:>7}{t['done']:>7}{t['rate']:>8.3f}"
                  f"{t['steps_ok']:>13.1f}{t['steps_all']:>12.1f}")
        labels = list(tstats)
        seqs   = {lab: tstats[lab]["seq"] for lab in labels}
        pairable = len(labels) > 1 and len({tuple(s) for s in seqs.values()}) == 1
        if not pairable and len(labels) > 1:
            print("\n  [warn] the arms did not run the same tasks in the same order — "
                  "only the marginal rates above are comparable")
        elif pairable:
            n_rounds = len(seqs[labels[0]]) // len(tstats[labels[0]]["per_task"])
            print(f"\n  {len(tstats[labels[0]]['per_task'])} tasks x {n_rounds} rounds, "
                  f"identical order in every arm — pairing run by run")
            print(f"\n  {'pair':<34}{'A only':>8}{'B only':>8}{'p':>10}   verdict")
            for i in range(len(labels)):
                for j in range(i + 1, len(labels)):
                    a, b = labels[i], labels[j]
                    bo, co, p = _mcnemar(tstats[a]["outcomes"], tstats[b]["outcomes"])
                    verdict = ("no detectable difference" if p > 0.05 else
                               f"{a if bo > co else b} better")
                    print(f"  {a + ' vs ' + b:<34}{bo:>8}{co:>8}{p:>10.3f}   {verdict}")
            print("\n  'A only' = runs A completed and B did not, and vice versa; runs both\n"
                  "  arms won or both lost say nothing about which is better and are excluded.")

            # Tasks where one arm swept and another was shut out — the only per-task
            # signal that is not swallowed by 3-run noise.
            hard = []
            for task in sorted(tstats[labels[0]]["per_task"]):
                counts = {lab: tstats[lab]["per_task"][task][0] for lab in labels}
                if max(counts.values()) - min(counts.values()) >= n_rounds:
                    hard.append((task, counts))
            if hard:
                print(f"\n  {len(hard)} tasks where one arm won every round and another won none:")
                for task, counts in hard[:20]:
                    marks = "  ".join(f"{lab}={c}/{n_rounds}" for lab, c in counts.items())
                    print(f"    {task:<34}{marks}")
                if len(hard) > 20:
                    print(f"    … and {len(hard) - 20} more")

    print("\n=== per-request latency ===")
    print(f"{'arm':<40}{'reqs':>7}{'p50':>8}{'mean':>8}{'p95':>8}"
          f"{'pre':>7}{'prefill':>9}{'decode':>8}{'ms/step':>9}")
    for s in summaries:
        print(f"{s['label']:<40}{s['n']:>7}{s['total_p50']:>8.0f}{s['total_mean']:>8.0f}"
              f"{s['total_p95']:>8.0f}{s['preprocess']:>7.1f}{s['prefill']:>9.1f}"
              f"{s['decode']:>8.1f}{s['ms_step']:>9.2f}")

    print("\n=== context depth and work per turn ===")
    print(f"{'arm':<40}{'kv p50':>9}{'kv mean':>9}{'kv p95':>9}{'prefill tok':>13}"
          f"{'episodes':>10}{'cycles':>8}{'evicts':>8}")
    for s in summaries:
        print(f"{s['label']:<40}{s['kv_p50']:>9.0f}{s['kv_mean']:>9.0f}{s['kv_p95']:>9.0f}"
              f"{s['prefill_tok']:>13.0f}{s['episodes']:>10}{s['cycle_resets']:>8}"
              f"{s['evictions']:>8}")

    print("\n=== speculative decode (contention-independent) ===")
    print(f"{'arm':<40}{'accept':>9}{'tok/step':>10}{'steps/turn':>12}{'gen/turn':>10}")
    for s in summaries:
        print(f"{s['label']:<40}{s['accept']:>9.3f}{s['tok_step']:>10.3f}"
              f"{s['steps_turn']:>12.2f}{s['tok_step'] * s['steps_turn']:>10.2f}")

    print("\n=== latency against context depth ===")
    for (label, _, reqs, _resets), s in zip(arms, summaries):
        rows = depth_profile(reqs)
        if not rows:
            continue
        print(f"\n  {label}")
        print(f"    {'kv':>8}{'reqs':>8}{'prefill ms':>13}{'ms/step':>10}{'total ms':>11}")
        for kv, n, pre, mss, tot in rows:
            print(f"    {kv:>8}{n:>8}{pre:>13.1f}{mss:>10.2f}{tot:>11.1f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
