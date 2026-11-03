#!/usr/bin/env python3
"""Derive the MTP draft head's shortlist vocabulary.

The draft head only needs to *propose* tokens; correctness comes from the main
model's verification, which stays full-vocab.  A token missing from the shortlist
can never be drafted, so it costs a missed acceleration and nothing else -- the
output distribution is unchanged either way.  That makes the shortlist safe to
size by observed frequency.

    python3 build_draft_vocab.py --logs logs/server-*.jsonl --k 4096

Sizing: this agent emitted 1038 distinct ids over 48k replies, so K=4096 is ~4x
headroom.  Keep K a power of two -- it is the N dimension of the draft GEMM, and
4096 divides every BLOCK_N the fp8w_bf16a autotuner considers (16..256), giving a
square [4096, 4096] weight the decode path already runs elsewhere.

IMPORTANT: derive this from training data or a warmup corpus, not from the run you
intend to measure.  Fitting it to an eval and then quoting a speedup on that same
eval overstates coverage.

IMPORTANT: --logs counts `reply_preview`, which the server hard-caps at 80 chars --
about 60% of a typical action reply (p50 reply_chars 133).  So every shortlist built
this way, including the K=4096 one in the repo, has seen only the head of each
reply.  For action output that is mostly benign, since the tail is more
`<|action_sep|>`-separated key names drawn from the same small vocabulary, but it
biases the distinct-id count down and it is why a coverage figure from here is an
upper bound.  Do not size K off this -- use sweep_draft_vocab.py, which scores every
K from real (p, q) pairs on a full-vocab reference run and never touches the log.
"""
import argparse, glob, json, sys
from collections import Counter

from transformers import AutoTokenizer


def core_ids(tok):
    """Tokens the drafter must always be able to propose, regardless of corpus.

    Special/added tokens carry the action grammar, and the single-character ASCII
    tokens cover digits, signs and separators that any numeric output needs.  A
    corpus that happens not to contain a digit must not strand it.
    """
    ids = set()
    for t in getattr(tok, "all_special_ids", []) or []:
        ids.add(int(t))
    added = getattr(tok, "get_added_vocab", lambda: {})() or {}
    for i in added.values():
        ids.add(int(i))
    for ch in list("0123456789+-., :;/*<>|_=\n\t") + [chr(c) for c in range(32, 127)]:
        enc = tok(ch, add_special_tokens=False).input_ids
        if len(enc) == 1:
            ids.add(int(enc[0]))
    return ids


def main():
    ap = argparse.ArgumentParser()
    # Same default as run_arm.sh.  This only supplies the tokenizer, and the two
    # checkpoints' tokenizers differ solely by the five action tokens -- which
    # core_ids() adds regardless -- so pointing it at the old one would not corrupt
    # the shortlist.  It would just be quietly describing a model you are not
    # building for.
    ap.add_argument("--model", default="/mnt/e/gg2700")
    ap.add_argument("--logs", nargs="*", default=[],
                    help="server.jsonl files; reply_preview of each request is counted")
    ap.add_argument("--text", nargs="*", default=[], help="plain text files to count")
    ap.add_argument("--k", type=int, default=4096, help="shortlist size (power of two)")
    ap.add_argument("--out", default="draft_vocab.json")
    a = ap.parse_args()
    if a.k & (a.k - 1):
        sys.exit(f"--k must be a power of two, got {a.k}")

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    # The lm_head has vocab_size rows, which is padded above len(tokenizer)
    # (248320 vs 248082 here).  Row indices are what infer.py gathers, so record
    # the model's number, not the tokenizer's.
    cfg = json.load(open(f"{a.model.rstrip('/')}/config.json"))
    vocab = (cfg.get("text_config") or cfg)["vocab_size"]
    counts, n_docs = Counter(), 0
    for pat in a.logs:
        for path in sorted(glob.glob(pat)):
            for line in open(path):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("event") != "request":
                    continue
                txt = r.get("reply_preview") or ""
                if txt:
                    counts.update(tok(txt, add_special_tokens=False).input_ids)
                    n_docs += 1
    for pat in a.text:
        for path in sorted(glob.glob(pat)):
            counts.update(tok(open(path).read(), add_special_tokens=False).input_ids)
            n_docs += 1
    if not counts:
        sys.exit("no tokens counted -- pass --logs or --text")

    core = {i for i in core_ids(tok) if 0 <= i < vocab}
    total = sum(counts.values())
    ranked = [i for i, _ in counts.most_common() if i not in core]

    ids = sorted(core)[:a.k]
    for i in ranked:
        if len(ids) >= a.k:
            break
        ids.append(i)
    # Pad to exactly K so the GEMM shape is fixed.  Padding rows are real vocab
    # rows, never proposed in practice, and cost nothing but their bytes.
    filler = (i for i in range(vocab) if i not in set(ids))
    while len(ids) < a.k:
        ids.append(next(filler))
    ids = sorted(set(ids))
    assert len(ids) == a.k, f"{len(ids)} != {a.k}"

    covered = sum(v for i, v in counts.items() if i in set(ids))
    print(f"corpus: {n_docs} documents, {total} tokens, {len(counts)} distinct ids")
    print(f"core set: {len(core)} ids (special + single-char ascii)")
    print(f"shortlist: K={a.k}, coverage {covered/total*100:.4f}% of emitted tokens")
    miss = [(i, v) for i, v in counts.most_common() if i not in set(ids)]
    if miss:
        print(f"  {len(miss)} uncovered ids, most frequent: "
              + ", ".join(f"{tok.decode([i])!r}x{v}" for i, v in miss[:5]))
    json.dump({"k": a.k, "vocab": vocab, "ids": ids,
               "coverage": covered / total, "n_docs": n_docs,
               "sources": a.logs + a.text},
              open(a.out, "w"))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
