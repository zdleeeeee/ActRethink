# Qwen3.5-9B MTP speculative decode — status

**How to read this file.** Everything under *Current state* was measured on
2026-09-09 with `bench_sol.py` and can be re-measured by running it; every number
there names the subcommand that produces it. Everything under *History* is a
chronological record whose measurements are **superseded** — keep it for design
rationale, not for numbers. The previous revision of this file mixed the two, and
its per-kernel tables went on being quoted for months after the kernels they
described had been replaced. If you change a kernel, re-run `bench_sol.py` and
update *Current state* in the same commit, or delete the row.

---

# Current state (measured 2026-09-09)

Target: Qwen3.5-9B on RTX 5090 D v2, game-agent workload — one 1280×720 frame and
~892 prefill tokens per turn, ~23 generated tokens, context growing to 131k over a
135-turn sawtooth cycle.

## Hardware ceilings

`bench_sol.py ceilings`

| | measured |
|---|---|
| stream read (1.07 GB buffer) | **1249 GB/s** |
| GEMM 8192³ bf16 | **228 TFLOPS** |
| GEMM 8192³ fp8 (`_scaled_mm`) | **488 TFLOPS** |
| L2 | 101 MB |
| VRAM | 25.6 GB (weights + 131k KV resident: 15.6 GB peak) |

These are the denominators for every SOL figure below. Do not use vendor peak
numbers — this is the D v2 variant and its bandwidth is well under a full 5090's.

## Geometry (read from the checkpoint, not assumed)

`hidden 4096, inter 12288, 32 layers (8 full-attention / 24 GDN),
16 Q heads / 4 KV heads, head_dim 256, vocab 248320,
GDN key 16×128 / value 32×128, conv dim 8192, partial_rotary 0.25`

The vision config has no `window_size` or `fullatt_block_indexes`, so full
attention across all 27 ViT blocks is correct for this checkpoint — not a bug to
be optimised away.

## The per-turn latency model

`bench_sol.py phases` stacks real 892-token turns to 131k and times each phase.
Both terms are linear in KV depth (prefill fits at R²=0.999):

| | microbenchmark | `eval_shortlist_gamepaused.jsonl` (47k requests) |
|---|---|---|
| `prefill_ms` | **68.2 + 18.90 ms per 32k KV** | 74.1 + 16.34 per 32k |
| `decode_ms` (×8.77 steps/turn) | **92.7 + 7.82 ms per 32k KV** | **93.7 + 7.17 per 32k** |

The decode intercept agrees with production to **1%** (92.7 vs 93.7), which is the
whole measurement chain — `bench_sol` → `decode_step_spec4` → `run()` → uvicorn →
a real 47k-request eval — validated end to end. The 68.2 ms prefill intercept
splits, measured, as **ViT 25.22 ms + LLM prefill 43.0 ms**.

**Both columns are game-paused.** When the server shared its GPU with the game, that
cost a flat **1.216×** — multiply before comparing against a game-running log, and
check which kind of log you have, because nothing in the file records it. **That
multiplier is a property of the co-located topology, not of this model.** Since
2026-09-19 the server runs on a separate H20 host and there is no contention to
correct for; applying 1.216× there would inflate every figure by 21% for a reason
that no longer exists. See *The game contends for the GPU*.

## Turn budget

At the cycle's mean depth (kv ≈ 53k). Latency is a ramp, not a point — quoting the
shallow end is how "≈210 ms" got into circulation:

| phase | ms | share |
|---|---|---|
| decode (8.77 steps × 12.04 ms) | 105.7 | 50% |
| prefill — LLM GEMMs etc. (fixed) | 43.0 | 20% |
| prefill — attention over KV (depth) | 31.3 | 15% |
| prefill — ViT | 25.2 | 12% |
| preprocess | 6.3 | 3% |
| parse + prepare + close | 0.9 | 0.4% |
| **total** | **~212** | |

Across a cycle this runs **~170 ms at turn 1-2 → ~278 ms at kv 131k**. **79% of
all latency in a run is the fixed floor**; only 21% is depth-dependent, and 71% of
that depth term is prefill, not decode.

**This is an idle-GPU budget**, and it holds up: the game-paused eval
(`eval_shortlist_gamepaused.jsonl`) measures `total_ms` p50 = 197, mean 202,
against the ~212 predicted here — the remainder is preprocess and per-request
overhead this table does not model. With the game running **and sharing the GPU**,
scale by 1.216: that eval measures p50 = 243. On a split host that scaling does not
apply — see the note at the head of *The game contends for the GPU*.

Decode has fallen from 56% of the turn to 50% over the last two changes, so
prefill (ViT + LLM + its depth term, 47%) is now within a few points of it. The
ranking of *what to work on next* has moved with it — see *Headroom*.

Speculative decode is delivering **2.648 tok/step at 0.587 acceptance** (23.2
tokens over 8.76 steps per turn), against 0.70 acceptance at training. Measured
over 47401 requests in `eval_shortlist_gamepaused.jsonl`, and unchanged by the
shortlist — see the eval confirmation below.

## Decode step composition — 10.57 ms fixed + 0.892 ms per 32k

A step is **four serial graph replays**, not one. `decode_step_spec4` replays
`mtp_graph` three times and `graph` once:

```
prev step's h_out ─→ mtp#1 ─→ d1 ─→ mtp#2 ─→ d2 ─→ g1(T=4) ─→ hidden ─→ mtp#3 ─→ next d0
```

Every link consumes the previous link's output, so none of the four is redundant
work that could be removed or overlapped. `_mtp_body` ends in an `lm_head`, so
**`lm_head` runs 4× per step**, not twice — but only g1's is full-vocab now; the
three MTP heads are the [4096, HIDDEN] shortlist.

`bench_sol.py graphs`, measured on the real model:

| component | @ kv≈1k | @ kv≈127k | SOL | MBU |
|---|---|---|---|---|
| g1 — main model T=4, 1 full `lm_head` | 8.20 | 11.49 | 6.31 | 77% |
| g2 ×3 — MTP T=1, 1 shortlist head each | 0.84 | 0.87 | 0.62 | 72% |
| CPU gap between the four replays | 1.53 | 1.48 | — | — |
| **step** | **10.57** | **13.85** | 6.93 | **66% → 50%** |

The step streams **8.72 GB of weights** (g1 7.94 GB + 3 × g2 0.26 GB), of which
g1's `lm_head` is 1.02 GB — **12% of all bytes moved per step**, down from 35%
when all four heads were full-vocab. Decode GEMMs go through
`kernels.fp8w_bf16a_gemm` (BF16 activations × FP8 weights, dequantised on load),
so the bound is weight bytes / bandwidth: at T=4 these are GEMVs and FLOPs are
irrelevant.

Note what the shortlist did to g2's headroom: it used to be the most efficient
thing in the step at 91% MBU, because a full `lm_head` dominated its bytes. Now
that the head is 16.8 MB the fixed per-replay overhead is visible and g2 sits at
72%. It is still the right trade — 3.26 ms of replay became 0.84 — but g2 is no
longer in the "already at the ceiling" list.

The CPU gap is still **42% of the total gap to SOL** (1.53 of 3.64 ms at kv≈1k),
after being cut from 2.07. The decode step's largest single remaining
inefficiency is host-side, not kernel-side; see *Headroom* item 1 for what is
left in it.

Per-GEMM (two runs, agreeing to a few percent). The `lm_head` row is g1's only —
the three MTP heads are now [4096,4096] and fall under `gdn out`'s shape:

| gemm | [N,K] | calls | µs/call | MBU | MB/step |
|---|---|---|---|---|---|
| lm_head | [248320,4096] | 1 | 830 | **97-98%** | 1017 |
| ffn gateup | [24576,4096] | 32 | 89 | 90% | 3221 |
| gdn in | [12352,4096] | 24 | 47-52 | 77-85% | 1214 |
| ffn down | [4096,12288] | 32 | 52 | 78% | 1611 |
| attn qkv | [10240,4096] | 8 | 43-46 | 73-79% | 336 |
| gdn out | [4096,4096] | 24 | 32 | **42%** | 403 |
| attn o | [4096,4096] | 8 | 35 | **38%** | 134 |

## Prefill composition

**ViT** (1280×720 → 3520 patches → 880 tokens): **25.22 ms**.

**LLM prefill, 892 tokens: 43.0 ms** at kv=0, of which GEMMs are ~32.4 ms
(`prefill-gemm`); the ~12 ms remainder is fused norm+quant, RoPE, GDN chunked
recurrent and self-attention over the new tokens.

Prefill uses a different GEMM path from decode — `fp8_linear`, i.e.
`torch._scaled_mm` with **per-row** activation scales (infer.py:266) — and at
M=892 it is FP8-compute-bound, not bandwidth-bound.

**Depth term: 18.90 ms per 32k**, which is the 8 attention layers and nothing
else — `bench_sol.py attn` measures 77.6 ms at kv=131k against a fitted 75.6 ms.

## Already at the ceiling — do not spend time here

| | measured | ceiling |
|---|---|---|
| decode attention (`fused_decode_attn`, kv 131k) | 3.5-3.6 ms | **95-98% of BW** |
| prefill attention (892 q, 8 layers, kv 131k) | 77.6 ms / 198 TFLOPS | **86% of bf16 peak** |
| `lm_head` GEMM (g1's, full vocab) | 830 µs | **97-98% of BW** |
| `ffn gateup`, `gdn in` | | 85-90% of BW |

Kernel tuning on any of these returns nothing. Only algorithmic change does.

The MTP graph g2 used to sit here at 91% of BW. It does not any more — shrinking
its `lm_head` to the shortlist left it at 72%, which is 0.22 ms/replay of
non-bandwidth overhead, 0.66 ms/step across the three replays. That is now one of
the larger single items in the step; see *Headroom* item 3.

**g1's `lm_head` is structural, not headroom.** It is 12% of the step's bytes and
the obvious reaction is to cut one of the four passes, but each produces a
distinct required token along the serial chain above.

An earlier revision of this section also argued that a top-k draft shortlist
could not be free, because `spec_sample_t4` needs `p(x)/q(x)` and a normalised
`max(0, p−q)` residual over the whole vocabulary, so truncating `q` would change
the sampling distribution. **That reasoning was wrong** — it confused truncating
`q` with *representing* a `q` that is genuinely zero off the shortlist. The draft
head never proposes an uncovered token, so `q(x)=0` there is exact, not an
approximation, and the section below gets it for free by leaving those columns at
`_Q_NEG`. The distribution is unchanged and the bytes are gone.

## MTP draft-vocab shortlist

The draft head only proposes; the main model's full-vocab `lm_head` verifies. So
the draft head's `lm_head` can be a gathered subset. `build_draft_vocab.py` writes
`draft_vocab.json`; `infer.py` gathers those rows at load (`DRAFT_VOCAB=0` disables).

K=4096 is a power of two, divides every `BLOCK_N` the autotuner considers, and
makes the gathered weight a square [4096, 4096] the decode path already runs. The
agent emits **~1100 distinct ids per run**, so 4096 is ~4× headroom.
`fp8_quant_w` uses a per-tensor scale, so the gathered head is **bit-identical** to
the full head on the rows it keeps (verified).

### Coverage is measured held-out, and it was never the risk

The first `draft_vocab.json` was fit on `eval_paused.jsonl` alone — the exact
circularity `build_draft_vocab.py`'s own docstring warns against — and its
recorded coverage of `1.000000` was therefore in-sample. Doubly so: the script
counts `reply_preview`, which server.py caps at 80 chars against a ~142-char mean
reply, so **99.95% of replies were only ever seen as a prefix**.

Scored against the seven eval logs it was *not* built from, that file still
covered **99.909%** of emitted tokens. So the fit was optimistic and the
shortlist was fine anyway. The misses were recognisable, though: `WIN`, `ALT`,
`_PLAY`, `_PAUSE` — key names in the action grammar that `eval_paused` happened
never to emit in its first 80 characters.

Refitting on all `eval_*.jsonl` (384723 replies vs 48486) halves the miss rate.
Leave-one-out over the seven healthy logs, K=4096 throughout:

| fit pool | held-out token coverage | miss |
|---|---|---|
| `eval_paused` only (the original) | 0.99909 | 0.091% |
| **all logs (shipped)** | **0.99956** | **0.044%** |
| all but `eval_staging` | 0.99952 | 0.048% |

`eval_staging` is an outlier — 5560 distinct ids against ~1100 everywhere else,
which suggests degenerate output — but including it still scores best, so the
pool is all logs. The old file spent 2899 of its 4096 rows on arbitrary filler
ids (only ~1173 were ever observed); those now hold real frequent tokens.

**This is hygiene, not a speedup.** 0.09% → 0.04% of tokens undraftable is far
below the ±0.07 run-to-run swing on acceptance documented below. And quality
cannot move either way: an uncovered token costs a missed acceleration, never a
wrong token, because the main model's full-vocab `lm_head` verifies every one.
When refitting, prefer a warmup corpus over the run you intend to measure.

### Real-eval confirmation (2026-09-09, `eval_shortlist.jsonl`)

51424 requests over 626 episodes, no errors, no overflows. **Acceptance is
unaffected**, which is what the eval was for:

| | pre-shortlist (`eval_paused`) | shortlist (`eval_shortlist`) |
|---|---|---|
| accept rate | 0.583 | **0.587** |
| tok/step | 2.641 | **2.651** |
| gen/turn | 23.14 | 23.22 |
| steps/turn | 8.76 | 8.76 |

So the shortlist is confirmed harmless — as the exact-sampling argument requires,
and now measured end to end rather than argued.

Note the two runs are **not** a latency pair: `eval_paused` was recorded with the
game paused and `eval_shortlist` with it running, so differencing their ms/step
measures the game, not the shortlist. Acceptance and tok/step are unaffected by
contention, which is why the table above is still valid. For the latency effect
see the paired game-paused comparison in *The game contends for the GPU*:
−2.58 ms/step, −22.5 ms/turn.

Exact speculative sampling is preserved. `spec_sample_t4` is unchanged and still
takes a dense `[3, VOCAB]` `q`; the shortlist logits are scattered into a buffer
whose other columns hold `_Q_NEG` from init and never change, so `q(x)=0` off the
shortlist falls out for free (24 KB of writes per step instead of a 3 MB stack).

g2 replay drops **1.088 → 0.291 ms**, saving 2.35 ms/step against the 2.39 ms
predicted from the byte count. What is left of g2 is no longer bandwidth-bound
(72% MBU) — see *Headroom* item 3.

`sweep_draft_vocab.py` scores every K offline from one full-vocab reference run.
Expected acceptance is `Σ_x min(p(x), q_K(x))`, which already integrates over which
token the drafter picks, so no generation is needed per K — and that removes the
arm divergence that makes a generate-and-compare A/B useless here. Validated
against the run it came from: offline slot0 0.9880 vs measured 0.989, offline
tok/step 2.7549 vs measured 2.754.

| K | tok/step | g2 ms | ms/tok | vs full |
|---|---|---|---|---|
| 512 | 2.7653 | 0.300 | 4.218 | −12.4% |
| **4096** | 2.7634 | 0.308 | **4.231** | **−12.2%** |
| 16384 | 2.7617 | 0.328 | 4.255 | −11.7% |
| 32768 | 2.7604 | 0.382 | 4.315 | −10.4% |
| 65536 | 2.7586 | 0.492 | 4.438 | −7.9% |
| full | 2.7549 | 1.088 | 5.093 | — |

**Acceptance is independent of K**, and if anything rises slightly as K shrinks.
Restricting the support raises `q` on the kept tokens, so `min(p, q_K) ≥ min(p, q)`
there, and that gain slightly exceeds the lost out-of-shortlist tail. The optimum
is broad — flat from 512 to 16384 — and K=4096 sits in it. Ranking by draft
probability mass instead of emitted-token frequency is a wash (4.231 vs 4.219), so
the frequency ranking `build_draft_vocab.py` produces is fine.

Two corrections to earlier revisions of this section, both from reading noise as
signal on the 2-frame loop: the win is **~17%**, not the 7.8% a paired-arm run
suggested nor the 25% first projected; and the "acceptance falls ~10%" claim was
wrong — the reference run measures 0.6373 accept at *full* vocab, against the
0.6384 that had been attributed to the shortlist. Run-to-run swing on that bench
is ±0.07 accept, larger than any K effect. Do not A/B this by generation.

## Headroom, ranked (ms/turn at mean depth)

1. **Host-side work between the four replays — ~13 ms/turn remaining.** Was
   2.07 ms/step; grouping the GDN conv rollback into `_foreach_copy_` and
   building the draft-id vector on device took it to **1.53 ms/step**, still 42%
   of the step's gap to SOL and still not in either CUDA graph.

   Measured per segment with the queue drained, so each figure is launch cost and
   not a stall (2.05 ms total before the cleanup, against a 1.99-2.49 ms measured
   gap — the gap *is* this list):

   | segment | ms | what it is |
   |---|---|---|
   | 3× `_draft_sample` | **0.61** | gumbel over [4096] — ~6 tiny launches each |
   | `rollback` | 0.33 → 0.06 | **done** — was 24 `conv.copy_()` launches |
   | `draft_ids` | 0.22 → ~0.03 | **done** — was 3× `.item()` round trips |
   | `spec_sample` + `.tolist()` | 0.27 | launch + the step's one sync |
   | 4× `_rope_at` + input copies | 0.19 | two `copy_` per replay |
   | `p_f.float()` [4,VOCAB] | 0.08 | 4 MB upcast |
   | `q_dense` scatter | 0.09 | 24 KB |

   What is left is dominated by the three gumbel draft samples. The fix is to
   fold the sampling into the `mtp_graph` capture so it costs no launches at all
   — `_gumbel_argmax` is graph-safe. **Not free of risk:** it moves an RNG draw
   inside a CUDA graph, so it changes the random stream and needs the graph-RNG
   semantics verified rather than assumed. Everything cheaper than that has now
   been taken.

   **Worth ~28% more than the 13 ms/turn above, in deployment.** Sampling inside
   the graph is also what would let `mtp#1 → mtp#2 → g1` fuse into a *single*
   submission instead of three, and each submission boundary removed is worth
   0.11 ms against the game (see *The game contends for the GPU*). Closing the gap
   and collapsing to one pre-sync submission is ≈1.8 ms/step with the game
   running, against 1.53 idle. The rollback branch and `mtp#3` still need the host
   sync, so 4 boundaries → 2 is the realistic target, not 1.
2. **The MTP cache wipe on eviction — done, −10 ms/turn measured in production.**
   `evict_oldest_turn` used to end in `self.mtp_seq.zero_()`, so every eviction
   threw away the draft head's whole cache; in a 15-frame window that fires once
   per turn, for ever, and it held acceptance at 0.41 against the 0.57 the same
   build reaches warm. Now evicted turn-wise off a booked per-turn `mtp_seq`
   delta, with the same spin-back the GQA caches get — see *Fixed: the draft
   cache is now evicted turn-wise* above for the measurement and its control.

   Still open, and smaller: under **sawtooth** the cache is dropped at each cycle
   boundary, which is correct (nothing survives the boundary) but leaves the
   first ~3 turns of every cycle drafting at 0.46 instead of 0.58. At
   `cycle_images=30` that is ~10% of turns; the 135-turn production cycle makes
   it ~2%. Nothing to evict there — the only fix would be carrying draft state
   across a boundary that deliberately clears everything else, which is not
   obviously sound. Left alone.
3. **g2's non-bandwidth overhead — ~6 ms/turn.** New, and a direct consequence of
   the shortlist: g2 fell from 91% to 72% MBU, i.e. 0.22 ms/replay × 3 = 0.66
   ms/step that is no longer explained by weight bytes. The MTP layer is one
   attention block plus an FFN and is now small enough that per-kernel overhead
   dominates it. Worth a `decode-kernels` breakdown of g2 specifically before
   guessing at a cause.
4. **Decode GEMM waste — ~15 ms/turn.** ~1.7 ms/step over SOL, concentrated in
   the square [4096,4096] shapes (`gdn out` 42%, `attn o` 38%, `mtp o` 42%).
   Not a config-selection problem — the autotuner already picks the best of the
   nine available configs for these shapes, so improving them needs a better
   config or a different kernel structure, not better tuning. Note the draft
   `lm_head` is now a fourth [4096,4096] shape, so this bucket got bigger.
5. **GDN recurrent — ~10 ms/turn of waste** at 18% MBU on a 2.1 MB state.
6. **GDN conv — ~8 ms/turn**, essentially all overhead: 48 launches at 1% MBU
   moving ~200 KB. Fusing the two calls, or folding conv into the GDN kernel,
   should recover most of it.
7. **Prefill activation quant scheme — 6.2-6.9 ms/turn.** At M=892, per-row
   `_scaled_mm` costs ~32.0 ms against ~25.9 ms tensor-wise, with the [4096,·]
   output shapes worst (`attn o` 58%→74%, `gdn out` 59%→74%, `ffn down` 58%→88%).
   **Caveat:** prefill quantises *inside* fused kernels (`fused_rms_norm_fp8`),
   not via `fp8_quant_act`, so realising this needs a fused **per-tensor**
   norm+quant. A per-tensor amax needs a global reduction the per-row kernel gets
   for free, and that cost is **not** measured — it could eat the whole win. Also
   needs a KL check: per-tensor amax over 892 rows is a coarser scale.
8. **FP8 prefill attention — ~15 ms/turn at mean depth, ~35 ms at cycle end.**
   The depth term is at 86% of *bf16* peak; FP8 peak is 2.1× higher. This is the
   single biggest lever for the deep end of the sawtooth.
9. **Acceptance — ~19 ms/turn, with a hard constraint.** 0.585 live vs 0.70 at
   training; at 0.70, tok/step 2.70 → 3.10 and steps 8.77 → 7.48. But see
   *Rejected experiments*: any acceptance work that raises ms/step by more than
   ~4% is already net negative.

## The game contends for the GPU, and it costs ~21%

> **Topology-dependent, and as of 2026-09-19 no longer true of the deployment.**
> Everything in this section assumes the server and the game share one GPU on one
> machine. The server now runs on a separate H20 (sm_90) host reached over the LAN,
> so there is no contention to measure and **the 1.216× does not apply — do not
> carry it forward on this topology.** It still applies to every log recorded before
> that date, and to any co-located setup, which is what the rest of this section is
> about. A split host brings its own unrecorded term in exchange: a LAN round trip
> and a ~100-200 KB base64 JPEG per request, which `total_ms` does **not** include
> because it times server-side work only. So server-side figures stay comparable
> across the move and harness-side wall-clock does not. Record the topology in
> `--run-note`; nothing else in the log distinguishes it.

**Always record whether the game was running.** The server shares its GPU with the
game. Every benchmark here — `bench_sol.py`, every scratch harness, every number
under *Current state* — runs on an idle GPU. An eval log does not say either way,
and comparing a game-paused run against a game-running one measures the game.

**A retracted result, because it is instructive.** The first read of
`eval_shortlist.jsonl` compared it like-for-like against `eval_paused.jsonl` and
found the shortlist plus the host-side fix worth **+0.08 ms/step** where
`bench_sol` promised −2.78 — apparently a total loss. That comparison was invalid:
`eval_paused.jsonl` was recorded with the game **paused**, as its name says, and
`eval_shortlist.jsonl` with the game **running**. It measured contention, not the
change. Do not quote the +0.08.

This was then settled by re-running the eval on the *same build* with the game
paused (`eval_shortlist_gamepaused.jsonl`, 47401 requests). Both comparisons come
out clean, and the multiplier is flat to three digits.

**Contention, same build, game paused vs running — ms/step:**

| kv | paused | running | ratio |
|---|---|---|---|
| 8265 | 10.80 | 13.11 | 1.214 |
| 40855 | 11.67 | 14.20 | 1.217 |
| 73733 | 12.55 | 15.26 | 1.216 |
| 119491 | 13.77 | 16.69 | 1.212 |
| | | **mean** | **1.216** |

**So contention is multiplicative — not a floor, not an additive tax.** The game
takes ~18% of the device (1/1.216) and everything takes 21.6% longer, uniformly
across a 15× range of KV depth. An earlier revision proposed a ~13 ms scheduling
floor tied to the game's frame period; a floor would compress the depth range, and
it plainly does not. Per phase the multiplier is 1.21 on decode and 1.24 on
prefill.

### It decomposes, and one of the two terms is ours

Regressing the per-step penalty on our own GPU time across the eight depth buckets
(GPU time = paused ms/step − the 1.50 ms host gap), R² = **0.9898**:

```
penalty = 0.431 ms fixed  +  0.206 × (our GPU ms)
```

- **The 20.6% is irreducible.** It is the game's share of the device. No
  submission pattern changes it; reducing our GPU time reduces it proportionally,
  which is just what ordinary optimisation already does.
- **The 0.43 ms/step fixed term is ours to take.** It is 0.11 ms at each of the
  step's four submission boundaries — the moments we hold nothing in flight and
  have to re-acquire the GPU from a competing context. **3.8 ms/turn.**

Confirmed independently with a synthetic competing CUDA context (`competitor.py`,
a saturating GEMM loop). It is far more aggressive than the game — 2.06× rather
than 1.216× — so its magnitudes do not transfer, but the *shape* is unambiguous:

| workload | submissions | alone | contended | ratio |
|---|---|---|---|---|
| g2 replay | 1 | 0.290 | 0.618 | 2.13 |
| g1 replay | 1 | 9.047 | 18.639 | 2.06 |
| full decode step | 4 | 11.252 | 29.046 | **2.58** |

g1 and g2 take the same hit despite 31× different GPU time, so a *single*
submission scales purely proportionally. The four-submission step is hit far
harder than proportional. Boundaries cost; GPU time scales.

**This is the one place pacing pays.** Fusing the step's four replays into fewer
submissions is worth 0.11 ms per boundary removed, on top of that change's
idle-GPU value. Closing the host gap entirely and going to a single pre-sync
submission would be ≈1.8 ms/step in deployment (−15.6 ms/turn) against 1.53
ms/step on an idle GPU — a ~28% contention bonus on *Headroom* item 1. What does
**not** work is trying to time our submissions against the game's frames: we
cannot see them (NVML on WSL 2 reports neither GPU utilisation nor active compute
processes), and at 0.11 ms per boundary there is little there to win.

### What the changes are actually worth, paired and in production

`eval_paused` vs `eval_shortlist_gamepaused` — both game-paused, one variable
(draft shortlist + the host-side decode cleanup), 48k and 47k requests:

| kv | pre-shortlist | HEAD | delta |
|---|---|---|---|
| 8205 | 13.38 | 10.80 | −2.58 |
| 40888 | 14.25 | 11.67 | −2.58 |
| 73738 | 15.13 | 12.55 | −2.58 |
| 119479 | 16.34 | 13.77 | −2.58 |

**−2.58 ms/step, identical at every depth**, and HEAD lands within 0.12 ms of its
idle-GPU model everywhere. Per turn, by phase (means over each run):

| | preprocess | prefill | decode | total |
|---|---|---|---|---|
| pre-shortlist (paused) | 20.2 | 102.1 | 127.6 | 245.7 |
| **HEAD (paused)** | 5.6 | 100.2 | **105.1** | **202.2** |
| HEAD (running) | 6.2 | 123.8 | 127.5 | 248.1 |

**The decode work is worth −22.5 ms/turn** (8.76 × 2.58 ✓), rising to **≈−27.7
ms/turn with the game running** (×1.216). Prefill is unchanged at −1.9, which is
the control: nothing in this branch touched it.

**Do not credit the full −43.5 ms/turn to this work.** −14.6 of it is preprocess,
from `0c52673`, which landed between `eval_paused` and everything after — the
confound this file already warned about. Acceptance is flat across all three runs
(0.583 / 0.587 / 0.587, tok/step 2.641 / 2.648 / 2.651), so none of the latency
delta is a change in how much work a turn does.

### The idle-GPU control: the changes do exactly what the benchmark says

Run the *same server binary* on an idle GPU — over real HTTP, under uvicorn,
driving `server.py` with accumulating history the way the eval client sends it.
Each arm is 70 turns, single variable, mean over kv 1.9k / 6.5k / 11.2k:

| arm | ms/step | vs baseline |
|---|---|---|
| shortlist off (`DRAFT_VOCAB=0`), host-side fix on | 13.00 | — |
| shortlist on, before the host-side fix (`74b61bf`) | 11.12 | −0.48 (the fix) |
| **shortlist on, fix on (HEAD)** | **10.64** | **−2.84 total** |

`bench_sol` predicts −2.78 for the pair and −0.55 for the host-side fix alone; this
control gives −2.84 and −0.48. Prefer the **−2.58** from the paired eval above:
the no-shortlist-and-no-fix baseline was never run here, so −2.84 is the sum of two
arms rather than a measurement, and these arms are 70 synthetic turns at shallow
depth against 47k real ones. The three instruments agree to ~0.3 ms, which is the
point — benchmark, server and production tell the same story once the game is
accounted for.

Ruled out, each by direct measurement, while chasing the (invalid) production gap
— all still worth knowing, since each was a plausible suspect: `run()`'s per-token
`.item()` (0.05 ms), a cold first step after prefill (step 0 is 12.08 vs 11.97
steady), thermal drift over a 6.9 h run (14.46 at 0.4 h vs 14.42 at 6.4 h), MTP
cache fill (flat from `mtp_seq` 0 to 16000), and the HTTP/uvicorn layer itself.

### The 1.216× is not schedulable away — do not spend time trying

An earlier revision of this section recommended raising the server's CUDA stream
priority, or trying MPS, as the highest-value experiment available. **That advice
was wrong**, and the reason is structural rather than a tuning detail. The server
runs in WSL 2; the game is a native Windows process. Three separate walls:

1. **CUDA stream priority is process-local.** Streams are bound to the context
   that created them, so priority is only exerted *within* a process boundary.
   Cross-process arbitration happens at the GPU-context/time-slice level, below
   the abstraction stream priority operates at. It cannot affect another process,
   let alone one on the other side of a VM boundary. It also only affects compute
   kernels, never memcpys, and is advisory even where it applies.
2. **MPS cannot see the game.** "MPS is only supported on the Linux and QNX
   operating systems" — and WSL 2's `libcuda.so` is a stub over the *Windows*
   driver. Even if the server started, MPS only arbitrates between CUDA clients
   that connect to it; a D3D game is not a CUDA client and never will be. MIG is
   datacenter-only and does not exist on a GeForce part. And WSL 2 cannot set
   compute mode at all: NVIDIA lists "modifiable state features (ECC, Compute
   mode, Persistence mode) will not be supported".
3. **The knob that would work is on the wrong side of the VM.** WSL 2 reaches the
   GPU through GPU-PV: `/dev/dxg` → `dxgkrnl` → VM Bus → the host's WDDM
   scheduler, which is the same scheduler arbitrating the game's D3D contexts.
   Windows does expose per-process GPU priority
   (`D3DKMTSetProcessSchedulingPriorityClass`, `D3DKMTSetContextSchedulingPriority`),
   but these are WDK/DDI entry points, unsupported and signature-unstable for
   application use, and they would have to be called from **Windows** — we cannot
   reach them from inside the guest. Neither WDDM nor the GPU-PV protocol exposes
   a guest-vs-host priority knob.

**What is actually available** is to reduce the game's demand rather than raise
our priority: cap its frame rate (NVIDIA Control Panel → Manage 3D Settings →
Program Settings → Max Frame Rate, or RTSS). Two traps — pair it with power
management *Prefer maximum performance*, because the driver-level limiter
otherwise downclocks the GPU and takes our throughput down with the game's; and
avoid Fast V-Sync, which renders at full rate and discards frames, freeing
nothing. RTSS reportedly avoids the downclocking.

Worth one experiment each, in order: **cap the game's frame rate** and re-run;
**toggle Hardware-Accelerated GPU Scheduling**, which is the one host setting with
documented effect on WSL 2 submission behaviour (verify `nvidia-smi` still works
in the guest afterwards — HAGS changes can perturb adapter enumeration). Neither
is free: both trade the game's smoothness for our latency, which is a product
decision, not a perf one.

Note we cannot instrument this from inside WSL. NVIDIA's WSL guide states NVML
"does not support all the queries yet — GPU utilization, active compute process
are some queries that are not yet supported", which is why the 1.216× had to be
inferred from our own timings instead of read off `nvidia-smi`. Measure the game's
load from the Windows side.

Headroom item 1 may be worth more than its idle-GPU figure for a second reason:
the CPU gap is time we hold no GPU work in flight, which is exactly when a
competing context gets scheduled. That is a conjecture, not a measurement — the
1.216× is flat, which is what you would expect if contention scales everything
uniformly, so do not count on a bonus until it is measured.

### "Game paused" is a property of the harness, not of the operator

The evaluation has two runners, and which one produced a log decides whether the
1.216× above is in it:

| harness | the game during inference |
|---|---|
| `eval/genshin/model_evaluation_pause_tasks*.py` | **suspended** — `GenshinEnv(..., pause_waiting=True)`, via `env/game_suspend.py` |
| `eval/genshin/model_evaluation_realtime.py` | **running** |

So "game paused" has never been a thing anyone remembered to do; it is what the
pause-task runner does by construction. That is read from the harness's own
README and constructor, not from the logs — no `eval_*.jsonl` written before
2026-09-12 records which runner produced it, which is exactly how the retracted
"+0.08 ms/step" happened. `server.py --run-note` now writes a free-text label
into the startup event, and the startup event also carries `git_commit`;
`compare_arms.py` refuses to compare arms that disagree on either.

## Context schemes: streaming@15 vs sawtooth@30 vs recompute@15

Three ways to hold the agent's context, all on one build, selected by server flag:

| arm | flags | context per turn |
|---|---|---|
| streaming@15 | `--context-scheme sliding --max-context-images 15` | 15 frames, KV reused, oldest turn evicted each turn |
| sawtooth@30 | `--context-scheme sawtooth --cycle-images 30` | grows 1→30 frames, then a hard reset |
| recompute@15 | `--stateless --max-context-images 15` | 15 frames, KV rebuilt from history every turn |

`--stateless` is the mode `feat/streaming-history` renamed to `--recompute` — it
drops the KV and keeps the Python history, so every turn is a cold prefill of the
whole window. `run_arm.sh {streaming|sawtooth|recompute}` launches each with a
distinct log file and refuses to truncate one that already exists.

`smoke_context_schemes.py` drives all three through the route's exact sequence
without the game, and checks both the scheme's own behaviour and the KV/M-RoPE
accounting on every turn. All three pass on HEAD. Steady-state cost, idle GPU,
shallow depth — indicative only, the frame loop is synthetic:

| arm | prefill tok/turn | prefill ms | total ms |
|---|---|---|---|
| streaming@15 | 892 | 77.6 | 192 |
| sawtooth@30 | ~910 | 90.4 | 171 |
| recompute@15 | **14092** | **1139** | **1270** |

recompute re-prefills ~15.8× the tokens for ~14.7× the prefill time, as the byte
count says it must. It is a reference arm, not a deployable one.

### Incremental KV reproduces a cold re-prefill to KL 2e-4

`drift_vs_recompute.py`. Eviction shifts the GQA buffers and spins every retained
key back by the evicted turn's M-RoPE span, which is the one place KV reuse could
silently diverge from a clean prefill. Measured by running each arm, recording
the server-owned history as each turn saw it, then re-prefilling that exact
context cold and comparing the two distributions the first token is drawn from.
Comparing *replies* instead would measure the sampler, whose run-to-run noise is
orders of magnitude larger. 45 turns, so streaming evicts 30 times:

| arm | turns | top-1 agreement | KL mean | KL max | evictions |
|---|---|---|---|---|---|
| streaming@15 | 45 | **1.000** | 0.00015 | 0.00036 | 30 |
| sawtooth@30 | 45 | 1.000 | 0.00001 | 0.00005 | 0 |
| recompute@15 | 45 | 1.000 | **0.00000** | 0.00000 | 0 |

recompute is a cold prefill by construction, so its exact zero is the harness's
noise floor and the other two rows are only readable against it. sawtooth never
evicts, and its 1e-5 is therefore what incremental prefill costs on its own —
which means **eviction, not KV reuse, is what the remaining 2e-4 is.** The step
is visible on the turn eviction starts:

```
turns  1-15 (no eviction yet)   KL 0.000013 mean
turns 16-45 (evicting)          KL 0.000215 mean
```

It does not run away: the window holds 15 turns, so the oldest key still in the
cache has been rotated at most 14 times regardless of how long the episode runs.
Within the 30 evictions measured, the second half sits ~40% above the first
(0.00018 → 0.00025), which is inside frame-to-frame variation here and is not
enough to call a trend either way.

For scale, the Qwen3.5 migration was accepted at top1 0.955 / KL 0.006 against
the HF oracle. streaming@15's worst turn is 0.00036 — about 17× below that bar —
and it agreed with the reference's top-1 token on all 45 turns. **The eviction and
RoPE spin-back path is not a quality risk**, so a success-rate gap between these
arms in the game is a context-length effect, not a numerical one.

Caveats, since this is an offline probe: the frames are deterministic crops of
three stills rather than real gameplay, the episode is 45 turns against a
135-turn cycle, and it measures the first token of each turn rather than a whole
reply.

### The result: no detectable difference in task success, 7x in latency

Run 2026-09-12 to 09-14, one arm at a time on an otherwise idle machine, the
pause-task harness driving all three over the same 125 tasks × 3 rounds in the
same order. `compare_arms.py` with `--tasks`.

| arm | requests | wall clock | success | p50 ms | accept | steps/turn | kv p50 |
|---|---|---|---|---|---|---|---|
| streaming@15 | 51577 | 9.37 h | 0.533 | 192 | 0.413 | 10.95 | 15048 |
| sawtooth@30 | 49283 | 8.49 h | 0.565 | 179 | 0.573 | 8.92 | 14086 |
| recompute@15 | 48277 | 23.96 h | **0.581** | **1367** | 0.400 | 10.87 | 15055 |
| *sawtooth@135* | *47401* | — | *not scored* | *197* | *0.587* | *8.78* | *47087* |

The last row is the **production configuration**, from
`eval_shortlist_gamepaused.jsonl` — the same pause-task harness and the same
game-paused conditions, so its latency is directly comparable, but it was a
performance eval and no `task_results` were kept, so it cannot join the success
comparison. Two things to read off it and nothing more:

- **Its 197 ms p50 against sawtooth@30's 179 is depth, not scheme.** A 135-frame
  cycle sits at kv 47k median and 115k at p95, against 14k for the three arms
  above. Its prefill is 100.2 ms against sawtooth@30's 82.8 — a 17.4 ms gap, and
  the depth model (74.1 + 16.34 ms per 32k) predicts 16.9 from depth alone. The
  three-arm comparison holds depth roughly constant on purpose; this row does
  not, and differencing it against them measures cycle length.
- **Acceptance 0.587 is the ceiling the other arms are measured against.** It is
  the longest warm run of the MTP cache anywhere in this file — 135 turns without
  an eviction — and sawtooth@30's 0.573 is slightly below it for the reason given
  under *Headroom* item 2: a 30-turn cycle spends ~10% of its turns in the cold
  first three, a 135-turn cycle ~2%.

It also predates this work (built at `1e8c26c`, 2026-09-09). Nothing since then
touches a path sawtooth exercises — the changes are all in eviction, which a
sawtooth cycle never performs — except two `mtp_seq.item()` syncs per turn added
for the MTP book, worth ~0.02 ms. Close enough to quote; not close enough to
difference at single-ms resolution.

375 runs per arm, identical task order, so the three scored arms pair run by run.
Exact McNemar on the discordant pairs:

| pair | A only | B only | p |
|---|---|---|---|
| streaming vs sawtooth | 58 | 70 | 0.331 |
| streaming vs recompute | 49 | 67 | 0.114 |
| sawtooth vs recompute | 47 | 53 | 0.617 |

**Nothing here is significant.** The 4.8 pp spread between recompute and
streaming is the largest, and at p = 0.114 it is what 375 runs of a task suite
this noisy produce from no effect. Ranking the arms on these rates would be
reading noise — the same mistake the retracted results in this file came from.
That is the answer the drift measurement predicted: the schemes agree on the
token distribution to KL 2e-4, so they were never going to differ on quality,
and 116 discordant runs out of 375 is how much run-to-run variance the game
itself contributes.

recompute costs **7.1× the latency** for that non-difference: 1166 ms of prefill
per turn against 77, because it re-prefills 14326 tokens instead of 902. It is a
reference, not a candidate.

Two things the run is clean on: `ms/step` is **10.91 in all three arms** — the
decode step does not care which scheme produced its cache, so every latency
difference below is a difference in the *number* of steps — and all three sat at
the same mean depth (kv 14.1k–14.4k), so none of it is a depth artifact.

Caveat on the build: recompute ran `a10b786` and the other two `f335bf9`. The
only file that differs is `compare_arms.py`; `server.py`, `infer.py`,
`kernels.py` and `draft_vocab.json` are byte-identical across the two commits,
so all three arms ran the same server. `compare_arms.py` warns about this, and
it is right to — it cannot know.

### What it did find: eviction wipes the MTP cache, and that costs ~19 ms/turn

Acceptance is not supposed to move between these arms, and it moved a lot:
0.573 on sawtooth against 0.413 and 0.400. The cause is one line in
`evict_oldest_turn` — `self.mtp_seq.zero_()`, the decision recorded under *KV
cache eviction* below — and the logs pin it exactly. `mtp_seq` per turn:

| arm | mtp_seq p50 | accept |
|---|---|---|
| streaming@15 | 35 | 0.413 |
| sawtooth@30 | 387 | 0.573 |
| recompute@15 | 35 | 0.400 |

In a 15-frame sliding window, eviction fires **every turn** once the window
fills, so the MTP draft head never holds more than the turn it is in. The step
is visible on the single turn it starts, with nothing else about the arm
changing:

```
streaming@15, by turn      mtp_seq  evict  accept
  turn 14                      384   0.00   0.583
  turn 15                      412   0.00   0.580
  turn 16                       33   1.00   0.402   <- window closes, mtp_seq zeroed
  turn 17                       33   1.00   0.402
  turn 50                       34   1.00   0.403
```

sawtooth runs the same curve upward and never falls off it: 0.461 at turn 1
(mtp_seq 30) → 0.567 at turn 5 (145) → 0.585 at turn 25 (720). Pooled over all
three arms the relationship is a step, not a ramp:

| mtp_seq | requests | accept |
|---|---|---|
| <50 | 92917 | 0.410 |
| 50-100 | 10152 | 0.411 |
| 100-200 | 7487 | 0.568 |
| 200-400 | 14215 | 0.578 |
| >=800 | 3377 | 0.583 |

**Everything is won by ~100 entries, which is about three turns.** This does not
contradict *Sliding window on MTP attention* below — that measured 0.593 at 4k
entries to 0.619 at 32k and concluded the curve was flat, which it is, in the
range it looked at. The action is entirely below 100, which it never probed.

The price: streaming spends 10.95 decode steps per turn against sawtooth's 8.92,
at the same 10.91 ms/step — **119.7 ms of decode against 97.3, +22.4 ms/turn.**
Correcting for streaming generating slightly more tokens per turn (24.19 vs
23.33, partly the runaway episode below) puts the like-for-like cost at
**~19 ms/turn**, which is ~10% of the arm's total latency. Sawtooth pays a
smaller version of the same tax at each cycle boundary.

`mtp_seq.zero_()` was never required for correctness of the *emitted* tokens —
the draft head only proposes and the main model verifies every one, which is the
same argument that makes the vocabulary shortlist exact. It was there because MTP
entries are speculative-step granular and a token-unit `evict_count` does not
apply to them. A per-turn entry count does, which is the fix below.

recompute cannot be fixed this way: it drops the whole cache every turn by
definition, so 0.40 acceptance is inherent to it, on top of its 15× prefill.

### Fixed: the draft cache is now evicted turn-wise

`GraphExecutor.evict_oldest_mtp` shifts the surviving MTP entries down and spins
their keys back by the evicted turn's M-RoPE span, exactly as the GQA caches are
handled. The server books a third per-turn quantity to drive it —
`turn_mtp_counts`, the turn's `mtp_seq` delta — alongside `turn_kv_counts` and
`turn_rope_counts`, and `_evict_one` pops all three together. Passing no count
falls back to the old wholesale drop, so a caller that does not book it still
behaves as before.

`bench_mtp_evict.py`, 220 turns through a 15-frame window, steady state over the
204 turns after the window closes:

| policy | mtp_seq | accept | tok/step |
|---|---|---|---|
| zero (old) | 23 | 0.317 | 1.997 |
| shift-only | 405 | 0.558 | 2.561 |
| **turn-wise (now)** | 390 | **0.571** | **2.645** |

Quote `tok/step` and `accept`, not the bench's decode ms: the three arms diverge
in the sampler as soon as they differ, and they generated 31.3 / 20.3 / 18.7
tokens per turn, so their step counts are not comparable. `tok/step` is per-step
and length-independent, which is the whole point of it.

**`shift-only` is the control that keeps this honest** — turn-wise eviction with
the spin-back suppressed. It is worth 2.561 → 2.645 tok/step and 0.558 → 0.571
accept, so the rotation is doing something and in the right direction, but the
bulk of the win is simply keeping the entries at all. At ~4300 drafts the
acceptance gap is ~1.7 standard errors: suggestive, not firm. What the rotation
rests on is the argument, not that margin — `req.rope_pos` drops by `rope_count`
at eviction, so future MTP queries move with it, and rotating the retained keys
by the same δ is what preserves their relative positions. Same reasoning as the
GQA path, same helper.

**On the synthetic bench this is worth more than it will be in production.** Its
0.317 baseline is well below the 0.413 the real run measured, because the
crop-walk frames are less self-similar than consecutive gameplay.

### Confirmed in production: acceptance recovered in full, −10 ms/turn end to end

`eval_stream15_mtpevict.jsonl`, 2026-09-14/15: the streaming arm re-run on the
fixed build over the same 125 tasks × 3 rounds in the same order. 50298 requests,
375 episodes, 8.57 h, no errors. Pairs run-for-run with `eval_stream15.jsonl`.
Runaway turns are excluded from the latency rows (see below); generated tokens
per turn are matched at 22.90 vs 23.10, so the step counts are comparable.

| | pre-fix | mtp-evict | |
|---|---|---|---|
| accept | 0.398 | **0.564** | sawtooth warm is 0.573 |
| tok/step | 2.180 | **2.623** | sawtooth warm is 2.614 |
| steps/turn | 10.95 | **9.05** | |
| mtp_seq p50 | 35 | **426** | |
| total ms p50 | 192 | **182** | |
| total ms p95 | 251 | **215** | |
| task success | 0.533 | 0.563 | McNemar p = 0.347 |

**Acceptance came back in full** — 0.564 against the 0.573 a warm cache reaches on
sawtooth, and tok/step 2.623 against 2.614. That is the whole of the gap closed,
and it is what the three-arm run predicted. Task success did not move
(p = 0.347), which is what it must do: the draft head cannot change what is
emitted.

**The honest end-to-end figure is −10 ms/turn, not the −18 the phase breakdown
suggests.** `decode_ms` falls 114.6 → 95.9 (−18.7) while `total_ms` falls
191.5 → 181.8 (−9.7), and both cannot be right. The phases do not sum to the
total in either run, and the gap *changed between them*. Regressing
`total_ms − Σphases` on the real step count:

```
pre-fix     residual = -3.25 - 0.452 x steps      (-8.0 ms at 10.95 steps)
mtp-evict   residual = +0.51 - 0.003 x steps      (+0.5 ms, flat)
```

`decode_ms` per step is the same in both (10.91 vs 10.89), so `decode_ms` itself
is consistent; something else counts ~0.45 ms per decode step against the phase
table that the wall clock does not see, in the old build and not the new one.
**Until that is explained, difference the wall clock, not the phase table.** It
also puts a question mark over how *Turn budget* attributes time, since that is
built on the same fields. Not chased here — it needs its own measurement.

The p95 moved much further than the p50 (251 → 215), which is what taking 1.9
decode steps off every turn should do to a tail made of long replies.

### Realtime: the game running costs 1.20x in latency and nothing in task success

`eval_stream15_realtime.jsonl`, 2026-09-15. Same arm, same flags, **byte-identical
server code** (`439596e` vs `59c9596` differ only in `progress.md`, `run_arm.sh`
and archived results), driven by `model_evaluation_realtime.py` instead — which
does not suspend the game. 49656 requests, 375 episodes, 6.06 h, no errors and no
`fallback_reset`. Same 125 tasks × 3 rounds in the same order, so it pairs
run-for-run with the paused re-run.

| | paused | realtime | |
|---|---|---|---|
| task success | 0.563 | 0.565 | McNemar p = **1.000** (53 vs 54) |
| total ms p50 | 182 | 222 | ×1.22 |
| total ms p95 | 215 | 260 | ×1.21 |
| prefill ms | 77.6 | 96.6 | ×1.245 |
| ms/step | 10.89 | 13.30 | |
| accept | 0.578 | 0.581 | |
| tok/step | 2.612 | 2.634 | |

**Task success does not move.** 53 runs went to the paused arm and 54 to the
realtime one out of 375 — as close to a coin flip as the test can report. At
~222 ms per turn the world advances between observation and action, and on this
suite that costs nothing measurable. **The agent is not latency-limited at 220
ms.** Read it as an end-to-end statement about the two operating modes, not a
controlled latency experiment: the harnesses also differ in how they execute
actions, so this does not say "latency is free", only that going from frozen to
220 ms of real time did not show up in 375 paired runs.

It also independently reproduces the contention factor on a build and harness
the original measurement never saw. Prefill lands at **×1.245** against the
documented 1.24. Per decode step, bucketed by depth:

| kv | paused | running | ratio |
|---|---|---|---|
| 3609 | 10.79 | 12.82 | 1.189 |
| 6808 | 10.90 | 13.00 | 1.193 |
| 9539 | 10.98 | 13.13 | 1.196 |
| 12323 | 11.35 | 13.22 | 1.164 |
| 15050 | 11.58 | 13.33 | 1.151 |

Mean **1.179**, against the 1.21 on decode recorded earlier — the same effect,
slightly milder, which is what a different set of scenes putting a different load
on the GPU would do. Note this cannot test the *flatness* claim: a 15-frame
window pins depth to 3.6k-15k, where the earlier measurement spanned 8k-119k.

The two paused/running pairs this file now has, side by side. sawtooth@135 is the
production configuration and the original source of the 1.216×
(`eval_shortlist_gamepaused.jsonl` vs `eval_shortlist.jsonl`, 2026-09-09 build):

| | sawtooth@135 paused | running | × | streaming@15 paused | running | × |
|---|---|---|---|---|---|---|
| total p50 | 197 | 243 | 1.23 | 182 | 222 | 1.22 |
| total p95 | 265 | 328 | 1.24 | 215 | 260 | 1.21 |
| prefill ms | 100.2 | 123.8 | 1.24 | 77.6 | 96.6 | 1.245 |
| ms/step | 11.98 | 14.55 | 1.21 | 10.89 | 13.30 | 1.22 |
| accept | 0.587 | 0.587 | 1.00 | 0.578 | 0.581 | 1.01 |

**Two independent pairs, two builds, two harnesses, depths 4× apart, and the
multiplier is the same to two digits on every phase.** Acceptance is flat in both,
to three digits in the sawtooth pair. This is the strongest form the 1.216× claim
has been in; the only figure that moved is the depth-bucketed decode ratio above,
and only from 1.21 to 1.18.

And **acceptance is untouched by contention** — 0.578 → 0.581, tok/step 2.612 →
2.634 — which is the property that makes it the right instrument for the MTP work
above, now confirmed on a third harness.

Verified unchanged by the fix: the offline drift probe still reports KL 0.00013
mean and top-1 agreement 45/45 for streaming against a cold re-prefill. It has to
be — the draft head only proposes and g1's full-vocab `lm_head` verifies every
token, so no MTP cache policy can move the emitted distribution. The measurement
is there to catch the case where that reasoning is wrong about the code.

### Runaway episodes: both streaming runs, neither of the others

Turns that hit the 2048-token cap — replies degenerating into a repeated action
loop with no stop token:

| run | requests | runaway turns | where |
|---|---|---|---|
| streaming@15 (pre-fix) | 51577 | 33 | one episode, turns 352-372 |
| streaming@15 (mtp-evict) | 50298 | 13 | one episode, turns 603-614 |
| sawtooth@30 | 49283 | **0** | |
| recompute@15 | 48277 | **0** | |

The first run was written up here as "an event, not a rate". The second streaming
run reproduced it, which briefly looked like an arm effect — **and then the
realtime run, same arm and byte-identical server code, produced one.** So it is
not the arm on its own:

| run | arm | harness | capped turns |
|---|---|---|---|
| streaming pre-fix | sliding@15 | pause-tasks | 33 |
| streaming mtp-evict | sliding@15 | pause-tasks | 13 |
| **streaming realtime** | sliding@15 | **realtime** | **1** |
| sawtooth@30 | sawtooth | pause-tasks | 0 |
| recompute@15 | recompute | pause-tasks | 0 |

Two things ruled out. **Not a token cap artifact:** realtime caps at 1000 tokens
and the pause harness at 2048, so realtime should hit the cap *more* easily, not
less. **Not episode length:** the five runs have indistinguishable episode-length
distributions (p50 50, mean ~130, ~50 episodes of ≥400 turns each). And not one
bad task — the affected episodes are `ActivateElementalMonument/task1`,
`OpenChest/task10013` twice, `OpenChest/task10021`, `NPCInteraction/task19`.

What is left is an interaction: sliding window **and** the pause harness. A
hypothesis that fits all five cells, untested: streaming's context is always the
last 15 frames plus its own replies, so a stuck agent in a frozen world builds a
context of 15 near-identical frames paired with 15 near-identical actions, which
is a standard way to talk a model into a loop. Sawtooth resets every 30 turns and
never accumulates one; realtime keeps the world moving, so the frames differ even
when the agent is stuck. Testable offline by replaying a captured episode's
frames under each scheme — worth doing before deploying a sliding window, and not
done here.

They are 0.002-0.06% of turns, and they are what the multi-second buckets in the
streaming depth profiles are. They are excluded from the latency comparisons
above.

### The MTP cache can now saturate, and only a runaway can do it

`mtp_seq` reached `mtp_max_len` (16384) on 8 requests of the paused re-run — the
first time any run has touched the ceiling; the pre-fix streaming arm peaked at
3092, and the realtime run, which had only one capped turn, never came near it.
Turn-wise eviction is what made it reachable: the cache now survives, so a turn
that drafts enormously can pile up. All 8 are inside the runaway episode, where
five consecutive 2048-token turns each added ~3000 entries and took the cache
from 507 to the ceiling in five turns.

It is not a memory-safety problem. `flash_attn_with_kvcache` was tested directly
at the boundary: with `cache_seqlens` equal to the buffer length it neither
raises nor writes past the end — the append is silently dropped, and a canary
allocated after the cache is untouched.

Nor does it corrupt the book. `turn_mtp_counts` records the *observed* `mtp_seq`
delta, not the number of entries a turn tried to write, and `mtp_seq` is exactly
the fill pointer — so a saturating turn books the 412 slots it actually filled
and the next books 0. Sum still equals `mtp_seq`, each entry still names the
slots that turn owns, and eviction shifts by the right amount. The log shows it
draining and acceptance recovering to 0.6+ within three turns of the runaway
ending.

What it costs is drafting quality while saturated — acceptance fell to 0.24-0.26
on those turns — and that is a symptom of the runaway, not of the eviction
scheme. Left as is: 8 requests in 50298, self-healing, and the right fix is
upstream in whatever makes a reply loop for 2048 tokens.

## Measurement hazards (every one of these has produced wrong numbers here)

**L2 is 101 MB, larger than most single weight tensors.** Timing one weight in a
loop leaves it resident and reports up to 2.7 TB/s — above the physical limit.
`bench_sol.py` cycles a pool of distinct weights totalling >4× L2. Without this,
decode GEMMs measure 117% of SOL instead of 79%.

**A single timing of these kernels carries ±25-30% noise.** They run 20-900 µs
and are bandwidth-bound. An earlier revision of this file read that noise as
signal and claimed `fp8w_bf16a_gemm`'s Triton autotune was unstable across
process restarts, on the strength of a 9.04 → 16.38 ms spread in `decode-gemm`
totals and a 19.9 → 74.0 µs spread on `attn o`. **It is not.** The autotuner's
picks are byte-identical across processes, and a proper L2-cold sweep of all nine
configs confirms it selects the optimum (`BLOCK_N=32, BLOCK_K=128` for
[4096,4096] at M=4 — the alternatives are within 1.4×, not 2×). The spread came
from two defects in the harness, both since fixed: `_pool` capped the weight pool
at the layer count, so low-count shapes like `attn o` got 1.3× L2 and stayed
partly resident; and single-shot timings were quoted as exact. `timeit` now takes
a median over `reps` passes, and the ceiling measurements take a min (a ceiling
can only be depressed by interference, never inflated). With both fixed,
`decode-gemm` totals reproduce to ~1%.

Two things that sweep did establish: all nine configs are **bit-identical** —
`BLOCK_K` does not perturb the fp32 accumulation observably, so config choice is
a pure speed question — and the `BLOCK_K=64` variants never win on any shape at
any M, losing by 30-60%. They are dead weight in the autotune space, though
harmless, since the autotuner correctly avoids them.

**`n_steps` in server.jsonl is not steps.** `GraphExecutor.run` returns `drafted`,
which is 3× the real step count; `run_streaming` does the same. Anything computed
as `decode_ms / n_steps` is 3× low — divide by 3 first. This is **still true of
the logged field**, deliberately: every existing `eval_*.jsonl` carries the old
meaning, and silently redefining it would make old and new logs incomparable with
no marker. `verify()` no longer inherits the error (fixed in fd168a4, along with
the `ids0` NameError that made it raise after printing its results).

**`oracle.pt` is stale and `verify()`'s quality numbers are meaningless against
it.** It predates the Qwen3.5 migration: text-only records with no
`pixel_values`, top1 0.417 and KL 5.7 against a checkpoint the migration recorded
at top1 0.955 / KL 0.006. The function runs now, but regenerating the oracle from
an HF reference is a prerequisite to reading anything into its output.

## Reproducing

```
MODEL_PATH=/mnt/e/gi_llava_bc700_mix_5epoch/step-400/ python3 bench_sol.py ceilings
                                                                          decode-gemm
                                                                          decode-kernels
                                                                          attn
                                                                          prefill-gemm
MODEL_PATH=... MAX_LEN=131072 TRAIN_LEN=131072 python3 bench_sol.py phases
MODEL_PATH=... MAX_LEN=131072 TRAIN_LEN=131072 python3 bench_sol.py graphs
```

`phases` loads weights (~15.6 GB peak) and takes a few minutes; the rest need only
the config. To fit the production model instead, bucket a `server.jsonl` on
`kv_before` and regress `prefill_ms` / `decode_ms` against it.

The context-scheme arms, all needing only a GPU and the checkpoint:

```
MODEL_PATH=... MAX_LEN=131072 TRAIN_LEN=131072 python3 smoke_context_schemes.py
MODEL_PATH=... MAX_LEN=131072 TRAIN_LEN=131072 python3 drift_vs_recompute.py --turns 45
./run_arm.sh {streaming|sawtooth|recompute}      # then drive the harness from Windows
python3 compare_arms.py eval_stream15.jsonl eval_sawtooth30.jsonl eval_recompute15.jsonl \
    --tasks task_results/{streaming,sawtooth,recompute}.jsonl
```

`compare_arms.py` reproduces the paired-eval numbers in this file exactly
(`eval_paused` 14.56 ms/step vs `eval_shortlist_gamepaused` 11.98 — the −2.58
above), which is what validates it. Note it drops the one-in-47k request whose
first sampled token is already a stop token: it logs `n_steps=0`, and dividing by
it moves a mean ms/step from 11.98 to 8589.

---

# New checkpoint: General-Game-2700 (2026-09-16)

`ltzheng/Qwen3.5-9B-General-Game-2700`, a Megatron→HF export at training iteration
2700 off `Qwen/Qwen3.5-9B`, replacing `gi_llava_bc700_mix_5epoch/step-400`. Nothing
about the fused stack has to change for it: `config.json` is **identical
field-for-field** to the old checkpoint — hidden 4096, 32 layers (8 full / 24 GDN),
16 Q / 4 KV, head_dim 256, vocab 248320, `partial_rotary 0.25`, `rope_theta 1e7`,
mrope `[11,11,10]` interleaved, `mtp_num_hidden_layers 1`, ViT depth 27 — and all
775 tensor names match, MTP included. `chat_template.jinja`,
`preprocessor_config.json` and `processor_config.json` are byte-identical too.

## The export ships the base tokenizer, and it silently degrades the model

**Never point `MODEL_PATH` at the raw HF snapshot.** The export carries
`Qwen/Qwen3.5-9B`'s tokenizer: 33 added tokens, missing `<|action_start|>`
`<|action_end|>` `<|action_sep|>` `<|thought_start|>` `<|thought_end|>` at
248077-248081. Everything ≤248076 is untouched and nothing is renumbered, so it
loads, runs, and produces plausible-looking output — which is what makes it
dangerous.

The model is trained on those ids and still reaches for them. Embedding-row norms
against the untrained floor:

| | `embed_tokens` | `lm_head` |
|---|---|---|
| untouched tail (248082+) | 0.1992 (0.1941-0.2045) | 0.4267 (0.4238-0.4296) |
| 248077 `action_start` | 0.202 | **0.995** |
| 248078 / 248079 | 0.203 / 0.200 | 0.445 / 0.442 |
| 248080 / 248081 `thought_*` | 0.205 / 0.204 | 0.426 / 0.428 |

`lm_head` row 248077 took gradient; the embedding side did not, and the thought
rows sit at the floor (Instant mode never emits them). The norms alone are not
conclusive — the decisive test is behavioural. Same model, same frame, same
prompt, the only variable being whether the tokenizer has the five entries:

| | exported tokenizer | restored |
|---|---|---|
| prompt tokens | 2295 | **2178** |
| tags in the prompt | 0 special, 2 shredded runs | **24 special, 0 shredded** |
| tags in the reply | mixed plain-text and stray 248077/248078 | **all special ids** |
| well-formed | no — ran past `<\|im_end\|>` into garbage | **yes, stops at `<\|action_end\|>`** |

With the exported tokenizer each tag in the system prompt shreds into six
plain-text pieces (`<`, `|`, `action`, `_start`, `|`, `>`), the model mimics that
form from context but still emits 248078 to close, and 248078 decodes to `''` — so
`eval/utils.py`'s `.replace("<|action_end|>", "")` never fires and the action never
terminates. Restored, it emits the trained format exactly.

`gi_llava_bc700_mix_5epoch`'s tokenizer is byte-identical to the exported one in
BPE vocab, merges, normalizer, pre_tokenizer, post_processor, decoder and all 33
shared added tokens, differing *only* by those five entries. So `make_gg2700.sh`
takes it wholesale rather than hand-patching, symlinks the weights, and asserts the
round-trip. Build the checkpoint with it; `run_arm.sh` defaults `MODEL_PATH` there.

## Verified against HF on this checkpoint, with a control

`oracle.pt` is the June oracle for the *old* checkpoint on 13-token text prompts —
it cannot validate this one, and its prompts look nothing like a game turn.
`collect_oracle.py` collects the production shape instead (V4 prompt, one 1280x720
frame, Instant) and `verify()` now takes `ORACLE_PT`.

| | mean top1 | mean KL | decode | shortlist acc |
|---|---|---|---|---|
| **gg2700** | **1.000** | **0.137** | 11.09 ms/step | 49.3% |
| old checkpoint, same probe | 0.750 | 0.148 | 11.03 ms/step | 33.0% |

top1 is exact agreement with HF at the last prefill position, on all four records.
**Read KL against the control, not against the 0.006 in *History*** — that figure
is a 13-token text prefill; at a 2180-token multimodal one this stack sits near
0.14 regardless of checkpoint, and gg2700 is the cleaner of the two. Decode is
unchanged, as identical geometry requires.

Two artifacts of the probe, neither a defect. **Token match is meaningless here**:
`verify()` samples with `_gumbel_argmax` while the oracle records HF greedy, so it
reads 1/4 for gg2700 and 0/4 for the old checkpoint. And the first sampled token is
`<|action_sep|>` rather than `<|action_start|>` — **which was this oracle being
collected with `add_generation_prompt=True`**, i.e. with a `<think>\n` prefix the
model is neither trained nor served with. Read at the time as evidence that
`server.py`'s `_FIRST_TOK_IDS` forcing was doing real work; it is not. See *Never
build the prompt with `add_generation_prompt=True`* below. The KL of 0.137 quoted
above is measured through that same wrong prompt.

Fixed while collecting: `verify()`'s latency probe tiled the record to 23,480
tokens, which tiles its image placeholders while `pixel_values` still holds one
frame. A 158-token caption record hid this; a real turn carries 880 image tokens
and it fails outright. It now keeps the record once and pads with a non-vision
token.

The server paths pass too. `smoke_context_schemes.py` runs all three arms clean on
gg2700 — well-formed actions with real mouse deltas
(`<|action_start|>-240 0 0<|action_sep|>…`), and `recompute@15` re-prefilling 14879
tok/turn from 14 stored turns. And `drift_vs_recompute.py --turns 45`, the check
that incremental KV reproduces a cold re-prefill:

| arm | turns | top-1 | KL mean | KL max | evictions |
|---|---|---|---|---|---|
| streaming@15 | 45 | 1.000 | 0.00008 | 0.00030 | 30 |
| sawtooth@30 | 45 | 1.000 | 0.00000 | 0.00002 | 0 |
| recompute@15 | 45 | 1.000 | 0.00000 | 0.00000 | 0 |

Streaming holds top-1 45/45 at KL 8e-5, against the 1.3e-4 the old checkpoint
measured. Acceptance in that smoke reads 0.25-0.60, but it is a 3-frame synthetic
loop — indicative only, and not comparable to a real eval.

## First production run: faster and cleaner on every serving measure

`eval_gg2700_stream15.jsonl`, 2026-09-16. streaming@15 under the pause harness,
existing 4096 shortlist, 59873 requests over 376 episodes, 125 tasks x 3 rounds in
the same order as every arm above. Paired against `eval_stream15_mtpevict.jsonl`,
the old checkpoint's most recent run on the same arm.

| | old checkpoint | gg2700 | |
|---|---|---|---|
| **task success** | **0.563** | **0.171** | 161 vs 14, p < 0.001 |
| total ms p50 | 182 | **168** | |
| total ms p95 | 215 | **206** | |
| prefill ms | 77.6 | 77.1 | |
| decode ms | 98.6 | **83.3** | |
| ms/step | 10.89 | 10.83 | |
| accept | 0.578 | **0.600** | |
| tok/step | 2.612 | **2.698** | |
| steps/turn | 9.05 | 7.70 | |
| gen/turn | 23.63 | 20.77 | |
| malformed replies | 36 | **3** | |
| runaway turns (>=2048) | 13 | **0** | max 1541 |

**The serving stack is not the problem — on every mechanical measure gg2700 is the
better of the two.** It is 14 ms/turn faster, drafts better, emits fewer malformed
replies, and is the first streaming@15 pause-harness run ever to produce no runaway
episodes at all. Acceptance rising 0.578 → 0.600 on an unchanged shortlist is worth
noting on its own: the shortlist was built from the *old* model's replies.

**The 0.171 is expected, and it is not a regression to chase.** gg2700 is a
*pretrained* checkpoint: no instruction data and no reasoning data. The paired arm
is five epochs of Genshin-specific SFT. A pretrain scoring well below an SFT
model on a task-completion suite is the shape of the training difference, not a
fault in the checkpoint, the tokenizer fix or the serving path — and completing a
task is precisely what instruction data buys.

Note the run also moved the system prompt (`system_prefix` 1286-1306 against
1327-1347 is V4 against V3), so it is not a single-variable comparison either way.
That confound does not need resolving for this result: the training difference
already accounts for it, and no prompt revision turns a pretrain into an
instruction-following agent. **Do not quote 0.563 → 0.171 as a checkpoint
regression.** What this run is good for is everything in the table above it.

### What it actually does differently

Per-turn key usage, over every parsed reply:

| key | old | gg2700 | |
|---|---|---|---|
| `F` pickup/interact | 2.14% | **0.70%** | 3.1x less |
| `E` elemental skill | 5.17% | **1.96%** | 2.6x less |
| `MB` elemental sight | 0.40% | **4.72%** | **12x more** |
| `Tab` quick wheel | 0.69% | 0.00% | |
| `LB` attack | 12.29% | 11.50% | |
| turns with no key at all | 10.3% | 17.7% | |

It surveys instead of acting: a third the interaction presses, twelve times the
elemental sight, and nearly twice as many turns that move the mouse and press
nothing. That is exactly the shape of the failures — of the 20 tasks one arm swept
and the other lost entirely, all 20 favour the old checkpoint, and 19 of them are
`CollectGarbage` (12), `NPCInteraction` (4) and `OpenChest` (3), every one of which
needs `F`.

Worth recording because it cuts the other way: the old checkpoint emits `LSHIFT`
2986 times, a name that appears in no version of the legal-key list, and gg2700
emits the legal `Shift` instead. **gg2700 is the more prompt-compliant of the
two.** Whatever is wrong is not format compliance.

### recompute@15 baseline: the context scheme is free on this checkpoint too

`eval_gg2700_recompute15.jsonl`, 2026-09-17. Same checkpoint, same shortlist, same
125 tasks x 3 rounds, `--stateless` so every turn re-prefills the whole 15-frame
history. 61639 requests over 375 episodes. The two gg2700 arms differ by
`c21f9de..c441e98`, which touches `build_draft_vocab.py`, `progress.md`, results and
an unused `draft_vocab_gg2700.json` and **no server, infer or kernel code** —
`compare_arms` warns about the build mismatch, and for this pair the warning is
spurious.

| | gg2700 streaming@15 | gg2700 recompute@15 | old recompute@15 |
|---|---|---|---|
| task success | 0.171 | 0.160 | 0.581 |
| total ms p50 | **168** | 1341 | 1367 |
| total ms p95 | 206 | 1412 | 1447 |
| preprocess ms | 5.4 | 59.7 | 61.5 |
| prefill ms | 77.1 | 1162.4 | 1166.3 |
| decode ms | 83.3 | 99.1 | 118.6 |
| ms/step | 10.83 | 10.81 | 10.91 |
| accept | **0.600** | 0.416 | 0.400 |
| tok/step | 2.698 | 2.214 | 2.151 |
| steps/turn | 7.70 | 9.17 | 10.87 |
| prefill tok/turn | 901 | 14380 | 14326 |
| runaway turns | 0 | 0 | 0 |

**streaming vs recompute on gg2700: 42 A-only against 38 B-only, p = 0.738 — no
detectable difference, at 8.0x the latency.** That is the same verdict the three-arm
comparison reached on the old checkpoint, now replicated on a checkpoint that
differs from it in training regime, task success and output vocabulary. The result
is about the schemes, not about either model, which is what makes it worth having
twice.

**Acceptance decomposes exactly as the MTP-cache work predicts.** recompute is
`--stateless`: it resets every request, so the draft cache never warms, and it lands
at 0.416 against streaming's 0.600 on the identical shortlist and checkpoint. The
old recompute arm sits at 0.400. Both cold arms cluster near the 0.41 recorded for
the wiped cache, and both warm figures near 0.57-0.60 — so the gap is cache warmth,
not the checkpoint.

The cleanest model-vs-model comparison this file has is the two recompute arms,
since both run cold and both re-prefill the same ~14.3k tokens per turn. There
gg2700 is ahead on every serving measure — accept 0.400 → 0.416, decode 118.6 → 99.1
ms, steps/turn 10.87 → 9.17 — with prefill identical to 0.3% (1166.3 vs 1162.4),
as equal work on equal geometry requires. Task success is the training difference
and is not a serving measure; see above.

Also worth recording: `max n_generated` is **45** on recompute against 1541 on
streaming. A stateless arm cannot see its own previous replies, so the degenerate
repeated-action loop has nothing to feed on. That is consistent with the
sliding-window hypothesis above, though gg2700 produced no runaway on *either* arm,
so this run does not test it.

### What this run is and is not evidence for

The key-usage table is a description of how a pretrain behaves in this harness, not
a defect report. Read it that way, and read the survey-instead-of-act shape as the
same fact as the completion rate rather than a second finding.

So use this run for the mechanical column and nothing else. **Task success on a
pretrain is not a serving metric**, and the arms it can legitimately be compared
against are other runs of the same checkpoint — a shortlist rebuild, a context
scheme, a kernel change — where the training difference is held fixed. Against an
SFT arm it measures the training difference and nothing about this stack.

A control run of the old checkpoint on V4 was considered to separate prompt from
checkpoint, and is not worth its playtime: the training difference already accounts
for the gap, and no prompt revision turns a pretrain into an instruction-following
agent.

## The V4 system prompt

`prompts_genshin_v4.txt` is the received text, placeholders intact; the harness's
`eval/genshin/prompt.py` and `infer.SYSTEM_PROMPT` both resolve to it, verified
equal. Against V3: `dx > 0` → `dx>0`; the legal-key list drops `Cancel Clear
Pause` and gains `PrintScreen Insert Delete`; the keybinding table flips to
`action: KEY` order and loses its `# ` headers; `F3` is relabelled 折服 → 祈愿.
`eval/utils.py` already maps the three new key names — that half landed in
`4f61654`, and the prompt was the missing piece.

**Two traps in representing it.** The V4 text ends a line with a backslash
(`隐藏主界面: \`), and in a non-raw triple-quoted Python string that is a line
continuation: it eats the backslash *and* the newline and splices the line into
`**运行模式**`. V3 had the backslash at line start (`\: 隐藏主界面`), which was
merely a SyntaxWarning. `prompt.py` now uses `r"""`, and `infer.py` reads the file
rather than holding a literal. That also closes a drift that was already live: the
V3 literal in `infer.py` had straight quotes where the harness has curly ones in
下方"合法按键名称", so every bench importing `SYSTEM_PROMPT` measured a prefix
production never sends.

The benches read the prompt from the harness so they cannot drift from it, but
they pointed at `~/evaluation` — a separate clone that nothing keeps current. They
now read `/mnt/e/evaluation/GC-Hui/evaluation`, the checkout that actually drives
the runs, and fall back to the repo-local copy.


---

# checkpoint-2422 at 128k: the depth model holds (2026-09-18)

`genshin-llava019-qwen3.5-9b-128k/checkpoint-2422` — full-parameter BC SFT,
Genshin x3 + LLaVA 0.19, packed step 2422 of a 34604 cap (~2.88 game passes), MTP=1.
Config is identical field-for-field to both earlier checkpoints, 775 tensors with
all 15 MTP tensors, and **its tokenizer is exported correctly**: 38 added tokens
with the action set at 248077-248081, round-trip verified. No assembly step —
`MODEL_PATH` points straight at it, and `run_arm.sh` defaults there.

`run_arm.sh` gained the 128k pair, `streaming135` and `sawtooth135`. A 135-image
context at ~907 tokens/turn plus the 1290-token system prefix lands near 123.7k,
just under `MAX_LEN`. Note `--max-context-images` is **inert** under sawtooth:
`_advance_context_window` reads only `_cycle_images` on that path, which is also why
the old sawtooth arm's `--max-context-images 15` never did anything.

## The 128k depth ramp is within 2% of a model fitted months ago

`eval_stream135.jsonl`, 57408 requests over 375 episodes, `kv` p50 **123589** — this
is the first arm that actually spends its turns at full context rather than near it.

| kv | prefill ms | ms/step | total ms |
|---|---|---|---|
| 12.4k | 82.8 | 10.84 | 160.4 |
| 33.9k | 87.1 | 11.35 | 173.2 |
| 53.9k | 98.4 | 11.88 | 191.2 |
| 76.0k | 110.9 | 12.47 | 208.8 |
| 96.9k | 122.7 | 13.02 | 224.0 |
| 123.9k | 138.2 | 13.72 | 258.9 |

Prefill runs 82.8 → 138.2 over 111k of KV, **16.0 ms per 32k**, against the 16.34
that *The per-turn latency model* fitted on `eval_shortlist_gamepaused`. Decode runs
10.84 → 13.72, **0.83 ms per 32k**, against 7.17/8.77 = 0.82. Both terms land within
a couple of percent, on a different checkpoint, a different context scheme and four
times the depth the fit was taken over. **128k costs what the model says it costs**,
and there is no cliff at the top of the ramp.

**Acceptance is flat with depth: 0.605 at 124k against 0.600 at 15k.** Worth
recording because `mtp_kv_len` is 16384 and this is the first arm to spend most of
its turns far beyond it — the draft cache degrades gracefully rather than falling
off. One runaway turn in 57408, so the sliding-window question above is untouched.

## Task success, and why it is two variables

| | gg2700 streaming@15 | ckpt-2422 streaming@135 |
|---|---|---|
| task success | 0.171 | **0.269** (34 vs 71, p < 0.001) |
| total ms p50 | 168 | 231 |
| prefill / decode ms | 77.1 / 83.3 | 118.2 / 99.4 |
| accept | 0.600 | 0.605 |
| kv p50 | 14975 | 123589 |

This pair moves **both** the checkpoint and the context depth, so it does not
attribute. It is still an early snapshot — step 2422 of 34604, about 7% in — and it
sits well below the old Genshin SFT checkpoint's 0.563. Direction is right, cause is
not isolated. The single-variable question (streaming@135 vs sawtooth@135 on this
checkpoint) is not answered here.

## Never build the prompt with `add_generation_prompt=True`

**The chat template is disabled on both the training and the inference side.** The
model is trained on, and served with, a bare `<|im_start|>assistant\n` header —
which is why `server.py:_tokenise` calls `apply_chat_template` with
`add_generation_prompt=False` and appends that header itself.

`add_generation_prompt=True` does something else: the stock Qwen3.5 template ends
its generation branch with `<think>\n`, a generic reasoning prefix this model never
saw. Sending it is off-distribution and the model answers accordingly. Measured on
checkpoint-2422, same frames, same system prompt, the header the only variable:

| prompt | rank of `<\|action_start\|>` | p | top-1 |
|---|---|---|---|
| `add_generation_prompt=True` | 2159-6176 | ~0.00001 | 当前 / 根据, p≈0.12 |
| server style, no `<think>` | **0** | **0.9998** | `<\|action_start\|>` |

So the model needs no help: prompted the way it is served, it opens with
`<|action_start|>` at p=0.9998 and `server.py`'s `_FIRST_TOK_IDS` forcing is a
no-op. Nothing about this checkpoint makes that forcing load-bearing.

**This cost an afternoon and produced two wrong write-ups, so it is worth stating
plainly.** `collect_oracle.py` used `add_generation_prompt=True`, so every oracle in
this file before `oracle_ckpt2422_v2.pt` probed a prompt production never sends. The
symptoms it produced all looked like model findings and were not:

- checkpoint-2422 "writes prose in Instant mode" — it does not; the probe asked it
  to think.
- top1 0.500 with top-2 margins of 0.000-0.036 — the distribution is flat only
  because `<think>` put it there.
- the fix of appending `<|action_start|>` to sharpen the probe — a correct-looking
  patch over the wrong cause, since it forced the grammar rather than removing the
  prefix that suppressed it.
- gg2700 opening with `<|action_sep|>` rather than `<|action_start|>`, read above as
  evidence that first-token forcing was doing real work. Same artifact.

Built the server's way the gate reads **top1 1.000, KL 0.00001** on checkpoint-2422
— against 0.044 and then 0.0063 from the two broken versions. A KL of 1e-5 is the
number to compare future checkpoints against; treat anything in this file quoting
0.006-0.14 as measured through the wrong prompt.

---

# gi_insr_0916_128K: instruction+reasoning data, 0.269 → 0.707 (2026-09-19)

`weihaotan/gi_insr_0916_128K`, SFT continued **from checkpoint-2422 itself**
(`args.json`: `model: .../genshin-llava019-qwen3.5-9b-128k/checkpoint-2422`), on
`genshin_instruct_reasoning_0916_action_repaired`, `max_length` 131072,
`loss_scale: default+ignore_empty_think`.

`config.json`, `chat_template.jinja`, `tokenizer.json`, `tokenizer_config.json`,
both processor configs and the tensor index are **byte-identical** to
checkpoint-2422 — only the weight shards differ. Tokenizer exported correctly, 38
added tokens with the action set at 248077-248081. Gate: **top1 1.000, KL 0.00003**,
token match 3/4 despite `verify()` sampling with gumbel against a greedy oracle.

**This is the cleanest comparison in this file.** Same base checkpoint, same arm,
same 135-frame depth, same shortlist, same 125 tasks x 3 rounds in the same order.
Instruction+reasoning data is the only variable. Both arms ran Instant.

| | ckpt-2422 | gi_insr_0916 | |
|---|---|---|---|
| **task success** | 0.269 | **0.707** | 20 vs 184, p < 0.001 |
| steps to completion | 69.7 | **59.8** | |
| steps per episode | 153.1 | **105.1** | |
| total ms p50 | 231 | **223** | |
| total ms mean | 224 | 226 | |
| total ms p95 | 289 | 318 | |
| prefill ms | 118.2 | 116.0 | |
| decode ms | 99.4 | 105.3 | |
| ms/step | 12.75 | 12.61 | |
| accept | 0.605 | 0.568 | |
| tok/step | 2.688 | 2.510 | |
| steps/turn | 7.78 | 8.36 | |
| runaway turns | 1 | **0** | max reply 4113 → 1104 chars |

**0.707 is the best number any checkpoint has produced here**, against 0.563 for the
old Genshin SFT model that was production, and 0.269 for the checkpoint this was
trained from. It also finishes what it finishes in fewer steps (69.7 → 59.8) and
spends fewer steps per episode overall (153.1 → 105.1), which is why the run is
39416 requests against 57408 for the same 375 episodes — and why its `kv` p50 is
*lower* (103.7k vs 123.6k) despite an identical 135-frame window. Shorter episodes
reach full depth less often. Do not read that as a shallower arm: `n_history` 134 /
`n_cached` 135 on every steady-state turn, verified before the run was allowed to
proceed.

**Latency is unchanged.** p50 223 vs 231, prefill 116.0 vs 118.2, ms/step 12.61 vs
12.75, and the depth ramp overlays the old one row for row (83.6/86.4/97.8/109.8
against 82.8/87.1/98.4/110.9 at matched buckets). Reply shape is identical too —
`n_generated` p50 20, `reply_chars` p50 133 in both. **Instruction+reasoning data
cost nothing at serving time in Instant mode.** p95 is the one number that moved,
289 → 318.

**It did not reason, which is what Instant means.** `started_thinking` fired on 11
of 39416 turns (0.03%), against 0 for ckpt-2422 and 10 of 50298 for the old SFT
model. So this is a clean Instant-mode reading and the reasoning capability is
untested — see below.

**Acceptance fell 0.605 → 0.568** (tok/step 2.688 → 2.510, steps/turn 7.78 → 8.36),
and it is the one regression here. The shortlist is unchanged and was built from a
*different* model's replies, so some of this is shortlist mismatch rather than the
checkpoint. It cost nothing visible — ms/step still improved — but a rebuild off
this run's replies is the obvious next measurement, and `build_draft_vocab.py`
takes the log directly.

## Untested: Adaptive Thinking

Everything above is Instant. The reasoning half of what this model was trained for
has not been exercised: `--reasoning` on the mainstory harness switches the prompt
to Adaptive Thinking, and `--force-thinking-steps N` forces a thought on turn N
after N-1 action-only turns. Two things to expect when it is turned on, neither a defect:

- **Latency stops being comparable to this table.** A thought turn generates far
  more tokens than the 20-token action turns these numbers are built on.
- **Acceptance will likely fall further on thought turns.** The shortlist is built
  from action-only replies, and prose has a far wider distribution — 231 distinct
  ids for the action-only pretrain against 1091 for the SFT model. `DRAFT_VOCAB=0`
  switches to the full-vocab draft head and is the clean reading; no rebuild needed
  to get it.

---

# Rejected experiments

## Full-prefill MTP (cbde1f3, reverted in f449dca) — REJECTION IS UNSAFE, RE-MEASURE

Running the MTP layer over every prefill token instead of the last one raised
acceptance 0.585 → 0.626 and tok/step 2.695 → 2.811 (+4.3%), but cost **+25.8%
ms/step** and **+30% per turn ex-preprocess** (223.8 → 290.7 ms). Both terms
regressed: prefill's kv=0 intercept 70.1 → 104.8 ms (the layer's GEMMs now run
over all ~892 tokens) and its slope 18.5 → 25.1 per 32k (the draft head attends an
MTP cache that grows with the whole episode). Drafting better lost to drafting
cheaper.

**The intercept it was rejected for was inflated by a bug in the experiment, and
the shortlist has since removed most of the rest.** Two independent corrections:

1. *The discarded-logits bug.* cbde1f3 added `_mtp_body(logits_last_only=...)`
   specifically so the full-length pass would skip the `lm_head` at non-final
   positions — but applied it per **chunk**: `logits_last_only=(c1 == T)`. With
   `MTP_PREFILL_CHUNK=128` and T=892 that is 7 chunks, so only the last one
   trimmed. Chunks 1-6 ran the **full-vocab** `lm_head` over 128 rows each —
   **768 of 892 rows** — and `mtp_logits` was reassigned on the next iteration,
   so every one of those results was thrown away. Measured on this GPU:
   `fp8w_bf16a_gemm` at M=128 against [248320, 4096] is 1.349 ms, so the waste is
   **6 × 1.349 = 8.15 ms per prefill, ~24% of the +34.7 ms intercept
   regression**.
2. *The shortlist.* cbde1f3 predates cf14f60, so `_mtp_body` used the full-vocab
   head. It now uses the [4096, 4096] draft head, which is **0.046 ms at M=128**.
   The same seven calls cost 0.32 ms today against 8.9 ms then — about **8.6 ms
   off the intercept**, whether or not the bug is fixed.

That accounts for roughly 8-9 of the 34.7 ms. **It does not overturn the
rejection** — some 26 ms of intercept and the whole +6.6 ms/32k slope are
unexplained by either correction, and the slope is genuine work (the draft head
attending a cache that grows with the episode). But the conclusion now rests on a
number that was never clean, and the acceptance prize is real: headroom item 9
values 0.585 → 0.70 at ~19 ms/turn, and this got 0.626 of the way for free.
Re-run it with the flag fixed (`logits_last_only=True` on every chunk, or just
skip the head entirely off the final chunk) before treating it as settled.

Note when A/B-ing from logs: `eval_paused.jsonl` and `eval_mtp.jsonl` are **not** a
single-commit pair — 0c52673 landed between them and is worth −13.9 ms of
preprocess. Check commit timestamps against run start times, not just the startup
record's config fields.

## Sliding window on MTP attention

Tried as a rescue for the above and abandoned before landing. A window can only
touch the slope, and the intercept alone was +35 ms — **but see the correction
above: that +35 was ~8-9 ms of avoidable `lm_head` work, so the premise for
abandoning this is weaker than it looked.** The depth/acceptance curve is
also much flatter than assumed — 0.593 at 4k MTP entries to 0.619 at 32k — so a
span that pays for itself would be in the hundreds of entries, which is a
different change.

## Per-tensor FP8 for prefill (deferred, not rejected)

See headroom item 7. The blocker is the fused norm+quant kernel, not the GEMM.

---

# History

Numbers in this section are superseded by *Current state*; several describe
kernels that no longer exist. Retained for design rationale. Full prior revision,
including the pre-Step-19 per-kernel tables, is in git.

## Step 17 — migration to Qwen3.5-9B

From 0.8B: HIDDEN 1024→4096, INTER 3584→12288, N_LAYERS 24→32, Q_HEADS 8→16,
KV_HEADS 2→4, GDN asymmetric (16 key heads / 32 value heads), separate `lm_head`
(`tie_word_embeddings=false`). Quality after migration: top1 0.955, KL 0.006,
exact token match against the HF oracle.

## Step 19 — wFP8 + aBF16 decode kernel

Replaced the decode activation-quantisation path with a single Triton kernel:
`fused_rms_norm_fp8` → `_scaled_mm` (CUTLASS row-wise) became `gemma_rms_norm` →
`fp8w_bf16a_gemm`. At M=2 `fp8_quant_act` alone cost 0.08-0.13 ms per call, ~10
calls/layer × 32 layers of pure launch-bound quant overhead; eliminating
activation quantisation removed it. **This is why decode-path advice about
`_scaled_mm` row-wise epilogues no longer applies — that call is gone from
decode, though it is still what prefill uses.**

Design notes worth keeping:
- **Why not split-K**: `@triton.autotune` benchmarks every config, and all of them
  would accumulate into the same atomic buffer, corrupting results. A workspace
  of shape `[SPLIT_K, M, N]` needs SPLIT_K before the autotuner picks it. Small
  BLOCK_N with a 1D grid gets the same CTA saturation without the correctness
  problem — for N=4096, BLOCK_N=16 gives 256 CTAs on 170 SMs.
- **BF16 silu_mul / sigmoid_mul**: at small M these tensors are a few KB;
  eager `F.silu(gate) * up` is negligible against weight bandwidth.
- **fused_add_rms_norm split** into `x.add_()` + `gemma_rms_norm()`: one more
  kernel, but it drops the per-row FP8 quant epilogue that was the bottleneck.

## KV cache eviction (`evict_oldest_turn`)

- Shifts GQA KV buffers in place from `system_prefix_len`; window measured in
  turns, with `evict_count` taken from the `kv_seq` delta across prefill+decode so
  it tracks response length.
- GDN recurrent state is deliberately not evicted — it is a compressed summary of
  all past tokens and has no per-turn structure to remove.
- `req.pos` is not rewound: new tokens keep their absolute RoPE position, leaving a
  positional gap, matching HF `DynamicCache` eviction.
- MTP KV is decode-step-granular, so a token-unit `evict_count` is meaningless
  there; `mtp_seq.zero_()` instead and let it re-warm. **Superseded** — the
  premise was right and the conclusion cost ~18 ms/turn, because under a sliding
  window "let it re-warm" means never. Evicted turn-wise since, off a booked
  per-turn `mtp_seq` delta; see *Headroom* item 2.

Bugs found and fixed while building it: `net_tokens` counted prefill tokens only,
leaving generated tokens of an evicted turn behind; a negative slice end wrapped
instead of erroring when `mtp_seq < evict_count`; `copy_()` on overlapping slices
needed a `.clone()` of the source.

## OpenAI-compatible server (`server.py`)

`POST /v1/chat/completions` (accepts base64 image parts), `POST /reset`,
`GET /health`. 1:1 game-instance mapping, no context switching: state persists
across requests and each call prefills only the new user message. The system
prefix is measured once by `apply_chat_template` difference and excluded from
eviction. On each request `n_history` from the client is compared against the
server's `n_cached` and `evict_oldest_turn` realigns them.

Connect an eval client with `MODEL_BASE_URL=http://localhost:8000/v1`,
`MODEL_API_TOKEN=x`, `MODEL_NAME=qwen3.5`, `--model-provider api`, and call
`/reset` between episodes.
