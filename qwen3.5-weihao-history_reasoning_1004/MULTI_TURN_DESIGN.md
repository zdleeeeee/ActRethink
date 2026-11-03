# Multi-Turn Inference: KV and GDN State Management

## Overview

The model is a hybrid attention + GDN (Gated Delta Network) architecture. Multi-turn inference
requires careful management of two distinct state types: the GQA KV cache and the GDN recurrent
state. Getting either wrong causes silent divergence that compounds across turns.

---

## Turn Structure in KV

Each turn contributes exactly these token ranges to the KV sequence:

```
<|im_start|>user\n <IMAGE_PADS> <|im_end|>\n <|im_start|>assistant\n   ← user-turn prefill
<|action_start|> dx dy wheel <|action_sep|> keys... <|action_end|>      ← decode loop output
<|im_end|>\n                                                             ← closing prefill
```

### Generation prompt: no `<think>` tokens

`apply_chat_template(..., add_generation_prompt=True)` on Qwen3.5 appends
`<|im_start|>assistant\n<think>\n`. This `<think>` token must NOT appear in the KV history
because training-data assistant turns start directly with `<|action_start|>`.

**Fix:** use `add_generation_prompt=False` and manually append `"<|im_start|>assistant\n"`.

```python
text = proc.apply_chat_template(msgs, add_generation_prompt=False, tokenize=False) \
       + "<|im_start|>assistant\n"
```

The first generated token is forced to `<|action_start|>` (token id 248077) to suppress
thinking without polluting KV.

### Reply storage: no duplicate assistant header

The assistant header `<|im_start|>assistant\n` is already in KV from the generation prompt.
Any reply prefill must NOT include it again:

```python
# WRONG — creates duplicate header, 7-token positional mismatch:
reply_text = f"<|im_start|>assistant\n{content}<|im_end|>\n"

# CORRECT:
reply_text = f"{content}<|im_end|>\n"
```

---

## Actual Inference vs. GT-Replay: Two Different Patterns

### Actual inference (no ground truth)

The decode loop updates both the GQA KV cache and the GDN recurrent state token-by-token as
tokens are generated. When the loop finishes, those states already correctly reflect the
generated reply. No re-prefill of the reply content is needed or desired.

The decode loop stops at `<|action_end|>` (token 248078). The only thing left is to close the
assistant turn in KV with the two tokens that follow it in training data:

```python
gen, rate, _ = ex.run(req, tok_id, init_draft, ...)   # GDN and KV updated as tokens are emitted
# Close the assistant turn; do NOT re-prefill the reply content.
close_ids = tok("<|im_end|>\n", add_special_tokens=False, return_tensors="pt").input_ids.to(DEVICE)
ex.prefill(req, close_ids)
```

### GT-replay / evaluation (ground truth overrides prediction)

When replaying training data we want KV and GDN to reflect the GT reply, not the model's
prediction. But `ex.run()` has already updated both states with the predicted tokens.

The fix: snapshot state before decode, run decode to get the prediction for comparison, then
roll back and prefill the GT instead.

```python
logits, init_draft = ex.prefill(req, user_turn_ids, ...)   # state at position P
saved = _save_exec_state(ex, req)                           # snapshot

gen, _, _ = ex.run(req, tok_id, init_draft, ...)            # req.pos → P+N, GDN contaminated
pred = tok.decode(gen, skip_special_tokens=False)

_restore_exec_state(ex, req, saved)                         # roll back to P
reply_ids = tok(f"{gt}<|im_end|>\n", add_special_tokens=False, ...).input_ids.to(DEVICE)
ex.prefill(req, reply_ids)                                  # GT lands at correct position P
```

`_save_exec_state` snapshots: `req.pos`, `ex.kv_seq`, `ex.mtp_seq`, and all GDN `conv`/`rec_in`
tensors. The KV attention slots written during decode (positions `P..P+N`) are overwritten by
the GT prefill — no explicit KV rollback needed. The GDN state must be rolled back explicitly
because it has no overwrite semantics (it is an integral, not a cache).

---

## GDN Incremental vs. Full-Context Divergence

Even with correct state management, small numerical differences remain between our incremental
prefill and HF's full-context re-prefill. Root cause: `chunk_gated_delta_rule` uses float32
recurrent state; processing a long sequence in many small chunks accumulates floating-point
error differently than processing it as one block. Over 30 turns this produces ~26% disagreement
on mouse displacement values (e.g. our `100` vs HF `105`) while categorical outputs (key
presses, noop/action decision) largely agree. This is architectural, not a bug.

---

## Comparison with HF (batch_compare_jsonl results, 3 samples × 30 turns)

| Fix applied | our==GT | hf==GT | our==hf |
|-------------|---------|--------|---------|
| baseline (wrong </think>, no rollback) | 41% | 51% | 56% |
| correct generation prompt + reply format | 43% | 51% | 58% |
| + decode state rollback before GT prefill | 51% | 51% | 74% |

---

## What GT-Replay Does and Does Not Measure

The GT-replay test (save/restore + GT prefill each turn) measures **single-step accuracy given
perfect history**: at each turn the model sees clean ground-truth context for all prior turns,
then predicts the next action. This is an optimistic upper bound.

It does NOT measure compounding error across rounds. In deployment the model's own predictions
become the context for future turns. A wrong action at turn 2 changes the game state; all
subsequent turns are conditioned on that diverged history. The model is increasingly
out-of-distribution compared to training data, and errors compound.

### Evaluation modes from most optimistic to most realistic

| Mode | History in KV | Images | What it measures |
|------|--------------|--------|-----------------|
| GT-replay | GT actions | GT screenshots | Single-step accuracy, no drift |
| Auto-regressive replay | Model's own predictions | GT screenshots | Compounding prediction error, no visual feedback loop |
| Closed-loop (online) | Model's own predictions | Live game screenshots | True agent performance |

Auto-regressive replay is approximated by `infer_multi` — predictions are stored in KV (no
save/restore, no GT overwrite), GT screenshots are fed as observations. The gap between
GT-replay accuracy and auto-regressive accuracy quantifies how much compounding error hurts.
True closed-loop evaluation requires running the game engine and is not possible offline.
