"""
Multi-turn KV-cache eviction test for the fused Qwen3.5 impl.
Mirrors eval/test_kvcache.py but uses GraphExecutor from infer.py.

Runs the same fixed sequence of frames through several MAX_TURNS configs
(including inf = no eviction as quality baseline) and prints outputs
side-by-side so degradation from aggressive GQA eviction is visible.

GDN layers retain compressed context regardless of eviction (same hybrid
property as the HF model), so degradation is expected to be mild.

Usage:
    MODEL_PATH=... python qwen3.5/test_kvcache.py
"""

import math
import os
import sys
from collections import deque
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor

# infer.py lives in the same directory; add it to the path
sys.path.insert(0, str(Path(__file__).parent))
import infer
from infer import (
    GraphExecutor, Req, _prefill,
    MODEL_PATH, DEVICE, DTYPE,
    IMAGE_TOKEN_ID,
)

# ── config ────────────────────────────────────────────────────────────────────

SCREENSHOTS = [
    Path(__file__).parent / "test_data/screenshots/eval_find_car.png",
    Path(__file__).parent / "test_data/screenshots/eval_pick_up_item.png",
]
TOTAL_TURNS = 10
CONFIGS     = [1, 2, 5, math.inf]

INSTRUCTIONS = [
    "What do you see? What is the best immediate action?",
    "Has the scene changed from before? What should you do next?",
    "Given what you have done so far, what is the logical next step?",
    "Are you making progress? What action continues the task?",
    "Given your action history, what should you do now?",
    "The previous actions brought you here. What is next?",
    "Looking at the current state versus where you started, what remains to do?",
    "Have your previous actions been effective? What should change?",
    "Summarise what has happened and decide the next action.",
    "Final assessment: based on all prior context, what is the single best action?",
]

SYSTEM_PROMPT = (
    "You are a video game AI agent controlling a character in Cyberpunk 2077. "
    "Given a screenshot and the conversation history, output the single best next "
    "action as one short imperative sentence. Do not explain your reasoning."
)

# ── helpers ───────────────────────────────────────────────────────────────────

def measure_system_prefix_len(processor) -> int:
    with_sys    = processor.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "x"}],
        tokenize=False, add_generation_prompt=False,
    )
    without_sys = processor.apply_chat_template(
        [{"role": "user", "content": "x"}],
        tokenize=False, add_generation_prompt=False,
    )
    return (
        processor.tokenizer(with_sys,    return_tensors="pt").input_ids.shape[1]
      - processor.tokenizer(without_sys, return_tensors="pt").input_ids.shape[1]
    )


def encode_turn(processor, pil: Image.Image, instruction: str,
                with_system: bool) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Return (input_ids, pixel_values, grid_thw) on DEVICE."""
    user_content = [{"type": "image", "image": pil}, {"type": "text", "text": instruction}]
    messages = (
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_content}]
        if with_system else
        [{"role": "user", "content": user_content}]
    )
    text   = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, images=[pil], return_tensors="pt", padding=True)
    ids    = inputs.input_ids.to(DEVICE)
    pv     = inputs.pixel_values.to(DEVICE, dtype=DTYPE) if "pixel_values" in inputs else None
    thw    = inputs.image_grid_thw.to(DEVICE)             if "image_grid_thw" in inputs else None
    return ids, pv, thw


def greedy_decode(ex: GraphExecutor, req: Req, logits, init_draft,
                  max_new: int = 64) -> list[int]:
    """Simple greedy loop (no speculative) for correctness testing."""
    generated = [logits[0, -1].argmax().item()]
    tok_id    = torch.tensor([[generated[-1]]], dtype=torch.long, device=DEVICE)
    eos       = 248044   # eos_token_id from config

    # run() is the speculative loop; for simplicity use its output directly
    tokens, _, _ = ex.run(req, tok_id, init_draft, max_new_tokens=max_new)
    return tokens


# ── session runner ────────────────────────────────────────────────────────────

def run_session(ex: GraphExecutor, processor, system_prefix_len: int, max_turns) -> list[dict]:
    pils  = [Image.open(p).convert("RGB") for p in SCREENSHOTS]
    req   = Req()
    turn_token_counts: deque[int] = deque(maxlen=None if math.isinf(max_turns) else int(max_turns))
    # Eviction spins retained keys back by the evicted turn's M-RoPE span, which an
    # image turn compresses well below its token count — track both.
    turn_rope_counts:  deque[int] = deque(maxlen=None if math.isinf(max_turns) else int(max_turns))
    results = []

    ex.reset()

    for turn in range(1, TOTAL_TURNS + 1):
        pil         = pils[(turn - 1) % len(pils)]
        instruction = INSTRUCTIONS[turn - 1]
        evicted     = False

        if not math.isinf(max_turns) and len(turn_token_counts) == int(max_turns):
            ex.evict_oldest_turn(req, turn_token_counts[0], system_prefix_len,
                                 rope_count=turn_rope_counts[0])
            evicted = True

        ids, pv, thw = encode_turn(processor, pil, instruction, with_system=(turn == 1))
        n_tokens     = ids.shape[1]

        kv_before          = ex.kv_seq.item()
        rope_before        = req.rope_pos
        logits, init_draft = ex.prefill(req, ids, pixel_values=pv, grid_thw=thw)
        tokens             = greedy_decode(ex, req, logits, init_draft, max_new=48)
        reply              = processor.tokenizer.decode(tokens, skip_special_tokens=True)

        # Count prefill+decoded KV tokens for this turn; exclude system prefix (never evicted).
        net_tokens = ex.kv_seq.item() - kv_before - (system_prefix_len if turn == 1 else 0)
        net_rope   = req.rope_pos - rope_before - (system_prefix_len if turn == 1 else 0)
        turn_token_counts.append(net_tokens)
        turn_rope_counts.append(net_rope)

        results.append({
            "turn":      turn,
            "evicted":   evicted,
            "kv_seq":    ex.kv_seq.item(),
            "reply":     reply,
        })
        print(f"  turn {turn:>2} {'[evict]' if evicted else '       '} kv={ex.kv_seq.item():>5}  {reply[:65]}")
        sys.stdout.flush()

    return results


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"Loading weights from {MODEL_PATH} ...")
    w  = infer.load_weights(MODEL_PATH)
    ex = GraphExecutor(w)
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    system_prefix_len = measure_system_prefix_len(processor)
    print(f"Ready. System prefix: {system_prefix_len} tokens.\n")

    all_results: dict = {}

    for max_turns in CONFIGS:
        label = "inf" if math.isinf(max_turns) else str(int(max_turns))
        print(f"=== MAX_TURNS={label} {'(no eviction — baseline)' if math.isinf(max_turns) else ''} ===")
        all_results[max_turns] = run_session(ex, processor, system_prefix_len, max_turns)
        print()

    col    = 38
    header = f"{'Turn':<6}" + "".join(
        f"{'MAX_TURNS=' + ('inf' if math.isinf(c) else str(int(c))):<{col}}" for c in CONFIGS
    )
    sep = "=" * len(header)
    print(sep)
    print("SIDE-BY-SIDE COMPARISON")
    print(sep)
    print(header)
    print("-" * len(header))
    for i in range(TOTAL_TURNS):
        row = f"{i+1:<6}"
        for c in CONFIGS:
            r    = all_results[c][i]
            cell = ("* " if r["evicted"] else "  ") + r["reply"]
            row += f"{cell[:col-1]:<{col}}"
        print(row)
    print("\n* = eviction fired this turn")


if __name__ == "__main__":
    main()
