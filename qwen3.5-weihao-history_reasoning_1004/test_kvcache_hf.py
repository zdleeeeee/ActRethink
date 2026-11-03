"""
Compare output quality across different MAX_TURNS (sliding window) configs.

Runs the same fixed sequence of frames through each config and prints
outputs side-by-side so degradation from aggressive eviction is visible.
MAX_TURNS=inf means no eviction — used as the quality baseline.

Usage:
    python -m eval.test_kvcache
"""

import math
import os
import sys
from collections import deque
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from transformers.cache_utils import DynamicLayer

MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "/home/ubuntu/.cache/modelscope/hub/models/Qwen/Qwen3.5-9B",
)
DTYPE  = getattr(torch, os.getenv("DTYPE", "bfloat16"))
DEVICE = os.getenv("DEVICE", "cuda")

SCREENSHOTS = [
    Path(__file__).parent / "test_data/screenshots/eval_find_car.png",
    Path(__file__).parent / "test_data/screenshots/eval_pick_up_item.png",
]
TOTAL_TURNS = 10

# Instructions that refer to prior actions so context window size matters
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

CONFIGS = [1, 2, 5, math.inf]   # MAX_TURNS values to compare

# ---------------------------------------------------------------------------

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


def cache_seq_len(cache) -> int:
    return 0 if cache is None else cache.get_seq_length()


def evict_oldest(cache, evict_count: int, system_prefix_len: int):
    # Qwen3.5 is a hybrid GDN/GQA model.
    # GQA layers (DynamicLayer) hold explicit KV tensors — we slice out the oldest tokens.
    # GDN layers (LinearAttentionLayer) hold a fixed-size recurrent state that implicitly
    # retains a compressed summary of all past tokens; they are not evictable and are left
    # untouched.  This means eviction is partial: GQA loses the oldest turn's exact tokens
    # while GDN continues to carry their compressed representation.
    offset = system_prefix_len
    for layer in cache.layers:
        if not isinstance(layer, DynamicLayer) or not layer.is_initialized:
            continue
        k, v = layer.keys, layer.values
        layer.keys   = torch.cat([k[..., :offset, :], k[..., offset + evict_count:, :]], dim=-2)
        layer.values = torch.cat([v[..., :offset, :], v[..., offset + evict_count:, :]], dim=-2)


def prefill_and_decode(model, processor, inputs: dict, cache, max_new: int = 64):
    with torch.no_grad():
        out = model(**inputs, past_key_values=cache, use_cache=True)
    cache = out.past_key_values
    n_prefill = inputs["input_ids"].shape[1]

    eos = processor.tokenizer.eos_token_id
    generated = []
    next_logits = out.logits[:, -1, :]
    with torch.no_grad():
        for _ in range(max_new):
            nid = next_logits.argmax(dim=-1, keepdim=True)
            generated.append(nid.item())
            if nid.item() == eos:
                break
            step = model(input_ids=nid, past_key_values=cache, use_cache=True)
            cache = step.past_key_values
            next_logits = step.logits[:, -1, :]

    return processor.decode(generated, skip_special_tokens=True), n_prefill + len(generated), cache


def run_session(model, processor, system_prefix_len: int, max_turns) -> list[dict]:
    """Run one full session with the given max_turns window. Returns per-turn records."""
    pils  = [Image.open(p).convert("RGB") for p in SCREENSHOTS]
    cache = None
    turn_token_counts: deque[int] = deque(maxlen=None if math.isinf(max_turns) else int(max_turns))
    results = []

    for turn in range(1, TOTAL_TURNS + 1):
        pil         = pils[(turn - 1) % len(pils)]
        instruction = INSTRUCTIONS[turn - 1]
        evicted     = False

        if not math.isinf(max_turns) and len(turn_token_counts) == int(max_turns):
            evict_oldest(cache, turn_token_counts[0], system_prefix_len)
            evicted = True

        user_content = [{"type": "image", "image": pil}, {"type": "text", "text": instruction}]
        messages = (
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_content}]
            if turn == 1 else
            [{"role": "user", "content": user_content}]
        )

        text   = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[pil], return_tensors="pt", padding=True).to(DEVICE)

        reply, n_tokens, cache = prefill_and_decode(model, processor, inputs, cache)
        net_tokens = n_tokens - (system_prefix_len if turn == 1 else 0)
        turn_token_counts.append(net_tokens)

        results.append({
            "turn":       turn,
            "instruction": instruction,
            "evicted":    evicted,
            "cache_len":  cache_seq_len(cache),
            "reply":      reply,
        })
        print(f"  turn {turn:>2} {'[evict]' if evicted else '       '} {reply[:70]}")
        sys.stdout.flush()

    return results


def main():
    print(f"Loading model from {MODEL_PATH} ...")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_PATH, torch_dtype=DTYPE, device_map=DEVICE
    ).eval()
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    system_prefix_len = measure_system_prefix_len(processor)
    print(f"Model loaded. System prefix: {system_prefix_len} tokens.\n")

    all_results: dict[int | float, list[dict]] = {}

    for max_turns in CONFIGS:
        label = "inf" if math.isinf(max_turns) else str(int(max_turns))
        print(f"=== MAX_TURNS={label} {'(no eviction — baseline)' if math.isinf(max_turns) else ''} ===")
        all_results[max_turns] = run_session(model, processor, system_prefix_len, max_turns)
        print()

    # --- side-by-side comparison ---
    col = 38
    header = f"{'Turn':<6}" + "".join(
        f"{'MAX_TURNS=' + ('inf' if math.isinf(c) else str(int(c))):<{col}}" for c in CONFIGS
    )
    print("=" * len(header))
    print("SIDE-BY-SIDE COMPARISON")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for i in range(TOTAL_TURNS):
        row = f"{i+1:<6}"
        for c in CONFIGS:
            r = all_results[c][i]
            cell = ("* " if r["evicted"] else "  ") + r["reply"]
            row += f"{cell[:col-1]:<{col}}"
        print(row)
    print()
    print("* = eviction fired this turn")


if __name__ == "__main__":
    main()
