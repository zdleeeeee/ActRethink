"""
Test whether the new model produces <|action_start|> as its first token
without any forcing, when prompted with the infer.py format.

The old bug: training data had spurious <think>\n\n</think> prefixes,
so the model always started with <think> (or <|thought_start|>) and we
had to hard-force <|action_start|> as a bandaid.

Usage:
    MODEL_PATH=/path/to/checkpoint python test_first_token.py
    MODEL_PATH=/path/to/checkpoint python test_first_token.py --n 5   # repeat on N screenshots
"""

import argparse
import os
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    "/home/ubuntu/.cache/huggingface/hub/models--zhiyuanhucs--sft/snapshots/fb8ec76349a072cec7b6b00bcc5f2cd3e9bcc54e",
)
DEVICE = "cuda"
DTYPE  = torch.bfloat16

# infer.py V3 system prompt (Instant mode — should produce <|action_start|> only)
INSTANT_SYSTEM_PROMPT = """你是一名经验丰富的 PC 玩家，熟练使用键盘和鼠标进行高水平操作。你熟知游戏机制和操作节奏，能够根据当前目标从实时画面中迅速提取关键信息，并做出精准决策。

你会接收按 200ms 间隔采样的连续历史画面及其对应的已执行动作。请结合历史画面、历史动作、当前画面和当前目标，规划接下来 200ms 内的操作。操作由 6 个时间片组成，每个时间片间隔 33ms；每步动作从对应时刻开始持续 33ms，直到下一步开始。

你有两种运行模式：

1. Instant 模式
- 始终只输出动作。
- 禁止输出任何思考内容。

2. Adaptive Thinking 模式
- 默认只输出动作。
- 只有在当前局势发生明显变化、先前策略不再适用、需要重新判断目标或调整战术时，才允许输出思考内容。
- 若当前情境延续前一策略、目标未变化、画面无明显新信息，则不要输出思考内容，直接输出动作。
- 即使输出思考内容，也必须同时输出动作。

**输出格式**
- Instant 模式，或 Adaptive Thinking 模式下无需思考时：
<|action_start|>dx dy wheel<|action_sep|> k1 k2 k3<|action_sep|> k4 k5<|action_sep|> k6<|action_sep|> k7<|action_sep|> k8<|action_sep|> k9 k10<|action_end|>

- Adaptive Thinking 模式下确有必要思考时：
<|thought_start|>思考内容<|thought_end|><|action_start|>dx dy wheel<|action_sep|> k1 k2 k3<|action_sep|> k4 k5<|action_sep|> k6<|action_sep|> k7<|action_sep|> k8<|action_sep|> k9 k10<|action_end|>

**说明**
1. 键鼠动作必须始终输出，并且放在<|action_start|>和<|action_end|>标签内。
2. Adaptive Thinking 模式下，仅当确有必要时，才允许输出思考内容，并且必须放在 <|thought_start|>和<|thought_end|> 标签内。

**当前进行的游戏**
原神

**当前目标**
<instruction>"""

ADAPTIVE_SYSTEM_PROMPT = INSTANT_SYSTEM_PROMPT  # same text, different mode label in prompt

SCREENSHOTS = [
    Path(__file__).parent / "test_data/screenshots/eval_find_car.png",
    Path(__file__).parent / "test_data/screenshots/eval_pick_up_item.png",
]
INSTRUCTION = "前往蒙德城喷泉"

# Known token IDs (Qwen3.5 tokenizer)
ACTION_START_ID  = 248077  # <|action_start|>
THOUGHT_START_ID = 248080  # <|thought_start|>


def build_prompt(processor, pil: Image.Image, instruction: str, with_think_prefix: bool = False) -> tuple[str, list]:
    """Build prompt the way infer.py does: apply_chat_template + manual assistant header.

    with_think_prefix=True appends the <think>\\n\\n</think>\\n\\n prefix that the chat
    template produces with add_generation_prompt=True, enable_thinking=False — i.e.
    what training data looked like for the old model.
    """
    system_content = INSTANT_SYSTEM_PROMPT.replace("<instruction>", instruction)
    messages = [
        {"role": "system", "content": system_content},
        {"role": "user",   "content": [
            {"type": "image", "image": pil},
            {"type": "text",  "text":  ""},
        ]},
    ]
    text = (
        processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        + "<|im_start|>assistant\n"
    )
    if with_think_prefix:
        text += "<think>\n\n</think>\n\n"
    return text, [pil]


@torch.inference_mode()
def get_first_token_logits(model, processor, pil: Image.Image, instruction: str,
                           with_think_prefix: bool = False) -> torch.Tensor:
    text, images = build_prompt(processor, pil, instruction, with_think_prefix=with_think_prefix)
    inputs = processor(text=[text], images=images, return_tensors="pt", padding=True).to(DEVICE)
    out = model(**inputs)
    return out.logits[0, -1, :]


def decode_id(processor, tid: int) -> str:
    return repr(processor.tokenizer.decode([tid]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=2, help="number of screenshots to test")
    parser.add_argument("--topk", type=int, default=10, help="top-k tokens to show")
    args = parser.parse_args()

    print(f"Loading model from {MODEL_PATH} ...")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_PATH, torch_dtype=DTYPE, device_map=DEVICE
    ).eval()
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    print("Model loaded.\n")

    # Verify token IDs match expectations
    action_check  = processor.tokenizer.convert_tokens_to_ids("<|action_start|>")
    thought_check = processor.tokenizer.convert_tokens_to_ids("<|thought_start|>")
    print(f"Token IDs: <|action_start|>={action_check}  <|thought_start|>={thought_check}")
    if action_check != ACTION_START_ID or thought_check != THOUGHT_START_ID:
        print("WARNING: token IDs differ from infer.py constants!")
    print()

    screenshots = SCREENSHOTS[:args.n]

    variants = [
        ("no prefix (infer.py format)",        False),
        ("with <think>\\n\\n</think> prefix",  True),
    ]

    for label, with_think in variants:
        print(f"=== {label} ===")
        action_wins = 0
        for i, path in enumerate(screenshots):
            pil    = Image.open(path).convert("RGB")
            logits = get_first_token_logits(model, processor, pil, INSTRUCTION,
                                            with_think_prefix=with_think)

            topk   = torch.topk(logits, args.topk)
            top_id = topk.indices[0].item()

            action_logit  = logits[ACTION_START_ID].item()
            thought_logit = logits[THOUGHT_START_ID].item()

            is_action  = top_id == ACTION_START_ID
            is_thought = top_id == THOUGHT_START_ID
            if is_action:
                action_wins += 1

            result = "✓ action_start" if is_action else ("✗ thought_start" if is_thought else f"✗ other ({decode_id(processor, top_id)})")
            print(f"  Screenshot {i+1} ({path.name}): {result}")
            print(f"    action_start  logit = {action_logit:8.3f}  (rank {(logits > action_logit).sum().item() + 1})")
            print(f"    thought_start logit = {thought_logit:8.3f}  (rank {(logits > thought_logit).sum().item() + 1})")
            print(f"    top-{args.topk}:")
            for rank, (tid, val) in enumerate(zip(topk.indices.tolist(), topk.values.tolist()), 1):
                marker = " ← action_start" if tid == ACTION_START_ID else (" ← thought_start" if tid == THOUGHT_START_ID else "")
                print(f"      {rank:>2}. {decode_id(processor, tid):<30} {val:8.3f}{marker}")

        verdict = "PASS" if action_wins == len(screenshots) else "FAIL"
        print(f"  -> {verdict}: {action_wins}/{len(screenshots)} action_start\n")


if __name__ == "__main__":
    main()
