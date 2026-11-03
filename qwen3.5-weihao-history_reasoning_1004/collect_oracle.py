"""Collect an HF reference oracle for the fused stack to be verified against.

`oracle.pt` was collected in June from gi_llava_bc700_mix_5epoch on generic text
and caption prompts.  It cannot validate a different checkpoint, and its prompts
are nothing like a game turn — no system prefix, a 158-token context where
production runs 2178, and no action tokens anywhere.  This collects the real
shape instead: the V4 system prompt, one 1280x720 frame, Instant mode.

Only the last row of `prefill_logits` is stored.  `verify()` indexes `ref[-1]`
and nothing else, and a full [2178, 248320] bf16 tensor is 1.08 GB per record
against 0.5 MB for the row that gets used.

Usage:
    MODEL_PATH=/mnt/e/gg2700 python3 collect_oracle.py [--out oracle_gg2700.pt]
"""
import argparse, os, sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ACTION_END_ID = 248078
IM_END_ID     = 248046

# Frames that exist in the repo, paired with instructions that suit them.  The
# point is a spread of prefill lengths and of how decided the first action is,
# not coverage of the task suite.
TURNS = [
    ("test_data/screenshots/eval_pick_up_item.png", "前往蒙德城喷泉"),
    ("test_data/screenshots/eval_find_car.png",     "寻找并拾取附近的物品"),
    ("demo.jpeg",                                   "自由游玩"),
    ("test_data/screenshots/eval_pick_up_item.png", "打开地图并查看当前位置"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="oracle_gg2700.pt")
    ap.add_argument("--max-new-tokens", type=int, default=60)
    args = ap.parse_args()

    model_path = os.environ.get("MODEL_PATH", "/mnt/e/gg2700")
    print(f"model: {model_path}")

    system = (HERE / "prompts_genshin_v4.txt").read_text(encoding="utf-8").rstrip("\n")

    proc = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    tok  = proc.tokenizer
    # A checkpoint without the action tokens silently produces a different, and
    # wrong, oracle -- refuse rather than record it.
    assert tok.decode([248077]) == "<|action_start|>", \
        f"{model_path} tokenizer is missing the action tokens — run ./make_gg2700.sh"

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    records = []
    for frame, instruction in TURNS:
        sys_text = system.replace("<thinking_mode>", "Instant").replace(
            "<instruction>", instruction)
        img = Image.open(HERE / frame).convert("RGB").resize((1280, 720))
        msgs = [{"role": "system", "content": sys_text},
                {"role": "user",   "content": [{"type": "image"}]}]
        # Build the prompt exactly as server.py:_tokenise does, and for the same
        # reason: add_generation_prompt=True appends Qwen3.5's generic reasoning
        # prefix `<think>\n`, which this model never saw -- the chat template is
        # disabled on both the training and the inference side.  Sending it puts the
        # model off distribution and it answers in prose: <|action_start|> falls to
        # rank 2159-6176 at p~0.00001, the distribution there goes flat, and top1
        # degenerates into tie-break order (one record had p1 == p2 exactly).  Built
        # the server's way it is rank 0 at p=0.9998 and no forcing is needed.
        text = proc.apply_chat_template(msgs, tokenize=False,
                                        add_generation_prompt=False) \
               + "<|im_start|>assistant\n"
        inputs = proc(text=[text], images=[img], return_tensors="pt")
        inputs = {k: (v.to("cuda") if hasattr(v, "to") else v) for k, v in inputs.items()}

        with torch.inference_mode():
            out = model(**inputs)
            last = out.logits[0, -1].detach().to("cpu", torch.bfloat16)

            gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                 do_sample=False,
                                 eos_token_id=[ACTION_END_ID, IM_END_ID])

        n_in = inputs["input_ids"].shape[1]
        gen_ids = gen[0][n_in:].tolist()

        rec = {
            "prompt":         f"[{Path(frame).name}] {instruction}",
            "input_ids":      inputs["input_ids"][0].detach().cpu(),
            "pixel_values":   inputs["pixel_values"].detach().to("cpu", torch.bfloat16),
            "image_grid_thw": inputs["image_grid_thw"].detach().cpu(),
            "prefill_logits": last.unsqueeze(0),   # [1, VOCAB] — verify() uses [-1]
            "generated_ids":  gen_ids,
        }
        records.append(rec)
        print(f"  {rec['prompt']:48} prefill={n_in:5d}  gen={len(gen_ids):3d}  "
              f"{tok.decode(gen_ids, skip_special_tokens=False)[:70]!r}")

    torch.save(records, args.out)
    mb = Path(args.out).stat().st_size / 1e6
    print(f"\nwrote {args.out}  ({len(records)} records, {mb:.1f} MB)")


if __name__ == "__main__":
    main()
