#!/usr/bin/env python3
"""
Microbenchmark for CPU overhead in the /v1/chat/completions hot path.
No GPU needed — measures everything before preprocess_ms starts.

Breakdown:
  json_parse   : json.loads() on the full request body (messages + base64 image)
  b64_decode   : base64.b64decode() on the image data URL
  pil_size     : Image.open() just to read (W, H) — no pixel decode
  chat_template: _processor.apply_chat_template()
  tokenize_text: _processor.tokenizer() on the rendered text (no image)
"""
import argparse, base64, io, json, os, statistics, time
import numpy as np
from PIL import Image
from transformers import AutoProcessor

parser = argparse.ArgumentParser()
parser.add_argument("--model", default=os.environ.get(
    "MODEL_PATH",
    "/home/ubuntu/.cache/huggingface/hub/models--zhiyuanhucs--sft/snapshots/fb8ec76349a072cec7b6b00bcc5f2cd3e9bcc54e",
))
parser.add_argument("--res", default="720p",
                    choices=["360p", "720p", "1080p"],
                    help="Simulated image resolution")
args = parser.parse_args()

WARMUP = 5
REPS   = 100
RES    = {"360p": (640, 360), "720p": (1280, 720), "1080p": (1920, 1080)}
W, H   = RES[args.res]

proc = AutoProcessor.from_pretrained(args.model)

# Build a realistic request body: system + 14 history turns + current user turn with image
def make_body():
    img = Image.new("RGB", (W, H), color=(64, 128, 192))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    messages = [{"role": "system", "content": "You are a game agent."}]
    for i in range(7):
        messages.append({"role": "user",      "content": [{"type": "image_url", "image_url": b64}]})
        messages.append({"role": "assistant", "content": "<|action_start|><|User_interface|>\nmouse:[0,0,0]\nkeyboard:[]\n<|action_end|>"})
    messages.append({"role": "user", "content": [{"type": "image_url", "image_url": b64}]})

    return json.dumps({"model": "test", "messages": messages, "max_tokens": 512})

body_str = make_body()
body_size_kb = len(body_str) / 1024
print(f"\nresolution={args.res}  body_size={body_size_kb:.0f}KB  reps={REPS}\n")

def tbench(fn, label):
    for _ in range(WARMUP): fn()
    t = []; r = None
    for _ in range(REPS):
        s = time.perf_counter(); r = fn(); t.append((time.perf_counter()-s)*1000)
    mu, sd = statistics.mean(t), statistics.stdev(t)
    print(f"  {label:<22} {mu:6.2f}ms  ±{sd:.2f}ms")
    return r, mu

print("--- per-request CPU phases ---")

# 1. JSON parse
body_parsed, t_json = tbench(lambda: json.loads(body_str), "json.loads")

# 2. Extract image data URL (as _parse_user_content does)
new_user_msg = body_parsed["messages"][-1]
data_url = new_user_msg["content"][0]["image_url"]

# 3. Base64 decode
raw_bytes, t_b64 = tbench(
    lambda: base64.b64decode(data_url.split(",", 1)[1]),
    "base64.b64decode"
)

# 4. PIL open for image_wh only
_, t_pil = tbench(
    lambda: Image.open(io.BytesIO(raw_bytes)).size,
    "Image.open (size only)"
)

# 5. apply_chat_template (text only, no image objects)
text_msgs = [{"role": m["role"],
              "content": "x" if isinstance(m["content"], list) else m["content"]}
             for m in body_parsed["messages"]]
_, t_tmpl = tbench(
    lambda: proc.apply_chat_template(text_msgs, tokenize=False, add_generation_prompt=False),
    "apply_chat_template"
)

# 6. Tokenizer on rendered text
rendered = proc.apply_chat_template(text_msgs, tokenize=False, add_generation_prompt=False) \
           + "<|im_start|>assistant\n"
_, t_tok = tbench(
    lambda: proc.tokenizer(rendered, return_tensors="pt", add_special_tokens=False),
    "tokenizer(text)"
)

print(f"\n  {'TOTAL (estimated)':<22} {t_json+t_b64+t_pil+t_tmpl+t_tok:6.2f}ms")
print()
