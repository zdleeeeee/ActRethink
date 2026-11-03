from pathlib import Path


SYSTEM_PROMPT = (
    Path(__file__).resolve().parents[1] / "system_prompts" / "赛博朋克 2077.txt"
).read_text(encoding="utf-8")
