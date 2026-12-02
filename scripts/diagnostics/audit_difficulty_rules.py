"""Replay old video and portable inputs; outputs candidates, never success labels."""

import argparse
import json
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation-main"))
from eval.minecraft.coordination import load_config
from eval.minecraft.failure_monitor import DifficultyMonitor


def audit(episode, config):
    ticks = [json.loads(line) for line in (episode / "ticks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    video = cv2.VideoCapture(str(episode / "video/episode_1.mp4"))
    count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    offset = count - len(ticks)
    if offset < 0:
        raise ValueError("video/tick alignment invalid")
    video.set(cv2.CAP_PROP_POS_FRAMES, offset)
    monitor = DifficultyMonitor(config["monitor"])
    events = []
    missing = 0
    try:
        for row in ticks:
            ok, frame = video.read()
            if not ok:
                raise ValueError("video truncated")
            action = row.get("input")
            if action is None:
                missing += 1
                continue  # Do not derive privileged engine state to fill missing inputs.
            signal = monitor.observe(row["tick"], cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), action, row["source"])
            if signal and signal["trigger"]:
                events.append({"tick": row["tick"], **signal})
    finally:
        video.release()
    return {"episode": str(episode), "ticks": len(ticks), "missing_portable_inputs": missing,
            "signals": events, "quality_labels": "unreviewed"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=Path, nargs="+", required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/r2/failure_v1/event.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps([audit(p, load_config(args.config)) for p in args.episodes], ensure_ascii=False, indent=2), encoding="utf-8")
