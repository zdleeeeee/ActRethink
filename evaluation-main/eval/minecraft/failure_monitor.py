"""Causal, screen/input-only difficulty candidates. Scores are not failure probabilities."""

from collections import deque
import re

import numpy as np
from PIL import Image


from pathlib import Path

HELP_PROTOCOL = (Path(__file__).resolve().parents[1] / 'system_prompts/Minecraft_coordination.txt').read_text(encoding='utf-8')


def help_request(thought):
    completed = re.search(r"(?:^|\n)\s*阶段完成[：:]\s*([^\n]+)", thought or "")
    if completed and completed.group(1).strip():
        return {"source": "s1_completion", "kind": "策略", "question": completed.group(1).strip()}
    match = re.search(r"(?:^|\n)\s*求助[：:]\s*([^\n]+)", thought or "")
    if not match:
        return None
    text = match.group(1).strip()
    if not text:
        return None
    kind = next((k for k in ("操作", "识别", "策略") if text.startswith(k)), "策略")
    return {"source": "s1", "kind": kind, "question": text}


class DifficultyMonitor:
    def __init__(self, config):
        self.config = config
        self.samples = deque()
        self.inputs = deque()
        self.next_check = 0
        self.consecutive = 0

    def observe(self, tick, image, action, source):
        seconds = tick / 20
        if action is not None:
            self.inputs.append((seconds, action, source))
        cutoff = seconds - self.config["window_seconds"]
        while self.inputs and self.inputs[0][0] < cutoff:
            self.inputs.popleft()
        if seconds < self.next_check:
            return None
        self.next_check = seconds + self.config["check_seconds"]
        thumb = np.asarray(Image.fromarray(image).convert("L").resize((32, 32)), dtype=float) / 255
        self.samples.append((seconds, thumb))
        while self.samples and self.samples[0][0] < cutoff:
            self.samples.popleft()
        if len(self.samples) < 2 or self.samples[-1][0] - self.samples[0][0] < self.config["window_seconds"] - self.config["check_seconds"]:
            return None
        # Mean pairwise change rejects moving cameras; endpoint recurrence alone is insufficient.
        change = float(np.mean([np.abs(b[1] - a[1]).mean() for a, b in zip(self.samples, list(self.samples)[1:])]))
        model = [a for _, a, s in self.inputs if s == "model"]
        # Compress held keys. A single continuous hold never constitutes repeated attempts.
        runs = []
        for a in model:
            keys = tuple(sorted(a["keys"]))
            if not runs or runs[-1] != keys:
                runs.append(keys)
        counts = {k: runs.count(k) for k in set(runs) if k}
        repeats = max(counts.values(), default=0)
        active_sets = {tuple(sorted(a["keys"])) for a in model if a["keys"]}
        duty_cycle = sum(bool(a["keys"]) for a in model) / max(1, len(model))
        mostly_hold = len(active_sets) == 1 and duty_cycle >= self.config["max_hold_duty_cycle"]
        suspicious = (not mostly_hold and change <= self.config["max_visual_change"]
                      and repeats >= self.config["min_repeated_attempts"])
        self.consecutive = self.consecutive + 1 if suspicious else 0
        return {"source": "rule", "kind": "操作", "question": "重复交互且画面变化较小，请判断操作是否生效、是否属于正常等待，并给出可执行修正。",
                "visual_change": change, "repeated_attempts": repeats, "hold_suppressed": mostly_hold, "progress": "unknown",
                "trigger": self.consecutive >= self.config["persistence_checks"]}
