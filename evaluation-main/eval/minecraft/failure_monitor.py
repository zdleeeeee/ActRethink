"""Causal, screen/input-only difficulty candidates. Scores are not failure probabilities."""

from collections import deque
import re

import numpy as np
from PIL import Image


HELP_PROTOCOL = '''
协作求助协议：确实遇到执行困难、识别不清或策略无效时，可在原有 thought 中另起一行：
求助：操作|识别|策略；观察到的困难；希望指导模型回答的问题。
没有困难不必报告，不要为了协议每轮思考。没有新信息时不要反复求助。
等待回复时仍按原格式输出六组动作；根据当前画面继续有效操作、局部修正、拉远距离或暂缓交互。
新指导可能滞后，先检查当前画面是否仍适用，始终保持最终目标。
完成当前阶段且有可见依据时，在 thought 中另起一行：阶段完成：已完成的阶段；可见证据；请求下一目标。
不要自行另立目标。等待下一阶段指导时保持安全；只有最终目标所有要求都有证据完成，才报告任务完成。
'''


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
