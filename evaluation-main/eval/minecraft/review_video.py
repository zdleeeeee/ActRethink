"""Tick-aligned review video, preserving the original simulator recording."""

import argparse
import bisect
import json
from functools import lru_cache
from pathlib import Path
import re
import tempfile
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from eval.visualize_evaluation_jsonl import (
    BrowserVideoWriter,
    find_chinese_font,
    wrap_pixels,
)


def rows(path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def latest(events, moment):
    index = bisect.bisect_right(events[0], moment) - 1
    return events[1][index] if index >= 0 else None


def timeline(items):
    ordered = sorted(items, key=lambda x: x[0])
    return [x[0] for x in ordered], [x[1] for x in ordered]


class EpisodeReview:
    def __init__(self, episode):
        self.episode = Path(episode)
        self.report = json.loads(
            (self.episode / "report.json").read_text(encoding="utf-8")
        )
        if self.report.get("time_mode") != "realtime":
            raise ValueError("tick-aligned export requires realtime logs")
        self.ticks = list(rows(self.episode / "ticks.jsonl"))
        if not self.ticks or [r["tick"] for r in self.ticks] != list(
            range(1, len(self.ticks) + 1)
        ):
            raise ValueError("ticks must be complete and sequential")
        if self.report.get("realtime", {}).get("ticks", len(self.ticks)) != len(
            self.ticks
        ):
            raise ValueError("report and ticks.jsonl counts disagree")
        # Backend conversion stays in the environment module, not the renderer.
        from env.minecraft.input_format import review_input

        config_path = self.episode / "config.json"
        config = (
            json.loads(config_path.read_text(encoding="utf-8"))
            if config_path.exists()
            else {}
        )
        scale = config.get("args", {}).get("degrees_per_pixel", 0.15)
        for tick in self.ticks:
            tick["action"] = tick.get("input") or review_input(tick["action"], scale)
        self.decisions = {}
        thoughts = []
        for row in rows(self.episode / "execution.jsonl"):
            if row.get("event") == "inference_submitted" and row.get("segment_reset"):
                thoughts.append(
                    (row["observation_monotonic"], "（新段：thought 已清空）")
                )
            if row.get("step") is not None:
                for i, action in enumerate(
                    row.get("adapter", {}).get("tick_actions", [])
                ):
                    row["adapter"]["tick_actions"][i] = (row["adapter"].get("tick_inputs") or [])[i] if row["adapter"].get("tick_inputs") else review_input(action, scale)
                self.decisions[row["observation_index"]] = row
                if row.get("thought") and row.get("response_monotonic"):
                    thoughts.append((row["response_monotonic"], row["thought"]))
        self.thoughts = timeline(thoughts)
        guidance = []
        coordination_rows = list(rows(self.episode / "coordination.jsonl"))
        self.difficulties = []
        for row in coordination_rows:
            if row.get("event") == "difficulty_candidate":
                self.difficulties.append((row["tick"] / 20, row.get("question", "")))
        for row in coordination_rows:
            if row.get("event") == "s2_completed":
                response = row.get("response") or {}
                choices = response.get("choices") or []
                message = choices[0].get("message", {}) if choices else {}
                text = message.get("content") or row.get("error") or "（无文本）"
                if choices and choices[0].get('finish_reason') == 'length':
                    text = '（S2输出预算耗尽，回复被截断，未采用）'
                try:
                    data = json.loads(text)
                    labels = {
                        "focus": "执行重点",
                        "strategy": "操作策略",
                        "expected_progress": "预期进展",
                        "applicability": "适用条件",
                    }
                    text = "\n".join(f"{labels.get(k,k)}：{v}" for k, v in data.items())
                except (ValueError, TypeError, AttributeError):
                    pass
                guidance.append((row["returned_monotonic"], str(text)))
        self.guidance = timeline(guidance)
        self.difficulties = timeline(self.difficulties)
        self.coordination_status = []
        for row in coordination_rows:
            event = row.get("event")
            stamp = row.get("returned_monotonic", row.get("monotonic"))
            if stamp is None and row.get("tick") and self.ticks:
                stamp = self.ticks[min(row["tick"], len(self.ticks)) - 1]["monotonic"]
            label = {"s2_submitted": "S2 请求在途；S1 自主应对", "s2_completed": "S2 已返回（不等于已采用）",
                     "s2_applied": "指导已接纳，等待后续 S1 动作落实", "s2_rejected": "回复未采用"}.get(event)
            if label and stamp is not None:
                self.coordination_status.append((stamp, label))
        self.coordination_status = timeline(self.coordination_status)

    def at(self, frame_index, frame_count):
        offset = frame_count - len(self.ticks)
        if offset < 0:
            raise ValueError("video has fewer frames than control ticks")
        index = frame_index - offset
        if index < 0:
            return {
                "phase": "初始化 / 正式控制尚未开始",
                "tick": None,
                "s2": "等待 S2 返回",
                "thought": "尚无 thought",
                "decision": None,
            }
        tick = self.ticks[index]
        difficulty = latest(self.difficulties, tick["tick"] / 20)
        return {
            "phase": tick["source"],
            "tick": tick,
            "s2": (latest(self.coordination_status, tick["monotonic"]) or "尚无 S2 请求") + "\n" + (latest(self.guidance, tick["monotonic"]) or "等待 S2 返回"),
            "thought": (latest(self.thoughts, tick["monotonic"]) or "尚无 thought") + ("\n最近困难／求助：" + difficulty if difficulty else ""),
            "decision": self.decisions.get(tick.get("observation_index")),
        }


def compact_action(action):
    """Render portable inputs without assigning game-specific meanings."""
    if "keys" not in action:
        return json.dumps(action, ensure_ascii=False, separators=(",", ":"))
    mouse = action.get("mouse", [0, 0])
    return f"dx={mouse[0]:g} dy={mouse[1]:g} wheel={action.get('wheel','?')} | " + (" ".join(action["keys"]) or "—")


class ReviewRenderer:
    def __init__(self, font_path=None):
        path = font_path or find_chinese_font()
        if not path:
            raise RuntimeError("CJK font required: pass --font")
        self.font = ImageFont.truetype(str(path), 23)
        self.small = ImageFont.truetype(str(path), 20)
        self.title = ImageFont.truetype(str(path), 27)

    @lru_cache(maxsize=128)
    def wrapped(self, text, width, small=False):
        return wrap_pixels([text], self.small if small else self.font, width)

    def panel(self, draw, box, title, text, seconds):
        x, y, w, h = box
        draw.rounded_rectangle((x, y, x + w, y + h), radius=12, fill="#182435")
        lines = self.wrapped(text, w - 32)
        per = max(1, (h - 70) // 32)
        pages = max(1, (len(lines) + per - 1) // per)
        page = int(seconds // 4) % pages
        draw.text(
            (x + 16, y + 12),
            title + (f" [{page+1}/{pages}]" if pages > 1 else ""),
            font=self.title,
            fill="#7dd3fc",
        )
        for i, line in enumerate(lines[page * per : (page + 1) * per]):
            draw.text((x + 16, y + 58 + i * 32), line, font=self.font, fill="#edf2f7")

    def render(self, game, state, seconds):
        image = Image.new("RGB", (1920, 1080), "#0b1220")
        draw = ImageDraw.Draw(image)
        game = Image.fromarray(cv2.cvtColor(game, cv2.COLOR_BGR2RGB))
        scale = min(1280 / game.width, 720 / game.height)
        game = game.resize(
            (round(game.width * scale), round(game.height * scale)),
            Image.Resampling.LANCZOS,
        )
        image.paste(game, (640 + (1280 - game.width) // 2, (720 - game.height) // 2))
        tick = state["tick"]
        decision = state["decision"]
        tick_label = (
            f"tick {tick['tick']} / {tick['source']}" if tick else state["phase"]
        )
        draw.text(
            (20, 16),
            f"{seconds:.2f}s  |  {tick_label}",
            font=self.small,
            fill="#f8fafc",
        )
        self.panel(draw, (16, 62, 608, 588), "S2 最新返回指导", state["s2"], seconds)
        self.panel(
            draw, (16, 668, 608, 396), "S1 当前 thought", state["thought"], seconds
        )
        draw.rectangle((640, 720, 1920, 1080), fill="#182435")
        if not decision:
            draw.text(
                (664, 748),
                "等待推理 / 无正在执行的模型动作块",
                font=self.title,
                fill="#fbbf24",
            )
            if tick:
                draw.text(
                    (664, 804),
                    "实际 tick：" + compact_action(tick["action"]),
                    font=self.small,
                    fill="white",
                )
            return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        raw = decision.get("raw_output") or ""
        match = re.search(r"<\|action_start\|>(.*?)<\|action_end\|>", raw, re.S)
        chunks = match.group(1).split("<|action_sep|>") if match else []
        draw.text(
            (660, 732),
            f"动作块 #{decision['step']} | 观测 tick {decision.get('observation_tick','?')} → 执行 {decision.get('execution_start_tick')}–{decision.get('execution_end_tick')} | S2版本 {decision.get('guidance_version')}",
            font=self.small,
            fill="#7dd3fc",
        )
        draw.text(
            (660, 770), "模型原始六片（总计 200ms）", font=self.title, fill="#edf2f7"
        )
        mouse = chunks[0].strip() if chunks else "无完整动作输出"
        draw.text(
            (660, 810), "总鼠标 dx dy wheel：" + mouse, font=self.small, fill="#fbbf24"
        )
        for i in range(6):
            text = chunks[i + 1].strip() if len(chunks) > i + 1 else "（缺失）"
            draw.text(
                (660, 844 + i * 34),
                f'{i+1}: {text or "无按键"}',
                font=self.small,
                fill="#edf2f7",
            )
        draw.text(
            (1300, 770), "实际四 tick（整块回看）", font=self.title, fill="#edf2f7"
        )
        actual = decision.get("adapter", {}).get("tick_actions", [])
        for i in range(4):
            absolute = (decision.get("execution_start_tick") or 0) + i
            color = "#fbbf24" if tick and tick["tick"] == absolute else "#edf2f7"
            text = compact_action(actual[i]) if i < len(actual) else "未执行"
            lines = self.wrapped(f"{i+1} / tick {absolute}: {text}", 590, True)
            for j, line in enumerate(lines[:2]):
                draw.text(
                    (1300, 816 + i * 54 + j * 24), line, font=self.small, fill=color
                )
        if tick and tick["source"] == "hold":
            draw.text(
                (1300, 1036),
                "当前为额外按键延续：不属于原四 tick",
                font=self.small,
                fill="#fbbf24",
            )
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def export_episode(episode, *, output=None, font_path=None):
    review = EpisodeReview(episode)
    candidates = list((Path(episode) / "video").glob("*.mp4"))
    if len(candidates) != 1:
        raise ValueError("expected exactly one original video in episode/video")
    source = candidates[0]
    target = Path(output) if output else Path(episode) / "annotated/review.mp4"
    if (
        target.exists()
        or target.with_suffix(".export.json").exists()
        or target.resolve() == source.resolve()
    ):
        raise FileExistsError(f"refusing to overwrite video: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(source))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if abs(fps - 20) > 0.01 or count < len(review.ticks):
        capture.release()
        raise ValueError("source must be 20fps with one frame per control tick")
    declared = (review.report.get("video") or {}).get("decoded_frames", count)
    if declared != count:
        capture.release()
        raise ValueError("source frame count differs from verified recording report")
    renderer = ReviewRenderer(font_path)
    with tempfile.TemporaryDirectory(prefix=".review-", dir=target.parent) as temp:
        pending = Path(temp) / "review.mp4"
        writer = BrowserVideoWriter(pending, fps, (1080, 1920, 3))
        written = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                writer.write(
                    renderer.render(frame, review.at(written, count), written / fps)
                )
                written += 1
            if written != count:
                raise ValueError("source decode frame count mismatch")
            writer.finish()
        finally:
            capture.release()
            writer.abort()
        check = cv2.VideoCapture(str(pending))
        decoded = 0
        while check.read()[0]:
            decoded += 1
        check.release()
        if decoded != count:
            raise ValueError("annotated video decode frame count mismatch")
        pending.replace(target)
    result = {
        "source": str(source),
        "video": str(target),
        "frames": count,
        "decoded_frames": decoded,
        "fps": fps,
        "control_frame_offset": count - len(review.ticks),
        "alignment": "Last N source frames map to N control ticks; preceding frames are setup. Tick sequence playback, not exact wall-clock replay.",
        "actions": "Six raw model slices and four recorded execution ticks; complete block shown retrospectively.",
    }
    target.with_suffix(".export.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            export_episode(args.episode, output=args.output, font_path=args.font),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
