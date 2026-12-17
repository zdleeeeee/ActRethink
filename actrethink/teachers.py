"""Visual-only teacher requests with complete frame coverage and replay."""
import base64
import json
import os
from pathlib import Path
import urllib.request
from .storage import digest, freeze, read_json, write_json


def video_segments(video, frames_per_request):
    import cv2
    if type(frames_per_request) is not int or frames_per_request <= 0:
        raise ValueError("explicit frames_per_request required; frames are never silently dropped")
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError("cannot open rollout video")
    batch, index = [], 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            ok, encoded = cv2.imencode(".jpg", frame)
            if not ok:
                raise ValueError("video frame encoding failed")
            batch.append((index, base64.b64encode(encoded).decode()))
            index += 1
            if len(batch) == frames_per_request:
                yield batch
                batch = []
        if batch:
            yield batch
        expected = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not index or (expected > 0 and index != expected):
            raise ValueError("video is empty or incomplete; cannot claim full review")
    finally:
        capture.release()


class Teacher:
    def __init__(self, config):
        import math
        if (not isinstance(config["timeout_seconds"], (int, float)) or
            not math.isfinite(config["timeout_seconds"]) or config["timeout_seconds"] <= 0):
            raise ValueError("explicit positive teacher timeout_seconds required")
        if type(config["frames_per_request"]) is not int or config["frames_per_request"] <= 0:
            raise ValueError("explicit positive frames_per_request required")
        if set(config["generation"]) & {"model", "messages"}:
            raise ValueError("generation settings cannot replace model or messages")
        self.config = config

    def complete(self, messages, output, *, replay=False):
        output = Path(output)
        request = {"model": self.config["model"], "messages": messages,
                   **self.config["generation"]}
        if request.get("stream", False):
            raise ValueError("teacher transport requires stream=false")
        identity = digest(request)
        if output.exists():
            saved = read_json(output)
            if saved["request_digest"] != identity:
                raise ValueError("teacher replay does not match this request")
            return saved["content"]
        if replay:
            raise FileNotFoundError(output)
        headers = {"Content-Type": "application/json"}
        if self.config.get("api_key_env"):
            headers["Authorization"] = "Bearer " + os.environ[self.config["api_key_env"]]
        request = urllib.request.Request(self.config["url"],
                    data=json.dumps(request).encode(), headers=headers)
        # Timeout is explicitly supplied by the run config; no new implicit cap.
        with urllib.request.urlopen(request, timeout=self.config["timeout_seconds"]) as response:
            body = json.load(response)
        choice = body["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ValueError("teacher response was truncated")
        content = choice["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("empty teacher response")
        write_json(output, {"request_digest": identity, "content": content,
                            "model": self.config["model"], "usage": body.get("usage")})
        return content

    def review(self, video, instruction, output, *, replay=False):
        """Only public instruction and pixels; caller cannot accidentally pass info."""
        output = Path(output)
        summaries, coverage = [], []
        for index, batch in enumerate(video_segments(video, self.config["frames_per_request"])):
            content = [{"type": "text", "text": json.dumps({"instruction": instruction,
                        "first_frame": batch[0][0], "last_frame": batch[-1][0]}, ensure_ascii=False)}]
            content += [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}}
                        for _, data in batch]
            reply = self.complete([{"role": "system", "content": self.config["review_prompt"]},
                                   {"role": "user", "content": content}],
                                  output / f"segment_{index:06d}.json", replay=replay)
            summaries.append(reply)
            coverage.append([batch[0][0], batch[-1][0]])
        result = self.complete([{"role": "system", "content": self.config["synthesis_prompt"]},
                    {"role": "user", "content": json.dumps({"instruction": instruction,
                        "coverage": coverage, "segments": summaries}, ensure_ascii=False)}],
                    output / "synthesis.json", replay=replay)
        freeze(output / "coverage.json", {"video": str(Path(video).resolve()), "ranges": coverage})
        return result

    def propose(self, visual_review, template, output, *, replay=False):
        response = self.complete([{"role": "system", "content": self.config["course_prompt"]},
                  {"role": "user", "content": json.dumps({"review": visual_review,
                          "supported_template": template}, ensure_ascii=False)}], output, replay=replay)
        from .curricula import validate_course
        course = validate_course(json.loads(response))
        if isinstance(template, dict) and template.get("evaluation") is not None:
            from dataclasses import asdict
            from .task_specs import load_spec
            expected = digest(asdict(load_spec(template["evaluation"])))
            for task in course["tasks"]:
                if task["id"] == template.get("id"):
                    if task.get("evaluation") is None or digest(asdict(load_spec(task["evaluation"]))) != expected:
                        raise ValueError("teacher cannot revise the fixed main-task evaluation; declare a distinct subtask")
        return course
