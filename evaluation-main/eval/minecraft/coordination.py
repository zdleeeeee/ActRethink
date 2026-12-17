"""Episode-scoped asynchronous visual guidance; no environment access in workers."""

import copy
from eval.input_events import input_event
from collections import deque
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import threading
import time
import urllib.request
import uuid
import socket
from urllib.parse import urlsplit


def transport_error(exc):
    """Keep actionable error classes/errno without URLs, credentials or response bodies."""
    reason = getattr(exc, "reason", exc)
    record = {"error": type(exc).__name__, "cause_type": type(reason).__name__}
    if isinstance(getattr(exc, "code", None), int):
        record["http_status"] = exc.code
    if isinstance(getattr(reason, "errno", None), int):
        record["errno"] = reason.errno
    record["error_category"] = ("timeout" if isinstance(reason, (TimeoutError, socket.timeout)) else
                                "dns" if isinstance(reason, socket.gaierror) else
                                "http" if "http_status" in record else "connection")
    return record


def load_config(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {
        "model_env",
        "base_url_env",
        "api_key_env",
        "period_seconds",
        "history_seconds",
        "sample_seconds",
        "max_images",
        "timeout_seconds",
        "max_calls",
        "max_completion_tokens",
        "prompt_file",
    }
    if "s1_context_protocol" in data:
        expected.add("s1_context_protocol")
    if 'coordinator_type' in data:
        expected.add('coordinator_type')
        if data['coordinator_type'] not in ('event', 'r2'):
            raise ValueError('unknown coordinator_type')
        if data['coordinator_type'] == 'r2':
            expected.add('periodic_check_seconds')
            value = data.get('periodic_check_seconds')
            if type(value) not in (int,float) or not math.isfinite(value) or value <= 0:
                raise ValueError('invalid periodic_check_seconds')
    if "mode" in data:
        expected |= {"mode", "monitor", "evidence", "cooldown_seconds", "max_observation_age_seconds"}
        for key in ("initialize_s2", "max_event_attempts"):
            if key in data:
                expected.add(key)
        if type(data.get("initialize_s2", False)) is not bool:
            raise ValueError("initialize_s2 must be boolean")
        if type(data.get("max_event_attempts", 3)) is not int or data.get("max_event_attempts", 3) < 1:
            raise ValueError("max_event_attempts must be positive integer")
        if data["mode"] not in ("off", "periodic", "event"):
            raise ValueError("invalid coordination mode")
        groups = {
            "monitor": {"window_seconds", "check_seconds", "max_visual_change", "min_repeated_attempts", "persistence_checks", "max_hold_duty_cycle"},
            "evidence": {"history_seconds", "max_bytes", "queue_frames", "window_seconds", "max_images"},
        }
        for name, fields in groups.items():
            if name == "evidence":
                fields = fields | (set(data[name]) & {"dense_tail_seconds", "dense_fps"})
            if not isinstance(data[name], dict) or set(data[name]) != fields:
                raise ValueError(f"invalid {name} fields")
            for key, value in data[name].items():
                if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"invalid {name}.{key}")
            for key in fields & {"max_bytes", "queue_frames", "max_images", "min_repeated_attempts", "persistence_checks"}:
                if type(data[name][key]) is not int:
                    raise ValueError(f"{name}.{key} must be integer")
        for key in ("cooldown_seconds", "max_observation_age_seconds"):
            if type(data[key]) not in (int, float) or not math.isfinite(data[key]) or data[key] <= 0:
                raise ValueError(f"invalid {key}")
        if data["monitor"]["max_hold_duty_cycle"] > 1:
            raise ValueError("max_hold_duty_cycle must be at most one")
    if set(data) != expected:
        raise ValueError("invalid R2 configuration fields")
    for key in (
        "period_seconds",
        "history_seconds",
        "sample_seconds",
        "timeout_seconds",
    ):
        if (
            type(data[key]) not in (int, float)
            or not math.isfinite(data[key])
            or data[key] <= 0
        ):
            raise ValueError(f"invalid {key}")
    for key in ("max_images", "max_calls", "max_completion_tokens"):
        if type(data[key]) is not int or data[key] < 1:
            raise ValueError(f"invalid {key}")
    for key in ("model_env", "base_url_env", "api_key_env", "prompt_file"):
        if not isinstance(data[key], str) or not data[key].strip():
            raise ValueError(f"invalid {key}")
    protocol = data.get("s1_context_protocol", "dynamic_system_v1")
    if protocol not in ("dynamic_system_v1", "segmented_control_v3"):
        raise ValueError("invalid s1_context_protocol")
    prompt = (Path(path).resolve().parent / data["prompt_file"]).read_text(
        encoding="utf-8"
    )
    return {
        **data,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
    }


class SegmentContext:
    """One control anchor per segment; counters are metadata, never model input."""

    def __init__(self, template, goal):
        self.system = template.replace("<instruction>", goal) + (
            "\n协作协议：本段首条用户消息提供本段指导，后续截图沿用该指导。"
            "在其适用条件下执行，始终保留最终目标；仍按规定格式输出动作。"
        )
        self.control = None
        self.started = False

    def prepare(self, guidance):
        control = json.dumps({"本段指导": guidance}, ensure_ascii=False, sort_keys=True)
        changed = not self.started or control != self.control
        reset = self.started and changed
        self.started = True
        self.control = control
        return self.system, control if changed else None, reset


class ChatGuidanceClient:
    """OpenAI-compatible multimodal Chat Completions transport, without retries."""

    def __init__(self, config):
        self.config = config
        base = os.environ[config["base_url_env"]].rstrip("/")
        if not urlsplit(base).path:
            base += "/v1"
        self.url = base + "/chat/completions"
        self.key = os.environ[config["api_key_env"]]
        self.model = os.environ[config["model_env"]]
        self.opener = None
        dns_file = os.environ.get("R2_DNS_CONFIG")
        if dns_file:
            from eval.genshin.doh_transport import make_opener
            self.opener = make_opener(json.loads(Path(dns_file).read_text(encoding="utf-8")))
        parsed = urlsplit(self.url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.netloc
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "S2 base URL must be an HTTP(S) endpoint without credentials or query"
            )
        if not self.key.strip() or not self.model.strip():
            raise ValueError(
                "configure a pinned S2 model and nonempty API key before running"
            )

    def complete(self, body):
        request = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + self.key,
            },
        )
        with (self.opener.open if self.opener else urllib.request.urlopen)(
            request, timeout=self.config["timeout_seconds"]
        ) as response:
            return json.load(response)


class Coordinator:
    def __init__(
        self,
        config,
        goal,
        emit,
        encode,
        *,
        client=None,
        clock=time.monotonic,
        archive_dir=None,
    ):
        self.config, self.goal, self.emit, self.encode = config, goal, emit, encode
        self.client = client if client is not None else ChatGuidanceClient(config)
        self.model = os.environ.get(
            config["model_env"], getattr(self.client, "model", "")
        )
        self.archive_dir = Path(archive_dir) if archive_dir else None
        if self.archive_dir:
            self.archive_dir.mkdir(exist_ok=True)
        self.clock = clock
        self.episode_id = uuid.uuid4().hex
        self.frames, self.actions = deque(), deque()
        self.next_due = config["period_seconds"]
        self.last_sample = -math.inf
        self.pending = None
        self.closed = False
        self.calls = self.version = 0
        self.completed = self.failures = self.skipped = 0
        self.usage = {}
        self.guidance = None

    def instruction(self, thought):
        return json.dumps(
            {
                "final_goal": self.goal,
                "guidance_version": self.version,
                "s2_guidance": self.guidance,
                "s1_thought": thought,
            },
            ensure_ascii=False,
        )

    def observe(self, tick, image, action=None):
        """Record portable keys/mouse input; backend state is separate metadata."""
        seconds = tick / 20.0
        if seconds - self.last_sample >= self.config["sample_seconds"]:
            self.frames.append((seconds, self.clock(), image.copy()))
            self.last_sample = seconds
        if action is not None:
            self.actions.append({"tick": tick, "action": input_event(action)})
        cutoff = seconds - self.config["history_seconds"]
        while self.frames and self.frames[0][0] < cutoff:
            self.frames.popleft()
        while self.actions and self.actions[0]["tick"] / 20.0 < cutoff:
            self.actions.popleft()

    def observation_age(self, pending):
        if getattr(self, 'execution_time_mode', 'realtime') == 'pause' and 'snapshot_tick' in pending:
            return max(0., (self.current_tick - pending['snapshot_tick']) / 20.)
        return self.clock() - pending['snapshot_time']

    def poll(self):
        if self.closed or self.pending is None or self.pending["queue"].empty():
            return
        pending, self.pending = self.pending, None
        result = pending["queue"].get_nowait()
        self.completed += 1
        usage = result.get("response", {}).get("usage") or {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if type(usage.get(key)) is int:
                self.usage[key] = self.usage.get(key, 0) + usage[key]
        self.emit({"event": "s2_completed", **result})
        if "error" in result:
            self.failures += 1
            return
        choice = (result.get("response", {}).get("choices") or [{}])[0]
        if choice.get("finish_reason") == "length":
            self.emit({"event":"s2_rejected", "request_id":pending["request_id"],
                       "reason":"output_token_limit", "error":"S2 output truncated; reasoning and content share the completion budget"})
            return
        try:
            content = result["response"]["choices"][0]["message"].get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("S2 returned empty guidance")
            # Field names are application prompt choices, not transport schema.
            try:
                decoded = json.loads(content)
            except ValueError:
                decoded = None
            guidance = decoded if isinstance(decoded, dict) else content.strip()
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            self.emit(
                {
                    "event": "s2_rejected",
                    "request_id": pending["request_id"],
                    "error": str(exc),
                }
            )
            return
        self.version += 1
        self.guidance = guidance
        self.emit(
            {
                "event": "s2_applied",
                "request_id": pending["request_id"],
                "version": self.version,
                "monotonic": self.clock(),
                "observation_age_seconds": self.observation_age(pending),
                "observation_age_clock": 'game_ticks' if getattr(self, 'execution_time_mode', 'realtime') == 'pause' else 'wall',
                "guidance": guidance,
            }
        )

    def advance(self, tick, thought):
        self.poll()
        seconds = tick / 20.0
        if self.closed or seconds < self.next_due:
            return
        due = self.next_due
        self.next_due = (
            math.floor(seconds / self.config["period_seconds"]) + 1
        ) * self.config["period_seconds"]
        reason = (
            "busy"
            if self.pending
            else "budget" if self.calls >= self.config["max_calls"] else None
        )
        if reason:
            self.skipped += 1
            self.emit(
                {"event": "s2_skipped", "reason": reason, "tick": tick, "due": due}
            )
            return
        frames = list(self.frames)
        count = min(len(frames), self.config["max_images"])
        if not count:
            return
        frames = (
            [frames[round(i * (len(frames) - 1) / (count - 1))] for i in range(count)]
            if count > 1
            else frames[-1:]
        )
        request_id = f"{self.episode_id}:{self.calls + 1}"
        request_number = self.calls + 1
        snapshot = {
            "final_goal": self.goal,
            "s1_thought": thought,
            "guidance": self.guidance,
            "guidance_version": self.version,
            "cutoff_tick": tick,
            "frames_game_seconds": [f[0] for f in frames],
            "executed_ticks": list(self.actions),
        }
        prompt_snapshot = {
            "最终目标": self.goal,
            "执行模型当前思考": thought,
            "当前指导": self.guidance,
            "指导版本": self.version,
            "观察截止刻": tick,
            "截图游戏秒数": snapshot["frames_game_seconds"],
            "已执行输入": [
                {
                    "刻": row["tick"],
                    "按键": row["action"].get("keys", []),
                    "鼠标位移": row["action"].get("mouse", [0, 0]),
                    "滚轮": row["action"].get("wheel", 0),
                }
                for row in self.actions
            ],
        }
        result = queue.Queue(maxsize=1)

        def work():
            record = {
                "episode_id": self.episode_id,
                "request_id": request_id,
                "started_monotonic": self.clock(),
                "snapshot": snapshot,
            }
            try:
                content = [
                    {
                        "type": "text",
                        "text": json.dumps(prompt_snapshot, ensure_ascii=False),
                    }
                ]
                content += [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/jpeg;base64," + self.encode(f[2])
                        },
                    }
                    for f in frames
                ]
                body = {
                    "model": self.model,
                    "max_completion_tokens": self.config["max_completion_tokens"],
                    "messages": [
                        {"role": "system", "content": self.config["prompt"]},
                        {"role": "user", "content": content},
                    ],
                }
                record["request"] = body
                if self.archive_dir:
                    (self.archive_dir / f"{request_number}.request.json").write_text(
                        json.dumps(body, ensure_ascii=False), encoding="utf-8"
                    )
                record["response"] = self.client.complete(body)
            except Exception as exc:
                # HTTP errors may include sensitive proxy details; do not log headers/keys.
                record["error"] = type(exc).__name__
                if isinstance(getattr(exc, "code", None), int):
                    record["http_status"] = exc.code
            record["returned_monotonic"] = self.clock()
            result.put(record)

        self.calls += 1
        self.pending = {
            "queue": result,
            "request_id": request_id,
            "snapshot_time": frames[-1][1],
            "snapshot_tick": round(frames[-1][0] * 20),
        }
        threading.Thread(target=work, daemon=True, name="minecraft-s2").start()
        self.emit(
            {
                "event": "s2_submitted",
                "episode_id": self.episode_id,
                "request_id": request_id,
                "tick": tick,
            }
        )

    def close(self):
        if self.pending and not self.pending["queue"].empty():
            self.emit(
                {"event": "s2_discarded_on_stop", **self.pending["queue"].get_nowait()}
            )
            self.pending = None
        self.closed = True
        if self.pending:
            self.emit(
                {
                    "event": "s2_abandoned",
                    "request_id": self.pending["request_id"],
                    "remote_request_may_continue": True,
                }
            )
        return {
            "calls": self.calls,
            "completed": self.completed,
            "transport_errors": self.failures,
            "skipped": self.skipped,
            "reported_usage": self.usage,
            "actual_api_cost": None,
            "guidance_versions": self.version,
            "pending_on_stop": self.pending is not None,
        }
