"""Event-driven policy; transport and context caching remain independent."""

import json
import queue
import threading

from eval.minecraft.coordination import Coordinator, transport_error
from eval.minecraft.evidence import EvidenceBuffer
from eval.minecraft.failure_monitor import DifficultyMonitor, help_request


class EventCoordinator(Coordinator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        original_emit = self.emit
        def emit_event(row):
            if row.get('response_file') and 'response' in row:
                response = row['response']
                row = dict(row, response={'usage':response.get('usage'), 'choices':[
                    {'finish_reason':c.get('finish_reason'), 'message':{'content':c.get('message',{}).get('content')}}
                    for c in response.get('choices',[])]})
            original_emit(row)
        self.emit = emit_event
        self.evidence = EvidenceBuffer(self.config["evidence"], self.encode, self.clock)
        self.monitor = DifficultyMonitor(self.config["monitor"])
        self.candidate = None
        self.event_number = 0
        self.last_thought = None
        self.last_return_tick = -100000
        self.current_tick = 0
        self.seen = set()
        self.next_gate_tick = 0
        self.initialized = False
        self.attempts = {}
        self.initial_frames = []

    def observe(self, tick, image, action=None, source="model"):
        self.evidence.observe(tick, image, action, source)
        signal = self.monitor.observe(tick, image, action, source)
        if signal:
            self.emit({"event": "monitor_signal", "tick": tick, **signal})
            if not signal["trigger"] and self.candidate and self.candidate["source"] == "rule":
                self.candidate = None
            if signal["trigger"] and self.candidate is None:
                self.candidate = signal

    def begin_execution(self, tick, source, block_id):
        self.evidence.mark_block(tick, source, block_id)

    def request_key(self, candidate):
        return (candidate['source'], candidate['question'], self.version)

    def cooling_down(self, tick):
        return tick - self.last_return_tick < self.config['cooldown_seconds'] * 20

    def request_sent(self, stamp):
        """Policy hook; the general event coordinator has no periodic fallback."""

    def poll(self):
        ready = self.pending and not self.pending["queue"].empty()
        pending = self.pending
        version = self.version
        failed = False
        if ready:
            with pending["queue"].mutex:
                failed = "error" in pending["queue"].queue[0]
        if ready and not failed and self.observation_age(self.pending) > self.config["max_observation_age_seconds"]:
            result = self.pending["queue"].get_nowait()
            self.completed += 1
            for key, value in (result.get("response", {}).get("usage") or {}).items():
                if type(value) is int:
                    self.usage[key] = self.usage.get(key, 0) + value
            self.emit({"event": "s2_completed", **result})
            self.emit({"event": "s2_rejected", "request_id": self.pending["request_id"], "reason": "stale_observation"})
            self.pending = None
        else:
            super().poll()
        if ready:
            self.last_return_tick = self.current_tick
            if self.version == version and pending.get("event_key"):
                self.seen.discard(pending["event_key"])
                self.candidate = pending["candidate"]

    def advance(self, tick, thought):
        self.current_tick = tick
        self.poll()
        if thought != self.last_thought:
            self.last_thought = thought
            request = help_request(thought)
            if request:
                self.candidate = request
        mode = self.config["mode"]
        if mode != "off" and self.config.get("initialize_s2", False) and not self.initialized:
            self.candidate = {"source": "initialization", "question": "根据任务和第一帧画面，只给出当前第一步目标，不复述完整任务或阶段顺序。"}
        periodic = mode == "periodic" and tick / 20 >= self.next_due
        if periodic:
            self.next_due = (int(tick / 20 / self.config["period_seconds"]) + 1) * self.config["period_seconds"]
        if tick < self.next_gate_tick:
            return
        self.next_gate_tick = tick + 20
        candidate = self.candidate
        if candidate:
            self.candidate = None
            if "event_id" not in candidate:
                self.event_number += 1
                candidate = {**candidate, "event_id": f"{self.episode_id}:difficulty:{self.event_number}"}
                self.emit({"event": "difficulty_candidate", "tick": tick, **candidate})
        if self.closed or not (periodic or (mode == "event" and candidate) or (candidate and candidate["source"] == "initialization")):
            return
        candidate = candidate or {"source": "periodic", "question": "根据当前执行证据，给出必要的策略修正。", "event_id": None}
        key = self.request_key(candidate)
        reason = ("busy" if self.pending else "budget" if self.calls >= self.config["max_calls"]
                  else "attempt_limit" if self.attempts.get(key, 0) >= self.config.get("max_event_attempts", 3)
                  else "cooldown" if mode == "event" and self.cooling_down(tick)
                  else "duplicate" if mode == "event" and key in self.seen else None)
        if reason:
            if mode == "event" and reason in ("busy", "cooldown"):
                self.candidate = candidate
            self.skipped += 1
            self.emit({"event": "s2_skipped", "tick": tick, "reason": reason, "difficulty": candidate})
            return
        selection_started = self.clock()
        evidence_tick = 0 if candidate["source"] == "initialization" and not self.initialized else tick
        frames, actions, coverage = self.evidence.select(evidence_tick)
        if candidate["source"] == "initialization" and frames:
            if not self.initial_frames:
                self.initial_frames = frames[:1]
            elif frames[0][0] != 0:
                frames = self.initial_frames + frames[-(self.config["evidence"]["max_images"]-1):]
        coverage["selection_seconds"] = self.clock() - selection_started
        if not frames:
            self.candidate = candidate
            self.emit({"event": "s2_skipped", "tick": tick, "reason": "no_encoded_evidence"})
            return
        self.seen.add(key)
        self.attempts[key] = self.attempts.get(key, 0) + 1
        if candidate["source"] == "initialization":
            self.initialized = True
        self.calls += 1
        number = self.calls
        request_id = f"{self.episode_id}:{number}"
        snapshot = {"final_goal": self.goal, "s1_thought": thought, "guidance": self.guidance,
                    "guidance_version": self.version, "cutoff_tick": tick,
                    "frames_game_seconds": [f[0]/20 for f in frames], "executed_ticks": actions,
                    "difficulty": candidate, "coverage": coverage}
        result = queue.Queue(maxsize=1)
        # Age measures the newest transmitted observation; older context is timestamped separately.
        self.pending = {"queue": result, "request_id": request_id, "snapshot_time": frames[-1][1],
                        "snapshot_tick": frames[-1][0],
                        "candidate": candidate, "event_key": key}

        def work():
            record = {"episode_id": self.episode_id, "request_id": request_id,
                      "started_monotonic": self.clock(), "snapshot": snapshot}
            try:
                content = [{"type": "text", "text": json.dumps({
                    "最终目标": self.goal, "当前指导": self.guidance,
                    "本次求助": candidate, "证据覆盖": {k:v for k,v in coverage.items() if k != "execution_blocks"},
                    "说明": "鼠标数据是执行的位移命令，不保证等于画面中观察到的光标位移。"}, ensure_ascii=False)}]
                for frame_tick, _, encoded in frames:
                    content.extend([{"type": "text", "text": f"画面：第 {frame_tick} 刻，游戏 {frame_tick/20:.2f} 秒"},
                                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}}])
                    block = next((b for b in coverage["execution_blocks"] if b["image_tick"] == frame_tick), None)
                    content.append({"type": "text", "text": json.dumps({"随后实际执行": block or {"executed_ticks": actions}, "说明": "逐tick实际输入，不是模型原始提案；不足四tick只表示截止时已执行部分或额外hold/idle。"}, ensure_ascii=False)})
                body = {"model": self.model, "max_completion_tokens": self.config["max_completion_tokens"],
                        "messages": [{"role": "system", "content": self.config["prompt"]}, {"role": "user", "content": content}]}
                if not self.archive_dir:
                    record["request"] = body
                else:
                    record["request_file"] = f"s2_requests/{number}.request.json"
                record["image_count"] = len(frames)
                record["request_bytes"] = len(json.dumps(body).encode())
                if self.archive_dir:
                    (self.archive_dir / f"{number}.request.json").write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
                record["api_started_monotonic"] = self.clock()
                self.request_sent(record['api_started_monotonic'])
                record["request_preparation_seconds"] = record["api_started_monotonic"] - record["started_monotonic"]
                record["response"] = self.client.complete(body)
                if self.archive_dir:
                    (self.archive_dir / f"{number}.response.json").write_text(json.dumps(record["response"],ensure_ascii=False),encoding='utf-8')
                    record['response_file'] = f's2_requests/{number}.response.json'
            except Exception as exc:
                record.update(transport_error(exc))
            record["returned_monotonic"] = self.clock()
            result.put(record)

        threading.Thread(target=work, daemon=True, name="s2-event").start()
        self.emit({"event": "s2_submitted", "episode_id": self.episode_id, "request_id": request_id,
                   "tick": tick, "difficulty": candidate, "image_count": len(frames), "coverage": coverage})

    def close(self):
        self.evidence.close()
        return {**super().close(), "mode": self.config["mode"], "difficulty_candidates": self.event_number}
