"""Bounded asynchronous JPEG history. Missing observations are explicit evidence gaps."""

from collections import deque
import queue
import threading
import time

from eval.input_events import input_event


class EvidenceBuffer:
    def __init__(self, config, encode, clock=time.monotonic):
        self.config, self.encode, self.clock = config, encode, clock
        self.frames, self.actions, self.gaps = deque(), deque(), deque()
        self.bytes = 0
        self.blocks = deque()
        self.lock = threading.Lock()
        self.queue = queue.Queue(maxsize=config["queue_frames"])
        self.stopped = threading.Event()
        self.worker = threading.Thread(target=self._work, daemon=True, name="evidence-jpeg")
        self.worker.start()

    def mark_block(self, tick, source, block_id):
        """Boundary image is the screen before the first executed tick, never the S1 decision image."""
        identity = (source, block_id) if source == "model" else (source, tick)
        with self.lock:
            if not self.blocks or self.blocks[-1]["identity"] != identity:
                self.blocks.append({"identity": identity, "image_tick": tick, "start_tick": tick + 1, "source": source})
            cutoff = tick - self.config["history_seconds"] * 20
            while self.blocks and self.blocks[0]["image_tick"] < cutoff:
                self.blocks.popleft()

    def observe(self, tick, image, action=None, source="model"):
        action = input_event(action) if action is not None else None
        with self.lock:
            if action is not None:
                self.actions.append({"tick": tick, "action": action, "source": source})
            cutoff = tick - self.config["history_seconds"] * 20
            while self.actions and self.actions[0]["tick"] < cutoff:
                self.actions.popleft()
            while self.gaps and self.gaps[0]["tick"] < cutoff:
                self.gaps.popleft()
        try:
            self.queue.put_nowait((tick, self.clock(), image.copy()))
        except queue.Full:
            with self.lock:
                self.gaps.append({"tick": tick, "reason": "encoder_queue_full"})

    def _work(self):
        while not self.stopped.is_set():
            try:
                tick, stamp, image = self.queue.get(timeout=.1)
            except queue.Empty:
                continue
            try:
                encoded = self.encode(image)
                with self.lock:
                    self.frames.append((tick, stamp, encoded))
                    self.bytes += len(encoded)
                    cutoff = tick - self.config["history_seconds"] * 20
                    while self.frames and (self.frames[0][0] < cutoff or self.bytes > self.config["max_bytes"]):
                        old = self.frames.popleft()
                        self.bytes -= len(old[2])
                        if old[0] >= cutoff:
                            self.gaps.append({"tick": old[0], "reason": "capacity"})
            except Exception:
                with self.lock:
                    self.gaps.append({"tick": tick, "reason": "encode_error"})
            finally:
                self.queue.task_done()

    def select(self, tick, kind):
        with self.lock:
            all_frames = [f for f in self.frames if f[0] <= tick]
            short = kind in ("操作", "识别")
            duration = self.config["short_seconds"] if short else self.config["long_seconds"]
            start = max(0, tick - int(duration * 20))
            frames = [f for f in all_frames if f[0] >= start]
            limit = self.config["short_max_images"] if short else self.config["long_max_images"]
            boundaries = list(self.blocks)
            frame_map = {f[0]: f for f in frames}
            selected_blocks = []
            for i, block in enumerate(boundaries):
                end = boundaries[i+1]["image_tick"] if i+1 < len(boundaries) else tick
                if block["image_tick"] in frame_map and block["start_tick"] <= tick:
                    selected_blocks.append({k:v for k,v in block.items() if k != "identity"} | {"end_tick": min(end, tick)})
            selected_blocks = selected_blocks[-limit:]
            selected = [frame_map[b["image_tick"]] for b in selected_blocks] if boundaries else frames[-limit:]
            # Initialization can request frame zero after execution has already
            # begun. It is valid evidence even though no tick had executed at zero.
            if tick == 0:
                selected = [f for f in all_frames if f[0] == 0]
                selected_blocks = []
            if selected:
                start = selected[0][0]
            actions = [a for a in self.actions if start <= a["tick"] <= tick]
            gaps = [g for g in self.gaps if start <= g["tick"] <= tick]
            encoded_until = all_frames[-1][0] if all_frames else -1
        for block in selected_blocks:
            block["executed_ticks"] = [a for a in actions if block["start_tick"] <= a["tick"] <= block["end_tick"]]
            block["executed_count"] = len(block["executed_ticks"])
        return selected, actions, {"execution_blocks": selected_blocks,
                                "missing_boundary_ticks": [b["image_tick"] for b in boundaries if start <= b["image_tick"] <= tick and b["image_tick"] not in frame_map],
                                "gaps": gaps, "encoded_until_tick": encoded_until, "cutoff_tick": tick,
                                "encoding_lag_ticks": max(0, tick - encoded_until)}

    def close(self):
        self.stopped.set()
        self.worker.join(timeout=1)
