"""Causal evidence, conservative triggers and request lifecycle regression."""

import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation-main"))
sys.path.insert(0, str(ROOT / "scripts"))
from eval.minecraft.coordination import load_config
from eval.minecraft.evidence import EvidenceBuffer
from eval.minecraft.event_coordination import EventCoordinator
from eval.minecraft.failure_monitor import DifficultyMonitor, help_request
from run_experiment_matrix import build_cells
from env.minecraft.minecraft_env import MinecraftEnvAdapter
from eval.minecraft.run_eval import run_episode
from minecraft_fixtures import FakeSim


class Client:
    model = "fake"
    def __init__(self):
        self.requests = []
    def complete(self, body):
        self.requests.append(body)
        return {"choices": [{"message": {"content": "先检查距离，再尝试交互。"}}], "usage": {"total_tokens": 9}}


class Tests(unittest.TestCase):
    def config(self):
        config = load_config(ROOT / "configs/r2/failure_v1/event.json")
        config["initialize_s2"] = False
        return config

    def test_initialization_uses_first_frame_without_s1_help(self):
        c, client, events = self.make()
        c.config["initialize_s2"] = True
        try:
            c.advance(0, "")
            for _ in range(100):
                c.poll()
                if c.version:
                    break
                time.sleep(.001)
            self.assertEqual(c.calls, 1)
            self.assertEqual(c.version, 1)
            submitted = next(e for e in events if e["event"] == "s2_submitted")
            self.assertEqual(submitted["difficulty"]["source"], "initialization")
            self.assertEqual(submitted["image_count"], 1)
        finally:
            c.close()

    def test_failed_request_releases_dedup_and_can_retry(self):
        import urllib.error
        c, client, events = self.make()
        c.config["cooldown_seconds"] = .01
        def fail(body):
            raise urllib.error.URLError(TimeoutError())
        client.complete = fail
        try:
            c.advance(0, "求助：操作；点击无效")
            for _ in range(100):
                c.poll()
                if c.completed:
                    break
                time.sleep(.001)
            self.assertEqual(c.failures, 1)
            self.assertFalse(c.seen)
            event = next(e for e in events if e["event"] == "s2_completed")
            self.assertEqual(event["error_category"], "timeout")
            self.assertFalse(any(e.get("reason") == "stale_observation" for e in events))
            c.observe(40, np.zeros((8,8,3), dtype=np.uint8))
            c.evidence.queue.join()
            c.advance(40, "求助：操作；点击无效")
            self.assertEqual(c.calls, 2)
        finally:
            c.close()

    def test_help_is_explicit(self):
        self.assertEqual(help_request("阶段完成：采木；看到原木拾取；请求下一步")["source"], "s1_completion")
        self.assertIsNone(help_request("不知道怎么办"))
        self.assertEqual(help_request("观察\n求助：操作；点击没生效；怎样定位？")["kind"], "操作")
        self.assertIsNone(help_request("求助："))

    def test_truncated_reply_is_rejected_even_when_content_exists(self):
        for content in (None, '先采集，然'):
            c, client, events = self.make()
            client.complete = lambda body: {'choices':[{'finish_reason':'length','message':{'content':content}}], 'usage':{'completion_tokens':4096}}
            c.config['initialize_s2'] = True
            try:
                c.advance(0, '')
                for _ in range(100):
                    c.poll()
                    if c.completed:
                        break
                    time.sleep(.001)
                self.assertEqual(c.version,0)
                self.assertTrue(any(e.get('reason')=='output_token_limit' for e in events))
            finally:
                c.close()

    def test_continuous_hold_and_idle_are_not_failure(self):
        for source in ("model", "hold", "idle"):
            monitor = DifficultyMonitor(self.config()["monitor"])
            for tick in range(301):
                signal = monitor.observe(tick, np.zeros((8, 8, 3), dtype=np.uint8), {"keys": ["LB"], "mouse": [0, 0], "wheel": 0}, source)
                self.assertFalse(signal and signal["trigger"])

    def test_repeated_clicks_need_persistence_and_model_source(self):
        monitor = DifficultyMonitor(self.config()["monitor"])
        signals = []
        for tick in range(301):
            a = {"keys": ["LB"] if tick % 20 < 10 else [], "mouse": [0, 0], "wheel": 0}
            signal = monitor.observe(tick, np.zeros((8, 8, 3), dtype=np.uint8), a, "model")
            if signal and signal["trigger"]:
                signals.append(tick)
        self.assertTrue(signals)
        self.assertGreaterEqual(signals[0], 180)

    def test_brief_release_during_long_hold_is_suppressed(self):
        monitor = DifficultyMonitor(self.config()["monitor"])
        for tick in range(301):
            action = {"keys": ["LB"] if tick % 20 < 18 else [], "mouse": [0, 0], "wheel": 0}
            signal = monitor.observe(tick, np.zeros((8, 8, 3), dtype=np.uint8), action, "model")
            self.assertFalse(signal and signal["trigger"])

    def test_evidence_is_causal_and_never_merges_ticks(self):
        evidence = EvidenceBuffer(self.config()["evidence"], lambda im: "encoded")
        try:
            for tick in range(1, 7):
                evidence.observe(tick, np.zeros((8, 8, 3), dtype=np.uint8), {"keys": ["LB"], "mouse": [1, 0] if tick == 3 else [0, 0], "wheel": 0})
                evidence.queue.join()
            frames, runs, coverage = evidence.select(5, "操作")
            self.assertTrue(all(f[0] <= 5 for f in frames))
            self.assertEqual([r["tick"] for r in runs], [1,2,3,4,5])
            self.assertEqual([r["tick"] for r in runs if r["action"]["mouse"] != [0, 0]], [3])
            self.assertEqual(coverage["cutoff_tick"], 5)
            with self.assertRaises(ValueError):
                evidence.observe(7, np.zeros((8, 8, 3), dtype=np.uint8), {"inventory": {}})
        finally:
            evidence.close()

    def test_execution_pair_uses_pre_execution_image_and_partial_actual_ticks(self):
        evidence = EvidenceBuffer(self.config()["evidence"], lambda im: str(int(im[0,0,0])))
        try:
            evidence.observe(0, np.zeros((8,8,3), dtype=np.uint8))
            evidence.queue.join()
            evidence.mark_block(0, "model", 42)
            for tick in range(1,5):
                evidence.observe(tick, np.full((8,8,3), tick, dtype=np.uint8), {"keys":["LB"],"mouse":[0,0],"wheel":0})
                evidence.queue.join()
            initial, initial_actions, initial_coverage = evidence.select(0, "策略")
            self.assertEqual([f[0] for f in initial], [0])
            self.assertEqual(initial_actions, [])
            self.assertEqual(initial_coverage['execution_blocks'], [])
            frames, actions, coverage = evidence.select(2, "操作")
            self.assertEqual([f[0] for f in frames], [0])
            self.assertEqual(frames[0][2], "0")
            self.assertEqual([a["tick"] for a in coverage["execution_blocks"][0]["executed_ticks"]], [1,2])
            self.assertEqual(len(actions), 2)
        finally:
            evidence.close()

    def make(self, mode="event", clock=time.monotonic):
        config = self.config()
        config["mode"] = mode
        events, client = [], Client()
        c = EventCoordinator(config, "goal", events.append, lambda im: "AA==", client=client, clock=clock)
        c.observe(0, np.zeros((8, 8, 3), dtype=np.uint8))
        c.evidence.queue.join()
        return c, client, events

    def test_off_never_calls_and_records_help(self):
        c, client, events = self.make("off")
        try:
            c.advance(200, "求助：识别；看不清目标")
            self.assertFalse(client.requests)
            self.assertTrue(any(e["event"] == "difficulty_candidate" for e in events))
        finally:
            c.close()

    def test_event_help_no_periodic_call_and_no_response_format(self):
        c, client, events = self.make()
        try:
            c.advance(100, "")
            self.assertFalse(client.requests)
            c.observe(120, np.zeros((8, 8, 3), dtype=np.uint8))
            c.evidence.queue.join()
            c.advance(120, "求助：操作；点击无效；如何修正？")
            for _ in range(100):
                c.poll()
                if c.version:
                    break
                time.sleep(.001)
            self.assertEqual(c.version, 1)
            self.assertNotIn("response_format", client.requests[0])
            self.assertNotIn("执行模型当前思考", client.requests[0]["messages"][1]["content"][0]["text"])
            self.assertEqual(c.calls, 1)
            self.assertIn("本次求助", client.requests[0]["messages"][1]["content"][0]["text"])
        finally:
            c.close()

    def test_stale_result_logged_not_applied(self):
        now = [1.]
        c, client, events = self.make(clock=lambda: now[0])
        try:
            c.advance(20, "求助：操作；无效")
            for _ in range(100):
                if c.pending and not c.pending["queue"].empty():
                    break
                time.sleep(.001)
            now[0] = 100
            c.poll()
            self.assertEqual(c.version, 0)
            self.assertEqual(c.usage["total_tokens"], 9)
            self.assertTrue(any(e.get("reason") == "stale_observation" for e in events))
        finally:
            c.close()

    def test_matrix_is_36_unique_rotated_cells(self):
        config = json.loads((ROOT / "configs/r2/failure_v1/matrix.json").read_text())
        cells = build_cells(config)
        self.assertEqual(len(cells), 36)
        self.assertEqual(len({c["key"] for c in cells}), 36)
        self.assertNotEqual(cells[0]["mode"], cells[3]["mode"])

    def test_bad_config_types_rejected(self):
        raw = json.loads((ROOT / "configs/r2/failure_v1/event.json").read_text())
        raw["evidence"]["queue_frames"] = 1.5
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)

    def test_realtime_help_uses_atomic_segment_and_keeps_actions(self):
        config = self.config()
        s2 = Client()
        requests = []
        action = "<|thought_start|>求助：操作；点击无效；怎样定位？<|thought_end|><|action_start|>0 0 0" + "<|action_sep|> LB" * 6 + "<|action_end|>"
        class S1:
            def reset(self):
                pass
            def complete(self, messages, **kwargs):
                requests.append((messages, kwargs))
                return action
        args = SimpleNamespace(time_mode="realtime", max_steps=10, reasoning=True, evaluation_mode="mcu",
                               game_timeout=3., wall_timeout=4., coordination_config=True, coordination_settings=config)
        env = MinecraftEnvAdapter(simulator=FakeSim(), settle_ticks=0, action_mapping="v2")
        with tempfile.TemporaryDirectory() as directory, patch("eval.minecraft.coordination.ChatGuidanceClient", return_value=s2):
            report = run_episode(env, S1(), args, Path(directory), "<instruction>", {"text": "goal"})
        self.assertEqual(report["fallback_actions"], 0)
        self.assertGreater(report["coordination"]["guidance_versions"], 0)
        self.assertTrue(all("协作协议" in m[0]["content"] for m, _ in requests))
        self.assertTrue(all(k["context"]["reset"] for _, k in requests if "context" in k))


if __name__ == "__main__":
    unittest.main()
