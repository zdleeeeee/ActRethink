"""R2 scheduling, isolation and realtime integration without external APIs."""

import base64
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation-main"))
from eval.minecraft.coordination import Coordinator, load_config
from eval.minecraft.run_eval import run_episode
from env.minecraft.minecraft_env import MinecraftEnvAdapter
from minecraft_fixtures import FakeSim

ROOT = Path(__file__).resolve().parents[1]
GUIDANCE = dict(
    focus="mine",
    strategy="hold attack",
    expected_progress="block breaks",
)


class SlowClient:
    def __init__(self, response=None):
        self.release = threading.Event()
        self.started = threading.Event()
        self.response = response or {
            "choices": [{"message": {"content": json.dumps(GUIDANCE)}}],
            "usage": {"total_tokens": 12},
        }
        self.requests = []

    def complete(self, body):
        self.requests.append(body)
        self.started.set()
        self.release.wait(2)
        return self.response


class Tests(unittest.TestCase):
    def make(self, client=None):
        config = load_config(ROOT / "configs/r2/coordination.json")
        events = []
        c = Coordinator(
            config,
            "original goal",
            events.append,
            lambda frame: "AA==",
            client=client or SlowClient(),
        )
        return c, events

    def test_game_state_is_rejected_at_online_boundary(self):
        c, events = self.make()
        for field in ("selected_slot", "inventory", "health", "position"):
            with self.assertRaises(ValueError):
                c.observe(
                    1, np.zeros((1, 1, 3)), {"keys": [], "mouse": [0, 0], field: 1}
                )
        self.assertFalse(c.actions)
        c.close()

    def test_prompt_requests_short_chinese_guidance(self):
        config = load_config(ROOT / "configs/r2/coordination.json")
        self.assertIn("执行重点", config["prompt"])
        self.assertIn("150", config["prompt"])

    def test_fixed_game_period_busy_skip_and_guidance(self):
        client = SlowClient()
        c, events = self.make(client)
        image = np.zeros((1, 1, 3), dtype=np.uint8)
        c.observe(0, image)
        c.advance(99, "thought")
        self.assertEqual(c.calls, 0)
        c.observe(100, image, {"keys": ["LB"], "mouse": [0, 0], "wheel": 0})
        c.advance(100, "thought")
        self.assertTrue(client.started.wait(1))
        c.advance(200, "thought")
        self.assertEqual(c.calls, 1)
        self.assertEqual(events[-1]["reason"], "busy")
        client.release.set()
        for _ in range(100):
            c.poll()
            if c.version:
                break
            time.sleep(0.001)
        self.assertEqual(c.version, 1)
        self.assertEqual(
            json.loads(c.instruction("new thought"))["final_goal"], "original goal"
        )
        self.assertNotIn("response_format", client.requests[0])
        snapshot = json.loads(client.requests[0]["messages"][1]["content"][0]["text"])
        self.assertEqual(
            snapshot["已执行输入"],
            [{"刻": 100, "按键": ["LB"], "鼠标位移": [0, 0], "滚轮": 0}],
        )
        self.assertNotIn("health", snapshot)
        c.advance(201, "thought")
        self.assertEqual(c.calls, 1)
        c.close()

    def test_budget_sampling_and_transport_error_do_not_stop_actor(self):
        class BrokenClient:
            def complete(self, body):
                raise TimeoutError("private network details")

        c, events = self.make(BrokenClient())
        c.config.update(max_calls=1, max_images=3)
        for tick in range(0, 241, 20):
            c.observe(
                tick, np.zeros((1, 1, 3)), {"keys": ["LB"], "mouse": [0, 0], "wheel": 0}
            )
        c.advance(240, "thought")
        for _ in range(100):
            c.poll()
            if c.completed:
                break
            time.sleep(0.001)
        result = next(e for e in events if e["event"] == "s2_completed")
        self.assertEqual(result["error"], "TimeoutError")
        self.assertEqual(len(result["snapshot"]["frames_game_seconds"]), 3)
        self.assertEqual(result["snapshot"]["frames_game_seconds"], [2.0, 7.0, 12.0])
        self.assertTrue(
            all(a["tick"] <= 240 for a in result["snapshot"]["executed_ticks"])
        )
        c.advance(300, "thought")
        self.assertEqual(events[-1]["reason"], "budget")
        self.assertEqual(c.close()["transport_errors"], 1)

    def test_stop_does_not_wait_or_apply_late_result_to_another_episode(self):
        client = SlowClient()
        c, events = self.make(client)
        c.observe(0, np.zeros((1, 1, 3)))
        c.advance(100, "")
        self.assertTrue(client.started.wait(1))
        before = time.monotonic()
        self.assertTrue(c.close()["pending_on_stop"])
        self.assertLess(time.monotonic() - before, 0.1)
        other, _ = self.make()
        client.release.set()
        time.sleep(0.01)
        c.poll()
        self.assertEqual(c.version, 0)
        self.assertEqual(other.version, 0)
        self.assertNotEqual(c.episode_id, other.episode_id)

    def test_chinese_or_plain_guidance_needs_no_fixed_fields(self):
        for text in (
            '{"执行重点":"挖掘","操作策略":"持续按住LB"}',
            "靠近目标，持续按住LB。",
        ):
            client = SlowClient({"choices": [{"message": {"content": text}}]})
            client.release.set()
            c, events = self.make(client)
            c.observe(0, np.zeros((1, 1, 3)))
            c.advance(100, "")
            for _ in range(100):
                c.poll()
                if c.version:
                    break
                time.sleep(0.001)
            self.assertEqual(c.version, 1)
            self.assertFalse(any(e["event"] == "s2_rejected" for e in events))
            c.close()

    def test_invalid_guidance_keeps_previous_strategy(self):
        client = SlowClient({"choices": [{"message": {"content": ""}}]})
        client.release.set()
        c, events = self.make(client)
        c.observe(0, np.zeros((1, 1, 3)))
        c.advance(100, "")
        time.sleep(0.01)
        c.poll()
        self.assertEqual(c.version, 0)
        self.assertEqual(events[-1]["event"], "s2_rejected")
        c.close()

    def test_segmented_guidance_resets_only_between_requests_and_omits_thought(self):
        config = load_config(ROOT / "configs/r2/coordination.json")
        config.update(
            period_seconds=0.3,
            sample_seconds=0.05,
            s1_context_protocol="segmented_control_v3",
        )

        class S2:
            def complete(self, body):
                return {"choices": [{"message": {"content": json.dumps(GUIDANCE)}}]}

        events = []
        action = (
            "<|thought_start|>private thought<|thought_end|><|action_start|>0 0 0"
            + "<|action_sep|> W" * 6
            + "<|action_end|>"
        )

        class S1:
            def reset(self):
                events.append(("reset", None))

            def complete(self, messages, **kwargs):
                events.append(("context", kwargs.get("context")))
                events.append(("complete", messages))
                return action

        args = SimpleNamespace(
            time_mode="realtime",
            max_steps=5,
            reasoning=True,
            evaluation_mode="mcu",
            game_timeout=2.0,
            wall_timeout=3.0,
            coordination_config=True,
            coordination_settings=config,
        )
        env = MinecraftEnvAdapter(
            simulator=FakeSim(), settle_ticks=0, action_mapping="v2"
        )
        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "eval.minecraft.coordination.ChatGuidanceClient", return_value=S2()
            ), patch(
                "eval.minecraft.run_eval.encode_rgb_frame",
                return_value=base64.b64encode(b"image").decode(),
            ):
                report = run_episode(
                    env, S1(), args, Path(directory), "<instruction>", {"text": "goal"}
                )
        messages = [m for kind, m in events if kind == "complete"]
        self.assertEqual(len(messages), 5)
        self.assertEqual(
            sum(kind == "reset" for kind, _ in events), 1
        )  # episode only; segment reset is atomic
        contexts = [
            value for kind, value in events if kind == "context" and value is not None
        ]
        self.assertEqual(len(contexts), 2)
        self.assertTrue(all(c["reset"] is True for c in contexts))
        texts = [
            p["text"] for m in messages for p in m[1]["content"] if p["type"] == "text"
        ]
        self.assertEqual(len(texts), 2)  # no guidance initially, then G1 exactly once
        self.assertTrue(
            all(
                "s1_thought" not in text and "guidance_version" not in text
                for text in texts
            )
        )
        self.assertTrue(any(len(m[1]["content"]) == 1 for m in messages))
        self.assertEqual(len({m[0]["content"] for m in messages}), 1)
        self.assertEqual(report["steps"], 5)

    def test_realtime_keeps_ticking_while_s2_blocked_and_goal_survives_thought(self):
        config = load_config(ROOT / "configs/r2/coordination.json")
        config.update(
            period_seconds=0.1,
            sample_seconds=0.05,
            s1_context_protocol="segmented_control_v3",
        )
        s2 = SlowClient()
        action = (
            "<|thought_start|>local thought<|thought_end|><|action_start|>0 0 0"
            + "<|action_sep|> W" * 6
            + "<|action_end|>"
        )

        s1_requests = []

        class S1:
            def reset(self):
                pass

            def complete(self, messages, **kwargs):
                s1_requests.append(messages)
                return action

        env = MinecraftEnvAdapter(
            simulator=FakeSim(), settle_ticks=0, action_mapping="v2"
        )
        args = SimpleNamespace(
            time_mode="realtime",
            max_steps=3,
            reasoning=True,
            evaluation_mode="mcu",
            game_timeout=1.0,
            wall_timeout=2.0,
            coordination_config=True,
            coordination_settings=config,
        )
        try:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                with patch(
                    "eval.minecraft.coordination.ChatGuidanceClient", return_value=s2
                ), patch(
                    "eval.minecraft.run_eval.encode_rgb_frame",
                    return_value=base64.b64encode(b"image").decode(),
                ):
                    report = run_episode(
                        env,
                        S1(),
                        args,
                        root,
                        "<instruction>",
                        {"text": "original goal"},
                    )
                self.assertEqual(len({m[0]["content"] for m in s1_requests}), 1)
                self.assertIn("original goal", s1_requests[0][0]["content"])
                self.assertTrue(
                    all(
                        "local thought" not in str(m[1]["content"]) for m in s1_requests
                    )
                )
                self.assertTrue(
                    all(m[1]["content"][-1]["type"] == "image_url" for m in s1_requests)
                )
                self.assertGreaterEqual(report["realtime"]["ticks"], 12)
                self.assertEqual(report["coordination"]["calls"], 1)
                self.assertTrue(report["coordination"]["pending_on_stop"])
                records = [
                    json.loads(l)
                    for l in (root / "execution.jsonl").read_text().splitlines()
                ]
                instructions = [
                    json.loads(r["instruction"]) for r in records if r.get("step")
                ]
                self.assertTrue(
                    all(x["final_goal"] == "original goal" for x in instructions)
                )
                self.assertTrue(
                    any(x["s1_thought"] == "local thought" for x in instructions)
                )
        finally:
            s2.release.set()


if __name__ == "__main__":
    unittest.main()
