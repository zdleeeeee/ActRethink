"""Causal review overlays and video publication without game/model calls."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation-main"))
from eval.minecraft.review_video import EpisodeReview, compact_action


class Tests(unittest.TestCase):
    def test_setup_offset_and_no_future_guidance_or_thought(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "report.json").write_text(json.dumps({"time_mode": "realtime"}))
            ticks = [
                {
                    "tick": 1,
                    "monotonic": 10,
                    "source": "model",
                    "observation_index": 0,
                    "action": {"attack": 1},
                },
                {
                    "tick": 2,
                    "monotonic": 10.05,
                    "source": "idle",
                    "observation_index": None,
                    "action": {"attack": 0},
                },
            ]
            events = [
                {
                    "step": 1,
                    "observation_index": 0,
                    "thought": "old",
                    "response_monotonic": 9.9,
                },
                {
                    "event": "inference_submitted",
                    "segment_reset": True,
                    "observation_monotonic": 10.02,
                },
            ]
            s2 = [
                {
                    "event": "s2_completed",
                    "returned_monotonic": 10.02,
                    "response": {
                        "choices": [{"message": {"content": '{"focus":"new"}'}}]
                    },
                }
            ]
            for name, rows in [
                ("ticks", ticks),
                ("execution", events),
                ("coordination", s2),
            ]:
                (root / (name + ".jsonl")).write_text(
                    "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
                )
            review = EpisodeReview(root)
            self.assertIsNone(review.at(0, 4)["tick"])
            before = review.at(2, 4)
            after = review.at(3, 4)
            self.assertEqual(before["thought"], "old")
            self.assertNotIn("new", before["s2"])
            self.assertIn("new", after["s2"])
            self.assertIn("清空", after["thought"])
            self.assertIsNone(after["decision"])
            with self.assertRaises(ValueError):
                review.at(0, 1)

    def test_actual_action_display_uses_portable_keys(self):
        from env.minecraft.input_format import review_input

        action = review_input(
            {"attack": 1, "forward": 1, "camera": [0.15, -0.3], "hotbar.2": 1}
        )
        text = compact_action(action)
        self.assertIn("LB W", text)
        self.assertNotIn("Two", text)
        self.assertNotIn("selected_slot", action)
        self.assertIn("dx=-2 dy=1", text)
        self.assertNotIn("attack", text)
        self.assertNotIn("hotbar", text)

    def test_layout_scales_game_to_main_area(self):
        import numpy as np
        from eval.minecraft.review_video import ReviewRenderer, find_chinese_font

        font = find_chinese_font()
        if not font:
            self.skipTest("CJK font unavailable")
        renderer = ReviewRenderer(font)
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        frame[:, :, 1] = 255
        state = {
            "tick": None,
            "decision": None,
            "phase": "setup",
            "s2": "等待",
            "thought": "无",
        }
        image = renderer.render(frame, state, 0)
        self.assertEqual(image.shape, (1080, 1920, 3))
        self.assertEqual(image[10, 1300].tolist(), [0, 255, 0])


if __name__ == "__main__":
    unittest.main()
