"""Audit source input events independently of engine bookkeeping."""

import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation-main"))
from env.minecraft.minecraft_env import MinecraftEnvAdapter
from eval.input_events import input_event
from minecraft_fixtures import FakeSim


class Tests(unittest.TestCase):
    def test_digits_and_wheel_are_logged_only_when_commanded(self):
        env = MinecraftEnvAdapter(
            simulator=FakeSim(), settle_ticks=0, action_mapping="v2"
        )
        env.reset({})
        chunk = [
            ((0.0, 0.0, 1 if i == 0 else 0), ["1"] if i == 0 else ["lmb"])
            for i in range(6)
        ]
        prepared = env.prepare_actions(chunk)
        self.assertEqual(sum("One" in t.inputs["keys"] for t in prepared), 1)
        self.assertEqual(sum(t.inputs["wheel"] for t in prepared), 1)
        for tick in prepared:
            cloned = copy.deepcopy(tick)
            self.assertEqual(cloned.inputs, tick.inputs)
            _, _, _, _, info = env.step_tick(cloned)
            event = info["adapter"]["tick_inputs"][0]
            self.assertEqual(set(event), {"keys", "mouse", "wheel"})
            self.assertEqual(input_event(event), event)
        for tick in env.prepare_actions([((0, 0, 0), []) for _ in range(6)]):
            self.assertTrue(any(tick[0].get(f"hotbar.{i}") for i in range(1, 10)))
            self.assertEqual(tick.inputs, {"keys": [], "mouse": [0.0, 0.0], "wheel": 0})
        env.close()


if __name__ == "__main__":
    unittest.main()
