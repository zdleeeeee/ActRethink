"""Facts, fixed outcomes and independent reward replay, without a game or model."""
from dataclasses import asdict, replace
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "mcu-watcher/adapter/src"))
sys.path.insert(0, str(ROOT / "evaluation-main"))

from mcu_watcher.facts import FactFrame, extract
from mcu_watcher.predicates import PredicateEngine, Match, register_component
from mcu_watcher.task_evaluation import TaskEvaluator, TaskEvaluationSpec
from actrethink.fact_rewards import RewardSpec, FactReward
from actrethink.task_specs import builtin, inv, delta, progress
from actrethink.relabel import relabel
from actrethink.storage import append, digest, read_json


def frame(tick, **values):
    return FactFrame("episode-a", tick, tick * .05, values)


class FactTests(unittest.TestCase):
    def test_missing_is_unknown_but_empty_inventory_is_zero(self):
        missing = extract({}, episode="a", tick=0, wall_seconds=0)
        zero = extract({"inventory": {}}, episode="a", tick=1, wall_seconds=.05)
        engine = PredicateEngine(missing)
        self.assertIsNone(engine.evaluate(inv("oak_log", 1), missing).value)
        self.assertFalse(engine.evaluate(inv("oak_log", 1), zero).value)
        invalid = extract({"inventory": {0: {"type": "oak_log"}}}, episode="a", tick=2, wall_seconds=.1)
        self.assertNotIn("inventory", invalid.values)

    def test_sparse_absence_is_not_air(self):
        baseline = frame(0, blocks={"0,80,2": "stone"})
        match = PredicateEngine(baseline).evaluate({"kind": "block", "pos": [0, 81, 2], "item": "air"}, baseline)
        self.assertIsNone(match.value)

    def test_three_valued_compositors(self):
        baseline = frame(0, inventory={"oak_log": 1})
        engine = PredicateEngine(baseline)
        unknown = {"kind": "compare", "field": "target_visible", "op": "eq", "value": True}
        self.assertTrue(engine.evaluate({"any": [unknown, inv("oak_log", 1)]}, baseline).value)
        self.assertIsNone(engine.evaluate({"all": [unknown, inv("oak_log", 1)]}, baseline).value)
        self.assertFalse(engine.evaluate({"all": [unknown, inv("stone", 1)]}, baseline).value)

    def test_progress_latches_initial_material_after_consumption(self):
        spec = builtin("craft_the_crafting_table")
        evaluator = TaskEvaluator(spec, frame(0, inventory={"oak_log": 1}))
        self.assertTrue(evaluator.update(frame(0, inventory={"oak_log": 1}))["progress"]["material_ready"]["value"])
        result = evaluator.update(frame(1, inventory={"crafting_table": 1}))
        self.assertTrue(result["success"])
        self.assertTrue(result["progress"]["material_ready"]["value"])
        self.assertEqual(result["completion_time"]["game_ticks"], 1)

    def test_final_success_does_not_require_optional_progress(self):
        baseline = frame(0, kill_entity={"zombie": 0}, health=20)
        evaluator = TaskEvaluator(builtin("combat_zombie"), baseline)
        result = evaluator.update(frame(1, kill_entity={"zombie": 1}, health=2))
        self.assertTrue(result["success"])
        self.assertIsNone(result["progress"]["found"]["value"])
        self.assertIsNone(result["progress"]["effective_attack"]["value"])
        self.assertEqual(result["metrics"]["remaining_health"]["value"], 2)
        self.assertFalse(result["metrics"]["deaths"]["known"])

    def test_explicit_extra_constraint_gates_success(self):
        spec = replace(builtin("combat_zombie"), constraints={"health": {
            "kind": "compare", "field": "health", "op": "ge", "value": 5}})
        baseline = frame(0, kill_entity={"zombie": 0}, health=20)
        self.assertFalse(TaskEvaluator(spec, baseline).update(frame(1, kill_entity={"zombie": 1}, health=2))["success"])

    def test_current_progress_does_not_latch_but_ever_does(self):
        spec = TaskEvaluationSpec("modes-v1", inv("crafting_table", 1), {
            "current": {"predicate": inv("oak_log", 1), "mode": "current"},
            "ever": progress(inv("oak_log", 1))})
        baseline = frame(0, inventory={"oak_log": 1})
        evaluator = TaskEvaluator(spec, baseline)
        evaluator.update(baseline)
        result = evaluator.update(frame(1, inventory={}))
        self.assertFalse(result["progress"]["current"]["value"])
        self.assertTrue(result["progress"]["ever"]["value"])

    def test_no_damage_inferred_from_buttons_and_no_death_inferred_from_health(self):
        raw = {"health": 0, "adapter": {"tick_inputs": [{"keys": ["LB"]}]}}
        facts = extract(raw, episode="a", tick=1, wall_seconds=.05)
        self.assertNotIn("target_damaged", facts.values)
        self.assertNotIn("deaths", facts.values)

    def test_required_unknown_capability_rejected(self):
        spec = TaskEvaluationSpec("exact-zombie-v1", {"kind": "compare", "field": "target_uuid_killed", "op": "eq", "value": True})
        with self.assertRaises(ValueError): spec.validate({"kill_entity"})

    def test_reward_repeats_and_revision_cannot_change_evaluation(self):
        baseline = frame(0, inventory={})
        spec = TaskEvaluationSpec("fixed-v1", inv("dirt", 1))
        results = []
        for amount in (1., 9.):
            evaluator = TaskEvaluator(spec, baseline)
            reward = FactReward(RewardSpec("reward-v1", amount, -1., {
                "found_dirt": {"predicate": inv("dirt", 1), "weight": 2., "mode": "first"}}), baseline)
            evaluator.update(baseline)
            reached = frame(1, inventory={"dirt": 1})
            result = evaluator.update(reached)
            results.append(result)
            self.assertEqual(reward.update(reached, result).value, amount + 2.)
            self.assertEqual(reward.update(reached, result).value, 0.)
        self.assertEqual(results[0], results[1])

    def test_zero_reward_evaluation_can_report_unknown_without_fabricating_reward(self):
        baseline = frame(0)
        spec = builtin("combat_zombie")
        evaluation = TaskEvaluator(spec, baseline).update(baseline, termination="truncated")
        self.assertIsNone(evaluation["success"])
        self.assertEqual(FactReward(RewardSpec("zero-v1", 0., 0.), baseline).update(baseline, evaluation).value, 0.)
        self.assertIsNone(FactReward(RewardSpec("nonzero-v1", 1., -1.), baseline).update(baseline, evaluation).value)

    def test_teacher_cannot_change_main_task_success(self):
        import json
        from unittest.mock import patch
        from actrethink.core import TaskSpec
        from actrethink.teachers import Teacher
        task = asdict(TaskSpec("throw_a_snowball", "投雪球", {"stock": "throw_a_snowball"},
                    20, 5., 10, "v1", evaluation={"builtin": "throw_a_snowball"}))
        changed = {**task, "evaluation": asdict(builtin("collect_dirt"))}
        course = {"tasks": [changed], "dependencies": {task["id"]: []}}
        teacher = Teacher({"model": "test", "generation": {}, "timeout_seconds": 1.,
                           "frames_per_request": 1, "course_prompt": "test"})
        with patch.object(teacher, "complete", return_value=json.dumps(course)):
            with self.assertRaisesRegex(ValueError, "fixed main-task"):
                teacher.propose("review", task, "unused.json")

    def test_mixed_evaluation_modes_fail_before_collection(self):
        from unittest.mock import patch
        from actrethink.evaluation import evaluate_suite
        episodes = [{"task": {"id": "a", "revision": "v1", "evaluation": {"builtin": "collect_dirt"}}},
                    {"task": {"id": "a", "revision": "v1"}}]
        with tempfile.TemporaryDirectory() as root, patch("actrethink.rollouts.collect") as collect:
            with self.assertRaisesRegex(ValueError, "do not aggregate"):
                evaluate_suite({"episodes": episodes, "expected_model": "model", "suite_revision": "v1"}, root)
            collect.assert_not_called()

    def test_cross_episode_and_backwards_time_rejected(self):
        baseline = frame(0, inventory={})
        evaluator = TaskEvaluator(TaskEvaluationSpec("v1", inv("dirt", 1)), baseline)
        evaluator.update(frame(2, inventory={}))
        with self.assertRaises(ValueError): evaluator.update(frame(1, inventory={}))
        with self.assertRaises(ValueError): PredicateEngine(baseline).evaluate(inv("dirt", 1), replace(baseline, episode="other"))

    def test_trusted_component_registration(self):
        name = "test_visible_component"
        from mcu_watcher.predicates import COMPONENTS
        if name not in COMPONENTS:
            register_component(name, lambda rule: {"visible"},
                               lambda rule, now, baseline: Match(now.values["visible"], {"tick": now.tick}))
        baseline = frame(0)
        self.assertIsNone(PredicateEngine(baseline).evaluate({"kind": name}, baseline).value)
        self.assertTrue(PredicateEngine(baseline).evaluate({"kind": name}, frame(1, visible=True)).value)

    def test_six_simplified_tasks_positive_negative_and_interference(self):
        cases = {
            "throw_a_snowball": ({"use_item": {}}, {"use_item": {"snowball": 1}}, {"use_item": {"egg": 1}}),
            "lay_carpet": ({"blocks": {"0,81,2": "air"}}, {"blocks": {"0,81,2": "white_carpet"}}, {"blocks": {"1,81,2": "white_carpet", "0,81,2": "air"}}),
            "make_fire_with_flint_and_steel": ({"blocks": {"0,81,2": "air"}}, {"blocks": {"0,81,2": "fire"}}, {"blocks": {"1,81,2": "fire", "0,81,2": "air"}}),
            "collect_dirt": ({"inventory": {}}, {"inventory": {"dirt": 1}}, {"inventory": {"stone": 1}}),
            "mine_iron_ore": ({"inventory": {}}, {"inventory": {"iron_ore": 1}}, {"inventory": {"gold_ore": 1}}),
            "plant_wheats": ({"blocks": {"0,81,2": "air"}}, {"blocks": {"0,81,2": "wheat"}}, {"blocks": {"0,81,2": "carrots"}})}
        for name, (initial, positive, interference) in cases.items():
            with self.subTest(name=name):
                evaluator = TaskEvaluator(builtin(name), frame(0, **initial))
                self.assertFalse(evaluator.update(frame(1, **initial))["success"])
                self.assertFalse(evaluator.update(frame(2, **interference))["success"])
                self.assertTrue(evaluator.update(frame(3, **positive))["success"])


class ReplayTests(unittest.TestCase):
    def test_end_event_and_initial_once_reward_match_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = builtin("collect_dirt")
            f = frame(0, inventory={"oak_log": 1})
            evaluator = TaskEvaluator(spec, f)
            rspec = RewardSpec("first-v1", 1., -1., {"ready": {
                "predicate": inv("oak_log", 1), "weight": 2., "mode": "first"}})
            reward = FactReward(rspec, f)
            first = reward.update(f, evaluator.update(f))
            final = reward.update(f, evaluator.update(f, termination="aborted"))
            append(root / "facts.jsonl", {"frame": asdict(f), "evaluation_digest": digest(asdict(spec))})
            append(root / "facts.jsonl", {"event": "episode_end", "episode": f.episode, "tick": 0, "termination": "aborted"})
            result = relabel(root / "facts.jsonl", asdict(spec), asdict(rspec), root / "result.json")
            self.assertEqual([r["reward"] for r in result["records"]], [asdict(first), asdict(final)])

    def test_online_offline_equal_and_input_immutable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = builtin("collect_dirt")
            reward_spec = RewardSpec("r1", 1., -1., {})
            frames = [frame(0, inventory={}), frame(1, inventory={"dirt": 1})]
            evaluator, reward = TaskEvaluator(spec, frames[0]), FactReward(reward_spec, frames[0])
            expected = []
            for f in frames:
                termination = "passed" if f.tick else None
                evaluation = evaluator.update(f, termination=termination)
                expected.append(asdict(reward.update(f, evaluation)))
                append(root / "facts.jsonl", {"frame": asdict(f), "termination": termination,
                    "evaluation_digest": digest(asdict(spec))})
            original = (root / "facts.jsonl").read_bytes()
            result = relabel(root / "facts.jsonl", asdict(spec), asdict(reward_spec), root / "new.json")
            self.assertEqual(expected, [r["reward"] for r in result["records"]])
            self.assertEqual(original, (root / "facts.jsonl").read_bytes())
            changed = asdict(spec); changed["success"] = inv("stone", 1)
            with self.assertRaises(ValueError): relabel(root / "facts.jsonl", changed, asdict(reward_spec), root / "changed.json")

    def test_missing_new_reward_facts_produces_invalid_diagnostic_not_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = builtin("collect_dirt")
            append(root / "facts.jsonl", {"frame": asdict(frame(0, inventory={})), "evaluation_digest": digest(asdict(spec))})
            reward = RewardSpec("r2", 1., -1., {"visible": {"predicate": {"kind": "compare", "field": "visible", "op": "eq", "value": True}, "weight": 1., "mode": "first"}})
            with self.assertRaises(ValueError): relabel(root / "facts.jsonl", asdict(spec), asdict(reward), root / "missing.json")
            artifact = read_json(root / "missing.json")
            self.assertFalse(artifact["valid_for_training"])
            self.assertIsNone(artifact["records"][0]["reward"]["value"])


class EnvironmentTests(unittest.TestCase):
    def test_new_environment_ends_without_legacy_intermediate_checks(self):
        from actrethink.core import TaskSpec
        from actrethink.environments.fact_watcher import FactWatcherEnvironment
        class Adapter:
            def info(self, crafted=False):
                return {"player_pos": {"x": .5, "y": 81, "z": .5, "pitch": 0},
                        "inventory": {0: {"type": "crafting_table" if crafted else "oak_log", "quantity": 1}},
                        "equipped_items": {"mainhand": {"type": "oak_log"}}}
            def reset(self, config): return "image", self.info()
            def step_tick(self, action): return "image", 0., False, False, {**self.info(True), "adapter": {}}
            def close(self): pass
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = FactWatcherEnvironment(Adapter(), asdict(RewardSpec("r1", 1., -1.)), log=root / "watcher.jsonl")
            task = TaskSpec("craft_the_crafting_table", "合成工作台", {"stock": "craft_the_crafting_table"},
                    20, 5., 10, "simple-v1", evaluation={"builtin": "craft_the_crafting_table"})
            env.reset(task)
            _, feedback, _, _ = env.step_tick(None)
            self.assertEqual(feedback.status, "passed")
            self.assertEqual(feedback.reward, 1.)
            self.assertTrue(env.evaluation_result["progress"]["material_ready"]["value"])
            artifact = relabel(root / "facts.jsonl", asdict(env.spec), asdict(env.reward_spec), root / "relabel.json")
            self.assertTrue(artifact["valid_for_training"])
            env.close()


if __name__ == "__main__": unittest.main()
