"""Offline checks for Story32 configuration and completion rules."""

import unittest
from unittest import mock
from dataclasses import replace
import sys

from eval.cyberpunk.story_eval import StoryQuestEvaluator, load_story_suite
from eval.cyberpunk.run_eval import (
    _base_result,
    _finish_result,
    _select_scenarios,
    _tracked_objective_summary,
    run_scenario,
)
from eval.cyberpunk.utils import parse_output


def quest_event(name, quest_hash, from_state=None, to_state=None):
    body = {"questHash": quest_hash}
    if from_state is not None:
        body["from"] = from_state
    if to_state is not None:
        body["to"] = to_state
    return {"eventName": name, "eventBody": body}


class StoryEvalChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.suite = load_story_suite(validate_saves=True)

    def test_manifest_has_32_unique_saves_and_default_timeout(self):
        self.assertEqual(self.suite.name, "story32")
        self.assertEqual(len(self.suite.scenarios), 32)
        self.assertEqual(len({item.id for item in self.suite.scenarios}), 32)
        self.assertEqual(len({item.save_name for item in self.suite.scenarios}), 32)
        self.assertTrue(all(item.timeout_minutes == 5 for item in self.suite.scenarios))
        self.assertEqual(self.suite.scenarios[0].id, "StoryQuest/00_救人")

    def test_disabled_scenarios_are_skipped_unless_requested(self):
        first = replace(self.suite.scenarios[0], enabled=False)
        suite = replace(
            self.suite,
            scenarios=(first,) + self.suite.scenarios[1:],
        )
        selected = _select_scenarios(suite)
        self.assertNotIn(first.id, {item.id for item in selected})
        self.assertIn(
            first.id,
            {item.id for item in _select_scenarios(suite, include_disabled=True)},
        )
        with self.assertRaisesRegex(ValueError, "disabled"):
            _select_scenarios(suite, task_id=first.id)

    def test_continue_starts_at_selected_task_and_skips_disabled(self):
        disabled = replace(self.suite.scenarios[1], enabled=False)
        suite = replace(
            self.suite,
            scenarios=(self.suite.scenarios[0], disabled)
            + self.suite.scenarios[2:],
        )
        selected = _select_scenarios(
            suite,
            task_id="StoryQuest/00_救人",
            continue_from_task=True,
        )
        self.assertEqual(selected[0].id, "StoryQuest/00_救人")
        self.assertEqual(selected[1].id, "StoryQuest/02_扬名立万")
        self.assertNotIn(disabled.id, {item.id for item in selected})

    def test_runtime_timeout_override_has_highest_priority(self):
        scenario = self.suite.get("StoryQuest/00_救人")
        with mock.patch("eval.cyberpunk.run_eval.sys.platform", "linux"):
            result = run_scenario(
                scenario,
                controller="manual",
                timeout_minutes=20,
                result_path="",
            )
        self.assertEqual(result["configured_timeout_seconds"], 1200)
        self.assertEqual(result["outcome"], "error")
        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "FAIL")

    def test_failed_result_contains_current_tracked_objective(self):
        class FakeBridge:
            def list_tracked_objective(self, wait=0.8):
                return "OK:1", {
                    "tracked": {
                        "hash": 456,
                        "class": "gameJournalQuestObjective",
                        "title": "前往诊所。",
                    },
                    "objective": {
                        "hash": 456,
                        "class": "gameJournalQuestObjective",
                        "title": "前往诊所。",
                        "state": 2,
                    },
                    "quest": {"hash": 123, "title": "义体大夫"},
                }

        summary = _tracked_objective_summary(FakeBridge())
        self.assertEqual(summary["hash"], 456)
        self.assertEqual(summary["description"], "前往诊所。")

        scenario = self.suite.get("StoryQuest/01_义体大夫")
        result = _base_result(scenario, "manual", 5, "test-session")
        result = _finish_result(
            result,
            "timeout",
            result["timestamp"],
            {"tracked_objective": summary},
        )
        self.assertEqual(result["current_objective_hash"], 456)
        self.assertEqual(result["current_objective_description"], "前往诊所。")

    def test_standard_quest_requires_matching_hash(self):
        scenario = self.suite.get("StoryQuest/00_救人")
        evaluator = StoryQuestEvaluator(scenario)
        done, _info = evaluator.evaluate(
            [quest_event("QuestSucceeded", scenario.quest_hash + 1)]
        )
        self.assertFalse(done)
        done, info = evaluator.evaluate(
            [quest_event("QuestSucceeded", scenario.quest_hash)]
        )
        self.assertTrue(done)
        self.assertEqual(info["matched_event"]["eventName"], "QuestSucceeded")

    def test_hash_matching_accepts_signed_unsigned_forms(self):
        scenario = self.suite.get("StoryQuest/02_扬名立万")
        evaluator = StoryQuestEvaluator(scenario)
        unsigned_hash = scenario.quest_hash & 0xFFFFFFFF
        done, _info = evaluator.evaluate(
            [quest_event("QuestSucceeded", unsigned_hash)]
        )
        self.assertTrue(done)

    def test_quest_failed_is_terminal_metadata_not_success(self):
        scenario = self.suite.get("StoryQuest/03_拿货")
        evaluator = StoryQuestEvaluator(scenario)
        done, info = evaluator.evaluate(
            [quest_event("QuestFailed", scenario.quest_hash)]
        )
        self.assertFalse(done)
        self.assertTrue(info["quest_failed"])

    def test_tapeworm_early_segment_accepts_active_to_inactive(self):
        scenario = self.suite.get("StoryQuest/20_死城-裂头")
        evaluator = StoryQuestEvaluator(scenario)
        evaluator.initialize_active_quests(
            [{"hash": scenario.quest_hash, "state": "2ULL"}]
        )
        done, info = evaluator.evaluate(
            [
                quest_event(
                    "QuestStateChanged", scenario.quest_hash, "2ULL", "1ULL"
                )
            ]
        )
        self.assertTrue(done)
        self.assertTrue(info["target_seen_active"])

    def test_tapeworm_segment_can_activate_after_reset(self):
        scenario = self.suite.get("StoryQuest/25_裂头蚴3")
        evaluator = StoryQuestEvaluator(scenario)
        done, _info = evaluator.evaluate(
            [quest_event("QuestStateChanged", scenario.quest_hash, 2, 1)]
        )
        self.assertFalse(done)
        done, _info = evaluator.evaluate(
            [
                quest_event("QuestStarted", scenario.quest_hash, 1, 2),
                quest_event("QuestStateChanged", scenario.quest_hash, 2, 1),
            ]
        )
        self.assertTrue(done)

    def test_tapeworm_four_requires_quest_succeeded(self):
        scenario = self.suite.get("StoryQuest/28_裂头蚴4")
        evaluator = StoryQuestEvaluator(scenario)
        evaluator.initialize_active_quests([{"hash": scenario.quest_hash, "state": 2}])
        done, _info = evaluator.evaluate(
            [quest_event("QuestStateChanged", scenario.quest_hash, 2, 1)]
        )
        self.assertFalse(done)
        done, _info = evaluator.evaluate(
            [quest_event("QuestSucceeded", scenario.quest_hash, 2, 3)]
        )
        self.assertTrue(done)

    def test_model_action_parser_returns_six_chunks(self):
        thought, actions = parse_output(
            "look forward<|action_start|>120 0 0 ; W ; W ; ; ; ;<|action_end|>"
        )
        self.assertEqual(thought, "look forward")
        self.assertEqual(len(actions), 6)
        self.assertEqual(actions[0][0], (20, 0, 0))
        self.assertEqual(actions[0][1], ["w"])

    @unittest.skipUnless(sys.platform == "win32", "TaskRegistry runtime is Windows-only")
    def test_task_registry_builds_story_quest(self):
        from env.task_registry import TaskRegistry

        registry = TaskRegistry("cyberpunk")
        registry.load_configs()
        task = registry.make("StoryQuest/00_救人")
        self.assertEqual(task.task_name, "StoryQuest/00_救人")
        self.assertEqual(task.save_name, "00_救人")


if __name__ == "__main__":
    unittest.main()
