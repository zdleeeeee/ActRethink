"""Stage03 contracts and integration tests; no API, model download or game process."""
import base64
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "mcu-watcher/adapter/src"))
sys.path.insert(0, str(ROOT / "evaluation-main"))

from actrethink.core import TaskSpec
from actrethink.curricula import select, validate_course
from actrethink.datasets import export_reviewed, assert_disjoint, validate_sample, supervision_labels
from actrethink.environments.watcher import scenario_for, WatcherEnvironment
from actrethink.evaluation import qualify
from actrethink.orchestration import LearningRound, PHASES
from actrethink.rewards import CheckpointReward
from actrethink.rollouts import portable_context
from actrethink.storage import append, read_json, write_json, within
from actrethink.training.lora import inspect_checkpoint
from actrethink.training.rl import validate_trajectory, require_policy_capabilities


def task(id="throw_a_snowball"):
    return TaskSpec(id, "throw", {"stock": id}, 20, 5., 10, "v1")


class Stage03Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def reward(self):
        return CheckpointReward(checkpoint_weights={"a": .2}, success_reward=1.,
                                failure_reward=-1., revision="v1")

    def test_checkpoint_rewards_once_and_episode_isolation(self):
        reward = self.reward()
        state = {"session": "s1", "run": 1, "task": "t", "completed": ["a"], "status": "preparing"}
        self.assertEqual(reward.update(state).reward, 0)
        state["status"] = "running"
        self.assertEqual(reward.update(state).reward, .2)
        self.assertEqual(reward.update(state).reward, 0)
        state["status"] = "passed"
        self.assertEqual(reward.update(state).reward, 1)
        self.assertEqual(reward.update(state).reward, 0)
        with self.assertRaises(ValueError):
            reward.update({**state, "session": "s2"})
        reward.reset()
        self.assertEqual(reward.update({**state, "session": "s2"}).reward, 1.2)

    def test_unknown_truncation_is_not_failure_reward(self):
        state = {"run": 1, "task": "t", "completed": [], "status": "truncated"}
        self.assertEqual(self.reward().update(state).reward, 0)

    def test_scenario_and_dependency_capabilities(self):
        self.assertEqual(scenario_for(task()).timeout_steps, 20)
        first = asdict(task())
        second = {**asdict(task()), "id": "second"}
        course = {"tasks": [first, second], "dependencies": {first["id"]: [], "second": [first["id"]]}}
        self.assertEqual(select(course, strategy="fixed", qualified=[], scores={}), first["id"])
        self.assertEqual(select(course, strategy="weakest", qualified=[first["id"]], scores={"second": 0}), "second")
        self.assertIsNone(select(course, strategy="fixed", qualified=[first["id"], "second"], scores={}))
        course["dependencies"][first["id"]] = ["second"]
        with self.assertRaises(ValueError): validate_course(course)
        invalid = asdict(task())
        invalid["backend"] = "fabric"
        with self.assertRaises(ValueError): scenario_for(TaskSpec(**invalid))

    def test_custom_json_coordinates_compile_to_hashable_sensor_positions(self):
        from dataclasses import replace
        spec = replace(task(), scenario={"pitch": 0, "loadout": "snowball 16", "setup": [],
            "ready": [{"kind": "block", "pos": [0, 80, 2], "item": "stone"}],
            "goals": [{"id": "place", "label": "place", "checks": [
                {"kind": "block", "pos": [0, 81, 2], "item": "stone"}]}]})
        scenario = scenario_for(spec)
        self.assertEqual(scenario.ready[0]["pos"], (0, 80, 2))
        self.assertEqual(scenario.goals[0].checks[0]["pos"], (0, 81, 2))

    def sample_episode(self):
        (self.root / "frame.jpg").write_bytes(b"fake image bytes")
        action = "<|action_start|>0 0 0" + "<|action_sep|>" * 6 + "<|action_end|>"
        record = {"observation_index": 0, "instruction": "throw", "raw_output": action,
                  "execution_status": "executed", "adapter": {"executed_ticks": 4},
                  "context_verified": True, "training_messages": [
                      {"role": "system", "content": "throw"}, {"role": "user", "content": "<image>"}],
                  "training_images": ["frame.jpg"]}
        append(self.root / "execution.jsonl", record)
        review = {"channel": "throw", "split_group": "scene1", "revision": "r1", "segments": [
            {"verdict": "correct", "observation_index": 0, "training_instruction": "throw"}]}
        return record, review

    def test_export_current_target_portable_and_split_separation(self):
        _, review = self.sample_episode()
        output = self.root / "dataset"
        samples = export_reviewed(self.root, review, output)
        self.assertEqual(samples[0]["target_message"], 2)
        validate_sample(samples[0], output)
        with self.assertRaises(ValueError):
            assert_disjoint(output / "samples.jsonl", output / "samples.jsonl")
        with self.assertRaises(FileExistsError): export_reviewed(self.root, review, output)

    def test_partial_unverified_and_unreviewed_thought_rejected(self):
        record, review = self.sample_episode()
        for changes in ({"execution_status": "partially_executed"}, {"context_verified": False},
                        {"raw_output": "<|thought_start|>bad<|thought_end|>action"}):
            (self.root / "execution.jsonl").unlink()
            append(self.root / "execution.jsonl", {**record, **changes})
            with self.assertRaises(ValueError): export_reviewed(self.root, review, self.root / "data")

    def test_instruction_conversion_requires_whole_context_review(self):
        _, review = self.sample_episode()
        review["segments"][0]["training_instruction"] = "original task"
        with self.assertRaises(ValueError): export_reviewed(self.root, review, self.root / "data")
        decision = review["segments"][0]
        decision.update(context_reviewed=True, messages=[{"role": "system", "content": "original task"},
                        {"role": "user", "content": "<image>"}], images=["frame.jpg"])
        self.assertEqual(len(export_reviewed(self.root, review, self.root / "data")), 1)

    def test_context_capture_has_only_returned_history_and_preserves_order(self):
        url = "data:image/jpeg;base64," + base64.b64encode(b"image").decode()
        context = {"schema": 1, "messages": [{"role": "system", "content": "goal"},
                  {"role": "user", "content": [{"type": "text", "text": "guide"},
                   {"type": "image_url", "image_url": {"url": url}}]}]}
        captured = portable_context(context, self.root)
        self.assertEqual(captured["training_messages"][-1]["content"], "guide<image>")
        self.assertEqual(len(captured["training_images"]), 1)
        self.assertFalse(portable_context(None, self.root)["context_verified"])
        with self.assertRaises(ValueError): within(self.root, "../private.json")

    def test_round_resume_does_not_repeat_completed_steps(self):
        calls = []
        handlers = {p: (lambda previous, phase=p: calls.append(phase) or {"done": phase}) for p in PHASES}
        round = LearningRound(self.root, {"revision": "r1"})
        first = round.run(handlers)
        self.assertEqual(calls, list(PHASES))
        self.assertEqual(first, round.run(handlers))
        self.assertEqual(calls, list(PHASES))
        with self.assertRaises(ValueError): LearningRound(self.root, {"revision": "r2"})

    def test_interrupted_mutation_requires_reconciliation(self):
        round = LearningRound(self.root, {})
        handlers = {p: lambda previous: {} for p in PHASES}
        def fail(previous): raise RuntimeError("GPU interruption")
        handlers["train"] = fail
        with self.assertRaises(RuntimeError): round.run(handlers)
        handlers["train"] = lambda previous: {}
        with self.assertRaisesRegex(RuntimeError, "reconcile"): round.run(handlers)

    def test_acceptance_and_rl_missing_fields(self):
        self.assertFalse(qualify({"success": 1}, {})["accepted"])
        self.assertFalse(qualify({"success": float("nan")}, {"success": {"minimum": .5}})["accepted"])
        self.assertTrue(qualify({"success": 1}, {"success": {"minimum": .5}})["accepted"])
        with self.assertRaises(ValueError): require_policy_capabilities([], ["log_probs"])
        with self.assertRaises(ValueError): validate_trajectory([{}], ["log_probs"])

    def test_current_turn_labels_mask_all_history_and_padding(self):
        self.assertEqual(supervision_labels([1, 2, 3, 4, 5, 0], [1, 2, 3], [1, 1, 1, 1, 1, 0]),
                         [-100, -100, -100, 4, 5, -100])
        with self.assertRaises(ValueError): supervision_labels([1, 2, 3], [1, 7])
        with self.assertRaises(ValueError): supervision_labels([1, 2, 3], [1, 2, 3])

    def test_vendor_catalog_is_in_sync(self):
        from mcu_watcher.catalog import TASKS, validate_specs
        self.assertEqual(len(validate_specs()), 87)
        actual = read_json(ROOT / "mcu-watcher/src/main/resources/microeval/watcher_catalog.json")
        self.assertEqual(actual, json.loads(json.dumps({"schema": 1, "minecraft": "26.3", "tasks": TASKS})))

    def test_workflow_reference_and_external_job_stale_results(self):
        from actrethink.workflow import resolve
        from actrethink.jobs import run_job
        self.assertEqual(resolve({"task": {"$ref": "course.tasks.0"}},
                         {"course": {"tasks": [{"id": "x"}]}}), {"task": {"id": "x"}})
        result = self.root / "old-result.json"
        write_json(result, {"old": True})
        with self.assertRaises(FileExistsError):
            run_job({"argv": [sys.executable, "-c", "pass"], "cwd": str(self.root),
                     "result_file": str(result)}, self.root / "job")

    def test_round_lock_prevents_duplicate_work_and_reconcile_checks_evidence(self):
        from actrethink.storage import exclusive
        round = LearningRound(self.root, {})
        with exclusive(self.root / ".runtime/round.lock"):
            with self.assertRaises(RuntimeError):
                round.run({p: lambda previous: {} for p in PHASES})
        handlers = {p: lambda previous: {} for p in PHASES}
        handlers["diagnose"] = lambda previous: (_ for _ in ()).throw(RuntimeError("interrupted"))
        with self.assertRaises(RuntimeError): round.run(handlers)
        artifact = self.root / "result.json"
        write_json(artifact, {})
        import hashlib
        with self.assertRaises(ValueError): round.reconcile("diagnose", {}, {str(artifact): "bad"})
        round.reconcile("diagnose", {}, {str(artifact): hashlib.sha256(artifact.read_bytes()).hexdigest()})
        self.assertEqual(read_json(self.root / "diagnose.json")["status"], "completed")

    def test_teacher_replay_and_all_frames_coverage(self):
        from actrethink.teachers import Teacher
        from actrethink.storage import digest
        from unittest.mock import patch
        config = {"model": "test", "generation": {}, "timeout_seconds": 1., "frames_per_request": 2,
                  "review_prompt": "review", "synthesis_prompt": "combine"}
        teacher = Teacher(config)
        messages = [{"role": "user", "content": "public"}]
        cached = self.root / "teacher.json"
        write_json(cached, {"request_digest": digest({"model": "test", "messages": messages}),
                            "content": "saved"})
        self.assertEqual(teacher.complete(messages, cached, replay=True), "saved")
        with self.assertRaises(ValueError): teacher.complete([], cached, replay=True)
        with self.assertRaises(FileNotFoundError): teacher.complete(messages, self.root / "missing", replay=True)
        calls = []
        def complete(messages, output, **kwargs):
            calls.append(messages)
            return "summary"
        segments = [[(0, "a"), (1, "b")], [(2, "c")]]
        with patch("actrethink.teachers.video_segments", return_value=iter(segments)), patch.object(teacher, "complete", side_effect=complete):
            teacher.review("public.mp4", "goal", self.root / "review")
        self.assertEqual(read_json(self.root / "review/coverage.json")["ranges"], [[0, 1], [2, 2]])
        self.assertEqual(len(calls), 3)

    def test_checkpoint_header_inspection_rejects_fp8(self):
        write_json(self.root / "config.json", {"model_type": "qwen3_5"})
        def weight(dtype):
            header = json.dumps({"weight": {"dtype": dtype, "shape": [1], "data_offsets": [0, 2]}}).encode()
            (self.root / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"00")
        weight("BF16")
        self.assertEqual(inspect_checkpoint(self.root)["dtypes"], ["BF16"])
        weight("F8_E4M3")
        with self.assertRaises(ValueError): inspect_checkpoint(self.root)

    def test_server_context_prefix_is_causal_and_does_not_mutate_history(self):
        spec = importlib.util.spec_from_file_location("context_export", ROOT / "qwen3.5-weihao-history_reasoning_1004/training_context.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        history = [{"role": "user", "content": "old"}, {"role": "assistant", "content": "action"}]
        result = module.snapshot("system", history, {"role": "user", "content": "now"}, "guide")
        self.assertEqual(history[0]["content"], "old")
        self.assertEqual(result["messages"][1]["content"][0]["text"], "guide")
        self.assertEqual(result["messages"][-1]["content"], "now")


class WatcherIntegrationTests(unittest.TestCase):
    def test_time_limit_is_truncation_without_failure_reward(self):
        class Adapter:
            def reset(self, config): return "pixels", self.info()
            def info(self):
                return {"player_pos": {"x": .5, "y": 81, "z": .5, "pitch": 0},
                        "inventory": {0: {"type": "snowball", "quantity": 16}},
                        "equipped_items": {"mainhand": {"type": "snowball"}}, "use_item": {"snowball": 0}}
            def step_tick(self, action): return "pixels", 99., False, False, {**self.info(), "adapter": {}}
            def close(self): pass
        with tempfile.TemporaryDirectory() as directory:
            spec = task()
            from dataclasses import replace
            env = WatcherEnvironment(Adapter(), CheckpointReward(checkpoint_weights={}, success_reward=1.,
                        failure_reward=-1., revision="v1"), log=Path(directory) / "events.jsonl")
            env.reset(replace(spec, game_ticks=1))
            _, feedback, _, _ = env.step_tick(None)
            self.assertEqual(feedback.status, "truncated")
            self.assertEqual(feedback.reward, 0.)
            env.close()
            events = [json.loads(line) for line in (Path(directory) / "events.jsonl").read_text().splitlines()]
            self.assertEqual([r["status"] for r in events if r["event"] == "finished"], ["truncated"])

    def test_fixture_once_formal_tick_rewards_and_no_state_in_observation(self):
        from types import SimpleNamespace
        class Adapter:
            def __init__(self): self.resets = 0; self.closed = False
            def reset(self, config):
                self.resets += 1
                self.config = config
                return "pixels", self.info(16)
            def info(self, count):
                return {"player_pos": {"x": .5, "y": 81, "z": .5, "pitch": 0},
                        "inventory": {0: {"type": "snowball", "quantity": count}},
                        "equipped_items": {"mainhand": {"type": "snowball"}},
                        "use_item": {"snowball": 1 if count == 15 else 0}}
            def step_tick(self, action):
                return "new_pixels", 999, False, False, {**self.info(15), "adapter": {"tick_actions": [], "tick_inputs": []}}
            def close(self): self.closed = True
        with tempfile.TemporaryDirectory() as root:
            adapter = Adapter()
            env = WatcherEnvironment(adapter, CheckpointReward(checkpoint_weights={}, success_reward=1.,
                        failure_reward=-1., revision="v1"), log=Path(root) / "events.jsonl")
            observation = env.reset(task())
            self.assertEqual(set(asdict(observation)), {"image", "instruction", "guidance"})
            self.assertEqual(adapter.resets, 1)
            observation, feedback, _, _ = env.step_tick(None)
            self.assertEqual(feedback.status, "passed")
            self.assertEqual(feedback.reward, 1.)
            env.close()
            events = [json.loads(line) for line in (Path(root) / "events.jsonl").read_text().splitlines()]
            self.assertEqual(sum(row["event"] == "started" for row in events), 1)
            self.assertEqual(sum(row["event"] == "finished" for row in events), 1)

    def test_realtime_bridge_records_full_execution_and_causal_context(self):
        import copy
        from types import SimpleNamespace
        import numpy as np
        from minecraft_fixtures import FakeSim
        from env.minecraft.minecraft_env import MinecraftEnvAdapter
        from eval.minecraft.realtime import run_realtime_loop
        from actrethink.rollouts import CapturingClient, ControlBridge, WatcherEvaluator

        def info(count, uses):
            return {"player_pos": {"x": .5, "y": 81, "z": .5, "pitch": 0},
                    "inventory": {0: {"type": "snowball", "quantity": count}},
                    "equipped_items": {"mainhand": {"type": "snowball"}}, "use_item": {"snowball": uses}}
        class Adapter:
            def __init__(self):
                self.delegate = MinecraftEnvAdapter(simulator=FakeSim(), settle_ticks=0)
                self.used = 0
            def reset(self, config):
                image, _ = self.delegate.reset()
                return image, info(16, 0)
            def prepare_actions(self, action): return self.delegate.prepare_actions(action)
            def step_tick(self, action):
                image, reward, terminated, truncated, private = self.delegate.step_tick(action)
                self.used += int(bool(action[0].get("use")))
                return image, reward, terminated, truncated, {**private, **info(15 if self.used >= 4 else 16, self.used)}
            def close(self): self.delegate.close()
        class Client:
            def complete(self, messages, **kwargs):
                self.last_training_context = {"schema": 1, "messages": copy.deepcopy(messages)}
                return "<|action_start|>0 0 0" + "<|action_sep|>RB" * 6 + "<|action_end|>"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "frames").mkdir()
            env = WatcherEnvironment(Adapter(), CheckpointReward(checkpoint_weights={}, success_reward=1.,
                        failure_reward=-1., revision="v1"), log=root / "private/watcher.jsonl")
            observation = env.reset(task())
            captured = CapturingClient(Client(), root)
            records = []
            def emit(record):
                if "event" not in record:
                    record.update(captured.contexts.pop(record["observation_index"], {}))
                records.append(record)
            summary = {"steps": 0, "valid_actions": 0, "fallback_actions": 0}
            args = SimpleNamespace(max_steps=0, reasoning=True, coordination_config=None, evaluation_mode="watcher")
            evaluator = WatcherEvaluator(env)
            run_realtime_loop(ControlBridge(env, root), captured, args, root, "<instruction>", "throw", evaluator,
                              summary, {"image": observation.image}, emit, lambda image: base64.b64encode(b"pixels").decode())
            decisions = [r for r in records if r.get("execution_status") == "executed"]
            self.assertEqual(evaluator.result["status"], "passed")
            self.assertEqual(decisions[0]["adapter"]["executed_ticks"], 4)
            self.assertTrue(decisions[0]["context_verified"])
            self.assertNotIn("inventory", json.dumps(decisions[0]["training_messages"]))
            env.close()


if __name__ == "__main__": unittest.main()
