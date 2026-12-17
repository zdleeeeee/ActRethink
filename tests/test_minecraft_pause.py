"""Pause-mode collection: actual adapter mapping, fact evaluation and causal export."""
import base64
import copy
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'evaluation-main'))
sys.path.insert(0, str(ROOT / 'mcu-watcher/adapter/src'))
from minecraft_fixtures import FakeSim
from env.minecraft.minecraft_env import MinecraftEnvAdapter
from eval.minecraft.realtime import run_realtime_loop
from actrethink.core import TaskSpec
from actrethink.environments.fact_watcher import FactWatcherEnvironment
from actrethink.fact_rewards import RewardSpec
from actrethink.rollouts import CapturingClient, ControlBridge, WatcherEvaluator
from actrethink.storage import rows
from actrethink.timing import validate_timing

ACTION = '<|action_start|>0 0 0' + '<|action_sep|>W' * 6 + '<|action_end|>'


class Adapter:
    def __init__(self):
        self.delegate = MinecraftEnvAdapter(simulator=FakeSim(), settle_ticks=0)
        self.ticks = 0
    def info(self):
        return {'player_pos': {'x': .5, 'y': 81, 'z': .5, 'pitch': 0},
                'inventory': {0: {'type': 'snowball', 'quantity': 16}},
                'equipped_items': {'mainhand': {'type': 'snowball'}},
                'use_item': {'snowball': 0}}
    def reset(self, config):
        image, _ = self.delegate.reset()
        return image, self.info()
    def prepare_actions(self, action): return self.delegate.prepare_actions(action)
    def step_tick(self, action, **kwargs):
        image, reward, term, trunc, private = self.delegate.step_tick(action, **kwargs)
        self.ticks += 1
        image.fill(self.ticks)
        return image, reward, term, trunc, {**private, **self.info()}
    def close(self): self.delegate.close()


class Client:
    def __init__(self, adapter, blocked=False):
        self.adapter = adapter
        self.observations = []
        self.release = threading.Event()
        if not blocked: self.release.set()
    def complete(self, messages, **kwargs):
        before = self.adapter.ticks
        self.observations.append(before)
        self.release.wait()
        time.sleep(.03)
        if self.adapter.ticks != before:
            raise AssertionError('environment advanced during inference')
        self.last_training_context = {'schema': 1, 'messages': copy.deepcopy(messages)}
        return ACTION


class PauseTests(unittest.TestCase):
    def test_collect_and_evaluate_entrypoints_use_pause_and_export_auditable_actions(self):
        from contextlib import nullcontext
        from unittest.mock import patch
        from actrethink.rollouts import collect
        from actrethink.evaluation import evaluate_suite
        from actrethink.storage import read_json
        class Recorder:
            def __init__(self, *args, **kwargs): pass
            def save(self): return {'test_double': True}
        def make_client():
            adapter = Adapter()
            client = Client(adapter)
            client.check_server_config = lambda **kwargs: None
            client.server_health = {'training_context_export': True, 'model_path': str(Path('model').resolve())}
            client.reset = lambda: None
            active['adapter'] = adapter
            return nullcontext(client)
        active = {}
        task = TaskSpec('throw_a_snowball', 'throw', {'stock': 'throw_a_snowball'},
                       6, None, 10, 'pause-v1', evaluation={'builtin': 'throw_a_snowball'})
        config = {'time_mode': 'pause', 'task': asdict(task), 'seed': 0, 'settle_ticks': 0,
                  'reasoning': False, 'coordination_config': None,
                  'reward': asdict(RewardSpec('zero', 0, 0))}
        fake_modules = {'eval.minecraft.recording': SimpleNamespace(VerifiedRecordCallback=Recorder),
                        'eval.genshin.model_client': SimpleNamespace(
                            make_model_client=make_client)}
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, fake_modules), \
             patch('env.minecraft.minecraft_env.MinecraftEnvAdapter', side_effect=lambda **kwargs: active['adapter']):
            root = Path(directory)
            report = collect(config, root / 'episode')
            self.assertEqual(report['time_mode'], 'pause')
            self.assertEqual(report['realtime']['ticks'], 6)
            self.assertEqual(list(rows(root / 'episode/execution.jsonl'))[-1]['execution_status'], 'partially_executed')
            self.assertEqual(read_json(root / 'episode/report.json')['time_mode'], 'pause')
            result = evaluate_suite({'episodes': [config], 'expected_model': 'model',
                                     'suite_revision': 'pause-v1'}, root / 'evaluation')
            self.assertEqual(result['metrics']['valid_episode_count'], 1)
            self.assertEqual(result['metrics']['success_rate'], 0.)

    def run_case(self, wall=None, blocked=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'frames').mkdir()
            adapter = Adapter()
            env = FactWatcherEnvironment(adapter, asdict(RewardSpec('zero', 0, 0)),
                                         log=root / 'private/watcher.jsonl')
            env.execution_time_mode = 'pause'
            task = TaskSpec('throw_a_snowball', 'throw', {'stock': 'throw_a_snowball'},
                            6, wall, 10, 'pause-v1', evaluation={'builtin': 'throw_a_snowball'})
            task.validate()
            observation = env.reset(task)
            client = Client(adapter, blocked)
            captured = CapturingClient(client, root)
            records = []
            def emit(record):
                if 'event' not in record and 'observation_index' in record:
                    record.update(captured.contexts.pop(record['observation_index'], {}))
                records.append(record)
            summary = {'steps': 0, 'valid_actions': 0, 'fallback_actions': 0}
            evaluator = WatcherEvaluator(env)
            args = SimpleNamespace(time_mode='pause', max_steps=0, reasoning=False,
                       coordination_config=None, evaluation_mode='watcher')
            try:
                run_realtime_loop(ControlBridge(env, root), captured, args, root,
                    '<instruction>', 'throw', evaluator, summary, {'image': observation.image},
                    emit, lambda image: base64.b64encode(bytes([int(image[0, 0, 0])])).decode())
                return summary, records, list(rows(root / 'ticks.jsonl')), client.observations, env.evaluation_result
            finally:
                client.release.set()
                # The explicit wall-budget case abandons its HTTP worker. Wait
                # for the test-only response before destroying its capture root.
                for worker in threading.enumerate():
                    if worker.name == 'minecraft-inference': worker.join(1)
                env.close()

    def test_tick_only_budget_has_no_idle_or_pipeline_and_records_partial_last_chunk(self):
        summary, records, ticks, observations, evaluation = self.run_case()
        self.assertEqual(summary['time_mode'], 'pause')
        self.assertEqual(summary['realtime']['ticks'], 6)
        self.assertEqual(summary['realtime']['idle_ticks'], 0)
        self.assertEqual(summary['realtime']['inference_overlap_ticks'], 0)
        self.assertEqual(observations, [0, 4])
        self.assertTrue(summary['session_reusable'])
        self.assertTrue(all(row['source'] == 'model' for row in ticks))
        decisions = [r for r in records if 'execution_status' in r]
        self.assertEqual([r['adapter']['executed_ticks'] for r in decisions], [4, 2])
        self.assertEqual(decisions[-1]['execution_status'], 'partially_executed')
        self.assertTrue(all(r['context_verified'] for r in decisions))
        self.assertTrue(all(r['adapter']['time_mode'] == 'pause' for r in decisions))
        self.assertNotIn('inventory', json.dumps(decisions[0]['training_messages']))
        self.assertEqual(evaluation['termination'], 'truncated')

    def test_explicit_wall_protection_can_stop_inference_without_executing_late_action(self):
        summary, records, ticks, _, _ = self.run_case(wall=.01, blocked=True)
        self.assertEqual(summary['stop_reason'], 'wall_timeout')
        self.assertEqual(ticks, [])
        self.assertFalse(summary['session_reusable'])
        self.assertTrue(any(r.get('event') == 'inference_abandoned' for r in records))

    def test_mode_validation_preserves_old_configs_and_disallows_wall_free_realtime(self):
        self.assertEqual(validate_timing({'task': {'wall_seconds': 5}}), 'realtime')
        self.assertEqual(validate_timing({'time_mode': 'pause', 'task': {'wall_seconds': None}}), 'pause')
        with self.assertRaises(ValueError): validate_timing({'task': {'wall_seconds': None}})
        with self.assertRaises(ValueError): validate_timing({'time_mode': 'typo', 'task': {}})

    def test_mixed_time_modes_rejected_before_evaluation_collection(self):
        from unittest.mock import patch
        from actrethink.evaluation import evaluate_suite
        task = TaskSpec('throw_a_snowball', 'throw', {'stock': 'throw_a_snowball'},
                       6, 5., 10, 'v1', evaluation={'builtin': 'throw_a_snowball'})
        with tempfile.TemporaryDirectory() as root, patch('actrethink.rollouts.collect') as collect:
            with self.assertRaisesRegex(ValueError, 'pause and realtime'):
                evaluate_suite({'suite_revision': 'v1', 'expected_model': 'model',
                                'episodes': [{'time_mode': mode, 'task': asdict(task)}
                                             for mode in ('pause', 'realtime')]}, root)
            collect.assert_not_called()

    def test_fixed_rule_plan_allows_pause_with_explicit_online_guidance(self):
        from actrethink.self_training.planning import validate_plan
        task = TaskSpec('throw_a_snowball', 'throw', {'stock': 'throw_a_snowball'},
                       6, None, 10, 'v1', evaluation={'builtin': 'throw_a_snowball'})
        validate_plan({'method': 'sft', 'collection': [{'group': 'train', 'config': {
            'task': asdict(task), 'time_mode': 'pause', 'seed': 0, 'settle_ticks': 0,
            'coordination_config': str(ROOT / 'configs/r2/failure_v1/event.json')}}],
            'dataset': {'seed': 0, 'quotas': [{'task': task.id, 'source': 'current',
                                             'samples': 1, 'replacement': False}]}}, {'heldout'})


if __name__ == '__main__': unittest.main()
