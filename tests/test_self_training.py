"""Multi-round behavior, actual local service ownership, and data allocation."""
import copy
from contextlib import nullcontext
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'mcu-watcher/adapter/src'))
from actrethink.datasets import mask_action_labels
from actrethink.self_training.data import ExperienceStore, SuccessSelector
from actrethink.self_training.planning import validate_plan
from actrethink.self_training.runner import Journal, reconcile, run
from actrethink.self_training.service import OwnedService
from actrethink.storage import append, digest, read_json, rows, write_json

ACTION = '<|action_start|>0 0 0' + '<|action_sep|>' * 6 + '<|action_end|>'


def episode_config(seed=0):
    return {'task': {'id': 'throw_a_snowball', 'instruction': 'throw',
                    'scenario': {'stock': 'throw_a_snowball'},
                    'evaluation': {'builtin': 'throw_a_snowball'},
                    'game_ticks': 20, 'wall_seconds': 5, 'preparation_ticks': 10,
                    'revision': 'simple-v1'},
            'seed': seed, 'settle_ticks': 0, 'reasoning': True,
            'coordination_config': None,
            'reward': {'revision': 'terminal-v1', 'components': {},
                       'success_reward': 0, 'failure_reward': 0}}


def write_episode(directory, config, *, success=True):
    directory.mkdir(parents=True)
    (directory / 'frame.jpg').write_bytes(b'causal-image')
    write_json(directory / 'config.json', config)
    report = {'status': 'completed', 'session_reusable': True,
              'task_outcome': {'status': 'passed' if success else 'truncated',
                               'evaluation': {'success': success}},
              'realtime': {'ticks': 4, 'control_wall_seconds': .2}}
    write_json(directory / 'report.json', report)
    append(directory / 'execution.jsonl', {'observation_index': 0, 'instruction': 'throw',
           'raw_output': '<|thought_start|>uncertified<|thought_end|>' + ACTION,
           'execution_status': 'executed', 'adapter': {'executed_ticks': 4},
           'context_verified': True, 'training_images': ['frame.jpg'],
           'training_messages': [{'role': 'user', 'content': 'throw <image>'}]})
    return report


class FakeService:
    def __init__(self, runtime, model): self.runtime, self.model = runtime, model
    def __enter__(self):
        if self.runtime.active is not None: raise AssertionError('overlapping services')
        self.runtime.active = self.model
        self.runtime.service_starts += 1
        return self
    def __exit__(self, *args): self.runtime.active = None
    def client_environment(self): return nullcontext()


class FakeRuntime:
    def __init__(self, accepted=True):
        self.active = None
        self.service_starts = 0
        self.collections, self.training = [], []
        self.evaluations = 0
        self.accepted = accepted
    def preflight(self, config): pass
    def service(self, config, model, output): return FakeService(self, model)
    def collect(self, config, output):
        assert self.active == config['expected_model']
        self.collections.append(config)
        return write_episode(output, config)
    def train(self, config, merged_output):
        assert self.active is None
        self.training.append(config)
        merged_output.mkdir(parents=True)
        return {'base_model': config['base_model'], 'adapter': 'adapter',
                'merged_model': str(merged_output.resolve()), 'revision': config['revision'],
                'dataset_digest': digest(list(rows(config['train_file'])))}
    def evaluate(self, config, output, *, on_session_unusable=None):
        assert self.active == config['expected_model']
        self.evaluations += 1
        return {'metrics': {'success_rate': 1 if self.accepted else 0},
                'expected_model': config['expected_model']}


class SelfTrainingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def config(self):
        validation = self.root / 'validation.jsonl'
        append(validation, {'source': {'group': 'heldout'}})
        base = self.root / 'base'
        base.mkdir()
        plan = {'method': 'sft', 'collection': [{'config': episode_config(), 'group': 'train-scene'}],
                'dataset': {'seed': 7, 'quotas': [{'task': 'throw_a_snowball',
                           'source': 'current', 'samples': 1, 'replacement': False}]}}
        return {'revision': 'test-v1', 'initial_model': str(base),
                'training_environment': {'CUDA_VISIBLE_DEVICES': '0'},
                'service': {'argv': [sys.executable, 'server.py'], 'cwd': str(self.root), 'env': {},
                            'health_url': 'http://127.0.0.1:12345/health',
                            'api_url': 'http://127.0.0.1:12345/v1/chat/completions',
                            'startup_seconds': 5, 'poll_seconds': .02, 'request_seconds': 1,
                            'shutdown_seconds': 2, 'health_matches': {}},
                'training': {'validation_file': str(validation), 'rank': 2, 'alpha': 2,
                             'dropout': 0, 'max_tokens': 64,
                             'training_args': {'learning_rate': .001, 'gradient_accumulation_steps': 1,
                                 'save_strategy': 'no', 'eval_strategy': 'no', 'seed': 7,
                                 'per_device_train_batch_size': 1, 'per_device_eval_batch_size': 1,
                                 'num_train_epochs': 1}},
                'evaluation': {'suite_revision': 'heldout-v1',
                               'episodes': [{**episode_config(1), 'group': 'heldout'}]},
                'acceptance': {'success_rate': {'minimum': 1}},
                'rounds': [plan, copy.deepcopy(plan)]}

    def test_two_rounds_transfer_merge_and_resume_without_replay(self):
        config = self.config()
        config['rounds'][1]['dataset']['quotas'].append(
            {'task': 'throw_a_snowball', 'source': 'history', 'samples': 1, 'replacement': False})
        runtime = FakeRuntime()
        root = self.root / 'run'
        result = run(config, root, runtime=runtime)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(len(runtime.training), 2)
        self.assertEqual(runtime.training[1]['base_model'],
                         str((root / 'round_0000/merged_model').resolve()))
        self.assertEqual(len(list(rows(runtime.training[1]['train_file']))), 2)
        self.assertEqual(result['rounds'][0]['collection']['throw_a_snowball']['ticks'], 4)
        self.assertEqual(run(config, root, runtime=runtime), result)
        self.assertEqual(len(runtime.collections), 2)
        self.assertEqual(runtime.evaluations, 2)

    def test_rejected_candidate_does_not_advance(self):
        config = self.config()
        runtime = FakeRuntime(False)
        result = run(config, self.root / 'run', runtime=runtime)
        self.assertEqual(result['status'], 'rejected')
        self.assertEqual(result['current_model'], str(Path(config['initial_model']).resolve()))
        self.assertEqual(len(runtime.collections), 1)

    def test_pause_with_online_s2_preserves_episode_settings_and_costs(self):
        config = self.config()
        expected = []
        for index, plan in enumerate(config['rounds']):
            episode = plan['collection'][0]['config']
            episode.update(time_mode='pause', coordination_config='configs/r2/explicit-guidance.json')
            episode['task'].update(wall_seconds=None, game_ticks=24 + index * 4)
            expected.append(copy.deepcopy(episode))
        evaluation = config['evaluation']['episodes'][0]
        evaluation.update(time_mode='pause', coordination_config='configs/r2/explicit-guidance.json')
        evaluation['task']['wall_seconds'] = None
        before = copy.deepcopy(config)
        runtime = FakeRuntime()
        collect = runtime.collect
        def assisted(cfg, output):
            report = collect(cfg, output)
            report['coordination'] = {'calls': 3}
            write_json(output / 'report.json', report)
            return report
        runtime.collect = assisted
        evaluate = runtime.evaluate
        def check_evaluation(cfg, output, **kwargs):
            self.assertEqual(cfg['episodes'], config['evaluation']['episodes'])
            return evaluate(cfg, output, **kwargs)
        runtime.evaluate = check_evaluation
        result = run(config, self.root / 'run', runtime=runtime)
        self.assertEqual(config, before)
        for actual, original in zip(runtime.collections, expected):
            self.assertEqual({k: v for k, v in actual.items() if k != 'expected_model'}, original)
        self.assertEqual([r['collection_s2_calls'] for r in result['rounds']], [3, 3])
        self.assertTrue(all(r['organization_cost']['teacher_calls'] == 0 for r in result['rounds']))

    def test_success_export_retains_actual_s2_guidance_context(self):
        episode = self.root / 'assisted'
        config = episode_config()
        config['coordination_config'] = 'configs/r2/explicit-guidance.json'
        write_episode(episode, config)
        record = list(rows(episode / 'execution.jsonl'))[0]
        record['training_messages'].insert(0, {'role': 'system', 'content': 'S2指导：瞄准后投掷。'})
        (episode / 'execution.jsonl').unlink()
        append(episode / 'execution.jsonl', record)
        samples, _ = SuccessSelector().select(episode, 'train')
        self.assertEqual(samples[0]['messages'][:-1], record['training_messages'])
        self.assertEqual(samples[0]['loss_mode'], 'action_only')

    def test_unusable_sessions_rotate_owned_services_without_recollecting(self):
        config = self.config()
        config['rounds'] = config['rounds'][:1]
        config['rounds'][0]['collection'].append(
            {'config': episode_config(2), 'group': 'train-scene-2'})
        runtime = FakeRuntime()
        collect = runtime.collect
        def unusable(cfg, output):
            report = collect(cfg, output)
            report['session_reusable'] = False
            write_json(output / 'report.json', report)
            return report
        runtime.collect = unusable
        def evaluate(cfg, output, *, on_session_unusable):
            self.assertEqual(runtime.active, cfg['expected_model'])
            on_session_unusable(True)
            self.assertEqual(runtime.active, cfg['expected_model'])
            on_session_unusable(False)
            self.assertIsNone(runtime.active)
            return {'metrics': {'success_rate': 1}}
        runtime.evaluate = evaluate
        result = run(config, self.root / 'run', runtime=runtime)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(len(runtime.collections), 2)
        self.assertEqual(runtime.service_starts, 4)

    def test_evaluation_rotation_and_per_task_acceptance_metrics(self):
        from unittest.mock import patch
        from actrethink.evaluation import evaluate_suite
        from actrethink.task_specs import load_spec
        from dataclasses import asdict
        episode = episode_config()
        version = digest(asdict(load_spec(episode['task']['evaluation'])))
        reports = [
            {'status': 'completed', 'session_reusable': False,
             'task_outcome': {'status': 'passed', 'evaluation': {'success': True,
               'definition_digest': version, 'completion_time': {'game_ticks': 4, 'wall_seconds': .2}}},
             'realtime': {'control_wall_seconds': .2}},
            {'status': 'completed', 'session_reusable': False,
             'task_outcome': {'status': 'truncated', 'evaluation': {'success': None,
               'definition_digest': version, 'completion_time': None}},
             'realtime': {'control_wall_seconds': 1}}]
        suite = {'episodes': [episode, episode_config(1)], 'expected_model': 'model',
                 'suite_revision': 'v1'}
        rotations = []
        with patch('actrethink.rollouts.collect', side_effect=reports):
            result = evaluate_suite(suite, self.root / 'eval', on_session_unusable=rotations.append)
        self.assertEqual(rotations, [True, False])
        self.assertEqual(result['metrics']['task/throw_a_snowball/simple-v1/success_rate'], 1)
        self.assertEqual(result['metrics']['task/throw_a_snowball/simple-v1/unknown_count'], 1)

    def test_stop_boundary_and_resume(self):
        config = self.config()
        root = self.root / 'run'
        root.mkdir()
        (root / 'STOP').touch()
        runtime = FakeRuntime()
        self.assertEqual(run(config, root, runtime=runtime)['status'], 'stopped')
        self.assertFalse(runtime.collections)
        (root / 'STOP').unlink()
        self.assertEqual(run(config, root, runtime=runtime)['status'], 'completed')

    def test_stop_after_accepted_round_preserves_current_model_on_resume(self):
        config = self.config()
        root = self.root / 'run'
        runtime = FakeRuntime()
        evaluate = runtime.evaluate
        def evaluate_then_stop(cfg, output, **kwargs):
            result = evaluate(cfg, output, **kwargs)
            (root / 'STOP').touch()
            return result
        runtime.evaluate = evaluate_then_stop
        first = run(config, root, runtime=runtime)
        self.assertEqual(first['status'], 'stopped')
        self.assertEqual(len(first['rounds']), 1)
        second = run(config, root, runtime=runtime)
        self.assertEqual(second['current_model'], first['current_model'])
        self.assertEqual(len(second['rounds']), 1)
        self.assertEqual(len(runtime.collections), 1)

    def test_frozen_validation_and_snapshot_images_reject_changes(self):
        config = self.config()
        root = self.root / 'run'
        runtime = FakeRuntime()
        run(config, root, runtime=runtime)
        image = next((root / 'round_0000/dataset/images').iterdir())
        image.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'image content changed'):
            run(config, root, runtime=runtime)
        # Independent validation-file mutation is caught before phase execution.
        append(config['training']['validation_file'], {'source': {'group': 'new-heldout'}})
        with self.assertRaisesRegex(ValueError, 'frozen manifest differs'):
            run(config, root, runtime=runtime)

    def test_heldout_and_rl_rejected_before_collection(self):
        config = self.config()
        runtime = FakeRuntime()
        config['rounds'][0]['collection'][0]['group'] = 'heldout'
        with self.assertRaises(ValueError): run(config, self.root / 'run', runtime=runtime)
        self.assertFalse(runtime.collections)
        config['rounds'][0]['collection'][0]['group'] = 'train'
        config['rounds'][1]['method'] = 'ppo'
        with self.assertRaises(ValueError): run(config, self.root / 'run2', runtime=runtime)

    def test_success_selector_filters_invalid_operations_and_keeps_thought_context(self):
        episode = self.root / 'episode'
        write_episode(episode, episode_config())
        first = list(rows(episode / 'execution.jsonl'))[0]
        for extra in ({'fallback': True}, {'context_verified': False},
                      {'adapter': {'executed_ticks': 3}}, {'error_phase': 'execute'}):
            append(episode / 'execution.jsonl', {**first, **extra})
        samples, decision = SuccessSelector().select(episode, 'train')
        self.assertEqual(decision['rejected'], 4)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]['loss_mode'], 'action_only')
        self.assertIn('uncertified', samples[0]['messages'][-1]['content'])
        report = read_json(episode / 'report.json')
        report['task_outcome']['evaluation']['success'] = None
        write_json(episode / 'report.json', report)
        self.assertEqual(SuccessSelector().select(episode, 'train')[0], [])

    def test_action_mask_ignores_thought_history_and_padding(self):
        ids = [8, 10, 20, 21, 11, 7, 10, 30, 11, 0]
        labels = [-100] * 5 + ids[5:9] + [-100]
        self.assertEqual(mask_action_labels(labels, ids, 10, 11),
                         [-100] * 6 + [10, 30, 11, -100])
        with self.assertRaises(ValueError): mask_action_labels(ids, ids, 10, 11)

    def test_store_deduplicates_and_materializes_deterministic_quotas(self):
        store = ExperienceStore(self.root / 'store')
        for index, task in enumerate(('a', 'b')):
            directory = self.root / f'episode{index}'
            config = episode_config()
            config['task']['id'] = task
            write_episode(directory, config)
            first = store.add(directory, task, 0, 'train', SuccessSelector())
            self.assertEqual(store.add(directory, task, 0, 'train', SuccessSelector()), first)
        self.assertEqual(len(store.entries()), 2)
        plan = {'seed': 1, 'quotas': [
            {'task': 'a', 'source': 'history', 'samples': 3, 'replacement': True},
            {'task': 'b', 'source': 'history', 'samples': 1, 'replacement': False}]}
        a = store.materialize(plan, 1, self.root / 'data1', {'heldout'})
        b = store.materialize(plan, 1, self.root / 'data2', {'heldout'})
        self.assertEqual(a['draws'], b['draws'])
        self.assertEqual(a['dataset_digest'], b['dataset_digest'])
        self.assertEqual(a['samples'], 4)
        self.assertTrue(all((self.root / 'data1' / s['images'][0]).is_file()
                            for s in rows(a['file'])))
        plan['quotas'][0]['replacement'] = False
        with self.assertRaises(ValueError): store.materialize(plan, 1, self.root / 'short', set())
        self.assertTrue((self.root / 'short/shortages.json').is_file())

    def test_store_tamper_and_group_leak_detected(self):
        store = ExperienceStore(self.root / 'store')
        directory = self.root / 'episode'
        write_episode(directory, episode_config())
        entry = store.add(directory, 'throw_a_snowball', 0, 'heldout', SuccessSelector())
        with self.assertRaises(ValueError):
            store.materialize({'seed': 0, 'quotas': []}, 0, self.root / 'data', {'heldout'})
        append(store.root / entry['id'] / 'samples.jsonl', {'tamper': True})
        with self.assertRaises(ValueError): store.entries()

    def test_initial_success_without_actions_is_retained_without_sft_samples(self):
        directory = self.root / 'episode'
        write_episode(directory, episode_config())
        (directory / 'execution.jsonl').unlink()
        store = ExperienceStore(self.root / 'store')
        entry = store.add(directory, 'throw_a_snowball', 0, 'train', SuccessSelector())
        self.assertEqual(entry['samples'], 0)
        self.assertEqual(entry['selection']['reason'], 'no_executed_actions')

    def test_journal_failed_work_requires_verified_reconciliation(self):
        root = self.root / 'run'
        journal = Journal(root / 'journal')
        def fail(): raise RuntimeError('interrupted side effect')
        with self.assertRaises(RuntimeError): journal.step('phase', {'x': 1}, fail)
        with self.assertRaises(RuntimeError): journal.step('phase', {'x': 1}, lambda: 2)
        artifact = self.root / 'artifact'
        artifact.write_bytes(b'evidence')
        import hashlib
        reconcile(root, 'phase', {'value': 2}, {str(artifact): hashlib.sha256(b'evidence').hexdigest()})
        self.assertEqual(journal.step('phase', {'x': 1}, fail), {'value': 2})
        with self.assertRaises(ValueError): journal.step('phase', {'x': 3}, fail)

    def test_owned_service_actual_start_identity_close_and_port_conflict(self):
        config = self.config()['service']
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
        script = self.root / 'server.py'
        script.write_text('''import sys,json
from http.server import BaseHTTPRequestHandler,HTTPServer
class Handler(BaseHTTPRequestHandler):
 def do_GET(self):
  self.send_response(200); self.end_headers()
  self.wfile.write(json.dumps({'model_path':sys.argv[2],'training_context_export':True}).encode())
HTTPServer(('127.0.0.1',int(sys.argv[1])),Handler).serve_forever()
''', encoding='utf-8')
        config.update(argv=[sys.executable, str(script), str(port), '{model}'],
                      health_url=f'http://127.0.0.1:{port}/health',
                      api_url=f'http://127.0.0.1:{port}/v1/chat/completions')
        model = self.root / 'base'
        with OwnedService(config, model, self.root / 'service') as service:
            with service.client_environment():
                self.assertEqual(os.environ['MODEL_API_URL'], config['api_url'])
            with self.assertRaises(RuntimeError):
                with OwnedService(config, model, self.root / 'conflict'): pass
        self.assertIsNotNone(service.process.poll())
        self.assertTrue((self.root / 'service/closed.json').is_file())
        config['argv'][-1] = str(self.root / 'wrong-model')
        with self.assertRaisesRegex(RuntimeError, 'identity mismatch'):
            with OwnedService(config, model, self.root / 'wrong'): pass
        self.assertTrue((self.root / 'wrong/closed.json').is_file())


if __name__ == '__main__': unittest.main()
