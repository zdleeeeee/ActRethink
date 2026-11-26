"""CPU integration checks for the realtime pipeline (no game or model required)."""
import base64
import importlib.util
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evaluation-main'))
from env.minecraft.minecraft_env import MinecraftEnvAdapter
from eval.minecraft.run_eval import run_episode, parse_args
from minecraft_fixtures import FakeSim

ACTION = '<|action_start|>4 0 1' + '<|action_sep|>W LB' * 6 + '<|action_end|>'


class Client:
    def __init__(self, delays=(.01, .01), replies=None, blocked=None):
        self.delays = delays
        self.replies = replies
        self.blocked = blocked
        self.calls = []
        self.active = self.max_active = 0
        self.finished = threading.Event()

    def reset(self):
        pass

    def complete(self, messages):
        index = len(self.calls)
        self.calls.append((time.monotonic(), messages))
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self.blocked:
                self.blocked.wait(3)
            else:
                time.sleep(self.delays[min(index, len(self.delays) - 1)])
            reply = self.replies[index] if self.replies else ACTION
            if isinstance(reply, Exception):
                raise reply
            return reply
        finally:
            self.active -= 1
            self.finished.set()


class Tests(unittest.TestCase):
    def run_case(self, client, *, max_steps=2, game=2., wall=3., slow_tick=0., idle_hold_ticks=0):
        sim = FakeSim()
        original = sim.step

        def step(action):
            if slow_tick:
                time.sleep(slow_tick)
            obs, reward, term, trunc, info = original(action)
            obs['image'].fill(len(sim.actions) % 256)
            return obs, reward, term, trunc, info

        sim.step = step
        env = MinecraftEnvAdapter(simulator=sim, settle_ticks=0, action_mapping='v2')
        args = SimpleNamespace(time_mode='realtime', max_steps=max_steps, reasoning=True,
                               evaluation_mode='mcu', game_timeout=game, wall_timeout=wall, idle_hold_ticks=idle_hold_ticks)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            try:
                with patch('eval.minecraft.run_eval.encode_rgb_frame',
                           side_effect=lambda image: base64.b64encode(bytes([int(image[0, 0, 0])])).decode()):
                    report = run_episode(env, client, args, root, '<instruction>', {'text': 'original'})
                records = [json.loads(line) for line in (root / 'execution.jsonl').read_text().splitlines()]
                ticks = [json.loads(line) for line in (root / 'ticks.jsonl').read_text().splitlines()]
                return report, records, ticks, sim
            finally:
                if client.blocked:
                    client.blocked.set()
                    client.finished.wait(2)

    def test_bounded_hold_preserves_attack_but_never_camera_or_wheel(self):
        for delay in (.21, .36):
            report, records, ticks, sim = self.run_case(
                Client(delays=(.01, delay)), idle_hold_ticks=1)
            held = [t for t in ticks if t['source'] == 'hold']
            self.assertEqual(len(held), 1)
            self.assertEqual(held[0]['action']['attack'], 1)
            self.assertEqual(held[0]['action']['forward'], 1)
            self.assertEqual(held[0]['action']['camera'], [0., 0.])
            # Wheel chooses slot 9 once; the held tick preserves that slot.
            self.assertEqual(held[0]['action']['hotbar.9'], 1)
            self.assertEqual(report['realtime']['held_ticks'], 1)
            if delay == .36:
                after = [t for t in ticks if t['source'] == 'idle' and t['tick'] > held[0]['tick']]
                self.assertTrue(after)
                self.assertTrue(all(t['action']['attack'] == 0 for t in after))

    def test_fast_equal_and_slow_inference_overlap_without_request_backlog(self):
        for delay in (.01, .2, .35):
            with self.subTest(delay=delay):
                client = Client(delays=(.01, delay))
                report, records, ticks, sim = self.run_case(client)
                decisions = [r for r in records if r.get('execution_start_tick')]
                self.assertEqual(len(decisions), 2)
                a, b = decisions
                self.assertLess(client.calls[1][0], a['execution_end_monotonic'])
                self.assertGreater(b['execution_start_tick'], a['execution_end_tick'])
                self.assertEqual([r['adapter']['executed_ticks'] for r in decisions], [4, 4])
                self.assertEqual(client.max_active, 1)
                self.assertEqual(len(client.calls), 2)
                # Request B uses the current environment snapshot, not obs_0.
                self.assertGreater(b['observation_tick'], a['observation_tick'])
                payload = client.calls[1][1][1]['content'][0]['image_url'].split(',')[1]
                self.assertEqual(base64.b64decode(payload)[0], b['observation_tick'] + 1)
                idle_between = [t for t in ticks if a['execution_end_tick'] < t['tick'] < b['execution_start_tick']]
                if delay == .35:
                    self.assertTrue(idle_between)
                if delay == .01:
                    self.assertFalse(idle_between)
                for tick in ticks:
                    if tick['source'] == 'idle':
                        self.assertEqual(tick['action']['forward'], 0)
                        self.assertEqual(tick['action']['attack'], 0)
                        self.assertEqual(tick['action']['camera'], [0., 0.])
                self.assertEqual(report['realtime']['model_ticks'], 8)
                self.assertEqual(report['valid_actions'], 2)
                self.assertEqual(report['fallback_actions'], 0)
                self.assertTrue(report['session_reusable'])
                self.assertTrue(sim.closed)

    def test_budget_ends_while_request_blocked_and_never_executes_late_reply(self):
        client = Client(blocked=threading.Event())
        report, records, ticks, sim = self.run_case(client, max_steps=0, game=.2)
        self.assertEqual(report['stop_reason'], 'game_budget')
        self.assertEqual(report['realtime']['ticks'], 4)
        self.assertEqual(report['valid_actions'], 0)
        self.assertFalse(report['session_reusable'])
        self.assertTrue(all(t['source'] == 'idle' for t in ticks))
        self.assertTrue(any(r.get('event') == 'inference_abandoned' for r in records))
        self.assertEqual(len(sim.actions), 5)  # reset slot tick + four control ticks

    def test_wall_budget_also_interrupts_http_wait(self):
        report, _, ticks, _ = self.run_case(Client(blocked=threading.Event()),
                                           max_steps=0, game=2., wall=.12)
        self.assertEqual(report['stop_reason'], 'wall_timeout')
        self.assertLessEqual(len(ticks), 3)
        self.assertFalse(report['session_reusable'])

    def test_partial_final_chunk_is_logged_with_actual_ticks(self):
        report, records, ticks, _ = self.run_case(Client(), max_steps=0, game=.2)
        a = next(r for r in records if r.get('execution_start_tick'))
        self.assertEqual(a['adapter']['executed_ticks'], 3)
        self.assertEqual(a['execution_end_tick'], 4)
        self.assertEqual(report['task_outcome']['game_ticks'], len(ticks))

    def test_three_invalid_outputs_stop_without_extra_request(self):
        client = Client(replies=['bad'] * 3)
        report, records, _, _ = self.run_case(client, max_steps=0)
        self.assertEqual(report['stop_reason'], 'consecutive_invalid_outputs')
        self.assertEqual(report['status'], 'failed')
        self.assertEqual(report['fallback_actions'], 3)
        self.assertEqual(len(client.calls), 3)

    def test_http_failure_is_not_converted_into_repeated_empty_actions(self):
        with self.assertRaisesRegex(RuntimeError, 'model request failed'):
            self.run_case(Client(replies=[RuntimeError('disconnected')]))

    def test_thought_strategy_is_preserved_in_next_pipelined_request(self):
        thought = '<|thought_start|>new strategy<|thought_end|>'
        client = Client(replies=[thought + ACTION, ACTION])
        report, _, _, _ = self.run_case(client)
        self.assertEqual(client.calls[1][1][0]['content'], 'new strategy')
        self.assertEqual(report['original_instruction'], 'original')

    def test_single_tick_path_matches_synchronous_mapping_and_hotbar(self):
        chunk = [((1., -1., 1. if i == 0 else 0.), ['3', 'LMB'] if i == 1 else ['w']) for i in range(6)]
        envs = [MinecraftEnvAdapter(simulator=FakeSim(), settle_ticks=0) for _ in range(2)]
        for env in envs:
            env.reset()
            env.sim.actions.clear()
        envs[0].step(chunk)
        prepared = envs[1].prepare_actions(chunk)
        self.assertEqual(envs[1].hotbar_slot, 1)  # preparation is side-effect-free
        for tick in prepared:
            envs[1].step_tick(tick)
        for a, b in zip(envs[0].sim.actions, envs[1].sim.actions):
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])
        self.assertEqual(envs[0].hotbar_slot, envs[1].hotbar_slot)

    def test_slow_environment_reports_throughput_without_catchup(self):
        report, _, _, _ = self.run_case(Client(), max_steps=1, slow_tick=.065)
        self.assertLess(report['realtime']['ticks_per_second'], 19)
        self.assertGreater(report['realtime']['tick_overruns'], 0)

    def test_cli_defaults_to_realtime_and_retains_explicit_synchronous(self):
        task = Path(__file__).resolve().parents[1] / 'tasks/minecraft/combat_zombie_fixed.yaml'
        self.assertEqual(parse_args(['--task-config', str(task)]).time_mode, 'realtime')
        self.assertEqual(parse_args(['--task-config', str(task), '--time-mode', 'synchronous']).time_mode, 'synchronous')

    @unittest.skipUnless(importlib.util.find_spec('yaml'), 'PyYAML required for batch CLI integration')
    def test_batch_freezes_and_forwards_mode_and_rejects_cross_mode_resume(self):
        from eval.minecraft.run_batch import main
        task = Path(__file__).resolve().parents[1] / 'tasks/minecraft/combat_zombie_fixed.yaml'

        def worker(command, root, *unused):
            self.assertEqual(command[command.index('--time-mode') + 1], 'synchronous')
            root.mkdir(parents=True)
            (root / 'report.json').write_text(json.dumps({
                'status': 'completed', 'task_outcome': {'status': 'unscored', 'reason': 'game_budget'}}))
            return {'watchdog_reason': None, 'returncode': 0}

        with tempfile.TemporaryDirectory() as directory, patch('eval.minecraft.run_batch.run_worker', worker):
            args = ['--task-config', str(task), '--output-dir', directory, '--direct-output',
                    '--repeats', '1', '--time-mode', 'synchronous']
            self.assertEqual(main(args), 0)
            config = Path(directory) / 'batch_config.json'
            previous = json.loads(config.read_text())
            self.assertEqual(previous.pop('time_mode'), 'synchronous')
            config.write_text(json.dumps(previous))  # old batch without explicit mode
            self.assertEqual(main(args + ['--resume']), 0)
            with self.assertRaises(SystemExit):
                main(args[:-2] + ['--time-mode', 'realtime', '--resume'])

    @unittest.skipUnless(importlib.util.find_spec('yaml'), 'PyYAML required for batch CLI integration')
    def test_batch_aborts_before_resetting_busy_model_for_next_seed(self):
        from eval.minecraft.run_batch import main
        task = Path(__file__).resolve().parents[1] / 'tasks/minecraft/combat_zombie_fixed.yaml'
        calls = []

        def worker(command, root, *unused):
            calls.append(command)
            self.assertEqual(command[command.index('--time-mode') + 1], 'realtime')
            root.mkdir(parents=True)
            (root / 'report.json').write_text(json.dumps({
                'status': 'completed', 'session_reusable': False,
                'task_outcome': {'status': 'unscored', 'reason': 'game_budget'}}))
            return {'watchdog_reason': None, 'returncode': 0}

        with tempfile.TemporaryDirectory() as directory, patch('eval.minecraft.run_batch.run_worker', worker):
            self.assertEqual(main(['--task-config', str(task), '--output-dir', directory,
                                   '--direct-output', '--repeats', '1', '--seeds', '0', '1']), 1)
            self.assertEqual(len(calls), 1)
            self.assertTrue(json.loads((Path(directory) / 'report.json').read_text())['aborted'])
