"""Launcher validation must happen before contacting a model or creating results."""
import json
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class Tests(unittest.TestCase):
    def run_launcher(self, *args):
        return subprocess.run([sys.executable, str(ROOT / 'scripts/run_b0.py'), *args],
                              cwd='/tmp', capture_output=True, text=True)

    def test_dry_run_plans_repeats_without_creating_output_or_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'results'
            result = self.run_launcher('--dry-run', '--output-dir', str(out),
                                       '--seeds', '0', '2', '--repeats', '3')
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = json.loads(result.stdout)
            self.assertEqual(plan['planned_episodes'], 6)
            self.assertEqual(plan['tasks'][0]['task_id'], 'combat_zombies')
            self.assertEqual(plan['evaluation_mode'], 'mcu_video')
            self.assertIn('--reasoning', plan['tasks'][0]['command'])
            command=plan['tasks'][0]['command']
            self.assertEqual(command[command.index('--video-timeout')+1],'300.0')
            self.assertFalse(out.exists())

    def test_default_is_v2_without_mapping_cli(self):
        result = self.run_launcher('--dry-run')
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan['action_mapping'], 'v2')
        command = plan['tasks'][0]['command']
        self.assertNotIn('--action-mapping', command)

    def test_missing_rubric_rejected_before_output_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'results'
            result = self.run_launcher('--dry-run', '--output-dir', str(out),
                                       '--task-config', 'tasks/minecraft/platform_observe.yaml')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('rubric', result.stderr)
            self.assertFalse(out.exists())

    def test_duplicate_seeds_rejected(self):
        result = self.run_launcher('--dry-run', '--seeds', '0', '0')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('unique', result.stderr)

    def test_resume_uses_same_root_and_preserves_original_snapshots(self):
        spec = importlib.util.spec_from_file_location('b0_resume', ROOT / 'scripts/run_b0.py')
        launcher = importlib.util.module_from_spec(spec); spec.loader.exec_module(launcher)
        health = {'status': 'ok', 'backend': 'transformers_bf16_sdpa',
                  'force_thinking_steps': 135, 'reasoning_history_rounds': 15,
                  'max_context_images': 135, 'context_scheme': 'reasoning_reprefill',
                  'model_path': '/public1/zed/Qwen3.5-9B-General-Game-Stage3'}
        commands = []
        def boundary(command, log_path, env):
            if 'run_batch.py' in command[1]:
                commands.append(command)
                task = Path(command[command.index('--output-dir')+1])
                (task/'report.json').write_text(json.dumps({'aborted': False, 'counts': {'unscored': 4}}))
            return 0
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/'one_run'
            args=['--run-dir',str(run),'--collect-only','--no-annotated','--seeds','0','1','--repeats','2']
            with patch.object(launcher,'urlopen',side_effect=lambda *a,**k:io.BytesIO(json.dumps(health).encode())), \
                 patch.object(launcher,'logged_run',side_effect=boundary):
                self.assertEqual(launcher.main(args),0)
                original=(run/'launcher.py').read_bytes()
                self.assertEqual(launcher.main(args+['--resume']),0)
                self.assertEqual((run/'launcher.py').read_bytes(),original)
                self.assertEqual(list(Path(tmp).iterdir()),[run])
                self.assertIn('--resume',commands[-1])
                self.assertIn('--direct-output',commands[-1])
                self.assertEqual(Path(commands[-1][commands[-1].index('--output-dir')+1]),run/'000_combat_zombies')
                self.assertEqual(len(list((run/'resumes').iterdir())),1)
                with self.assertRaises(SystemExit):launcher.main(args)
                with self.assertRaises(SystemExit):launcher.main(args+['--resume','--repeats','3'])

    def test_shell_dry_run_needs_no_display(self):
        result = subprocess.run(['bash', str(ROOT / 'scripts/run_b0.sh'), '--dry-run'],
                                cwd='/tmp', capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['planned_episodes'], 3)

    def test_batch_abort_stops_following_tasks_and_preserves_report(self):
        spec = importlib.util.spec_from_file_location('b0_launcher', ROOT / 'scripts/run_b0.py')
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)
        health = {'status': 'ok', 'backend': 'transformers_bf16_sdpa',
                  'force_thinking_steps': 135, 'reasoning_history_rounds': 15,
                  'max_context_images': 135, 'context_scheme': 'reasoning_reprefill',
                  'model_path': '/public1/zed/Qwen3.5-9B-General-Game-Stage3'}

        def failed_batch(command, log_path, env):
            batch = Path(command[command.index('--output-dir') + 1])
            batch.mkdir(parents=True, exist_ok=True)
            (batch / 'report.json').write_text(json.dumps({
                'aborted': True, 'counts': {'timeout': 1}, 'scored_episodes': 1}))
            return 1

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(launcher, 'urlopen', return_value=io.BytesIO(json.dumps(health).encode())), \
                 patch.object(launcher, 'logged_run', side_effect=failed_batch):
                code = launcher.main(['--output-dir', tmp, '--no-annotated', '--collect-only',
                    '--tasks', 'combat_zombies', 'collect_dirt'])
            root = next(Path(tmp).iterdir())
            summary = json.loads((root / 'summary.json').read_text())
            self.assertEqual(code, 1)
            self.assertEqual(summary['status'], 'aborted')
            self.assertEqual(len(summary['tasks']), 1)
            self.assertEqual(summary['tasks'][0]['batch_report']['counts'], {'timeout': 1})
            self.assertFalse((root / '001_collect_dirt/batch').exists())
            self.assertEqual((root / '000_combat_zombies/task.yaml').read_bytes(),
                             (ROOT / 'MCU/MCU_benchmark/task_configs/simple/combat_zombies.yaml').read_bytes())

    def test_interrupt_waits_for_child_cleanup(self):
        spec = importlib.util.spec_from_file_location('b0_interrupt', ROOT / 'scripts/run_b0.py')
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / 'cleaned'
            code = ("import signal,time,pathlib,sys\n"
                    "def cleanup(*args):\n"
                    " time.sleep(.5)\n"
                    f" pathlib.Path({str(marker)!r}).touch()\n"
                    " sys.exit(0)\n"
                    "signal.signal(signal.SIGINT,cleanup)\n"
                    "print('ready',flush=True)\n"
                    "time.sleep(10)\n")
            with patch('builtins.print', side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    launcher.logged_run([sys.executable, '-c', code],
                                        Path(tmp) / 'console.log', dict(os.environ))
            self.assertTrue(marker.exists(), 'launcher returned before child cleanup')

    def test_collect_only_runs_real_video_evaluation_preparation(self):
        import cv2
        import numpy as np
        spec = importlib.util.spec_from_file_location('b0_collect', ROOT / 'scripts/run_b0.py')
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)
        health = {'status': 'ok', 'backend': 'transformers_bf16_sdpa',
                  'force_thinking_steps': 135, 'reasoning_history_rounds': 15,
                  'max_context_images': 135, 'context_scheme': 'reasoning_reprefill',
                  'model_path': '/public1/zed/Qwen3.5-9B-General-Game-Stage3'}
        run_real = launcher.logged_run

        def rollout_boundary(command, log_path, env):
            if 'run_batch.py' not in command[1]:
                return run_real(command, log_path, env)
            batch = Path(command[command.index('--output-dir') + 1])
            episode = batch / 'seed_0/repeat_000'
            (episode / 'video').mkdir(parents=True)
            writer = cv2.VideoWriter(str(episode / 'video/episode_1.mp4'),
                                     cv2.VideoWriter_fourcc(*'mp4v'), 20, (64, 64))
            writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
            writer.release()
            (episode / 'report.json').write_text(json.dumps({'status': 'completed', 'stop_reason': 'game_budget'}))
            (batch / 'report.json').write_text(json.dumps({'aborted': False, 'counts': {'unscored': 1}}))
            return 0

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(launcher, 'urlopen', return_value=io.BytesIO(json.dumps(health).encode())), \
                 patch.object(launcher, 'logged_run', side_effect=rollout_boundary):
                code = launcher.main(['--output-dir', tmp, '--no-annotated', '--collect-only', '--seeds', '0'])
            self.assertEqual(code, 0)
            root = next(Path(tmp).iterdir())
            summary = json.loads((root / 'summary.json').read_text())
            rating = json.loads((root / 'mcu_evaluation.json').read_text())
            self.assertEqual(summary['status'], 'collected_pending_judge')
            self.assertEqual(rating['pending'], 1)
            self.assertEqual(rating['missing_episode_videos'], 0)
            self.assertIsNone(rating['episode_means'])


if __name__ == '__main__':
    unittest.main()
