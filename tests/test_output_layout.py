import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evaluation-main'))


class LayoutTests(unittest.TestCase):
    def test_partial_batch_resume_preserves_attempt_and_runs_remaining_pairs(self):
        from eval.minecraft.run_batch import main
        task = Path(__file__).resolve().parents[1] / 'MCU/MCU_benchmark/task_configs/simple/collect_dirt.yaml'
        calls = []
        def worker(command, root, *args):
            calls.append(root.relative_to(output).as_posix())
            root.mkdir(parents=True)
            (root / 'report.json').write_text(json.dumps({'status': 'completed',
                'task_outcome': {'status': 'unscored', 'reason': 'game_budget'}}))
            return {'returncode': 0, 'watchdog_reason': 'wall_timeout' if len(calls) == 1 else None}
        with tempfile.TemporaryDirectory() as tmp, patch('eval.minecraft.run_batch.run_worker', worker):
            output = Path(tmp) / 'task'
            args = ['--task-config', str(task), '--output-dir', str(output), '--direct-output',
                    '--seeds', '0', '1', '--repeats', '2']
            self.assertEqual(main(args), 1)
            original = (output / 'seed_0/repeat_000/report.json').read_bytes()
            self.assertEqual(main(args + ['--resume']), 0)
            self.assertEqual(len(calls), 4)
            self.assertEqual((output / 'seed_0/repeat_000/report.json').read_bytes(), original)
            rows = [json.loads(x) for x in (output / 'episodes.jsonl').read_text().splitlines()]
            self.assertEqual(len({(r['seed'], r['repeat']) for r in rows}), 4)
            with self.assertRaises(SystemExit): main(args + ['--resume', '--repeats', '3'])

    def test_flat_seed_repeat_batch_and_resume_never_reruns_recorded_episodes(self):
        from eval.minecraft.run_batch import main
        task = Path(__file__).resolve().parents[1] / 'MCU/MCU_benchmark/task_configs/simple/collect_dirt.yaml'
        calls = []
        def worker(command, root, *args):
            calls.append(root.relative_to(output).as_posix())
            self.assertIn('--direct-output', command)
            root.mkdir(parents=True)
            (root / 'report.json').write_text(json.dumps({'status': 'completed',
                'task_outcome': {'status': 'unscored', 'reason': 'game_budget'}}))
            return {'returncode': 0, 'watchdog_reason': None}
        with tempfile.TemporaryDirectory() as tmp, patch('eval.minecraft.run_batch.run_worker', worker):
            output = Path(tmp) / 'task'
            args = ['--task-config', str(task), '--output-dir', str(output), '--direct-output',
                    '--seeds', '0', '1', '--repeats', '2']
            self.assertEqual(main(args), 0)
            self.assertEqual(calls, ['seed_0/repeat_000', 'seed_0/repeat_001',
                                    'seed_1/repeat_000', 'seed_1/repeat_001'])
            self.assertTrue((output / 'report.json').exists())
            self.assertFalse((output / 'batch').exists())
            self.assertEqual(main(args + ['--resume']), 0)
            self.assertEqual(len(calls), 4)
            with self.assertRaises(SystemExit): main(args)

    def test_discovery_reads_legacy_and_flat_videos_without_annotations(self):
        from eval.minecraft.output_layout import episode_videos, batch_reports
        with tempfile.TemporaryDirectory() as tmp:
            task = Path(tmp)
            for rel in ['seed_0/repeat_000/video/episode_1.mp4',
                        'batch/old/seed_1_repeat_000/stamp/video/episode_1.mp4',
                        'seed_0/repeat_000/annotated/execution.mp4']:
                p = task / rel; p.parent.mkdir(parents=True); p.touch()
            (task / 'report.json').write_text('{}')
            (task / 'batch/old/report.json').write_text('{}')
            self.assertEqual(len(episode_videos(task)), 2)
            self.assertEqual(len(batch_reports(task)), 2)


if __name__ == '__main__': unittest.main()
