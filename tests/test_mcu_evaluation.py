import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evaluation-main'))


class Tests(unittest.TestCase):
    def test_scores_require_all_six_dimensions_and_range(self):
        from eval.minecraft.mcu_evaluation import parse_scores, DIMENSIONS
        answer = 'Overall Scores:\n' + '\n'.join(f'- {name}: 7' for name in DIMENSIONS)
        self.assertEqual(set(parse_scores(answer).values()), {7})
        with self.assertRaises(ValueError):
            parse_scores(answer.replace('- Task Progress: 7', '- Task Progress: 11'))
        with self.assertRaises(ValueError):
            parse_scores('- Task Progress: 7')
        with self.assertRaises(ValueError):
            parse_scores(answer.replace('Overall Scores:\n', ''))

    def test_upstream_frame_indices(self):
        from eval.minecraft.mcu_evaluation import selected_indices
        self.assertEqual(selected_indices(1500), list(range(0, 1500, 25)))
        self.assertEqual(selected_indices(1501), list(range(0, 1501, 70)))

    def test_budget_never_treats_kill_as_success(self):
        from eval.minecraft.mcu_evaluation import EpisodeBudget
        budget = EpisodeBudget(1., 10.)
        budget.begin({'kill_entity': {'zombie': 0}}, now=100.)
        budget.update({'kill_entity': {'zombie': 1}}, 4, now=101.)
        self.assertEqual(budget.result['status'], 'running')
        result = budget.update({}, 16, now=102.)
        self.assertEqual(result['status'], 'unscored')
        self.assertEqual(result['reason'], 'game_budget')

    def test_rollout_mcu_mode_ignores_native_success(self):
        from eval.minecraft.run_eval import run_episode
        from test_scored_episode import ScoredEnv
        from test_minecraft_eval import Client, ACTION
        from test_fixed_task import RULES
        events = []
        args = SimpleNamespace(max_steps=2, reasoning=True, evaluation_mode='mcu',
                               game_timeout=1., wall_timeout=10.)
        with tempfile.TemporaryDirectory() as tmp:
            result = run_episode(ScoredEnv(events), Client(events, [ACTION] * 2), args,
                                 Path(tmp), '<instruction>', {'text': 'kill', 'evaluation': RULES})
            self.assertEqual(result['steps'], 2)
            self.assertEqual(result['task_outcome']['status'], 'unscored')
            rows = [json.loads(line) for line in (Path(tmp) / 'execution.jsonl').read_text().splitlines()]
            self.assertTrue(all('evaluation' not in row for row in rows))

    def make_video(self, path, count=51):
        import cv2
        import numpy as np
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 20, (64, 64))
        self.assertTrue(writer.isOpened())
        for index in range(count):
            writer.write(np.full((64, 64, 3), index, dtype=np.uint8))
        writer.release()

    def test_real_video_sampling_and_pending_rating_without_api(self):
        from eval.minecraft.mcu_evaluation import sample_video, evaluate_video
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / 'episode/video/episode_1.mp4'
            self.make_video(video)
            frames, meta = sample_video(video)
            self.assertEqual(len(frames), 3)
            self.assertEqual(meta['selected_indices'], [0, 25, 50])
            prompt, criteria = root / 'prompt.txt', root / 'criteria.txt'
            prompt.write_text('official prompt')
            criteria.write_text('official rubric')
            result = evaluate_video(video, 'collect_dirt', criteria, prompt, prepare_only=True)
            self.assertEqual(result['status'], 'pending_judge')
            self.assertIsNone(result['scores'])

    def test_judge_error_is_not_zero_score_and_repeated_episodes_do_not_overwrite(self):
        from eval.minecraft.mcu_evaluation import evaluate_video, DIMENSIONS, aggregate_ratings
        answer = 'Overall Scores:\n' + '\n'.join(f'- {name}: 8' for name in DIMENSIONS)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prompt, criteria = root / 'prompt.txt', root / 'criteria.txt'
            prompt.write_text('official prompt')
            criteria.write_text('official rubric')
            rows = []
            for index in range(2):
                video = root / f'episode_{index}/video/episode_1.mp4'
                self.make_video(video, 2)
                raw = {'choices': [{'finish_reason': 'stop', 'message': {'content': answer if index == 0 else 'invalid'}}]}
                with patch('eval.minecraft.mcu_evaluation.request_rating', return_value=raw):
                    rows.append(evaluate_video(video, 'collect_dirt', criteria, prompt,
                                               config={'model': 'local-vlm'}))
            self.assertEqual(rows[0]['status'], 'rated')
            self.assertEqual(rows[1]['status'], 'error')
            self.assertIsNone(rows[1]['scores'])
            summary = aggregate_ratings(rows)
            self.assertEqual(summary['rated'], 1)
            self.assertEqual(summary['errors'], 1)
            self.assertEqual(summary['episode_means']['Task Progress'], 8)
            self.assertEqual(len(list(root.glob('episode_*/mcu_rating/episode_1/response.json'))), 2)
            with patch('eval.minecraft.mcu_evaluation.request_rating', side_effect=AssertionError('must reuse rated result')):
                cached = evaluate_video(root / 'episode_0/video/episode_1.mp4', 'collect_dirt', criteria, prompt)
            self.assertEqual(cached['scores']['Task Progress'], 8)

    def test_truncated_response_and_interruption_preserve_pending_artifacts(self):
        from eval.minecraft.mcu_evaluation import evaluate_video, DIMENSIONS
        answer = 'Overall Scores:\n' + '\n'.join(f'- {name}: 8' for name in DIMENSIONS)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / 'episode/video/episode_1.mp4'
            self.make_video(video, 2)
            prompt, criteria = root / 'prompt.txt', root / 'criteria.txt'
            prompt.write_text('prompt')
            criteria.write_text('rubric')
            with patch('eval.minecraft.mcu_evaluation.request_rating', return_value={
                    'choices': [{'finish_reason': 'length', 'message': {'content': answer}}]}):
                result = evaluate_video(video, 'task', criteria, prompt, config={'model': 'local'})
            self.assertEqual(result['status'], 'error')
            self.assertIsNone(result['scores'])
            with patch('eval.minecraft.mcu_evaluation.request_rating', side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    evaluate_video(video, 'task', criteria, prompt, config={'model': 'local'})
            saved = json.loads((root / 'episode/mcu_rating/episode_1/rating.json').read_text())
            self.assertEqual(saved['status'], 'interrupted')
            self.assertEqual(saved['judge']['model'], 'local')


if __name__ == '__main__':
    unittest.main()
