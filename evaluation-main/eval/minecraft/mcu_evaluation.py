"""MCU video rating protocol, with configurable VLM transport and durable results.

Adapted from MCU/MCU_benchmark/auto_eval/{individual,batch}_video_rating.py.
This module deliberately does not infer binary task success from VLM scores.
"""
import argparse
import base64
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'evaluation-main'))
AUTO_EVAL = ROOT / 'MCU/MCU_benchmark/auto_eval'
DIMENSIONS = ('Task Progress', 'Action Control', 'Error Recognition and Correction',
              'Creative Attempts', 'Task Completion Efficiency', 'Material Selection and Usage')


class EpisodeBudget:
    """Only bound rollout duration; task quality is judged afterwards from video."""
    def __init__(self, game_seconds=60., wall_seconds=600.):
        self.game_limit, self.wall_limit = float(game_seconds), float(wall_seconds)
        if not all(math.isfinite(x) and x > 0 for x in (self.game_limit, self.wall_limit)):
            raise ValueError('budgets must be finite and positive')
        if not math.isclose(self.game_limit * 5, round(self.game_limit * 5), abs_tol=1e-8):
            raise ValueError('game_seconds must be a multiple of 0.2')
        self.started = None
        self.ended = None
        self.ticks = 0
        self.result = {'status': 'running', 'reason': None}
        self.initial_check = {'passed': True, 'scope': 'environment reset only; no native task scoring'}

    def begin(self, info, now=None):
        self.started = time.monotonic() if now is None else now
        return self.initial_check

    def state(self, now=None):
        end = self.ended if self.ended is not None else (time.monotonic() if now is None else now)
        return {**self.result, 'evaluation_mode': 'mcu_video', 'game_ticks': self.ticks,
                'game_seconds': self.ticks / 20.,
                'wall_seconds': end - self.started if self.started is not None else 0.}

    def finish(self, reason, status='unscored', now=None):
        self.result = {'status': status, 'reason': reason}
        self.ended = time.monotonic() if now is None else now
        return self.state(now)

    def check_wall(self, now=None):
        if self.result['status'] == 'running' and self.state(now)['wall_seconds'] >= self.wall_limit:
            return self.finish('wall_timeout', now=now)
        return self.state(now)

    def update(self, info, ticks, *, terminated=False, truncated=False, now=None):
        self.ticks += ticks
        if terminated or truncated:
            return self.finish('environment_terminated' if terminated else 'environment_truncated', now=now)
        if self.ticks / 20. >= self.game_limit:
            return self.finish('game_budget', now=now)
        return self.check_wall(now)


def selected_indices(frame_count):
    stride = 70 if len(range(0, frame_count, 25)) > 60 else 25
    return list(range(0, frame_count, stride))


def sample_video(path):
    """Decode the whole video, matching upstream's 25/70 frame-stride rule."""
    import cv2
    video = cv2.VideoCapture(str(path))
    candidates = {25: [], 70: []}
    count = 0
    fps = video.get(cv2.CAP_PROP_FPS)
    if not video.isOpened():
        raise ValueError(f'cannot open video: {path}')
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            strides = [stride for stride in candidates if count % stride == 0]
            if strides:
                ok, encoded = cv2.imencode('.jpg', frame)
                if not ok:
                    raise ValueError(f'JPEG encoding failed: frame {count}')
                value = base64.b64encode(encoded).decode('ascii')
                for stride in strides:
                    candidates[stride].append(value)
            count += 1
    finally:
        video.release()
    if not count:
        raise ValueError(f'empty or undecodable video: {path}')
    indices = selected_indices(count)
    return candidates[70 if len(candidates[25]) > 60 else 25], {
        'decoded_frames': count, 'fps': fps, 'selected_indices': indices,
        'sampling': 'MCU stride 25; stride 70 if first selection exceeds 60 frames',
        'note': 'original simulator video; may include initialization; no thought/action overlay'}


def parse_scores(answer):
    # Only use the final summary, never numbers in the evidence paragraphs.
    if 'Overall Scores:' not in answer:
        raise ValueError('missing Overall Scores section')
    summary = answer.rsplit('Overall Scores:', 1)[-1]
    scores = {}
    for name in DIMENSIONS:
        matches = re.findall(r'^- ' + re.escape(name) + r':\s*(\d+)\s*$', summary, re.MULTILINE)
        if len(matches) != 1 or not 0 <= int(matches[0]) <= 10:
            raise ValueError(f'missing, duplicate or invalid 0-10 score: {name}')
        scores[name] = int(matches[0])
    return scores


def build_messages(task_name, frames, prompt, criteria):
    # Preserve upstream roles, text and image-only evidence.
    return [{'role': 'system', 'content': prompt},
            {'role': 'user', 'content': 'The task name is ' + task_name.replace(' ', '_') + ' '
             + 'You should follow the following grading criteria to score the performance of agents in videos'
             + criteria + '\nHere are the image frames of the video A '},
            {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {
                'url': f'data:image/jpeg;base64,{frame}'}} for frame in frames]}]


def judge_config():
    base = os.environ.get('MCU_JUDGE_BASE_URL', '').rstrip('/')
    model = os.environ.get('MCU_JUDGE_MODEL', '')
    if not base or not model:
        raise ValueError('set MCU_JUDGE_BASE_URL (including /v1) and MCU_JUDGE_MODEL, or use --collect-only')
    if not base.startswith(('http://', 'https://')):
        raise ValueError('MCU_JUDGE_BASE_URL must be an HTTP(S) URL')
    timeout = float(os.environ.get('MCU_JUDGE_TIMEOUT', '600'))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('MCU_JUDGE_TIMEOUT must be finite and positive')
    return {'base_url': base, 'model': model, 'temperature': 0.5, 'timeout': timeout}


def request_rating(messages, config):
    import requests
    headers = {'Content-Type': 'application/json'}
    key = os.environ.get('MCU_JUDGE_API_KEY')
    if key:
        headers['Authorization'] = f'Bearer {key}'
    response = requests.post(config['base_url'] + '/chat/completions', headers=headers,
                             json={'model': config['model'], 'temperature': config['temperature'],
                                   'messages': messages}, timeout=config['timeout'])
    response.raise_for_status()
    return response.json()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def evaluate_video(video, task_name, criteria_file, prompt_file, *, config=None, prepare_only=False):
    """One artifact directory per episode/video; completed ratings are never overwritten."""
    video = Path(video).resolve()
    dest = video.parent.parent / 'mcu_rating' / video.stem
    dest.mkdir(parents=True, exist_ok=True)
    result_path = dest / 'rating.json'
    if result_path.exists():
        existing = json.loads(result_path.read_text())
        if existing.get('status') == 'rated':
            return existing
    prompt = Path(prompt_file).read_text(encoding='utf-8')
    criteria = Path(criteria_file).read_text(encoding='utf-8')
    result = {'status': 'pending', 'task_name': task_name, 'video': str(video),
              'protocol': 'MCU single-video six-dimension rating', 'scores': None,
              'criteria_sha256': hashlib.sha256(criteria.encode()).hexdigest(),
              'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest()}
    (dest / 'prompt.txt').write_text(prompt, encoding='utf-8')
    (dest / 'criteria.txt').write_text(criteria, encoding='utf-8')
    save_json(result_path, result)
    attempt = None
    try:
        frames, sampling = sample_video(video)
        result['sampling'] = sampling
        if not prepare_only:
            config = config or judge_config()
            result['judge'] = config
            attempt = dest / 'attempts' / str(time.time_ns())
            attempt.mkdir(parents=True, exist_ok=False)
            result.update(status='judging', attempt=str(attempt))
            save_json(result_path, result)
            started = time.monotonic()
            raw = request_rating(build_messages(task_name, frames, prompt, criteria), config)
            save_json(attempt / 'response.json', raw)
            save_json(dest / 'response.json', raw)
            result['judge_seconds'] = time.monotonic() - started
            choice = raw['choices'][0]
            if choice.get('finish_reason') != 'stop' or choice['message'].get('refusal'):
                raise ValueError(f"incomplete or refused judge response: {choice.get('finish_reason')}")
            answer = choice['message']['content']
            (attempt / 'answer.txt').write_text(answer, encoding='utf-8')
            (dest / 'answer.txt').write_text(answer, encoding='utf-8')
            result.update(status='rated', scores=parse_scores(answer))
        else:
            result['status'] = 'pending_judge'
    except KeyboardInterrupt:
        result.update(status='interrupted', error='judge interrupted; remote request may still compute')
        save_json(result_path, result)
        if attempt:
            save_json(attempt / 'rating.json', result)
        raise
    except Exception as exc:
        result.update(status='error', error=str(exc))
    save_json(result_path, result)
    if attempt:
        save_json(attempt / 'rating.json', result)
    return result


def aggregate_ratings(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.get('status') == 'rated':
            groups[row['task_name']].append(row['scores'])
    per_task = {name: {'rated_episodes': len(scores), 'means': {
        dim: sum(score[dim] for score in scores) / len(scores) for dim in DIMENSIONS}}
        for name, scores in groups.items()}
    valid = [row['scores'] for row in rows if row.get('status') == 'rated']
    return {'videos': len(rows), 'rated': len(valid),
            'errors': sum(row.get('status') == 'error' for row in rows),
            'pending': sum(row.get('status') in ('pending', 'pending_judge', 'judging', 'interrupted') for row in rows),
            'per_task': per_task,
            'episode_means': {dim: sum(s[dim] for s in valid) / len(valid) for dim in DIMENSIONS} if valid else None,
            'task_macro_means': {dim: sum(t['means'][dim] for t in per_task.values()) / len(per_task)
                                 for dim in DIMENSIONS} if per_task else None,
            'note': 'VLM 0-10 ratings, not binary success rates; inspect errors and missing videos'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        config = None if args.prepare_only else judge_config()
    except ValueError as exc:
        parser.error(str(exc))
    manifest_path = args.run_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    rows = []
    recorded_episodes = set()
    rollout_reports = []
    for task in manifest['tasks']:
        dest = Path(task['destination'])
        from eval.minecraft.output_layout import batch_reports, episode_videos
        for report_path in batch_reports(dest):
            rollout_reports.append({'task_name': task['task_id'], 'path': str(report_path),
                                    'report': json.loads(report_path.read_text())})
        videos = episode_videos(dest)
        if not videos:
            rows.append({'status': 'error', 'task_name': task['task_id'], 'scores': None,
                         'error': 'no original simulator video; inspect rollout logs'})
        for video in videos:
            episode = video.parent.parent
            recorded_episodes.add(str(episode))
            row = evaluate_video(video, task['task_id'], dest / 'criteria.txt',
                                 args.run_dir / 'mcu_prompt.txt', config=config, prepare_only=args.prepare_only)
            if (episode / 'report.json').is_file():
                rollout = json.loads((episode / 'report.json').read_text())
                row['rollout_status'] = rollout.get('status')
                row['rollout_stop_reason'] = rollout.get('stop_reason')
            print(f"{task['task_id']}: {row['status']} {video}", flush=True)
            rows.append(row)
    summary = aggregate_ratings(rows)
    summary.update(planned_episodes=manifest['planned_episodes'], recorded_episodes=len(recorded_episodes),
                   missing_episode_videos=max(0, manifest['planned_episodes'] - len(recorded_episodes)),
                   rollout_reports=rollout_reports)
    summary['results'] = rows
    save_json(args.run_dir / 'mcu_evaluation.json', summary)
    print(json.dumps({key: value for key, value in summary.items() if key != 'results'}, ensure_ascii=False), flush=True)
    return 1 if summary['errors'] or summary['missing_episode_videos'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
