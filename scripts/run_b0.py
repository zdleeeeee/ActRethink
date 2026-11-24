"""Run stage3 on MCU tasks, then perform MCU six-dimension video evaluation."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, ProxyHandler
from zoneinfo import ZoneInfo

import yaml

ROOT = Path(__file__).resolve().parents[1]
# The dedicated model endpoint is also accessed directly by evaluation workers.
urlopen = build_opener(ProxyHandler({})).open
sys.path.insert(0, str(ROOT / 'evaluation-main'))
from eval.minecraft.mcu_evaluation import EpisodeBudget, AUTO_EVAL, judge_config
from eval.minecraft.output_layout import batch_reports


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def logged_run(command, log_path, env):
    # Forward Ctrl+C once to an isolated batch process. Its finally block
    # terminates Minecraft workers; repeated terminal interrupts cannot cut
    # that cleanup short.
    with log_path.open('a', encoding='utf-8') as log:
        with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, start_new_session=True) as child:
            try:
                for line in child.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                return child.wait()
            except KeyboardInterrupt:
                # Popen.__exit__ only waits briefly on KeyboardInterrupt. Keep
                # the endpoint lock until run_batch has finished worker cleanup.
                if child.poll() is None:
                    child.send_signal(signal.SIGINT)
                while True:
                    try:
                        child.wait()
                        break
                    except KeyboardInterrupt:
                        continue
                raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--time-mode', choices=['realtime', 'synchronous'], default='realtime')
    parser.add_argument('--task-config', action='append', type=Path,
                        help='Repeat for custom YAML tasks; relative paths use repository root')
    parser.add_argument('--tasks', nargs='+', help='Original MCU task names, e.g. collect_dirt combat_zombies')
    parser.add_argument('--difficulty', choices=['simple', 'hard', 'compositional'], default='simple')
    parser.add_argument('--criteria-dir', type=Path, default=AUTO_EVAL / 'criteria_files')
    parser.add_argument('--collect-only', action='store_true', help='Collect videos; judge later, without occupying actor GPU')
    parser.add_argument('--output-dir', type=Path, default=Path('/public1/zed/ar/b0'))
    parser.add_argument('--run-dir', type=Path, help='Exact run root; otherwise create one timestamp below output-dir')
    parser.add_argument('--resume', action='store_true', help='Continue unattempted seed/repeat pairs in --run-dir after restarting the dedicated server')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--api-url', default=os.environ.get('MODEL_API_URL',
                        'http://127.0.0.1:8002/v1/chat/completions'))
    parser.add_argument('--model-path', default=os.environ.get('MODEL_PATH',
                        '/public1/zed/Qwen3.5-9B-General-Game-Stage3'),
                        help='Expected checkpoint path reported by server health')
    parser.add_argument('--wall-timeout', type=float)
    parser.add_argument('--game-timeout', type=float)
    parser.add_argument('--setup-timeout', type=float)
    parser.add_argument('--video-timeout', type=float, default=300.)
    parser.add_argument('--annotated', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--dry-run', action='store_true', help='Validate and print plan; no server or output writes')
    args = parser.parse_args(argv)
    if args.tasks and args.task_config:
        parser.error('use --tasks or --task-config, not both')
    if args.repeats < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('repeats must be positive and seeds must be unique')
    for name in ('wall_timeout', 'game_timeout', 'setup_timeout', 'video_timeout'):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f'{name} must be finite and positive')
    url = urlsplit(args.api_url)
    if url.scheme not in ('http', 'https') or not url.netloc or url.path != '/v1/chat/completions' or url.query or url.fragment:
        parser.error('api-url must end in /v1/chat/completions with no query or fragment')
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f')
    if args.resume and not args.run_dir: parser.error('--resume requires --run-dir')
    run_root = (args.run_dir.expanduser().resolve() if args.run_dir else
                args.output_dir.expanduser().resolve() / stamp)
    tasks = []
    paths = args.task_config or [ROOT / 'MCU/MCU_benchmark/task_configs' / args.difficulty / f'{name}.yaml'
                                for name in (args.tasks or ['combat_zombies'])]
    prompt_file = AUTO_EVAL / 'prompt/single_rating_prompt.txt'
    if not prompt_file.is_file():
        parser.error(f'missing MCU rating prompt: {prompt_file}')
    prompt_sha256 = hashlib.sha256(prompt_file.read_bytes()).hexdigest()
    EpisodeBudget(args.game_timeout or 60., args.wall_timeout or 600.)
    for index, path in enumerate(paths):
        path = (ROOT / path).resolve()
        try:
            task = yaml.safe_load(path.read_text(encoding='utf-8'))
            if not isinstance(task, dict) or not isinstance(task.get('text'), str) or not task['text'].strip():
                raise ValueError('task requires nonempty text')
            commands = task.get('custom_init_commands', [])
            if not isinstance(commands, list) or any(not isinstance(c, str) or not c.startswith('/') for c in commands):
                raise ValueError('invalid task initialization commands')
            task_id = path.stem
            criteria = (ROOT / args.criteria_dir / f'{task_id}.txt').resolve()
            if not criteria.is_file():
                raise ValueError(f'missing MCU rubric: {criteria}')
        except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
            parser.error(f'{path}: invalid MCU evaluation task: {exc}')
        destination = run_root / f'{index:03d}_{path.stem}'
        snapshot = destination / 'task.yaml'
        command = [sys.executable, str(ROOT / 'evaluation-main/eval/minecraft/run_batch.py'),
                   '--task-config', str(snapshot), '--output-dir', str(destination), '--direct-output',
                   '--seeds', *map(str, args.seeds), '--repeats', str(args.repeats),
                   '--max-steps', '0', '--reasoning', '--evaluation-mode', 'mcu', '--time-mode', args.time_mode]
        for name in ('wall_timeout', 'game_timeout', 'setup_timeout', 'video_timeout'):
            if getattr(args, name) is not None:
                command += ['--' + name.replace('_', '-'), str(getattr(args, name))]
        tasks.append({'task_id': task_id, 'source': str(path),
                      'criteria_source': str(criteria),
                      'criteria_sha256': hashlib.sha256(criteria.read_bytes()).hexdigest(),
                      'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                      'destination': str(destination), 'command': command})
    plan = {'output_layout_version': 2, 'baseline': 'B0', 'evaluation_mode': 'mcu_video',
            'time_mode': args.time_mode,
            'time_protocol': 'realtime 20Hz' if args.time_mode == 'realtime' else 'synchronous step-driven',
            'difficulty': args.difficulty, 'collect_only': args.collect_only,
            'prompt_source': str(prompt_file), 'prompt_sha256': prompt_sha256,
            'output': str(run_root), 'api_url': args.api_url, 'model_path': args.model_path, 'seeds': args.seeds,
            'repeats': args.repeats, 'annotated': args.annotated,
            'planned_episodes': len(tasks) * len(args.seeds) * args.repeats, 'tasks': tasks}
    plan['action_mapping'] = 'v2'
    plan['video_timeout'] = args.video_timeout
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    if args.resume:
        manifest = run_root / 'manifest.json'
        previous = json.loads(manifest.read_text()) if manifest.is_file() else None
        if previous is not None and 'time_mode' not in previous:
            previous['time_mode'] = 'synchronous'
            for task in previous.get('tasks', []):
                command = task['command']
                position = command.index('--evaluation-mode') + 2
                command[position:position] = ['--time-mode', 'synchronous']
        if previous != plan:
            parser.error('resume requires an existing layout-v2 run with identical task, seed, repeat and budget configuration')
    elif run_root.exists():
        parser.error(f'run directory already exists; use a new directory or --resume: {run_root}')
    if not args.collect_only:
        try:
            judge_config()
        except ValueError as exc:
            parser.error(str(exc))

    # Cooperative lock for this launcher only; the server must still be dedicated.
    identity = hashlib.sha256(args.api_url.encode()).hexdigest()[:20]
    lock_path = Path(tempfile.gettempdir()) / f'actrethink-b0-{os.getuid()}-{identity}.lock'
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('another B0 launcher is using this model endpoint')
        health_url = args.api_url.removesuffix('/v1/chat/completions') + '/health'
        try:
            with urlopen(Request(health_url), timeout=15) as response:
                health = json.load(response)
        except Exception as exc:
            parser.error(f'cannot read {health_url}; start the dedicated model server first: {exc}')
        expected = {'status': 'ok', 'backend': 'transformers_bf16_sdpa',
                    'force_thinking_steps': 135, 'reasoning_history_rounds': 15,
                    'max_context_images': 135, 'context_scheme': 'reasoning_reprefill'}
        if any(health.get(key) != value for key, value in expected.items()):
            parser.error(f'server does not match default B0 configuration: {health}')
        if Path(health.get('model_path', '')).resolve() != Path(args.model_path).resolve():
            parser.error(f"wrong model checkpoint: {health.get('model_path')}")
        run_root.mkdir(parents=True, exist_ok=args.resume)
        print(f'B0 results: {run_root}', flush=True)
        invocation = run_root / 'resumes' / stamp if args.resume else run_root
        invocation.mkdir(parents=True, exist_ok=True)
        write_json(invocation / 'server_health.json', health)
        for command, filename in [(['git', 'rev-parse', 'HEAD'], 'git_head.txt'),
                                  (['git', 'status', '--short'], 'git_status.txt'),
                                  (['git', 'diff', '--binary', 'HEAD'], 'git_diff.patch')]:
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            (invocation / filename).write_text(result.stdout + result.stderr, encoding='utf-8')
        shutil.copy2(__file__, invocation / 'launcher.py')
        prompt_content = prompt_file.read_bytes()
        if hashlib.sha256(prompt_content).hexdigest() != prompt_sha256:
            parser.error('MCU rating prompt changed during preparation')
        if args.resume:
            if (run_root / 'mcu_prompt.txt').read_bytes() != prompt_content:
                parser.error('saved MCU prompt differs; refusing resume')
        else:
            (run_root / 'mcu_prompt.txt').write_bytes(prompt_content)
        # Snapshot every task before the potentially long run starts.
        for task in tasks:
            destination = Path(task['destination'])
            destination.mkdir(exist_ok=args.resume)
            content = Path(task['source']).read_bytes()
            if hashlib.sha256(content).hexdigest() != task['sha256']:
                parser.error(f"task changed during preparation: {task['source']}")
            if args.resume and (destination / 'task.yaml').read_bytes() != content:
                parser.error('saved task differs; refusing resume')
            if not args.resume: (destination / 'task.yaml').write_bytes(content)
            criteria_content = Path(task['criteria_source']).read_bytes()
            if hashlib.sha256(criteria_content).hexdigest() != task['criteria_sha256']:
                parser.error(f"MCU rubric changed during preparation: {task['criteria_source']}")
            if args.resume and (destination / 'criteria.txt').read_bytes() != criteria_content:
                parser.error('saved rubric differs; refusing resume')
            if not args.resume: (destination / 'criteria.txt').write_bytes(criteria_content)
        if not args.resume: write_json(run_root / 'manifest.json', plan)
        env = {**os.environ, 'MODEL_API_URL': args.api_url, 'PYTHONUNBUFFERED': '1'}
        env.setdefault('MODEL_TIMEOUT', '600')
        env['NO_PROXY'] = ','.join(filter(None, [env.get('NO_PROXY'), '127.0.0.1', 'localhost', url.hostname]))
        results = []
        state = {'status': 'running', 'tasks': results}
        write_json(run_root / 'summary.json', state)
        try:
            for task in tasks:
                destination = Path(task['destination'])
                print(f"Starting {task['task_id']}", flush=True)
                command = task['command'] + (['--resume'] if args.resume else [])
                code = logged_run(command, destination / 'console.log', env)
                reports = batch_reports(destination)
                report = json.loads(reports[-1].read_text()) if reports else None
                entry = {'task_id': task['task_id'], 'returncode': code, 'batch_report': report,
                         'video_errors': []}
                results.append(entry)
                if args.annotated:
                    for source in sorted(destination.rglob('execution.jsonl')):
                        export_report = source.parent / 'annotated/execution.export.json'
                        if args.resume and export_report.exists() and (source.parent / 'annotated/execution.mp4').exists():
                            if json.loads(export_report.read_text()).get('codec') == 'h264': continue
                        # Setup failures can leave an empty or event-only log.
                        if not any(json.loads(line).get('frame') for line in source.read_text().splitlines() if line.strip()):
                            continue
                        export_code = logged_run([sys.executable,
                            str(ROOT / 'evaluation-main/eval/visualize_evaluation_jsonl.py'),
                            '--jsonl', str(source), '--output-dir', str(source.parent / 'annotated'),
                            '--fps', '5', '--hold-seconds', '0.4'], source.parent / 'video_export.log', env)
                        if export_code:
                            entry['video_errors'].append(str(source))
                write_json(run_root / 'summary.json', state)
                if code or report is None or report.get('aborted'):
                    state['status'] = 'aborted'
                    print('Stopped: inspect logs; restart the dedicated server before retrying.', flush=True)
                    return 1
            rating_command = [sys.executable, str(ROOT / 'evaluation-main/eval/minecraft/mcu_evaluation.py'),
                              '--run-dir', str(run_root)]
            if args.collect_only:
                rating_command.append('--prepare-only')
            rating_code = logged_run(rating_command, run_root / 'mcu_evaluation.log', env)
            state['rating_returncode'] = rating_code
            state['status'] = ('evaluation_error' if rating_code else
                               'completed_with_video_errors' if any(r['video_errors'] for r in results) else
                               'collected_pending_judge' if args.collect_only else 'completed')
            return 0 if state['status'] in ('completed', 'collected_pending_judge') else 1
        except KeyboardInterrupt:
            state['status'] = 'interrupted'
            return 130
        except Exception as exc:
            state.update(status='error', error=str(exc))
            raise
        finally:
            write_json(run_root / 'summary.json', state)
            print(f"B0 {state['status']}: {run_root}", flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
