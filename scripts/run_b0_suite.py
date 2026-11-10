"""Persistent full MCU sweep. Run in host tmux; resume using the same --run-dir."""
import argparse
from collections import Counter
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'evaluation-main'))
from eval.minecraft import mcu_evaluation as rating
from eval.minecraft.output_layout import episode_videos


def save(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def discover_tasks(root=ROOT):
    base = root / 'MCU/MCU_benchmark'
    rows = []
    for difficulty in ('simple', 'hard', 'compositional'):
        for task in sorted((base / 'task_configs' / difficulty).glob('*.yaml')):
            criterion = base / 'auto_eval/criteria_files' / (task.stem + '.txt')
            rows.append({'key': difficulty + '/' + task.stem, 'difficulty': difficulty,
                         'task_id': task.stem, 'source': str(task.resolve()),
                         'criteria_source': str(criterion.resolve()) if criterion.exists() else None})
    return rows


def select_tasks(tasks, difficulty=None, names=None):
    selected=[task for task in tasks if difficulty is None or task['difficulty']==difficulty]
    if names is None: return selected
    if len(set(names))!=len(names): raise ValueError('task names must be unique')
    by_name={task['task_id']:task for task in selected}
    if len(by_name)!=len(selected): raise ValueError('specify difficulty when selecting task names')
    missing=set(names)-set(by_name)
    if missing: raise ValueError(f'tasks not found in selected difficulty: {sorted(missing)}')
    return [by_name[name] for name in names]


def select_gpu(csv):
    for line in csv.splitlines():
        index, used, total, utilization = [part.strip() for part in line.split(',')]
        if float(used) < 1024 and float(total) - float(used) >= 30000 and float(utilization) < 5:
            return index
    return None


def stop_owned(process):
    if process is None:
        return
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


class Suite:
    def __init__(self, args):
        self.args = args
        self.root = args.run_dir.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.service = None
        self.service_log = None
        self.role = None
        self.gpu = None
        self.env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'HF_HUB_OFFLINE': '1',
                    'TRANSFORMERS_OFFLINE': '1', 'NO_PROXY': '127.0.0.1,localhost',
                    'MODEL_API_URL': 'http://127.0.0.1:18002/v1/chat/completions', 'MODEL_TIMEOUT': '600'}
        self.http = requests.Session()
        self.http.trust_env = False
        manifest_path = self.root / 'suite_manifest.json'
        if manifest_path.exists():
            self.manifest = json.loads(manifest_path.read_text())
            requested_mapping = getattr(args, 'action_mapping', None)
            if requested_mapping is not None and requested_mapping != self.manifest.get('action_mapping', 'legacy'):
                raise ValueError('resume action mapping differs from frozen suite manifest')
            if getattr(args,'seeds',None) is not None and args.seeds!=self.manifest['seeds']:
                raise ValueError('resume seeds differ from frozen suite manifest')
            if getattr(args,'repeats',None) is not None and args.repeats!=self.manifest['repeats']:
                raise ValueError('resume repeats differ from frozen suite manifest')
            if getattr(args,'tasks_file',None) is not None:
                if args.tasks_file.read_bytes()!=(self.root/'task_selection.json').read_bytes():
                    raise ValueError('resume task selection differs from frozen snapshot')
            if getattr(args,'difficulty',None) is not None and any(
                    task['difficulty']!=args.difficulty for task in self.manifest['tasks']):
                raise ValueError('resume difficulty differs from frozen suite manifest')
        else:
            selection=None
            if getattr(args,'tasks_file',None): selection=json.loads(args.tasks_file.read_text())
            tasks = select_tasks(discover_tasks(),getattr(args,'difficulty',None),
                [row['task'] for row in selection['tasks']] if selection else None)
            if not tasks: raise ValueError('no tasks selected')
            seeds=getattr(args,'seeds',None) or [0]
            repeats=1 if getattr(args,'repeats',None) is None else args.repeats
            if len(set(seeds))!=len(seeds) or repeats<1: raise ValueError('invalid seeds/repeats')
            if selection:
                shutil.copy2(args.tasks_file,self.root/'task_selection.json')
                metadata={row['task']:row for row in selection['tasks']}
                for task in tasks: task['selection']=metadata[task['task_id']]
            for index, task in enumerate(tasks):
                dest = self.root / task['difficulty'] / f"{index:03d}_{task['task_id']}"
                dest.mkdir(parents=True, exist_ok=True)
                data = Path(task['source']).read_bytes()
                yaml.safe_load(data)
                (dest / 'task.yaml').write_bytes(data)
                task.update(destination=str(dest), sha256=hashlib.sha256(data).hexdigest(),
                            criteria_origin='official' if task['criteria_source'] else 'pending_generation')
                if task['criteria_source']:
                    shutil.copy2(task['criteria_source'], dest / 'criteria.txt')
            self.manifest = {'output_layout_version': 2, 'created': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                'baseline': 'B0', 'seeds': seeds, 'repeats': repeats, 'planned_episodes': len(tasks)*len(seeds)*repeats,
                'game_seconds': 60, 'wall_seconds': 600, 'setup_seconds': 300,
                'actor_model': args.actor_model, 'judge_model': args.judge_model,
                'judge_quality': 'exploratory: game-trained checkpoint, not calibrated GPT-4o',
                'tasks': tasks}
            if getattr(args, 'action_mapping', None) == 'v2':
                self.manifest['action_mapping'] = 'v2'
            save(manifest_path, self.manifest)
            for source, name in [(rating.AUTO_EVAL / 'prompt/single_rating_prompt.txt', 'mcu_prompt.txt'),
                                 (rating.AUTO_EVAL / 'prompt/rule_system_prompt.txt', 'mcu_rule_prompt.txt')]:
                shutil.copy2(source, self.root / name)
            shutil.copy2(__file__, self.root / 'suite_launcher.py')
            for cmd, name in [(['git', 'rev-parse', 'HEAD'], 'git_head.txt'),
                              (['git', 'status', '--short'], 'git_status.txt'),
                              (['git', 'diff', '--binary', 'HEAD'], 'git_diff.patch')]:
                result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
                (self.root / name).write_text(result.stdout + result.stderr)
        self.state = {'status': 'starting', 'pid': os.getpid(), 'run_dir': str(self.root),
                      'planned_tasks': len(self.manifest['tasks']), 'planned_episodes':self.manifest['planned_episodes'],
                      'completed_tasks': 0}

    def update(self, status, **fields):
        self.state.update(status=status, updated=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), **fields)
        save(self.root / 'status.json', self.state)
        print(f"{self.state['updated']} {status} {fields}", flush=True)

    def wait_resources(self):
        while True:
            if (self.root / 'STOP').exists():
                raise KeyboardInterrupt
            free = shutil.disk_usage(self.root).free / 2**30
            if free < self.args.reserve_gib:
                self.shutdown()
                self.update('waiting_for_disk', free_gib=round(free, 2), reserve_gib=self.args.reserve_gib)
                time.sleep(60)
                continue
            if self.service is not None and self.service.poll() is None:
                return
            result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,memory.total,utilization.gpu',
                                     '--format=csv,noheader,nounits'], capture_output=True, text=True)
            try:
                gpu = select_gpu(result.stdout) if result.returncode == 0 else None
            except ValueError:
                gpu = None
            if gpu is not None:
                self.gpu = gpu
                self.env['CUDA_VISIBLE_DEVICES'] = gpu
                self.update('gpu_available', gpu=gpu)
                return
            self.update('waiting_for_gpu', detail='all cards busy or insufficient memory; no other process is stopped')
            time.sleep(60)

    def shutdown(self):
        stop_owned(self.service)
        self.service = None
        self.role = None
        if self.service_log:
            self.service_log.close()
            self.service_log = None

    def start_service(self, role):
        for attempt in range(3):
            try:
                self._start_service(role)
                return
            except (RuntimeError, OSError) as exc:
                self.shutdown()
                self.update('service_retry', role=role, attempt=attempt + 1, error=str(exc))
                if attempt == 2:
                    raise
                time.sleep(60)

    def _start_service(self, role):
        if self.role == role and self.service is not None and self.service.poll() is None:
            return
        self.shutdown()
        self.wait_resources()
        port = 18002 if role == 'actor' else 18003
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', port))
        env = {**self.env, 'PORT': str(port), 'BF16_LOG_FILE': str(self.root / 'actor_events.jsonl')}
        if role=='actor':
            env.update(KV_CACHE_MODE='prefix',FORCE_THINKING_STEPS='135',
                       REASONING_HISTORY_ROUNDS='15',MAX_CONTEXT_IMAGES='135')
        python = str(ROOT / 'qwen3.5-weihao-history_reasoning_1004/.venv/bin/python')
        command = (['bash', str(ROOT / 'scripts/serve_stage3_bf16.sh')] if role == 'actor' else
                   [python, str(ROOT / 'model_serving/vlm_judge_server.py'),
                    '--model-path', self.manifest['judge_model'], '--port', str(port)])
        env['MODEL_PATH'] = self.manifest['actor_model']
        self.service_log = (self.root / f'{role}_service.log').open('a')
        self.service = subprocess.Popen(command, cwd=ROOT, env=env, stdout=self.service_log,
                                        stderr=subprocess.STDOUT, start_new_session=True)
        self.role = role
        self.update('loading_' + role, gpu=self.gpu, service_pid=self.service.pid)
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            if (self.root / 'STOP').exists():
                raise KeyboardInterrupt
            if self.service.poll() is not None:
                raise RuntimeError(f'{role} service exited; see {role}_service.log')
            try:
                response = self.http.get(f'http://127.0.0.1:{port}/health', timeout=3)
                response.raise_for_status()
                health = response.json()
                if health.get('status') == 'ok':
                    save(self.root / f'{role}_health.json', health)
                    return
            except requests.RequestException:
                pass
            time.sleep(3)
        raise RuntimeError(f'{role} service load deadline exceeded')

    def collect(self, task):
        dest = Path(task['destination'])
        terminal = dest / 'collection.json'
        if terminal.exists():
            return
        expected={(seed,repeat) for seed in self.manifest.get('seeds',[0])
                  for repeat in range(self.manifest.get('repeats',1))}
        previous=set()
        if (dest/'episodes.jsonl').exists():
            previous={(row['seed'],row['repeat']) for row in
                map(json.loads,(dest/'episodes.jsonl').read_text().splitlines())}
        attempt_count=0
        while True:
            result=self._collect_once(task)
            attempt_count+=1
            rows=[]
            batch=Path(result['batch_dir']) if result.get('batch_dir') else None
            if batch is not None and (batch/'episodes.jsonl').exists():
                rows=[json.loads(line) for line in (batch/'episodes.jsonl').read_text().splitlines() if line.strip()]
            recorded={(row['seed'],row['repeat']) for row in rows}
            missing=expected-recorded
            with (dest/'collection_attempts.jsonl').open('a') as log:
                log.write(json.dumps(result)+'\n')
            if (not missing or not (recorded-previous) or
                self.manifest.get('output_layout_version')!=2 or attempt_count>len(expected)):
                result['attempted_episodes']=len(recorded)
                result['missing_pairs']=[list(pair) for pair in sorted(missing)]
                if missing or any(row.get('runtime_status')!='completed' or
                                  row.get('reason') in ('wall_timeout','cleanup_timeout','setup_timeout') for row in rows):
                    result['status']='collection_error'
                save(terminal,result)
                return
            previous=recorded
            self.shutdown()
            self.update('recovering_remaining_seeds',task=task['key'],remaining_pairs=sorted(missing))

    def _collect_once(self, task):
        dest = Path(task['destination'])
        self.wait_resources()
        self.start_service('actor')
        self.update('collecting', task=task['key'])
        command = ['bash', str(ROOT / 'scripts/mcu_python.sh'),
            str(ROOT / 'evaluation-main/eval/minecraft/run_batch.py'), '--task-config', str(dest / 'task.yaml'),
            '--evaluation-mode', 'mcu', '--seeds', *map(str,self.manifest.get('seeds',[0])),
            '--repeats', str(self.manifest.get('repeats',1)), '--max-steps', '0',
            '--reasoning', '--game-timeout', '60', '--wall-timeout', '600', '--setup-timeout', '300',
            '--output-dir', str(dest if self.manifest.get('output_layout_version') == 2 else dest / 'batch')]
        if self.manifest.get('output_layout_version') == 2:
            command.append('--direct-output')
            if (dest / 'batch_config.json').exists(): command.append('--resume')
        if self.manifest.get('action_mapping', 'legacy') != 'legacy':
            command.extend(['--action-mapping', self.manifest['action_mapping']])
        with (dest / 'console.log').open('a') as log:
            child = subprocess.Popen(command, cwd=ROOT, env=self.env, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            try:
                deadline = time.monotonic() + 1050*len(self.manifest.get('seeds',[0]))*self.manifest.get('repeats',1)
                while child.poll() is None:
                    if (self.root / 'STOP').exists():
                        raise KeyboardInterrupt
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(command, 1050)
                    time.sleep(2)
                code = child.returncode
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                os.killpg(child.pid, signal.SIGINT)
                try:
                    child.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    stop_owned(child)
                if isinstance(exc, KeyboardInterrupt):
                    raise
                code = 124
        from eval.minecraft.output_layout import batch_reports
        reports = batch_reports(dest)
        report = json.loads(reports[-1].read_text()) if reports else None
        result={'returncode': code, 'report': report,
                        'batch_dir': str(reports[-1].parent) if reports else None,
                        'status': 'collected' if code == 0 else 'collection_error'}
        if code or report is None or report.get('aborted'):
            # A timed-out remote call may still compute. Stop only our owned
            # server, release memory, then obtain a clean service for next task.
            self.shutdown()
        return result

    def generate_criteria(self, task):
        dest = Path(task['destination'])
        criterion = dest / 'criteria.txt'
        if criterion.exists():
            return
        description = yaml.safe_load((dest / 'task.yaml').read_text())['text']
        messages = [{'role': 'system', 'content': (self.root / 'mcu_rule_prompt.txt').read_text()},
                    {'role': 'user', 'content': description}]
        config = self.judge_config()
        raw = rating.request_rating(messages, config)
        save(dest / 'criteria_generation_response.json', raw)
        choice = raw['choices'][0]
        text = choice['message']['content']
        if choice.get('finish_reason') != 'stop' or any(name not in text for name in rating.DIMENSIONS):
            raise ValueError('generated rubric is incomplete')
        criterion.write_text(text, encoding='utf-8')
        save(dest / 'criteria_provenance.json', {'origin': 'generated_from_MCU_rule_prompt',
             'judge': config, 'description': description, 'not_official': True})

    def judge_config(self):
        return {'base_url': 'http://127.0.0.1:18003/v1', 'model': self.manifest['judge_model'],
                'temperature': .5, 'timeout': 600}

    def run(self):
        try:
            for index, task in enumerate(self.manifest['tasks']):
                self.state['completed_tasks'] = index
                self.collect(task)
            self.shutdown()
            self.start_service('judge')
            rows = []
            for task in self.manifest['tasks']:
                self.wait_resources()
                self.start_service('judge')
                self.update('evaluating', task=task['key'])
                dest = Path(task['destination'])
                collection = json.loads((dest / 'collection.json').read_text())
                selected_batch = collection.get('batch_dir')
                videos = episode_videos(selected_batch) if selected_batch else []
                try:
                    if not videos:
                        raise ValueError('no original video; see collection.json')
                    self.generate_criteria(task)
                    for video in videos:
                        result = rating.evaluate_video(video, task['task_id'], dest / 'criteria.txt',
                            self.root / 'mcu_prompt.txt', config=self.judge_config())
                        result = dict(result, task_name=task['key'], difficulty=task['difficulty'],
                                      criteria_origin='official' if task['criteria_source'] else 'generated',
                                      collection_status=collection['status'],
                                      rollout_report=collection.get('report'),
                                      judge_quality='exploratory game-trained checkpoint')
                        rows.append(result)
                        if result['status'] == 'error':
                            self.shutdown()
                            self.start_service('judge')
                except Exception as exc:
                    rows.append({'status': 'error', 'task_name': task['key'], 'error': str(exc), 'scores': None})
                    self.shutdown()
                summary = rating.aggregate_ratings(rows)
                summary.update(planned_episodes=self.manifest['planned_episodes'], results=rows,
                               missing_episode_videos=max(0,self.manifest['planned_episodes']-sum('video' in row for row in rows)),
                               judge_quality=self.manifest['judge_quality'])
                summary['by_difficulty'] = {level: rating.aggregate_ratings([
                    row for row in rows if row['task_name'].startswith(level + '/')])
                    for level in ('simple', 'hard', 'compositional')}
                summary['collection_counts'] = dict(Counter(
                    json.loads((Path(task['destination']) / 'collection.json').read_text())['status']
                    for task in self.manifest['tasks']))
                save(self.root / 'suite_evaluation.json', summary)
            self.update('completed' if all(row['status'] == 'rated' for row in rows) else 'completed_with_errors',
                        completed_tasks=len(self.manifest['tasks']), rating_counts=dict(Counter(r['status'] for r in rows)))
        except KeyboardInterrupt:
            self.update('stopped', detail='restart the same command to resume; delete STOP file first')
        except Exception as exc:
            self.update('error', error=str(exc))
            raise
        finally:
            self.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--actor-model', default='/public1/zed/Qwen3.5-9B-General-Game-Stage3')
    parser.add_argument('--judge-model', default='/public1/gagent/models/Qwen3.5-9B-General-Game')
    parser.add_argument('--reserve-gib', type=float, default=8.)
    parser.add_argument('--difficulty',choices=['simple','hard','compositional'])
    parser.add_argument('--tasks-file',type=Path,help='Curated JSON with tasks[{task,category,reason}]')
    parser.add_argument('--seeds',type=int,nargs='+')
    parser.add_argument('--repeats',type=int)
    parser.add_argument('--action-mapping',choices=['legacy','v2'],
                        help='New suites default to legacy; resume inherits frozen mapping')
    args = parser.parse_args()
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / 'suite.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Suite(args).run()


if __name__ == '__main__':
    main()
