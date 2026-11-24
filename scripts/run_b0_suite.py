"""Persistent full MCU sweep. Run in host tmux; resume using the same --run-dir."""
import argparse
from collections import Counter
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import tempfile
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


def check_service_port(port):
    # Match uvicorn's SO_REUSEADDR: TIME_WAIT is reusable, a listener is not.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('127.0.0.1', port))


def collection_pending(task):
    if 'destination' not in task: return True
    path=Path(task['destination'])/'collection.json'
    return not path.exists() or bool(json.loads(path.read_text()).get('missing_pairs'))


class GpuLease:
    """Cooperative host-wide reservation shared by new ActRethink suites."""
    def __init__(self, gpu, directory=None):
        self.gpu = str(int(gpu))
        self.directory = Path(directory or Path(tempfile.gettempdir()) / f'actrethink-gpus-{os.getuid()}')
        self.file = None

    def acquire(self):
        if self.file is not None:
            return True
        self.directory.mkdir(parents=True, exist_ok=True)
        file = (self.directory / f'gpu_{self.gpu}.lock').open('a')
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            file.close()
            return False
        self.file = file
        return True

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None


class Suite:
    def __init__(self, args):
        self.args = args
        self.root = args.run_dir.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.worker_id = getattr(args, 'worker_id', None)
        self.service_dir = self.root / 'workers' / self.worker_id if self.worker_id else self.root
        from b0_storage import require_local_directory
        require_local_directory(self.service_dir)
        self.service_dir.mkdir(parents=True, exist_ok=True)
        self.actor_port = getattr(args, 'actor_port', 18002)
        self.judge_port = getattr(args, 'judge_port', 18003)
        self.gpu_lease = None
        self.service = None
        self.service_log = None
        self.role = None
        self.gpu = None
        self.env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'HF_HUB_OFFLINE': '1',
                    'TRANSFORMERS_OFFLINE': '1', 'NO_PROXY': '127.0.0.1,localhost',
                    'MODEL_API_URL': f'http://127.0.0.1:{self.actor_port}/v1/chat/completions', 'MODEL_TIMEOUT': '600'}
        if self.worker_id:
            for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','LP_NUM_THREADS'):
                self.env[name] = str(getattr(args, 'cpu_threads', 2))
        self.http = requests.Session()
        self.http.trust_env = False
        manifest_path = self.root / 'suite_manifest.json'
        if manifest_path.exists():
            self.manifest = json.loads(manifest_path.read_text())
            if self.manifest.get('time_mode','synchronous') != getattr(args,'time_mode','synchronous'):
                raise ValueError('resume time mode differs from frozen suite manifest')
            from b0_storage import require_local_directory
            for task in self.manifest['tasks']:
                destination=Path(os.path.abspath(task['destination']))
                if self.root not in destination.parents:
                    raise ValueError('frozen task destination is outside runtime root; '
                                     'relocated archives cannot be resumed without explicit migration')
                require_local_directory(destination)
            digest = self.manifest.get('system_prompt_sha256')
            snapshot = self.root / 'minecraft_system_prompt.txt'
            if digest and (not snapshot.is_file() or hashlib.sha256(snapshot.read_bytes()).hexdigest() != digest):
                raise ValueError('system prompt snapshot is missing or changed')
            for name,field in [('game_timeout','game_seconds'),('wall_timeout','wall_seconds'),('setup_timeout','setup_seconds'),('video_timeout','video_seconds')]:
                requested = getattr(args, name, None)
                if requested is not None and requested != self.manifest.get(field, 300 if field=='video_seconds' else None):
                    raise ValueError(f'resume {field} differs from frozen suite manifest')
            if self.manifest.get('action_mapping', 'legacy') != 'v2':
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
                require_local_directory(dest)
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
                'game_seconds': getattr(args,'game_timeout',None) or 60,
                'wall_seconds': getattr(args,'wall_timeout',None) or 600,
                'setup_seconds': getattr(args,'setup_timeout',None) or 300,
                'video_seconds': getattr(args,'video_timeout',None) or 300,
                'actor_model': args.actor_model, 'judge_model': args.judge_model,
                'judge_quality': 'exploratory: game-trained checkpoint, not calibrated GPT-4o',
                'tasks': tasks}
            self.manifest['action_mapping'] = 'v2'
            self.manifest['time_mode'] = getattr(args,'time_mode','synchronous')
            snapshot = self.root / 'minecraft_system_prompt.txt'
            shutil.copy2(ROOT / 'evaluation-main/eval/system_prompts/Minecraft.txt', snapshot)
            self.manifest['system_prompt_sha256'] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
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
        if self.manifest.get('system_prompt_sha256'):
            self.env['MINECRAFT_SYSTEM_PROMPT_FILE'] = str(self.root / 'minecraft_system_prompt.txt')
        self.state = {'status': 'starting', 'pid': os.getpid(), 'run_dir': str(self.root),
                      'planned_tasks': len(self.manifest['tasks']), 'planned_episodes':self.manifest['planned_episodes'],
                      'completed_tasks': 0}

    def update(self, status, **fields):
        self.state.update(status=status, updated=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), **fields)
        save(self.service_dir / 'status.json', self.state)
        print(f"{self.state['updated']} {status} {fields}", flush=True)

    def stop_requested(self):
        event = getattr(self.args, 'stop_event', None)
        return (self.root / 'STOP').exists() or (event is not None and event.is_set())

    def pause(self, seconds):
        event = getattr(self.args, 'stop_event', None)
        if event is None:
            time.sleep(seconds)
        else:
            event.wait(seconds)
        if self.stop_requested():
            raise KeyboardInterrupt

    def release_gpu(self):
        if self.gpu_lease is not None:
            self.gpu_lease.close()
            self.gpu_lease = None

    def wait_resources(self, work_pending=None):
        while True:
            if work_pending is not None and not work_pending():
                return False
            if self.stop_requested():
                raise KeyboardInterrupt
            free = shutil.disk_usage(self.root).free / 2**30
            if free < self.args.reserve_gib:
                self.shutdown()
                self.update('waiting_for_disk', free_gib=round(free, 2), reserve_gib=self.args.reserve_gib)
                self.pause(60)
                continue
            if self.service is not None and self.service.poll() is None:
                return
            result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,memory.total,utilization.gpu',
                                     '--format=csv,noheader,nounits'], capture_output=True, text=True)
            try:
                lines = result.stdout.splitlines() if result.returncode == 0 else []
                requested = getattr(self.args, 'gpu', None)
                if requested is not None and lines and str(requested) not in {line.split(',')[0].strip() for line in lines}:
                    raise RuntimeError(f'GPU {requested} does not exist in nvidia-smi output')
                for line in lines:
                    gpu = select_gpu(line)
                    if gpu is None or (requested is not None and gpu != str(requested)):
                        continue
                    if self.gpu_lease is not None and gpu != self.gpu:
                        continue
                    lease = self.gpu_lease or GpuLease(gpu)
                    if not lease.acquire():
                        continue
                    self.gpu_lease = lease
                    self.gpu = gpu
                    self.env['CUDA_VISIBLE_DEVICES'] = gpu
                    self.update('gpu_available', gpu=gpu)
                    return
            except ValueError:
                pass
            self.update('waiting_for_gpu', detail='all cards busy or insufficient memory; no other process is stopped')
            self.pause(60)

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
                self.pause(60)

    def _start_service(self, role):
        if self.role == role and self.service is not None and self.service.poll() is None:
            return
        self.shutdown()
        self.wait_resources()
        port = self.actor_port if role == 'actor' else self.judge_port
        check_service_port(port)
        env = {**self.env, 'PORT': str(port), 'BF16_LOG_FILE': str(self.service_dir / 'actor_events.jsonl')}
        if role=='actor':
            env.update(KV_CACHE_MODE='prefix',FORCE_THINKING_STEPS='135',
                       REASONING_HISTORY_ROUNDS='15',MAX_CONTEXT_IMAGES='135')
        python = str(ROOT / 'qwen3.5-weihao-history_reasoning_1004/.venv/bin/python')
        command = (['bash', str(ROOT / 'scripts/serve_stage3_bf16.sh')] if role == 'actor' else
                   [python, str(ROOT / 'model_serving/vlm_judge_server.py'),
                    '--model-path', self.manifest['judge_model'], '--port', str(port)])
        env['MODEL_PATH'] = self.manifest['actor_model']
        self.service_log = (self.service_dir / f'{role}_service.log').open('a')
        self.service = subprocess.Popen(command, cwd=ROOT, env=env, stdout=self.service_log,
                                        stderr=subprocess.STDOUT, start_new_session=True)
        self.role = role
        self.update('loading_' + role, gpu=self.gpu, service_pid=self.service.pid)
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            if self.stop_requested():
                raise KeyboardInterrupt
            if self.service.poll() is not None:
                raise RuntimeError(f'{role} service exited; see {role}_service.log')
            try:
                response = self.http.get(f'http://127.0.0.1:{port}/health', timeout=3)
                response.raise_for_status()
                health = response.json()
                if health.get('status') == 'ok':
                    save(self.service_dir / f'{role}_health.json', health)
                    return
            except requests.RequestException:
                pass
            self.pause(3)
        raise RuntimeError(f'{role} service load deadline exceeded')

    def collect(self, task):
        dest = Path(task['destination'])
        terminal = dest / 'collection.json'
        if terminal.exists():
            old=json.loads(terminal.read_text())
            # Old interrupted suites could mark a task terminal with zero rows.
            # Resume only missing pairs; recorded failures remain immutable.
            if self.manifest.get('output_layout_version')!=2 or not old.get('missing_pairs'):
                return
            self.require_frozen_collection_prompt()
            terminal.rename(dest / ('collection.previous.'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json'))
            self.shutdown()
        self.require_frozen_collection_prompt()
        expected={(seed,repeat) for seed in self.manifest.get('seeds',[0])
                  for repeat in range(self.manifest.get('repeats',1))}
        previous=set()
        self.retry_disconnected_episodes(dest)
        if (dest/'episodes.jsonl').exists():
            previous={(row['seed'],row['repeat']) for row in
                map(json.loads,(dest/'episodes.jsonl').read_text().splitlines())}
        attempt_count=0
        while True:
            result=self._collect_once(task)
            attempt_count+=1
            rows=[]
            batch=(dest if self.manifest.get('output_layout_version')==2 else
                   Path(result['batch_dir']) if result.get('batch_dir') else None)
            if batch is not None and (batch/'episodes.jsonl').exists():
                rows=[json.loads(line) for line in (batch/'episodes.jsonl').read_text().splitlines() if line.strip()]
            recorded={(row['seed'],row['repeat']) for row in rows}
            missing=expected-recorded
            with (dest/'collection_attempts.jsonl').open('a') as log:
                log.write(json.dumps(result)+'\n')
            if self.retry_disconnected_episodes(dest):
                # New simulator + reset model history; never continue a partial
                # episode against a newly loaded actor.
                previous = set()
                continue
            partial=any((dest/f'seed_{seed}'/f'repeat_{repeat:03d}').exists() for seed,repeat in missing)
            if (not missing or (not (recorded-previous) and not partial) or
                self.manifest.get('output_layout_version')!=2 or attempt_count>2*len(expected)):
                result['attempted_episodes']=len(recorded)
                result['missing_pairs']=[list(pair) for pair in sorted(missing)]
                result['infrastructure_retry_pairs'] = [p.name for p in sorted((dest/'failed_attempts').glob('*'))
                                                        if (p/'episode_record.json').is_file()]
                if missing or any(row.get('runtime_status')!='completed' or
                                  row.get('reason') in ('wall_timeout','video_timeout','cleanup_timeout','setup_timeout') for row in rows):
                    result['status']='collection_error'
                save(terminal,result)
                return
            previous=recorded
            self.shutdown()
            self.update('recovering_remaining_seeds',task=task['key'],remaining_pairs=sorted(missing))

    def retry_disconnected_episodes(self, dest):
        """One fresh-episode retry per pair; preserve failed files and row."""
        path = dest / 'episodes.jsonl'
        if not path.exists():
            return False
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        keep, recovered = [], []
        for row in rows:
            episode = dest / f"seed_{row['seed']}" / f"repeat_{row['repeat']:03d}"
            report = episode / 'report.json'
            archive = dest / 'failed_attempts' / f"seed_{row['seed']}_repeat_{row['repeat']:03d}"
            # Recover a crash between directory rename and journal replacement.
            # A new retry has not begun if the selected episode does not exist.
            if (archive / 'episode_record.json').is_file() and (archive / 'episode').is_dir() and not episode.exists():
                recovered.append([row['seed'], row['repeat']])
                continue
            value = json.loads(report.read_text()) if report.is_file() else {}
            error = value.get('error', '')
            disconnected = (value.get('status') == 'failed' and 'Model API request failed:' in error
                            and ('Connection refused' in error or 'Connection reset' in error
                                 or 'RemoteDisconnected' in error))
            if not disconnected or (archive / 'episode').exists():
                keep.append(row)
                continue
            # An interrupted mkdir/save before rename is still the first failure.
            archive.mkdir(parents=True, exist_ok=True)
            save(archive / 'episode_record.json', row)
            episode.rename(archive / 'episode')
            recovered.append([row['seed'], row['repeat']])
        if not recovered:
            return False
        temporary = path.with_suffix('.jsonl.tmp')
        temporary.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in keep))
        temporary.replace(path)
        self.shutdown()
        self.update('retrying_disconnected_episodes', task_dir=str(dest), pairs=recovered,
                    detail='failed evidence archived; retry once with a new simulator and actor')
        return True

    def require_frozen_collection_prompt(self):
        if 'system_prompt_sha256' not in self.manifest:
            if hasattr(self, 'root') and (self.root / 'suite_manifest.json').exists():
                raise RuntimeError('Legacy suite has no frozen system prompt; use a new run-dir after prompt updates')

    def _collect_once(self, task):
        dest = Path(task['destination'])
        self.require_frozen_collection_prompt()
        self.wait_resources()
        self.start_service('actor')
        self.update('collecting', task=task['key'])
        command = ['bash', str(ROOT / 'scripts/mcu_python.sh'),
            # An old manifest without this field always uses the paused protocol.
            str(ROOT / 'evaluation-main/eval/minecraft/run_batch.py'), '--task-config', str(dest / 'task.yaml'),
            '--time-mode', self.manifest.get('time_mode','synchronous'),
            '--evaluation-mode', 'mcu', '--seeds', *map(str,self.manifest.get('seeds',[0])),
            '--repeats', str(self.manifest.get('repeats',1)), '--max-steps', '0',
            '--reasoning', '--game-timeout', str(self.manifest.get('game_seconds',60)),
            '--wall-timeout', str(self.manifest.get('wall_seconds',600)),
            '--setup-timeout', str(self.manifest.get('setup_seconds',300)),
            '--video-timeout', str(self.manifest.get('video_seconds',300)),
            '--output-dir', str(dest if self.manifest.get('output_layout_version') == 2 else dest / 'batch')]
        if self.manifest.get('output_layout_version') == 2:
            command.append('--direct-output')
            if (dest / 'batch_config.json').exists(): command.append('--resume')
        with (dest / 'console.log').open('a') as log:
            child = subprocess.Popen(command, cwd=ROOT, env=self.env, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            try:
                episode_budget = (self.manifest.get('setup_seconds',300)+self.manifest.get('wall_seconds',600)
                                  +self.manifest.get('video_seconds',300)+150)
                deadline = time.monotonic() + episode_budget*len(self.manifest.get('seeds',[0]))*self.manifest.get('repeats',1)
                while child.poll() is None:
                    if self.stop_requested():
                        raise KeyboardInterrupt
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(command, episode_budget*len(self.manifest.get('seeds',[0]))*self.manifest.get('repeats',1))
                    self.pause(2)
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
                        'batch_dir': (str(dest) if self.manifest.get('output_layout_version')==2 else
                                      str(reports[-1].parent) if reports else None),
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
        return {'base_url': f'http://127.0.0.1:{getattr(self, "judge_port", 18003)}/v1', 'model': self.manifest['judge_model'],
                'temperature': .5, 'timeout': 600}

    def evaluate_task(self, task):
        rows = []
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
                if self.stop_requested(): raise KeyboardInterrupt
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
        return rows

    def run(self):
        try:
            for index, task in enumerate(self.manifest['tasks']):
                self.state['completed_tasks'] = index
                self.collect(task)
            self.shutdown()
            if getattr(self.args, 'collect_only', False):
                self.update('collected', completed_tasks=len(self.manifest['tasks']))
                return
            self.start_service('judge')
            rows = []
            for task in self.manifest['tasks']:
                rows.extend(self.evaluate_task(task))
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
            self.release_gpu()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--time-mode',choices=['realtime','synchronous'],default='realtime')
    parser.add_argument('--run-dir', type=Path, required=True, help='Local disk runtime directory; NFS is rejected')
    parser.add_argument('--archive-dir',type=Path,help='Optional archive destination, copied after services stop')
    parser.add_argument('--archive-timeout',type=float,default=300.,help='Bounded archive deadline; local files are always retained')
    parser.add_argument('--actor-model', default='/public1/zed/Qwen3.5-9B-General-Game-Stage3')
    parser.add_argument('--judge-model', default='/public1/gagent/models/Qwen3.5-9B-General-Game')
    parser.add_argument('--reserve-gib', type=float, default=8.)
    parser.add_argument('--difficulty',choices=['simple','hard','compositional'])
    parser.add_argument('--tasks-file',type=Path,help='Curated JSON with tasks[{task,category,reason}]')
    parser.add_argument('--seeds',type=int,nargs='+')
    parser.add_argument('--repeats',type=int)
    parser.add_argument('--game-timeout',type=float)
    parser.add_argument('--wall-timeout',type=float)
    parser.add_argument('--setup-timeout',type=float)
    parser.add_argument('--video-timeout',type=float,help='Video encoding and validation budget (default 300 seconds)')
    parser.add_argument('--gpus', nargs='+', type=int, help='Host GPU indices; independent services and task workers')
    parser.add_argument('--port-base', type=int, default=18100, help='Two ports per GPU worker')
    parser.add_argument('--cpu-threads', type=int, default=2, help='CPU/render threads per parallel worker')
    parser.add_argument('--collect-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true', help='Print plan without files, GPUs, or model calls')
    args = parser.parse_args(argv)
    from b0_parallel import worker_specs, describe_plan, ParallelRunner
    try:
        if args.gpus is not None: worker_specs(args.gpus, args.port_base)
        budgets = [v for v in (args.game_timeout,args.wall_timeout,args.setup_timeout,args.video_timeout,args.reserve_gib,args.archive_timeout) if v is not None]
        if any(not math.isfinite(v) or v<=0 for v in budgets):
            raise ValueError('budgets and reserve-gib must be finite and positive')
        if args.cpu_threads < 1:
            raise ValueError('cpu-threads and reserve-gib must be positive')
        if args.dry_run:
            print(json.dumps(describe_plan(args),ensure_ascii=False,indent=2))
            return 0
        from b0_storage import require_local_directory
        require_local_directory(args.run_dir)
    except ValueError as exc:
        parser.error(str(exc))
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / 'suite.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # A prior supervisor may have exited while its NFS copier remained in
        # kernel I/O. Do not mutate that copier's source until its lock is free.
        with (args.run_dir / 'archive.lock').open('a') as archive_lock:
            fcntl.flock(archive_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        suite = Suite(args)
        if args.gpus is None:
            code=suite.run() or 0
        else:
            code=ParallelRunner(suite, args.gpus, args.port_base).run()
        # Both execution paths release services/GPU leases in their finally.
        if args.archive_dir is not None:
            from b0_storage import archive_run
            result=archive_run(args.run_dir,args.archive_dir,timeout=args.archive_timeout)
            print(json.dumps(result,ensure_ascii=False),flush=True)
            if result['status']!='archived' and code==0: code=1
        return code


if __name__ == '__main__':
    raise SystemExit(main())
