"""Independent single-GPU workers for the existing MCU suite (no model sharding)."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import copy
from datetime import datetime
import json
from pathlib import Path
import queue
import shutil
import threading


def worker_specs(gpus, port_base):
    values = [str(int(gpu)) for gpu in gpus]
    if not values or len(set(values)) != len(values) or any(int(gpu) < 0 for gpu in values):
        raise ValueError('gpus must be distinct nonnegative host GPU indices')
    if port_base < 1024 or port_base + 2*len(values)-1 > 65535:
        raise ValueError('worker ports must be within 1024..65535')
    return [dict(gpu=gpu, worker_id=f'gpu_{gpu}', actor_port=port_base+2*i,
                 judge_port=port_base+2*i+1) for i,gpu in enumerate(values)]


def describe_plan(args):
    # No Suite construction: a dry run must not create snapshots or lock files.
    from run_b0_suite import discover_tasks, select_tasks
    manifest_path = args.run_dir / 'suite_manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('time_mode','synchronous') != getattr(args,'time_mode','synchronous'):
            raise ValueError('resume time mode differs from frozen manifest')
        for key in ('seeds','repeats'):
            requested = getattr(args,key,None)
            recorded = manifest.get(key,'legacy' if key=='action_mapping' else None)
            if requested is not None and requested != recorded:
                raise ValueError(f'resume {key} differs from frozen manifest')
        for arg,field in [('game_timeout','game_seconds'),('wall_timeout','wall_seconds'),('setup_timeout','setup_seconds'),('video_timeout','video_seconds')]:
            requested = getattr(args,arg,None)
            if requested is not None and requested != manifest.get(field,300 if field=='video_seconds' else None):
                raise ValueError(f'resume {field} differs from frozen manifest')
        if args.tasks_file and args.tasks_file.read_bytes() != (args.run_dir/'task_selection.json').read_bytes():
            raise ValueError('resume task selection differs from frozen snapshot')
        if args.difficulty and any(task['difficulty']!=args.difficulty for task in manifest['tasks']):
            raise ValueError('resume difficulty differs from frozen manifest')
        tasks = manifest['tasks']; seeds = manifest['seeds']; repeats = manifest['repeats']
        mapping = manifest.get('action_mapping','legacy')
        if mapping != 'v2': raise ValueError('legacy action mapping cannot resume with fixed v2; use a new run-dir')
    else:
        selection = json.loads(args.tasks_file.read_text()) if args.tasks_file else None
        tasks = select_tasks(discover_tasks(),args.difficulty,
                             [row['task'] for row in selection['tasks']] if selection else None)
        seeds = args.seeds or [0]; repeats = args.repeats if args.repeats is not None else 1
        mapping = 'v2'
    if not tasks or len(set(seeds)) != len(seeds) or repeats < 1:
        raise ValueError('invalid task selection, seeds or repeats')
    workers = worker_specs(args.gpus,args.port_base) if args.gpus is not None else [
        dict(gpu='auto',actor_port=18002,judge_port=18003)]
    return dict(run_dir=str(args.run_dir.resolve()),tasks=[task['key'] for task in tasks],
                seeds=seeds,repeats=repeats,planned_episodes=len(tasks)*len(seeds)*repeats,
                action_mapping=mapping,time_mode=getattr(args,'time_mode','synchronous'),
                workers=workers,collect_only=args.collect_only,
                scheduling='dynamic task queue; seeds within each task are serial')


class ParallelRunner:
    def __init__(self, coordinator, gpus, port_base, *, worker_factory=None):
        self.suite = coordinator
        self.specs = worker_specs(gpus,port_base)
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.rows = []
        self.workers = []
        factory = worker_factory or type(coordinator)
        for spec in self.specs:
            args = copy(coordinator.args)
            args.run_dir = coordinator.root
            args.stop_event = self.stop
            for key,value in spec.items(): setattr(args,key,value)
            self.workers.append(factory(args))

    def save(self, name, value):
        from run_b0_suite import save
        save(self.suite.root / name,value)

    def _summary(self):
        from run_b0_suite import rating
        tasks = self.suite.manifest['tasks']
        order = {task['key']:index for index,task in enumerate(tasks)}
        rows = sorted(self.rows,key=lambda row:(order[row['task_name']],row.get('video','')))
        summary = rating.aggregate_ratings(rows)
        planned = self.suite.manifest['planned_episodes']
        summary.update(planned_episodes=planned,results=rows,
                       missing_episode_videos=max(0,planned-sum('video' in row for row in rows)),
                       judge_quality=self.suite.manifest['judge_quality'],workers=self.specs)
        summary['by_difficulty'] = {level:rating.aggregate_ratings([
            row for row in rows if row['task_name'].startswith(level+'/')])
            for level in ('simple','hard','compositional')}
        summary['collection_counts'] = self._collection_counts()
        return summary

    def _collection_counts(self):
        counts = Counter()
        for task in self.suite.manifest['tasks']:
            if 'destination' not in task: continue
            path = Path(task['destination'])/'collection.json'
            if path.exists(): counts[json.loads(path.read_text())['status']] += 1
        return dict(counts)

    def _phase(self, phase, tasks):
        pending = queue.Queue()
        for task in tasks: pending.put(task)
        completed = 0
        def lane(worker):
            nonlocal completed
            try:
                while not self.stop.is_set():
                    if (self.suite.root/'STOP').exists(): raise KeyboardInterrupt
                    if pending.empty(): break
                    # Busy cards wait before claiming a task. Other cards can drain
                    # the entire queue; a busy worker then leaves without stalling it.
                    if worker.wait_resources(work_pending=lambda: not pending.empty()) is False: break
                    try: task = pending.get_nowait()
                    except queue.Empty: break
                    if phase=='collecting':
                        worker.collect(task)
                        results = []
                    else:
                        results = worker.evaluate_task(task)
                    with self.lock:
                        completed += 1
                        self.rows.extend(results)
                        if phase=='evaluating': self.save('suite_evaluation.json',self._summary())
                        self.suite.update(phase,completed_tasks=completed,phase_tasks=len(tasks),
                                          last_completed_task=task['key'],workers=self.specs)
                worker.update('idle',phase=phase)
            except BaseException:
                self.stop.set()
                raise
            finally:
                worker.shutdown()
        pool = ThreadPoolExecutor(max_workers=len(self.workers),thread_name_prefix='b0-gpu')
        futures = []
        interrupted = None
        try:
            for worker in self.workers: futures.append(pool.submit(lane,worker))
            for future in as_completed(futures): future.result()
        except BaseException as exc:
            self.stop.set()
            interrupted = exc
        finally:
            pool.shutdown(wait=True,cancel_futures=True)
        # A failing lane cancels its peers. Inspect every completed future so a
        # peer's cooperative KeyboardInterrupt cannot hide the original failure.
        for future in futures:
            if future.cancelled(): continue
            error = future.exception()
            if error is not None and not isinstance(error, KeyboardInterrupt):
                raise error
        if interrupted is not None:
            raise interrupted

    def run(self):
        try:
            if (self.suite.root/'STOP').exists(): raise KeyboardInterrupt
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            deployment = self.suite.root/'deployments'/stamp
            deployment.mkdir(parents=True)
            shutil.copy2(__file__,deployment/'parallel_launcher.py')
            self.save(f'deployments/{stamp}/config.json',dict(workers=self.specs,
                cpu_threads=getattr(self.suite.args,'cpu_threads',2),
                collect_only=getattr(self.suite.args,'collect_only',False)))
            tasks = self.suite.manifest['tasks']
            from run_b0_suite import collection_pending
            pending = [task for task in tasks if collection_pending(task)]
            self.suite.update('collecting',workers=self.specs,completed_tasks=0,phase_tasks=len(pending))
            self._phase('collecting',pending)
            self.save('collection_summary.json',dict(planned_episodes=self.suite.manifest['planned_episodes'],
                      collection_counts=self._collection_counts(),workers=self.specs))
            if getattr(self.suite.args,'collect_only',False):
                errors = self._collection_counts().get('collection_error',0)
                self.suite.update('collected_with_errors' if errors else 'collected',completed_tasks=len(tasks))
                return 1 if errors else 0
            self.suite.update('evaluating',workers=self.specs,completed_tasks=0,phase_tasks=len(tasks))
            self._phase('evaluating',tasks)
            summary = self._summary()
            self.save('suite_evaluation.json',summary)
            errors = (any(row['status'] != 'rated' for row in self.rows) or summary['missing_episode_videos']
                      or summary['collection_counts'].get('collection_error',0))
            self.suite.update('completed_with_errors' if errors else 'completed',completed_tasks=len(tasks))
            return 1 if errors else 0
        except KeyboardInterrupt:
            self.stop.set()
            self.suite.update('stopped',detail='delete STOP and rerun the same run-dir to resume')
            return 130
        except Exception as exc:
            self.stop.set()
            self.suite.update('error',error=str(exc))
            raise
        finally:
            self.stop.set()
            for worker in self.workers:
                worker.shutdown()
                worker.release_gpu()
                if hasattr(worker,'http'): worker.http.close()
