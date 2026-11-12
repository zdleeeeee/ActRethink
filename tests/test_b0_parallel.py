"""Concurrency and isolation contracts without loading GPU models or Minecraft."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_b0_suite as suite_module


class Tests(unittest.TestCase):
    def test_dry_run_has_unique_ports_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'new'
            command=[sys.executable,str(ROOT/'scripts/run_b0_suite.py'),'--run-dir',str(root),
                     '--gpus','0','2','--port-base','18200','--difficulty','simple',
                     '--tasks-file',str(ROOT/'scripts/b0_simple30.json'),
                     '--seeds','0','1','2','--repeats','1','--dry-run']
            result=subprocess.run(command,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            plan=json.loads(result.stdout)
            self.assertEqual(plan['planned_episodes'],90)
            self.assertEqual([(w['gpu'],w['actor_port'],w['judge_port']) for w in plan['workers']],
                             [('0',18200,18201),('2',18202,18203)])
            self.assertFalse(root.exists())

    def test_worker_ports_logs_and_gpu_selection_are_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(run_dir=Path(tmp),actor_model='actor',judge_model='judge',
                difficulty='simple',tasks_file=ROOT/'scripts/b0_simple30.json',seeds=[0],repeats=1,
                action_mapping='v2',gpu='2',worker_id='gpu_2',actor_port=18202,judge_port=18203)
            suite=suite_module.Suite(args)
            self.assertEqual(suite.env['MODEL_API_URL'],'http://127.0.0.1:18202/v1/chat/completions')
            self.assertEqual(suite.judge_config()['base_url'],'http://127.0.0.1:18203/v1')
            suite.update('test')
            self.assertTrue((Path(tmp)/'workers/gpu_2/status.json').exists())
            self.assertFalse((Path(tmp)/'status.json').exists())

    def test_smoke_budgets_are_frozen_and_rejected_on_resume_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(run_dir=Path(tmp),actor_model='actor',judge_model='judge',
                difficulty='simple',tasks_file=ROOT/'scripts/b0_simple30.json',seeds=[0],repeats=1,
                action_mapping='v2',game_timeout=.4,wall_timeout=120.,setup_timeout=180.)
            suite=suite_module.Suite(args)
            self.assertEqual(suite.manifest['game_seconds'],.4)
            self.assertEqual(suite.manifest['wall_seconds'],120.)
            args.game_timeout=.8
            with self.assertRaisesRegex(ValueError,'game_seconds'):suite_module.Suite(args)
            args.game_timeout=.4
            args.video_timeout=120.
            with self.assertRaisesRegex(ValueError,'video_seconds'):suite_module.Suite(args)

    def test_evaluation_uses_the_worker_judge_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(run_dir=Path(tmp),actor_model='actor',judge_model='judge',
                difficulty='simple',tasks_file=ROOT/'scripts/b0_simple30.json',seeds=[0],repeats=1,
                action_mapping='v2',gpu='2',worker_id='gpu_2',actor_port=18202,judge_port=18203)
            worker=suite_module.Suite(args)
            task=worker.manifest['tasks'][0];dest=Path(task['destination'])
            video=dest/'seed_0/repeat_000/video/episode_1.mp4'
            video.parent.mkdir(parents=True);video.touch()
            (dest/'collection.json').write_text(json.dumps({'batch_dir':str(dest),'status':'collected'}))
            worker.wait_resources=Mock();worker.start_service=Mock()
            result={'status':'rated','video':str(video),'scores':{dim:5. for dim in suite_module.rating.DIMENSIONS}}
            with patch.object(suite_module.rating,'evaluate_video',return_value=result) as evaluate:
                rows=worker.evaluate_task(task)
            self.assertEqual(evaluate.call_args.kwargs['config']['base_url'],'http://127.0.0.1:18203/v1')
            self.assertEqual(rows[0]['task_name'],task['key'])
            worker.start_service.assert_called_once_with('judge')

    def test_gpu_lock_prevents_two_workers_claiming_same_card(self):
        with tempfile.TemporaryDirectory() as tmp:
            first=suite_module.GpuLease('0',Path(tmp))
            second=suite_module.GpuLease('0',Path(tmp))
            try:
                self.assertTrue(first.acquire())
                self.assertFalse(second.acquire())
                first.close()
                self.assertTrue(second.acquire())
            finally:
                first.close(); second.close()

    def test_parallel_tasks_are_claimed_once_and_results_aggregated(self):
        from b0_parallel import ParallelRunner
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); barrier=threading.Barrier(2)
            calls=[]; lock=threading.Lock()
            class Worker:
                def __init__(self,args): self.args=args; self.state={}; self.shutdown=Mock(); self.release_gpu=Mock()
                def wait_resources(self, **kwargs): return True
                def collect(self,task):
                    if task['key'] in ('simple/0','simple/1'): barrier.wait(timeout=3)
                    with lock: calls.append((self.args.gpu,task['key']))
                def evaluate_task(self,task): return [{'status':'rated','task_name':task['key'],'scores':{dim:5. for dim in suite_module.rating.DIMENSIONS}}]
                def update(self,*a,**kw): pass
            coordinator=SimpleNamespace(root=root,args=SimpleNamespace(),manifest={
                'tasks':[{'key':f'simple/{i}'} for i in range(6)],'planned_episodes':6,
                'judge_quality':'exploratory'},update=Mock())
            runner=ParallelRunner(coordinator,['0','1'],18200,worker_factory=Worker)
            runner.run()
            self.assertEqual(sorted(t for _,t in calls),[f'simple/{i}' for i in range(6)])
            self.assertEqual({g for g,_ in calls},{'0','1'})
            report=json.loads((root/'suite_evaluation.json').read_text())
            self.assertEqual(len(report['results']),6)
            for worker in runner.workers:
                worker.shutdown.assert_called()
                worker.release_gpu.assert_called()

class LifecycleTests(unittest.TestCase):
    def coordinator(self,root,**options):
        return SimpleNamespace(root=root,args=SimpleNamespace(**options),manifest={
            'tasks':[{'key':f'simple/{i}','destination':str(root/f'task_{i}')} for i in range(4)],
            'planned_episodes':4,'judge_quality':'exploratory'},update=Mock())

    def test_resume_skips_completed_tasks_and_collect_only_never_loads_judge(self):
        from b0_parallel import ParallelRunner
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); coordinator=self.coordinator(root,collect_only=True)
            existing=root/'task_0'; existing.mkdir(); (existing/'collection.json').write_text('{"status":"collected"}')
            calls=[]
            class Worker:
                def __init__(self,args): self.args=args; self.shutdown=Mock(); self.release_gpu=Mock()
                def wait_resources(self,**kwargs): return True
                def collect(self,task):
                    calls.append(task['key'])
                    dest=Path(task['destination']);dest.mkdir()
                    (dest/'collection.json').write_text('{"status":"collected"}')
                def evaluate_task(self,task): raise AssertionError('judge must not run')
                def update(self,*args,**kwargs): pass
            runner=ParallelRunner(coordinator,['0','1'],18200,worker_factory=Worker)
            self.assertEqual(runner.run(),0)
            self.assertEqual(sorted(calls),['simple/1','simple/2','simple/3'])
            calls.clear()
            runner=ParallelRunner(coordinator,['2'],18300,worker_factory=Worker)
            self.assertEqual(runner.run(),0)
            self.assertEqual(calls,[])
            self.assertEqual(len(list((root/'deployments').iterdir())),2)

    def test_resume_queues_terminal_tasks_with_missing_pairs(self):
        from b0_parallel import ParallelRunner
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);coordinator=self.coordinator(root,collect_only=True)
            coordinator.manifest['tasks']=coordinator.manifest['tasks'][:1]
            dest=root/'task_0';dest.mkdir()
            (dest/'collection.json').write_text(json.dumps({'status':'collection_error','missing_pairs':[[0,0]]}))
            calls=[]
            class Worker:
                def __init__(self,args): self.shutdown=Mock();self.release_gpu=Mock()
                def wait_resources(self,**kwargs): return True
                def collect(self,task):
                    calls.append(task['key'])
                    (dest/'collection.json').write_text('{"status":"collected"}')
                def update(self,*args,**kwargs): pass
            runner=ParallelRunner(coordinator,['0'],18200,worker_factory=Worker)
            self.assertEqual(runner.run(),0)
            self.assertEqual(calls,['simple/0'])

    def test_failure_cleans_workers_and_propagates_error(self):
        from b0_parallel import ParallelRunner
        with tempfile.TemporaryDirectory() as tmp:
            coordinator=self.coordinator(Path(tmp),collect_only=True)
            class Worker:
                def __init__(self,args): self.shutdown=Mock(); self.release_gpu=Mock()
                def wait_resources(self,**kwargs): return True
                def collect(self,task): raise RuntimeError('isolated worker failed')
                def update(self,*a,**kw): pass
            runner=ParallelRunner(coordinator,['0','1'],18200,worker_factory=Worker)
            with self.assertRaisesRegex(RuntimeError,'isolated worker failed'): runner.run()
            self.assertTrue(runner.stop.is_set())
            for worker in runner.workers:
                worker.shutdown.assert_called();worker.release_gpu.assert_called()
            self.assertEqual(coordinator.update.call_args.args[0],'error')

    def test_worker_error_wins_over_peer_cooperative_interrupt(self):
        from b0_parallel import ParallelRunner
        with tempfile.TemporaryDirectory() as tmp:
            coordinator=self.coordinator(Path(tmp),collect_only=True)
            barrier=threading.Barrier(2)
            class Worker:
                def __init__(self,args): self.args=args; self.shutdown=Mock(); self.release_gpu=Mock()
                def wait_resources(self,**kwargs):
                    barrier.wait(timeout=3)
                    if self.args.gpu=='1':
                        self.args.stop_event.wait(timeout=3)
                        raise KeyboardInterrupt
                    return True
                def collect(self,task): raise RuntimeError('original model failure')
                def update(self,*a,**kw): pass
            runner=ParallelRunner(coordinator,['0','1'],18200,worker_factory=Worker)
            # Force the cancelled peer to be observed before the failed worker.
            with patch('b0_parallel.as_completed',side_effect=lambda futures:iter(reversed(futures))):
                with self.assertRaisesRegex(RuntimeError,'original model failure'):runner.run()
            self.assertEqual(coordinator.update.call_args.args[0],'error')

    def test_stop_file_does_not_start_work(self):
        from b0_parallel import ParallelRunner
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'STOP').touch()
            coordinator=self.coordinator(root)
            worker=Mock()
            runner=ParallelRunner(coordinator,['0'],18200,worker_factory=lambda args:worker)
            self.assertEqual(runner.run(),130)
            worker.collect.assert_not_called();worker.evaluate_task.assert_not_called()
            worker.shutdown.assert_called();worker.release_gpu.assert_called()

    def test_busy_pinned_gpu_never_steals_idle_card_or_claims_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(run_dir=Path(tmp),actor_model='actor',judge_model='judge',
                difficulty='simple',tasks_file=ROOT/'scripts/b0_simple30.json',seeds=[0],repeats=1,
                action_mapping='v2',gpu='2',worker_id='gpu_2',reserve_gib=.01)
            worker=suite_module.Suite(args)
            pending=[True]
            def drain(seconds): pending[0]=False
            csv='0, 0, 40960, 0\n2, 35000, 40960, 50'
            with patch.object(suite_module.subprocess,'run',return_value=SimpleNamespace(returncode=0,stdout=csv)), \
                 patch.object(worker,'pause',side_effect=drain):
                self.assertFalse(worker.wait_resources(work_pending=lambda:pending[0]))
            self.assertIsNone(worker.gpu)
            self.assertIsNone(worker.gpu_lease)

    def test_invalid_gpu_or_port_plan_is_rejected(self):
        from b0_parallel import worker_specs
        for gpus,base in [([0,0],18100),([-1],18100),([],18100),([0,1],65534),([0],80)]:
            with self.subTest(gpus=gpus,base=base), self.assertRaises(ValueError):worker_specs(gpus,base)

if __name__=='__main__': unittest.main()
