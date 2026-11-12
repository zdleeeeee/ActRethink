import json
import os
import time
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'evaluation-main'))
from eval.minecraft.run_batch import run_worker, summarize, main
class Tests(unittest.TestCase):
    def test_setup_timeout_terminates_worker(self):
        with tempfile.TemporaryDirectory() as d:
            result=run_worker([sys.executable,'-c','import time; time.sleep(10)'],Path(d),.2,1.,grace=.2)
            self.assertEqual(result['watchdog_reason'],'setup_timeout')
            self.assertIsNotNone(result['returncode'])
    def test_wall_timeout_after_start(self):
        with tempfile.TemporaryDirectory() as d:
            code="import pathlib,time,json;pathlib.Path('episode_started.json').write_text(json.dumps({'monotonic':time.monotonic()}));time.sleep(10)"
            result=run_worker([sys.executable,'-c',code],Path(d),2.,.2,grace=.2,cwd=d)
            self.assertEqual(result['watchdog_reason'],'wall_timeout')
    def test_normal_process(self):
        with tempfile.TemporaryDirectory() as d:
            result=run_worker([sys.executable,'-c','pass'],Path(d),2.,1.,grace=.2)
            self.assertEqual(result['returncode'],0);self.assertIsNone(result['watchdog_reason'])
    def test_finished_episode_has_separate_cleanup_budget(self):
        with tempfile.TemporaryDirectory() as d:
            code="import pathlib,time,json; p=pathlib.Path; p('episode_started.json').write_text(json.dumps({'monotonic':time.monotonic()})); p('episode_finished.json').write_text(json.dumps({'monotonic':time.monotonic()})); time.sleep(.35)"
            result=run_worker([sys.executable,'-c',code],Path(d),2.,.15,grace=.8,cwd=d)
            self.assertIsNone(result['watchdog_reason'])
            self.assertEqual(result['returncode'],0)
    def test_saving_video_has_its_own_budget(self):
        with tempfile.TemporaryDirectory() as d:
            code="import pathlib,time,json; p=pathlib.Path; p('episode_started.json').write_text(json.dumps({'monotonic':time.monotonic()})); p('episode_finished.json').write_text(json.dumps({'monotonic':time.monotonic()})); time.sleep(.4); p('video_saved.json').write_text(json.dumps({'monotonic':time.monotonic()}))"
            result=run_worker([sys.executable,'-c',code],Path(d),2.,.1,grace=.15,cwd=d)
            self.assertIsNone(result['watchdog_reason'])
            self.assertEqual(result['returncode'],0)
            self.assertTrue((Path(d)/'video_saved.json').exists())

    def test_video_timeout_and_cleanup_timeout_are_distinct(self):
        for saved,want in [(False,'video_timeout'),(True,'cleanup_timeout')]:
            with self.subTest(saved=saved),tempfile.TemporaryDirectory() as d:
                code="import pathlib,time,json; p=pathlib.Path; p('episode_started.json').write_text(json.dumps({'monotonic':time.monotonic()})); p('episode_finished.json').write_text(json.dumps({'monotonic':time.monotonic()})); "
                if saved:code+="p('video_saved.json').write_text(json.dumps({'monotonic':time.monotonic()})); "
                code+="time.sleep(10)"
                result=run_worker([sys.executable,'-c',code],Path(d),2.,1.,.2,grace=.15,cwd=d)
                self.assertEqual(result['watchdog_reason'],want)

    def test_orphaned_child_is_cleaned_after_leader_exit(self):
        with tempfile.TemporaryDirectory() as d:
            child="import signal,time; signal.signal(signal.SIGINT,signal.SIG_IGN); time.sleep(30)"
            code="import subprocess,sys,pathlib,time; p=subprocess.Popen([sys.executable,'-c',"+repr(child)+"]); pathlib.Path('child.pid').write_text(str(p.pid)); time.sleep(.15)"
            run_worker([sys.executable,'-c',code],Path(d),2.,1.,grace=.15,cwd=d)
            pid=int((Path(d)/'child.pid').read_text())
            try:
                stat=Path(f'/proc/{pid}/stat')
                self.assertTrue(not stat.exists() or stat.read_text().split(')')[1].strip().startswith('Z'))
            finally:
                try: os.kill(pid,9)
                except ProcessLookupError: pass
    def test_cleanup_timeout_preserves_scored_success_and_aborts(self):
        def worker(command,root,*args):
            ep=root/'trial';ep.mkdir(parents=True)
            (ep/'episode_finished.json').write_text(json.dumps({'task_outcome':{'status':'success','reason':'required_stat_delta'}}))
            (ep/'initial_state.json').write_text(json.dumps({'passed':True}))
            return {'watchdog_reason':'cleanup_timeout','returncode':-9}
        with tempfile.TemporaryDirectory() as d, patch('eval.minecraft.run_batch.run_worker',worker):
            task=Path(__file__).resolve().parents[1]/'tasks/minecraft/combat_zombie_fixed.yaml'
            result=main(['--task-config',str(task),'--output-dir',d,'--repeats','3','--evaluation-mode','native'])
            report=json.loads(next(Path(d).glob('*/report.json')).read_text())
            self.assertEqual(result,1)
            self.assertEqual(report['counts'],{'success':1})
            self.assertTrue(report['aborted'])
            self.assertEqual(report['runtime_error_episodes'],1)
    def test_v2_worker_command_and_resume_reject_protocol_change(self):
        def worker(command, root, *args):
            self.assertNotIn('--action-mapping', command)
            root.mkdir(parents=True)
            (root/'report.json').write_text(json.dumps({'status':'completed',
                'task_outcome':{'status':'unscored','reason':'game_budget_exhausted'}}))
            return {'watchdog_reason':None,'returncode':0}
        with tempfile.TemporaryDirectory() as tmp, patch('eval.minecraft.run_batch.run_worker',worker):
            task=Path(__file__).resolve().parents[1]/'tasks/minecraft/combat_zombie_fixed.yaml'
            args=['--task-config',str(task),'--output-dir',tmp,'--direct-output',
                  '--repeats','1']
            self.assertEqual(main(args),0)
            self.assertEqual(json.loads((Path(tmp)/'batch_config.json').read_text())['action_mapping'],'v2')
            config=Path(tmp)/'batch_config.json'
            legacy=json.loads(config.read_text());legacy.pop('action_mapping');config.write_text(json.dumps(legacy))
            with self.assertRaises(SystemExit): main(args+['--resume'])

    def test_resume_records_partial_episode_then_continues_other_seeds(self):
        task=Path(__file__).resolve().parents[1]/'tasks/minecraft/combat_zombie_fixed.yaml'
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            args=['--task-config',str(task),'--output-dir',tmp,'--direct-output',
                  '--repeats','1','--seeds','0','1','2']
            def crash(command, episode, *unused):
                episode.mkdir(parents=True)
                (episode/'execution.jsonl').write_text('original evidence')
                raise KeyboardInterrupt
            with patch('eval.minecraft.run_batch.run_worker',crash):
                with self.assertRaises(KeyboardInterrupt): main(args)
            with patch('eval.minecraft.run_batch.run_worker') as worker:
                self.assertEqual(main(args+['--resume']),1)
                worker.assert_not_called()  # Caller must reset the actor first.
            rows=[json.loads(line) for line in (root/'episodes.jsonl').read_text().splitlines()]
            self.assertEqual(rows[0]['runtime_status'],'interrupted')
            self.assertEqual(rows[0]['reason'],'unrecorded_interruption')
            self.assertEqual((root/'seed_0/repeat_000/execution.jsonl').read_text(),'original evidence')
            def completed(command, episode, *unused):
                episode.mkdir(parents=True)
                (episode/'report.json').write_text(json.dumps({'status':'completed',
                    'task_outcome':{'status':'unscored','reason':'game_budget_exhausted'}}))
                return {'returncode':0,'watchdog_reason':None}
            with patch('eval.minecraft.run_batch.run_worker',completed):
                self.assertEqual(main(args+['--resume']),0)
            rows=[json.loads(line) for line in (root/'episodes.jsonl').read_text().splitlines()]
            self.assertEqual([row['seed'] for row in rows],[0,1,2])

    def test_summary_excludes_invalid_and_errors(self):
        rows=[{'task_status':s,'initial_passed':s not in ('error','invalid_initial_state')}
              for s in ['success','failure','timeout','error','invalid_initial_state']]
        s=summarize(rows)
        self.assertEqual(s['scored_episodes'],3)
        self.assertAlmostEqual(s['success_rate'],1/3)
        self.assertEqual(s['initial_valid_episodes'],3)
if __name__=='__main__':unittest.main()
