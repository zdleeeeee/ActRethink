import importlib.util
from pathlib import Path
import tempfile
import unittest
import json
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


class Tests(unittest.TestCase):
    def test_curated_simple30_is_unique_has_official_rubrics_and_ninety_episodes(self):
        mod=self.module()
        selected=json.loads((ROOT/'scripts/b0_simple30.json').read_text())
        names=[row['task'] for row in selected['tasks']]
        self.assertEqual(len(names),30)
        self.assertEqual(len(set(names)),30)
        tasks=mod.select_tasks(mod.discover_tasks(), 'simple', names)
        self.assertEqual(len(tasks)*len([0,1,2]),90)
        self.assertTrue(all(t['criteria_source'] for t in tasks))
        self.assertEqual([t['task_id'] for t in tasks],names)
        with self.assertRaises(ValueError):mod.select_tasks(mod.discover_tasks(),'simple',['not_a_task'])

    def test_three_seed_collection_continues_after_each_aborted_batch(self):
        mod=self.module()
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)
            suite=mod.Suite.__new__(mod.Suite)
            suite.manifest={'output_layout_version':2,'seeds':[0,1,2],'repeats':1}
            suite.shutdown=Mock();suite.update=Mock()
            calls=[]
            def once(task):
                seed=len(calls);calls.append(seed)
                with (dest/'episodes.jsonl').open('a') as log:
                    log.write(json.dumps({'seed':seed,'repeat':0,'runtime_status':'completed','reason':'cleanup_timeout'})+'\n')
                return {'returncode':1,'batch_dir':str(dest),'report':{'aborted':True},'status':'collection_error'}
            suite._collect_once=once
            suite.collect({'destination':str(dest),'key':'simple/collect_dirt'})
            self.assertEqual(calls,[0,1,2])
            record=json.loads((dest/'collection.json').read_text())
            self.assertEqual(record['attempted_episodes'],3)
            self.assertEqual(record['missing_pairs'],[])
            self.assertEqual(record['status'],'collection_error')

    def test_manifest_freezes_thirty_tasks_and_three_seeds(self):
        from types import SimpleNamespace
        mod=self.module()
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(run_dir=Path(tmp),actor_model='actor',judge_model='judge',
                difficulty='simple',tasks_file=ROOT/'scripts/b0_simple30.json',seeds=[0,1,2],repeats=1)
            suite=mod.Suite(args)
            self.assertEqual(suite.manifest['planned_episodes'],90)
            self.assertEqual(len(suite.manifest['tasks']),30)
            self.assertEqual(suite.manifest['seeds'],[0,1,2])
            self.assertTrue((Path(tmp)/'task_selection.json').exists())

    def test_v2_manifest_is_frozen_and_cannot_resume_as_legacy(self):
        from types import SimpleNamespace
        mod=self.module()
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(run_dir=Path(tmp),actor_model='actor',judge_model='judge',
                difficulty='simple',tasks_file=ROOT/'scripts/b0_simple30.json',seeds=[0,1,2],repeats=1,
                action_mapping='v2')
            suite=mod.Suite(args)
            self.assertEqual(suite.manifest['action_mapping'],'v2')
            args.action_mapping='legacy'
            with self.assertRaisesRegex(ValueError,'action mapping'):
                mod.Suite(args)

    def test_suite_collect_uses_flat_output_and_reports_it(self):
        mod=self.module()
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'simple/000_collect_dirt';dest.mkdir(parents=True)
            suite=mod.Suite.__new__(mod.Suite)
            suite.root=Path(tmp);suite.manifest={'output_layout_version':2,'action_mapping':'v2'};suite.env={}
            suite.wait_resources=Mock();suite.start_service=Mock();suite.update=Mock();suite.shutdown=Mock()
            def child(command,**kwargs):
                self.assertIn('--direct-output',command)
                self.assertEqual(command[command.index('--action-mapping')+1],'v2')
                self.assertEqual(Path(command[command.index('--output-dir')+1]),dest)
                (dest/'report.json').write_text(json.dumps({'aborted':False}))
                return Mock(returncode=0,poll=Mock(return_value=0))
            with patch.object(mod.subprocess,'Popen',side_effect=child):
                suite.collect({'destination':str(dest),'key':'simple/collect_dirt'})
            collection=json.loads((dest/'collection.json').read_text())
            self.assertEqual(collection['batch_dir'],str(dest))
            self.assertFalse((dest/'batch').exists())

    def module(self):
        spec = importlib.util.spec_from_file_location('suite', ROOT / 'scripts/run_b0_suite.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_all_configurations_including_missing_rubrics_are_enqueued(self):
        mod = self.module()
        rows = mod.discover_tasks(ROOT)
        self.assertEqual(len(rows), 182)
        self.assertEqual(sum(row['difficulty'] == 'compositional' for row in rows), 17)
        self.assertEqual(sum(row['criteria_source'] is None for row in rows), 20)
        self.assertEqual(len({row['key'] for row in rows}), 182)

    def test_gpu_selection_never_uses_busy_training_cards(self):
        mod = self.module()
        self.assertIsNone(mod.select_gpu('0, 35632, 40960, 0\n1, 35634, 40960, 100'))
        self.assertEqual(mod.select_gpu('0, 35632, 40960, 0\n1, 64, 40960, 0'), '1')

    def test_atomic_status_file(self):
        mod = self.module()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'status.json'
            mod.save(path, {'status': 'waiting_for_gpu'})
            mod.save(path, {'status': 'collecting'})
            self.assertIn('collecting', path.read_text())


if __name__ == '__main__':
    unittest.main()
