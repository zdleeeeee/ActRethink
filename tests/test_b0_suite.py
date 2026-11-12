import importlib.util
from pathlib import Path
import tempfile
import unittest
import json
import sys
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))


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

    def test_resume_reopens_terminal_with_missing_pairs_preserving_old_record(self):
        mod=self.module()
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)
            old={'status':'collection_error','missing_pairs':[[0,0],[1,0]]}
            (dest/'collection.json').write_text(json.dumps(old))
            suite=mod.Suite.__new__(mod.Suite)
            suite.manifest={'output_layout_version':2,'seeds':[0,1],'repeats':1}
            suite.shutdown=Mock();suite.update=Mock()
            def once(task):
                (dest/'episodes.jsonl').write_text(''.join(json.dumps({'seed':seed,'repeat':0,
                    'runtime_status':'completed','reason':'game_budget_exhausted'})+'\n' for seed in [0,1]))
                return {'returncode':0,'batch_dir':str(dest),'status':'collected'}
            suite._collect_once=Mock(side_effect=once)
            suite.collect({'destination':str(dest),'key':'simple/dirt'})
            suite._collect_once.assert_called_once()
            self.assertEqual(json.loads((dest/'collection.json').read_text())['missing_pairs'],[])
            self.assertTrue(list(dest.glob('collection.previous.*.json')))

    def test_partial_episode_without_batch_report_gets_bounded_recovery(self):
        mod=self.module()
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)
            suite=mod.Suite.__new__(mod.Suite)
            suite.manifest={'output_layout_version':2,'seeds':[0,1],'repeats':1}
            suite.shutdown=Mock();suite.update=Mock();calls=[]
            def once(task):
                calls.append(len(calls))
                if len(calls)==1:
                    (dest/'seed_0/repeat_000').mkdir(parents=True)
                    return {'returncode':124,'batch_dir':None,'status':'collection_error'}
                rows=[{'seed':0,'repeat':0,'runtime_status':'interrupted','reason':'unrecorded_interruption'}]
                if len(calls)==3:
                    rows.append({'seed':1,'repeat':0,'runtime_status':'completed','reason':'game_budget_exhausted'})
                (dest/'episodes.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
                return {'returncode':1,'batch_dir':str(dest),'status':'collection_error'}
            suite._collect_once=once
            suite.collect({'destination':str(dest),'key':'simple/dirt'})
            self.assertEqual(len(calls),3)
            self.assertEqual(json.loads((dest/'collection.json').read_text())['missing_pairs'],[])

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
            self.assertEqual(suite.manifest['action_mapping'],'v2')
            self.assertTrue((Path(tmp)/'task_selection.json').exists())

    def test_relocated_manifest_cannot_redirect_runtime_to_original_nfs_path(self):
        from types import SimpleNamespace
        mod=self.module()
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(run_dir=Path(tmp),actor_model='actor',judge_model='judge',
                difficulty='simple',tasks_file=ROOT/'scripts/b0_simple30.json',seeds=[0],repeats=1)
            mod.Suite(args)
            path=Path(tmp)/'suite_manifest.json'
            manifest=json.loads(path.read_text())
            manifest['tasks'][0]['destination']='/public1/old_run/simple/task'
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'outside runtime root'):
                mod.Suite(args)

    def test_v2_manifest_is_frozen_and_cannot_resume_as_legacy(self):
        from types import SimpleNamespace
        mod=self.module()
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(run_dir=Path(tmp),actor_model='actor',judge_model='judge',
                difficulty='simple',tasks_file=ROOT/'scripts/b0_simple30.json',seeds=[0,1,2],repeats=1,
                action_mapping='v2')
            suite=mod.Suite(args)
            self.assertEqual(suite.manifest['action_mapping'],'v2')
            manifest=Path(tmp)/'suite_manifest.json'
            legacy=json.loads(manifest.read_text());legacy.pop('action_mapping');manifest.write_text(json.dumps(legacy))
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
                self.assertNotIn('--action-mapping',command)
                self.assertEqual(command[command.index('--video-timeout')+1],'300')
                self.assertEqual(Path(command[command.index('--output-dir')+1]),dest)
                (dest/'report.json').write_text(json.dumps({'aborted':False}))
                return Mock(returncode=0,poll=Mock(return_value=0))
            with patch.object(mod.subprocess,'Popen',side_effect=child):
                suite.collect({'destination':str(dest),'key':'simple/collect_dirt'})
            collection=json.loads((dest/'collection.json').read_text())
            self.assertEqual(collection['batch_dir'],str(dest))
            self.assertFalse((dest/'batch').exists())
            # An interrupted batch may have committed files/rows but no summary.
            (dest/'report.json').unlink()
            with patch.object(mod.subprocess,'Popen',return_value=Mock(returncode=124,poll=Mock(return_value=124))):
                result=suite._collect_once({'destination':str(dest),'key':'simple/collect_dirt'})
            self.assertEqual(result['batch_dir'],str(dest))

    def test_disconnected_episode_is_archived_and_retried_once(self):
        mod=self.module()
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp); episode=dest/'seed_0/repeat_000';episode.mkdir(parents=True)
            error={'status':'failed','error':'Model API request failed: Connection refused'}
            (episode/'report.json').write_text(json.dumps(error))
            (episode/'execution.jsonl').write_text('original evidence')
            row={'seed':0,'repeat':0,'runtime_status':'failed','reason':'error',
                 'report':str(episode/'report.json')}
            (dest/'episodes.jsonl').write_text(json.dumps(row)+'\n')
            suite=mod.Suite.__new__(mod.Suite);suite.shutdown=Mock();suite.update=Mock()
            self.assertTrue(suite.retry_disconnected_episodes(dest))
            self.assertFalse(episode.exists())
            self.assertEqual((dest/'episodes.jsonl').read_text(),'')
            archived=list((dest/'failed_attempts').glob('*/episode/execution.jsonl'))
            self.assertEqual(len(archived),1)
            self.assertEqual(archived[0].read_text(),'original evidence')
            episode.mkdir(parents=True);(episode/'report.json').write_text(json.dumps(error))
            (dest/'episodes.jsonl').write_text(json.dumps(row)+'\n')
            self.assertFalse(suite.retry_disconnected_episodes(dest))
            self.assertTrue(episode.exists())
            self.assertTrue((dest/'episodes.jsonl').read_text().strip())

    def test_task_failure_and_timeout_are_not_retried(self):
        mod=self.module()
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp);episode=dest/'seed_0/repeat_000';episode.mkdir(parents=True)
            (episode/'report.json').write_text(json.dumps({'status':'completed','error':'Connection refused'}))
            row={'seed':0,'repeat':0,'runtime_status':'completed','report':str(episode/'report.json')}
            (dest/'episodes.jsonl').write_text(json.dumps(row)+'\n')
            suite=mod.Suite.__new__(mod.Suite)
            self.assertFalse(suite.retry_disconnected_episodes(dest))
            self.assertTrue(episode.exists())

    def test_service_port_probe_reuses_time_wait_but_rejects_listener(self):
        import socket
        mod=self.module()
        # A real TCP close leaves the server port in TIME_WAIT on Linux.
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            listener.bind(('127.0.0.1',0));listener.listen()
            port=listener.getsockname()[1]
            with self.assertRaises(OSError):mod.check_service_port(port)
            with socket.create_connection(('127.0.0.1',port)) as client:
                connection,_=listener.accept()
                connection.close()
                self.assertEqual(client.recv(1),b'')
        mod.check_service_port(port)

    def test_suite_freezes_prompt_and_rejects_snapshot_tampering(self):
        from types import SimpleNamespace
        import hashlib
        mod=self.module()
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(run_dir=Path(tmp),actor_model='actor',judge_model='judge',
                difficulty='simple',tasks_file=ROOT/'scripts/b0_simple30.json',seeds=[0],repeats=1)
            suite=mod.Suite(args)
            snapshot=Path(suite.env['MINECRAFT_SYSTEM_PROMPT_FILE'])
            self.assertEqual(snapshot.parent,Path(tmp))
            self.assertEqual(suite.manifest['system_prompt_sha256'],hashlib.sha256(snapshot.read_bytes()).hexdigest())
            snapshot.write_text('changed')
            with self.assertRaisesRegex(ValueError,'prompt snapshot'):mod.Suite(args)

    def test_collection_recovers_connection_error_without_duplicate_seed(self):
        mod=self.module()
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp);suite=mod.Suite.__new__(mod.Suite)
            suite.manifest={'output_layout_version':2,'seeds':[0],'repeats':1}
            suite.shutdown=Mock();suite.update=Mock();attempts=[]
            def once(task):
                attempts.append(1)
                episode=dest/'seed_0/repeat_000';episode.mkdir(parents=True)
                failed=len(attempts)==1
                value={'status':'failed' if failed else 'completed'}
                if failed:value['error']='Model API request failed: Connection refused'
                (episode/'report.json').write_text(json.dumps(value))
                row={'seed':0,'repeat':0,'runtime_status':value['status'],'reason':'error' if failed else 'game_budget_exhausted'}
                with (dest/'episodes.jsonl').open('a') as log:log.write(json.dumps(row)+'\n')
                return {'returncode':1 if failed else 0,'batch_dir':str(dest),'status':'collection_error' if failed else 'collected'}
            suite._collect_once=once
            suite.collect({'destination':str(dest),'key':'simple/use_shield'})
            self.assertEqual(len(attempts),2)
            record=json.loads((dest/'collection.json').read_text())
            self.assertEqual(record['status'],'collected')
            self.assertEqual(record['attempted_episodes'],1)
            self.assertEqual(record['infrastructure_retry_pairs'],['seed_0_repeat_000'])
            self.assertEqual(len((dest/'episodes.jsonl').read_text().splitlines()),1)

    def test_interrupted_archive_transaction_is_reconciled(self):
        mod=self.module()
        for already_moved in (False,True):
            with self.subTest(already_moved=already_moved), tempfile.TemporaryDirectory() as tmp:
                dest=Path(tmp);episode=dest/'seed_0/repeat_000';episode.mkdir(parents=True)
                value={'status':'failed','error':'Model API request failed: Connection refused'}
                (episode/'report.json').write_text(json.dumps(value))
                row={'seed':0,'repeat':0,'runtime_status':'failed'}
                (dest/'episodes.jsonl').write_text(json.dumps(row)+'\n')
                archive=dest/'failed_attempts/seed_0_repeat_000';archive.mkdir(parents=True)
                if already_moved:
                    (archive/'episode_record.json').write_text(json.dumps(row))
                    episode.rename(archive/'episode')
                suite=mod.Suite.__new__(mod.Suite);suite.shutdown=Mock();suite.update=Mock()
                self.assertTrue(suite.retry_disconnected_episodes(dest))
                self.assertFalse(episode.exists())
                self.assertEqual((dest/'episodes.jsonl').read_text(),'')
                self.assertTrue((archive/'episode/report.json').exists())

    def test_legacy_prompt_guard_cannot_be_bypassed_by_environment(self):
        mod=self.module()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'suite_manifest.json').write_text('{}')
            suite=mod.Suite.__new__(mod.Suite);suite.root=root;suite.manifest={}
            suite.env={'MINECRAFT_SYSTEM_PROMPT_FILE':'arbitrary.txt'}
            with self.assertRaisesRegex(RuntimeError,'no frozen system prompt'):
                suite._collect_once({'destination':str(root)})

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
