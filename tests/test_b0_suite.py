import importlib.util
from pathlib import Path
import tempfile
import unittest
import json
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


class Tests(unittest.TestCase):
    def test_suite_collect_uses_flat_output_and_reports_it(self):
        mod=self.module()
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'simple/000_collect_dirt';dest.mkdir(parents=True)
            suite=mod.Suite.__new__(mod.Suite)
            suite.root=Path(tmp);suite.manifest={'output_layout_version':2};suite.env={}
            suite.wait_resources=Mock();suite.start_service=Mock();suite.update=Mock();suite.shutdown=Mock()
            def child(command,**kwargs):
                self.assertIn('--direct-output',command)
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
