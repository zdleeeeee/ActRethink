import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Tests(unittest.TestCase):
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
