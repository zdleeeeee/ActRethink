import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from compact_output import prepare
from run_experiment_matrix import save, stop_requested, build_cells, public_episode_path


class Tests(unittest.TestCase):
    def test_nine_episode_paths_match_legacy_category_layout(self):
        root=Path(__file__).resolve().parents[1]
        config=json.loads((root/'configs/r2/failure_v1/composite_event9.json').read_text())
        cells=build_cells(config)
        paths=[public_episode_path(Path('/run'),config,c) for c in cells]
        self.assertEqual(len(set(paths)),9)
        self.assertEqual({c['seed'] for c in cells},{0})
        self.assertEqual({c['repeat'] for c in cells},{0,1,2})
        self.assertTrue(all(p.parts[2]=='compositional' for p in paths))
        self.assertTrue(all('episodes' not in p.parts and 'episode' not in p.parts for p in paths))
    def test_shared_snapshots_and_public_stop(self):
        root=Path(__file__).resolve().parents[1]
        config=json.loads((root/'configs/r2/failure_v1/compact_review1.json').read_text())
        with tempfile.TemporaryDirectory() as directory:
            public=Path(directory)
            shared=prepare(config,public)
            self.assertEqual(len(list((shared/'tasks').glob('*.yaml'))),1)
            self.assertTrue((shared/'coordination.event.json').is_file())
            self.assertFalse((public/'inputs').exists())
            runtime=public/'.runtime';runtime.mkdir()
            (public/'STOP').touch()
            self.assertTrue(stop_requested(runtime))

    def test_status_and_ledger_are_public_without_payload_duplication(self):
        with tempfile.TemporaryDirectory() as directory:
            public=Path(directory);runtime=public/'.runtime';runtime.mkdir()
            save(runtime/'matrix_status.json',{'status':'completed'})
            save(runtime/'matrix_ledger.json',{'a':{'task':'a','seed':0}})
            self.assertEqual(json.loads((public/'status.json').read_text())['status'],'completed')
            self.assertEqual(json.loads((public/'episodes.jsonl').read_text())['task'],'a')


if __name__=='__main__': unittest.main()
