"""Durable bounded recovery and preservation of human review annotations."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_experiment_matrix import advance_interrupted_attempt, build_cells, read, save, guardian, run_directory
from summarize_experiment_matrix import summarize


class Tests(unittest.TestCase):
    def test_repeats_are_separate_cells_and_paths(self):
        from run_experiment_matrix import run_directory
        config = {"tasks": ["a","b","c"], "seeds": [0,1,2], "conditions": {"event":""}, "repeats":3}
        cells = build_cells(config)
        self.assertEqual(len({c['key'] for c in cells}),27)
        paths = {str(run_directory(Path('/run'), c, 0)) for c in cells}
        self.assertEqual(len(paths),27)
        self.assertTrue(all('repeat_' in p for p in paths))
    def test_new_layout_has_no_cells_or_attempt_zero(self):
        cell = {"key": "collect_dirt_s1_event", "task": "collect_dirt", "seed": 1, "mode": "event"}
        root = Path("run")
        self.assertEqual(run_directory(root, cell, 0), root / "episodes/event/collect_dirt/seed_1")
        self.assertEqual(run_directory(root, cell, 1), root / "retries/collect_dirt_s1_event/attempt_1")
    @unittest.skipUnless(sys.platform == "linux", "Linux guardian uses flock and /proc")
    def test_guardian_stop_and_completion_never_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {"watchdog": {"max_restarts": 2}}
            for status in ("completed", "stopped", "blocked"):
                save(root / "matrix_status.json", {"status": status})
                with patch("run_experiment_matrix.subprocess.Popen") as launch:
                    self.assertEqual(guardian(config, root, root / "config.json"), 0)
                    launch.assert_not_called()

    @unittest.skipUnless(sys.platform == "linux", "Linux guardian uses flock and /proc")
    def test_guardian_restarts_unexpected_exit_with_durable_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cell = {"key": "a", "task": "collect_dirt", "seed": 1, "mode": "event"}
            save(root / "cells.json", [cell])
            save(root / "heartbeat.json", {"cell": "a"})
            config = {"watchdog": {"max_restarts": 2, "poll_seconds": .001, "heartbeat_timeout": 90, "phase_timeout": {}}}
            class Exited:
                pid = 99999999
                def poll(self):
                    return 1
                def wait(self):
                    return 1
            with patch("run_experiment_matrix.subprocess.Popen", return_value=Exited()) as launch:
                self.assertEqual(guardian(config, root, root / "config.json"), 2)
            self.assertEqual(launch.call_count, 3)
            self.assertEqual(read(root / "matrix_ledger.json")["a"]["reason"], "restart_limit")

    @unittest.skipUnless(sys.platform == "linux", "Linux guardian uses flock and /proc")
    def test_guardian_detects_stale_heartbeat(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save(root / "cells.json", [{"key": "a", "task": "collect_dirt", "seed": 1, "mode": "event"}])
            save(root / "heartbeat.json", {"cell": "a", "updated_epoch": 0})
            config = {"watchdog": {"max_restarts": 0, "poll_seconds": .001, "heartbeat_timeout": 90, "phase_timeout": {}}}
            class Running:
                pid = 99999999
                stopped = False
                def poll(self):
                    return 1 if self.stopped else None
                def wait(self):
                    return 1
            proc = Running()
            now = [0]
            def clock():
                now[0] += 100
                return now[0]
            def stop(*args, **kwargs):
                if args and args[0] is not None:
                    proc.stopped = True
            with patch("run_experiment_matrix.subprocess.Popen", return_value=proc), patch("run_experiment_matrix.time.time", side_effect=clock), patch("run_experiment_matrix.stop_tree", side_effect=stop):
                self.assertEqual(guardian(config, root, root / "config.json"), 2)
            self.assertEqual(read(root / "guardian.json")["reason"], "heartbeat_timeout")
    def test_interrupted_attempt_advances_and_exhaustion_is_terminal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cell = {"key": "a", "task": "collect_dirt", "seed": 1, "mode": "event"}
            save(root / "cells.json", [cell])
            self.assertFalse(advance_interrupted_attempt(root, "a", 2))
            self.assertEqual(read(root / "attempts.json")["a"], 1)
            advance_interrupted_attempt(root, "a", 2)
            advance_interrupted_attempt(root, "a", 2)
            self.assertEqual(read(root / "matrix_ledger.json")["a"]["runtime_status"], "infrastructure_failed")
            self.assertTrue(advance_interrupted_attempt(root, "a", 2))

    def test_finished_cells_are_not_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save(root / "matrix_ledger.json", {"a": {"done": True}})
            self.assertTrue(advance_interrupted_attempt(root, "a", 2))
            self.assertFalse((root / "attempts.json").exists())

    def test_summary_preserves_human_labels_and_unknown_quality(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cell = {"key": "a", "task": "collect_dirt", "seed": 1, "mode": "event", "run": str(root / "attempt")}
            save(root / "matrix_ledger.json", {"a": cell})
            metrics = summarize(root)
            self.assertEqual(metrics[0]["quality_status"], "unscored")
            self.assertIsNone(metrics[0]["actual_cost"])
            path = root / "human_review.csv"
            path.write_text("human labels", encoding="utf-8")
            summarize(root)
            self.assertEqual(path.read_text(), "human labels")

    def test_rotation_keeps_matching_task_seed_cells_together(self):
        config = {"tasks": ["a", "b"], "seeds": [1, 2], "conditions": {"off": "", "periodic": "", "event": ""}}
        cells = build_cells(config)
        for i in range(0, len(cells), 3):
            group = cells[i:i+3]
            self.assertEqual(len({(c["task"], c["seed"]) for c in group}), 1)
            self.assertEqual({c["mode"] for c in group}, {"off", "periodic", "event"})


if __name__ == "__main__":
    unittest.main()
