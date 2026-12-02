import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "r0_suite", ROOT / "scripts/run_r0_suite.py"
)
r0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r0)


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "config.json").write_text("{}")
        self.args = [
            "--run-dir",
            str(self.root / "run"),
            "--model-path",
            str(self.model),
            "--actor-python",
            sys.executable,
            "--gpu",
            "99999",
        ]

    def test_r2_profile_reuses_suite_and_freezes_coordination_in_plan(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            r0.main(
                self.args
                + ["--config", str(ROOT / "configs/r2/simple30.json"), "--dry-run"]
            )
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["baseline"], "R2")
        self.assertEqual(plan["coordination"]["period_seconds"], 5)
        self.assertIn("coordination.py", plan["coordination_source_sha256"])
        a = r0.parse_args(
            self.args + ["--config", str(ROOT / "configs/r2/simple30.json")]
        )
        from r0_runtime import episode_command

        command = episode_command(a, ROOT, ROOT / "task.yaml", 0, self.root / "episode")
        self.assertIn("--coordination-config", command)
        self.assertFalse(a.run_dir.exists())

    def test_dry_run_original_server_90_pairs_and_no_writes(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(r0.main(self.args + ["--gpu", "0", "--dry-run"]), 0)
        p = json.loads(output.getvalue())
        self.assertEqual(p["planned_episodes"], 90)
        self.assertEqual(p["wall_seconds"], 60)
        self.assertEqual(p["game_seconds"], 60)
        self.assertEqual(p["time_mode"], "realtime")
        self.assertEqual(p["gpu"], 0)
        self.assertEqual(Path(p["server_root"]), r0.SERVER_ROOT.resolve())
        self.assertFalse((self.root / "run").exists())

    def test_resume_skips_ledger_and_closes_actor_after_each_pair(self):
        a = r0.parse_args(self.args + ["--seeds", "0"])
        plan = r0.make_plan(a)
        plan["tasks"] = plan["tasks"][:2]
        plan["planned_episodes"] = 2
        a.run_dir.mkdir()
        runner = r0.Runner(a, plan)
        row = {"runtime_status": "completed", "video_complete": True}
        first = plan["tasks"][0]["task"] + "/0/0"
        r0.save(a.run_dir / "ledger.json", {first: row})
        with patch.object(runner, "start_actor") as start, patch.object(
            runner, "collect_pair", return_value=row
        ) as collect:
            self.assertEqual(runner.run(), 0)
        self.assertEqual(start.call_count, 1)
        self.assertEqual(collect.call_count, 1)
        self.assertEqual(len(json.loads((a.run_dir / "ledger.json").read_text())), 2)

    def test_stop_before_gpu_and_model_work(self):
        a = r0.parse_args(self.args)
        p = r0.make_plan(a)
        a.run_dir.mkdir()
        (a.run_dir / "STOP").touch()
        runner = r0.Runner(a, p)
        with patch.object(runner, "start_actor") as start:
            self.assertEqual(runner.run(), 130)
        start.assert_not_called()

    def test_interrupted_collection_does_not_mark_pair_completed(self):
        a = r0.parse_args(self.args)
        p = r0.make_plan(a)
        a.run_dir.mkdir()
        runner = r0.Runner(a, p)
        with patch.object(runner, "start_actor"), patch.object(
            runner, "collect_pair", side_effect=KeyboardInterrupt
        ):
            self.assertEqual(runner.run(), 130)
        self.assertFalse((a.run_dir / "ledger.json").exists())

    @unittest.skipIf(sys.platform == "win32", "Linux flock runtime")
    def test_resume_rejects_tampered_prompt(self):
        with patch.object(r0.Runner, "run", return_value=0):
            self.assertEqual(r0.main(self.args), 0)
        (self.root / "run/minecraft_system_prompt.txt").write_text("changed")
        with self.assertRaisesRegex(ValueError, "frozen input changed"):
            r0.main(self.args + ["--resume"])

    def test_duplicate_task_selection_rejected(self):
        f = self.root / "tasks.json"
        f.write_text(json.dumps({"tasks": [{"task": "collect_dirt"}] * 30}))
        with self.assertRaisesRegex(ValueError, "unique"):
            r0.make_plan(r0.parse_args(self.args + ["--tasks-file", str(f)]))

    def test_profile_changes_settings_without_changing_process_environment(self):
        import os
        from r0_config import DEFAULT_CONFIG

        data = json.loads(DEFAULT_CONFIG.read_text())
        data["wall_timeout"] = 42
        data["actor_env"]["MODEL_TIMEOUT"] = "123"
        profile = self.root / "profile.json"
        profile.write_text(json.dumps(data))
        before = dict(os.environ)
        settings = r0.parse_args(self.args + ["--config", str(profile)])
        self.assertEqual(settings.wall_timeout, 42)
        self.assertEqual(settings.actor_env["MODEL_TIMEOUT"], "123")
        self.assertEqual(dict(os.environ), before)
        self.assertEqual(
            r0.parse_args(
                self.args + ["--config", str(profile), "--wall-timeout", "60"]
            ).wall_timeout,
            60,
        )

    def test_task_list_is_reusable_for_smaller_experiments(self):
        f = self.root / "subset.json"
        f.write_text(json.dumps({"tasks": [{"task": "collect_dirt"}]}))
        plan = r0.make_plan(r0.parse_args(self.args + ["--tasks-file", str(f)]))
        self.assertEqual(plan["planned_episodes"], 3)

    @unittest.skipIf(sys.platform == "win32", "Linux flock runtime")
    def test_new_resume_rejects_changed_actor_profile(self):
        from r0_config import DEFAULT_CONFIG

        with patch.object(r0.Runner, "run", return_value=0):
            r0.main(self.args)
        data = json.loads(DEFAULT_CONFIG.read_text())
        data["actor_env"]["FORCE_THINKING_STEPS"] = "10"
        f = self.root / "changed.json"
        f.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "configuration"):
            r0.main(self.args + ["--resume", "--config", str(f)])

    def test_one_actor_per_pair_is_closed(self):
        a = r0.parse_args(self.args + ["--seeds", "0"])
        p = r0.make_plan(a)
        p["tasks"] = p["tasks"][:2]
        a.run_dir.mkdir()
        runner = r0.Runner(a, p)
        actors = []

        def start(env):
            runner.actor = object()
            actors.append(runner.actor)

        with patch.object(runner, "start_actor", side_effect=start), patch.object(
            runner,
            "collect_pair",
            return_value={"runtime_status": "completed", "video_complete": True},
        ), patch.object(r0, "stop_owned") as close:
            self.assertEqual(runner.run(), 0)
        closed = [c.args[0] for c in close.call_args_list]
        self.assertEqual(len(actors), 2)
        self.assertTrue(all(x in closed for x in actors))

    def test_failed_report_recovered_without_reexecution(self):
        a = r0.parse_args(self.args)
        p = r0.make_plan(a)
        runner = r0.Runner(a, p)
        task = p["tasks"][0]
        dest = a.run_dir / task["relative_dir"] / "seed_0/repeat_000"
        dest.mkdir(parents=True)
        (dest / "report.json").write_text(
            json.dumps({"status": "failed", "stop_reason": "error"})
        )
        with patch.object(r0.subprocess, "Popen") as launch:
            row = runner.collect_pair(task, 0, 0, {})
        launch.assert_not_called()
        self.assertEqual(row["runtime_status"], "failed")
        self.assertTrue(row["recovered"])
        self.assertFalse(row["video_complete"])

    def test_null_video_failed_reset_is_recorded_and_retry_classified(self):
        dest = self.root / "episode"
        dest.mkdir()
        (dest / "console.log").write_text("trace: _send_mission")
        report = {
            "status": "failed",
            "steps": 0,
            "video": None,
            "task_outcome": {"game_ticks": 0},
            "error": "a bytes-like object is required, not 'NoneType'",
        }
        row = r0.Runner.episode_row(
            {"task": "craft_oak_planks"}, 1, 0, dest, report, 1, None
        )
        self.assertFalse(row["video_complete"])
        self.assertTrue(row["retryable_setup_failure"])
        (dest / "episode_started.json").write_text("{}")
        self.assertFalse(
            r0.Runner.episode_row(
                {"task": "craft_oak_planks"}, 1, 0, dest, report, 1, None
            )["retryable_setup_failure"]
        )

    def test_archive_retries_transient_permission_error(self):
        source = self.root / "failed"
        source.mkdir()
        (source / "report.json").write_text("original")
        target = self.root / "archived"
        rename = Path.rename
        calls = []
        def flaky(path, dest):
            calls.append(1)
            if len(calls) == 1:
                raise PermissionError("busy")
            return rename(path, dest)
        with patch.object(Path, "rename", flaky):
            r0.archive_directory(source, target, timeout=1, poll_seconds=.001, check_stop=lambda:None)
        self.assertEqual(len(calls), 2)
        self.assertEqual((target / "report.json").read_text(), "original")

    def test_archive_permission_wait_is_bounded_without_deleting_evidence(self):
        source = self.root / "failed"
        source.mkdir()
        target = self.root / "archived"
        with patch.object(Path, "rename", side_effect=PermissionError("busy")), patch.object(
            r0.time, "monotonic", side_effect=[0, 31]
        ):
            with self.assertRaises(PermissionError):
                r0.archive_directory(source, target, timeout=30, poll_seconds=.1, check_stop=lambda:None)
        self.assertTrue(source.exists())
        self.assertFalse(target.exists())

    def test_blocked_setup_archive_is_preserved_without_aborting_suite(self):
        a = r0.parse_args(self.args + ["--seeds", "0"])
        runner = r0.Runner(a, r0.make_plan(a))
        runner.plan["tasks"] = runner.plan["tasks"][:2]
        task = runner.plan["tasks"][0]
        dest = a.run_dir / task["relative_dir"] / "seed_0/repeat_000"
        dest.mkdir(parents=True)
        (dest / "report.json").write_text("original")
        with patch.object(r0, "archive_directory", side_effect=PermissionError("busy")):
            self.assertFalse(runner.archive_setup_failure(task, 0, 0))
        self.assertEqual((dest / "report.json").read_text(), "original")
        self.assertEqual(runner.state["status"], "setup_archive_blocked")

        failed = {"runtime_status":"failed", "video_complete":False, "retryable_setup_failure":True}
        completed = {"runtime_status":"completed", "video_complete":True}
        with patch.object(runner,"start_actor"), patch.object(runner,"collect_pair",side_effect=[failed,completed]), patch.object(r0,"stop_owned"), patch.object(r0,"archive_directory",side_effect=PermissionError("busy")):
            self.assertEqual(runner.run(),1)
        self.assertEqual(len(runner.ledger),2)

    def test_setup_retry_is_bounded_and_preserves_failed_report(self):
        a = r0.parse_args(self.args + ["--seeds", "0"])
        p = r0.make_plan(a)
        p["tasks"] = p["tasks"][:1]
        a.run_dir.mkdir()
        runner = r0.Runner(a, p)
        task = p["tasks"][0]
        calls = []
        dest = a.run_dir / task["relative_dir"] / "seed_0/repeat_000"

        def fail(*_):
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "report.json").write_text('{"video":null}')
            calls.append(1)
            return {
                "runtime_status": "failed",
                "video_complete": False,
                "retryable_setup_failure": True,
            }

        with patch.object(runner, "start_actor"), patch.object(
            runner, "collect_pair", side_effect=fail
        ):
            self.assertEqual(runner.run(), 1)
        self.assertEqual(len(calls), 2)
        archives = list(dest.parent.glob("repeat_000.setup_failed.*"))
        self.assertEqual(len(archives), 1)
        self.assertEqual((archives[0] / "report.json").read_text(), '{"video":null}')


if __name__ == "__main__":
    unittest.main()
