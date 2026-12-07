"""Single-GPU R0 scheduling and recovery; settings are loaded from an experiment profile."""

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
SERVER_ROOT = ROOT / "qwen3.5-weihao-history_reasoning_1004"
# Fixed source is a project invariant; experiment values live in the JSON profile.
from r0_config import parse_args
from r0_runtime import actor_environment, episode_command


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temp.replace(path)


def source_digest():
    h = hashlib.sha256()
    for p in sorted(SERVER_ROOT.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def require_local(path):
    """Permit native local filesystems and Windows drives mounted through WSL drvfs."""
    mounts = Path("/proc/self/mountinfo").read_text()
    for candidate in (Path(os.path.abspath(path)), Path(path).resolve()):
        matches = []
        for line in mounts.splitlines():
            fields, fs = line.split(" - ", 1)
            mount = Path(fields.split()[4].replace("\\040", " "))
            if candidate == mount or mount in candidate.parents:
                matches.append((len(mount.parts), fs.split()[0], line))
        _, kind, line = max(matches)
        if kind not in {
            "ext4",
            "ext3",
            "ext2",
            "xfs",
            "btrfs",
            "zfs",
            "overlay",
            "drvfs",
        } and not (kind == "9p" and "drvfs" in line):
            raise ValueError(f"R0 run-dir must be local storage, found {kind}")


def make_plan(a):
    selection = json.loads(a.tasks_file.read_text(encoding="utf-8"))
    names = [r["task"] for r in selection["tasks"]]
    if not names or len(set(names)) != len(names):
        raise ValueError("expected nonempty unique tasks")
    tasks = []
    for i, name in enumerate(names):
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("unsafe task name")
        src = a.task_directory / (name + ".yaml")
        tasks.append(
            {
                "task": name,
                "relative_dir": f"{a.task_directory.name}/{i:03d}_{name}",
                "source": str(src),
                "sha256": digest(src),
            }
        )
    if not (a.model_path / "config.json").is_file():
        raise ValueError("model config missing")
    if a.actor_launcher.resolve() != (ROOT / "scripts/serve_stage4_fp8.sh").resolve():
        raise ValueError("R0 requires the original FP8 launcher")
    return {
        "baseline": a.baseline,
        "layout_version": 2,
        "time_mode": a.time_mode,
        "action_mapping": a.action_mapping,
        "scoring": "skipped",
        "planned_episodes": len(tasks) * len(a.seeds) * a.repeats,
        "tasks": tasks,
        "selection_sha256": digest(a.tasks_file),
        "model_path": str(a.model_path.resolve()),
        "model_config_sha256": digest(a.model_path / "config.json"),
        "model_export_sha256": (
            digest(a.model_path / "model.safetensors.index.json")
            if (a.model_path / "model.safetensors.index.json").exists()
            else None
        ),
        "model_verification_sha256": (
            digest(a.model_path / "download_verification.json")
            if (a.model_path / "download_verification.json").exists()
            else None
        ),
        "server_root": str(SERVER_ROOT.resolve()),
        "server_sha256": source_digest(),
        "actor_python": str(Path(a.actor_python).resolve()),
        "gpu": a.gpu,
        "port": a.port,
        "seeds": a.seeds,
        "repeats": a.repeats,
        "game_seconds": a.game_timeout,
        "wall_seconds": a.wall_timeout,
        "setup_seconds": a.setup_timeout,
        "video_seconds": a.video_timeout,
        "max_len": a.max_len,
        "max_context_images": a.max_context_images,
        "actor_command": ["bash", str(a.actor_launcher)],
        "runtime": {
            k: os.environ.get(k)
            for k in (
                "CUDA_HOME",
                "ATTENTION_BACKEND",
                "MCU_ENV_PREFIX",
                "JAVA_HOME",
                "OMP_NUM_THREADS",
                "TRAIN_LEN",
                "LLM_PREFILL_GRAPH",
                "VIT_CUDA_GRAPH",
                "DRAFT_VOCAB",
                "DECODE_HOST_BATCH",
                "SPEC_SAMPLE_SPLIT",
                "FUSED_SLIDING",
                "REASONING_TEMPERATURE",
                "ACTION_TEMPERATURE",
            )
        },
    }


def stop_owned(proc, *, timeout, interrupt=False):
    if proc is not None and proc.poll() is None:
        os.killpg(proc.pid, signal.SIGINT if interrupt else signal.SIGTERM)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def archive_directory(source, target, *, timeout, poll_seconds, check_stop):
    """Wait briefly for Windows/DrvFS handles, preserving both paths on failure."""
    deadline = time.monotonic() + timeout
    while True:
        check_stop()
        if target.exists():
            raise FileExistsError(f"archive already exists: {target}")
        try:
            source.rename(target)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(min(poll_seconds, max(0., deadline-time.monotonic())))


class Runner:
    def __init__(self, args, plan):
        self.a, self.plan, self.root = args, plan, args.run_dir.resolve()
        self.actor = self.worker = None
        self.ledger = {}
        self.state = {
            "status": "starting",
            "planned_episodes": plan["planned_episodes"],
        }

    def update(self, status, **data):
        self.state.update(
            status=status, updated=datetime.now().astimezone().isoformat(), **data
        )
        self.state["recorded_episodes"] = len(self.ledger)
        save(self.root / "status.json", self.state)
        print(json.dumps(self.state, ensure_ascii=False), flush=True)

    def check_stop(self):
        if (self.root / "STOP").exists():
            raise KeyboardInterrupt

    def wait_gpu(self):
        while True:
            self.check_stop()
            if shutil.disk_usage(self.root).free < self.a.reserve_gib * 2**30:
                self.update("waiting_for_disk")
            else:
                r = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=index,memory.free,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                rows = [x.split(",") for x in r.stdout.splitlines()]
                row = next((x for x in rows if int(x[0]) == self.a.gpu), None)
                if row is None:
                    raise RuntimeError("requested GPU does not exist")
                # Ignore desktop VRAM, but never attach alongside another compute process.
                compute = subprocess.run(
                    [
                        "nvidia-smi",
                        f"--id={self.a.gpu}",
                        "--query-compute-apps=pid",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                if (
                    not compute.stdout.strip()
                    and float(row[1]) >= self.a.min_free_gib * 1024
                    and float(row[2]) < self.a.max_gpu_utilization
                ):
                    return
                self.update(
                    "waiting_for_gpu",
                    gpu=self.a.gpu,
                    detail="no external process is stopped",
                )
            for _ in range(self.a.resource_poll_seconds):
                self.check_stop()
                time.sleep(1)

    def start_actor(self, env):
        import requests

        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", self.a.port))
        self.wait_gpu()
        with (self.root / "actor_service.log").open("a", encoding="utf-8") as log:
            self.actor = subprocess.Popen(
                self.plan["actor_command"],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self.update("loading_actor", actor_pid=self.actor.pid)
        http = requests.Session()
        http.trust_env = False
        try:
            deadline = time.monotonic() + self.a.service_timeout
            while time.monotonic() < deadline:
                self.check_stop()
                if self.actor.poll() is not None:
                    raise RuntimeError(
                        "original FP8 server exited; inspect actor_service.log; no alternative backend is used"
                    )
                try:
                    r = http.get(f"http://127.0.0.1:{self.a.port}/health", timeout=2)
                    r.raise_for_status()
                    if r.json().get("status") == "ok":
                        save(self.root / "actor_health.json", r.json())
                        return
                except requests.RequestException:
                    pass
                time.sleep(self.a.service_poll_seconds)
            raise RuntimeError("actor startup timed out")
        finally:
            http.close()

    def episode_directory(self, task, seed, repeat):
        if getattr(self.a, 'episode_path', None):
            return self.a.episode_path
        if getattr(self.a, "flat_episode", False):
            if self.plan["planned_episodes"] != 1:
                raise ValueError("flat_episode requires exactly one episode per suite")
            return self.root / "episode"
        return self.root / task["relative_dir"] / f"seed_{seed}" / f"repeat_{repeat:03d}"

    def collect_pair(self, task, seed, repeat, env):
        dest = self.episode_directory(task, seed, repeat)
        if (dest / "report.json").is_file():
            report = json.loads((dest / "report.json").read_text(encoding="utf-8"))
            return dict(
                self.episode_row(task, seed, repeat, dest, report, None, None),
                recovered=True,
            )
        if dest.exists():
            # Interrupted attempts are retained, never overwritten.
            archive_directory(
                dest, dest.with_name(dest.name + ".interrupted." + str(time.time_ns())),
                timeout=self.a.cleanup_timeout, poll_seconds=self.a.process_poll_seconds,
                check_stop=self.check_stop,
            )
        dest.mkdir(parents=True)
        command = episode_command(
            self.a, ROOT, (self.a.shared_config_dir / 'tasks' / (task['task'] + '.yaml')) if getattr(self.a, 'shared_config_dir', None) else self.root / task["relative_dir"] / "task.yaml", seed, dest
        )
        reason = None
        with (dest / "console.log").open("a", encoding="utf-8") as log:
            self.worker = subprocess.Popen(
                command,
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        started = time.monotonic()
        while self.worker.poll() is None:
            self.check_stop()
            if self.actor.poll() is not None:
                raise RuntimeError("actor died during collection")
            now = time.monotonic()
            markers = {}
            for name in ("episode_started", "episode_finished", "video_saved"):
                f = dest / (name + ".json")
                if f.exists():
                    markers[name] = json.loads(f.read_text())["monotonic"]
            if "video_saved" in markers:
                if now - markers["video_saved"] > self.a.cleanup_timeout:
                    reason = "cleanup_timeout"
            elif "episode_finished" in markers:
                if now - markers["episode_finished"] > self.a.video_timeout:
                    reason = "video_timeout"
            elif "episode_started" in markers:
                # The inner controller enforces its budget; allow a bounded terminal-marker grace period.
                if (
                    now - markers["episode_started"]
                    > self.a.wall_timeout + self.a.control_exit_grace
                ):
                    reason = "wall_timeout"
            elif now - started > self.a.setup_timeout:
                reason = "setup_timeout"
            if reason:
                stop_owned(self.worker, timeout=self.a.cleanup_timeout, interrupt=True)
                break
            time.sleep(self.a.process_poll_seconds)
        code = self.worker.returncode
        save(
            dest / "watchdog.json",
            {
                "command": command,
                "returncode": code,
                "reason": reason,
                "control_wall_seconds": self.a.wall_timeout,
                "control_exit_grace_seconds": self.a.control_exit_grace,
                "setup_seconds": self.a.setup_timeout,
                "video_seconds": self.a.video_timeout,
            },
        )
        report = (
            json.loads((dest / "report.json").read_text(encoding="utf-8"))
            if (dest / "report.json").exists()
            else {}
        )
        return self.episode_row(task, seed, repeat, dest, report, code, reason)

    @staticmethod
    def episode_row(task, seed, repeat, dest, report, code, watchdog):
        video = report.get("video")
        # A failed reset has no recorded frames; recorder.save() legitimately returns None.
        video_complete = isinstance(video, dict) and video.get("status") == "complete"
        outcome = report.get("task_outcome") or {}
        setup_error = (
            report.get("status") == "failed"
            and report.get("steps") == 0
            and outcome.get("game_ticks", 0) == 0
            and not (dest / "episode_started.json").exists()
            and report.get("error") == "a bytes-like object is required, not 'NoneType'"
        )
        console = dest / "console.log"
        retryable = bool(
            setup_error
            and console.exists()
            and "_send_mission" in console.read_text(encoding="utf-8", errors="replace")
        )
        return {
            "task": task["task"],
            "seed": seed,
            "repeat": repeat,
            "returncode": code,
            "episode_report": str(dest / "report.json") if report else None,
            "runtime_status": report.get("status", "missing_report"),
            "stop_reason": watchdog or report.get("stop_reason", "missing_report"),
            "watchdog_reason": watchdog,
            "quality_status": "unscored",
            "video_complete": video_complete,
            "retryable_setup_failure": retryable,
        }

    def archive_setup_failure(self, task, seed, repeat):
        dest = self.episode_directory(task, seed, repeat)
        # Count durable archives across resume, so repeated simulator faults cannot retry forever.
        if (
            len(list(dest.parent.glob(dest.name + ".setup_failed.*")))
            >= self.a.setup_retry_limit
        ):
            return False
        archive = dest.with_name(dest.name + ".setup_failed." + str(time.time_ns()))
        try:
            archive_directory(dest, archive, timeout=self.a.cleanup_timeout,
                              poll_seconds=self.a.process_poll_seconds,
                              check_stop=self.check_stop)
        except PermissionError as exc:
            self.update("setup_archive_blocked", task=task["task"], seed=seed,
                        repeat=repeat, archive_error=str(exc), failed_evidence=str(dest))
            return False
        self.update(
            "retrying_setup",
            task=task["task"],
            seed=seed,
            repeat=repeat,
            failed_evidence=str(archive),
        )
        return True

    def run(self):
        env = actor_environment(self.a, self.plan, self.root, SERVER_ROOT)
        ledger_path = self.root / "ledger.json"
        if ledger_path.exists():
            self.ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        try:
            for task in self.plan["tasks"]:
                for seed in self.a.seeds:
                    for repeat in range(self.a.repeats):
                        key = f"{task['task']}/{seed}/{repeat}"
                        if key in self.ledger:
                            continue
                        while True:
                            self.check_stop()
                            self.start_actor(env)
                            self.update(
                                "collecting",
                                task=task["task"],
                                seed=seed,
                                repeat=repeat,
                            )
                            try:
                                row = self.collect_pair(task, seed, repeat, env)
                            finally:
                                stop_owned(
                                    self.worker,
                                    timeout=self.a.cleanup_timeout,
                                    interrupt=True,
                                )
                                self.worker = None
                                stop_owned(self.actor, timeout=self.a.cleanup_timeout)
                                self.actor = None
                            if not row.get(
                                "retryable_setup_failure"
                            ) or not self.archive_setup_failure(task, seed, repeat):
                                break
                        if (
                            getattr(self.a, "annotate_video", False)
                            and row.get("video_complete")
                            and row.get("episode_report")
                        ):
                            self.update(
                                "annotating",
                                task=task["task"],
                                seed=seed,
                                repeat=repeat,
                            )
                            try:
                                sys.path.insert(0, str(ROOT / "evaluation-main"))
                                from eval.minecraft.review_video import export_episode

                                row["annotation"] = export_episode(
                                    Path(row["episode_report"]).parent
                                )
                            except Exception as exc:
                                row["annotation_error"] = str(exc) or type(exc).__name__
                        self.ledger[key] = row
                        save(ledger_path, self.ledger)
            errors = sum(
                r["runtime_status"] != "completed"
                or not r["video_complete"]
                or bool(r.get("watchdog_reason"))
                or bool(r.get("annotation_error"))
                for r in self.ledger.values()
            )
            self.update(
                "collected_with_errors" if errors else "collected",
                error_episodes=errors,
                scoring="skipped",
            )
            return int(bool(errors))
        except KeyboardInterrupt:
            self.update("stopped")
            return 130
        except Exception as e:
            self.update("error", error=str(e))
            raise
        finally:
            stop_owned(self.worker, timeout=self.a.cleanup_timeout, interrupt=True)
            stop_owned(self.actor, timeout=self.a.cleanup_timeout)


def main(argv=None):
    a = parse_args(argv)
    if a.shared_config_dir:
        from compact_output import run_shared
        return run_shared(a)
    plan = make_plan(a)
    plan["control_source_sha256"] = {
        name: digest(ROOT / "evaluation-main/eval/minecraft" / name)
        for name in ("realtime.py", "run_eval.py")
    }
    if getattr(a, "annotate_video", False):
        plan["annotation_source_sha256"] = {
            name: digest(ROOT / "evaluation-main/eval" / name)
            for name in ("minecraft/review_video.py", "visualize_evaluation_jsonl.py")
        }
    if getattr(a, "annotate_video", False):
        plan["annotation_input_formatter_sha256"] = digest(ROOT / "evaluation-main/env/minecraft/input_format.py")
    plan["input_source_sha256"] = {
        name: digest(ROOT / "evaluation-main" / name)
        for name in ("eval/input_events.py", "env/minecraft/minecraft_env.py")
    }
    coordination = None
    if getattr(a, "coordination_config", None):
        import sys

        sys.path.insert(0, str(ROOT / "evaluation-main"))
        from eval.minecraft.coordination import load_config

        coordination = load_config(a.coordination_config)
        plan["coordination"] = coordination
        plan["coordination_model"] = os.environ.get(coordination["model_env"])
        endpoint = os.environ.get(coordination["base_url_env"])
        plan["coordination_endpoint_sha256"] = (
            hashlib.sha256(endpoint.encode()).hexdigest() if endpoint else None
        )
        plan["coordination_source_sha256"] = {
            name: digest(ROOT / "evaluation-main/eval/minecraft" / name)
            for name in ("coordination.py", "event_coordination.py", "r2_coordination.py", "failure_monitor.py", "evidence.py", "realtime.py", "run_eval.py")
        }
        plan["coordination_client_sha256"] = digest(
            ROOT / "evaluation-main/eval/genshin/model_client.py"
        )
        plan["coordination_dns_transport_sha256"] = digest(ROOT / "evaluation-main/eval/genshin/doh_transport.py")
        plan["coordination_s1_prompt_sha256"] = digest(ROOT / "evaluation-main/eval/system_prompts/Minecraft_coordination.txt")
        dns_file = os.environ.get("R2_DNS_CONFIG")
        plan["coordination_dns_config_sha256"] = digest(dns_file) if dns_file else None
        if not a.dry_run and coordination.get("mode") != "off":
            from eval.minecraft.coordination import ChatGuidanceClient

            ChatGuidanceClient(coordination)
    if not (
        a.resume
        and (a.run_dir / "manifest.json").exists()
        and "resolved_config"
        not in json.loads((a.run_dir / "manifest.json").read_text(encoding="utf-8"))
    ):
        plan["resolved_config"] = a.resolved_config
    if a.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    import fcntl

    a.run_dir = a.run_dir.resolve()
    require_local(a.run_dir)
    if a.run_dir.exists() and not a.resume:
        raise ValueError("run-dir exists; choose a new directory or --resume")
    if a.resume and not (a.run_dir / "manifest.json").is_file():
        raise ValueError("resume manifest missing")
    a.run_dir.mkdir(parents=True, exist_ok=True)
    with (a.run_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # One lease is held until all owned processes have stopped.
        lease_dir = Path("/tmp") / f"actrethink-gpus-{os.getuid()}"
        lease_dir.mkdir(exist_ok=True)
        with (lease_dir / f"gpu_{a.gpu}.lock").open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if a.resume:
                old = json.loads(
                    (a.run_dir / "manifest.json").read_text(encoding="utf-8")
                )
                if old != plan:
                    raise ValueError(
                        "resume configuration/source/task selection changed"
                    )
                if "resolved_config" not in old:
                    from r0_config import validate_legacy_actor

                    validate_legacy_actor(a, a.run_dir)
                frozen = json.loads((a.run_dir / "frozen_hashes.json").read_text())
                for rel, expected in frozen.items():
                    if digest(a.run_dir / rel) != expected:
                        raise ValueError(f"frozen input changed: {rel}")
            else:
                frozen = {}
                if coordination:
                    directory = a.run_dir / "r2"
                    directory.mkdir()
                    payload = {
                        k: v
                        for k, v in coordination.items()
                        if k not in ("prompt", "prompt_sha256")
                    }
                    payload["prompt_file"] = "guidance_prompt.txt"
                    save(directory / "coordination.json", payload)
                    (directory / "guidance_prompt.txt").write_text(
                        coordination["prompt"], encoding="utf-8"
                    )
                    for name in ("coordination.json", "guidance_prompt.txt"):
                        frozen["r2/" + name] = digest(directory / name)
                for task in plan["tasks"]:
                    dest = a.run_dir / task["relative_dir"]
                    dest.mkdir(parents=True)
                    shutil.copy2(task["source"], dest / "task.yaml")
                    frozen[str((dest / "task.yaml").relative_to(a.run_dir))] = task[
                        "sha256"
                    ]
                shutil.copy2(a.tasks_file, a.run_dir / "task_selection.json")
                shutil.copy2(
                    ROOT / "evaluation-main/eval/system_prompts/Minecraft.txt",
                    a.run_dir / "minecraft_system_prompt.txt",
                )
                for rel in ("task_selection.json", "minecraft_system_prompt.txt"):
                    frozen[rel] = digest(a.run_dir / rel)
                save(a.run_dir / "config.resolved.json", a.resolved_config)
                frozen["config.resolved.json"] = digest(
                    a.run_dir / "config.resolved.json"
                )
                save(a.run_dir / "frozen_hashes.json", frozen)
                save(a.run_dir / "manifest.json", plan)

            def interrupt(*_):
                raise KeyboardInterrupt

            previous = signal.signal(signal.SIGTERM, interrupt)
            try:
                return Runner(a, plan).run()
            finally:
                signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main())
