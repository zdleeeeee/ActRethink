"""Config-driven paired experiments with a separate bounded restart guardian (Linux)."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def stop_requested(root):
    return (root/'STOP').exists() or (root.name == '.runtime' and (root.parent/'STOP').exists())


def save(path, data):
    temp = Path(str(path) + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)
    if path.parent.name == '.runtime':
        public = path.parent.parent
        if path.name == 'matrix_status.json':
            save(public / 'status.json', data)
        elif path.name == 'matrix_ledger.json':
            (public/'episodes.jsonl').write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in data.values()),encoding='utf-8')


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes(config_path):
    files = [Path(config_path)]
    for directory in ("scripts", "evaluation-main/eval/minecraft", "evaluation-main/env/minecraft",
                      "evaluation-main/eval/genshin", "qwen3.5-weihao-history_reasoning_1004"):
        files.extend((ROOT / directory).glob("*.py"))
    files.extend((ROOT / "configs/r2/failure_v1").glob("*"))
    files.extend((ROOT / "configs/network").glob("*.json"))
    files += [ROOT / "evaluation-main/eval/input_events.py", ROOT / "evaluation-main/eval/system_prompts/Minecraft.txt", ROOT / ".env.r0.local"]
    files.append(ROOT / "evaluation-main/eval/system_prompts/Minecraft_coordination.txt")
    return {str(p.resolve()): file_hash(p) for p in files if p.is_file()}


def verify_sources(root):
    return all(Path(path).is_file() and file_hash(path) == value for path, value in read(root / "frozen_sources.json").items())


def build_cells(config):
    cells = []
    modes = list(config["conditions"])
    for index, task in enumerate(config["tasks"]):
        for seed_index, seed in enumerate(config["seeds"]):
            offset = (index + seed_index) % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                cells.append({"key": f"{task}_s{seed}_{mode}", "task": task, "seed": seed, "mode": mode})
    repeats = config.get("repeats", 1)
    if type(repeats) is not int or repeats < 1:
        raise ValueError("matrix repeats must be a positive integer")
    if repeats > 1:
        cells = [dict(cell, key=f"{cell['key']}_r{repeat}", repeat=repeat) for cell in cells for repeat in range(repeats)]
    return cells


def run_directory(root, cell, attempt):
    if root.name == '.runtime':
        return root / 'jobs' / cell['key'] / f'run_{attempt}'
    base = root / "episodes" / cell["mode"] / cell["task"] / f"seed_{cell['seed']}"
    if "repeat" in cell:
        base = base / f"repeat_{cell['repeat']:03d}"
    return (base if attempt == 0
            else root / "retries" / cell["key"] / f"attempt_{attempt}")


def public_episode_path(public, config, cell, attempt=0):
    if attempt:
        return public / 'retries' / cell['key'] / f'attempt_{attempt}'
    profile = read(ROOT / config['profile'])
    category = Path(profile['task_directory']).name
    task = f"{config['tasks'].index(cell['task']):03d}_{cell['task']}"
    base = public if len(config['conditions']) == 1 else public / cell['mode']
    return base / category / task / f"seed_{cell['seed']}" / f"repeat_{cell.get('repeat',0):03d}"


def advance_interrupted_attempt(root, key, limit):
    """A killed controller cannot continue a half-played episode; preserve its whole attempt."""
    if not key or key in read(root / "matrix_ledger.json", {}):
        return True
    attempts = read(root / "attempts.json", {})
    current = attempts.get(key, 0)
    if current >= limit:
        cell = next(c for c in read(root / "cells.json") if c["key"] == key)
        ledger = read(root / "matrix_ledger.json", {})
        ledger[key] = {**cell, "run": str(run_directory(root, cell, current)), "runtime_status": "infrastructure_failed", "reason": "restart_limit"}
        save(root / "matrix_ledger.json", ledger)
    else:
        attempts[key] = current + 1
        save(root / "attempts.json", attempts)
    return False


def birth(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except FileNotFoundError:
        return None


def owned_record(proc):
    return {"pid": proc.pid, "birth": birth(proc.pid)}


def stop_tree(record, grace=40):
    """Capture descendants including new sessions; verify PID birth before signals."""
    if not record or not record.get("birth") or birth(record["pid"]) != record["birth"]:
        return
    owned = {record["pid"]: record["birth"]}
    changed = True
    while changed:
        changed = False
        for path in Path("/proc").glob("[0-9]*/stat"):
            try:
                fields = path.read_text().rsplit(")", 1)[1].split()
                pid, parent = int(path.parent.name), int(fields[1])
                if parent in owned and pid not in owned:
                    owned[pid] = fields[19]
                    changed = True
            except (FileNotFoundError, ProcessLookupError):
                pass
    def send(pid, sig):
        if birth(pid) == owned[pid]:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
    send(record["pid"], signal.SIGTERM)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline and any(birth(p) == b for p, b in owned.items()):
        time.sleep(.2)
    for pid in reversed(list(owned)):
        send(pid, signal.SIGKILL)


def worker(config, root):
    import fcntl
    lock = (root / "matrix.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = {"status": "starting", "phase": "starting", "phase_since": time.time()}
    done = threading.Event()
    def heartbeat():
        while not done.is_set():
            save(root / "heartbeat.json", {**state, "updated_epoch": time.time(), "worker": {"pid": os.getpid(), "birth": birth(os.getpid())}})
            done.wait(config["watchdog"]["poll_seconds"])
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    child = None
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    ledger = read(root / "matrix_ledger.json", {})
    retries = read(root / "attempts.json", {})
    try:
        save(root / "matrix_status.json", {"status": "running", "worker_pid": os.getpid()})
        if not verify_sources(root):
            save(root / "matrix_status.json", {"status": "blocked", "reason": "configuration_or_source_changed"})
            return 2
        for cell in read(root / "cells.json"):
            if not verify_sources(root):
                save(root / "matrix_status.json", {"status": "blocked", "reason": "configuration_or_source_changed"})
                return 2
            key = cell["key"]
            if key in ledger:
                continue
            for attempt in range(retries.get(key, 0), config["watchdog"]["max_restarts"] + 1):
                if stop_requested(root):
                    raise KeyboardInterrupt
                state.update(status="running", cell=key, phase="starting", phase_since=time.time())
                # Configs/logs belong to the scheduler, separate from the episode evidence.
                if config.get('compact_output'):
                    public = root.parent
                    shared = public / 'config'
                    cell_dir = root / 'jobs' / key
                    cell_dir.mkdir(parents=True,exist_ok=True)
                    run = run_directory(root,cell,attempt)
                    episode = public_episode_path(public,config,cell,attempt)
                    episode.parent.mkdir(parents=True,exist_ok=True)
                    command = ['bash',str(ROOT/'scripts/run_r0.sh'),'--config',str(shared / ('experiment.json' if len(config['conditions'])==1 else f"experiment.{cell['mode']}.json")),
                               '--run-dir',str(run),'--shared-config-dir',str(shared),'--episode-path',str(episode),
                               '--seeds',str(cell['seed']),'--tasks-file',str(shared/'selection'/(cell['task']+'.json'))]
                else:
                    cell_dir = root / "inputs" / key
                    cell_dir.mkdir(parents=True, exist_ok=True)
                    profile_path = cell_dir / "profile.json"
                    tasks_path = cell_dir / "tasks.json"
                    if not profile_path.exists():
                        profile = read(ROOT / config["profile"])
                        profile.update(coordination_config=config["conditions"][cell["mode"]], seeds=[cell["seed"]], tasks_file=str(tasks_path), flat_episode=True)
                        save(profile_path, profile)
                        save(tasks_path, {"tasks": [{"task": cell["task"]}]})
                    run = run_directory(root, cell, attempt)
                    command = ["bash", str(ROOT / "scripts/run_r0.sh"), "--config", str(profile_path), "--run-dir", str(run)]
                    if (run / "manifest.json").exists():
                        command.append("--resume")
                retries[key] = attempt
                save(root / "attempts.json", retries)
                with (cell_dir / "supervisor.log").open("a") as log:
                    child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    save(root / "active_child.json", owned_record(child))
                    while child.poll() is None:
                        if stop_requested(root):
                            raise KeyboardInterrupt
                        status = read(run / "status.json", {})
                        phase = status.get("status", "starting")
                        if phase != state["phase"]:
                            state.update(phase=phase, phase_since=time.time())
                        time.sleep(.5)
                code = child.returncode
                suite_rows = list(read(run / "ledger.json", {}).values())
                terminal = read(run / "status.json", {}).get("status")
                if terminal in ("collected", "collected_with_errors"):
                    ledger[key] = {**cell, "run": str(run), "returncode": code, "episodes": suite_rows, **({"episode": str(episode)} if config.get("compact_output") else {})}
                    save(root / "matrix_ledger.json", ledger)
                    break
                if terminal == "stopped" or (run / "STOP").exists():
                    raise KeyboardInterrupt
                # Configuration/manifest/port problems require intervention, never a restart loop.
                console = (cell_dir / "supervisor.log").read_text(errors="replace")
                if any(t in console for t in ("configuration/source/task selection changed", "frozen input changed", "resume configuration", "Address already in use")):
                    save(root / "matrix_status.json", {"status": "blocked", "cell": key, "reason": "configuration_or_resource_error"})
                    return 2
                if attempt == config["watchdog"]["max_restarts"]:
                    ledger[key] = {**cell, "run": str(run), "runtime_status": "infrastructure_failed", "returncode": code}
                    save(root / "matrix_ledger.json", ledger)
                else:
                    retries[key] = attempt + 1
                    save(root / "attempts.json", retries)
        save(root / "matrix_status.json", {"status": "completed", "recorded": len(ledger), "updated": datetime.now(timezone.utc).isoformat()})
        from summarize_experiment_matrix import summarize
        summarize(root)
        return 0
    except KeyboardInterrupt:
        save(root / "matrix_status.json", {"status": "stopped"})
        return 130
    finally:
        if child is not None:
            stop_tree(read(root / "active_child.json"))
        done.set()
        thread.join(timeout=2)
        lock.close()


def guardian(config, root, config_path):
    import fcntl
    with (root / "guardian.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = read(root / "guardian.json", {})
        restarts = previous.get("restarts", 0)
        while True:
            terminal = read(root / "matrix_status.json", {}).get("status")
            if stop_requested(root) or terminal in ("completed", "stopped", "blocked"):
                return 0
            stop_tree(read(root / "active_child.json"))
            command = [sys.executable, str(Path(__file__).resolve()), "--config", str(config_path), "--run-dir", str(root), "--worker"]
            with (root / "matrix.log").open("a") as log:
                proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                launched = time.time()
                reason = "worker_exited"
                while proc.poll() is None:
                    if stop_requested(root):
                        reason = "STOP"
                        break
                    beat = read(root / "heartbeat.json", {})
                    now = time.time()
                    if now - max(launched, beat.get("updated_epoch", 0)) > config["watchdog"]["heartbeat_timeout"]:
                        reason = "heartbeat_timeout"
                        break
                    timeout = config["watchdog"]["phase_timeout"].get(beat.get("phase"))
                    if beat.get("updated_epoch", 0) >= launched and timeout and now - beat["phase_since"] > timeout:
                        reason = "phase_timeout"
                        break
                    time.sleep(config["watchdog"]["poll_seconds"])
                stop_tree(owned_record(proc), grace=5)
                stop_tree(read(root / "active_child.json"))
                proc.wait()
            terminal = read(root / "matrix_status.json", {}).get("status")
            if reason in ("heartbeat_timeout", "phase_timeout") and terminal == "stopped" and not stop_requested(root):
                terminal = "interrupted"
                save(root / "matrix_status.json", {"status": terminal, "reason": reason})
            if reason == "STOP" or terminal in ("completed", "stopped", "blocked"):
                return 0
            restarts += 1
            beat = read(root / "heartbeat.json", {})
            advance_interrupted_attempt(root, beat.get("cell"), config["watchdog"]["max_restarts"])
            save(root / "guardian.json", {"restarts": restarts, "reason": reason, "updated_epoch": time.time()})
            if restarts > config["watchdog"]["max_restarts"] * max(1, len(read(root / "cells.json"))):
                save(root / "matrix_status.json", {"status": "blocked", "reason": "guardian_restart_limit"})
                return 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = read(args.config)
    cells = build_cells(config)
    if args.dry_run:
        print(json.dumps(cells, ensure_ascii=False, indent=2))
        return 0
    root = args.run_dir.resolve()
    if config.get('compact_output') and root.name != '.runtime':
        public = root
        from compact_output import prepare
        prepare(config,public)
        root = public / '.runtime'
    root.mkdir(parents=True, exist_ok=True)
    if config.get('compact_output'):
        public = root.parent
        if not (public/'manifest.json').exists():
            save(public/'manifest.json', {'layout_version':4,'episode_layout':'category/numbered_task/seed/repeat','experiment':config,'planned_episodes':len(cells),'model_path':os.environ.get('MODEL_PATH'),'s2_model':os.environ.get('R2_MODEL'),'source_hashes_ref':'.runtime/frozen_sources.json'})
    if not args.worker:
        import fcntl
        launch_lock = (root / "launch.lock").open("a")
        fcntl.flock(launch_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not (root / "cells.json").exists():
        save(root / "cells.json", cells)
        save(root / "matrix_config.json", config)
        save(root / "frozen_sources.json", {**source_hashes(args.config), **({str(p):file_hash(p) for p in (root.parent/'config').rglob('*') if p.is_file()} if config.get('compact_output') else {})})
    elif read(root / "matrix_config.json") != config:
        raise ValueError("matrix configuration changed")
    if not args.worker and config.get("acceptance_config"):
        if stop_requested(root):
            return 130
        save(root / "matrix_status.json", {"status": "validating", "acceptance": str(root / "acceptance")})
        acceptance_path = ROOT / config["acceptance_config"]
        acceptance_root = root / "acceptance"
        command = [sys.executable, str(Path(__file__).resolve()), "--config", str(acceptance_path), "--run-dir", str(acceptance_root)]
        acceptance = subprocess.Popen(command, start_new_session=True)
        while acceptance.poll() is None:
            if stop_requested(root):
                acceptance_root.mkdir(parents=True, exist_ok=True)
                (acceptance_root / "STOP").touch()
                acceptance.wait(timeout=90)
                save(root / "matrix_status.json", {"status": "stopped"})
                return 130
            time.sleep(1)
        if acceptance.returncode:
            save(root / "matrix_status.json", {"status": "blocked", "reason": "acceptance_process_failed"})
            return 2
        from summarize_experiment_matrix import summarize
        metrics = summarize(acceptance_root)
        accepted = (len(metrics) == 2 and all(m["runtime_status"] == "completed" and (m.get("steps") or 0) >= 10
                                             and m["video_complete"] and m["annotation_complete"] for m in metrics)
                    and sum(m.get("applied", 0) for m in metrics) > 0)
        save(root / "acceptance_check.json", {"accepted": accepted, "metrics": metrics})
        if not accepted:
            save(root / "matrix_status.json", {"status": "blocked", "reason": "real_acceptance_not_passed"})
            return 2
    return worker(config, root) if args.worker else guardian(config, root, args.config.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
