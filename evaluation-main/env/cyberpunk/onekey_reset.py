import argparse
import glob
import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from .cet_bridge import CyberpunkBridge, MOD_DIR
from env.game_suspend import CYBERPUNK_PROCESS_NAMES, list_game_processes, resume_process


CYBERPUNK_EXE_ENV = "CP2077_EXE"
SAVE_REL = "Saved Games/CD Projekt Red/Cyberpunk 2077"
REPO_SAVE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "saves")
)
LOAD_POSITION_TOLERANCE = 5.0
LOAD_READY_STABLE_SAMPLES = 3


class _LoadReadinessVerifier:
    """Confirm that gameplay is ready and retain metadata position diagnostics."""

    def __init__(
        self,
        expected,
        tolerance=LOAD_POSITION_TOLERANCE,
        stable_samples=LOAD_READY_STABLE_SAMPLES,
    ):
        self.expected = expected
        self.tolerance = tolerance
        self.stable_samples = stable_samples
        self.ready_samples = 0
        self.last_position = None
        self.last_distance = None

    def observe_ready(self, position):
        self.last_position = position
        self.last_distance = math.dist(position, self.expected)
        self.ready_samples += 1
        return self.ready_samples >= self.stable_samples

    def reset_ready_samples(self):
        self.ready_samples = 0

    @property
    def position_matches(self):
        return self.last_distance is not None and self.last_distance <= self.tolerance


class CyberpunkSaveManager:
    def __init__(self, bridge=None, save_dir=None):
        self.bridge = bridge or CyberpunkBridge()
        self.save_dir = save_dir or _default_save_dir()

    def list_saves(self):
        if not os.path.isdir(self.save_dir):
            return []
        return sorted(
            d for d in os.listdir(self.save_dir)
            if os.path.isdir(os.path.join(self.save_dir, d))
        )

    def list_repo_saves(self, repo_save_dir=None):
        repo_save_dir = repo_save_dir or REPO_SAVE_DIR
        if not os.path.isdir(repo_save_dir):
            return []
        return sorted(
            d for d in os.listdir(repo_save_dir)
            if os.path.isdir(os.path.join(repo_save_dir, d))
        )

    def install_repo_save(self, save_name, repo_save_dir=None):
        repo_save_dir = repo_save_dir or REPO_SAVE_DIR
        src = self._repo_save_path(repo_save_dir, save_name)
        dst = self._save_path(save_name)
        if not os.path.isdir(src):
            raise FileNotFoundError(f"repo 存档不存在: {src}")
        if os.path.isdir(dst):
            shutil.rmtree(dst)
        os.makedirs(self.save_dir, exist_ok=True)
        shutil.copytree(src, dst)
        return dst

    def install_all_repo_saves(self, repo_save_dir=None):
        installed = []
        for save_name in self.list_repo_saves(repo_save_dir=repo_save_dir):
            installed.append(
                {
                    "save": save_name,
                    "path": self.install_repo_save(
                        save_name,
                        repo_save_dir=repo_save_dir,
                    ),
                }
            )
        return installed

    def duplicate_save(self, slot, tag=None, overwrite=False):
        src = os.path.join(self.save_dir, slot)
        if not os.path.isdir(src):
            raise FileNotFoundError(f"存档不存在: {src}")
        if tag is None:
            tag = time.strftime("%Y%m%d_%H%M%S")
        dst = os.path.join(self.save_dir, f"{slot}__{tag}")
        if os.path.isdir(dst):
            if not overwrite:
                raise FileExistsError(f"目标已存在: {dst}")
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        return dst

    def latest_source_save(self):
        candidates = []
        for save in self.list_saves():
            if "__" in save:
                continue
            if not (
                save.startswith("ManualSave-")
                or save.startswith("QuickSave-")
                or save.startswith("AutoSave-")
                or save.startswith("EndGameSave-")
                or save.startswith("PointOfNoReturnSave-")
            ):
                continue
            path = os.path.join(self.save_dir, save)
            candidates.append((os.path.getmtime(path), save))
        if not candidates:
            raise FileNotFoundError(f"没有可用的原始存档: {self.save_dir}")
        return max(candidates)[1]

    def save_checkpoint(self, name, source_slot=None, overwrite=False):
        source_slot = source_slot or self.latest_source_save()
        dst = os.path.join(self.save_dir, name)
        if os.path.isdir(dst):
            if not overwrite:
                raise FileExistsError(f"checkpoint 已存在: {dst}")
            shutil.rmtree(dst)
        src = os.path.join(self.save_dir, source_slot)
        if not os.path.isdir(src):
            raise FileNotFoundError(f"存档不存在: {src}")
        shutil.copytree(src, dst)
        return dst

    def quicksave_checkpoint(self, name, overwrite=False, wait=3.0):
        response = self.bridge.quicksave(wait=1.0)
        if response and response.startswith("ERROR"):
            raise RuntimeError(response)
        time.sleep(wait)
        return self.save_checkpoint(
            name,
            source_slot=self.latest_source_save(),
            overwrite=overwrite,
        )

    def apply_checkpoint_recipe(self, recipe, overwrite=False):
        if not isinstance(recipe, dict):
            raise ValueError("recipe must be a JSON object")

        result = {
            "name": recipe.get("name"),
            "base": recipe.get("base"),
            "steps": [],
        }

        base = recipe.get("base")
        if base:
            response = self.load_save(base)
            _require_ok(response, "load base save")
            result["steps"].append({"type": "load", "save": base, "response": response})
            time.sleep(float(recipe.get("load_wait", 8.0)))

        for fact in recipe.get("facts", []):
            response = self.bridge.set_fact(fact["name"], fact["value"])
            _require_ok(response, f"set fact {fact['name']}")
            result["steps"].append({
                "type": "fact",
                "name": fact["name"],
                "value": fact["value"],
                "response": response,
            })

        for entry in recipe.get("journal_states", []):
            response = self.bridge.set_journal_state(
                entry["hash"],
                entry["state"],
                notify=entry.get("notify", 1),
                wait=float(entry.get("wait", 0.4)),
            )
            _require_ok(response, f"set journal state {entry['hash']}")
            result["steps"].append({
                "type": "journal_state",
                "hash": entry["hash"],
                "state": entry["state"],
                "response": response,
            })

        track_hash = recipe.get("track_hash")
        if track_hash is not None:
            response = self.bridge.track_entry(track_hash, wait=float(recipe.get("track_wait", 0.6)))
            _require_ok(response, f"track journal entry {track_hash}")
            result["steps"].append({
                "type": "track_entry",
                "hash": track_hash,
                "response": response,
            })

        verify = recipe.get("verify") or {}
        if verify:
            time.sleep(float(recipe.get("verify_wait", 1.0)))
            response, journal = self.bridge.list_journal(wait=1.0)
            _require_ok(response, "refresh journal for verification")
            entries = (journal or {}).get("entries", [])
            by_hash = {entry.get("hash"): entry for entry in entries}
            if "tracked_hash" in verify and (journal or {}).get("tracked_hash") != verify["tracked_hash"]:
                raise RuntimeError(
                    "verification failed: "
                    f"tracked_hash {(journal or {}).get('tracked_hash')} != {verify['tracked_hash']}"
                )
            for expected in verify.get("journal_entries", []):
                actual = by_hash.get(expected["hash"])
                if not actual:
                    raise RuntimeError(f"verification failed: hash {expected['hash']} not found")
                if "state" in expected and actual.get("state") != expected["state"]:
                    raise RuntimeError(
                        "verification failed: "
                        f"hash {expected['hash']} state {actual.get('state')} != {expected['state']}"
                    )
                if "tracked" in expected and bool(actual.get("tracked")) != bool(expected["tracked"]):
                    raise RuntimeError(
                        "verification failed: "
                        f"hash {expected['hash']} tracked {actual.get('tracked')} != {expected['tracked']}"
                    )
            result["verification"] = {
                "response": response,
                "tracked_hash": (journal or {}).get("tracked_hash"),
            }

        name = recipe.get("name")
        if name:
            dst = self.quicksave_checkpoint(
                name,
                overwrite=overwrite or bool(recipe.get("overwrite", False)),
                wait=float(recipe.get("quicksave_wait", 3.0)),
            )
            result["checkpoint"] = dst

        return result

    def restore_save(self, backup_name, target_slot):
        src = os.path.join(self.save_dir, backup_name)
        dst = os.path.join(self.save_dir, target_slot)
        if not os.path.isdir(src):
            raise FileNotFoundError(f"备份不存在: {src}")
        if os.path.isdir(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        return dst

    def load_save(self, save_name, timeout=120.0):
        self._loading_save = save_name
        self._last_load_state = None
        save_path = self._require_save_dir(save_name)
        metadata_files = list(Path(save_path).glob('metadata*.json'))
        if len(metadata_files) != 1:
            raise ValueError(f'Expected one metadata file in {save_path}')
        metadata = json.loads(metadata_files[0].read_text(encoding='utf-8'))['Data']['metadata']
        expected = tuple(float(metadata['playerPosition'][axis]) for axis in ('X', 'Y', 'Z'))
        if not all(math.isfinite(value) for value in expected):
            raise ValueError('Save metadata contains invalid player coordinates')

        pid = _ensure_game_running(timeout)
        resume_process(pid)
        deadline = time.monotonic() + timeout
        # A versioned command also checks that the updated bridge is running.
        while True:
            response = self.bridge.send_command('SAVE_LIST_REQUEST', wait=1.0)
            if response and response.startswith('OK:'):
                break
            if response and response.startswith('ERROR'):
                raise RuntimeError(f'{response}; install/reload the updated CET bridge (save_loader.lua)')
            if time.monotonic() >= deadline:
                raise TimeoutError('CET save loader did not become ready')
            time.sleep(0.2)

        _require_ok(self.bridge.goto_main_menu(wait=2.0), 'goto_main_menu')
        while not self._load_state(deadline).get('pregame'):
            if time.monotonic() >= deadline:
                raise TimeoutError('Game did not return to the main menu')
            time.sleep(0.25)
        while not self._load_state(deadline).get('menuReady'):
            if time.monotonic() >= deadline:
                raise TimeoutError('Main menu did not become ready after the continue screen')
            _press_continue(pid)
            time.sleep(0.5)
        response = self.bridge.send_command('SAVE_LIST_REQUEST', wait=2.0)
        _require_ok(response, 'request save list')
        generation = int(response.split(':', 1)[1])
        while True:
            listing = self._save_json_command('SAVE_LIST_GET', deadline)
            if listing.get('generation') == generation and listing.get('ready'):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError('Game save list did not become ready')
            time.sleep(0.25)
        entries = listing.get('saves') or []
        matches = [entry for entry in entries if entry.get('name') == save_name]
        if len(matches) != 1:
            raise RuntimeError(f'Expected one game save named {save_name!r}; found {len(matches)}. No save was loaded.')
        index = matches[0]['index']
        print(f'Loading {save_name!r} at engine index {index}', flush=True)
        response = self.bridge.send_command(f'SAVE_LOAD,{generation},{save_name}', wait=2.0)
        _require_ok(response, 'load named save')
        verifier = _LoadReadinessVerifier(expected)
        last_state = {}
        next_continue = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            last_state = self._load_state(deadline)
            if last_state.get('ready'):
                position = tuple(float(last_state[axis]) for axis in ('x', 'y', 'z'))
                if verifier.observe_ready(position):
                    position_match = str(verifier.position_matches).lower()
                    if not verifier.position_matches:
                        print(
                            f'Warning: loaded world position {position} differs from '
                            f'{save_name!r} metadata {expected} by '
                            f'{verifier.last_distance:.1f}m; this can be expected in '
                            'scripted or virtual scenes.',
                            flush=True,
                        )
                    return (
                        f'OK:loaded:{save_name}:index={index}:'
                        f'distance={verifier.last_distance:.2f}m:'
                        f'position_match={position_match}'
                    )
            else:
                verifier.reset_ready_samples()
                if time.monotonic() >= next_continue:
                    _press_continue(pid)
                    next_continue = time.monotonic() + 1.0
            time.sleep(0.25)
        raise TimeoutError(f'Load of {save_name!r} did not enter gameplay; last state={last_state}')

    def _save_json_command(self, command, deadline=None):
        # Only retry read-only queries. Never resend SAVE_LOAD automatically.
        started = time.monotonic()
        query_deadline = min(deadline, started + 15.0) if deadline is not None else started + 15.0
        context = (
            f"save={getattr(self, '_loading_save', None)!r}, "
            f"last_state={getattr(self, '_last_load_state', None)!r}"
        )
        for attempt in range(3):
            if list_game_processes(CYBERPUNK_PROCESS_NAMES) is None:
                raise RuntimeError(f"Cyberpunk2077 exited during {command}; {context}")
            remaining = query_deadline - time.monotonic()
            if remaining <= 0:
                break
            response = self.bridge.send_command(command, wait=min(5.0, remaining))
            if list_game_processes(CYBERPUNK_PROCESS_NAMES) is None:
                raise RuntimeError(f"Cyberpunk2077 exited during {command}; {context}")
            if response:
                if response.startswith('ERROR'):
                    raise RuntimeError(f'{command} rejected by CET: {response!r}; {context}')
                try:
                    result = json.loads(response)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f'{command} invalid bridge response: {response!r}; {context}') from exc
                if not isinstance(result, dict):
                    raise RuntimeError(f'{command} expected an object: {response!r}; {context}')
                return result
            print(f"{command}: no bridge response (attempt {attempt + 1}/3); {context}", flush=True)
        raise TimeoutError(
            f"{command}: game process is running but CET bridge did not respond "
            f"within {time.monotonic() - started:.1f}s; {context}. "
            "Check loading stalls, process suspension, and other bridge command writers."
        )

    def _load_state(self, deadline=None):
        state = self._save_json_command('SAVE_LOAD_STATE', deadline)
        self._last_load_state = state
        return state

    def _save_path(self, save_name):
        if not save_name or save_name in {".", ".."}:
            raise ValueError(f"非法存档名: {save_name!r}")
        if "," in save_name:
            raise ValueError("存档名不能包含逗号；文件桥命令用逗号分隔参数")
        if "/" in save_name or "\\" in save_name:
            raise ValueError(f"存档名必须是目录名，不能包含路径: {save_name!r}")
        if os.path.basename(save_name) != save_name:
            raise ValueError(f"存档名必须是目录名，不能包含路径: {save_name!r}")
        return os.path.join(self.save_dir, save_name)

    def _repo_save_path(self, repo_save_dir, save_name):
        if not save_name or save_name in {".", ".."}:
            raise ValueError(f"非法 repo 存档名: {save_name!r}")
        if "/" in save_name or "\\" in save_name:
            raise ValueError(f"repo 存档名必须是目录名，不能包含路径: {save_name!r}")
        if os.path.basename(save_name) != save_name:
            raise ValueError(f"repo 存档名必须是目录名，不能包含路径: {save_name!r}")
        return os.path.join(repo_save_dir, save_name)

    def _require_save_dir(self, save_name):
        save_path = self._save_path(save_name)
        if not os.path.isdir(save_path):
            raise FileNotFoundError(f"存档不存在: {save_path}")
        return save_path

    def _touch_save_tree(self, save_path):
        now = time.time()
        try:
            for root, _, files in os.walk(save_path):
                os.utime(root, (now, now))
                for fname in files:
                    os.utime(os.path.join(root, fname), (now, now))
            os.utime(save_path, (now, now))
            os.utime(self.save_dir, (now, now))
        except OSError as exc:
            if not _is_wsl_windows_path(save_path):
                raise
            _touch_save_tree_with_powershell(save_path, self.save_dir, original_error=exc)


def load_save(bridge, save_name, save_dir=None):
    return CyberpunkSaveManager(bridge=bridge, save_dir=save_dir).load_save(save_name)


def _press_continue(pid):
    """Dismiss the title/loading screen using a deliberate foreground keypress."""
    import win32gui
    import win32process
    from env import input_wrapper as keys
    windows = []
    def collect(hwnd, _):
        if win32gui.IsWindowVisible(hwnd) and win32process.GetWindowThreadProcessId(hwnd)[1] == pid:
            windows.append(hwnd)
    win32gui.EnumWindows(collect, None)
    if not windows:
        raise RuntimeError('Cyberpunk game window not found')
    if win32gui.GetForegroundWindow() != windows[0]:
        win32gui.SetForegroundWindow(windows[0])
    if list_game_processes(CYBERPUNK_PROCESS_NAMES) != pid:
        raise RuntimeError('Cyberpunk exited; loading input stopped')
    if win32process.GetWindowThreadProcessId(win32gui.GetForegroundWindow())[1] != pid:
        raise RuntimeError('Cyberpunk is not foreground; loading input stopped')
    keys.keyDown('space')
    try:
        time.sleep(0.08)
    finally:
        keys.keyUp('space')


def restore(
    backup_name,
    target_slot=None,
    bridge=None,
    save_dir=None,
    launch_timeout=120.0,
    load_wait=8.0,
):
    bridge = bridge or CyberpunkBridge()
    manager = CyberpunkSaveManager(bridge=bridge, save_dir=save_dir)
    save_to_load = target_slot or backup_name

    try:
        if backup_name not in manager.list_saves() and backup_name in manager.list_repo_saves():
            manager.install_repo_save(backup_name)

        restored_path = None
        if target_slot:
            restored_path = manager.restore_save(backup_name, target_slot)

        pid = _ensure_game_running(launch_timeout)
        resume_process(pid)
        _wait_for_bridge(bridge, launch_timeout)

        response = manager.load_save(save_to_load)
        if not response or response.startswith("ERROR"):
            return -1, f"load_save({save_to_load}) returned {response!r}"

        time.sleep(load_wait)
        detail = f", restored to {restored_path}" if restored_path else ""
        return 0, f"loaded {save_to_load}{detail}"
    except Exception as exc:
        return -1, str(exc)


def _ensure_game_running(timeout):
    pid = list_game_processes(CYBERPUNK_PROCESS_NAMES)
    if pid is not None:
        return pid

    exe_path = _cyberpunk_exe_path()
    subprocess.Popen([str(exe_path)], cwd=str(exe_path.parent))
    deadline = time.time() + timeout
    while time.time() < deadline:
        pid = list_game_processes(CYBERPUNK_PROCESS_NAMES)
        if pid is not None:
            return pid
        time.sleep(1.0)
    raise TimeoutError(f"Cyberpunk process did not start within {timeout}s")


def _cyberpunk_exe_path():
    configured = os.environ.get(CYBERPUNK_EXE_ENV)
    if configured:
        path = Path(configured)
    else:
        mod_dir = Path(MOD_DIR)
        path = mod_dir.parents[3] / "Cyberpunk2077.exe"
    if not path.is_file():
        raise FileNotFoundError(
            f"Cyberpunk executable not found: {path}. "
            f"Set {CYBERPUNK_EXE_ENV} to Cyberpunk2077.exe if your install is elsewhere."
        )
    return path


def _wait_for_bridge(bridge, timeout):
    deadline = time.time() + timeout
    last_response = None
    while time.time() < deadline:
        if list_game_processes(CYBERPUNK_PROCESS_NAMES) is None:
            raise RuntimeError(
                "Cyberpunk 2077 exited while waiting for the CET bridge; "
                "restart the game and check CET logs before retrying"
            )
        try:
            last_response = bridge.clear_events(wait=0.5)
            if last_response and not last_response.startswith("ERROR:unknown_command"):
                return last_response
        except Exception as exc:
            last_response = str(exc)
        time.sleep(1.0)
    raise TimeoutError(f"CET bridge did not become ready within {timeout}s: {last_response}")


def _default_save_dir():
    direct = os.path.expanduser(f"~/{SAVE_REL}")
    if os.path.isdir(direct):
        return direct
    for path in glob.glob(f"/mnt/c/Users/*/{SAVE_REL}"):
        if os.path.isdir(path):
            return path
    return direct


def _require_ok(response, action):
    if not response:
        raise RuntimeError(f"{action} failed: no response")
    if response.startswith("ERROR:unknown_command"):
        raise RuntimeError(
            f"{action} failed: {response}; reload the CET bridge mod or restart the game"
        )
    if response.startswith("ERROR"):
        raise RuntimeError(f"{action} failed: {response}")


def _is_wsl_windows_path(path):
    return os.name != "nt" and re.match(r"^/mnt/[a-zA-Z]/", os.path.abspath(path)) is not None


def _wsl_path_to_windows(path):
    abs_path = os.path.abspath(path)
    match = re.match(r"^/mnt/([a-zA-Z])/(.*)$", abs_path)
    if not match:
        raise ValueError(f"not a WSL Windows path: {path}")
    drive = match.group(1).upper()
    rest = match.group(2).replace("/", "\\")
    return f"{drive}:\\{rest}"


def _ps_quote(value):
    return "'" + value.replace("'", "''") + "'"


def _touch_save_tree_with_powershell(save_path, save_dir, original_error):
    save_win = _wsl_path_to_windows(save_path)
    root_win = _wsl_path_to_windows(save_dir)
    script = (
        "$now = Get-Date; "
        f"$save = Get-Item -LiteralPath {_ps_quote(save_win)} -Force; "
        "$save.LastWriteTime = $now; $save.LastAccessTime = $now; "
        f"Get-ChildItem -LiteralPath {_ps_quote(save_win)} -Recurse -Force | "
        "ForEach-Object { $_.LastWriteTime = $now; $_.LastAccessTime = $now }; "
        f"$root = Get-Item -LiteralPath {_ps_quote(root_win)} -Force; "
        "$root.LastWriteTime = $now; $root.LastAccessTime = $now"
    )
    try:
        result = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                script,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as ps_error:
        raise RuntimeError(
            "WSL 无法刷新 Windows 存档 mtime，且 powershell.exe 不可用。"
            "请用 Windows Python 运行该命令，或启用 WSL Windows interop。"
        ) from ps_error
    if result.returncode != 0:
        raise RuntimeError(
            "WSL 无法刷新 Windows 存档 mtime，PowerShell fallback 也失败了。"
            f"原始错误: {original_error}; PowerShell stderr: {result.stderr.strip()}"
        )


def main():
    parser = argparse.ArgumentParser(description="Cyberpunk 2077 reset and save tools")
    parser.add_argument("--mod-dir", default=None, help="Override CET bridge mod directory")
    parser.add_argument("--save-dir", default=None, help="Override Cyberpunk save directory")
    subparsers = parser.add_subparsers(dest="command")

    _add_ckpt_parser(subparsers, "ckpt")
    _add_ckpt_parser(subparsers, "checkpoints")

    fact_parser = subparsers.add_parser("fact", help="Get or set a quest fact")
    fact_subparsers = fact_parser.add_subparsers(dest="fact_command", required=True)
    fact_get_parser = fact_subparsers.add_parser("get")
    fact_get_parser.add_argument("name")
    fact_set_parser = fact_subparsers.add_parser("set")
    fact_set_parser.add_argument("name")
    fact_set_parser.add_argument("value", type=int)

    journal_state_parser = subparsers.add_parser(
        "journal-state",
        help="Set one journal entry state by hash",
    )
    journal_state_parser.add_argument("hash", type=int)
    journal_state_parser.add_argument("state", type=int)
    journal_state_parser.add_argument("--notify", type=int, default=1)

    track_entry_parser = subparsers.add_parser(
        "track-entry",
        help="Track one journal entry by hash",
    )
    track_entry_parser.add_argument("hash", type=int)

    args = parser.parse_args()
    bridge = CyberpunkBridge(mod_dir=args.mod_dir or MOD_DIR)
    manager = CyberpunkSaveManager(bridge=bridge, save_dir=args.save_dir)

    if args.command in {None, "ckpt"}:
        run_ckpt_command(manager, args)
    elif args.command == "fact":
        if args.fact_command == "get":
            print(bridge.get_fact(args.name))
        elif args.fact_command == "set":
            print(bridge.set_fact(args.name, args.value))
    elif args.command == "journal-state":
        print(bridge.set_journal_state(args.hash, args.state, notify=args.notify))
    elif args.command == "track-entry":
        print(bridge.track_entry(args.hash))


def _add_ckpt_parser(subparsers, command_name):
    ckpt_parser = subparsers.add_parser(
        command_name,
        help="Manage Cyberpunk checkpoint/save folders",
    )
    ckpt_parser.set_defaults(command="ckpt", command_alias=command_name)
    ckpt_subparsers = ckpt_parser.add_subparsers(dest="ckpt_command")

    ckpt_subparsers.add_parser("list", help="List available checkpoint/save folders")
    ckpt_subparsers.add_parser("repo-list", help="List bundled repo save folders")

    install_parser = ckpt_subparsers.add_parser(
        "install",
        help="Copy bundled repo save folder(s) into the Cyberpunk save directory",
    )
    install_parser.add_argument("save_name", nargs="?", help="Bundled save folder name")
    install_parser.add_argument("--all", action="store_true", help="Install every bundled repo save")
    install_parser.add_argument(
        "--repo-save-dir",
        default=None,
        help="Override bundled repo save directory",
    )

    save_parser = ckpt_subparsers.add_parser(
        "save",
        help="Quicksave the current game state and copy it as a named checkpoint",
    )
    save_parser.add_argument("--name", required=True, help="Checkpoint folder name to create")
    save_parser.add_argument("--wait", type=float, default=3.0, help="Seconds to wait after quicksave")

    load_parser = ckpt_subparsers.add_parser("load", help="Load a checkpoint/save folder")
    load_parser.add_argument("save_name")

    duplicate_parser = ckpt_subparsers.add_parser("duplicate", help="Duplicate a save folder as a checkpoint")
    duplicate_parser.add_argument("slot")
    duplicate_parser.add_argument("--tag", default=None)
    duplicate_parser.add_argument("--overwrite", action="store_true")

    restore_parser = ckpt_subparsers.add_parser("restore", help="Restore a checkpoint over a target save slot")
    restore_parser.add_argument("backup_name")
    restore_parser.add_argument("target_slot")
    restore_parser.add_argument("--yes", action="store_true", help="Confirm overwriting the target slot")

    latest_parser = ckpt_subparsers.add_parser("latest", help="Trigger LoadLastCheckpoint for the current latest save")
    latest_parser.set_defaults(ckpt_command="latest")

    recipe_parser = ckpt_subparsers.add_parser(
        "recipe",
        help="Apply a JSON checkpoint recipe through live game APIs",
    )
    recipe_parser.add_argument("path", help="Path to recipe JSON")
    recipe_parser.add_argument("--overwrite", action="store_true")


def run_ckpt_command(manager, args):
    command = getattr(args, "ckpt_command", None) or "list"

    if command == "list":
        saves = manager.list_saves()
        print(f"save_dir={manager.save_dir}")
        print(f"count={len(saves)}")
        for save in saves:
            print(save)
        return

    if command == "repo-list":
        saves = manager.list_repo_saves()
        print(f"repo_save_dir={REPO_SAVE_DIR}")
        print(f"count={len(saves)}")
        for save in saves:
            print(save)
        return

    if command == "install":
        if args.all:
            installed = manager.install_all_repo_saves(
                repo_save_dir=args.repo_save_dir,
            )
            print(json.dumps(installed, ensure_ascii=False, indent=2))
            return
        if not args.save_name:
            raise SystemExit("install requires save_name, or use --all")
        dst = manager.install_repo_save(
            args.save_name,
            repo_save_dir=args.repo_save_dir,
        )
        print(dst)
        return

    if command == "load":
        response = manager.load_save(args.save_name)
        print(response)
        return

    if command == "save":
        dst = manager.quicksave_checkpoint(
            args.name,
            overwrite=True,
            wait=args.wait,
        )
        print(dst)
        return

    if command == "latest":
        response = manager.bridge.load_last_checkpoint()
        print(response)
        return

    if command == "recipe":
        with open(args.path, "r", encoding="utf-8") as f:
            recipe = json.load(f)
        result = manager.apply_checkpoint_recipe(recipe, overwrite=args.overwrite)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if command == "duplicate":
        dst = manager.duplicate_save(args.slot, tag=args.tag, overwrite=args.overwrite)
        print(dst)
        return

    if command == "restore":
        if not args.yes:
            raise SystemExit("restore overwrites target_slot; rerun with --yes to confirm")
        dst = manager.restore_save(args.backup_name, args.target_slot)
        print(dst)
        return


if __name__ == "__main__":
    main()
