import json
import os
import queue
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from tkinter import BooleanVar, StringVar, Tk, filedialog, messagebox
from tkinter import ttk

from env.cyberpunk.cet_bridge import CyberpunkBridge, MOD_DIR_ENV
from env.cyberpunk.message_monitor import DEFAULT_RECENT_EVENT_LIMIT, SignalRecorder, _default_record_path
from env.cyberpunk.recorder_version import get_recorder_display_name, get_recorder_metadata, get_recorder_version


APP_TITLE = get_recorder_display_name()
APP_NAV_TITLE = "CP2077 Recorder"
APP_VERSION = get_recorder_version()
if APP_VERSION and APP_VERSION != "dev":
    APP_NAV_TITLE = f"{APP_NAV_TITLE} {APP_VERSION}"
GUI_RECENT_EVENT_LIMIT = DEFAULT_RECENT_EVENT_LIMIT
CONFIG_DIR = Path.home() / ".cp2077_jsonl_recorder"
CONFIG_PATH = CONFIG_DIR / "config.json"
CET_RESOURCE_REL = Path("env") / "cyberpunk" / "cet"
BRIDGE_RESOURCE_REL = Path("env") / "cyberpunk" / "mod"
BRIDGE_MOD_NAME = "cp2077_bridge"
BRIDGE_MODULES = ("init.lua", "GameUI.lua", "GameSession.lua", "save_loader.lua")


def _default_jsonl_dir():
    return str((Path.cwd() / "execution_data" / "cyberpunk_signals").resolve())


def _bundle_resource_dir(relative):
    bundle_root = getattr(sys, "_MEIPASS", None)
    if bundle_root:
        bundled = Path(bundle_root) / relative
        if bundled.exists():
            return bundled
    return Path(__file__).resolve().parents[2] / relative


def _bridge_resource_dir():
    return _bundle_resource_dir(BRIDGE_RESOURCE_REL)


def _cet_resource_dir():
    return _bundle_resource_dir(CET_RESOURCE_REL)


def _normalize_game_dir(path):
    if not path:
        return ""
    directory = Path(path).expanduser()
    if directory.is_file():
        directory = directory.parent
    exe_name = "Cyberpunk2077.exe"
    if (directory / exe_name).is_file() and directory.name.lower() == "x64":
        return str(directory.parents[1])
    if (directory / "x64" / exe_name).is_file() and directory.name.lower() == "bin":
        return str(directory.parent)
    if (directory / "bin" / "x64" / exe_name).is_file():
        return str(directory)
    return str(directory)


def _game_exe_path(game_dir):
    return Path(game_dir) / "bin" / "x64" / "Cyberpunk2077.exe"


def _is_game_dir(path):
    return bool(path) and _game_exe_path(path).is_file()


def _cet_dir(game_dir):
    return Path(game_dir) / "bin" / "x64" / "plugins" / "cyber_engine_tweaks"


def _cet_plugin_path(game_dir):
    return Path(game_dir) / "bin" / "x64" / "plugins" / "cyber_engine_tweaks.asi"


def _mods_dir(game_dir):
    return _cet_dir(game_dir) / "mods"


def _bridge_mod_dir(game_dir):
    return _mods_dir(game_dir) / BRIDGE_MOD_NAME


def _is_cet_installed(game_dir):
    return bool(game_dir) and _cet_plugin_path(game_dir).is_file()


def _is_bridge_installed(mod_dir):
    if not mod_dir:
        return False
    directory = Path(mod_dir)
    return directory.is_dir() and all((directory / name).is_file() for name in BRIDGE_MODULES)


def _read_text_best_effort(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def _steam_library_roots():
    roots = []
    program_files_x86 = os.environ.get("ProgramFiles(x86)")
    program_files = os.environ.get("ProgramFiles")
    steam_roots = []
    if program_files_x86:
        steam_roots.append(Path(program_files_x86) / "Steam")
    if program_files:
        steam_roots.append(Path(program_files) / "Steam")
    for drive in ("C", "D", "E", "F", "G"):
        steam_roots.extend([Path(f"{drive}:/Steam"), Path(f"{drive}:/SteamLibrary")])

    for steam_root in steam_roots:
        library_file = steam_root / "steamapps" / "libraryfolders.vdf"
        if steam_root.exists():
            roots.append(steam_root)
        text = _read_text_best_effort(library_file)
        for line in text.splitlines():
            if '"path"' not in line:
                continue
            parts = line.split('"')
            if len(parts) >= 4:
                roots.append(Path(parts[3].replace("\\\\", "\\")))
    return roots


def detect_game_dirs():
    candidates = []
    for root in _steam_library_roots():
        candidates.append(root / "steamapps" / "common" / "Cyberpunk 2077")

    for drive in ("C", "D", "E", "F", "G"):
        candidates.extend(
            [
                Path(f"{drive}:/Program Files (x86)/GOG Galaxy/Games/Cyberpunk 2077"),
                Path(f"{drive}:/Program Files/GOG Galaxy/Games/Cyberpunk 2077"),
                Path(f"{drive}:/GOG Games/Cyberpunk 2077"),
                Path(f"{drive}:/Epic Games/Cyberpunk2077"),
                Path(f"{drive}:/Games/Cyberpunk 2077"),
                Path(f"{drive}:/SteamLibrary/steamapps/common/Cyberpunk 2077"),
            ]
        )

    found = []
    seen = set()
    for candidate in candidates:
        normalized = _normalize_game_dir(str(candidate))
        key = os.path.normcase(os.path.abspath(normalized))
        if key in seen or not _is_game_dir(normalized):
            continue
        seen.add(key)
        found.append(normalized)
    return found


def _cet_target_parts(parts):
    lowered = [part.lower() for part in parts]
    for index, part in enumerate(lowered):
        if part == "bin" and index + 1 < len(parts) and lowered[index + 1] == "x64":
            return parts[index:]
    if lowered and lowered[0] == "x64":
        return ("bin",) + tuple(parts)
    return None


def _iter_cet_resource_files():
    source_dir = _cet_resource_dir()
    if not source_dir.is_dir():
        return
    for source in source_dir.rglob("*"):
        if not source.is_file():
            continue
        try:
            rel_parts = source.relative_to(source_dir).parts
        except ValueError:
            continue
        target_parts = _cet_target_parts(rel_parts)
        if target_parts:
            yield source, target_parts


def _is_cet_bundle_available():
    return any(True for _ in _iter_cet_resource_files())


def install_cet_bundle(game_dir):
    game_root = Path(_normalize_game_dir(game_dir))
    if not _is_game_dir(str(game_root)):
        raise ValueError("请选择 Cyberpunk 2077 游戏根目录。")

    copied = 0
    for source, target_parts in _iter_cet_resource_files():
        target = game_root.joinpath(*target_parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied += 1

    if copied == 0:
        raise FileNotFoundError(
            "exe 内没有找到 CET 资源。请把 CET 解压后的 bin 目录放到 "
            "env/cyberpunk/cet/bin 后重新打包。"
        )
    return copied


def install_bridge_mod(game_dir):
    game_root = Path(_normalize_game_dir(game_dir))
    if not _is_game_dir(str(game_root)):
        raise ValueError("请选择 Cyberpunk 2077 游戏根目录。")
    if not _is_cet_installed(str(game_root)):
        raise ValueError("请先安装 Cyber Engine Tweaks。")

    source_dir = _bridge_resource_dir()
    missing = [name for name in BRIDGE_MODULES if not (source_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"缺少 bridge 资源文件：{', '.join(missing)}")

    bridge_dir = _bridge_mod_dir(str(game_root))
    bridge_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in BRIDGE_MODULES:
        source = source_dir / name
        target = bridge_dir / name
        shutil.copy2(source, target)
        copied.append(str(target))
    return str(bridge_dir), copied


DEFAULT_CONFIG = {
    "game_dir": "",
    "mod_dir": os.environ.get(MOD_DIR_ENV, ""),
    "jsonl_dir": _default_jsonl_dir(),
    "record_state": False,
    "state_interval": "1.0",
    "monitor_verbose": False,
    "refresh_tracked": True,
    "refresh_quests": True,
    "refresh_journal": True,
    "tracked_refresh_interval": "1.0",
    "quest_refresh_interval": "5.0",
}


def load_config():
    config = dict(DEFAULT_CONFIG)
    try:
        if CONFIG_PATH.exists():
            with CONFIG_PATH.open("r", encoding="utf-8") as handle:
                saved = json.load(handle)
            if isinstance(saved, dict):
                config.update({key: saved[key] for key in config if key in saved})
    except (OSError, json.JSONDecodeError):
        pass
    return config


def save_config(config):
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    with CONFIG_PATH.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)


def parse_positive_float(value, default, minimum=0.1):
    try:
        parsed = float(str(value).strip())
    except (TypeError, ValueError):
        return default
    return max(parsed, minimum)


def format_file_size(size):
    units = ["B", "KB", "MB", "GB"]
    value = float(size)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} B"


def open_path(path):
    if not path:
        return
    try:
        if os.name == "nt":
            os.startfile(path)
            return
        if sys.platform == "darwin":
            subprocess.Popen(["open", path])
            return
        subprocess.Popen(["xdg-open", path])
    except (OSError, subprocess.SubprocessError) as exc:
        messagebox.showerror(APP_TITLE, f"打开路径失败：{exc}")


class JsonlRecorderApp:
    def __init__(self, root):
        self.root = root
        self.config = load_config()
        self.recorder = None
        self.status_queue = queue.Queue()
        self.history_paths = {}
        self.current_tab = "install"

        self.game_dir_var = StringVar(value=self.config["game_dir"])
        self.mod_dir_var = StringVar(value=self.config["mod_dir"])
        self.jsonl_dir_var = StringVar(value=self.config["jsonl_dir"])
        self.history_dir_var = StringVar(value=self.config["jsonl_dir"])
        self.record_state_var = BooleanVar(value=bool(self.config["record_state"]))
        self.state_interval_var = StringVar(value=str(self.config["state_interval"]))
        self.monitor_verbose_var = BooleanVar(value=bool(self.config["monitor_verbose"]))
        self.refresh_tracked_var = BooleanVar(value=bool(self.config["refresh_tracked"]))
        self.refresh_quests_var = BooleanVar(value=bool(self.config["refresh_quests"]))
        self.refresh_journal_var = BooleanVar(value=bool(self.config["refresh_journal"]))
        self.tracked_interval_var = StringVar(value=str(self.config["tracked_refresh_interval"]))
        self.quest_interval_var = StringVar(value=str(self.config["quest_refresh_interval"]))

        self.game_status_var = StringVar(value="未检测")
        self.bridge_status_var = StringVar(value="未检测")
        self.recording_status_var = StringVar(value="未录制")
        self.output_path_var = StringVar(value="-")
        self.counter_var = StringVar(value="Rows: 0    Events: 0    States: 0")
        self.connection_detail_var = StringVar(value="点击“测试连接”检查 CET bridge。")
        self.selected_history_var = StringVar(value="选中文件: -")
        self.install_status_var = StringVar(value="")

        self._build_ui()
        self.refresh_install_status()
        self._show_tab("recording" if _is_bridge_installed(self.mod_dir_var.get().strip()) else "install")
        self.refresh_history()
        self.refresh_connection_status(silent=True)
        self._poll_status_queue()

    def _build_ui(self):
        self.root.title(APP_TITLE)
        self.root.geometry("1060x700")
        self.root.minsize(920, 600)
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        main = ttk.Frame(self.root, padding=10)
        main.grid(row=0, column=0, sticky="nsew")
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        nav = ttk.Frame(main, width=170)
        nav.grid(row=0, column=0, sticky="ns", padx=(0, 10))
        nav.grid_propagate(False)
        ttk.Label(nav, text=APP_NAV_TITLE, font=("", 12, "bold")).pack(anchor="w", pady=(0, 14))
        self.nav_buttons = {}
        for key, label in (
            ("install", "安装配置"),
            ("recording", "录制配置"),
            ("monitor", "Monitor 功能"),
            ("history", "历史文件"),
        ):
            button = ttk.Button(nav, text=label, command=lambda tab=key: self._show_tab(tab))
            button.pack(fill="x", pady=4)
            self.nav_buttons[key] = button

        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)

        self._build_status_panel(right)

        self.tab_container = ttk.Frame(right)
        self.tab_container.grid(row=1, column=0, sticky="nsew", pady=(10, 0))
        self.tab_container.columnconfigure(0, weight=1)
        self.tab_container.rowconfigure(0, weight=1)

        self.tabs = {
            "install": self._build_install_tab(self.tab_container),
            "recording": self._build_recording_tab(self.tab_container),
            "monitor": self._build_monitor_tab(self.tab_container),
            "history": self._build_history_tab(self.tab_container),
        }

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_status_panel(self, parent):
        panel = ttk.LabelFrame(parent, text="状态总览", padding=10)
        panel.grid(row=0, column=0, sticky="ew")
        panel.columnconfigure(1, weight=1)
        panel.columnconfigure(3, weight=1)

        ttk.Label(panel, text="游戏状态").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=2)
        ttk.Label(panel, textvariable=self.game_status_var).grid(row=0, column=1, sticky="w", pady=2)
        ttk.Label(panel, text="CET Bridge").grid(row=0, column=2, sticky="w", padx=(20, 8), pady=2)
        ttk.Label(panel, textvariable=self.bridge_status_var).grid(row=0, column=3, sticky="w", pady=2)

        ttk.Label(panel, text="录制状态").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=2)
        ttk.Label(panel, textvariable=self.recording_status_var).grid(row=1, column=1, sticky="w", pady=2)
        ttk.Label(panel, text="计数").grid(row=1, column=2, sticky="w", padx=(20, 8), pady=2)
        ttk.Label(panel, textvariable=self.counter_var).grid(row=1, column=3, sticky="w", pady=2)

        ttk.Label(panel, text="当前 JSONL").grid(row=2, column=0, sticky="w", padx=(0, 8), pady=2)
        ttk.Label(panel, textvariable=self.output_path_var).grid(row=2, column=1, columnspan=3, sticky="ew", pady=2)

        buttons = ttk.Frame(panel)
        buttons.grid(row=3, column=0, columnspan=4, sticky="w", pady=(10, 0))
        self.start_button = ttk.Button(buttons, text="开始录制", command=self.start_recording)
        self.start_button.pack(side="left", padx=(0, 8))
        self.stop_button = ttk.Button(buttons, text="停止录制", command=self.stop_recording, state="disabled")
        self.stop_button.pack(side="left", padx=(0, 8))
        ttk.Button(buttons, text="打开输出目录", command=self.open_output_dir).pack(side="left")

    def _build_install_tab(self, parent):
        frame = ttk.Frame(parent, padding=10)
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="安装配置", font=("", 12, "bold")).grid(row=0, column=0, columnspan=4, sticky="w")

        ttk.Label(frame, text="游戏目录").grid(row=1, column=0, sticky="w", pady=(18, 4))
        ttk.Entry(frame, textvariable=self.game_dir_var).grid(row=1, column=1, sticky="ew", padx=8, pady=(18, 4))
        ttk.Button(frame, text="浏览", command=self.browse_game_dir).grid(row=1, column=2, sticky="ew", pady=(18, 4))
        ttk.Button(frame, text="自动检测", command=self.detect_game_dir).grid(row=1, column=3, sticky="ew", padx=(8, 0), pady=(18, 4))

        actions = ttk.Frame(frame)
        actions.grid(row=2, column=0, columnspan=4, sticky="w", pady=(18, 0))
        ttk.Button(actions, text="一键配置", command=self.install_all).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="安装/更新 CET", command=self.install_bundled_cet).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="安装/更新 Bridge", command=self.install_bridge_from_game_dir).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="打开游戏目录", command=self.open_game_dir).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="刷新状态", command=self.refresh_install_status).pack(side="left")

        status = ttk.LabelFrame(frame, text="安装状态", padding=8)
        status.grid(row=3, column=0, columnspan=4, sticky="nsew", pady=(20, 0))
        frame.rowconfigure(3, weight=1)
        status.columnconfigure(0, weight=1)
        ttk.Label(status, textvariable=self.install_status_var, justify="left").grid(row=0, column=0, sticky="nw")

        return frame

    def _build_recording_tab(self, parent):
        frame = ttk.Frame(parent, padding=10)
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="录制配置", font=("", 12, "bold")).grid(row=0, column=0, columnspan=3, sticky="w")

        ttk.Label(frame, text="CET Bridge Mod 目录").grid(row=1, column=0, sticky="w", pady=(18, 4))
        ttk.Entry(frame, textvariable=self.mod_dir_var).grid(row=1, column=1, sticky="ew", padx=8, pady=(18, 4))
        ttk.Button(frame, text="浏览", command=self.browse_mod_dir).grid(row=1, column=2, sticky="ew", pady=(18, 4))

        ttk.Label(frame, text="JSONL 输出目录").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Entry(frame, textvariable=self.jsonl_dir_var).grid(row=2, column=1, sticky="ew", padx=8, pady=4)
        ttk.Button(frame, text="浏览", command=self.browse_jsonl_dir).grid(row=2, column=2, sticky="ew", pady=4)

        ttk.Checkbutton(
            frame,
            text="采集 StateSnapshot",
            variable=self.record_state_var,
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(18, 4))

        interval_frame = ttk.Frame(frame)
        interval_frame.grid(row=4, column=0, columnspan=3, sticky="w", pady=4)
        ttk.Label(interval_frame, text="State interval").pack(side="left")
        ttk.Entry(interval_frame, width=8, textvariable=self.state_interval_var).pack(side="left", padx=8)
        ttk.Label(interval_frame, text="秒").pack(side="left")

        actions = ttk.Frame(frame)
        actions.grid(row=5, column=0, columnspan=3, sticky="w", pady=(22, 0))
        ttk.Button(actions, text="保存配置", command=self.save_current_config).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="恢复默认", command=self.restore_defaults).pack(side="left")

        recent_frame = ttk.LabelFrame(frame, text="最近事件", padding=8)
        recent_frame.grid(row=6, column=0, columnspan=3, sticky="nsew", pady=(24, 0))
        frame.rowconfigure(6, weight=1)
        recent_frame.columnconfigure(0, weight=1)
        recent_frame.rowconfigure(0, weight=1)
        self.recent_events = ttk.Treeview(
            recent_frame,
            columns=("event",),
            show="headings",
            height=min(GUI_RECENT_EVENT_LIMIT, 12),
        )
        self.recent_events.heading("event", text="Event")
        self.recent_events.column("event", anchor="w", stretch=True)
        self.recent_events.grid(row=0, column=0, sticky="nsew")
        recent_scrollbar = ttk.Scrollbar(recent_frame, orient="vertical", command=self.recent_events.yview)
        recent_scrollbar.grid(row=0, column=1, sticky="ns")
        self.recent_events.configure(yscrollcommand=recent_scrollbar.set)

        return frame

    def _build_monitor_tab(self, parent):
        frame = ttk.Frame(parent, padding=10)
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="Monitor 功能", font=("", 12, "bold")).grid(row=0, column=0, columnspan=4, sticky="w")
        ttk.Checkbutton(
            frame,
            text="启用 monitor 调试刷新",
            variable=self.monitor_verbose_var,
        ).grid(row=1, column=0, columnspan=4, sticky="w", pady=(18, 8))

        ttk.Checkbutton(
            frame,
            text="刷新 tracked objective",
            variable=self.refresh_tracked_var,
        ).grid(row=2, column=0, sticky="w", pady=4)
        ttk.Label(frame, text="interval").grid(row=2, column=1, sticky="e", padx=(20, 4))
        ttk.Entry(frame, width=8, textvariable=self.tracked_interval_var).grid(row=2, column=2, sticky="w")
        ttk.Label(frame, text="秒").grid(row=2, column=3, sticky="w", padx=(4, 0))

        ttk.Checkbutton(
            frame,
            text="刷新 quests",
            variable=self.refresh_quests_var,
        ).grid(row=3, column=0, sticky="w", pady=4)
        ttk.Label(frame, text="interval").grid(row=3, column=1, sticky="e", padx=(20, 4))
        ttk.Entry(frame, width=8, textvariable=self.quest_interval_var).grid(row=3, column=2, sticky="w")
        ttk.Label(frame, text="秒").grid(row=3, column=3, sticky="w", padx=(4, 0))

        ttk.Checkbutton(
            frame,
            text="刷新 journal，跟随 quests interval",
            variable=self.refresh_journal_var,
        ).grid(row=4, column=0, columnspan=4, sticky="w", pady=4)

        status = ttk.LabelFrame(frame, text="实时状态", padding=8)
        status.grid(row=5, column=0, columnspan=4, sticky="ew", pady=(20, 0))
        status.columnconfigure(0, weight=1)
        ttk.Label(status, textvariable=self.connection_detail_var, justify="left").grid(row=0, column=0, sticky="w")

        actions = ttk.Frame(frame)
        actions.grid(row=6, column=0, columnspan=4, sticky="w", pady=(16, 0))
        ttk.Button(actions, text="测试连接", command=lambda: self.refresh_connection_status(silent=False)).pack(
            side="left", padx=(0, 8)
        )
        ttk.Button(actions, text="刷新状态", command=lambda: self.refresh_connection_status(silent=True)).pack(side="left")

        return frame

    def _build_history_tab(self, parent):
        frame = ttk.Frame(parent, padding=10)
        frame.columnconfigure(1, weight=1)
        frame.rowconfigure(3, weight=1)

        ttk.Label(frame, text="历史 JSONL 文件", font=("", 12, "bold")).grid(row=0, column=0, columnspan=3, sticky="w")

        ttk.Label(frame, text="扫描目录").grid(row=1, column=0, sticky="w", pady=(18, 4))
        ttk.Entry(frame, textvariable=self.history_dir_var).grid(row=1, column=1, sticky="ew", padx=8, pady=(18, 4))
        ttk.Button(frame, text="浏览", command=self.browse_history_dir).grid(row=1, column=2, sticky="ew", pady=(18, 4))

        actions = ttk.Frame(frame)
        actions.grid(row=2, column=0, columnspan=3, sticky="w", pady=(8, 8))
        ttk.Button(actions, text="刷新列表", command=self.refresh_history).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="打开目录", command=lambda: open_path(self.history_dir_var.get())).pack(side="left")

        self.history_tree = ttk.Treeview(frame, columns=("name", "size", "mtime"), show="headings")
        self.history_tree.heading("name", text="文件名")
        self.history_tree.heading("size", text="大小")
        self.history_tree.heading("mtime", text="修改时间")
        self.history_tree.column("name", width=420, anchor="w")
        self.history_tree.column("size", width=100, anchor="e")
        self.history_tree.column("mtime", width=180, anchor="w")
        self.history_tree.grid(row=3, column=0, columnspan=3, sticky="nsew")
        self.history_tree.bind("<<TreeviewSelect>>", self._on_history_select)
        self.history_tree.bind("<Double-1>", self.open_selected_history_dir)

        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=self.history_tree.yview)
        scrollbar.grid(row=3, column=3, sticky="ns")
        self.history_tree.configure(yscrollcommand=scrollbar.set)

        ttk.Label(frame, textvariable=self.selected_history_var).grid(row=4, column=0, columnspan=3, sticky="ew", pady=(10, 0))

        bottom = ttk.Frame(frame)
        bottom.grid(row=5, column=0, columnspan=3, sticky="w", pady=(10, 0))
        ttk.Button(bottom, text="打开所在目录", command=self.open_selected_history_dir).pack(side="left", padx=(0, 8))
        ttk.Button(bottom, text="复制路径", command=self.copy_selected_history_path).pack(side="left")

        return frame

    def _show_tab(self, key):
        self.current_tab = key
        for tab_key, frame in self.tabs.items():
            if tab_key == key:
                frame.grid(row=0, column=0, sticky="nsew")
            else:
                frame.grid_remove()
        for tab_key, button in self.nav_buttons.items():
            button.state(["disabled"] if tab_key == key else ["!disabled"])

    def browse_game_dir(self):
        initial = self.game_dir_var.get().strip() or os.getcwd()
        path = filedialog.askdirectory(title="选择 Cyberpunk 2077 游戏目录", initialdir=initial)
        if path:
            self.game_dir_var.set(_normalize_game_dir(path))
            self._sync_mod_dir_from_game_dir()
            self.refresh_install_status()

    def detect_game_dir(self):
        found = detect_game_dirs()
        if not found:
            messagebox.showerror(APP_TITLE, "没有自动检测到 Cyberpunk 2077，请手动选择游戏目录。")
            return
        self.game_dir_var.set(found[0])
        self._sync_mod_dir_from_game_dir()
        self.refresh_install_status()
        if len(found) > 1:
            messagebox.showinfo(APP_TITLE, "检测到多个游戏目录，已选择第一个；如不正确请手动浏览选择。")

    def open_game_dir(self):
        path = self.game_dir_var.get().strip()
        if path:
            open_path(path)

    def _sync_mod_dir_from_game_dir(self):
        game_dir = _normalize_game_dir(self.game_dir_var.get().strip())
        if not game_dir:
            return
        self.game_dir_var.set(game_dir)
        self.mod_dir_var.set(str(_bridge_mod_dir(game_dir)))

    def refresh_install_status(self):
        game_dir = _normalize_game_dir(self.game_dir_var.get().strip())
        if game_dir and game_dir != self.game_dir_var.get().strip():
            self.game_dir_var.set(game_dir)
        if game_dir and not self.mod_dir_var.get().strip():
            self._sync_mod_dir_from_game_dir()

        game_ok = _is_game_dir(game_dir)
        cet_ok = _is_cet_installed(game_dir) if game_ok else False
        cet_bundle_ok = _is_cet_bundle_available()
        bridge_dir = self.mod_dir_var.get().strip() or (str(_bridge_mod_dir(game_dir)) if game_ok else "")
        bridge_ok = _is_bridge_installed(bridge_dir)

        self.install_status_var.set(
            "\n".join(
                [
                    f"游戏目录: {'已配置' if game_ok else '未配置'}",
                    f"内置 CET 资源: {'已打包' if cet_bundle_ok else '未打包'}",
                    f"CET: {'已安装' if cet_ok else '未安装'}",
                    f"CP2077 Bridge: {'已安装' if bridge_ok else '未安装'}",
                    f"Bridge 目录: {bridge_dir or '-'}",
                ]
            )
        )
        if game_ok:
            self.mod_dir_var.set(bridge_dir)
        return game_ok, cet_ok, bridge_ok

    def install_bundled_cet(self):
        game_dir = _normalize_game_dir(self.game_dir_var.get().strip())
        try:
            copied = install_cet_bundle(game_dir)
        except Exception as exc:
            messagebox.showerror(APP_TITLE, f"安装 CET 失败：{exc}")
            self.refresh_install_status()
            return False
        self._sync_mod_dir_from_game_dir()
        self._save_config_silent()
        self.refresh_install_status()
        messagebox.showinfo(APP_TITLE, f"CET 安装完成，复制了 {copied} 个文件。\n\n请启动或重启游戏让 CET 生效。")
        return True

    def install_bridge_from_game_dir(self):
        game_dir = _normalize_game_dir(self.game_dir_var.get().strip())
        try:
            mod_dir, copied = install_bridge_mod(game_dir)
        except Exception as exc:
            messagebox.showerror(APP_TITLE, f"安装 Bridge 失败：{exc}")
            self.refresh_install_status()
            return False
        self.mod_dir_var.set(mod_dir)
        if not self.jsonl_dir_var.get().strip():
            self.jsonl_dir_var.set(_default_jsonl_dir())
            self.history_dir_var.set(self.jsonl_dir_var.get())
        self._save_config_silent()
        self.refresh_install_status()
        self.refresh_connection_status(silent=True)
        messagebox.showinfo(APP_TITLE, f"Bridge 安装完成，复制了 {len(copied)} 个文件。\n\n请在 CET overlay 点击 Reload all mods，或重启游戏。")
        return True

    def install_all(self):
        game_dir = _normalize_game_dir(self.game_dir_var.get().strip())
        if not _is_game_dir(game_dir):
            found = detect_game_dirs()
            if found:
                game_dir = found[0]
                self.game_dir_var.set(game_dir)
                self._sync_mod_dir_from_game_dir()
            else:
                messagebox.showerror(APP_TITLE, "请先选择 Cyberpunk 2077 游戏目录。")
                self.refresh_install_status()
                return

        if not _is_cet_installed(game_dir):
            try:
                install_cet_bundle(game_dir)
            except Exception as exc:
                messagebox.showerror(APP_TITLE, f"安装 CET 失败：{exc}")
                self.refresh_install_status()
                return

        try:
            mod_dir, copied = install_bridge_mod(game_dir)
        except Exception as exc:
            messagebox.showerror(APP_TITLE, f"安装 Bridge 失败：{exc}")
            self.refresh_install_status()
            return

        self.game_dir_var.set(game_dir)
        self.mod_dir_var.set(mod_dir)
        self._save_config_silent()
        self.refresh_install_status()
        self.refresh_connection_status(silent=True)
        messagebox.showinfo(
            APP_TITLE,
            f"配置完成，Bridge 已安装到：\n{mod_dir}\n\n"
            f"复制了 {len(copied)} 个 Bridge 文件。\n\n"
            "请在 CET overlay 点击 Reload all mods，或重启游戏，然后开始采集 signal。",
        )

    def _save_config_silent(self):
        self.config = self.collect_config()
        try:
            save_config(self.config)
        except OSError:
            pass

    def browse_mod_dir(self):
        path = filedialog.askdirectory(title="选择 cp2077_bridge mod 目录", initialdir=self.mod_dir_var.get() or os.getcwd())
        if path:
            self.mod_dir_var.set(path)
            self.refresh_install_status()

    def browse_jsonl_dir(self):
        path = filedialog.askdirectory(title="选择 JSONL 输出目录", initialdir=self.jsonl_dir_var.get() or os.getcwd())
        if path:
            self.jsonl_dir_var.set(path)
            self.history_dir_var.set(path)

    def browse_history_dir(self):
        path = filedialog.askdirectory(title="选择历史 JSONL 扫描目录", initialdir=self.history_dir_var.get() or os.getcwd())
        if path:
            self.history_dir_var.set(path)
            self.refresh_history()

    def collect_config(self):
        return {
            "game_dir": self.game_dir_var.get().strip(),
            "mod_dir": self.mod_dir_var.get().strip(),
            "jsonl_dir": self.jsonl_dir_var.get().strip(),
            "record_state": bool(self.record_state_var.get()),
            "state_interval": str(parse_positive_float(self.state_interval_var.get(), 1.0)),
            "monitor_verbose": bool(self.monitor_verbose_var.get()),
            "refresh_tracked": bool(self.refresh_tracked_var.get()),
            "refresh_quests": bool(self.refresh_quests_var.get()),
            "refresh_journal": bool(self.refresh_journal_var.get()),
            "tracked_refresh_interval": str(parse_positive_float(self.tracked_interval_var.get(), 1.0)),
            "quest_refresh_interval": str(parse_positive_float(self.quest_interval_var.get(), 5.0)),
        }

    def save_current_config(self):
        self.config = self.collect_config()
        try:
            save_config(self.config)
        except OSError as exc:
            messagebox.showerror(APP_TITLE, f"保存配置失败：{exc}")
            return
        messagebox.showinfo(APP_TITLE, f"配置已保存：{CONFIG_PATH}")

    def restore_defaults(self):
        self.config = dict(DEFAULT_CONFIG)
        self.game_dir_var.set(self.config["game_dir"])
        self.mod_dir_var.set(self.config["mod_dir"])
        self.jsonl_dir_var.set(self.config["jsonl_dir"])
        self.history_dir_var.set(self.config["jsonl_dir"])
        self.record_state_var.set(bool(self.config["record_state"]))
        self.state_interval_var.set(str(self.config["state_interval"]))
        self.monitor_verbose_var.set(bool(self.config["monitor_verbose"]))
        self.refresh_tracked_var.set(bool(self.config["refresh_tracked"]))
        self.refresh_quests_var.set(bool(self.config["refresh_quests"]))
        self.refresh_journal_var.set(bool(self.config["refresh_journal"]))
        self.tracked_interval_var.set(str(self.config["tracked_refresh_interval"]))
        self.quest_interval_var.set(str(self.config["quest_refresh_interval"]))
        self.refresh_install_status()

    def start_recording(self):
        if self.recorder and self.recorder.is_running():
            return

        config = self.collect_config()
        mod_dir = config["mod_dir"]
        game_dir = _normalize_game_dir(config.get("game_dir", ""))
        if (not mod_dir or not _is_bridge_installed(mod_dir)) and _is_game_dir(game_dir):
            mod_dir = str(_bridge_mod_dir(game_dir))
            self.mod_dir_var.set(mod_dir)
            config["mod_dir"] = mod_dir
        jsonl_dir = config["jsonl_dir"]
        if not mod_dir or not _is_bridge_installed(mod_dir):
            self._show_tab("install")
            messagebox.showerror(APP_TITLE, "请先在“安装配置”页安装 CP2077 Bridge。")
            self.refresh_install_status()
            return
        if not jsonl_dir:
            messagebox.showerror(APP_TITLE, "请先选择 JSONL 输出目录。")
            return
        try:
            os.makedirs(jsonl_dir, exist_ok=True)
        except OSError as exc:
            messagebox.showerror(APP_TITLE, f"创建 JSONL 输出目录失败：{exc}")
            return

        self.config = config
        try:
            save_config(config)
        except OSError:
            pass

        record_path = _default_record_path(jsonl_dir)
        state_interval = parse_positive_float(config["state_interval"], 1.0) if config["record_state"] else 0.0
        verbose = bool(config["monitor_verbose"])
        bridge = CyberpunkBridge(mod_dir=mod_dir)
        self.recorder = SignalRecorder(
            bridge=bridge,
            record_jsonl_path=record_path,
            record_state_interval=state_interval,
            refresh_tracked=verbose and bool(config["refresh_tracked"]),
            refresh_quests=verbose and bool(config["refresh_quests"]),
            refresh_journal=verbose and bool(config["refresh_journal"]),
            tracked_refresh_interval=parse_positive_float(config["tracked_refresh_interval"], 1.0),
            quest_refresh_interval=parse_positive_float(config["quest_refresh_interval"], 5.0),
            status_callback=self.status_queue.put,
            recent_event_limit=GUI_RECENT_EVENT_LIMIT,
            collector_metadata=get_recorder_metadata(),
        )
        self.output_path_var.set(record_path)
        self.recording_status_var.set("启动中")
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.recorder.start()

    def stop_recording(self):
        if self.recorder:
            self.recorder.stop(block=True)
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.recording_status_var.set("已停止")
        self.refresh_history()

    def open_output_dir(self):
        path = self.jsonl_dir_var.get().strip()
        if path:
            open_path(path)

    def refresh_connection_status(self, silent=True):
        mod_dir = self.mod_dir_var.get().strip()
        game_dir = _normalize_game_dir(self.game_dir_var.get().strip())
        if (not mod_dir or not _is_bridge_installed(mod_dir)) and _is_game_dir(game_dir):
            mod_dir = str(_bridge_mod_dir(game_dir))
            self.mod_dir_var.set(mod_dir)
        if not mod_dir:
            self.game_status_var.set("未检测")
            self.bridge_status_var.set("未配置")
            self.connection_detail_var.set("未配置 CET Bridge Mod 目录。")
            return

        bridge_exists = _is_bridge_installed(mod_dir)
        if not bridge_exists:
            self.game_status_var.set("未检测")
            self.bridge_status_var.set("未安装")
            self.connection_detail_var.set(f"Bridge 未安装完整：{mod_dir}")
            if not silent:
                messagebox.showerror(APP_TITLE, "CET Bridge Mod 未安装完整。")
            return

        bridge = CyberpunkBridge(mod_dir=mod_dir)
        try:
            game_process_status = bridge.detect_game_process_running()
            state_age = bridge.state_file_age()
            state = None if game_process_status is False else bridge.read_state(max_age=3.0)
            game_running = bool(
                game_process_status is True
                or (game_process_status is None and state is not None)
            )
        except Exception as exc:
            self.connection_detail_var.set(f"连接检查失败：{exc}")
            if not silent:
                messagebox.showerror(APP_TITLE, f"连接检查失败：{exc}")
            return

        self.game_status_var.set("运行中" if game_running else "未运行")
        self.bridge_status_var.set("已连接" if state is not None else "目录可用")
        age_text = "-" if state_age is None else f"{state_age:.1f} 秒"
        event_path = bridge.events_file
        if game_process_status is True:
            process_text = "运行中"
        elif game_process_status is False:
            process_text = "未运行"
        else:
            process_text = "未确认"
        self.connection_detail_var.set(
            f"游戏进程: {process_text}\n"
            f"state.json age: {age_text}\n"
            f"events.jsonl: {event_path}"
        )
        if not silent:
            messagebox.showinfo(APP_TITLE, "连接检查完成。")

    def refresh_history(self):
        directory = self.history_dir_var.get().strip() or self.jsonl_dir_var.get().strip()
        for item in self.history_tree.get_children():
            self.history_tree.delete(item)
        self.history_paths = {}
        if not directory or not os.path.isdir(directory):
            self.selected_history_var.set("选中文件: -")
            return

        paths = []
        for path in Path(directory).glob("*.jsonl"):
            try:
                stat = path.stat()
            except OSError:
                continue
            paths.append((path, stat))
        paths.sort(key=lambda item: item[1].st_mtime, reverse=True)
        for index, (path, stat) in enumerate(paths):
            item_id = str(index)
            self.history_paths[item_id] = str(path)
            mtime = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            self.history_tree.insert("", "end", iid=item_id, values=(path.name, format_file_size(stat.st_size), mtime))

    def _on_history_select(self, _event=None):
        selected = self._selected_history_path()
        self.selected_history_var.set(f"选中文件: {selected or '-'}")

    def _selected_history_path(self):
        selected = self.history_tree.selection()
        if not selected:
            return None
        return self.history_paths.get(selected[0])

    def open_selected_history_dir(self, _event=None):
        selected = self._selected_history_path()
        if selected:
            open_path(os.path.dirname(selected))

    def copy_selected_history_path(self):
        selected = self._selected_history_path()
        if not selected:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(selected)
        self.selected_history_var.set(f"已复制: {selected}")

    def _poll_status_queue(self):
        latest = None
        while True:
            try:
                latest = self.status_queue.get_nowait()
            except queue.Empty:
                break
        if latest is not None:
            self._apply_snapshot(latest)
        self.root.after(500, self._poll_status_queue)

    def _apply_snapshot(self, snapshot):
        running = bool(snapshot.get("running"))
        self.recording_status_var.set("录制中" if running else "已停止")
        self.game_status_var.set("运行中" if snapshot.get("game_running") else "未运行")
        if snapshot.get("state_fresh"):
            self.bridge_status_var.set("已连接")
        elif snapshot.get("game_running"):
            self.bridge_status_var.set("等待 fresh state")
        else:
            self.bridge_status_var.set("目录可用")
        output_path = snapshot.get("output_path")
        self.output_path_var.set(output_path or "-")
        self.counter_var.set(
            f"Rows: {snapshot.get('rows', 0)}    "
            f"Events: {snapshot.get('events', 0)}    "
            f"States: {snapshot.get('states', 0)}    "
            f"Size: {format_file_size(snapshot.get('bytes', 0))}"
        )
        state_age = snapshot.get("state_age")
        age_text = "-" if state_age is None else f"{state_age:.1f} 秒"
        process_status = snapshot.get("game_process_status")
        if process_status is True:
            process_text = "运行中"
        elif process_status is False:
            process_text = "未运行"
        else:
            process_text = "未确认"
        detail = [
            f"游戏进程: {process_text}",
            f"state.json age: {age_text}",
            f"tracked: {snapshot.get('tracked_status')}",
            f"quests: {snapshot.get('quest_status')}",
            f"journal: {snapshot.get('journal_status')}",
        ]
        if snapshot.get("error"):
            detail.append(f"error: {snapshot.get('error')}")
        self.connection_detail_var.set("\n".join(detail))

        for item in self.recent_events.get_children():
            self.recent_events.delete(item)
        for index, event_text in enumerate(snapshot.get("recent_events") or []):
            self.recent_events.insert("", "end", iid=str(index), values=(event_text,))
        children = self.recent_events.get_children()
        if children:
            self.recent_events.see(children[-1])

        if running:
            self.start_button.configure(state="disabled")
            self.stop_button.configure(state="normal")
        else:
            self.start_button.configure(state="normal")
            self.stop_button.configure(state="disabled")
            self.refresh_history()

    def _on_close(self):
        if self.recorder and self.recorder.is_running():
            self.recorder.stop(block=True)
        self.root.destroy()


def main():
    root = Tk()
    JsonlRecorderApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
