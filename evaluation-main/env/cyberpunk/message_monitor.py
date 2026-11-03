import argparse
import json
import os
import platform
import re
import sys
import threading
import time
from datetime import datetime

from .cet_bridge import (
    CyberpunkBridge,
    MOD_DIR,
    QUEST_STATE_NAMES,
    QUEST_TYPE_NAMES,
    _parse_int_like,
)
from .recorder_version import get_recorder_metadata


CLEAR = "\033[2J\033[H"
STATE_SIGNAL_TYPE = "cp2077.StateSnapshot"
EVENT_SIGNAL_PREFIX = "cp2077.event."
RECORDER_SESSION_SIGNAL_TYPE = "cp2077.RecorderSession"
STATE_FRESH_MAX_AGE = 3.0
ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
DEFAULT_JOURNAL_QUEST_DATA = os.path.join(ASSETS_DIR, "journal_quest_data.json")
DEFAULT_ZH_JOURNAL_QUEST_DATA = os.path.join(ASSETS_DIR, "journal_quest_data_zh.json")
DEFAULT_RECENT_EVENT_LIMIT = 30


class JsonlSignalWriter:
    def __init__(self, path, collector_metadata=None, write_session_metadata=True):
        self.path = os.path.abspath(path)
        record_dir = os.path.dirname(self.path)
        if record_dir:
            os.makedirs(record_dir, exist_ok=True)
        self._handle = open(self.path, "a", encoding="utf-8", buffering=1)
        self._lock = threading.Lock()
        self.collector_metadata = dict(collector_metadata or get_recorder_metadata())
        self.rows = 0
        self.events = 0
        self.states = 0
        self.bytes = os.path.getsize(self.path)
        if write_session_metadata:
            self.write(RECORDER_SESSION_SIGNAL_TYPE, self._session_metadata_payload())

    def _session_metadata_payload(self):
        return {
            "schema_version": 1,
            "collector": self.collector_metadata,
            "runtime": {
                "frozen": bool(getattr(sys, "frozen", False)),
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "executable": os.path.basename(sys.executable),
            },
        }

    def close(self):
        with self._lock:
            if self._handle:
                self._handle.close()
                self._handle = None

    def write(self, signal_type, payload):
        row = {
            "r_time": datetime.now().isoformat(timespec="milliseconds"),
            "data": {
                "type": signal_type,
                "data": payload,
            },
        }
        with self._lock:
            if not self._handle:
                return
            self._handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            self._handle.flush()
            self.bytes = os.path.getsize(self.path)
            self.rows += 1
            if signal_type == STATE_SIGNAL_TYPE:
                self.states += 1
            elif signal_type.startswith(EVENT_SIGNAL_PREFIX):
                self.events += 1


def _default_record_path(directory):
    filename = datetime.now().strftime("mod_%Y_%m_%d_%H_%M_%S_raw.jsonl")
    return os.path.join(directory, filename)


def _write_json(path, data):
    output_path = os.path.abspath(path)
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return output_path


def _read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _event_signal_type(event):
    event_name = event.get("eventName") or event.get("event") or "Event"
    return f"{EVENT_SIGNAL_PREFIX}{event_name}"


def _recordable_state(bridge, state):
    snapshot = dict(state)
    ui_state = bridge.read_ui_menu_state()
    if isinstance(ui_state, dict):
        snapshot["ui_menu_state"] = ui_state
        for key in ("is_in_menu", "menu", "submenu"):
            if snapshot.get(key) is None and key in ui_state:
                snapshot[key] = ui_state.get(key)
    return snapshot


class SignalRecorder:
    """Background CP2077 signal recorder shared by CLI monitor and GUI."""

    def __init__(
        self,
        bridge=None,
        record_jsonl_path=None,
        record_state_interval=0.0,
        refresh_tracked=False,
        refresh_quests=False,
        refresh_journal=False,
        tracked_refresh_interval=1.0,
        quest_refresh_interval=5.0,
        status_callback=None,
        recent_event_limit=DEFAULT_RECENT_EVENT_LIMIT,
        collector_metadata=None,
    ):
        self.bridge = bridge or CyberpunkBridge()
        self.record_jsonl_path = record_jsonl_path
        self.record_state_interval = max(float(record_state_interval or 0.0), 0.0)
        self.refresh_tracked = bool(refresh_tracked)
        self.refresh_quests = bool(refresh_quests)
        self.refresh_journal = bool(refresh_journal)
        self.tracked_refresh_interval = max(float(tracked_refresh_interval or 1.0), 0.1)
        self.quest_refresh_interval = max(float(quest_refresh_interval or 5.0), 0.1)
        self.status_callback = status_callback
        self.recent_event_limit = max(int(recent_event_limit or DEFAULT_RECENT_EVENT_LIMIT), 1)
        self.collector_metadata = dict(collector_metadata or get_recorder_metadata())
        self._thread = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._snapshot = {
            "running": False,
            "collector": dict(self.collector_metadata),
            "output_path": os.path.abspath(record_jsonl_path) if record_jsonl_path else None,
            "rows": 0,
            "events": 0,
            "states": 0,
            "bytes": 0,
            "record_state_interval": self.record_state_interval,
            "game_running": False,
            "game_process_status": None,
            "state": None,
            "state_age": None,
            "state_fresh": False,
            "quest_info": None,
            "quest_status": "disabled" if not self.refresh_quests else "not refreshed yet",
            "journal_info": None,
            "journal_status": "disabled" if not self.refresh_journal else "not refreshed yet",
            "tracked_info": None,
            "tracked_status": "disabled" if not self.refresh_tracked else "not refreshed yet",
            "recent_events": [],
            "recent_event_limit": self.recent_event_limit,
            "error": None,
        }

    def start(self):
        if self.is_running():
            return
        self._stop_event.clear()
        self._set_status(running=True, error=None)
        self._thread = threading.Thread(target=self._run, name="cp2077-signal-recorder", daemon=True)
        self._thread.start()

    def stop(self, block=True, timeout=2.0):
        self._stop_event.set()
        thread = self._thread
        if block and thread and thread.is_alive():
            thread.join(timeout=timeout)

    def is_running(self):
        thread = self._thread
        return bool(thread and thread.is_alive() and not self._stop_event.is_set())

    def snapshot(self):
        with self._lock:
            data = dict(self._snapshot)
            data["recent_events"] = list(self._snapshot.get("recent_events") or [])
            return data

    def _set_status(self, **updates):
        with self._lock:
            self._snapshot.update(updates)
            data = dict(self._snapshot)
            data["recent_events"] = list(self._snapshot.get("recent_events") or [])
        if self.status_callback:
            try:
                self.status_callback(data)
            except Exception:
                pass

    def _append_events(self, events):
        if not events:
            return
        with self._lock:
            recent_events = list(self._snapshot.get("recent_events") or [])
            for event in events:
                recent_events.append(_format_event(event))
            self._snapshot["recent_events"] = recent_events[-self.recent_event_limit :]
            data = dict(self._snapshot)
            data["recent_events"] = list(self._snapshot["recent_events"])
        if self.status_callback:
            try:
                self.status_callback(data)
            except Exception:
                pass

    def _run(self):
        writer = None
        event_offset = 0
        quest_info = None
        journal_info = None
        tracked_info = None
        quest_status = "disabled" if not self.refresh_quests else "not refreshed yet"
        journal_status = "disabled" if not self.refresh_journal else "not refreshed yet"
        tracked_status = "disabled" if not self.refresh_tracked else "not refreshed yet"
        last_quest_refresh = 0.0
        last_tracked_refresh = 0.0
        last_state_record = 0.0

        try:
            if self.record_jsonl_path:
                writer = JsonlSignalWriter(self.record_jsonl_path, collector_metadata=self.collector_metadata)
                self._set_status(output_path=writer.path)
            try:
                event_offset = self.bridge.event_log.size()
            except Exception as exc:
                self._set_status(error=f"event log unavailable: {exc}")

            while not self._stop_event.is_set():
                now = time.time()
                try:
                    events, event_offset = self.bridge.read_events_since(event_offset)
                    self._set_status(error=None)
                    if events:
                        for event in events:
                            if writer:
                                writer.write(_event_signal_type(event), event)
                        self._append_events(events)
                except Exception as exc:
                    self._set_status(error=f"event read failed: {exc}")

                try:
                    game_process_status = self.bridge.detect_game_process_running()
                except Exception as exc:
                    game_process_status = None
                    self._set_status(error=f"game process check failed: {exc}")

                try:
                    state_age = self.bridge.state_file_age()
                    state = (
                        None
                        if game_process_status is False
                        else self.bridge.read_state(max_age=STATE_FRESH_MAX_AGE)
                    )
                    game_running = bool(
                        game_process_status is True
                        or (game_process_status is None and state is not None)
                    )
                except Exception as exc:
                    state_age = None
                    state = None
                    game_running = bool(game_process_status is True)
                    self._set_status(error=f"state read failed: {exc}")

                if (
                    writer
                    and state is not None
                    and self.record_state_interval > 0
                    and now - last_state_record >= self.record_state_interval
                ):
                    last_state_record = now
                    try:
                        writer.write(STATE_SIGNAL_TYPE, _recordable_state(self.bridge, state))
                    except Exception as exc:
                        self._set_status(error=f"state write failed: {exc}")

                if (
                    self.refresh_tracked
                    and state is not None
                    and now - last_tracked_refresh >= self.tracked_refresh_interval
                ):
                    last_tracked_refresh = now
                    try:
                        tracked_response, tracked = self.bridge.list_tracked_objective()
                        tracked_info = tracked
                        tracked_status = tracked_response or "no response"
                    except Exception as exc:
                        tracked_status = f"refresh failed: {exc}"

                if (
                    (self.refresh_quests or self.refresh_journal)
                    and state is not None
                    and now - last_quest_refresh >= self.quest_refresh_interval
                ):
                    last_quest_refresh = now
                    if self.refresh_quests:
                        try:
                            response, quests = self.bridge.list_quests()
                            quest_info = quests
                            quest_status = response or "no response"
                        except Exception as exc:
                            quest_status = f"refresh failed: {exc}"
                    if self.refresh_journal:
                        try:
                            journal_response, journal = self.bridge.list_journal()
                            journal_info = journal
                            journal_status = journal_response or "no response"
                        except Exception as exc:
                            journal_status = f"refresh failed: {exc}"

                self._set_status(
                    rows=writer.rows if writer else 0,
                    events=writer.events if writer else 0,
                    states=writer.states if writer else 0,
                    bytes=writer.bytes if writer else 0,
                    game_running=game_running,
                    game_process_status=game_process_status,
                    state=state,
                    state_age=state_age,
                    state_fresh=state is not None,
                    quest_info=quest_info,
                    quest_status=quest_status,
                    journal_info=journal_info,
                    journal_status=journal_status,
                    tracked_info=tracked_info,
                    tracked_status=tracked_status,
                    running=True,
                )
                self._stop_event.wait(0.5)
        except Exception as exc:
            self._set_status(error=str(exc))
        finally:
            if writer:
                writer.close()
            self._set_status(running=False)


def run_monitor(
    bridge=None,
    record_jsonl_path=None,
    record_state_interval=0.0,
    refresh_tracked=False,
    refresh_quests=False,
    refresh_journal=False,
    tracked_refresh_interval=1.0,
    quest_refresh_interval=5.0,
    recent_event_limit=DEFAULT_RECENT_EVENT_LIMIT,
):
    recorder = SignalRecorder(
        bridge=bridge,
        record_jsonl_path=record_jsonl_path,
        record_state_interval=record_state_interval,
        refresh_tracked=refresh_tracked,
        refresh_quests=refresh_quests,
        refresh_journal=refresh_journal,
        tracked_refresh_interval=tracked_refresh_interval,
        quest_refresh_interval=quest_refresh_interval,
        recent_event_limit=recent_event_limit,
    )
    recorder.start()
    try:
        while True:
            snapshot = recorder.snapshot()
            state = snapshot.get("state")
            print(CLEAR, end="")
            if state is None:
                _print_waiting_for_state(
                    recorder.bridge,
                    snapshot.get("game_running"),
                    snapshot.get("game_process_status"),
                    snapshot if snapshot.get("output_path") else None,
                    record_state_interval,
                )
            else:
                _print_state(state)
                if refresh_quests:
                    _print_quests(snapshot.get("quest_info"), snapshot.get("quest_status"), quest_refresh_interval)
                if refresh_tracked:
                    _print_tracked_objective(
                        snapshot.get("tracked_info"),
                        snapshot.get("tracked_status"),
                        tracked_refresh_interval,
                    )
                if refresh_journal:
                    _print_journal(snapshot.get("journal_info"), snapshot.get("journal_status"))
                _print_events(snapshot.get("recent_events") or [], snapshot.get("recent_event_limit") or recent_event_limit)
                _print_recording(snapshot if snapshot.get("output_path") else None, record_state_interval)
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        recorder.stop()


def _print_state(state):
    moving = "moving" if state.get("is_moving") else "idle"
    dead = "  [dead]" if state.get("is_dead") else ""
    combat = "in combat" if state.get("is_in_combat") else "not in combat"
    vehicle = "in vehicle" if state.get("is_in_vehicle") else "on foot"
    hacking = "quickhack" if state.get("is_quick_hack") else ("scanner" if state.get("is_scanner") else "off")
    print("=== CP2077 State Monitor  (Ctrl+C to exit) ===\n")
    print(f"  Screen    {_screen_label(state)}")
    print(f"  Position  {state['x']:>10.2f}  {state['y']:>10.2f}  {state['z']:>6.2f}")
    print(
        f"  Heading   {state.get('heading', 0):>6.1f}deg"
        f"    forward ({state.get('fwd_x', 0):>5.2f}, "
        f"{state.get('fwd_y', 0):>5.2f}, {state.get('fwd_z', 0):>5.2f})"
    )
    print(f"  Health    {state['health']:>6.0f}    Stamina {state['stamina']:>6.0f}")
    print(f"  Money     {state.get('money', 0):>10,} eddies")
    print(f"  GameTime  {_state_game_time_text(state)}")
    print(f"  Motion    {moving}{dead}    Combat {combat} ({state.get('combat_state')})")
    print(f"  Vehicle   {vehicle} role={_vehicle_role_label(state.get('vehicle_role'))} ({state.get('vehicle_camera')})")
    print(f"  Hacking   {hacking} ({state.get('hacking_context')})")
    print(f"  Damage    taken {state.get('damage_received', 0)}  dealt {state.get('damage_dealt', 0)}")


def _screen_label(state):
    if state.get("is_quick_hack"):
        return "quickhack"
    if state.get("is_scanner"):
        return "scanner"
    if state.get("is_hacking_ui"):
        return "hacking"

    menu = state.get("menu")
    submenu = state.get("submenu")
    in_menu = state.get("is_in_menu")

    ui_state = state.get("ui_menu_state")
    if isinstance(ui_state, dict):
        if in_menu is None and ui_state.get("is_in_menu") is not None:
            in_menu = ui_state.get("is_in_menu")
        if not menu and ui_state.get("menu"):
            menu = ui_state.get("menu")
        if not submenu and ui_state.get("submenu"):
            submenu = ui_state.get("submenu")

    if in_menu:
        if menu and submenu:
            return f"{menu}/{submenu}"
        if menu:
            return str(menu)
        return "menu"

    if state.get("is_dialogue"):
        return f"dialogue sceneTier={state.get('scene_tier')}"
    return "gameplay"


def _print_waiting_for_state(
    bridge,
    game_running,
    game_process_status=None,
    signal_writer=None,
    record_state_interval=0,
):
    print("Waiting for fresh game state...")
    age = bridge.state_file_age()
    if game_process_status is False:
        print("  Cyberpunk2077.exe is not running.")
    elif game_process_status is None and not game_running:
        print("  Cyberpunk2077.exe could not be verified; falling back to state.json freshness.")
    if age is None:
        print("  state.json has not been written yet.")
    elif age <= STATE_FRESH_MAX_AGE:
        print(f"  state.json is fresh but not readable yet: age={age:.1f}s")
    else:
        print(f"  state.json is stale: age={age:.1f}s max_age={STATE_FRESH_MAX_AGE:g}s")
    _print_recording(signal_writer, record_state_interval)


def _print_quests(quest_info, quest_status, refresh_interval):
    print(f"\n--- Current Quests (refresh every {refresh_interval:.0f}s) ---")
    print(f"  LIST_QUESTS: {quest_status}")
    active_quests = (quest_info or {}).get("active", [])
    if not active_quests:
        print("  (No active quests yet, or quests.json has not been read.)")
        return

    for quest in active_quests:
        tracked = "*" if quest.get("hash") == (quest_info or {}).get("tracked_hash") else " "
        q_type = _format_enum_name(quest.get("type"), QUEST_TYPE_NAMES)
        q_state = _format_enum_name(quest.get("state"), QUEST_STATE_NAMES)
        print(
            f" {tracked} {quest.get('title', '?')}  "
            f"hash={quest.get('hash')} type={q_type} state={q_state}"
        )


def _print_tracked_objective(tracked_info, tracked_status, refresh_interval):
    print(f"\n--- Current Tracked Objective (refresh every {refresh_interval:.0f}s) ---")
    print(f"  LIST_TRACKED_OBJECTIVE: {tracked_status}")
    tracked_entry = (tracked_info or {}).get("tracked")
    objective_entry = (tracked_info or {}).get("objective")
    phase_entry = (tracked_info or {}).get("phase")
    quest_entry = (tracked_info or {}).get("quest")
    if not tracked_entry:
        print("  (No tracked objective yet, or tracked_objective.json has not been read.)")
        return

    for label, entry in (
        ("tracked", tracked_entry),
        ("objective", objective_entry),
        ("phase", phase_entry),
        ("quest", quest_entry),
    ):
        if not entry:
            continue
        state_name = _format_enum_name(entry.get("state"), QUEST_STATE_NAMES)
        title = entry.get("title") or entry.get("title_raw") or "?"
        print(f"  {label:<9} {title} hash={entry.get('hash')} state={state_name}")


def _print_journal(journal_info, journal_status):
    print("\n--- Current Quest Progress (LIST_JOURNAL) ---")
    print(f"  LIST_JOURNAL: {journal_status}")
    entries = (journal_info or {}).get("entries", [])
    if not entries:
        print("  (No active quest subtree yet, or journal.json has not been read.)")
        return

    for entry in entries[:30]:
        tracked = "*" if entry.get("tracked") else " "
        state_name = _format_enum_name(entry.get("state"), QUEST_STATE_NAMES)
        label = _journal_class_label(entry.get("class"))
        indent = "  " * max(int(entry.get("depth", 0)) - 3, 0)
        title = entry.get("title") or entry.get("title_raw") or "?"
        print(f" {tracked} {indent}{label} {title} hash={entry.get('hash')} state={state_name}")
    if len(entries) > 30:
        print(f"  ... {len(entries) - 30} more entries")


def _print_events(events_log, limit=DEFAULT_RECENT_EVENT_LIMIT):
    print(f"\n--- Event Stream (last {limit}) ---")
    if events_log:
        for line in events_log:
            print(f"  {line}")
    else:
        print("  (none)")


def _print_recording(signal_writer, state_interval):
    if not signal_writer:
        return
    state_text = "off" if state_interval <= 0 else f"every {state_interval:g}s"
    print("\n--- JSONL Recording ---")
    if isinstance(signal_writer, dict):
        print(f"  path    {signal_writer.get('output_path')}")
        print(
            f"  rows    {signal_writer.get('rows', 0)}  "
            f"events {signal_writer.get('events', 0)}  "
            f"states {signal_writer.get('states', 0)} ({state_text})  "
            f"bytes {signal_writer.get('bytes', 0)}"
        )
        error = signal_writer.get("error")
        if error:
            print(f"  error   {error}")
        return
    print(f"  path    {signal_writer.path}")
    print(
        f"  rows    {signal_writer.rows}  events {signal_writer.events}  "
        f"states {signal_writer.states} ({state_text})  bytes {signal_writer.bytes}"
    )


_MENU_LABELS = {
    "none": "无菜单",
    "gameplay": "游戏",
    "hub": "主菜单",
    "pause": "暂停菜单",
    "map": "地图",
    "journal": "日志",
    "inventory": "物品栏",
    "backpack": "背包",
    "crafting": "制作",
    "character": "角色",
    "attributes": "属性",
    "perks": "专长",
    "skills": "技能",
    "cyberware": "义体",
    "phone": "手机",
    "vendor": "商店",
    "fast_travel": "快速移动",
    "scanner": "扫描器",
    "quickhack": "快速破解",
    "dialogue": "对话",
    "vehicle": "载具",
    "photo": "拍照模式",
}


def _format_menu_label(menu, submenu=None):
    menu_key = str(menu or "none")
    menu_label = _MENU_LABELS.get(menu_key, menu_key)
    if not submenu:
        return menu_label
    submenu_key = str(submenu)
    submenu_label = _MENU_LABELS.get(submenu_key, submenu_key)
    if submenu_label == menu_label:
        return menu_label
    return f"{menu_label}/{submenu_label}"


def _detail(key, value):
    if value is None or value == "":
        return ""
    return f"{key}={value}"


def _details_suffix(*details):
    parts = [detail for detail in details if detail]
    return " " + " ".join(parts) if parts else ""


def _quantity_suffix(quantity):
    if quantity is None or quantity == "":
        return ""
    return f" x{quantity}"


def _state_game_time_text(state):
    text = state.get("game_time_text")
    if text:
        text = str(text)
    else:
        game_time = state.get("game_time")
        if isinstance(game_time, (int, float)):
            seconds = int(game_time)
            text = f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"
        else:
            text = "unknown"
    rate = state.get("game_time_rate")
    if isinstance(rate, (int, float)):
        text = f"{text} rate={rate:.1f}x"
    return text


def _vehicle_role_label(role):
    role_text = str(role or "")
    if role_text == "driver":
        return "司机"
    if role_text == "passenger":
        return "乘客"
    if role_text == "none":
        return "未乘坐"
    if role_text == "unknown" or not role_text:
        return "未知"
    return role_text


def _braindance_layer_label(layer):
    return {
        "visual": "视频",
        "audio": "音频",
        "thermal": "热能",
    }.get(str(layer or ""), str(layer or "未知"))


def _braindance_mode_label(mode):
    return {
        "editor": "编辑模式",
        "playback": "回放模式",
        "none": "未进入",
    }.get(str(mode or ""), str(mode or "未知"))


def _braindance_action_label(action):
    return {
        "play": "播放",
        "play_pause": "播放/暂停",
        "resume": "继续播放",
        "pause": "暂停",
        "fast_forward": "快进",
        "rewind": "快退",
        "restart": "从头开始",
        "layer_audio": "切换到音频层",
        "layer_visual": "切换到视频层",
        "layer_thermal": "切换到热能层",
        "layer_switch": "切换编码层",
        "camera_switch": "切换视角",
        "input": "操作超梦",
    }.get(str(action or ""), str(action or "操作超梦"))


def _transition_suffix(from_value, to_value):
    if from_value is None and to_value is None:
        return ""
    return f" {from_value}->{to_value}"


def _time_skip_duration_text(body):
    minutes = body.get("deltaMinutes")
    if minutes is None:
        seconds = body.get("deltaSeconds")
        if seconds is None:
            return ""
        try:
            minutes = round(float(seconds) / 60)
        except (TypeError, ValueError):
            return ""
    try:
        minutes = int(round(float(minutes)))
    except (TypeError, ValueError):
        return ""
    if minutes <= 0:
        return ""
    hours, mins = divmod(minutes, 60)
    if hours and mins:
        return f"+{hours}小时{mins}分钟"
    if hours:
        return f"+{hours}小时"
    return f"+{mins}分钟"


def _fast_travel_point_label(body, prefix):
    return (
        body.get(f"{prefix}PointName")
        or body.get(f"{prefix}PointId")
        or "未知地点"
    )


def _format_event(ev):
    event_name = ev.get("eventName") or ev.get("event") or "Event"
    body = ev.get("eventBody", {})
    if event_name in {"ItemAdded", "ItemRemoved"}:
        item = body.get("itemName") or body.get("itemId") or "?"
        quantity = _quantity_suffix(body.get("quantity"))
        if event_name == "ItemAdded":
            return f"[item] 玩家 获得 {item}{quantity}"
        return f"[item] 玩家 失去 {item}{quantity}"
    if event_name == "FastTravelRequested":
        target = _fast_travel_point_label(body, "to")
        source = _fast_travel_point_label(body, "from")
        return (
            f"[fast-travel] 玩家 触发快速移动 到 {target}"
            f"{_details_suffix(_detail('from', source if source != '未知地点' else None))}"
        )
    if event_name in {"FastTravelCompleted", "PositionJump"}:
        distance = body.get("distance")
        source = body.get("source") or "unknown"
        distance_text = f"distance={distance:.1f}m" if isinstance(distance, (int, float)) else ""
        if event_name == "FastTravelCompleted":
            target = _fast_travel_point_label(body, "to")
            return f"[fast-travel] 玩家 完成快速移动 到 {target}{_details_suffix(distance_text, _detail('source', source))}"
        return f"[position] 玩家 位置跳转{_details_suffix(distance_text, _detail('source', source))}"
    if event_name == "TimeSkipped":
        from_time = body.get("fromTime") or "未知时间"
        to_time = body.get("toTime") or "未知时间"
        duration = _time_skip_duration_text(body)
        duration_suffix = f" ({duration})" if duration else ""
        rate = body.get("timeRate")
        rate_detail = f" rate={rate:.1f}x" if isinstance(rate, (int, float)) else ""
        return f"[time] 玩家 使用时间跳转 {from_time} -> {to_time}{duration_suffix}{rate_detail}"
    if event_name == "UiActionRequested":
        menu = body.get("menu") or "unknown"
        submenu = body.get("submenu")
        action_name = body.get("actionName") or "?"
        target = _format_menu_label(menu, submenu)
        return f"[ui] 玩家 请求界面动作 {target}{_details_suffix(_detail('action', action_name))}"
    if event_name == "UiMenuStateChanged":
        action = "打开菜单" if body.get("isInMenu") else "关闭菜单"
        source = body.get("source") or "unknown"
        return f"[ui] 玩家 {action}{_details_suffix(_detail('source', source))}"
    if event_name == "UiMenuNav":
        menu = body.get("menu") or "none"
        submenu = body.get("submenu")
        previous_menu = body.get("fromMenu") or "none"
        previous_submenu = body.get("fromSubmenu")
        current = _format_menu_label(menu, submenu)
        previous = _format_menu_label(previous_menu, previous_submenu)
        return f"[ui] 玩家 切换菜单 {previous} -> {current}"
    if event_name == "KitSignal":
        module = body.get("module") or "kit"
        kit_event = body.get("event") or "?"
        menu = body.get("menu")
        submenu = body.get("submenu")
        context = body.get("context")
        menu_detail = _format_menu_label(menu, submenu) if menu else None
        return (
            f"[kit:{module}] 系统 发出 {kit_event}"
            f"{_details_suffix(_detail('menu', menu_detail), _detail('context', context))}"
        )
    if event_name in {"BraindanceStarted", "BraindanceEnded"}:
        mode = _braindance_mode_label(body.get("braindanceMode"))
        source = body.get("source")
        action = "开始超梦" if event_name == "BraindanceStarted" else "结束超梦"
        return f"[braindance] 玩家 {action}{_details_suffix(_detail('mode', mode), _detail('source', source))}"
    if event_name == "BraindanceModeChanged":
        from_mode = _braindance_mode_label(body.get("from"))
        to_mode = _braindance_mode_label(body.get("to") or body.get("braindanceMode"))
        return f"[braindance] 玩家 切换超梦视角 {from_mode} -> {to_mode}"
    if event_name == "BraindanceLayerChanged":
        from_layer = _braindance_layer_label(body.get("from"))
        to_layer = _braindance_layer_label(body.get("to") or body.get("braindanceLayer"))
        return f"[braindance] 玩家 切换编码层 {from_layer} -> {to_layer}"
    if event_name == "BraindanceAction":
        action = _braindance_action_label(body.get("braindanceAction"))
        raw_action = body.get("actionName")
        layer = _braindance_layer_label(body.get("braindanceLayer")) if body.get("braindanceLayer") else None
        return f"[braindance] 玩家 {action}{_details_suffix(_detail('layer', layer), _detail('input', raw_action))}"
    if event_name == "BraindanceControlHint":
        action = _braindance_action_label(body.get("braindanceAction"))
        text = body.get("uiText")
        return f"[braindance-ui] UI 显示超梦动作 {action}{_details_suffix(_detail('text', text))}"
    if event_name == "BraindanceScan":
        name = body.get("scanName") or body.get("targetName") or "未知目标"
        kind = body.get("scanKind") or "target"
        layer = _braindance_layer_label(body.get("braindanceLayer")) if body.get("braindanceLayer") else None
        return f"[braindance-scan] 玩家 扫描 {name}{_details_suffix(_detail('kind', kind), _detail('layer', layer))}"
    if event_name in {"GameSessionStarted", "GameSessionEnded", "SaveLoaded", "GameSaved"}:
        if event_name == "GameSessionStarted":
            action = "开始会话"
        elif event_name == "GameSessionEnded":
            action = "结束会话"
        elif event_name == "SaveLoaded":
            action = "读取存档"
        else:
            action = "保存游戏"
        save_timestamp = body.get("saveTimestamp")
        session_key = body.get("sessionKey")
        save_index = body.get("saveIndex")
        save_name = body.get("saveName")
        save_location = body.get("saveLocation")
        details = []
        if save_name:
            details.append(f"name={save_name}")
        if save_index is not None:
            details.append(f"index={save_index}")
        if save_location:
            details.append(f"location={save_location}")
        if save_timestamp is not None:
            details.append(f"saveTimestamp={save_timestamp}")
        if session_key is not None:
            details.append(f"sessionKey={session_key}")
        suffix = " " + " ".join(details) if details else ""
        return f"[session] 游戏 {action}{suffix}"
    if event_name in {"HealingItemUsed", "GrenadeUsed"}:
        item = body.get("itemName") or body.get("itemId") or "未知物品"
        action_name = body.get("actionName")
        slot = body.get("slot")
        slot_index = body.get("slotIndex")
        slot_label = f"{slot}[{slot_index}]" if slot and slot_index is not None else slot
        if event_name == "HealingItemUsed":
            return f"[quickslot] 玩家 使用生命回复药剂 {item}{_details_suffix(_detail('slot', slot_label), _detail('input', action_name))}"
        return f"[quickslot] 玩家 使用手雷 {item}{_details_suffix(_detail('slot', slot_label), _detail('input', action_name))}"
    if event_name in {"HealingItemChanged", "GrenadeChanged"}:
        from_item = body.get("fromItemName") or body.get("fromItemId") or "空"
        to_item = body.get("toItemName") or body.get("toItemId") or "空"
        slot = body.get("slot")
        slot_index = body.get("slotIndex")
        slot_label = f"{slot}[{slot_index}]" if slot and slot_index is not None else slot
        if event_name == "HealingItemChanged":
            return f"[quickslot] 玩家 切换生命回复药剂 {from_item} -> {to_item}{_details_suffix(_detail('slot', slot_label))}"
        return f"[quickslot] 玩家 切换手雷 {from_item} -> {to_item}{_details_suffix(_detail('slot', slot_label))}"
    if event_name == "EquipmentChanged":
        slot = body.get("slot") or "?"
        slot_index = body.get("slotIndex")
        slot_label = f"{slot}[{slot_index}]" if slot_index is not None else slot
        from_item = body.get("fromItemName") or body.get("fromItemId") or "空"
        to_item = body.get("toItemName") or body.get("toItemId") or "空"
        return f"[equipment] 玩家 将 {slot_label} 从 {from_item} 切换为 {to_item}"
    if event_name in {"DialogueStarted", "DialogueEnded"}:
        action = "开始对话" if event_name == "DialogueStarted" else "结束对话"
        tier = body.get("sceneTier")
        source = body.get("source") or "unknown"
        return f"[dialogue] 玩家 {action}{_details_suffix(_detail('sceneTier', tier), _detail('source', source))}"
    if event_name == "DialogueChoiceSelected":
        choice_text = body.get("choiceText") or body.get("choiceCaption") or body.get("choiceTweakDBName") or "?"
        choice_index = body.get("choiceIndex")
        success = body.get("isSuccess")
        resolved = body.get("choiceResolved")
        reason = body.get("choiceDebugReason")
        suffix = ""
        if choice_index is not None:
            suffix += f" idx={choice_index}"
        if success is not None:
            suffix += f" success={success}"
        if resolved is False:
            suffix += " unresolved"
        if reason:
            suffix += f" reason={reason}"
        return f"[dialogue] 玩家 选择 {choice_text}{suffix}"
    if event_name in {"PhoneCallIncoming", "PhoneCallStarted", "PhoneCallEnded", "PhoneCallStateChanged"}:
        contact = body.get("contactName") or body.get("contactId") or body.get("caller") or body.get("addressee") or "unknown"
        if event_name == "PhoneCallIncoming":
            action_text = f"{contact} 呼叫玩家"
        elif event_name == "PhoneCallStarted":
            if body.get("isPlayerCalling"):
                action_text = f"玩家 呼叫 {contact}"
            else:
                action_text = f"玩家 接听 {contact}"
        elif event_name == "PhoneCallEnded":
            action_text = f"玩家 结束与 {contact} 的通话"
        else:
            action_text = f"通话 状态变化 {contact}"
        phase = body.get("callPhase")
        mode = body.get("callMode")
        direction = "拨出" if body.get("isPlayerCalling") else "接入"
        source = body.get("source") or "unknown"
        details = []
        if phase:
            details.append(f"phase={phase}")
        if mode:
            details.append(f"mode={mode}")
        details.append(f"direction={direction}")
        details.append(f"source={source}")
        return f"[phone] {action_text} {' '.join(details)}"
    if event_name in {"CombatStarted", "CombatEnded", "CombatStateChanged"}:
        if event_name == "CombatStarted":
            action = "进入战斗"
        elif event_name == "CombatEnded":
            action = "脱离战斗"
        else:
            action = "战斗状态变化"
        state = body.get("combatState")
        source = body.get("combatSource") or body.get("source") or "unknown"
        return f"[combat] 玩家 {action}{_details_suffix(_detail('state', state), _detail('source', source))}"
    if event_name in {"VehicleEntered", "VehicleExited", "VehicleCameraChanged", "VehicleSeatChanged"}:
        if event_name == "VehicleEntered":
            action = "进入载具"
        elif event_name == "VehicleExited":
            action = "离开载具"
        elif event_name == "VehicleSeatChanged":
            action = "切换载具座位"
        else:
            action = "切换载具视角"
        camera = body.get("vehicleCamera")
        role = _vehicle_role_label(body.get("vehicleRole"))
        source = body.get("vehicleSource") or body.get("source") or "unknown"
        return f"[vehicle] 玩家 {action}{_details_suffix(_detail('role', role), _detail('camera', camera), _detail('source', source))}"
    if event_name == "VehicleSummonRequested":
        action_name = body.get("actionName")
        action_type = body.get("actionType")
        return f"[vehicle] 玩家 呼叫载具{_details_suffix(_detail('input', action_name), _detail('type', action_type))}"
    if event_name in {"ScannerOpened", "ScannerClosed", "QuickHackOpened", "QuickHackClosed"}:
        if event_name.startswith("Scanner"):
            ui_name = "扫描器"
        else:
            ui_name = "快速破解界面"
        action = "打开" if event_name.endswith("Opened") else "关闭"
        context = body.get("hackingContext")
        source = body.get("hackingSource") or body.get("source") or "unknown"
        return f"[hacking] 玩家 {action}{ui_name}{_details_suffix(_detail('context', context), _detail('source', source))}"
    if event_name == "ScannerTargetChanged":
        target = body.get("targetName") or body.get("targetRecordId") or body.get("targetId") or "target"
        distance = body.get("distance")
        if isinstance(distance, (int, float)):
            return f"[scanner] {target} 被扫描 distance={distance:.1f}m"
        return f"[scanner] {target} 被扫描"
    if event_name == "ScannerContext":
        target = body.get("targetName") or body.get("targetRecordId") or body.get("targetId") or "target"
        actions = body.get("availableActions") or ""
        if actions:
            return f"[scanner] {target} 可用动作={actions}"
        return f"[scanner] {target} 无可用动作"
    if event_name == "QuickHackActionCandidate":
        action_name = body.get("actionName") or "input"
        action_type = body.get("actionType") or "unknown"
        value = body.get("actionValue")
        target = body.get("targetName") or body.get("targetRecordId") or body.get("targetId") or "target"
        actions = body.get("availableActions") or ""
        primary = body.get("primaryAction") or ""
        confidence = body.get("quickHackActionConfidence")
        action_source = body.get("quickHackActionSource")
        suffix = _details_suffix(_detail('confidence', confidence), _detail('action_source', action_source))
        if primary:
            return f"[quickhack-action] 玩家 对 {target} 使用 {primary} input={action_name} type={action_type} value={value}{suffix}"
        if actions:
            return f"[quickhack-action] 玩家 对 {target} 使用 one_of={actions} input={action_name} type={action_type} value={value}{suffix}"
        return f"[quickhack-action] 玩家 对 {target} 触发 input={action_name} type={action_type} value={value}{suffix}"
    if event_name == "ScannerInputAction":
        action_name = body.get("actionName") or "input"
        action_type = body.get("actionType") or "unknown"
        value = body.get("actionValue")
        return f"[scanner-input] 玩家 按下 {action_name} type={action_type} value={value}"
    if event_name == "ScannerUiText":
        kind = body.get("uiTextKind") or "text"
        text = body.get("uiText") or ""
        raw = body.get("uiTextRaw")
        source = body.get("uiTextSource")
        arg = body.get("uiTextArgIndex")
        details = []
        if raw and raw != text:
            details.append(f"raw={raw}")
        if source:
            details.append(f"src={source}")
        if arg:
            details.append(f"arg={arg}")
        suffix = (" " + " ".join(details)) if details else ""
        return f"[scanner-ui-text] UI 显示 {kind}={text}{suffix}".rstrip()
    if event_name == "QuickHackDataSelected":
        target = body.get("targetName") or body.get("quickHackDataTargetName") or body.get("targetRecordId") or body.get("targetId") or "target"
        action_name = body.get("actionName") or body.get("quickHackDataName") or body.get("quickHackDataActionRecordId") or "quickhack"
        source = body.get("quickHackActionSource")
        return f"[quickhack-data] 选中 {target} / {action_name}{_details_suffix(_detail('source', source))}"
    if event_name == "QuickHackUsed":
        target = body.get("targetName") or body.get("targetRecordId") or body.get("targetId") or "target"
        action_name = body.get("actionName") or "quickhack"
        confidence = body.get("quickHackActionConfidence")
        action_source = body.get("quickHackActionSource")
        return f"[quickhack] 玩家 对 {target} 使用 {action_name}{_details_suffix(_detail('confidence', confidence), _detail('action_source', action_source))}"
    if event_name in {
        "AttributeBought",
        "NewPerkBought",
        "PerkBought",
        "AttributeRefunded",
        "NewPerkRefunded",
        "PerkRefunded",
        "LevelChanged",
    }:
        if event_name == "LevelChanged":
            target = "等级"
        elif event_name in {"AttributeBought", "AttributeRefunded"}:
            target = body.get("attributeName") or body.get("attributeType") or "attribute"
        else:
            target = body.get("perkName") or body.get("perkType") or "perk"
        from_value = body.get("from")
        to_value = body.get("to")
        action = {
            "AttributeBought": "提升属性",
            "AttributeRefunded": "返还属性",
            "NewPerkBought": "学习专长",
            "PerkBought": "学习专长",
            "NewPerkRefunded": "返还专长",
            "PerkRefunded": "返还专长",
            "LevelChanged": "提升人物",
        }.get(event_name, event_name)
        return f"[character] 玩家 {action} {target}{_transition_suffix(from_value, to_value)}"
    if event_name in {"NearbyEnemyDied", "NearbyUnitDied"}:
        distance = body.get("distance")
        name = body.get("entityName") or body.get("entityId") or "unknown"
        entity_id = body.get("entityId")
        confidence = body.get("enemyConfidence") or "unknown"
        kill_number = body.get("killNumber")
        groups = body.get("targetGroups")
        label = "enemy" if body.get("isEnemy") else "unit"
        prefix = f"nearby {label} died #{kill_number}" if kill_number else f"nearby {label} died"
        suffix_parts = []
        if entity_id:
            suffix_parts.append(f"id={entity_id}")
        if groups:
            suffix_parts.append(f"groups={groups}")
        source = body.get("source")
        if source:
            suffix_parts.append(f"source={source}")
        suffix = f" {' '.join(suffix_parts)}" if suffix_parts else ""
        label_text = "敌人" if label == "enemy" else "单位"
        if isinstance(distance, (int, float)):
            return f"[combat] {label_text} {name} 死亡 distance={distance:.1f}m confidence={confidence}{suffix}"
        return f"[combat] {label_text} {name} 死亡 confidence={confidence}{suffix}"
    if event_name.startswith("Quest"):
        from_state = _format_enum_name(body.get("from"), QUEST_STATE_NAMES)
        to_state = _format_enum_name(body.get("to"), QUEST_STATE_NAMES)
        title = body.get("title") or "?"
        action = {
            "QuestStarted": "开始",
            "QuestSucceeded": "完成",
            "QuestFailed": "失败",
            "QuestStateChanged": "状态变化",
        }.get(event_name, event_name)
        return f"[quest] 任务 {title} {action} ({from_state}->{to_state})"
    if event_name == "TrackedObjectiveChanged":
        from_title = body.get("fromTitle") or body.get("fromHash") or "none"
        to_title = body.get("toTitle") or body.get("toHash") or "none"
        return f"[objective] 玩家 切换追踪目标 {from_title} -> {to_title}"
    if event_name == "TrackedObjectiveCleared":
        from_title = body.get("fromTitle") or body.get("fromHash") or "none"
        return f"[objective] 玩家 清除追踪目标 {from_title}"
    if event_name in {"ObjectiveStateChanged", "TrackedObjectiveStateChanged"}:
        from_state = _format_enum_name(body.get("from"), QUEST_STATE_NAMES)
        to_state = _format_enum_name(body.get("to"), QUEST_STATE_NAMES)
        title = body.get("objectiveTitle") or body.get("title") or body.get("trackedTitle") or "?"
        return f"[objective] 目标 {title} 状态变化 ({from_state}->{to_state})"
    return f"[{event_name}] 系统 记录事件 {body or ev}"


_UI_DISCOVERY_NOISE_ACTIONS = {
    "mousex",
    "mousey",
    "cameramousex",
    "cameramousey",
    "uifakecamera",
    "uitutorfakecamera",
    "devicechanged",
}

_UI_DISCOVERY_NOISE_TYPES = {
    "RELATIVE_CHANGE",
    "BUTTON_HOLD_PROGRESS",
}


def _normalize_action_name(name):
    return re.sub(r"[^a-z0-9]", "", str(name or "").lower())


def _discovery_action_candidate(normalized_action):
    if normalized_action == "openmapmenu":
        return "map_request"
    if normalized_action == "openpausemenu":
        return "pause_menu"
    if normalized_action in {"closemenusinglekey", "uicancel", "cancel", "back"}:
        return "close_or_back"
    if "worldmap" in normalized_action:
        return "map_internal"
    if "craft" in normalized_action:
        return "inventory_crafting_internal"
    if "equip" in normalized_action:
        return "inventory_equipment_internal"
    if "attribute" in normalized_action or "perk" in normalized_action:
        return "character_internal"
    return None


def _discovery_row_candidate(row, normalized_action):
    menu = row.get("menu")
    submenu = row.get("submenu")
    if menu:
        return f"{menu}/{submenu}" if submenu else menu
    return _discovery_action_candidate(normalized_action)


def _summarize_ui_discovery(rows, include_noise=False):
    buckets = {}
    actions_seen = 0
    noise_skipped = 0

    for row in rows:
        if row.get("event") != "ui_discovery_action":
            continue
        actions_seen += 1
        action_name = row.get("action_name") or ""
        normalized = row.get("normalized_action") or _normalize_action_name(action_name)
        action_type = row.get("action_type") or ""
        is_noise = normalized in _UI_DISCOVERY_NOISE_ACTIONS or action_type in _UI_DISCOVERY_NOISE_TYPES
        if is_noise and not include_noise:
            noise_skipped += 1
            continue

        bucket = buckets.setdefault(
            normalized,
            {
                "action_name": action_name,
                "normalized_action": normalized,
                "candidate": _discovery_row_candidate(row, normalized),
                "count": 0,
                "types": set(),
                "first_game_time": row.get("game_time"),
                "last_game_time": row.get("game_time"),
            },
        )
        bucket["count"] += 1
        if action_type:
            bucket["types"].add(action_type)
        if bucket["first_game_time"] is None:
            bucket["first_game_time"] = row.get("game_time")
        bucket["last_game_time"] = row.get("game_time")

    actions = []
    for bucket in buckets.values():
        item = dict(bucket)
        item["types"] = sorted(item["types"])
        actions.append(item)
    actions.sort(key=lambda item: (item.get("first_game_time") is None, item.get("first_game_time"), item["action_name"]))

    return {
        "rows": len(rows),
        "actions_seen": actions_seen,
        "noise_skipped": noise_skipped,
        "unique_actions": len(actions),
        "actions": actions,
    }


def _journal_localization_map(journal_all):
    entries = (journal_all or {}).get("entries", [])
    localized = {}
    for entry in entries:
        entry_hash = _parse_int_like(entry.get("hash"))
        if entry_hash is not None:
            localized[entry_hash] = entry
    return localized


def _usable_localized_text(entry, *keys):
    for key in keys:
        value = entry.get(key)
        if not isinstance(value, str):
            continue
        value = value.strip()
        if value and not value.startswith("LocKey#"):
            return value
    return None


def _merge_localized_journal_data(base_data, journal_all):
    localized = _journal_localization_map(journal_all)
    stats = {
        "runtime_entries": len((journal_all or {}).get("entries", [])),
        "matched_hashes": 0,
        "quest_titles": 0,
        "quest_descriptions": 0,
        "phase_titles": 0,
        "objective_descriptions": 0,
    }

    for quest in base_data:
        quest_hash = _parse_int_like(quest.get("hash"))
        quest_entry = localized.get(quest_hash)
        if quest_entry:
            stats["matched_hashes"] += 1
            title = _usable_localized_text(quest_entry, "title")
            description = _usable_localized_text(quest_entry, "description")
            if title:
                quest["title"] = title
                quest["title_raw"] = quest_entry.get("title_raw")
                stats["quest_titles"] += 1
            if description:
                quest["description"] = description
                quest["description_raw"] = quest_entry.get("description_raw")
                stats["quest_descriptions"] += 1

        for phase in quest.get("phases", []) or []:
            phase_hash = _parse_int_like(phase.get("hash"))
            phase_entry = localized.get(phase_hash)
            if phase_entry:
                stats["matched_hashes"] += 1
                phase_title = _usable_localized_text(phase_entry, "title")
                if phase_title:
                    phase["title"] = phase_title
                    phase["title_raw"] = phase_entry.get("title_raw")
                    stats["phase_titles"] += 1

            for objective in phase.get("objectives", []) or []:
                objective_hash = _parse_int_like(objective.get("hash"))
                objective_entry = localized.get(objective_hash)
                if not objective_entry:
                    continue
                stats["matched_hashes"] += 1
                description = _usable_localized_text(objective_entry, "description", "title")
                if description:
                    objective["description"] = description
                    objective["description_raw"] = (
                        objective_entry.get("description_raw")
                        or objective_entry.get("title_raw")
                    )
                    stats["objective_descriptions"] += 1

    return base_data, stats


def _format_enum_name(value, names):
    value = _parse_int_like(value)
    name = names.get(value)
    if name is None:
        return "Unknown"
    return name


def _journal_class_label(class_name):
    labels = {
        "gameJournalQuest": "[quest]",
        "gameJournalQuestPhase": "[phase]",
        "gameJournalQuestObjective": "[objective]",
    }
    return labels.get(class_name, f"[{class_name or '?'}]")


def main():
    parser = argparse.ArgumentParser(description="Cyberpunk 2077 live monitor tools")
    parser.add_argument("--mod-dir", default=None, help="Override CET bridge mod directory")
    subparsers = parser.add_subparsers(dest="command")

    monitor_parser = subparsers.add_parser("monitor", help="Show live state, quests, tracked objective, journal, and events")
    monitor_parser.add_argument(
        "--write-jsonl",
        action="store_true",
        help="Write monitor-time signal rows to JSONL",
    )
    monitor_parser.add_argument(
        "--jsonl-path",
        default=None,
        help="Explicit JSONL output path. Default uses the monitor start time as filename.",
    )
    monitor_parser.add_argument(
        "--jsonl-dir",
        default=None,
        help="Directory for default JSONL output path. Default: CET mod directory.",
    )
    monitor_parser.add_argument(
        "--jsonl-state",
        action="store_true",
        help="Also write StateSnapshot rows once per second.",
    )
    monitor_parser.add_argument(
        "--jsonl-state-interval",
        type=float,
        default=None,
        help="Seconds between StateSnapshot rows. Implies --jsonl-state. Default: off.",
    )
    monitor_parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show active quest, journal, and tracked-objective panels by periodically running LIST_* commands.",
    )
    monitor_parser.add_argument(
        "--no-quests",
        action="store_true",
        help="Do not periodically run LIST_QUESTS in monitor mode.",
    )
    monitor_parser.add_argument(
        "--no-journal",
        action="store_true",
        help="Do not periodically run LIST_JOURNAL in monitor mode.",
    )
    monitor_parser.add_argument(
        "--no-tracked",
        action="store_true",
        help="Do not periodically run LIST_TRACKED_OBJECTIVE in monitor mode.",
    )
    monitor_parser.add_argument(
        "--quest-refresh-interval",
        type=float,
        default=5.0,
        help="Seconds between LIST_QUESTS/LIST_JOURNAL refreshes. Default: 5.",
    )
    monitor_parser.add_argument(
        "--tracked-refresh-interval",
        type=float,
        default=1.0,
        help="Seconds between LIST_TRACKED_OBJECTIVE refreshes. Default: 1.",
    )
    monitor_parser.add_argument(
        "--recent-events",
        type=int,
        default=DEFAULT_RECENT_EVENT_LIMIT,
        help=f"Number of recent event stream lines to show. Default: {DEFAULT_RECENT_EVENT_LIMIT}.",
    )
    subparsers.add_parser("inventory", help="Print current inventory from GET_INVENTORY")
    subparsers.add_parser("equipment", help="Print current equipped item slots from GET_EQUIPMENT")
    subparsers.add_parser("time", help="Print current in-game time from GET_TIME")
    subparsers.add_parser("journal", help="Refresh and print current active quest journal subtree")
    journal_all_parser = subparsers.add_parser(
        "journal-all",
        help="Refresh full quest journal tree and merge localized text into the static quest JSON",
    )
    journal_all_parser.add_argument(
        "--base",
        default=DEFAULT_JOURNAL_QUEST_DATA,
        help="Base full quest JSON to preserve paths/types/map pins. Default: assets/journal_quest_data.json",
    )
    journal_all_parser.add_argument(
        "--out",
        default=DEFAULT_ZH_JOURNAL_QUEST_DATA,
        help="Merged localized quest JSON output. Default: assets/journal_quest_data_zh.json",
    )
    journal_all_parser.add_argument(
        "--raw-out",
        default=None,
        help="Optional path for raw LIST_JOURNAL_ALL output before merging.",
    )
    journal_all_parser.add_argument(
        "--wait",
        type=float,
        default=8.0,
        help="Seconds to wait for the CET command. Full journal export can take a few seconds.",
    )
    journal_all_parser.add_argument(
        "--no-merge",
        action="store_true",
        help="Only print/write raw journal_all data instead of merging with the base JSON.",
    )
    subparsers.add_parser("tracked", help="Refresh and print current tracked objective")
    subparsers.add_parser("ui-discovery-start", help="Start raw UI discovery logging")
    subparsers.add_parser("ui-discovery-stop", help="Stop raw UI discovery logging")
    ui_discovery_parser = subparsers.add_parser("ui-discovery", help="Print captured raw UI discovery rows")
    ui_discovery_parser.add_argument("--limit", type=int, default=200)
    ui_summary_parser = subparsers.add_parser("ui-discovery-summary", help="Summarize captured UI discovery actions")
    ui_summary_parser.add_argument("--limit", type=int, default=None)
    ui_summary_parser.add_argument("--include-noise", action="store_true")
    subparsers.add_parser("kit-signals-start", help="Start cp2077-cet-kit GameUI/GameSession verification logging")
    subparsers.add_parser("kit-signals-stop", help="Stop cp2077-cet-kit verification logging")
    kit_signals_parser = subparsers.add_parser("kit-signals", help="Print captured cp2077-cet-kit signal rows")
    kit_signals_parser.add_argument("--limit", type=int, default=200)
    subparsers.add_parser("blackboard-defs", help="Dump and print filtered UI/menu blackboard definitions")
    subparsers.add_parser("ui-blackboard-snapshot", help="Dump and print targeted UI blackboard values")
    ui_blackboard_history_parser = subparsers.add_parser("ui-blackboard-history", help="Print appended UI blackboard snapshots")
    ui_blackboard_history_parser.add_argument("--limit", type=int, default=10)
    subparsers.add_parser("quickslot-blackboard", help="Dump and print quickslot blackboard values")
    quickslot_blackboard_history_parser = subparsers.add_parser(
        "quickslot-blackboard-history",
        help="Print appended quickslot blackboard snapshots",
    )
    quickslot_blackboard_history_parser.add_argument("--limit", type=int, default=10)
    subparsers.add_parser("quickslot-blackboard-watch-start", help="Start quickslot blackboard change logging")
    subparsers.add_parser("quickslot-blackboard-watch-stop", help="Stop quickslot blackboard change logging")
    quickslot_blackboard_watch_parser = subparsers.add_parser(
        "quickslot-blackboard-watch",
        help="Print captured quickslot blackboard change rows",
    )
    quickslot_blackboard_watch_parser.add_argument("--limit", type=int, default=200)
    subparsers.add_parser("ui-menu-state", help="Print latest cached UI menu/submenu state")
    item_parser = subparsers.add_parser("item", help="Print current quantity for one item id")
    item_parser.add_argument("item_id")

    args = parser.parse_args()
    bridge = CyberpunkBridge(mod_dir=args.mod_dir or MOD_DIR)

    if args.command in {None, "monitor"}:
        record_path = None
        if getattr(args, "write_jsonl", False):
            record_path = getattr(args, "jsonl_path", None)
            if not record_path:
                record_dir = getattr(args, "jsonl_dir", None) or bridge.mod_dir
                if not record_dir:
                    parser.error("--write-jsonl requires CP2077_MOD_DIR/--mod-dir, --jsonl-dir, or --jsonl-path")
                record_path = _default_record_path(record_dir)
        state_interval_arg = getattr(args, "jsonl_state_interval", None)
        if state_interval_arg is not None:
            record_state_interval = state_interval_arg
        elif getattr(args, "jsonl_state", False):
            record_state_interval = 1.0
        else:
            record_state_interval = 0.0
        verbose = bool(getattr(args, "verbose", False))
        run_monitor(
            bridge,
            record_jsonl_path=record_path,
            record_state_interval=record_state_interval,
            refresh_tracked=(verbose and not getattr(args, "no_tracked", False)),
            refresh_quests=(verbose and not getattr(args, "no_quests", False)),
            refresh_journal=(verbose and not getattr(args, "no_journal", False)),
            tracked_refresh_interval=max(float(getattr(args, "tracked_refresh_interval", 1.0)), 0.1),
            quest_refresh_interval=max(float(getattr(args, "quest_refresh_interval", 5.0)), 0.1),
            recent_event_limit=max(int(getattr(args, "recent_events", DEFAULT_RECENT_EVENT_LIMIT)), 1),
        )
    elif args.command == "inventory":
        response, _ = bridge.list_inventory()
        snapshot = bridge.read_inventory_snapshot()
        if response and response.startswith("ERROR"):
            snapshot["response"] = response
        print(json.dumps(snapshot, ensure_ascii=False, indent=2))
    elif args.command == "equipment":
        response, snapshot = bridge.list_equipment()
        result = snapshot or {"items": []}
        result["response"] = response
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "time":
        print(json.dumps(bridge.get_time(), ensure_ascii=False, indent=2))
    elif args.command == "item":
        response, data = bridge.query_item_quantity(args.item_id)
        result = data or {"id": args.item_id, "qty": None}
        result["response"] = response
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "journal":
        response, data = bridge.list_journal()
        result = data or {}
        result["response"] = response
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "journal-all":
        response, data = bridge.list_journal_all(wait=max(float(args.wait), 0.1))
        result = data or {}
        result["response"] = response
        if args.raw_out:
            result["raw_output_path"] = _write_json(args.raw_out, result)
        if args.no_merge:
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return
        if not isinstance(data, dict) or not data.get("entries"):
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return
        base_path = os.path.abspath(args.base)
        out_path = os.path.abspath(args.out)
        base_data = _read_json(base_path)
        merged_data, stats = _merge_localized_journal_data(base_data, data)
        written_path = _write_json(out_path, merged_data)
        print(json.dumps({
            "response": response,
            "base": base_path,
            "output": written_path,
            "raw_output": result.get("raw_output_path"),
            "stats": stats,
        }, ensure_ascii=False, indent=2))
    elif args.command == "tracked":
        response, data = bridge.list_tracked_objective()
        result = data or {}
        result["response"] = response
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "ui-discovery-start":
        response = bridge.start_ui_discovery()
        print(response or "no response")
    elif args.command == "ui-discovery-stop":
        response = bridge.stop_ui_discovery()
        print(response or "no response")
    elif args.command == "ui-discovery":
        rows = bridge.read_ui_discovery(limit=args.limit)
        print(json.dumps({"count": len(rows), "rows": rows}, ensure_ascii=False, indent=2))
    elif args.command == "ui-discovery-summary":
        rows = bridge.read_ui_discovery(limit=args.limit)
        print(json.dumps(_summarize_ui_discovery(rows, include_noise=args.include_noise), ensure_ascii=False, indent=2))
    elif args.command == "kit-signals-start":
        response = bridge.start_kit_signals()
        print(response or "no response")
    elif args.command == "kit-signals-stop":
        response = bridge.stop_kit_signals()
        print(response or "no response")
    elif args.command == "kit-signals":
        rows = bridge.read_kit_signals(limit=args.limit)
        print(json.dumps({"count": len(rows), "rows": rows}, ensure_ascii=False, indent=2))
    elif args.command == "blackboard-defs":
        response, data = bridge.dump_blackboard_defs()
        result = data or {"count": 0, "rows": []}
        result["response"] = response
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "ui-blackboard-snapshot":
        response, data = bridge.dump_ui_blackboard_snapshot()
        result = data or {"count": 0, "rows": []}
        result["response"] = response
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "ui-blackboard-history":
        rows = bridge.read_ui_blackboard_snapshot_history(limit=args.limit)
        print(json.dumps({"count": len(rows), "snapshots": rows}, ensure_ascii=False, indent=2))
    elif args.command == "quickslot-blackboard":
        response, data = bridge.dump_quickslot_blackboard_snapshot()
        result = data or {"count": 0, "rows": []}
        result["response"] = response
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "quickslot-blackboard-history":
        rows = bridge.read_quickslot_blackboard_snapshot_history(limit=args.limit)
        print(json.dumps({"count": len(rows), "snapshots": rows}, ensure_ascii=False, indent=2))
    elif args.command == "quickslot-blackboard-watch-start":
        response = bridge.start_quickslot_blackboard_watch()
        print(response or "no response")
    elif args.command == "quickslot-blackboard-watch-stop":
        response = bridge.stop_quickslot_blackboard_watch()
        print(response or "no response")
    elif args.command == "quickslot-blackboard-watch":
        rows = bridge.read_quickslot_blackboard_watch(limit=args.limit)
        print(json.dumps({"count": len(rows), "rows": rows}, ensure_ascii=False, indent=2))
    elif args.command == "ui-menu-state":
        response, data = bridge.get_ui_menu_state()
        result = data or {"is_in_menu": None, "menu": None, "submenu": None}
        result["response"] = response
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
