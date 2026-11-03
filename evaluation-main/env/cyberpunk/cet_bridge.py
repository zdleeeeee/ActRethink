import json
import time
import os
import math
import re
import subprocess

from .event_log import EventLog
from .zh_assets import (
    enrich_equipment_snapshot,
    enrich_inventory_snapshot,
    enrich_normalized_event,
)

MOD_DIR_ENV = "CP2077_MOD_DIR"
BRIDGE_MOD_NAME = "cp2077_bridge"
BRIDGE_MODULES = ("init.lua", "GameUI.lua", "GameSession.lua")


def _get_mod_dir():
    configured = os.environ.get(MOD_DIR_ENV, "")
    if configured:
        return configured

    config_path = os.path.expanduser("~/.cp2077_jsonl_recorder/config.json")
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            mod_dir = json.load(f).get("mod_dir")
        if _looks_like_bridge_mod_dir(mod_dir):
            return mod_dir
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        pass

    discovered = _default_bridge_mod_dir()
    return discovered or ""


def _looks_like_bridge_mod_dir(path):
    if not path or not os.path.isdir(path):
        return False
    return all(os.path.isfile(os.path.join(path, name)) for name in BRIDGE_MODULES)


def _default_bridge_mod_dir():
    tails = os.path.join(
        "steamapps",
        "common",
        "Cyberpunk 2077",
        "bin",
        "x64",
        "plugins",
        "cyber_engine_tweaks",
        "mods",
        BRIDGE_MOD_NAME,
    )
    roots = []
    for drive in ("C", "D", "E", "F", "G"):
        roots.extend(
            [
                f"{drive}:/SteamLibrary",
                f"{drive}:/Steam",
                f"{drive}:/Program Files (x86)/Steam",
                f"{drive}:/Program Files/Steam",
                f"/mnt/{drive.lower()}/SteamLibrary",
                f"/mnt/{drive.lower()}/Steam",
                f"/mnt/{drive.lower()}/Program Files (x86)/Steam",
                f"/mnt/{drive.lower()}/Program Files/Steam",
            ]
        )
    for root in roots:
        candidate = os.path.join(root, tails)
        if _looks_like_bridge_mod_dir(candidate):
            return candidate
    return None


MOD_DIR = _get_mod_dir()
GAME_PROCESS_NAMES = {"cyberpunk2077.exe", "cyberpunk2077"}

QUEST_STATE_NAMES = {
    0: "Undefined",
    1: "Inactive",
    2: "Active",
    3: "Succeeded",
    4: "Failed",
}

QUEST_TYPE_NAMES = {
    0: "MainQuest",
    1: "SideQuest",
    2: "MinorQuest",
    3: "StreetStory",
    4: "CyberPsycho",
    5: "Contract",
    6: "VehicleQuest",
    7: "ApartmentQuest",
}


def _read_json_file(path, default=None, retries=8, delay=0.025):
    """Read a mod-owned JSON file that may be briefly locked while CET rewrites it."""
    for attempt in range(retries):
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                return json.loads(f.read())
        except (FileNotFoundError, PermissionError, json.JSONDecodeError):
            if attempt == retries - 1:
                return default
            time.sleep(delay)
        except OSError:
            if attempt == retries - 1:
                return default
            time.sleep(delay)
    return default


def _read_text_file(path, default=None, retries=8, delay=0.025):
    for attempt in range(retries):
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                return f.read()
        except (FileNotFoundError, PermissionError):
            if attempt == retries - 1:
                return default
            time.sleep(delay)
        except OSError:
            if attempt == retries - 1:
                return default
            time.sleep(delay)
    return default


def _write_text_file(path, content, retries=8, delay=0.025):
    for attempt in range(retries):
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(delay)
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(delay)


def _process_name_matches(name):
    process_name = os.path.basename(str(name or "")).lower()
    return process_name in GAME_PROCESS_NAMES


def _tasklist_game_process_running():
    tasklist_candidates = []
    system_root = os.environ.get("SystemRoot")
    if system_root:
        tasklist_candidates.append(os.path.join(system_root, "System32", "tasklist.exe"))
    tasklist_candidates.extend(
        [
            "/mnt/c/Windows/System32/tasklist.exe",
            "tasklist.exe",
        ]
    )

    run_kwargs = {}
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        run_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

    for tasklist in tasklist_candidates:
        try:
            result = subprocess.run(
                [tasklist, "/FI", "IMAGENAME eq Cyberpunk2077.exe", "/NH"],
                capture_output=True,
                text=True,
                timeout=1.0,
                check=False,
                **run_kwargs,
            )
        except (FileNotFoundError, OSError, subprocess.SubprocessError):
            continue
        output = f"{result.stdout}\n{result.stderr}".lower()
        if "cyberpunk2077.exe" in output:
            return True
        if "no tasks are running" in output or "信息:" in output:
            return False
    return None


def _psutil_game_process_running():
    try:
        import psutil
    except ImportError:
        return None

    try:
        for proc in psutil.process_iter(["name", "exe"]):
            try:
                info = proc.info
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            if _process_name_matches(info.get("name")) or _process_name_matches(info.get("exe")):
                return True
    except (psutil.Error, OSError):
        return None
    return False


class CyberpunkBridge:
    """通过文件 I/O 与游戏内 CET mod 通信"""

    def __init__(self, mod_dir=MOD_DIR):
        self.mod_dir = mod_dir
        self.state_file = os.path.join(mod_dir, "state.json")
        self.command_file = os.path.join(mod_dir, "command.txt")
        self.response_file = os.path.join(mod_dir, "response.txt")
        self.quests_file = os.path.join(mod_dir, "quests.json")
        self.journal_file = os.path.join(mod_dir, "journal.json")
        self.journal_all_file = os.path.join(mod_dir, "journal_all.json")
        self.tracked_objective_file = os.path.join(mod_dir, "tracked_objective.json")
        self.inventory_file = os.path.join(mod_dir, "inventory.json")
        self.equipment_file = os.path.join(mod_dir, "equipment.json")
        self.item_quantity_file = os.path.join(mod_dir, "item_quantity.json")
        self.development_state_file = os.path.join(mod_dir, "development_state.json")
        self.events_file = os.path.join(mod_dir, "events.jsonl")
        self.ui_discovery_file = os.path.join(mod_dir, "ui_discovery.jsonl")
        self.ui_menu_state_file = os.path.join(mod_dir, "ui_menu_state.json")
        self.blackboard_defs_file = os.path.join(mod_dir, "blackboard_defs.json")
        self.ui_blackboard_snapshot_file = os.path.join(mod_dir, "ui_blackboard_snapshot.json")
        self.ui_blackboard_snapshot_history_file = os.path.join(mod_dir, "ui_blackboard_snapshot.jsonl")
        self.quickslot_blackboard_snapshot_file = os.path.join(mod_dir, "quickslot_blackboard_snapshot.json")
        self.quickslot_blackboard_snapshot_history_file = os.path.join(mod_dir, "quickslot_blackboard_snapshot.jsonl")
        self.quickslot_blackboard_watch_file = os.path.join(mod_dir, "quickslot_blackboard_watch.jsonl")
        self.kit_signals_file = os.path.join(mod_dir, "kit_signals.jsonl")
        self.event_log = EventLog(self.events_file, normalizer=self.normalize_event)
        self._game_process_cache_time = 0
        self._game_process_cache_value = None

    def state_file_age(self):
        """Return seconds since state.json was last updated, or None if unavailable."""
        try:
            return time.time() - os.path.getmtime(self.state_file)
        except (FileNotFoundError, OSError):
            return None

    def is_state_fresh(self, max_age):
        if max_age is None or max_age <= 0:
            return True
        age = self.state_file_age()
        return age is not None and age <= max_age

    def detect_game_process_running(self, cache_ttl=2.0):
        now = time.time()
        if cache_ttl and now - self._game_process_cache_time < cache_ttl:
            return self._game_process_cache_value

        psutil_running = _psutil_game_process_running()
        tasklist_running = None
        if psutil_running is not True:
            tasklist_running = _tasklist_game_process_running()

        if psutil_running is True or tasklist_running is True:
            running = True
        elif tasklist_running is False:
            running = False
        elif os.name != "nt" and tasklist_running is None:
            running = None
        elif psutil_running is None:
            running = None
        else:
            running = False

        self._game_process_cache_time = now
        self._game_process_cache_value = running
        return self._game_process_cache_value

    def is_game_process_running(self, cache_ttl=2.0):
        return bool(self.detect_game_process_running(cache_ttl=cache_ttl))

    def read_state(self, max_age=None):
        """读取游戏当前状态（CET mod 每帧更新）"""
        if not self.is_state_fresh(max_age):
            return None
        state = _read_json_file(self.state_file)
        if state is None:
            return None
        self._enrich_state(state)
        return state

    def _enrich_state(self, state):
        if "heading" not in state:
            fwd_x = state.get("fwd_x")
            fwd_y = state.get("fwd_y")
            if fwd_x is not None and fwd_y is not None:
                state["heading"] = (math.degrees(math.atan2(fwd_x, fwd_y)) + 360.0) % 360.0
        return state

    def send_command(self, cmd, wait=0.15):
        """发送命令给游戏，等待并返回响应"""
        if not os.path.isdir(self.mod_dir):
            raise FileNotFoundError(
                f"CP2077 mod dir does not exist: {self.mod_dir}. "
                f"Set {MOD_DIR_ENV}."
            )
        _write_text_file(self.response_file, "")
        _write_text_file(self.command_file, cmd)
        deadline = time.time() + max(float(wait), 0.0)
        response = ""
        while time.time() < deadline:
            time.sleep(0.025)
            response = _read_text_file(self.response_file, default="")
            if response:
                return response
        return _read_text_file(self.response_file)

    def get_position(self):
        state = self.read_state()
        return (state["x"], state["y"], state["z"]) if state else None

    def get_forward(self):
        state = self.read_state()
        return (state["fwd_x"], state["fwd_y"], state["fwd_z"]) if state else None

    def get_health(self):
        state = self.read_state()
        return state["health"] if state else None

    def read_quests(self):
        """读取最近一次 LIST_QUESTS 生成的任务列表。"""
        return _read_json_file(self.quests_file)

    def list_quests(self, wait=0.5):
        """请求游戏刷新 active quest 列表并返回 quests.json 内容。"""
        response = self.send_command("LIST_QUESTS", wait=wait)
        quests = self.read_quests()
        return response, quests

    def read_journal(self):
        """读取最近一次 LIST_JOURNAL 生成的 active quest subtree。"""
        return _read_json_file(self.journal_file)

    def list_journal(self, wait=0.8):
        """请求游戏刷新 active quest 的 phase/objective 快照并返回 journal.json。"""
        response = self.send_command("LIST_JOURNAL", wait=wait)
        journal = self.read_journal()
        return response, journal

    def read_journal_all(self):
        """读取最近一次 LIST_JOURNAL_ALL 生成的完整 quest/phase/objective tree。"""
        return _read_json_file(self.journal_all_file)

    def list_journal_all(self, wait=4.0):
        """请求游戏刷新完整 quest/phase/objective 快照并返回 journal_all.json。"""
        response = self.send_command("LIST_JOURNAL_ALL", wait=wait)
        journal = self.read_journal_all()
        return response, journal

    def read_tracked_objective(self):
        """读取最近一次 LIST_TRACKED_OBJECTIVE 生成的当前追踪 objective。"""
        return _read_json_file(self.tracked_objective_file)

    def list_tracked_objective(self, wait=0.8):
        """请求游戏刷新当前追踪 objective 的轻量快照并返回 tracked_objective.json。"""
        response = self.send_command("LIST_TRACKED_OBJECTIVE", wait=wait)
        tracked_objective = self.read_tracked_objective()
        return response, tracked_objective

    def normalize_event(self, event):
        """Convert mod-native event rows into a Genshin-like event schema."""
        if "eventName" in event:
            enrich_normalized_event(event)
            return event

        raw_name = event.get("event", "Event")
        event_name_map = {
            "quest_started": "QuestStarted",
            "quest_succeeded": "QuestSucceeded",
            "quest_failed": "QuestFailed",
            "quest_state_changed": "QuestStateChanged",
            "tracked_objective_changed": "TrackedObjectiveChanged",
            "tracked_objective_cleared": "TrackedObjectiveCleared",
            "tracked_objective_state_changed": "TrackedObjectiveStateChanged",
            "objective_state_changed": "ObjectiveStateChanged",
            "fast_travel_requested": "FastTravelRequested",
            "fast_travel_completed": "FastTravelCompleted",
            "position_jump": "PositionJump",
            "time_skipped": "TimeSkipped",
            "ui_menu_state_changed": "UiMenuStateChanged",
            "ui_menu_nav": "UiMenuNav",
            "ui_action_requested": "UiActionRequested",
            "kit_signal": "KitSignal",
            "braindance_started": "BraindanceStarted",
            "braindance_ended": "BraindanceEnded",
            "braindance_mode_changed": "BraindanceModeChanged",
            "braindance_layer_changed": "BraindanceLayerChanged",
            "braindance_action": "BraindanceAction",
            "braindance_control_hint": "BraindanceControlHint",
            "braindance_scan": "BraindanceScan",
            "game_session_started": "GameSessionStarted",
            "game_session_ended": "GameSessionEnded",
            "save_loaded": "SaveLoaded",
            "game_saved": "GameSaved",
            "equipment_changed": "EquipmentChanged",
            "healing_item_used": "HealingItemUsed",
            "healing_item_changed": "HealingItemChanged",
            "grenade_used": "GrenadeUsed",
            "grenade_changed": "GrenadeChanged",
            "dialogue_started": "DialogueStarted",
            "dialogue_ended": "DialogueEnded",
            "dialogue_choice_selected": "DialogueChoiceSelected",
            "phone_call_incoming": "PhoneCallIncoming",
            "phone_call_started": "PhoneCallStarted",
            "phone_call_ended": "PhoneCallEnded",
            "phone_call_state_changed": "PhoneCallStateChanged",
            "combat_started": "CombatStarted",
            "combat_ended": "CombatEnded",
            "combat_state_changed": "CombatStateChanged",
            "vehicle_entered": "VehicleEntered",
            "vehicle_exited": "VehicleExited",
            "vehicle_camera_changed": "VehicleCameraChanged",
            "vehicle_seat_changed": "VehicleSeatChanged",
            "vehicle_summon_requested": "VehicleSummonRequested",
            "scanner_opened": "ScannerOpened",
            "scanner_closed": "ScannerClosed",
            "quickhack_opened": "QuickHackOpened",
            "quickhack_closed": "QuickHackClosed",
            "scanner_ui_text": "ScannerUiText",
            "scanner_target_changed": "ScannerTargetChanged",
            "scanner_context": "ScannerContext",
            "scanner_input_action": "ScannerInputAction",
            "quickhack_action_candidate": "QuickHackActionCandidate",
            "quickhack_data_selected": "QuickHackDataSelected",
            "quickhack_used": "QuickHackUsed",
            "attribute_bought": "AttributeBought",
            "new_perk_bought": "NewPerkBought",
            "perk_bought": "PerkBought",
            "attribute_refunded": "AttributeRefunded",
            "new_perk_refunded": "NewPerkRefunded",
            "perk_refunded": "PerkRefunded",
            "level_changed": "LevelChanged",
            "nearby_enemy_died": "NearbyEnemyDied",
            "nearby_unit_died": "NearbyUnitDied",
            "add": "ItemAdded",
            "remove": "ItemRemoved",
        }
        event_name = event_name_map.get(raw_name, raw_name)

        if raw_name.startswith("quest_"):
            body = {
                "questHash": event.get("hash"),
                "title": event.get("title"),
                "type": event.get("type"),
                "from": event.get("from"),
                "to": event.get("to"),
            }
        elif raw_name in {
            "tracked_objective_changed",
            "tracked_objective_cleared",
            "tracked_objective_state_changed",
            "objective_state_changed",
        }:
            body = {
                "hash": event.get("hash"),
                "title": event.get("title"),
                "class": event.get("class"),
                "state": event.get("state"),
                "from": event.get("from"),
                "to": event.get("to"),
                "fromHash": event.get("from_hash"),
                "fromTitle": event.get("from_title"),
                "fromClass": event.get("from_class"),
                "toHash": event.get("to_hash"),
                "toTitle": event.get("to_title"),
                "toClass": event.get("to_class"),
                "trackedHash": event.get("tracked_hash"),
                "trackedTitle": event.get("tracked_title"),
                "trackedClass": event.get("tracked_class"),
                "trackedState": event.get("tracked_state"),
                "objectiveHash": event.get("objective_hash"),
                "objectiveTitle": event.get("objective_title"),
                "objectiveClass": event.get("objective_class"),
                "objectiveState": event.get("objective_state"),
                "phaseHash": event.get("phase_hash"),
                "phaseTitle": event.get("phase_title"),
                "questHash": event.get("quest_hash"),
                "questTitle": event.get("quest_title"),
            }
        elif raw_name == "fast_travel_requested":
            body = {
                "request": event.get("request"),
                "fromPointId": event.get("from_point_id"),
                "fromPointName": event.get("from_point_name"),
                "fromPointDistrict": event.get("from_point_district"),
                "toPointId": event.get("to_point_id"),
                "toPointName": event.get("to_point_name"),
                "toPointDistrict": event.get("to_point_district"),
            }
        elif raw_name in {"fast_travel_completed", "position_jump"}:
            body = {
                "fromX": event.get("from_x"),
                "fromY": event.get("from_y"),
                "fromZ": event.get("from_z"),
                "toX": event.get("to_x"),
                "toY": event.get("to_y"),
                "toZ": event.get("to_z"),
                "distance": event.get("distance"),
                "durationMs": event.get("duration_ms"),
                "source": event.get("source"),
                "fromPointId": event.get("from_point_id"),
                "fromPointName": event.get("from_point_name"),
                "fromPointDistrict": event.get("from_point_district"),
                "toPointId": event.get("to_point_id"),
                "toPointName": event.get("to_point_name"),
                "toPointDistrict": event.get("to_point_district"),
            }
        elif raw_name == "time_skipped":
            body = {
                "fromTime": event.get("from_time"),
                "toTime": event.get("to_time"),
                "fromTotalSeconds": event.get("from_total_seconds"),
                "toTotalSeconds": event.get("to_total_seconds"),
                "deltaSeconds": event.get("delta_seconds"),
                "deltaMinutes": event.get("delta_minutes"),
                "realDeltaSeconds": event.get("real_delta_seconds"),
                "timeRate": event.get("time_rate"),
                "source": event.get("source"),
            }
        elif raw_name == "ui_action_requested":
            body = {
                "menu": event.get("menu"),
                "submenu": event.get("submenu"),
                "actionName": event.get("action_name"),
                "actionType": event.get("action_type"),
                "actionValue": event.get("action_value"),
            }
        elif raw_name == "ui_menu_state_changed":
            body = {
                "from": event.get("from"),
                "to": event.get("to"),
                "isInMenu": event.get("is_in_menu"),
                "source": event.get("source"),
            }
        elif raw_name == "ui_menu_nav":
            body = {
                "menu": event.get("menu"),
                "submenu": event.get("submenu"),
                "fromMenu": event.get("from_menu"),
                "fromSubmenu": event.get("from_submenu"),
                "scenario": event.get("scenario"),
                "rawItem": event.get("raw_item"),
                "source": event.get("source"),
            }
        elif raw_name == "kit_signal":
            body = {
                "module": event.get("module"),
                "event": event.get("kit_event"),
                "menu": event.get("menu"),
                "submenu": event.get("submenu"),
                "lastMenu": event.get("last_menu"),
                "lastSubmenu": event.get("last_submenu"),
                "context": event.get("context"),
                "lastContext": event.get("last_context"),
                "camera": event.get("camera"),
                "lastCamera": event.get("last_camera"),
                "isLoaded": event.get("is_loaded"),
                "isMenu": event.get("is_menu"),
                "isLoading": event.get("is_loading"),
                "isDefault": event.get("is_default"),
                "isScene": event.get("is_scene"),
                "isScanner": event.get("is_scanner"),
                "isQuickHack": event.get("is_quick_hack"),
                "isPopup": event.get("is_popup"),
                "isWheel": event.get("is_wheel"),
                "isDevice": event.get("is_device"),
                "isVehicle": event.get("is_vehicle"),
                "isFastTravel": event.get("is_fast_travel"),
                "isBraindance": event.get("is_braindance"),
                "isCyberspace": event.get("is_cyberspace"),
                "isJohnny": event.get("is_johnny"),
                "isPossessed": event.get("is_possessed"),
                "isFlashback": event.get("is_flashback"),
                "isPhoto": event.get("is_photo"),
                "isShard": event.get("is_shard"),
                "isTutorial": event.get("is_tutorial"),
                "isEditor": event.get("is_editor"),
                "isPaused": event.get("is_paused"),
                "isBlurred": event.get("is_blurred"),
                "isDead": event.get("is_dead"),
                "timestamp": event.get("timestamp"),
                "sessionKey": event.get("session_key"),
                "source": event.get("source"),
            }
        elif raw_name.startswith("braindance_"):
            body = {
                "from": event.get("from"),
                "to": event.get("to"),
                "isBraindance": event.get("is_braindance"),
                "braindanceMode": event.get("braindance_mode"),
                "braindanceLayer": event.get("braindance_layer"),
                "braindanceAction": event.get("braindance_action"),
                "braindanceContext": event.get("braindance_context"),
                "camera": event.get("camera"),
                "uiText": event.get("ui_text"),
                "scanName": event.get("scan_name"),
                "scanKind": event.get("scan_kind"),
                "targetId": event.get("target_id"),
                "targetName": event.get("target_name"),
                "targetClass": event.get("target_class"),
                "actionName": event.get("action_name"),
                "normalizedAction": event.get("normalized_action"),
                "actionType": event.get("action_type"),
                "actionValue": event.get("action_value"),
                "actionObject": event.get("action_object"),
                "source": event.get("source"),
            }
        elif raw_name in {"game_session_started", "game_session_ended", "save_loaded", "game_saved"}:
            body = {
                "saveTimestamp": event.get("save_timestamp"),
                "sessionKey": event.get("session_key"),
                "isTemporary": event.get("is_temporary"),
                "saveIndex": event.get("save_index"),
                "saveName": event.get("save_name"),
                "saveLocation": event.get("save_location"),
                "saveQuest": event.get("save_quest"),
                "isLoaded": event.get("is_loaded"),
                "isPaused": event.get("is_paused"),
                "isBlurred": event.get("is_blurred"),
                "isDead": event.get("is_dead"),
                "source": event.get("source"),
            }
        elif raw_name == "equipment_changed":
            body = {
                "slot": event.get("slot"),
                "slotIndex": event.get("slot_index"),
                "fromItemId": event.get("from_item_id"),
                "toItemId": event.get("to_item_id"),
                "source": event.get("source"),
            }
        elif raw_name in {"healing_item_used", "grenade_used"}:
            body = {
                "itemKind": event.get("item_kind"),
                "itemId": event.get("item_id"),
                "itemName": event.get("item_name"),
                "quantity": event.get("qty"),
                "slot": event.get("slot"),
                "slotIndex": event.get("slot_index"),
                "actionName": event.get("action_name"),
                "normalizedAction": event.get("normalized_action"),
                "actionType": event.get("action_type"),
                "actionValue": event.get("action_value"),
                "actionObject": event.get("action_object"),
                "equipmentSource": event.get("equipment_source"),
                "statusEffectId": event.get("status_effect_id"),
                "statusEffectType": event.get("status_effect_type"),
                "statusEffectName": event.get("status_effect_name"),
                "statusEffectTags": event.get("status_effect_tags"),
                "source": event.get("source"),
            }
        elif raw_name in {"healing_item_changed", "grenade_changed"}:
            body = {
                "itemKind": event.get("item_kind"),
                "slot": event.get("slot"),
                "slotIndex": event.get("slot_index"),
                "fromItemId": event.get("from_item_id"),
                "toItemId": event.get("to_item_id"),
                "source": event.get("source"),
            }
        elif raw_name in {"dialogue_started", "dialogue_ended"}:
            body = {
                "from": event.get("from"),
                "to": event.get("to"),
                "sceneTier": event.get("scene_tier"),
                "source": event.get("source"),
            }
        elif raw_name == "dialogue_choice_selected":
            body = {
                "choiceIndex": event.get("choice_idx"),
                "choiceGlobalIndex": event.get("choice_global_idx"),
                "choiceText": event.get("choice_text"),
                "choiceCaption": event.get("choice_caption"),
                "choiceTweakDBName": event.get("choice_tweakdb_name"),
                "choiceTweakDBID": event.get("choice_tweakdb_id"),
                "choiceType": event.get("choice_type"),
                "visualizerType": event.get("visualizer_type"),
                "isSuccess": event.get("is_success"),
                "choiceHubId": event.get("choice_hub_id"),
                "choiceHubTitle": event.get("choice_hub_title"),
                "choiceLocalizedName": event.get("choice_localized_name"),
                "choiceInputAction": event.get("choice_input_action"),
                "choiceSource": event.get("choice_source"),
                "choiceResolved": event.get("choice_resolved"),
                "choiceIsDialog": event.get("choice_is_dialog"),
                "choiceDebugReason": event.get("choice_debug_reason"),
                "choiceDebugValueType": event.get("choice_debug_value_type"),
                "choiceDebugValue": event.get("choice_debug_value"),
                "choiceDebugCacheSource": event.get("choice_debug_cache_source"),
                "choiceDebugCacheHubCount": event.get("choice_debug_cache_hub_count"),
                "choiceDebugCacheActiveHubId": event.get("choice_debug_cache_active_hub_id"),
                "choiceDebugCacheSelectedIndex": event.get("choice_debug_cache_selected_index"),
                "choiceDebugCacheActiveCount": event.get("choice_debug_cache_active_count"),
                "choiceDebugCacheGlobalCount": event.get("choice_debug_cache_global_count"),
                "choiceDebugStateHasData": event.get("choice_debug_state_has_data"),
                "choiceDebugStateDataType": event.get("choice_debug_state_data_type"),
                "source": event.get("source"),
            }
        elif raw_name in {
            "phone_call_incoming",
            "phone_call_started",
            "phone_call_ended",
            "phone_call_state_changed",
        }:
            body = {
                "from": event.get("from"),
                "to": event.get("to"),
                "callPhase": event.get("call_phase"),
                "callPhaseRaw": event.get("call_phase_raw"),
                "callMode": event.get("call_mode"),
                "callModeRaw": event.get("call_mode_raw"),
                "callVisuals": event.get("call_visuals"),
                "callVisualsRaw": event.get("call_visuals_raw"),
                "isAudioCall": event.get("is_audio_call"),
                "isPlayerCalling": event.get("is_player_calling"),
                "isPlayerTriggered": event.get("is_player_triggered"),
                "isRejectable": event.get("is_rejectable"),
                "showAvatar": event.get("show_avatar"),
                "contactId": event.get("contact_id"),
                "contactName": event.get("contact_name"),
                "caller": event.get("caller"),
                "addressee": event.get("addressee"),
                "isPhoneCallActive": event.get("is_phone_call_active"),
                "phoneStatusEffect": event.get("phone_status_effect"),
                "source": event.get("source"),
            }
        elif raw_name in {"combat_started", "combat_ended", "combat_state_changed"}:
            body = {
                "from": event.get("from"),
                "to": event.get("to"),
                "isInCombat": event.get("is_in_combat"),
                "combatState": event.get("combat_state"),
                "combatSource": event.get("combat_source"),
                "source": event.get("source"),
            }
        elif raw_name in {"vehicle_entered", "vehicle_exited", "vehicle_camera_changed", "vehicle_seat_changed"}:
            body = {
                "from": event.get("from"),
                "to": event.get("to"),
                "isInVehicle": event.get("is_in_vehicle"),
                "vehicleCamera": event.get("vehicle_camera"),
                "vehicleRole": event.get("vehicle_role"),
                "vehicleCanControl": event.get("vehicle_can_control"),
                "vehicleSource": event.get("vehicle_source"),
                "source": event.get("source"),
            }
        elif raw_name == "vehicle_summon_requested":
            body = {
                "actionName": event.get("action_name"),
                "normalizedAction": event.get("normalized_action"),
                "actionType": event.get("action_type"),
                "actionValue": event.get("action_value"),
                "actionObject": event.get("action_object"),
                "source": event.get("source"),
            }
        elif raw_name in {
            "scanner_opened",
            "scanner_closed",
            "quickhack_opened",
            "quickhack_closed",
            "scanner_ui_text",
            "scanner_target_changed",
            "scanner_context",
            "scanner_input_action",
            "quickhack_action_candidate",
            "quickhack_data_selected",
            "quickhack_used",
        }:
            body = {
                "from": event.get("from"),
                "to": event.get("to"),
                "isHackingUi": event.get("is_hacking_ui"),
                "isScanner": event.get("is_scanner"),
                "isQuickHack": event.get("is_quick_hack"),
                "hackingContext": event.get("hacking_context"),
                "hackingSource": event.get("hacking_source"),
                "uiTextKind": event.get("ui_text_kind"),
                "uiText": event.get("ui_text"),
                "uiTextRaw": event.get("ui_text_raw"),
                "uiTextArgIndex": event.get("ui_text_arg_index"),
                "uiTextSource": event.get("ui_text_source"),
                "uiTextObjectDebug": event.get("ui_text_object_debug"),
                "uiTextSeq": event.get("ui_text_seq"),
                "uiTextHistory": event.get("ui_text_history"),
                "targetId": event.get("target_id"),
                "targetName": event.get("target_name"),
                "targetClass": event.get("target_class"),
                "targetRecordId": event.get("target_record_id"),
                "targetGroups": event.get("target_groups"),
                "targetX": event.get("target_x"),
                "targetY": event.get("target_y"),
                "targetZ": event.get("target_z"),
                "isTargetEnemy": event.get("is_target_enemy"),
                "targetConfidence": event.get("target_confidence"),
                "availableActions": event.get("available_actions"),
                "availableActionCount": event.get("available_action_count"),
                "primaryAction": event.get("primary_action"),
                "quickHackActionConfidence": event.get("quickhack_action_confidence"),
                "quickHackActionSource": event.get("quickhack_action_source"),
                "quickHackDataName": event.get("quickhack_data_name"),
                "quickHackDataActionId": event.get("quickhack_data_action_id"),
                "quickHackDataRecordId": event.get("quickhack_data_record_id"),
                "quickHackDataActionRecordId": event.get("quickhack_data_action_record_id"),
                "quickHackDataTargetId": event.get("quickhack_data_target_id"),
                "quickHackDataTargetName": event.get("quickhack_data_target_name"),
                "quickHackDataDebug": event.get("quickhack_data_debug"),
                "distance": event.get("distance"),
                "actionName": event.get("action_name"),
                "normalizedAction": event.get("normalized_action"),
                "actionType": event.get("action_type"),
                "actionValue": event.get("action_value"),
                "actionObject": event.get("action_object"),
                "source": event.get("source"),
            }
        elif raw_name in {
            "attribute_bought",
            "new_perk_bought",
            "perk_bought",
            "attribute_refunded",
            "new_perk_refunded",
            "perk_refunded",
            "level_changed",
        }:
            body = {
                "from": event.get("from"),
                "to": event.get("to"),
                "attributeType": event.get("attribute_type"),
                "perkType": event.get("perk_type"),
                "levelType": event.get("level_type"),
                "ownerId": event.get("owner_id"),
                "source": event.get("source"),
            }
        elif raw_name in {"nearby_enemy_died", "nearby_unit_died"}:
            body = {
                "entityId": event.get("entity_id"),
                "entityName": event.get("entity_name"),
                "entityClass": event.get("entity_class"),
                "isEnemy": event.get("is_enemy"),
                "enemyConfidence": event.get("enemy_confidence"),
                "killConfirmed": event.get("kill_confirmed"),
                "killNumber": event.get("kill_number"),
                "targetGroups": event.get("target_groups"),
                "distance": event.get("distance"),
                "radius": event.get("radius"),
                "playerX": event.get("player_x"),
                "playerY": event.get("player_y"),
                "playerZ": event.get("player_z"),
                "npcX": event.get("npc_x"),
                "npcY": event.get("npc_y"),
                "npcZ": event.get("npc_z"),
                "source": event.get("source"),
            }
        elif raw_name in {"add", "remove"}:
            body = {
                "itemId": event.get("id"),
                "quantity": event.get("qty"),
            }
        else:
            body = dict(event)

        game_time = event.get("game_time")
        if game_time is None:
            game_time = event.get("gameTime")

        normalized = {
            "eventName": event_name,
            "eventBody": body,
            "gameTime": game_time,
            "timestamp": time.time(),
            "raw": event,
        }
        enrich_normalized_event(normalized)
        return normalized

    def teleport(self, x, y, z):
        return self.send_command(f"TELEPORT,{x},{y},{z}")

    def teleport_with_rotation(self, x, y, z, yaw):
        return self.send_command(f"TELEPORT_ROT,{x},{y},{z},{yaw}")

    def heal(self):
        return self.send_command("HEAL")

    def get_time(self, wait=0.3):
        response = self.send_command("GET_TIME", wait=wait)
        result = {"response": response}
        if not response or not response.startswith("OK,"):
            return result
        parts = response.split(",", 6)
        if len(parts) < 7:
            return result
        result.update(
            {
                "text": parts[1],
                "day": _parse_int_like(parts[2]),
                "hour": _parse_int_like(parts[3]),
                "minute": _parse_int_like(parts[4]),
                "second": _parse_int_like(parts[5]),
                "total_seconds": _parse_int_like(parts[6]),
            }
        )
        return result

    def set_time(self, hours, minutes):
        return self.send_command(f"SET_TIME,{hours},{minutes}")

    def slow_motion(self, factor):
        return self.send_command(f"SLOW,{factor}")

    def pause(self):
        return self.send_command("PAUSE")

    def resume(self):
        return self.send_command("RESUME")

    def goto_main_menu(self, wait=0.5):
        return self.send_command("GOTO_MAIN_MENU", wait=wait)

    def quicksave(self, wait=1.0):
        """Ask the game to create/update its quicksave slot."""
        return self.send_command("QUICKSAVE", wait=wait)

    def set_journal_state(self, entry_hash, state, notify=1, wait=0.4):
        """Set one JournalManager entry state via ChangeEntryStateByHash.

        state: 0 Undefined, 1 Inactive, 2 Active, 3 Succeeded, 4 Failed.
        notify: 1 DoNotNotify, 2 Notify.
        """
        return self.send_command(
            f"SET_JOURNAL_STATE,{int(entry_hash)},{int(state)},{int(notify)}",
            wait=wait,
        )

    def track_entry(self, entry_hash, wait=0.4):
        """Make one journal entry the currently tracked HUD entry."""
        return self.send_command(f"TRACK_ENTRY,{int(entry_hash)}", wait=wait)

    def set_fact(self, name, value, wait=0.25):
        if "," in name:
            raise ValueError("fact names cannot contain commas")
        return self.send_command(f"SET_FACT,{name},{int(value)}", wait=wait)

    def get_fact(self, name, wait=0.25):
        if "," in name:
            raise ValueError("fact names cannot contain commas")
        return self.send_command(f"GET_FACT,{name}", wait=wait)

    def tail_events(self):
        """生成器：实时 yield normalized events，阻塞式 tail events.jsonl"""
        yield from self.event_log.tail()

    def read_events_since(self, offset=0):
        """读取 offset 之后的新事件，返回 (events, new_offset)。"""
        events, new_offset = self.event_log.read_since(offset)
        self._archive_events(events, "stream")
        return events, new_offset

    def _archive_events(self, events, source):
        path = getattr(self, "eval_event_archive_path", None)
        if not path or not events:
            return
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            for event in events:
                handle.write(json.dumps({
                    "task": getattr(self, "eval_task_id", None),
                    "phase": getattr(self, "eval_phase", None),
                    "source": source,
                    "recorded_at": time.time(), "event": event,
                }, ensure_ascii=False) + "\n")

    def archive_before_load(self):
        # Archive the entire remaining mod file before a load/clear can erase it.
        # These snapshots can duplicate streamed events; source distinguishes them.
        if getattr(self, "eval_event_archive_path", None):
            events, _ = self.event_log.read_since(0)
            self._archive_events(events, "before_load")

    def clear_events(self, wait=0.2):
        """清空事件流；优先让 Lua mod 处理，失败时回退到 Python 直接清空文件。"""
        if getattr(self, "eval_event_archive_path", None):
            events, _ = self.event_log.read_since(0)
            self._archive_events(events, "before_clear")
        response = self.send_command("CLEAR_EVENTS", wait=wait)
        if not response or response.startswith("ERROR:unknown_command"):
            self.event_log.clear()
        return response

    def start_ui_discovery(self, wait=0.2):
        """Enable raw UI discovery logging in the CET mod."""
        return self.send_command("UI_DISCOVERY_START", wait=wait)

    def stop_ui_discovery(self, wait=0.2):
        """Disable raw UI discovery logging in the CET mod."""
        return self.send_command("UI_DISCOVERY_STOP", wait=wait)

    def read_ui_discovery(self, limit=None):
        """Read ui_discovery.jsonl rows emitted by the opt-in discovery logger."""
        text = _read_text_file(self.ui_discovery_file, default="") or ""
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                rows.append({"raw": line})
        if limit is not None:
            return rows[-int(limit):]
        return rows

    def start_kit_signals(self, wait=0.5):
        """Enable cp2077-cet-kit GameUI/GameSession verification logging."""
        return self.send_command("KIT_SIGNALS_START", wait=wait)

    def stop_kit_signals(self, wait=0.2):
        """Disable cp2077-cet-kit verification logging."""
        return self.send_command("KIT_SIGNALS_STOP", wait=wait)

    def read_kit_signals(self, limit=None):
        """Read kit_signals.jsonl rows emitted by the verification logger."""
        text = _read_text_file(self.kit_signals_file, default="") or ""
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                rows.append({"raw": line})
        if limit is not None:
            return rows[-int(limit):]
        return rows

    def dump_blackboard_defs(self, wait=0.5):
        """Ask the CET mod to dump filtered UI/menu blackboard definitions."""
        response = self.send_command("DUMP_BLACKBOARD_DEFS", wait=wait)
        return response, self.read_blackboard_defs()

    def read_blackboard_defs(self):
        """Read the latest filtered blackboard definition dump."""
        return _read_json_file(self.blackboard_defs_file, default={"count": 0, "rows": []})

    def dump_ui_blackboard_snapshot(self, wait=0.5):
        """Ask the CET mod to read current values for targeted UI blackboard fields."""
        response = self.send_command("DUMP_UI_BLACKBOARD_SNAPSHOT", wait=wait)
        return response, self.read_ui_blackboard_snapshot()

    def read_ui_blackboard_snapshot(self):
        """Read the latest targeted UI blackboard value snapshot."""
        return _read_json_file(self.ui_blackboard_snapshot_file, default={"count": 0, "rows": []})

    def read_ui_blackboard_snapshot_history(self, limit=None):
        """Read appended targeted UI blackboard snapshots."""
        text = _read_text_file(self.ui_blackboard_snapshot_history_file, default="") or ""
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                rows.append({"raw": line})
        if limit is not None:
            return rows[-int(limit):]
        return rows

    def dump_quickslot_blackboard_snapshot(self, wait=0.5):
        """Ask the CET mod to read current values for quickslot blackboard fields."""
        response = self.send_command("DUMP_QUICKSLOT_BLACKBOARD", wait=wait)
        return response, self.read_quickslot_blackboard_snapshot()

    def read_quickslot_blackboard_snapshot(self):
        """Read the latest quickslot blackboard value snapshot."""
        return _read_json_file(self.quickslot_blackboard_snapshot_file, default={"count": 0, "rows": []})

    def read_quickslot_blackboard_snapshot_history(self, limit=None):
        """Read appended quickslot blackboard snapshots."""
        text = _read_text_file(self.quickslot_blackboard_snapshot_history_file, default="") or ""
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                rows.append({"raw": line})
        if limit is not None:
            return rows[-int(limit):]
        return rows

    def start_quickslot_blackboard_watch(self, wait=0.5):
        """Start opt-in quickslot blackboard change logging in the CET mod."""
        return self.send_command("QUICKSLOT_BLACKBOARD_WATCH_START", wait=wait)

    def stop_quickslot_blackboard_watch(self, wait=0.2):
        """Stop opt-in quickslot blackboard change logging in the CET mod."""
        return self.send_command("QUICKSLOT_BLACKBOARD_WATCH_STOP", wait=wait)

    def read_quickslot_blackboard_watch(self, limit=None):
        """Read quickslot_blackboard_watch.jsonl rows emitted by the opt-in logger."""
        text = _read_text_file(self.quickslot_blackboard_watch_file, default="") or ""
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                rows.append({"raw": line})
        if limit is not None:
            return rows[-int(limit):]
        return rows

    def get_ui_menu_state(self, wait=0.5):
        """Ask the CET mod to write and return the latest cached UI menu state."""
        response = self.send_command("GET_UI_MENU_STATE", wait=wait)
        return response, self.read_ui_menu_state()

    def read_ui_menu_state(self):
        """Read the latest cached UI menu state."""
        return _read_json_file(
            self.ui_menu_state_file,
            default={"is_in_menu": None, "menu": None, "submenu": None},
        )

    def get_inventory(self):
        """返回背包物品列表，格式: [{"id": "...", "qty": N}, ...]"""
        response, inventory = self.list_inventory()
        if not response or response.startswith("ERROR"):
            return []
        return inventory

    def list_inventory(self, wait=0.5):
        """请求游戏刷新 inventory.json 并返回 (response, items)。"""
        response = self.send_command("GET_INVENTORY", wait=wait)
        inventory = self.read_inventory()
        return response, inventory

    def read_inventory_snapshot(self):
        """读取完整 inventory.json，包括 source/diagnostics/items。"""
        data = _read_json_file(self.inventory_file, default={"items": []})
        if isinstance(data, list):
            data = {"items": data}
        return enrich_inventory_snapshot(data)

    def read_inventory(self):
        """读取最近一次 GET_INVENTORY 生成的 inventory.json。"""
        return self.read_inventory_snapshot().get("items", [])

    def list_equipment(self, wait=0.5):
        """请求游戏刷新 equipment.json 并返回 (response, snapshot)。"""
        response = self.send_command("GET_EQUIPMENT", wait=wait)
        return response, self.read_equipment_snapshot()

    def read_equipment_snapshot(self):
        """读取完整 equipment.json，包括 source/diagnostics/items。"""
        data = _read_json_file(self.equipment_file, default={"items": []})
        if isinstance(data, list):
            data = {"items": data}
        return enrich_equipment_snapshot(data)

    def read_equipment(self):
        """读取最近一次 GET_EQUIPMENT 生成的装备槽列表。"""
        return self.read_equipment_snapshot().get("items", [])

    def read_item_quantity(self):
        """读取最近一次 GET_ITEM_QUANTITY 生成的 item_quantity.json。"""
        return _read_json_file(self.item_quantity_file)

    def query_item_quantity(self, item_id, wait=0.3):
        """请求游戏刷新单个 item 数量并返回 (response, data)。"""
        response = self.send_command(f"GET_ITEM_QUANTITY,{item_id}", wait=wait)
        data = self.read_item_quantity()
        return response, data

    def get_item_quantity(self, item_id, wait=0.3):
        """返回单个 item 当前数量；命令不可用或出错时返回 None。"""
        response, data = self.query_item_quantity(item_id, wait=wait)
        if not response or response.startswith("ERROR"):
            return None
        if not data or data.get("id") != item_id:
            return None
        qty = data.get("qty")
        return _parse_int_like(qty)

    def dump_development_state(self, wait=0.8):
        """Dump current readable player development perk state for signal debugging."""
        response = self.send_command("DUMP_DEVELOPMENT_STATE", wait=wait)
        return response, _read_json_file(self.development_state_file, default={})

    def load_last_checkpoint(self):
        """触发游戏加载最近的存档（mtime 最新的那个）"""
        return self.send_command("LOAD_LAST", wait=0.3)

    def load_save_index(self, index):
        """加载游戏读取菜单中的第 index 个存档。"""
        return self.send_command(f"LOAD_SAVE_INDEX,{int(index)}", wait=0.3)


def _parse_int_like(value):
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    match = re.search(r"[-+]?\d+", str(value).strip())
    if not match:
        return None
    return int(match.group(0))
