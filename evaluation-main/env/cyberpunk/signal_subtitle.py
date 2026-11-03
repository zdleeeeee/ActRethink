import argparse
import base64
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .message_monitor import _format_event as _format_monitor_event


STATE_SIGNAL_TYPE = "cp2077.StateSnapshot"
EVENT_SIGNAL_PREFIX = "cp2077.event."
DEFAULT_CLIP_SECONDS = 5.0
DEFAULT_MAX_EVENTS_PER_BIN = 3
DEFAULT_SUBTITLE_TITLE = "CP2077 Signals"
DEFAULT_BURN_IN_CRF = 20
DEFAULT_BURN_IN_PRESET = "veryfast"


@dataclass
class SignalRow:
    rel_seconds: float
    signal_type: str
    payload: dict
    caption_data: dict = field(default_factory=dict)


@dataclass
class SubtitleBin:
    start: float
    end: float
    labels: set[str] = field(default_factory=set)
    events: list[str] = field(default_factory=list)


def _parse_jsonl_time(value):
    parsed = datetime.fromisoformat(value)
    return parsed.timestamp()


def _parse_filename_time(video_path):
    match = re.search(r"\d{4}-\d{2}-\d{2} \d{2}-\d{2}-\d{2}", Path(video_path).stem)
    if not match:
        raise ValueError(f"Cannot infer start time from video filename: {video_path}")
    parsed = datetime.strptime(match.group(0), "%Y-%m-%d %H-%M-%S")
    return parsed.timestamp()


def _default_frame_sidecar(video_path):
    video = Path(video_path)
    return video.with_name(f"{video.stem}-km-frames.json")


def _read_video_start_time_clock(video_path):
    video = Path(video_path)
    start_file = video.with_name("videoStartTime.txt")
    if not start_file.exists():
        return None

    value = start_file.read_text(encoding="utf-8").strip()
    if not value:
        return None
    return int(value) / 1_000_000_000


def _read_fps_duration(video_path, start_epoch):
    video = Path(video_path)
    fps_file = video.with_name("fps.jsonl")
    if not fps_file.exists():
        return None

    last_epoch = None
    with fps_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            time_text = row.get("time")
            if time_text:
                last_epoch = datetime.fromisoformat(time_text).timestamp()
    if last_epoch is None:
        return None
    return max(0.0, last_epoch - start_epoch)


def _clock_from_video_start_time(video_path):
    start_epoch = _read_video_start_time_clock(video_path)
    if start_epoch is None:
        return None
    return {
        "start_epoch": start_epoch,
        "duration": _read_fps_duration(video_path, start_epoch),
        "source": "videoStartTime.txt",
        "path": str(Path(video_path).with_name("videoStartTime.txt")),
    }


def _read_frame_clock(video_path, frame_json_path=None):
    sidecar = Path(frame_json_path) if frame_json_path else _default_frame_sidecar(video_path)
    if not sidecar.exists():
        video_start_clock = _clock_from_video_start_time(video_path)
        if video_start_clock:
            return video_start_clock
        return {
            "start_epoch": _parse_filename_time(video_path),
            "duration": None,
            "source": "video_filename",
            "path": None,
        }

    try:
        with sidecar.open("r", encoding="utf-8") as handle:
            frames = json.load(handle)
    except (UnicodeDecodeError, json.JSONDecodeError):
        video_start_clock = _clock_from_video_start_time(video_path)
        if video_start_clock:
            video_start_clock["source"] = "videoStartTime.txt"
            video_start_clock["unreadable_frame_sidecar"] = str(sidecar)
            return video_start_clock
        raise
    if not frames:
        raise ValueError(f"Frame sidecar has no rows: {sidecar}")

    first = frames[0]
    last = frames[-1]
    start_epoch = int(first["time_ns"]) / 1_000_000_000
    duration = None
    if last.get("time_rel_ns") is not None:
        duration = int(last["time_rel_ns"]) / 1_000_000_000
    elif last.get("video_ts_ns") is not None:
        duration = int(last["video_ts_ns"]) / 1_000_000_000
    elif last.get("time_ns") is not None:
        duration = int(last["time_ns"]) / 1_000_000_000 - start_epoch

    return {
        "start_epoch": start_epoch,
        "duration": duration,
        "source": "km_frames",
        "path": str(sidecar),
    }


def _read_signal_rows(jsonl_path, video_start_epoch, video_duration=None):
    rows = []
    total = 0
    before = 0
    after = 0
    with Path(jsonl_path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                row = json.loads(line)
                signal = row.get("data") or {}
                signal_type = signal.get("type")
                payload = signal.get("data") or {}
                rel_seconds = _parse_jsonl_time(row["r_time"]) - video_start_epoch
            except Exception as exc:
                raise ValueError(f"Invalid JSONL row {line_number} in {jsonl_path}: {exc}") from exc

            if rel_seconds < 0:
                before += 1
                continue
            if video_duration is not None and rel_seconds > video_duration:
                after += 1
                continue
            caption_data = row.get("caption") or {}
            rows.append(SignalRow(rel_seconds=rel_seconds, signal_type=signal_type, payload=payload, caption_data=caption_data))

    return rows, {"total": total, "kept": len(rows), "before": before, "after": after}


def _screen_label(state):
    if state.get("is_quick_hack"):
        return "QuickHack"
    if state.get("is_scanner"):
        return "Scanner"
    if state.get("is_hacking_ui"):
        return "Hacking"

    in_menu = state.get("is_in_menu")
    menu = state.get("menu")
    submenu = state.get("submenu")
    ui_state = state.get("ui_menu_state")
    if isinstance(ui_state, dict):
        if in_menu is None and ui_state.get("is_in_menu") is not None:
            in_menu = ui_state.get("is_in_menu")
        if not menu and ui_state.get("menu"):
            menu = ui_state.get("menu")
        if not submenu and ui_state.get("submenu"):
            submenu = ui_state.get("submenu")

    if in_menu:
        if menu == "hub" and submenu:
            return f"Hub/{submenu}"
        if menu == "pause_menu":
            return "PauseMenu"
        if menu == "main_menu" and submenu == "load_game":
            return "LoadGame"
        if menu:
            return f"{menu}/{submenu}" if submenu else str(menu)
        return "Menu"

    if state.get("is_dialogue"):
        tier = state.get("scene_tier")
        return f"Dialogue tier={tier}" if tier is not None else "Dialogue"
    return "Gameplay"


def _labels_from_state(state):
    labels = {_screen_label(state)}
    if state.get("is_in_combat"):
        labels.add("Combat")
    if state.get("is_in_vehicle"):
        labels.add("Vehicle")
    if state.get("is_dialogue"):
        labels.add("Dialogue")
    if state.get("is_scanner"):
        labels.add("Scanner")
    if state.get("is_quick_hack"):
        labels.add("QuickHack")
    if state.get("is_hacking_ui"):
        labels.add("Hacking")
    if _screen_label(state) == "Gameplay":
        labels.add("Moving" if state.get("is_moving") else "Idle")
    return labels


def _event_summary(event_name, body):
    if event_name == "SaveLoaded":
        parts = ["SaveLoaded"]
        if body.get("saveName"):
            parts.append(str(body["saveName"]))
        elif body.get("saveIndex") is not None:
            parts.append(f"index={body['saveIndex']}")
        if body.get("saveLocation"):
            parts.append(str(body["saveLocation"]))
        return " ".join(parts)
    if event_name == "GameSessionStarted":
        return "SessionStart"
    if event_name == "GameSessionEnded":
        return "SessionEnd"
    if event_name in {"CombatStarted", "CombatEnded"}:
        return event_name
    if event_name == "CombatStateChanged":
        combat_state = body.get("combatState")
        return f"CombatState={combat_state}" if combat_state is not None else "CombatStateChanged"
    if event_name in {"NearbyEnemyDied", "NearbyUnitDied"}:
        name = body.get("entityName") or ("enemy" if body.get("isEnemy") else "unit")
        distance = body.get("distance")
        if isinstance(distance, (int, float)):
            return f"Death {name} {distance:.1f}m"
        return f"Death {name}"
    if event_name in {"VehicleEntered", "VehicleExited"}:
        role = body.get("vehicleRole")
        return f"{event_name} role={role}" if role else event_name
    if event_name == "VehicleSeatChanged":
        return f"VehicleSeat {body.get('from')}->{body.get('to')}"
    if event_name == "VehicleSummonRequested":
        action = body.get("actionName") or "vehicle"
        return f"VehicleSummon {action}"
    if event_name in {"BraindanceStarted", "BraindanceEnded"}:
        mode = body.get("braindanceMode")
        return f"{event_name} mode={mode}" if mode else event_name
    if event_name == "BraindanceModeChanged":
        return f"BraindanceView {body.get('from')}->{body.get('to')}"
    if event_name == "BraindanceLayerChanged":
        return f"BraindanceLayer {body.get('from')}->{body.get('to')}"
    if event_name == "BraindanceAction":
        action = body.get("braindanceAction") or body.get("actionName") or "input"
        return f"BraindanceAction {action}"
    if event_name == "BraindanceControlHint":
        action = body.get("braindanceAction") or body.get("uiText") or "hint"
        return f"BraindanceHint {action}"
    if event_name == "BraindanceScan":
        target = body.get("scanName") or body.get("targetName") or body.get("targetId") or "target"
        return f"BraindanceScan {target}"
    if event_name in {"DialogueStarted", "DialogueEnded"}:
        tier = body.get("sceneTier")
        return f"{event_name} tier={tier}" if tier is not None else event_name
    if event_name in {"ScannerOpened", "ScannerClosed", "QuickHackOpened", "QuickHackClosed"}:
        return event_name
    if event_name == "ScannerTargetChanged":
        target = body.get("targetName") or body.get("targetRecordId") or body.get("targetId") or "target"
        return f"ScannerTarget {target}"
    if event_name == "ScannerContext":
        target = body.get("targetName") or body.get("targetRecordId") or body.get("targetId") or "target"
        actions = body.get("availableActions") or ""
        return f"Scanner {target} actions={actions}" if actions else f"Scanner {target}"
    if event_name == "ScannerInputAction":
        action = body.get("actionName") or "input"
        action_type = body.get("actionType") or ""
        return f"ScannerInput {action} {action_type}".rstrip()
    if event_name == "QuickHackActionCandidate":
        target = body.get("targetName") or body.get("targetRecordId") or body.get("targetId") or "target"
        action = body.get("actionName") or "input"
        primary = body.get("primaryAction") or ""
        if primary:
            return f"QuickHackAction {action}->{target} primary={primary}"
        return f"QuickHackAction {action}->{target}"
    if event_name == "ScannerUiText":
        kind = body.get("uiTextKind") or "text"
        text = body.get("uiText") or ""
        return f"ScannerUiText {kind} {text}".rstrip()
    if event_name == "QuickHackUsed":
        target = body.get("targetName") or body.get("targetRecordId") or body.get("targetId") or "target"
        action = body.get("actionName") or "quickhack"
        return f"QuickHack {action}->{target}"
    if event_name in {"HealingItemUsed", "GrenadeUsed"}:
        item = body.get("itemName") or body.get("itemId") or "item"
        if event_name == "HealingItemUsed":
            return f"HealingItemUsed {item}"
        return f"GrenadeUsed {item}"
    if event_name in {"HealingItemChanged", "GrenadeChanged"}:
        from_item = body.get("fromItemName") or body.get("fromItemId") or "empty"
        to_item = body.get("toItemName") or body.get("toItemId") or "empty"
        if event_name == "HealingItemChanged":
            return f"HealingItemChanged {from_item}->{to_item}"
        return f"GrenadeChanged {from_item}->{to_item}"
    if event_name in {"AttributeBought", "AttributeRefunded"}:
        attribute_type = body.get("attributeName") or body.get("attributeType") or "attribute"
        to_value = body.get("to")
        return f"{event_name} {attribute_type}={to_value}" if to_value is not None else f"{event_name} {attribute_type}"
    if event_name == "LevelChanged":
        to_value = body.get("to")
        return f"LevelChanged level={to_value}" if to_value is not None else "LevelChanged"
    if event_name in {"NewPerkBought", "PerkBought", "NewPerkRefunded", "PerkRefunded"}:
        perk_type = body.get("perkName") or body.get("perkType") or "perk"
        to_value = body.get("to")
        return f"{event_name} {perk_type}={to_value}" if to_value is not None else f"{event_name} {perk_type}"
    if event_name == "UiMenuNav":
        menu = body.get("menu") or "menu"
        submenu = body.get("submenu")
        return f"UI {menu}/{submenu}" if submenu else f"UI {menu}"
    if event_name == "UiMenuStateChanged":
        return "MenuOpened" if body.get("isInMenu") else "MenuClosed"
    if event_name == "PositionJump":
        distance = body.get("distance")
        if isinstance(distance, (int, float)):
            return f"PositionJump {distance:.0f}m"
        return "PositionJump"
    if event_name == "TimeSkipped":
        from_time = body.get("fromTime") or "?"
        to_time = body.get("toTime") or "?"
        minutes = body.get("deltaMinutes")
        if isinstance(minutes, (int, float)):
            return f"TimeSkipped {from_time}->{to_time} +{minutes:.0f}m"
        return f"TimeSkipped {from_time}->{to_time}"
    return None


def _labels_from_event(event_name, body):
    labels = set()
    if event_name == "SaveLoaded":
        labels.add("SaveLoaded")
    elif event_name == "GameSessionStarted":
        labels.add("SessionStart")
    elif event_name == "GameSessionEnded":
        labels.add("SessionEnd")
    elif event_name.startswith("Combat"):
        labels.add("CombatEvent")
        if event_name == "CombatStarted":
            labels.add("Combat")
    elif event_name in {"NearbyEnemyDied", "NearbyUnitDied"}:
        labels.add("NearbyUnitDeath")
        if body.get("isEnemy") or body.get("enemyConfidence") == "IsHostile":
            labels.add("Combat")
    elif event_name.startswith("Vehicle"):
        labels.add("Vehicle")
    elif event_name.startswith("Braindance"):
        labels.add("Braindance")
    elif event_name.startswith("Dialogue"):
        labels.add("Dialogue")
    elif event_name == "TimeSkipped":
        labels.add("Time")
    elif event_name.startswith("Scanner"):
        labels.add("Scanner")
    elif event_name.startswith("QuickHack"):
        labels.add("QuickHack")
    elif event_name in {"HealingItemUsed", "HealingItemChanged"}:
        labels.add("QuickSlot")
        labels.add("HealingItem")
    elif event_name in {"GrenadeUsed", "GrenadeChanged"}:
        labels.add("QuickSlot")
        labels.add("Grenade")
    elif event_name in {
        "LevelChanged",
        "AttributeBought",
        "NewPerkBought",
        "PerkBought",
        "AttributeRefunded",
        "NewPerkRefunded",
        "PerkRefunded",
    }:
        labels.add("Character")
        labels.add("Progression")
    elif event_name.startswith("UiMenu") or event_name == "UiActionRequested":
        labels.add("UI")
    return labels


def _collect_caption_events(rows):
    """从有 caption_data 的 SignalRow 中提取段落标注事件。"""
    seen = set()
    events = []
    for row in rows:
        cd = row.caption_data
        if not cd:
            continue
        idx = cd.get("index")
        key = idx if idx is not None else id(cd)
        if key in seen:
            continue
        seen.add(key)
        instruction = cd.get("instruction")
        caption = cd.get("caption")
        reasoning = cd.get("reasoning")
        if not instruction and not caption and not reasoning:
            continue
        events.append({
            "start":       cd.get("start", row.rel_seconds),
            "end":         cd.get("end",   row.rel_seconds + cd.get("duration", 5.0)),
            "type_zh":     cd.get("type_zh", ""),
            "qc_keep":     cd.get("qc_keep", False),
            "qc_applied":  cd.get("qc_applied"),
            "qc_score":    cd.get("qc_score"),
            "instruction": instruction,
            "caption":     caption,
            "reasoning":   reasoning,
        })
    return events


def _collect_caption_events_from_json(caption_json_path):
    """从完整 caption.json 中提取段落标注事件。

    视觉二次切分出的段不一定有对应的 signal 行承载 caption_data。
    ASS 封装阶段应以 caption.json 为完整段落来源，否则这些段会在视频里没有顶部字幕。
    """
    path = Path(caption_json_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    segments = data.get("segments") if isinstance(data, dict) else data
    if not isinstance(segments, list):
        raise ValueError(f"{path} 中没有 segments 列表")

    events = []
    seen = set()
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        idx = seg.get("index")
        key = idx if idx is not None else (seg.get("start"), seg.get("end"), len(events))
        if key in seen:
            continue
        seen.add(key)

        instruction = seg.get("instruction")
        caption = seg.get("caption")
        reasoning = seg.get("reasoning")
        if not instruction and not caption and not reasoning:
            continue
        start = seg.get("start")
        end = seg.get("end")
        if start is None:
            continue
        try:
            start = float(start)
            end = float(end) if end is not None else start + float(seg.get("duration") or 5.0)
        except Exception:
            continue
        if end <= start:
            end = start + float(seg.get("duration") or 5.0)

        events.append({
            "start": start,
            "end": end,
            "type_zh": seg.get("display_type_zh") or seg.get("type_zh") or "",
            "qc_keep": seg.get("qc_keep", False),
            "qc_applied": seg.get("qc_applied"),
            "qc_score": seg.get("qc_score"),
            "instruction": instruction,
            "caption": caption,
            "reasoning": reasoning,
        })
    return events


def _caption_type_for_display(type_zh):
    """字幕前缀使用人可读场景名，不显示内部顶层标签「大世界」。"""
    if not type_zh:
        return ""
    parts = [p.strip() for p in str(type_zh).split("/") if p.strip()]
    if parts and parts[0] == "大世界":
        parts = parts[1:]
    return " / ".join(parts)


def _bin_index(rel_seconds, clip_seconds):
    return max(0, int(rel_seconds // clip_seconds))


def _monitor_event_summary(payload):
    try:
        return _format_monitor_event(payload)
    except Exception:
        return None


def build_subtitle_bins(rows, duration=None, clip_seconds=DEFAULT_CLIP_SECONDS, monitor_events=False):
    if duration is None:
        duration = max((row.rel_seconds for row in rows), default=0.0) + clip_seconds
    if duration <= 0:
        duration = clip_seconds

    count = max(1, int((duration + clip_seconds - 0.000001) // clip_seconds))
    bins = [
        SubtitleBin(start=i * clip_seconds, end=min((i + 1) * clip_seconds, duration))
        for i in range(count)
    ]

    if not monitor_events:
        state_rows = sorted((row for row in rows if row.signal_type == STATE_SIGNAL_TYPE), key=lambda row: row.rel_seconds)
        state_index = 0
        last_state_labels = None
        for bucket in bins:
            while state_index < len(state_rows) and state_rows[state_index].rel_seconds < bucket.start:
                last_state_labels = _labels_from_state(state_rows[state_index].payload)
                state_index += 1
            if last_state_labels:
                bucket.labels.update(last_state_labels)
            while state_index < len(state_rows) and state_rows[state_index].rel_seconds < bucket.end:
                last_state_labels = _labels_from_state(state_rows[state_index].payload)
                bucket.labels.update(last_state_labels)
                state_index += 1

    for row in rows:
        index = min(_bin_index(row.rel_seconds, clip_seconds), len(bins) - 1)
        bucket = bins[index]
        if row.signal_type and row.signal_type.startswith(EVENT_SIGNAL_PREFIX):
            event_name = row.payload.get("eventName") or row.signal_type.rsplit(".", 1)[-1]
            body = row.payload.get("eventBody") or {}
            if not monitor_events:
                bucket.labels.update(_labels_from_event(event_name, body))
            summary = _monitor_event_summary(row.payload) if monitor_events else _event_summary(event_name, body)
            if summary:
                bucket.events.append(summary)

    return [bucket for bucket in bins if bucket.labels or bucket.events]


def _ass_time(seconds):
    seconds = max(0.0, seconds)
    centiseconds = int(round(seconds * 100))
    total_seconds, cs = divmod(centiseconds, 100)
    minutes, sec = divmod(total_seconds, 60)
    hours, minute = divmod(minutes, 60)
    return f"{hours}:{minute:02d}:{sec:02d}.{cs:02d}"


def _ass_escape(text):
    return str(text).replace("{", "(").replace("}", ")").replace("\n", r"\N")


def _compact_events(bucket, limit=DEFAULT_MAX_EVENTS_PER_BIN, dedupe=True):
    if limit is not None and limit < 0:
        limit = 0
    if not dedupe:
        events = list(bucket.events)
        return events if limit == 0 else events[:limit]

    seen = set()
    compacted = []
    for event in bucket.events:
        if event in seen:
            continue
        seen.add(event)
        compacted.append(event)
    return compacted if limit == 0 else compacted[:limit]


def _subtitle_text(bucket, max_events_per_bin=DEFAULT_MAX_EVENTS_PER_BIN, event_line_breaks=False, dedupe_events=True):
    labels = sorted(bucket.labels, key=lambda item: (item not in {"Gameplay", "PauseMenu", "LoadGame"}, item))
    lines = []
    if labels:
        lines.append(", ".join(labels))
    events = _compact_events(bucket, limit=max_events_per_bin, dedupe=dedupe_events)
    if events:
        if event_line_breaks:
            lines.extend(events)
        else:
            lines.append("; ".join(events))
    return r"\N".join(_ass_escape(line) for line in lines)


def write_ass(
    bins,
    output_path,
    caption_events=None,
    title=DEFAULT_SUBTITLE_TITLE,
    max_events_per_bin=DEFAULT_MAX_EVENTS_PER_BIN,
    event_line_breaks=False,
    dedupe_events=True,
):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "[Script Info]",
        f"Title: {title}",
        "ScriptType: v4.00+",
        "PlayResX: 1920",
        "PlayResY: 1080",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "YCbCr Matrix: TV.709",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Default,Arial,36,&H00FFFFFF,&H000000FF,&H00111111,&H99000000,"
        "0,0,0,0,100,100,0,0,1,2,0,2,40,40,48,1",
        "Style: CaptionKeep,Arial,30,&H00FFB000,&H000000FF,&H00222222,&HBB000000,"
        "0,0,0,0,100,100,0,0,1,2,0,8,60,60,30,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for bucket in bins:
        text = _subtitle_text(
            bucket,
            max_events_per_bin=max_events_per_bin,
            event_line_breaks=event_line_breaks,
            dedupe_events=dedupe_events,
        )
        if not text:
            continue
        lines.append(f"Dialogue: 0,{_ass_time(bucket.start)},{_ass_time(bucket.end)},Default,,0,0,0,,{text}")
    for ev in (caption_events or []):
        # 质检拒绝的段：整条不烧（INS/CAP/REAS 都不烧）。
        # 判据：质检评估过(qc_applied)且未通过(qc_keep=False)。未启用质检(qc_applied 非真)时不过滤，照常烧。
        if bool(ev.get("qc_applied")) and not bool(ev.get("qc_keep")):
            continue
        parts = []
        type_zh = _caption_type_for_display(ev.get("type_zh"))
        prefix = f"[{_ass_escape(type_zh)}] " if type_zh else ""
        if ev.get("instruction"):
            parts.append(f"{prefix}INS: {_ass_escape(ev['instruction'])}")
        if ev.get("caption"):
            parts.append(f"CAP: {_ass_escape(ev['caption'])}")
        if ev.get("reasoning"):
            parts.append(f"REAS: {_ass_escape(ev['reasoning'])}")
        if not parts:
            continue
        text = r"\N".join(parts)
        lines.append(f"Dialogue: 0,{_ass_time(ev['start'])},{_ass_time(ev['end'])},CaptionKeep,,0,0,0,,{text}")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def _default_ass_path(video_path):
    video = Path(video_path)
    return video.with_name(f"{video.stem}.signals.ass")


def _default_output_video_path(video_path):
    video = Path(video_path)
    return video.with_name(f"{video.stem}.with_signals{video.suffix}")


def _default_burned_video_path(video_path):
    video = Path(video_path)
    return video.with_name(f"{video.stem}.burned_signals{video.suffix}")


def _find_ffmpeg(video_path, explicit=None):
    if explicit:
        return Path(explicit)
    video = Path(video_path)
    for parent in (video.parent, *video.parents):
        candidates = (
            parent / "bin" / "ffmpeg.exe",
            parent / "video" / "bin" / "ffmpeg.exe",
        )
        for candidate in candidates:
            if candidate.exists():
                return candidate
    found = shutil.which("ffmpeg") or shutil.which("ffmpeg.exe")
    if found:
        return Path(found)
    raise FileNotFoundError("ffmpeg not found. Pass --ffmpeg or put ffmpeg on PATH.")


def _is_wsl_path(path):
    return re.match(r"^/mnt/[a-zA-Z]/", str(path)) is not None


def _to_windows_path(path):
    text = str(Path(path))
    match = re.match(r"^/mnt/([a-zA-Z])/(.*)$", text)
    if match:
        drive = match.group(1).upper()
        rest = match.group(2).replace("/", "\\")
        return f"{drive}:\\{rest}"
    return text


def _windows_quote(value):
    text = str(value)
    return '"' + text.replace('"', r"\"") + '"'


def _powershell_quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def _powershell_encoded_command(executable, args):
    command = "& " + _powershell_quote(executable)
    if args:
        command += " " + " ".join(_powershell_quote(arg) for arg in args)
    encoded = base64.b64encode(command.encode("utf-16le")).decode("ascii")
    return [
        str(Path("/mnt/c/Windows/System32/cmd.exe")),
        "/C",
        "powershell",
        "-NoProfile",
        "-EncodedCommand",
        encoded,
    ]


def _ass_filter_path(path):
    text = _to_windows_path(path) if _is_wsl_path(path) else str(Path(path))
    text = text.replace("\\", "/")
    text = text.replace(":", r"\:")
    text = text.replace("'", r"\'")
    return text


def mux_subtitle(video_path, ass_path, output_video_path, ffmpeg_path, title=DEFAULT_SUBTITLE_TITLE, dry_run=False):
    ffmpeg = Path(ffmpeg_path)
    use_cmd = ffmpeg.suffix.lower() == ".exe" and (_is_wsl_path(ffmpeg) or _is_wsl_path(video_path))
    if use_cmd:
        command_parts = _powershell_encoded_command(
            _to_windows_path(ffmpeg),
            [
                "-y",
                "-i",
                _to_windows_path(video_path),
                "-i",
                _to_windows_path(ass_path),
                "-map",
                "0",
                "-map",
                "1",
                "-c",
                "copy",
                "-metadata:s:s:0",
                f"title={title}",
                "-disposition:s:0",
                "default+forced",
                _to_windows_path(output_video_path),
            ],
        )
    else:
        command_parts = [
            str(ffmpeg),
            "-y",
            "-i",
            str(video_path),
            "-i",
            str(ass_path),
            "-map",
            "0",
            "-map",
            "1",
            "-c",
            "copy",
            "-metadata:s:s:0",
            f"title={title}",
            "-disposition:s:0",
            "default+forced",
            str(output_video_path),
        ]

    if dry_run:
        return command_parts
    subprocess.run(command_parts, check=True)
    return command_parts


def burn_in_subtitle(
    video_path,
    ass_path,
    output_video_path,
    ffmpeg_path,
    crf=DEFAULT_BURN_IN_CRF,
    preset=DEFAULT_BURN_IN_PRESET,
    dry_run=False,
):
    ffmpeg = Path(ffmpeg_path)
    filter_arg = f"ass=filename='{_ass_filter_path(ass_path)}'"
    use_cmd = ffmpeg.suffix.lower() == ".exe" and (_is_wsl_path(ffmpeg) or _is_wsl_path(video_path))
    if use_cmd:
        command_parts = _powershell_encoded_command(
            _to_windows_path(ffmpeg),
            [
                "-y",
                "-i",
                _to_windows_path(video_path),
                "-vf",
                filter_arg,
                "-map",
                "0:v:0",
                "-map",
                "0:a?",
                "-c:v",
                "libx264",
                "-preset",
                str(preset),
                "-crf",
                str(crf),
                "-c:a",
                "copy",
                "-sn",
                _to_windows_path(output_video_path),
            ],
        )
    else:
        command_parts = [
            str(ffmpeg),
            "-y",
            "-i",
            str(video_path),
            "-vf",
            filter_arg,
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-c:v",
            "libx264",
            "-preset",
            str(preset),
            "-crf",
            str(crf),
            "-c:a",
            "copy",
            "-sn",
            str(output_video_path),
        ]

    if dry_run:
        return command_parts
    subprocess.run(command_parts, check=True)
    return command_parts


def build_signal_subtitle(
    jsonl_path,
    video_path,
    ass_path=None,
    output_video_path=None,
    frame_json_path=None,
    caption_json_path=None,
    clip_seconds=DEFAULT_CLIP_SECONDS,
    ffmpeg_path=None,
    ass_only=False,
    burn_in=False,
    burn_in_crf=DEFAULT_BURN_IN_CRF,
    burn_in_preset=DEFAULT_BURN_IN_PRESET,
    monitor_events=False,
    max_events_per_bin=None,
    dry_run=False,
):
    video = Path(video_path)
    ass = Path(ass_path) if ass_path else _default_ass_path(video)
    if output_video_path:
        output_video = Path(output_video_path)
    elif burn_in:
        output_video = _default_burned_video_path(video)
    else:
        output_video = _default_output_video_path(video)
    clock = _read_frame_clock(video, frame_json_path=frame_json_path)
    rows, row_stats = _read_signal_rows(jsonl_path, clock["start_epoch"], video_duration=clock["duration"])
    bins = build_subtitle_bins(
        rows,
        duration=clock["duration"],
        clip_seconds=clip_seconds,
        monitor_events=monitor_events,
    )
    if caption_json_path:
        caption_events = _collect_caption_events_from_json(caption_json_path)
        caption_source = str(caption_json_path)
    else:
        caption_events = _collect_caption_events(rows)
        caption_source = "aligned_jsonl"
    if max_events_per_bin is None:
        max_events_per_bin = 0 if monitor_events else DEFAULT_MAX_EVENTS_PER_BIN
    write_ass(
        bins,
        ass,
        caption_events=caption_events,
        max_events_per_bin=max_events_per_bin,
        event_line_breaks=monitor_events,
        dedupe_events=not monitor_events,
    )

    command = None
    resolved_ffmpeg = None
    if not ass_only:
        resolved_ffmpeg = _find_ffmpeg(video, explicit=ffmpeg_path)
        if burn_in:
            command = burn_in_subtitle(
                video_path=video,
                ass_path=ass,
                output_video_path=output_video,
                ffmpeg_path=resolved_ffmpeg,
                crf=burn_in_crf,
                preset=burn_in_preset,
                dry_run=dry_run,
            )
        else:
            command = mux_subtitle(
                video_path=video,
                ass_path=ass,
                output_video_path=output_video,
                ffmpeg_path=resolved_ffmpeg,
                dry_run=dry_run,
            )

    # 拷贝 JSONL 到输出目录（与 ASS 文件同目录），如果源和目标相同则跳过
    jsonl_copied = None
    if not dry_run:
        src = Path(jsonl_path)
        dst = ass.parent / src.name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
            jsonl_copied = str(dst)

    return {
        "ass_path": str(ass),
        "output_video_path": None if ass_only else str(output_video),
        "clock": clock,
        "rows": row_stats,
        "subtitle_bins": len(bins),
        "caption_source": caption_source,
        "caption_events": len(caption_events),
        "monitor_events": monitor_events,
        "max_events_per_bin": max_events_per_bin,
        "ffmpeg": None if resolved_ffmpeg is None else str(resolved_ffmpeg),
        "mode": "ass_only" if ass_only else ("burn_in" if burn_in else "soft_subtitle"),
        "command": command,
        "jsonl_copied": jsonl_copied,
    }


def main():
    parser = argparse.ArgumentParser(description="Build a CP2077 signal subtitle track from monitor JSONL.")
    parser.add_argument("--jsonl", required=True, help="Monitor signal JSONL path.")
    parser.add_argument("--video", required=True, help="Input MKV/video path.")
    parser.add_argument("--frame-json", default=None, help="Optional BetterGI *-km-frames.json path.")
    parser.add_argument("--caption-json", default=None, help="Optional complete .caption.json path for top caption events.")
    parser.add_argument("--out-ass", default=None, help="Output ASS subtitle path.")
    parser.add_argument("--out-video", default=None, help="Output MKV/video path.")
    parser.add_argument("--clip-seconds", type=float, default=DEFAULT_CLIP_SECONDS, help="Subtitle bin size.")
    parser.add_argument("--ffmpeg", default=None, help="ffmpeg path. Defaults to <video_dir>/bin/ffmpeg.exe or PATH.")
    parser.add_argument("--ass-only", action="store_true", help="Only generate ASS; do not mux into video.")
    parser.add_argument("--burn-in", action="store_true", help="Burn subtitles into video pixels. This re-encodes video.")
    parser.add_argument("--burn-in-crf", type=int, default=DEFAULT_BURN_IN_CRF, help="x264 CRF for --burn-in.")
    parser.add_argument("--burn-in-preset", default=DEFAULT_BURN_IN_PRESET, help="x264 preset for --burn-in.")
    parser.add_argument(
        "--monitor-events",
        action="store_true",
        help="Use the same Chinese event text as the live monitor event stream and omit state/category labels.",
    )
    parser.add_argument(
        "--max-events-per-bin",
        type=int,
        default=None,
        help="Maximum event lines per subtitle bin. Use 0 for unlimited. Default: 3, or unlimited with --monitor-events.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Generate ASS and print ffmpeg command without running it.")
    args = parser.parse_args()

    if args.clip_seconds <= 0:
        parser.error("--clip-seconds must be > 0")
    if args.ass_only and args.burn_in:
        parser.error("--ass-only and --burn-in cannot be used together")
    if args.max_events_per_bin is not None and args.max_events_per_bin < 0:
        parser.error("--max-events-per-bin must be >= 0")

    result = build_signal_subtitle(
        jsonl_path=args.jsonl,
        video_path=args.video,
        ass_path=args.out_ass,
        output_video_path=args.out_video,
        frame_json_path=args.frame_json,
        caption_json_path=args.caption_json,
        clip_seconds=args.clip_seconds,
        ffmpeg_path=args.ffmpeg,
        ass_only=args.ass_only,
        burn_in=args.burn_in,
        burn_in_crf=args.burn_in_crf,
        burn_in_preset=args.burn_in_preset,
        monitor_events=args.monitor_events,
        max_events_per_bin=args.max_events_per_bin,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
