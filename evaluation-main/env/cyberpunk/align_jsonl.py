import argparse
import json
from datetime import datetime
from pathlib import Path

from .signal_subtitle import _parse_jsonl_time, _read_frame_clock
from .zh_assets import enrich_normalized_event


def _enrich_row(row):
    """就地把事件里的原始 ID 解析成中文详情，写回对应 eventBody 字段。

    - ItemAdded / ItemRemoved : itemIdRaw + 中文 itemId/itemName/itemDetail
    - EquipmentChanged        : from/toItemIdRaw + 中文 from/toItemId/from/toItemName/from/toItemDetail
      义体槽位优先 cyberware
    - NewPerkBought/NewPerkRefunded/PerkBought/PerkRefunded:
      perkTypeRaw + 中文 perkType/perkName/perkDetail
    - AttributeBought/AttributeRefunded:
      attributeTypeRaw + 中文 attributeType/attributeName
    无可解析内容（事件不含 ID 或查不到）时原样返回，不抛异常。
    返回是否实际注入了至少一个详情，供统计使用。
    """
    sig = row.get("data")
    payload = sig.get("data") if isinstance(sig, dict) else None
    if not isinstance(payload, dict):
        return False
    body = payload.get("eventBody")
    if not isinstance(body, dict):
        return False
    return enrich_normalized_event(payload)


def _default_output_path(jsonl_path):
    path = Path(jsonl_path)
    if path.suffix.lower() == ".jsonl":
        return path.with_name(f"{path.stem}.aligned.jsonl")
    return path.with_name(f"{path.name}.aligned.jsonl")


def _format_video_time(seconds):
    sign = "-" if seconds < 0 else ""
    milliseconds = int(round(abs(float(seconds)) * 1000))
    total_seconds, ms = divmod(milliseconds, 1000)
    minutes, sec = divmod(total_seconds, 60)
    hours, minute = divmod(minutes, 60)
    return f"{sign}{hours:02d}:{minute:02d}:{sec:02d}.{ms:03d}"


def _format_epoch(epoch):
    return datetime.fromtimestamp(epoch).isoformat(timespec="milliseconds")


def _with_alignment_fields(row, video_seconds):
    aligned = {}
    if "r_time" in row:
        aligned["r_time"] = row["r_time"]
    aligned["video_time"] = _format_video_time(video_seconds)
    aligned["video_seconds"] = round(video_seconds, 3)

    for key, value in row.items():
        if key in {"r_time", "video_time", "video_seconds"}:
            continue
        aligned[key] = value
    return aligned


def align_jsonl(jsonl_path, video_path, output_path=None, frame_json_path=None, video_only=False, enrich=True):
    source = Path(jsonl_path)
    output = Path(output_path) if output_path else _default_output_path(source)
    if source.resolve() == output.resolve():
        raise ValueError("output path must be different from input jsonl path")

    clock = _read_frame_clock(video_path, frame_json_path=frame_json_path)
    start_epoch = clock["start_epoch"]
    duration = clock.get("duration")

    output.parent.mkdir(parents=True, exist_ok=True)
    stats = {
        "total": 0,
        "written": 0,
        "in_video": 0,
        "before_video": 0,
        "after_video": 0,
        "enriched": 0,
    }

    with source.open("r", encoding="utf-8") as reader, output.open("w", encoding="utf-8") as writer:
        for line_number, line in enumerate(reader, 1):
            line = line.strip()
            if not line:
                continue
            stats["total"] += 1
            try:
                row = json.loads(line)
                video_seconds = _parse_jsonl_time(row["r_time"]) - start_epoch
            except Exception as exc:
                raise ValueError(f"Invalid JSONL row {line_number} in {source}: {exc}") from exc

            before = video_seconds < 0
            after = duration is not None and video_seconds > duration
            if before:
                stats["before_video"] += 1
            elif after:
                stats["after_video"] += 1
            else:
                stats["in_video"] += 1

            if video_only and (before or after):
                continue

            if enrich and _enrich_row(row):
                stats["enriched"] += 1

            writer.write(json.dumps(_with_alignment_fields(row, video_seconds), ensure_ascii=False, separators=(",", ":")) + "\n")
            stats["written"] += 1

    return {
        "output_path": str(output),
        "clock": {
            **clock,
            "start_time": _format_epoch(start_epoch),
            "duration_time": None if duration is None else _format_video_time(duration),
        },
        "rows": stats,
        "fields_added": ["video_time", "video_seconds"]
        + (
            [
                "itemIdRaw",
                "itemName",
                "itemDetail",
                "fromItemIdRaw",
                "fromItemName",
                "fromItemDetail",
                "toItemIdRaw",
                "toItemName",
                "toItemDetail",
                "perkTypeRaw",
                "perkName",
                "perkDetail",
                "attributeTypeRaw",
                "attributeName",
            ]
            if enrich
            else []
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="Append video timeline fields to a CP2077 monitor JSONL.")
    parser.add_argument("--jsonl", required=True, help="Input monitor JSONL path.")
    parser.add_argument("--video", required=True, help="Recorded video path.")
    parser.add_argument("--out", default=None, help="Output aligned JSONL path. Default: <input>.aligned.jsonl.")
    parser.add_argument("--frame-json", default=None, help="Optional BetterGI *-km-frames.json path.")
    parser.add_argument("--video-only", action="store_true", help="Only write rows that fall inside the video duration.")
    parser.add_argument("--no-detail", action="store_true",
                        help="Disable injecting Chinese item/cyberware/perk details into events.")
    args = parser.parse_args()

    result = align_jsonl(
        jsonl_path=args.jsonl,
        video_path=args.video,
        output_path=args.out,
        frame_json_path=args.frame_json,
        video_only=args.video_only,
        enrich=not args.no_detail,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
