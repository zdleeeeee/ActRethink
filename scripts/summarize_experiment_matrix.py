"""Export runtime metrics and blank human-review fields without inventing quality labels."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(root):
    ledger_path = root / "matrix_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {}
    metrics, review = [], []
    for key, cell in ledger.items():
        episode = Path(cell.get('episode', str(Path(cell["run"]) / f"simple/000_{cell['task']}/seed_{cell['seed']}/repeat_000")))
        if (Path(cell["run"]) / "episode").is_dir():
            episode = Path(cell["run"]) / "episode"
        path = episode / "report.json"
        report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        events = rows(episode / "coordination.jsonl")
        done = [e for e in events if e.get("event") == "s2_completed"]
        rt = report.get("realtime", {})
        metrics.append({"key": key, "condition": cell["mode"], "runtime_status": report.get("status", "missing_report"),
                        "request_sources": dict(Counter(e.get("difficulty", {}).get("source", "unknown") for e in events if e.get("event") == "s2_submitted")),
                        "stage_completion_reports": sum(e.get("event") == "difficulty_candidate" and e.get("source") == "s1_completion" for e in events),
                        "video_complete": (report.get("video") or {}).get("status") == "complete",
                        "annotation_complete": (episode / "annotated/review.export.json").exists(),
                        "steps": report.get("steps"), "game_seconds": rt.get("game_seconds"),
                        "ticks_per_second": rt.get("ticks_per_second"), "inference_p50": rt.get("inference_seconds", {}).get("p50"),
                        "inference_p95": rt.get("inference_seconds", {}).get("p95"),
                        "action_coverage": rt.get("action_coverage"), "calls": report.get("coordination", {}).get("calls"),
                        "applied": sum(e.get("event") == "s2_applied" for e in events),
                        "latency_seconds": [e["returned_monotonic"] - e["started_monotonic"] for e in done],
                        "request_bytes": [e.get("request_bytes") for e in done],
                        "image_counts": [e.get("image_count") for e in done],
                        "usage": report.get("coordination", {}).get("reported_usage"), "actual_cost": None,
                        "pending_on_stop": report.get("coordination", {}).get("pending_on_stop"),
                        "episode": str(episode), "quality_status": "unscored"})
        for event in events:
            if event.get("event") == "difficulty_candidate":
                review.append({"key": key, "event_id": event.get("event_id"), "tick": event.get("tick"),
                               "source": event.get("source"), "question": event.get("question"),
                               "real_difficulty": "", "first_intervention_tick": "", "false_positive_reason": "",
                               "diagnosis_correct": "", "guidance_still_applicable": "", "s1_followed": "",
                               "later_drift": "", "task_progress": "", "task_result": "", "missed_event_notes": ""})
        if not any(r["key"] == key for r in review):
            review.append({"key": key, "event_id": "", "tick": "", "source": "", "question": "",
                           "real_difficulty": "", "first_intervention_tick": "", "false_positive_reason": "",
                           "diagnosis_correct": "", "guidance_still_applicable": "", "s1_followed": "",
                           "later_drift": "", "task_progress": "", "task_result": "", "missed_event_notes": ""})
    output = root.parent if root.name == '.runtime' else root
    (output / ("summary.json" if root.name == '.runtime' else "metrics.json")).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    # Human annotations are never overwritten on a later summary refresh.
    review_path = output / "human_review.csv"
    if review and not review_path.exists():
        with review_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(review[0]))
            writer.writeheader()
            writer.writerows(review)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    print(json.dumps(summarize(parser.parse_args().run_dir), ensure_ascii=False))
