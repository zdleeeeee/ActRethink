"""Story evaluation configuration and event-driven completion rules."""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
from typing import Any

import yaml


DEFAULT_STORY32_CONFIG = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "env",
    "cyberpunk",
    "tasks",
    "task_config",
    "story_quest.yaml",
)
SUPPORTED_TARGET_TYPES = {"quest_succeeded", "tapeworm_segment"}


@dataclass(frozen=True)
class StoryScenario:
    id: str
    suite: str
    enabled: bool
    save_name: str
    prompt: str
    target_type: str
    quest_hash: int
    quest_title: str
    segment: int | None
    reference_duration_minutes: float | None
    reference_kind: str | None
    timeout_minutes: float
    poll_interval_seconds: float
    load_wait_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "suite": self.suite,
            "enabled": self.enabled,
            "save_name": self.save_name,
            "prompt": self.prompt,
            "target": {
                "type": self.target_type,
                "quest_hash": self.quest_hash,
                "quest_title": self.quest_title,
                "segment": self.segment,
            },
            "reference_duration_minutes": self.reference_duration_minutes,
            "reference_kind": self.reference_kind,
            "timeout_minutes": self.timeout_minutes,
            "poll_interval_seconds": self.poll_interval_seconds,
            "load_wait_seconds": self.load_wait_seconds,
        }


@dataclass(frozen=True)
class StorySuite:
    name: str
    description: str
    scenarios: tuple[StoryScenario, ...]
    config_path: str

    def get(self, scenario_id: str) -> StoryScenario:
        for scenario in self.scenarios:
            if scenario.id == scenario_id:
                return scenario
        raise ValueError(f"Unknown scenario ID: {scenario_id}")


def load_story_suite(path: str | None = None, validate_saves: bool = False) -> StorySuite:
    config_path = os.path.abspath(path or DEFAULT_STORY32_CONFIG)
    with open(config_path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if not isinstance(raw, dict):
        raise ValueError("Story eval config must be a YAML object")
    suite_name = "story32"
    raw_scenarios = raw.get("StoryQuest")
    if not isinstance(raw_scenarios, dict) or not raw_scenarios:
        raise ValueError("Story eval config must contain a non-empty StoryQuest mapping")

    scenarios = tuple(
        _parse_scenario(task_key, item, suite_name=suite_name)
        for task_key, item in raw_scenarios.items()
    )
    _validate_scenarios(scenarios, validate_saves=validate_saves)
    return StorySuite(
        name=suite_name,
        description="32 save-based Cyberpunk 2077 story evaluation scenarios.",
        scenarios=scenarios,
        config_path=config_path,
    )


def scenario_from_task_config(full_task_id: str, raw: dict[str, Any]) -> StoryScenario:
    task_type, separator, task_key = str(full_task_id or "").partition("/")
    if separator != "/" or task_type != "StoryQuest" or not task_key:
        raise ValueError(f"Invalid StoryQuest task ID: {full_task_id!r}")
    return _parse_scenario(task_key, raw, suite_name="story32")


def _parse_scenario(task_key: str, raw: Any, suite_name: str) -> StoryScenario:
    if not isinstance(raw, dict):
        raise ValueError("Each story scenario must be a YAML object")
    target = raw.get("target")
    if not isinstance(target, dict):
        raise ValueError(f"Scenario {task_key!r} is missing target")

    target_type = _required_string(target, "type")
    if target_type not in SUPPORTED_TARGET_TYPES:
        raise ValueError(
            f"Scenario {task_key!r} has unsupported target type {target_type!r}"
        )
    quest_hash = _int_value(target.get("quest_hash"), "target.quest_hash")
    segment = target.get("segment")
    if target_type == "tapeworm_segment":
        segment = _int_value(segment, "target.segment")
        if segment not in {1, 2, 3, 4}:
            raise ValueError("Tapeworm segment must be one of 1, 2, 3, 4")
    elif segment is not None:
        raise ValueError("target.segment is only valid for tapeworm_segment")

    timeout = raw.get("timeout_minutes", 5)
    poll_interval = raw.get("poll_interval_seconds", 0.5)
    load_wait = raw.get("load_wait_seconds", 8)
    if timeout is None:
        timeout = 5
    if poll_interval is None:
        poll_interval = 0.5
    if load_wait is None:
        load_wait = 8
    timeout = _positive_float(timeout, "timeout_minutes")
    poll_interval = _positive_float(poll_interval, "poll_interval_seconds")
    load_wait = _positive_float(load_wait, "load_wait_seconds")

    reference = raw.get("reference_duration_minutes")
    if reference is not None:
        reference = _positive_float(reference, "reference_duration_minutes")

    return StoryScenario(
        id=f"StoryQuest/{task_key}",
        suite=suite_name,
        enabled=_bool_value(raw.get("enabled", True), "enabled"),
        save_name=_required_string(raw, "save_name"),
        prompt=_required_string(raw, "prompt"),
        target_type=target_type,
        quest_hash=quest_hash,
        quest_title=_required_string(target, "quest_title"),
        segment=segment,
        reference_duration_minutes=reference,
        reference_kind=(
            str(raw["reference_kind"]) if raw.get("reference_kind") else None
        ),
        timeout_minutes=timeout,
        poll_interval_seconds=poll_interval,
        load_wait_seconds=load_wait,
    )


def _validate_scenarios(
    scenarios: tuple[StoryScenario, ...], validate_saves: bool
) -> None:
    ids = [scenario.id for scenario in scenarios]
    if len(ids) != len(set(ids)):
        raise ValueError("Story scenario IDs must be unique")
    save_names = [scenario.save_name for scenario in scenarios]
    if len(save_names) != len(set(save_names)):
        raise ValueError("Story scenario save_name values must be unique")

    if validate_saves:
        saves_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "env", "cyberpunk", "saves")
        )
        missing = [
            scenario.save_name
            for scenario in scenarios
            if not os.path.isdir(os.path.join(saves_root, scenario.save_name))
        ]
        if missing:
            raise ValueError(f"Missing bundled save directories: {missing}")
        if scenarios and scenarios[0].suite == "story32":
            numbered_saves = {
                name
                for name in os.listdir(saves_root)
                if re.match(r"^\d{2}_", name)
                and os.path.isdir(os.path.join(saves_root, name))
            }
            configured_saves = set(save_names)
            if configured_saves != numbered_saves:
                raise ValueError(
                    "story32 save set differs from bundled numbered saves: "
                    f"missing={sorted(numbered_saves - configured_saves)}, "
                    f"unexpected={sorted(configured_saves - numbered_saves)}"
                )

    if scenarios and scenarios[0].suite == "story32":
        tapeworm_segments = sorted(
            scenario.segment
            for scenario in scenarios
            if scenario.target_type == "tapeworm_segment"
        )
        if tapeworm_segments != [1, 2, 3, 4]:
            raise ValueError(
                "story32 must define each Tapeworm segment exactly once"
            )


class StoryQuestEvaluator:
    """Platform-independent event evaluator for one StoryScenario."""

    def __init__(self, scenario: StoryScenario):
        self.scenario = scenario
        self.target_seen_active = False
        self.latest_relevant_event: dict[str, Any] | None = None

    def initialize_active_quests(self, active_quests):
        if self.scenario.target_type != "tapeworm_segment":
            return
        self.target_seen_active = any(
            _same_hash(entry.get("hash"), self.scenario.quest_hash)
            and _event_int(entry.get("state")) == 2
            for entry in (active_quests or [])
        )

    def evaluate(self, events):
        info = {
            "scenario_id": self.scenario.id,
            "target_type": self.scenario.target_type,
            "target_quest_hash": self.scenario.quest_hash,
            "target_quest_title": self.scenario.quest_title,
            "tapeworm_segment": self.scenario.segment,
            "target_seen_active": self.target_seen_active,
            "latest_relevant_event": self.latest_relevant_event,
        }

        for event in events:
            name = event.get("eventName")
            body = event.get("eventBody") or {}
            if not _same_hash(body.get("questHash"), self.scenario.quest_hash):
                continue
            if not str(name or "").startswith("Quest"):
                continue

            self.latest_relevant_event = event
            info["latest_relevant_event"] = event
            if name == "QuestFailed":
                info["quest_failed"] = True
                info["matched_event"] = event
                return False, info

            if self.scenario.target_type == "quest_succeeded":
                if name == "QuestSucceeded":
                    info["matched_event"] = event
                    return True, info
                continue

            if name == "QuestStarted":
                self.target_seen_active = True
                info["target_seen_active"] = True
            elif name == "QuestStateChanged":
                from_state = _event_int(body.get("from"))
                to_state = _event_int(body.get("to"))
                if to_state == 2:
                    self.target_seen_active = True
                    info["target_seen_active"] = True
                if (
                    self.scenario.segment in {1, 2, 3}
                    and self.target_seen_active
                    and from_state == 2
                    and to_state == 1
                ):
                    info["target_seen_active"] = True
                    info["matched_event"] = event
                    return True, info
            elif self.scenario.segment == 4 and name == "QuestSucceeded":
                info["matched_event"] = event
                return True, info

        info["target_seen_active"] = self.target_seen_active
        info["latest_relevant_event"] = self.latest_relevant_event
        return False, info


def _same_hash(value: Any, expected: int) -> bool:
    parsed = _event_int(value)
    if parsed is None:
        return False
    return parsed == expected or (parsed & 0xFFFFFFFF) == (expected & 0xFFFFFFFF)


def _event_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    match = re.search(r"[-+]?\d+", str(value).strip())
    return int(match.group(0)) if match else None


def _required_string(obj: dict[str, Any], key: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value.strip()


def _int_value(value: Any, field: str) -> int:
    parsed = _event_int(value)
    if parsed is None:
        raise ValueError(f"{field} must be an integer")
    return parsed


def _positive_float(value: Any, field: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a number") from exc
    if parsed <= 0:
        raise ValueError(f"{field} must be positive")
    return parsed


def _bool_value(value: Any, field: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"{field} must be true or false")
