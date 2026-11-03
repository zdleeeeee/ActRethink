import re

from env.cyberpunk.cet_bridge import QUEST_STATE_NAMES
from env.task_registry import TaskRegistry
from env.cyberpunk.tasks.cyberpunk_task import CyberpunkTask

task_registry = TaskRegistry("cyberpunk")

SUCCEEDED_STATE = 3


@task_registry.register_task("QuestObjectiveSucceeded")
class QuestObjectiveSucceeded(CyberpunkTask):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.target_objective_hash = _optional_int(kwargs.get("target_objective_hash"))
        self.target_quest_hash = _optional_int(kwargs.get("target_quest_hash"))
        self.target_title = kwargs.get("target_title")
        self.latest_objective_event = None

    def isfinished(self, events, state=None, **kwargs):
        for event in events:
            if event.get("eventName") not in {
                "ObjectiveStateChanged",
                "TrackedObjectiveStateChanged",
            }:
                continue

            info = _objective_event_info(event)
            self.latest_objective_event = info
            if not _is_succeeded_event(event):
                continue
            if not self._matches_target(event):
                continue

            return True, {
                "objective_hash": info.get("objective_hash") or info.get("hash"),
                "quest_hash": info.get("quest_hash"),
                "title": info.get("objective_title") or info.get("title"),
                "event": info,
            }

        return False, {
            "target_objective_hash": self.target_objective_hash,
            "target_quest_hash": self.target_quest_hash,
            "target_title": self.target_title,
            "latest_objective_event": self.latest_objective_event,
        }

    def _matches_target(self, event):
        body = event.get("eventBody", {})

        if self.target_objective_hash is not None:
            objective_hash = _first_int(
                body.get("objectiveHash"),
                body.get("hash"),
                body.get("trackedHash"),
            )
            if objective_hash != self.target_objective_hash:
                return False

        if self.target_quest_hash is not None:
            quest_hash = _optional_int(body.get("questHash"))
            if quest_hash != self.target_quest_hash:
                return False

        if self.target_title:
            titles = {
                body.get("objectiveTitle"),
                body.get("title"),
                body.get("trackedTitle"),
            }
            if self.target_title not in titles:
                return False

        return True


def _is_succeeded_event(event):
    body = event.get("eventBody", {})
    return SUCCEEDED_STATE in {
        _optional_int(body.get("to")),
        _optional_int(body.get("state")),
        _optional_int(body.get("objectiveState")),
        _optional_int(body.get("trackedState")),
    }


def _objective_event_info(event):
    body = event.get("eventBody", {})
    return {
        "eventName": event.get("eventName"),
        "hash": body.get("hash"),
        "title": body.get("title"),
        "class": body.get("class"),
        "state": _name(QUEST_STATE_NAMES, body.get("state")),
        "from": _name(QUEST_STATE_NAMES, body.get("from")),
        "to": _name(QUEST_STATE_NAMES, body.get("to")),
        "tracked_hash": body.get("trackedHash"),
        "tracked_title": body.get("trackedTitle"),
        "tracked_state": _name(QUEST_STATE_NAMES, body.get("trackedState")),
        "objective_hash": body.get("objectiveHash"),
        "objective_title": body.get("objectiveTitle"),
        "objective_state": _name(QUEST_STATE_NAMES, body.get("objectiveState")),
        "phase_hash": body.get("phaseHash"),
        "phase_title": body.get("phaseTitle"),
        "quest_hash": body.get("questHash"),
        "quest_title": body.get("questTitle"),
    }


def _first_int(*values):
    for value in values:
        parsed = _optional_int(value)
        if parsed is not None:
            return parsed
    return None


def _optional_int(value):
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


def _name(names, value):
    value = _optional_int(value)
    if value is None:
        return None
    return names.get(value, f"Unknown({value})")
