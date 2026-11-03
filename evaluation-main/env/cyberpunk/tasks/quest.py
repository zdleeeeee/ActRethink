import re

from env.cyberpunk.cet_bridge import QUEST_STATE_NAMES, QUEST_TYPE_NAMES
from env.task_registry import TaskRegistry
from env.cyberpunk.tasks.cyberpunk_task import CyberpunkTask

task_registry = TaskRegistry("cyberpunk")

@task_registry.register_task("QuestSucceeded")
class QuestSucceeded(CyberpunkTask):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.target_quest_hash = kwargs.get("target_quest_hash")
        if self.target_quest_hash is not None:
            self.target_quest_hash = _optional_int(self.target_quest_hash)
        self.target_title = kwargs.get("target_title")
        self.latest_quest_event = None

    def isfinished(self, events, state=None, **kwargs):
        for event in events:
            if not event.get("eventName", "").startswith("Quest"):
                continue

            body = event.get("eventBody", {})
            quest_hash = _optional_int(body.get("questHash"))

            self.latest_quest_event = _quest_event_info(event)
            if event.get("eventName") != "QuestSucceeded":
                continue
            if self.target_quest_hash is not None and quest_hash != self.target_quest_hash:
                continue
            if self.target_title and body.get("title") != self.target_title:
                continue

            return True, {
                "quest_hash": quest_hash,
                "title": body.get("title"),
                "event": self.latest_quest_event,
            }

        return False, {
            "target_quest_hash": self.target_quest_hash,
            "target_title": self.target_title,
            "latest_quest_event": self.latest_quest_event,
        }


def _quest_event_info(event):
    body = event.get("eventBody", {})
    return {
        "eventName": event.get("eventName"),
        "quest_hash": body.get("questHash"),
        "title": body.get("title"),
        "type": _name(QUEST_TYPE_NAMES, body.get("type")),
        "from": _name(QUEST_STATE_NAMES, body.get("from")),
        "to": _name(QUEST_STATE_NAMES, body.get("to")),
    }


def _name(names, value):
    value = _optional_int(value)
    if value is None:
        return None
    return names.get(value, f"Unknown({value})")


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
