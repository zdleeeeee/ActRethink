"""Evaluate the active objective of a fine-grained save, not its whole quest."""

import re

from env.task_registry import TaskRegistry
from env.cyberpunk.tasks.cyberpunk_task import CyberpunkTask
from eval.cyberpunk.story_eval import _same_hash, _event_int


class ObjectiveBindingError(RuntimeError):
    """The bridge could not provide a checkpoint objective snapshot."""


def normalized_title(title):
    # Folder names replace Windows-invalid punctuation (e.g. 6:00) with '_'.
    normalized = re.sub(r'\s+', ' ', re.sub(r'[<>:"/\\|?*]', '_', title or '')).strip()
    # CSV display names omit the full stop present in journal descriptions.
    return normalized.rstrip("。.").rstrip()


@TaskRegistry("cyberpunk").register_task("FineLevelQuest")
class FineLevelQuest(CyberpunkTask):
    def __init__(self, target, start_objective=None, **kwargs):
        super().__init__(**kwargs)
        if target.get("type") not in {"loaded_objective_succeeded", "next_objective_reached"}:
            raise ValueError("Unsupported FineLevelQuest target type")
        self.target = target
        self.start_objective = start_objective or target
        self.objective_hash = None
        self.quest_hash = None
        self.failed = False
        self.left_start = False
        self.last_reached_objective = None
        self.current_objective = None
        self.objective_history = []
        self.completed_objectives = []
        self.objective_events = []
        self.load_diagnostics = {}
        self.loaded_target_reached = False

    def bind_objective(self, snapshot):
        objective = (snapshot or {}).get("objective") or {}
        quest = (snapshot or {}).get("quest") or {}
        # Story scripts can advance while the save is loading. Keep scoring
        # anchored to YAML; the live starting objective is diagnostic only.
        self.objective_hash = int(self.start_objective["objective_hash"])
        self.quest_hash = int(self.start_objective["quest_hash"])
        reasons = []
        active = objective.get("hash") is not None and objective.get("state") == 2
        if not active:
            reasons.append("no_active_tracked_objective")
        if normalized_title(objective.get("title")) != normalized_title(self.start_objective["title"]):
            reasons.append("title_changed")
        for field, actual in (("objective_hash", objective.get("hash")),
                              ("quest_hash", quest.get("hash"))):
            if actual is None or not _same_hash(actual, int(self.start_objective[field])):
                reasons.append(field + "_changed")
        self.load_diagnostics = {
            "expected": dict(self.start_objective),
            "actual": {"objective": dict(objective), "quest": dict(quest)},
            "start_matches": not reasons,
            "differences": reasons,
        }
        if reasons:
            print(f"[start-objective-changed] {self.task_name}: "
                  f"expected {self.start_objective['title']!r}, observed {objective.get('title')!r}; "
                  f"{', '.join(reasons)}; continuing evaluation", flush=True)
        self.failed = False
        self.left_start = bool(active and quest.get("hash") is not None and (
            not _same_hash(objective["hash"], self.objective_hash)
            or not _same_hash(quest["hash"], self.quest_hash)))
        self.loaded_target_reached = bool(
            self.target["type"] == "next_objective_reached" and self.left_start
            and _same_hash(objective["hash"], self.target["objective_hash"])
            and _same_hash(quest["hash"], self.target["quest_hash"]))
        self.current_objective = None
        self.last_reached_objective = None
        self.objective_history = []
        self.completed_objectives = []
        self.objective_events = []
        if active:
            self._record_objective({"objective_hash": objective["hash"], "quest_hash": quest.get("hash"),
                                    "title": objective.get("title"), "state": 2, "source": "load"})

    def _record_objective(self, objective):
        self.current_objective = objective
        self.last_reached_objective = objective
        if not self.objective_history or any(
            self.objective_history[-1].get(key) != objective.get(key)
            for key in ("objective_hash", "quest_hash")
        ):
            self.objective_history.append(objective)
            self.objective_history = self.objective_history[-64:]

    def _info(self):
        return {
            "load_diagnostics": self.load_diagnostics,
            "target_type": self.target["type"],
            "target_title": self.target["title"],
            "target_journal_path": self.target["journal_path"],
            "target_objective_hash": self.target["objective_hash"],
            "target_quest_hash": self.target["quest_hash"],
            "target_checkpoint": self.target.get("checkpoint"),
            "last_reached_objective": self.last_reached_objective,
            "current_objective": self.current_objective,
            "objective_history": list(self.objective_history),
            "objective_failed": self.failed,
            "completed_objectives": list(self.completed_objectives),
            "completed_objective_count": len(self.completed_objectives),
            "objective_events": list(self.objective_events),
        }

    def init_task(self, bridge):
        super().init_task(bridge)
        response, snapshot = bridge.list_tracked_objective(wait=0.8)
        if not str(response).startswith("OK:"):
            raise ObjectiveBindingError(f"Cannot read loaded objective: {response}")
        self.bind_objective(snapshot)

    def isfinished(self, events, state=None, **kwargs):
        if self.objective_hash is None:
            raise RuntimeError("Fine-level objective has not been bound to a loaded save")
        matched_event = None
        success_reason = "target_already_reached_on_load" if self.loaded_target_reached else None
        for event in events:
            body = event.get("eventBody") or {}
            name = event.get("eventName")
            if name == "TrackedObjectiveCleared":
                self.current_objective = None
                continue
            if name not in {"ObjectiveStateChanged", "TrackedObjectiveStateChanged", "TrackedObjectiveChanged"}:
                continue
            self.objective_events.append(event)
            objective_hash = body.get("objectiveHash")
            if objective_hash is None:
                objective_hash = body.get("hash")
            if objective_hash is None or body.get("questHash") is None:
                continue
            # A state transition is authoritative; never accept a stale 'state'
            # or another objective's completion when 'to' says otherwise.
            target_state = body.get("to") if name != "TrackedObjectiveChanged" else None
            if target_state is None:
                target_state = body.get("objectiveState")
            if target_state is None:
                target_state = body.get("state")
            # CET may serialize journal enums as numbers or enum names.
            state_name = str(target_state).rsplit(".", 1)[-1].lower()
            target_state = {"active": 2, "succeeded": 3, "failed": 4, "inactive": 1}.get(state_name, target_state)
            target_state = _event_int(target_state)
            if target_state == 3:
                completed = {"objective_hash": objective_hash, "quest_hash": body["questHash"],
                             "title": body.get("objectiveTitle") or body.get("title"),
                             "game_time": event.get("gameTime"), "event": event}
                if not any(_same_hash(item["objective_hash"], int(objective_hash))
                           and _same_hash(item["quest_hash"], int(body["questHash"]))
                           for item in self.completed_objectives):
                    self.completed_objectives.append(completed)
            is_start = (_same_hash(objective_hash, self.objective_hash)
                        and _same_hash(body.get("questHash"), self.quest_hash))
            is_target = (_same_hash(objective_hash, self.target["objective_hash"])
                         and _same_hash(body.get("questHash"), self.target["quest_hash"]))
            if is_start and str(target_state) in {"1", "3", "4"}:
                self.left_start = True
            if str(target_state) == "2":
                objective = {"objective_hash": objective_hash, "quest_hash": body["questHash"],
                             "title": body.get("objectiveTitle") or body.get("title"),
                             "state": 2, "source": name}
                # Track actual arrival/current tracking, not an old objective completing.
                self._record_objective(objective)
                if not is_start:
                    self.left_start = True
                if self.target["type"] == "next_objective_reached" and is_target and self.left_start:
                    matched_event = event
                    success_reason = "next_objective_reached"
            if is_start and str(target_state) == "4":
                self.failed = True
            if (self.target["type"] == "loaded_objective_succeeded" and is_target
                    and str(target_state) == "3" and not self.failed):
                matched_event = event
                success_reason = "objective_succeeded"
        info = self._info()
        if matched_event is not None:
            info.update(matched_event=matched_event, success_reason=success_reason)
        if self.loaded_target_reached and matched_event is None:
            info["success_reason"] = success_reason
        return matched_event is not None or self.loaded_target_reached, info
