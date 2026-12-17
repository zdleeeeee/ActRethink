"""Fixed task results, independent of reward weights or training schedules."""
from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import TypedDict
from .predicates import PredicateEngine, requirements


class TaskEvaluationResult(TypedDict):
    revision: str
    definition_digest: str
    success: bool | None
    success_evidence: dict
    progress: dict
    constraints: dict
    completion_time: dict | None
    metrics: dict
    termination: str | None
    elapsed: dict


@dataclass(frozen=True)
class TaskEvaluationSpec:
    revision: str
    success: dict
    progress: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    constraints: dict = field(default_factory=dict)

    def validate(self, capabilities=None):
        if not self.revision:
            raise ValueError("evaluation revision is required")
        needed = requirements(self.success)
        for entry in self.progress.values():
            if set(entry) != {"predicate", "mode"} or entry["mode"] not in ("current", "ever"):
                raise ValueError("progress requires predicate and explicit current/ever mode")
            requirements(entry["predicate"])
        for rule in self.constraints.values():
            needed |= requirements(rule)
        for entry in self.metrics.values():
            if not isinstance(entry, dict) or not isinstance(entry.get("field"), str):
                raise ValueError("metric requires a fact field")
        if capabilities is not None and needed - set(capabilities):
            raise ValueError(f"unsupported required evaluation facts: {sorted(needed - set(capabilities))}")
        return self


class TaskEvaluator:
    def __init__(self, spec, baseline):
        self.spec = spec.validate()
        self.definition_digest = hashlib.sha256(json.dumps(asdict(spec), sort_keys=True,
            ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        self.engine = PredicateEngine(baseline)
        self.baseline = baseline
        self.first = {}
        self.success_time = None
        self.result: TaskEvaluationResult | None = None
        self.last_tick = baseline.tick
        self.last_wall = baseline.wall_seconds

    def update(self, frame, *, termination=None):
        if frame.tick < self.last_tick or frame.wall_seconds < self.last_wall:
            raise ValueError("evaluation time must be monotonic")
        self.last_tick, self.last_wall = frame.tick, frame.wall_seconds
        progress = {}
        for name, entry in self.spec.progress.items():
            rule = entry["predicate"] if entry["mode"] == "current" else {"ever": entry["predicate"]}
            match = self.engine.evaluate(rule, frame)
            if match.value is True and name not in self.first:
                self.first[name] = {"tick": frame.tick, "wall_seconds": frame.wall_seconds}
            progress[name] = {"value": match.value, "first_reached": self.first.get(name), "evidence": match.evidence}
        success = self.engine.evaluate(self.spec.success, frame)
        constraints = {name: self.engine.evaluate(rule, frame) for name, rule in self.spec.constraints.items()}
        values = [success.value, *(m.value for m in constraints.values())]
        passed = False if False in values else None if None in values else True
        if passed is True and self.success_time is None:
            self.success_time = {"game_ticks": frame.tick - self.baseline.tick,
                                 "wall_seconds": frame.wall_seconds - self.baseline.wall_seconds}
        metrics = {}
        for name, entry in self.spec.metrics.items():
            value = frame.values.get(entry["field"])
            if entry.get("delta", False):
                initial = self.baseline.values.get(entry["field"])
                value = value - initial if value is not None and initial is not None else None
            metrics[name] = {"value": value, "known": value is not None}
        self.result = {"revision": self.spec.revision, "definition_digest": self.definition_digest, "success": passed,
                       "success_evidence": success.evidence, "progress": progress,
                       "constraints": {k: asdict(v) for k, v in constraints.items()},
                       "completion_time": self.success_time, "metrics": metrics,
                       "termination": termination,
                       "elapsed": {"game_ticks": frame.tick - self.baseline.tick,
                                   "wall_seconds": frame.wall_seconds - self.baseline.wall_seconds}}
        return self.result
