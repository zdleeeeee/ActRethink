"""Independent rewards over versioned facts and fixed task evaluation."""
from dataclasses import dataclass, field, asdict
from mcu_watcher.predicates import PredicateEngine, requirements
from mcu_watcher.facts import number


@dataclass(frozen=True)
class RewardSpec:
    revision: str
    success_reward: float
    failure_reward: float
    components: dict = field(default_factory=dict)

    def validate(self, capabilities=None):
        if not self.revision or not all(number(v) for v in (self.success_reward, self.failure_reward)):
            raise ValueError("reward revision and finite terminal weights required")
        for name, entry in self.components.items():
            if name == "terminal" or set(entry) != {"predicate", "weight", "mode"}:
                raise ValueError("reward component requires predicate, weight, mode and a non-reserved name")
            if entry["mode"] not in ("first", "current") or not number(entry["weight"]):
                raise ValueError("reward mode must be first/current with finite weight")
            needed = requirements(entry["predicate"])
            if capabilities is not None and needed - set(capabilities):
                raise ValueError(f"unsupported required reward facts: {sorted(needed - set(capabilities))}")
        return self


@dataclass(frozen=True)
class RewardResult:
    revision: str
    value: float | None
    components: dict
    missing: tuple[str, ...]


class FactReward:
    def __init__(self, spec, baseline):
        self.spec = spec.validate()
        self.engine = PredicateEngine(baseline)
        self.paid = set()
        self.uncertain_first = set()
        self.terminal_paid = False

    def update(self, frame, evaluation, *, failure=False):
        components, missing = {}, []
        for name, entry in self.spec.components.items():
            if entry["mode"] == "first" and name in self.paid:
                components[name] = 0.
                continue
            match = self.engine.evaluate(entry["predicate"], frame)
            if match.value is None:
                missing.append(name)
                if entry["mode"] == "first":
                    self.uncertain_first.add(name)
                continue
            if entry["mode"] == "first" and name in self.uncertain_first:
                missing.append(name)
                continue
            components[name] = entry["weight"] if match.value else 0.
            if match.value and entry["mode"] == "first":
                self.paid.add(name)
        if not self.terminal_paid:
            if evaluation["success"] is True:
                components["terminal"] = self.spec.success_reward
                self.terminal_paid = True
            elif failure:
                components["terminal"] = self.spec.failure_reward
                self.terminal_paid = True
            elif (evaluation["termination"] and evaluation["success"] is None and
                  (self.spec.success_reward != 0 or self.spec.failure_reward != 0)):
                missing.append("terminal")
        return RewardResult(self.spec.revision, None if missing else sum(components.values()),
                            components, tuple(missing))
