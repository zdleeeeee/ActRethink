"""Three-valued, replayable predicates over backend-independent facts."""
from dataclasses import dataclass
import json
from math import dist
from .facts import number


@dataclass(frozen=True)
class Match:
    value: bool | None
    evidence: dict


REQUIRES = {"inventory": "inventory", "delta": None, "equipment": "equipment",
            "block": "blocks", "near": "position", "compare": None}
COMPONENTS = {}


def register_component(name, dependencies, evaluate):
    """Register trusted application code, never execute teacher-generated code."""
    if name in REQUIRES or name in COMPONENTS or not callable(dependencies) or not callable(evaluate):
        raise ValueError("component name must be new and handlers callable")
    COMPONENTS[name] = (dependencies, evaluate)


def requirements(rule):
    for operator in ("all", "any"):
        if operator in rule:
            if set(rule) != {operator} or not isinstance(rule[operator], list) or not rule[operator]:
                raise ValueError("compositor requires a nonempty predicate list")
            return set().union(*(requirements(child) for child in rule[operator]))
    if "ever" in rule:
        if set(rule) != {"ever"}:
            raise ValueError("ever accepts one nested predicate")
        return requirements(rule["ever"])
    kind = rule.get("kind")
    if kind in COMPONENTS:
        return set(COMPONENTS[kind][0](rule))
    if kind not in REQUIRES:
        raise ValueError(f"unknown predicate component: {kind}")
    required = {"inventory": {"item", "minimum"}, "delta": {"field", "item", "minimum"},
                "equipment": {"slot", "item"}, "block": {"pos", "item"},
                "near": {"pos", "maximum"}, "compare": {"field", "op", "value"}}[kind]
    if required - rule.keys():
        raise ValueError(f"incomplete predicate: {kind}")
    if kind in ("inventory", "delta") and not number(rule["minimum"]):
        raise ValueError("predicate minimum must be finite")
    if kind in ("block", "near") and (len(rule["pos"]) != 3 or not all(number(x) for x in rule["pos"])):
        raise ValueError("predicate requires a finite three-coordinate position")
    if kind == "block" and any(int(x) != x for x in rule["pos"]):
        raise ValueError("block position must have integer coordinates")
    if kind == "near" and (not number(rule["maximum"]) or rule["maximum"] < 0):
        raise ValueError("near requires nonnegative finite distance")
    if kind == "compare" and rule["op"] not in ("eq", "ge", "le"):
        raise ValueError("unsupported comparison")
    return {rule["field"] if kind in ("delta", "compare") else REQUIRES[kind]}


class PredicateEngine:
    def __init__(self, baseline):
        self.baseline = baseline
        self.ever = {}
        self.unknown_history = set()

    def evaluate(self, rule, frame):
        requirements(rule)
        if frame.episode != self.baseline.episode:
            raise ValueError("predicate history cannot cross episodes")
        evidence = {"episode": frame.episode, "tick": frame.tick, "source": frame.source}
        for op in ("all", "any"):
            if op in rule:
                matches = [self.evaluate(child, frame) for child in rule[op]]
                values = [m.value for m in matches]
                if op == "all":
                    result = False if False in values else None if None in values else True
                else:
                    result = True if True in values else None if None in values else False
                return Match(result, {**evidence, "children": [m.evidence for m in matches]})
        if "ever" in rule:
            key = json.dumps(rule, sort_keys=True)
            match = self.evaluate(rule["ever"], frame)
            if match.value is None:
                self.unknown_history.add(key)
            if match.value is True and key not in self.ever:
                self.ever[key] = match
            if key in self.ever:
                return self.ever[key]
            return Match(None, {**evidence, "unknown_history": True}) if key in self.unknown_history else match
        kind, facts = rule["kind"], frame.values
        if kind in COMPONENTS:
            missing = requirements(rule) - facts.keys()
            if missing:
                return Match(None, {**evidence, "missing": sorted(missing)})
            match = COMPONENTS[kind][1](rule, frame, self.baseline)
            if not isinstance(match, Match):
                raise TypeError("predicate component must return Match")
            return match
        needed = next(iter(requirements(rule)))
        if needed not in facts:
            return Match(None, {**evidence, "missing": [needed]})
        actual, expected = None, None
        if kind == "inventory":
            actual, expected = facts["inventory"].get(rule["item"], 0), rule["minimum"]
            result = actual >= expected
        elif kind == "delta":
            field = rule["field"]
            if field not in self.baseline.values:
                return Match(None, {**evidence, "missing_baseline": [field]})
            actual = facts[field].get(rule["item"], 0) - self.baseline.values[field].get(rule["item"], 0)
            expected = rule["minimum"]
            result = actual >= expected if expected >= 0 else actual <= expected
        elif kind == "equipment":
            actual, expected = facts["equipment"].get(rule["slot"]), rule["item"]
            result = None if actual is None else actual == expected
        elif kind == "block":
            key = ",".join(str(int(x)) for x in rule["pos"])
            actual, expected = facts["blocks"].get(key), rule["item"]
            result = None if actual is None else actual == expected
        elif kind == "near":
            actual, expected = dist(facts["position"], [p + .5 for p in rule["pos"]]), rule["maximum"]
            result = actual <= expected
        else:
            actual, expected = facts[rule["field"]], rule["value"]
            result = {"eq": lambda: actual == expected, "ge": lambda: actual >= expected,
                      "le": lambda: actual <= expected}[rule["op"]]()
        return Match(result, {**evidence, "actual": actual, "expected": expected})
