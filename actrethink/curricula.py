"""Validated dependency graphs and interchangeable course selectors."""
import random
from .core import TaskSpec
from .environments.watcher import scenario_for


def validate_course(course):
    tasks = {t["id"]: t for t in course["tasks"]}
    if len(tasks) != len(course["tasks"]):
        raise ValueError("duplicate course task id")
    for task in tasks.values():
        spec = TaskSpec(**task)
        scenario_for(spec)
        if spec.evaluation is not None:
            from .task_specs import load_spec
            from .environments.fact_watcher import CAPABILITIES
            load_spec(spec.evaluation).validate(CAPABILITIES)
    dependencies = course["dependencies"]
    if set(dependencies) != set(tasks):
        raise ValueError("dependencies must describe every task")
    visited, active = set(), set()
    def visit(task):
        if task not in tasks:
            raise ValueError(f"missing dependency task: {task}")
        if task in active:
            raise ValueError("cyclic course dependencies")
        if task in visited:
            return
        active.add(task)
        for parent in dependencies[task]:
            visit(parent)
        active.remove(task)
        visited.add(task)
    for task in tasks:
        visit(task)
    return course


def select(course, *, strategy, qualified, scores, seed=None, teacher_choice=None):
    validate_course(course)
    candidates = [t["id"] for t in course["tasks"] if
                  t["id"] not in qualified and set(course["dependencies"][t["id"]]) <= set(qualified)]
    if not candidates:
        return None
    if strategy == "fixed":
        return candidates[0]
    if strategy == "random":
        if seed is None:
            raise ValueError("random scheduler requires a recorded seed")
        return random.Random(seed).choice(candidates)
    if strategy == "weakest":
        if any(t not in scores for t in candidates):
            raise ValueError("weakest scheduler requires comparable scores for every candidate")
        return min(candidates, key=lambda t: scores[t])
    if strategy == "teacher" and teacher_choice in candidates:
        return teacher_choice
    raise ValueError("unknown scheduling strategy or ineligible teacher choice")
