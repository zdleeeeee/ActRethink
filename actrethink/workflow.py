"""Config-driven learning rounds. S2 outputs are data, never executable handlers."""
from dataclasses import asdict
from pathlib import Path
from .evaluation import qualify
from .orchestration import LearningRound, PHASES
from .storage import freeze


def resolve(value, previous):
    if isinstance(value, dict):
        if set(value) == {"$ref"}:
            result = previous
            for component in value["$ref"].split("."):
                result = result[int(component)] if isinstance(result, list) else result[component]
            return result
        return {key: resolve(v, previous) for key, v in value.items()}
    if isinstance(value, list):
        return [resolve(v, previous) for v in value]
    return value


def operation(spec):
    kind, args = spec["kind"], spec["args"]
    if kind == "collect":
        from .rollouts import collect
        return collect(args["config"], args["output"])
    if kind == "review":
        from .teachers import Teacher
        return {"review": Teacher(args["config"]).review(args["video"], args["instruction"],
                    args["output"], replay=args.get("replay", False))}
    if kind == "course":
        from .curricula import validate_course, select
        if "teacher" in args:
            from .teachers import Teacher
            course = Teacher(args["teacher"]).propose(args["review"], args["template"],
                        args["output"], replay=args.get("replay", False))
        else:
            course = validate_course(args["course"])
        if args.get("selection") is not None:
            selected = select(course, **args["selection"])
            if selected is None:
                raise ValueError("course has no eligible unqualified task")
            course = {**course, "selected_id": selected,
                      "selected_task": next(t for t in course["tasks"] if t["id"] == selected)}
        return course
    if kind == "dataset":
        from .datasets import export_reviewed
        samples = export_reviewed(args["episode"], args["review"], args["output"])
        return {"file": str(Path(args["output"]).resolve() / "samples.jsonl"), "samples": len(samples)}
    if kind == "relabel":
        from .relabel import relabel
        return relabel(args["facts"], args["evaluation"], args["reward"], args["output"])
    if kind == "train":
        from .training.lora import LoRABackend, merge_adapter
        artifact = LoRABackend().train(args["config"])
        if args.get("merged_output"):
            artifact = merge_adapter(artifact, args["merged_output"])
        return asdict(artifact)
    if kind == "external":
        from .jobs import run_job
        return run_job(args["config"], args["output"])
    if kind == "evaluate":
        from .evaluation import evaluate_suite
        return evaluate_suite(args["config"], args["output"])
    if kind == "accept":
        result = qualify(args["metrics"], args["criteria"])
        result["artifact"] = args["artifact"]
        if result["accepted"]:
            # New acceptance artifact; never silently overwrite an existing version.
            freeze(args["output"], result)
        return result
    raise ValueError(f"unsupported workflow operation: {kind}")


def run_round(config, output):
    if set(config["phases"]) != set(PHASES):
        raise ValueError("configure every learning phase explicitly")
    # Validate operation families before any work. Only trusted local configuration
    # can declare external jobs; teacher-generated course fields cannot do so.
    permitted = {"diagnose": {"review", "external"}, "course": {"course"},
                 "collect": {"collect", "external"}, "dataset": {"dataset", "external"},
                 "train": {"train", "external"}, "evaluate": {"evaluate", "external"}, "accept": {"accept"}}
    for phase, spec in config["phases"].items():
        if spec["kind"] not in permitted[phase]:
            raise ValueError(f"invalid operation for {phase}")
    handlers = {phase: (lambda previous, spec=spec: operation(resolve(spec, previous)))
                for phase, spec in config["phases"].items()}
    return LearningRound(output, config).run(handlers)
