"""Fixed acceptance rules, separate from collection rewards and teacher labels."""
import math


def qualify(metrics, criteria):
    if not criteria:
        return {"accepted": False, "reason": "acceptance criteria not configured"}
    failures = []
    for name, rule in criteria.items():
        if name not in metrics or not isinstance(metrics[name], (int, float)) or not math.isfinite(metrics[name]):
            failures.append(f"missing or invalid metric: {name}")
            continue
        if set(rule) - {"minimum", "maximum"} or not rule:
            raise ValueError(f"invalid acceptance rule: {name}")
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in rule.values()):
            raise ValueError("acceptance bounds must be finite")
        if "minimum" in rule and metrics[name] < rule["minimum"]:
            failures.append(name)
        if "maximum" in rule and metrics[name] > rule["maximum"]:
            failures.append(name)
    return {"accepted": not failures, "failures": failures}


def evaluate_suite(config, output):
    """A frozen held-out suite against an already-deployed, identified checkpoint."""
    from pathlib import Path
    from .storage import freeze, read_json, write_json
    from .rollouts import collect
    if not config["episodes"] or not config["expected_model"] or not config["suite_revision"]:
        raise ValueError("evaluation needs episodes, expected_model and suite_revision")
    output = Path(output)
    freeze(output / "suite.json", config)
    reports = []
    for index, episode in enumerate(config["episodes"]):
        directory = output / f"episode_{index:06d}"
        configured = {**episode, "expected_model": config["expected_model"]}
        if directory.exists():
            freeze(directory / "config.json", configured)
            report = read_json(directory / "report.json")
            if report.get("status") != "completed":
                raise RuntimeError("incomplete evaluation episode requires reconciliation")
        else:
            report = collect(configured, directory)
        reports.append(report)
        if not report.get("session_reusable", False):
            raise RuntimeError("model request still in flight; restart its owned service before continuing evaluation")
    outcomes = [r["task_outcome"]["status"] for r in reports]
    metrics = {"success_rate": outcomes.count("passed") / len(outcomes),
               "episode_count": len(outcomes),
               "mean_control_wall_seconds": sum(r["realtime"]["control_wall_seconds"] for r in reports) / len(reports)}
    result = {"metrics": metrics, "suite_revision": config["suite_revision"],
              "expected_model": config["expected_model"], "episodes": outcomes}
    write_json(output / "evaluation.json", result)
    return result
