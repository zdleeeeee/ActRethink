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


def evaluate_suite(config, output, *, on_session_unusable=None):
    """A frozen held-out suite against an already-deployed, identified checkpoint."""
    from pathlib import Path
    from .storage import freeze, read_json, write_json
    from .rollouts import collect
    if not config["episodes"] or not config["expected_model"] or not config["suite_revision"]:
        raise ValueError("evaluation needs episodes, expected_model and suite_revision")
    output = Path(output)
    freeze(output / "suite.json", config)
    reports = []
    evaluation_versions = {}
    modes = {"facts" if e["task"].get("evaluation") is not None else "legacy" for e in config["episodes"]}
    if len(modes) != 1:
        raise ValueError("do not aggregate legacy and simplified evaluation in one suite")
    from .timing import validate_timing
    time_modes = {validate_timing(e) for e in config['episodes']}
    if len(time_modes) != 1:
        raise ValueError('do not aggregate pause and realtime in the same evaluation suite')
    for episode in config["episodes"]:
        task = episode["task"]
        if task.get("evaluation") is not None:
            from dataclasses import asdict
            from .task_specs import load_spec
            from .storage import digest
            fingerprint = digest(asdict(load_spec(task["evaluation"])))
            key = (task["id"], task["revision"])
            if key in evaluation_versions and evaluation_versions[key] != fingerprint:
                raise ValueError("a task version cannot have multiple evaluation definitions")
            evaluation_versions[key] = fingerprint
    for index, episode in enumerate(config["episodes"]):
        task = episode["task"]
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
        if task.get("evaluation") is not None:
            actual = report["task_outcome"].get("evaluation", {}).get("definition_digest")
            if actual != evaluation_versions[(task["id"], task["revision"])]:
                raise ValueError("stored evaluation definition differs; use a new suite version")
        if not report.get("session_reusable", False):
            if on_session_unusable is None:
                raise RuntimeError("model request still in flight; restart its owned service before continuing evaluation")
            on_session_unusable(index + 1 < len(config['episodes']))
    outcomes = [r["task_outcome"]["status"] for r in reports]
    evaluations = [r["task_outcome"].get("evaluation") for r in reports]
    modes = {"facts" if e is not None else "legacy" for e in evaluations}
    if len(modes) != 1:
        raise ValueError("do not aggregate legacy and simplified evaluation in one suite")
    known = [i for i, e in enumerate(evaluations) if
             (e is None or e["success"] is not None) and outcomes[i] not in ("error", "aborted")]
    successes = sum(outcomes[i] == "passed" for i in known)
    times = [e["completion_time"] for e in evaluations if e is not None and e["success"] is True]
    metrics = {"success_rate": successes / len(known) if known else None,
               "valid_episode_count": len(known), "unknown_count": sum(e is not None and e["success"] is None for e in evaluations),
               "aborted_or_error_count": sum(o in ("error", "aborted") for o in outcomes),
               "episode_count": len(outcomes),
               "mean_control_wall_seconds": sum(r["realtime"]["control_wall_seconds"] for r in reports) / len(reports)}
    if times:
        metrics["mean_success_game_ticks"] = sum(t["game_ticks"] for t in times) / len(times)
        metrics["mean_success_wall_seconds"] = sum(t["wall_seconds"] for t in times) / len(times)
    per_task = {}
    for index, episode in enumerate(config['episodes']):
        task = episode['task']
        key = task['id'] + '/' + task['revision']
        item = per_task.setdefault(key, {'episode_count': 0, 'valid_episode_count': 0,
                                        'successes': 0, 'unknown_count': 0,
                                        'aborted_or_error_count': 0})
        item['episode_count'] += 1
        item['valid_episode_count'] += int(index in known)
        item['successes'] += int(index in known and outcomes[index] == 'passed')
        item['unknown_count'] += int(evaluations[index] is not None and evaluations[index]['success'] is None)
        item['aborted_or_error_count'] += int(outcomes[index] in ('error', 'aborted'))
    for key, item in per_task.items():
        item['success_rate'] = (item['successes'] / item['valid_episode_count']
                                if item['valid_episode_count'] else None)
        for name, value in item.items():
            metrics['task/' + key + '/' + name] = value
    result = {"metrics": metrics, "suite_revision": config["suite_revision"],
              'time_mode': next(iter(time_modes)),
              "expected_model": config["expected_model"], "episodes": outcomes,
              "task_evaluations": evaluations, 'per_task': per_task}
    write_json(output / "evaluation.json", result)
    return result
