"""Replay new rewards from recorded facts without touching original evidence."""
from dataclasses import asdict
from pathlib import Path
from mcu_watcher.facts import FactFrame
from mcu_watcher.task_evaluation import TaskEvaluator
from .fact_rewards import FactReward, RewardSpec
from .task_specs import load_spec
from .storage import rows, write_json, digest


def relabel(facts_file, evaluation_spec, reward_spec, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    evaluation_spec = load_spec(evaluation_spec)
    reward_spec = RewardSpec(**reward_spec).validate()
    source_records = list(rows(facts_file))
    if any("frame" not in r and r.get("event") != "episode_end" for r in source_records):
        raise ValueError("unexpected evidence record")
    records = [dict(r) for r in source_records if "frame" in r]
    endings = [r for r in source_records if r.get("event") == "episode_end"]
    if endings:
        if source_records[-1].get("event") != "episode_end":
            raise ValueError("evidence continues after episode end")
        if len(endings) != 1 or not records or endings[0]["episode"] != records[-1]["frame"]["episode"]:
            raise ValueError("invalid episode end evidence")
        if endings[0]["tick"] != records[-1]["frame"]["tick"]:
            raise ValueError("end tick does not match recorded evidence")
    if not records or records[0]["frame"]["tick"] != 0:
        raise ValueError("relabel requires a recorded ready baseline; legacy logs need explicit conversion")
    if any(r.get("evaluation_digest") != digest(asdict(evaluation_spec)) for r in records):
        raise ValueError("fixed evaluation differs or lacks provenance; rewards cannot change success labels")
    frames = [FactFrame(**r["frame"]) for r in records]
    if any(f.episode != frames[0].episode for f in frames):
        raise ValueError("relabel input crosses episodes")
    if [f.tick for f in frames] != list(range(len(frames))):
        raise ValueError("missing, duplicated or unordered formal ticks")
    evaluator, reward = TaskEvaluator(evaluation_spec, frames[0]), FactReward(reward_spec, frames[0])
    results = []
    for record, frame in zip(records, frames):
        evaluation = evaluator.update(frame, termination=record.get("termination"))
        result = reward.update(frame, evaluation, failure=record.get("termination") == "failed")
        results.append({"tick": frame.tick, "evaluation": evaluation, "reward": asdict(result)})
    if endings:
        evaluation = evaluator.update(frames[-1], termination=endings[0]["termination"])
        result = reward.update(frames[-1], evaluation, failure=endings[0]["termination"] == "failed")
        results.append({"event": "episode_end", "tick": frames[-1].tick,
                        "evaluation": evaluation, "reward": asdict(result)})
    valid = all(r["reward"]["value"] is not None for r in results)
    artifact = {"schema": 1, "source_digest": digest(source_records), "evaluation": asdict(evaluation_spec),
                "reward": asdict(reward_spec), "valid_for_training": valid, "records": results}
    write_json(output, artifact)
    if not valid:
        raise ValueError(f"reward evidence incomplete; diagnostic artifact written to {output}; recollect required facts")
    return artifact
