"""Fact-based task evaluation. Shares fixtures, not legacy success ordering."""
from dataclasses import asdict
import time
from mcu_watcher.facts import extract
from mcu_watcher.task_evaluation import TaskEvaluator
from mcu_watcher.telemetry import EventWriter
from mcu_watcher.minestudio import WatcherRunner, Snapshot, VOXEL_RANGE
from ..core import PolicyObservation, TaskFeedback
from ..fact_rewards import FactReward, RewardSpec
from ..task_specs import load_spec
from ..storage import append, freeze, digest
from .watcher import scenario_for

CAPABILITIES = {"inventory", "equipment", "position", "blocks", "health", "deaths",
                "use_item", "mine_block", "pickup", "craft_item", "kill_entity"}


class FactWatcherEnvironment:
    def __init__(self, adapter, reward_spec, *, log):
        self.adapter = adapter
        self.reward_spec = RewardSpec(**reward_spec).validate(CAPABILITIES)
        self.writer = EventWriter(log, "minestudio-1.16.5", "env_step")
        self.facts_file = log.parent / "facts.jsonl"
        self.tick = 0
        self.status = "preparing"
        self.task = None

    def reset(self, task):
        if self.task is not None:
            self.finish("aborted", "environment_reset")
        self.task = task
        self.spec = load_spec(task.evaluation).validate(CAPABILITIES)
        freeze(self.facts_file.parent / "evaluation_spec.json", asdict(self.spec))
        freeze(self.facts_file.parent / "reward_spec.json", asdict(self.reward_spec))
        fixture = scenario_for(task)
        readiness = WatcherRunner(fixture, manage_boundaries=False)
        image, info = self.adapter.reset({"text": task.instruction,
                    "custom_init_commands": fixture.commands(),
                    "evaluation": {"initial": {"marker": {"bounds": list(VOXEL_RANGE)}}}})
        waited = 0
        while not readiness.ready(Snapshot.from_info(info)):
            if waited >= task.preparation_ticks:
                raise RuntimeError("fixture_not_ready")
            from env.const_var import EMPTY_ACTION
            prepared = self.adapter.prepare_actions([EMPTY_ACTION] * 6)[0]
            image, _, ended, truncated, info = self.adapter.step_tick(prepared)
            waited += 1
            if ended or truncated:
                raise RuntimeError("fixture_environment_ended")
        self.tick = 0
        self.started = time.monotonic()
        self.deadline = (self.started + task.wall_seconds if task.wall_seconds is not None else None)
        import uuid
        self.episode = uuid.uuid4().hex
        self.frame = extract(info, episode=self.episode, tick=0, wall_seconds=0.)
        self.evaluator = TaskEvaluator(self.spec, self.frame)
        self.reward = FactReward(self.reward_spec, self.frame)
        self.status = "running"
        self.writer.emit("started", task=task.id, episode=self.episode,
                         evaluation_revision=self.spec.revision, reward_revision=self.reward_spec.revision)
        self._consume(None)
        return PolicyObservation(image, task.instruction)

    def _consume(self, termination):
        self.evaluation_result = self.evaluator.update(self.frame, termination=termination)
        if self.evaluation_result["success"] is True:
            self.status = "passed"
            termination = "passed"
            self.evaluation_result["termination"] = termination
        elif termination:
            self.status = termination
        self.reward_result = self.reward.update(self.frame, self.evaluation_result, failure=termination == "failed")
        append(self.facts_file, {"schema": 1, "frame": self.frame.to_dict(), "termination": termination,
                                "evaluation_revision": self.spec.revision,
                                "evaluation_digest": digest(asdict(self.spec)),
                                "reward_revision": self.reward_spec.revision})
        append(self.facts_file.parent / "evaluations.jsonl", self.evaluation_result)
        append(self.facts_file.parent / "rewards.jsonl", asdict(self.reward_result))
        completed = tuple(k for k, v in self.evaluation_result["progress"].items() if v["value"] is True)
        # Compatibility scalar cannot silently stand in for an unknown reward.
        self.last_feedback = TaskFeedback(self.status, completed, termination or "",
                    self.reward_result.value if self.reward_result.value is not None else 0.,
                    self.reward_result.components)
        if self.status != "running":
            self.writer.emit("finished", task=self.task.id, episode=self.episode,
                             status=self.status, evaluation=self.evaluation_result)
        if self.reward_result.value is None:
            raise ValueError("required reward facts unavailable; inspect private/rewards.jsonl; configure supported rewards or extend telemetry")

    def step_tick(self, action):
        if self.status != "running":
            raise RuntimeError("no running fact-based episode")
        mode = getattr(self, 'execution_time_mode', 'realtime')
        image, _, terminated, truncated, info = self.adapter.step_tick(action, **({'time_mode': mode} if mode == 'pause' else {}))
        self.tick += 1
        self.last_execution = info["adapter"]
        self.frame = extract(info, episode=self.episode, tick=self.tick,
                             wall_seconds=time.monotonic() - self.started,
                             execution={**getattr(self, 'execution_context', {}), **self.last_execution})
        reason = "truncated" if truncated or self.tick >= self.task.game_ticks else "failed" if terminated else None
        self._consume(reason)
        return PolicyObservation(image, self.task.instruction), self.last_feedback, terminated, truncated

    def finish(self, status, reason):
        if self.status == "running" and hasattr(self, "evaluator"):
            self.status = status
            self.evaluation_result = self.evaluator.update(self.frame, termination=status)
            self.evaluation_result["termination_reason"] = reason
            self.reward_result = self.reward.update(self.frame, self.evaluation_result, failure=status == "failed")
            append(self.facts_file, {"event": "episode_end", "episode": self.episode,
                    "tick": self.tick, "termination": status, "reason": reason,
                    "wall_seconds": time.monotonic() - self.started})
            append(self.facts_file.parent / "evaluations.jsonl", self.evaluation_result)
            append(self.facts_file.parent / "rewards.jsonl", asdict(self.reward_result))
            self.last_feedback = TaskFeedback(status, self.last_feedback.completed, reason,
                self.reward_result.value if self.reward_result.value is not None else 0., self.reward_result.components)
            self.writer.emit("finished", task=self.task.id, episode=self.episode, status=status,
                             evaluation=self.evaluation_result)

    def close(self):
        self.finish("aborted", "environment_closed")
        self.adapter.close()
