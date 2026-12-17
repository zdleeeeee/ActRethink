"""MineStudio integration: one owner of fixture setup, readiness and tick checks."""
from dataclasses import replace
import time
from ..core import PolicyObservation, TaskSpec


def scenario_for(task):
    from mcu_watcher.minestudio import SCENARIOS, Goal, Scenario
    task.validate()
    spec = task.scenario
    if set(spec) == {"stock"}:
        if spec["stock"] not in SCENARIOS:
            if task.evaluation is None:
                raise ValueError("additional fixtures require an explicit versioned evaluation")
            from .fixtures import additional_fixture
            scenario = additional_fixture(spec["stock"])
        else:
            scenario = SCENARIOS[spec["stock"]]
    else:
        allowed = {"pitch", "loadout", "setup", "ready", "goals"}
        if set(spec) != allowed:
            raise ValueError(f"custom scenario requires exactly {sorted(allowed)}")
        scenario = Scenario(task.id, spec["pitch"], spec["loadout"], tuple(spec["setup"]),
                            tuple(spec["ready"]),
                            tuple(Goal(g["id"], g["label"], tuple(g["checks"])) for g in spec["goals"]))
    # Watcher's original hard-coded readiness timeout is not used by this adapter.
    scenario = replace(scenario, id=task.id, timeout_steps=task.game_ticks)
    supported = {"inventory", "equipment", "delta", "block", "near"}
    if not scenario.goals or len({g.id for g in scenario.goals}) != len(scenario.goals):
        raise ValueError("scenario needs uniquely named goals")
    for rule in (*scenario.ready, *(r for g in scenario.goals for r in g.checks)):
        if rule.get("kind") not in supported:
            raise ValueError(f"unsupported MineStudio sensor: {rule.get('kind')}")
        if rule["kind"] in ("block", "near"):
            if len(rule.get("pos", ())) != 3:
                raise ValueError("sensor position must have three coordinates")
        if rule["kind"] in ("inventory", "delta") and "minimum" not in rule:
            raise ValueError("count sensor requires minimum")
        required = {"inventory": {"item", "minimum"}, "equipment": {"item", "slot"},
                    "delta": {"field", "item", "minimum"}, "block": {"pos", "item"},
                    "near": {"pos", "maximum"}}[rule["kind"]]
        if required - rule.keys():
            raise ValueError(f"incomplete sensor: {rule['kind']}")
        if rule["kind"] == "delta" and rule["field"] not in {
                "inventory", "use_item", "mine_block", "pickup", "craft_item", "kill_entity"}:
            raise ValueError("unsupported delta statistic")
    if any(not isinstance(command, str) or not command.startswith("/") or "\n" in command
           for command in scenario.commands()):
        raise ValueError("scenario setup must contain individual Minecraft commands starting with /")
    def normalize(rule):
        return {**rule, **({"pos": tuple(rule["pos"])} if "pos" in rule else {})}
    scenario = replace(scenario, ready=tuple(normalize(r) for r in scenario.ready),
                       goals=tuple(replace(g, checks=tuple(normalize(r) for r in g.checks))
                                   for g in scenario.goals))
    return scenario


class WatcherEnvironment:
    def __init__(self, adapter, reward, *, log, recorder=None):
        self.adapter = adapter
        self.reward = reward
        self.log = log
        self.recorder = recorder
        self.runner = None
        self.task = None
        self.deadline = None
        self.last_feedback = None

    @staticmethod
    def capabilities():
        return {"backend": "minestudio-1.16.5", "stock_tasks": 6,
                "sensors": ["inventory", "equipment", "delta", "block", "near"],
                "actions": "generic_keyboard_mouse_v2", "structured_policy_input": False,
                "snapshot_restore": False}

    def reset(self, task: TaskSpec):
        from mcu_watcher.minestudio import WatcherRunner, VOXEL_RANGE
        if self.runner is not None:
            self.finish("aborted", "environment_reset")
        self.task = task
        scenario = scenario_for(task)
        if set(self.reward.weights) - {g.id for g in scenario.goals}:
            raise ValueError("reward references unknown checkpoints")
        self.runner = WatcherRunner(scenario, self.log, manage_boundaries=False)
        self.reward.reset()
        # No Watcher callbacks: the existing adapter executes scenario commands once;
        # this runner observes only the final fixture and subsequent formal ticks.
        image, info = self.adapter.reset({"text": task.instruction,
                                         "custom_init_commands": scenario.commands(),
                                         "evaluation": {"initial": {"marker": {"bounds": list(VOXEL_RANGE)}}}})
        state = self.runner.reset(info)
        waited = 0
        while state["status"] == "preparing":
            if waited >= task.preparation_ticks:
                self.finish("error", "fixture_not_ready")
                raise RuntimeError("fixture_not_ready")
            # Empty generic actions still sample the required voxels.
            from env.const_var import EMPTY_ACTION
            prepared = self.adapter.prepare_actions([EMPTY_ACTION] * 6)[0]
            image, _, terminated, truncated, info = self.adapter.step_tick(prepared)
            waited += 1
            # Only evaluate readiness here, without the upstream fixed wait limit.
            from mcu_watcher.minestudio import Snapshot
            if self.runner.ready(Snapshot.from_info(info)):
                state = self.runner.feed(info, tick=False)
            if terminated or truncated:
                self.finish("error", "fixture_environment_ended")
                raise RuntimeError("fixture environment ended")
        self.last_feedback = self.reward.update(self._state(state))
        self.deadline = (time.monotonic() + task.wall_seconds if task.wall_seconds is not None else None)
        return PolicyObservation(image, task.instruction)

    def _state(self, state):
        return {**state, "session": self.runner.writer.session}

    def step_tick(self, action):
        if self.runner is None or self.runner.round.status != "running":
            raise RuntimeError("no running Watcher episode")
        mode = getattr(self, 'execution_time_mode', 'realtime')
        image, _, terminated, truncated, info = self.adapter.step_tick(action, **({'time_mode': mode} if mode == 'pause' else {}))
        self.last_execution = info['adapter']
        state = self.runner.feed(info)
        reason = ""
        if state["status"] == "running":
            if truncated or self.runner.round.step >= self.task.game_ticks:
                reason = "environment_truncated" if truncated else "game_timeout"
                self.finish("truncated", reason)
                state["status"] = "truncated"
            elif terminated:
                reason = "environment_terminated"
                self.finish("failed", reason)
                state["status"] = "failed"
        self.last_feedback = self.reward.update(self._state(state), reason=reason)
        return PolicyObservation(image, self.task.instruction), self.last_feedback, terminated, truncated

    def finish(self, status, reason):
        if self.runner and self.runner.round.status in ("running", "preparing"):
            self.runner.round.status = status
            self.runner.emit("finished", status=status, reason=reason)

    def close(self):
        self.finish("aborted", "environment_closed")
        self.adapter.close()
