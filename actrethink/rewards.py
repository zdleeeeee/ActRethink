"""Environment-private event rewards; never included in model observations."""
import math
from .core import TaskFeedback


class CheckpointReward:
    def __init__(self, *, checkpoint_weights, success_reward, failure_reward, revision):
        self.weights = dict(checkpoint_weights)
        self.success = success_reward
        self.failure = failure_reward
        self.revision = revision
        if not revision or any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in
                               [*self.weights.values(), self.success, self.failure]):
            raise ValueError("finite rewards and a revision are required")
        self.reset()

    def reset(self):
        self.identity = None
        self.seen = set()
        self.finished = False

    def update(self, state, *, reason=""):
        identity = (state.get("session"), state["run"], state["task"])
        if self.identity is None:
            self.identity = identity
        elif identity != self.identity:
            raise ValueError("reward received a different episode without reset")
        components = {}
        if state["status"] == "preparing":
            return TaskFeedback("preparing", (), reason)
        completed = tuple(state["completed"])
        if not self.finished:
            for goal in completed:
                if goal not in self.seen:
                    components[goal] = self.weights.get(goal, 0.)
                    self.seen.add(goal)
            if state["status"] in ("passed", "failed", "aborted", "truncated", "error"):
                self.finished = True
                if state["status"] in ("passed", "failed"):
                    components["terminal"] = self.success if state["status"] == "passed" else self.failure
        return TaskFeedback(state["status"], completed, reason, sum(components.values()), components)
