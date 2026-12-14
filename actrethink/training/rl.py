"""Explicit capability checking for future online/offline RL implementations."""
from typing import Protocol


class RLBackend(Protocol):
    def required_fields(self) -> set[str]: ...
    def update(self, trajectories, config): ...


def validate_trajectory(trajectory, required_fields):
    for step in trajectory:
        required = {"observation", "output", "policy_revision", "reward_components",
                    "executed_ticks", "terminated", "truncated"} | set(required_fields)
        missing = required - step.keys()
        if missing:
            raise ValueError(f"RL backend requires unavailable fields: {sorted(missing)}")
        if step["executed_ticks"] <= 0:
            raise ValueError("unexecuted proposals are not RL transitions")


def require_policy_capabilities(available, required):
    missing = set(required) - set(available)
    if missing:
        raise ValueError(f"policy backend lacks RL capabilities: {sorted(missing)}")
