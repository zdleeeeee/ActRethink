"""Shared, serializable contracts. No simulator or training framework imports."""
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class PolicyObservation:
    image: Any
    instruction: str
    guidance: str = ""


@dataclass(frozen=True)
class TaskSpec:
    id: str
    instruction: str
    scenario: dict
    game_ticks: int
    wall_seconds: float | None
    preparation_ticks: int
    revision: str
    backend: str = "minestudio-1.16.5"
    evaluation: dict | None = None

    def validate(self):
        if self.backend != "minestudio-1.16.5":
            raise ValueError("Fabric is not implemented; use the MineStudio backend")
        if not self.id or not self.instruction.strip() or not self.revision:
            raise ValueError("task identity, revision and instruction are required")
        import math
        for name in ("game_ticks", "preparation_ticks"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be an explicit positive integer")
        if self.wall_seconds is not None and (not isinstance(self.wall_seconds, (int, float)) or not math.isfinite(self.wall_seconds) or self.wall_seconds <= 0):
            raise ValueError("wall_seconds must be positive and finite, or null for tick-only pause")


@dataclass(frozen=True)
class TaskFeedback:
    status: str
    completed: tuple[str, ...]
    reason: str = ""
    reward: float = 0.
    components: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelArtifact:
    base_model: str
    adapter: str
    merged_model: str | None
    dataset_digest: str
    revision: str


class EnvironmentBackend(Protocol):
    def capabilities(self) -> dict: ...
    def reset(self, task: TaskSpec) -> PolicyObservation: ...
    def step_tick(self, action: Any) -> tuple[PolicyObservation, TaskFeedback, bool, bool]: ...
    def close(self) -> None: ...


class TrainingBackend(Protocol):
    def capabilities(self) -> dict: ...
    def validate(self, config: dict) -> None: ...
    def train(self, config: dict) -> ModelArtifact: ...
