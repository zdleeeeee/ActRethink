"""Contextual weakness evidence; no universal primitive vocabulary or problem kind."""
from dataclasses import asdict, dataclass
from .storage import freeze


@dataclass(frozen=True)
class Weakness:
    id: str
    source_episode: str
    task_revision: str
    frame_start: int
    frame_end: int
    observation: str
    hypothesis: str
    context: str
    confidence_note: str
    prior_training: tuple[str, ...] = ()

    def validate(self):
        if not self.id or not self.source_episode or not self.task_revision:
            raise ValueError("weakness requires source identity")
        if self.frame_start < 0 or self.frame_end < self.frame_start:
            raise ValueError("invalid weakness evidence range")
        if not self.observation or not self.context or not self.confidence_note:
            raise ValueError("weakness requires contextual evidence and uncertainty")
        return self


def save_weaknesses(path, weaknesses):
    if len({w.id for w in weaknesses}) != len(weaknesses):
        raise ValueError("duplicate weakness ids")
    freeze(path, {"schema": 1, "weaknesses": [asdict(w.validate()) for w in weaknesses]})
