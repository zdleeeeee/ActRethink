"""Serializable plans, independent of collection, selection and optimization."""
import copy
from typing import Protocol, TypedDict
from ..core import TaskSpec
from ..storage import digest


class LearningOrganizer(Protocol):
    revision: str
    def plan(self, round_id: int, model: str, history: list, experience: list) -> dict: ...


class TrajectorySelector(Protocol):
    revision: str
    def select(self, episode, group) -> tuple[list, dict]: ...


class CollectionPlan(TypedDict):
    config: dict
    group: str


class DatasetPlan(TypedDict):
    seed: int
    quotas: list[dict]


def validate_plan(plan, heldout_groups):
    """Validate learning allocation; online S2 is an independent episode setting.

    coordination_config is passed through to the existing collector in both
    pause and realtime modes. Fixed organization does not imply unassisted play.
    """
    if plan.get('method') != 'sft':
        raise ValueError('only SFT is implemented; RL requires a capable training backend')
    if not plan.get('collection'):
        raise ValueError('explicit collection episodes required')
    for episode in plan['collection']:
        from ..timing import validate_timing
        validate_timing(episode['config'])
        TaskSpec(**episode['config']['task']).validate()
        if episode['config']['task'].get('evaluation') is None:
            raise ValueError('self-training requires versioned fact-based evaluation')
        if not episode['group'] or episode['group'] in heldout_groups:
            raise ValueError('collection scene group overlaps held-out data')
        for field in ('seed', 'settle_ticks'):
            if type(episode['config'].get(field)) is not int or episode['config'][field] < 0:
                raise ValueError(f'explicit nonnegative collection {field} required')
    dataset = plan['dataset']
    if type(dataset.get('seed')) is not int:
        raise ValueError('explicit dataset seed required')
    keys = set()
    for quota in dataset['quotas']:
        key = (quota['task'], quota['source'])
        if key in keys or quota['source'] not in ('current', 'history'):
            raise ValueError('unique task/current-or-history quotas required')
        keys.add(key)
        if type(quota['samples']) is not int or quota['samples'] < 0:
            raise ValueError('sample quota must be explicit and nonnegative')
        if type(quota.get('replacement')) is not bool:
            raise ValueError('replacement must be explicitly configured')
    if not keys:
        raise ValueError('dataset allocation required')


class FixedOrganizer:
    """Rules frozen in advance; schedule may explicitly vary between rounds."""
    revision = 'fixed-organizer-v1'
    def __init__(self, rounds):
        self.rounds = copy.deepcopy(rounds)

    def plan(self, round_id, model, history, experience):
        return {**copy.deepcopy(self.rounds[round_id]), 'round': round_id,
                'input_model': model, 'history_digest': digest(history),
                'experience_digest': digest(experience), 'organization_cost': {'teacher_calls': 0}}
