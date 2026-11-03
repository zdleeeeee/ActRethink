"""Config-driven Story32 quest task."""

from env.cyberpunk.tasks.cyberpunk_task import CyberpunkTask
from env.task_registry import TaskRegistry
from eval.cyberpunk.story_eval import (
    StoryQuestEvaluator,
    StoryScenario,
    scenario_from_task_config,
)


task_registry = TaskRegistry("cyberpunk")


@task_registry.register_task("StoryQuest")
class StoryQuest(CyberpunkTask):
    def __init__(self, scenario: StoryScenario | None = None, **kwargs):
        if scenario is None:
            scenario = scenario_from_task_config(kwargs.get("task_name"), kwargs)
        super().__init__(
            task_name=scenario.id,
            save_name=scenario.save_name,
            prompt=scenario.prompt,
            load_wait=scenario.load_wait_seconds,
            max_step=1_000_000,
        )
        self.scenario = scenario
        self.evaluator = StoryQuestEvaluator(scenario)

    def init_task(self, bridge):
        super().init_task(bridge)
        if self.scenario.target_type == "tapeworm_segment":
            _response, snapshot = bridge.list_quests(wait=0.8)
            self.evaluator.initialize_active_quests((snapshot or {}).get("active", []))

    def isfinished(self, events, state=None, **kwargs):
        return self.evaluator.evaluate(events)
