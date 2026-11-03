from env.task_registry import TaskRegistry
from eval.cyberpunk.story_eval import load_story_suite

task_registry = TaskRegistry("cyberpunk")

task_registry.load_configs()

evaluation_task_set_navigation = {
    "tasks": ["NavigateTo/task1"],
    "game_save": "eval_find_car",
}

evaluation_task_set_pickup = {
    "tasks": ["PickupItem/kyubi"],
    "game_save": "eval_pick_up_item",
}

evaluation_task_set_find_car = {
    "tasks": ["QuestObjectiveSucceeded/find_car"],
    "game_save": "eval_find_car",
}



evaluation_task_sets_navigation = [evaluation_task_set_navigation]
evaluation_task_sets_pickup = [evaluation_task_set_pickup]
evaluation_task_sets_find_car = [evaluation_task_set_find_car]

_story32_suite = load_story_suite()
evaluation_task_set_story32 = {
    "tasks": [scenario.id for scenario in _story32_suite.scenarios if scenario.enabled],
}
evaluation_task_sets_story32 = [evaluation_task_set_story32]

TASK_SET_MAP = {
    "navigation": evaluation_task_sets_navigation,
    "pickup": evaluation_task_sets_pickup,
    "find_car": evaluation_task_sets_find_car,
    "story32": evaluation_task_sets_story32,
    "fine_level": [{"tasks": [
        task_id for task_id, config in task_registry._task_configs.items()
        if task_id.startswith("FineLevelQuest/") and config.get("enabled", True)
    ]}],
}
