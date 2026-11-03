import argparse
import json
import math
import os
import time

from env.cyberpunk.cyberpunk_env import CyberpunkEnv, EMPTY_ACTION
from env.task_registry import TaskRegistry
from eval.cyberpunk.evaluation_tasks import TASK_SET_MAP

task_registry = TaskRegistry("cyberpunk")

FORWARD_ACTION = ((0, 0, 0), ["w"])
SMOKE_RESULT_PATH = "task_results/smoke_tests.jsonl"


def _write_jsonl(path, obj):
    if path:
        result_dir = os.path.dirname(path)
        if result_dir:
            os.makedirs(result_dir, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _write_result(result, result_path):
    _write_jsonl(result_path, result)


def _make_task(task_name, game_save=None):
    task = task_registry.make(task_name)
    if game_save is not None:
        task.save_name = game_save
    return task


def _add_smoke_metadata(result, game_save=None, task_set=None):
    result["game_save"] = game_save
    if task_set:
        result["task_set"] = task_set
    return result


def inspect_task(task_name, game_save=None, task_set=None):
    task = _make_task(task_name, game_save=game_save)
    env = CyberpunkEnv(capture="none", enable_input=False, pause_waiting=False)
    try:
        try:
            env.reset(task)
            state = env.bridge.read_state()
            done, info = task.auto_finish([], state=state)
            error = None
        except RuntimeError as exc:
            state = env.bridge.read_state()
            done = False
            info = {}
            error = str(exc)
    finally:
        env.close()

    return _add_smoke_metadata({
        "task": task_name,
        "mode": "inspect",
        "done_now": done,
        "state": state,
        "info": info,
        "error": error,
        "prompt": task.prompt,
        "timestamp": time.time(),
    }, game_save=game_save, task_set=task_set)


def run_noop_task(task_name, result_path=None, game_save=None, task_set=None):
    task = _make_task(task_name, game_save=game_save)
    env = CyberpunkEnv(capture="none", enable_input=False, pause_waiting=False)
    try:
        try:
            env.reset(task)
            _, _, done, truncated, info = env.step()
            error = None
        except RuntimeError as exc:
            done = False
            truncated = False
            info = {}
            error = str(exc)
    finally:
        env.close()

    result = _add_smoke_metadata({
        "task": task_name,
        "mode": "noop",
        "done": done,
        "truncated": truncated,
        "info": info,
        "error": error,
        "timestamp": time.time(),
    }, game_save=game_save, task_set=task_set)
    _write_result(result, result_path)
    return result


def run_forward_task(
    task_name,
    result_path=None,
    action_repeat=6,
    no_pause_waiting=False,
    game_save=None,
    task_set=None,
):
    task = _make_task(task_name, game_save=game_save)
    try:
        env = CyberpunkEnv(
            capture="none",
            enable_input=True,
            pause_waiting=not no_pause_waiting,
        )
    except RuntimeError as exc:
        result = run_bridge_forward_task(
            task_name,
            result_path=None,
            fallback_from="forward",
            game_save=game_save,
            task_set=task_set,
        )
        result["input_error"] = str(exc)
        _write_result(result, result_path)
        return result

    done = False
    truncated = False
    info = {}
    steps = 0
    error = None
    try:
        try:
            env.reset(task)
            while not done and not truncated and steps < task.max_step:
                _, _, done, truncated, info = env.step([FORWARD_ACTION] * action_repeat)
                steps += 1
        except RuntimeError as exc:
            error = str(exc)
    finally:
        env.close()

    result = _add_smoke_metadata({
        "task": task_name,
        "mode": "forward",
        "done": done,
        "truncated": truncated,
        "steps": steps,
        "info": info,
        "error": error,
        "timestamp": time.time(),
    }, game_save=game_save, task_set=task_set)
    _write_result(result, result_path)
    return result


def run_bridge_forward_task(
    task_name,
    result_path=None,
    nudge_distance=1.0,
    nudge_wait=0.2,
    fallback_from=None,
    game_save=None,
    task_set=None,
):
    task = _make_task(task_name, game_save=game_save)
    env = CyberpunkEnv(capture="none", enable_input=False, pause_waiting=False)
    done = False
    truncated = False
    info = {}
    steps = 0
    command_responses = []
    try:
        try:
            env.reset(task)
            error = None
            while not done and not truncated and steps < task.max_step:
                state = env.bridge.read_state()
                if not state:
                    info = {"reason": "missing_state"}
                    break
                if task.target_pos is None:
                    info = {"reason": "missing_target_pos"}
                    break

                next_pos = _step_toward_target(
                    (state["x"], state["y"], state["z"]),
                    task.target_pos,
                    nudge_distance,
                )
                response = env.bridge.teleport(*next_pos)
                command_responses.append(response)
                if response and response.startswith("ERROR"):
                    info = {"reason": response}
                    break
                time.sleep(nudge_wait)

                state = env.bridge.read_state()
                events, env.event_offset = env.bridge.read_events_since(env.event_offset)
                done, info = task.auto_finish(events, state=state)
                steps += 1
                truncated = steps >= task.max_step
        except RuntimeError as exc:
            error = str(exc)
    finally:
        env.close()

    result = _add_smoke_metadata({
        "task": task_name,
        "mode": "bridge-forward",
        "fallback_from": fallback_from,
        "done": done,
        "truncated": truncated,
        "steps": steps,
        "last_command_response": command_responses[-1] if command_responses else None,
        "info": info,
        "error": error,
        "timestamp": time.time(),
    }, game_save=game_save, task_set=task_set)
    _write_result(result, result_path)
    return result


def run_inject_event_task(task_name, result_path=None, game_save=None, task_set=None):
    task = _make_task(task_name, game_save=game_save)
    env = CyberpunkEnv(capture="none", enable_input=False, pause_waiting=False)
    try:
        try:
            env.reset(task)
            event = _mock_success_event_for_task(task)
            with open(env.bridge.events_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
            _, _, done, truncated, info = env.step([EMPTY_ACTION])
            error = None
        except RuntimeError as exc:
            done = False
            truncated = False
            info = {}
            error = str(exc)
    finally:
        env.close()

    result = _add_smoke_metadata({
        "task": task_name,
        "mode": "inject-event",
        "done": done,
        "truncated": truncated,
        "info": info,
        "error": error,
        "timestamp": time.time(),
    }, game_save=game_save, task_set=task_set)
    _write_result(result, result_path)
    return result


def run_wait_event_task(
    task_name,
    result_path=None,
    timeout=None,
    poll_interval=0.5,
    game_save=None,
    task_set=None,
):
    task = _make_task(task_name, game_save=game_save)
    env = None
    done = False
    truncated = False
    info = {}
    error = None
    steps = 0
    observed_event_count = 0
    last_events = []
    started_at = time.time()
    timeout = timeout if timeout is not None else max(task.max_step * poll_interval, 60.0)

    try:
        env = CyberpunkEnv(capture="none", enable_input=False, pause_waiting=False)
        env.reset(task)
        deadline = time.time() + timeout

        while not done and not truncated:
            state = env.bridge.read_state()
            events, env.event_offset = env.bridge.read_events_since(env.event_offset)
            if events:
                observed_event_count += len(events)
                last_events.extend(events)
                last_events = last_events[-10:]

            done, info = task.auto_finish(events, state=state)
            steps += 1

            if info.get("died"):
                truncated = True
                break
            if done:
                break
            if steps >= task.max_step:
                truncated = True
                info = dict(info or {})
                info["reason"] = "max_step"
                break
            if time.time() >= deadline:
                truncated = True
                info = dict(info or {})
                info["reason"] = "timeout"
                break

            time.sleep(poll_interval)
    except RuntimeError as exc:
        error = str(exc)
    finally:
        if env is not None:
            env.close()

    result = _add_smoke_metadata({
        "task": task_name,
        "mode": "wait-event",
        "done": done,
        "truncated": truncated,
        "steps": steps,
        "observed_event_count": observed_event_count,
        "last_events": last_events,
        "info": info,
        "error": error,
        "elapsed_seconds": time.time() - started_at,
        "timestamp": time.time(),
    }, game_save=game_save, task_set=task_set)
    _write_result(result, result_path)
    return result


def _step_toward_target(current_pos, target_pos, max_distance):
    dx = target_pos[0] - current_pos[0]
    dy = target_pos[1] - current_pos[1]
    horizontal_distance = math.sqrt(dx ** 2 + dy ** 2)
    if horizontal_distance <= max_distance:
        return (target_pos[0], target_pos[1], target_pos[2])

    scale = max_distance / horizontal_distance
    return (
        current_pos[0] + dx * scale,
        current_pos[1] + dy * scale,
        current_pos[2] + (target_pos[2] - current_pos[2]) * scale,
    )


def _mock_success_event_for_task(task):
    if task.task_name and task.task_name.startswith("PickupItem/"):
        return {
            "event": "add",
            "id": getattr(task, "target_item_id", None) or "Items.money",
            "qty": getattr(task, "target_quantity", None) or 1,
            "game_time": 0,
        }

    objective_hash = getattr(task, "target_objective_hash", None)
    if task.task_name and task.task_name.startswith("QuestObjectiveSucceeded/"):
        title = getattr(task, "target_title", None) or "mock objective"
        return {
            "event": "objective_state_changed",
            "hash": objective_hash or 0,
            "title": title,
            "class": "gameJournalQuestObjective",
            "state": 3,
            "from": 2,
            "to": 3,
            "objective_hash": objective_hash or 0,
            "objective_title": title,
            "objective_class": "gameJournalQuestObjective",
            "objective_state": 3,
            "quest_hash": getattr(task, "target_quest_hash", None),
            "game_time": 0,
        }

    quest_hash = getattr(task, "target_quest_hash", None)
    title = getattr(task, "target_title", None) or "mock quest"
    return {
        "event": "quest_succeeded",
        "hash": quest_hash or 0,
        "title": title,
        "type": 0,
        "from": 2,
        "to": 3,
        "game_time": 0,
    }


def main():
    parser = argparse.ArgumentParser(description="Cyberpunk bridge and task smoke tests")
    parser.add_argument(
        "--task-set",
        choices=sorted(TASK_SET_MAP.keys()),
        default="navigation",
        help="Run task(s) from eval.cyberpunk.evaluation_tasks with their game_save values.",
    )
    parser.add_argument(
        "--mode",
        choices=[
            "forward",
            "bridge-forward",
            "inject-event",
            "wait-event",
            "noop",
            "inspect",
        ],
        default="inspect",
    )
    parser.add_argument("--action-repeat", type=int, default=6)
    parser.add_argument("--nudge-distance", type=float, default=1.0)
    parser.add_argument("--event-wait-timeout", type=float, default=None)
    parser.add_argument("--event-poll-interval", type=float, default=0.5)
    parser.add_argument("--no-pause-waiting", action="store_true")
    parser.add_argument("--result-path", nargs="?", const="", default=None)
    args = parser.parse_args()

    result_path = SMOKE_RESULT_PATH if args.result_path is None else args.result_path
    task_specs = _task_specs_from_args(args)
    results = [
        _run_smoke_mode(args, spec, result_path)
        for spec in task_specs
    ]

    print(json.dumps({
        "task_set": args.task_set,
        "mode": args.mode,
        "result_count": len(results),
        "results": results,
    }, ensure_ascii=False, indent=2))


def _task_specs_from_args(args):
    specs = []
    for task_set in TASK_SET_MAP[args.task_set]:
        game_save = task_set.get("game_save")
        for task_name in task_set.get("tasks", []):
            specs.append({
                "task": task_name,
                "game_save": game_save,
                "task_set": args.task_set,
            })
    return specs


def _run_smoke_mode(args, spec, result_path):
    task_name = spec["task"]
    game_save = spec["game_save"]
    task_set = spec["task_set"]
    if args.mode == "inspect":
        result = inspect_task(task_name, game_save=game_save, task_set=task_set)
    elif args.mode == "noop":
        result = run_noop_task(
            task_name,
            result_path,
            game_save=game_save,
            task_set=task_set,
        )
    elif args.mode == "bridge-forward":
        result = run_bridge_forward_task(
            task_name,
            result_path,
            nudge_distance=args.nudge_distance,
            game_save=game_save,
            task_set=task_set,
        )
    elif args.mode == "inject-event":
        result = run_inject_event_task(
            task_name,
            result_path,
            game_save=game_save,
            task_set=task_set,
        )
    elif args.mode == "wait-event":
        result = run_wait_event_task(
            task_name,
            result_path,
            timeout=args.event_wait_timeout,
            poll_interval=args.event_poll_interval,
            game_save=game_save,
            task_set=task_set,
        )
    else:
        result = run_forward_task(
            task_name,
            result_path,
            action_repeat=args.action_repeat,
            no_pause_waiting=args.no_pause_waiting,
            game_save=game_save,
            task_set=task_set,
        )
    return result


if __name__ == "__main__":
    main()
