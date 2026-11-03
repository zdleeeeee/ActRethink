"""Cyberpunk 2077 paused evaluation aligned with the Genshin 0817 runner."""

import argparse
import copy
import json
import os
import sys
import traceback
from contextlib import ExitStack
from pathlib import Path

# Prefer the repository containing this script when another evaluation checkout
# is also present on PYTHONPATH.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from env.const_var import EMPTY_ACTION
from env.cyberpunk.cyberpunk_env import CyberpunkEnv, GameProcessExited
from env.cyberpunk.tasks.fine_level_quest import ObjectiveBindingError
from env.task_registry import TaskRegistry
from eval.cyberpunk.evaluation_tasks import TASK_SET_MAP
from eval.cyberpunk.prompt import SYSTEM_PROMPT
from eval.cyberpunk.utils import parse_output, process_frame
from eval.evaluation_results_analysis import process_jsonl_to_statitics_csv
from eval.visualize_evaluation_jsonl import process_jsonl_to_video


TASK_RESULT_PATH = None
EXECUTION_DATA_PATH = None

reasoning = False
no_instruction = False
restore_save = True
EVALUATION_MODEL_NAME = "cyberpunk_reasoning_test0901"
CAPTURE = "wgc"
MONITOR_INDEX = 1
PAUSE_WAITING = True
MAX_STEPS = None
CRASH_RETRIES = 3

system_prompt = ""
BEGIN_MESSAGE = []
messages = []

task_registry = TaskRegistry("cyberpunk")
task_registry.load_configs()


def configure_runtime(args):
    global reasoning
    global no_instruction
    global restore_save
    global EVALUATION_MODEL_NAME
    global CAPTURE
    global MONITOR_INDEX
    global PAUSE_WAITING
    global MAX_STEPS
    global CRASH_RETRIES
    global system_prompt
    global BEGIN_MESSAGE

    reasoning = args.reasoning
    no_instruction = args.no_instruction
    restore_save = args.restore_save
    EVALUATION_MODEL_NAME = args.evaluation_model_name
    CAPTURE = args.capture
    MONITOR_INDEX = args.monitor_index
    PAUSE_WAITING = args.pause_waiting
    MAX_STEPS = args.max_steps
    CRASH_RETRIES = args.crash_retries

    thinking_mode = "Adaptive Thinking" if reasoning else "Instant"
    system_prompt = SYSTEM_PROMPT.replace("<thinking_mode>", thinking_mode)
    BEGIN_MESSAGE = [{"role": "system", "content": system_prompt}]

    init_save_path(
        task_result_path=args.task_result_path,
        execution_data_path=args.execution_data_path,
    )


def init_save_path(task_result_path=None, execution_data_path=None):
    global TASK_RESULT_PATH
    global EXECUTION_DATA_PATH

    TASK_RESULT_PATH = (
        task_result_path or f"task_results/{EVALUATION_MODEL_NAME}.jsonl"
    )
    EXECUTION_DATA_PATH = (
        execution_data_path or f"execution_data/{EVALUATION_MODEL_NAME}.jsonl"
    )

    Path(TASK_RESULT_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(EXECUTION_DATA_PATH).parent.mkdir(parents=True, exist_ok=True)


def log_local_result(path):
    if path:
        print(f"Saved local result: {path}")


def read_last_task(task_result_path):
    path = Path(task_result_path)
    if not path.exists():
        return None
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return None
    return json.loads(lines[-1]).get("task")


def send_processed_image(model_client, save_path=None):
    """Yield model actions while retaining context on the shared model server."""
    if save_path is None:
        save_path = EXECUTION_DATA_PATH
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    action = None
    thought = ""

    with save_path.open("a", encoding="utf-8") as fout:
        while True:
            output = None
            try:
                global messages
                frame, instruction = yield action, thought
                processed_frame = process_frame(frame)


                content = []
                if processed_frame:
                    content.append(
                        {
                            "type": "image_url",
                            "image_url": f"data:image/jpeg;base64,{processed_frame}",
                        }
                    )

                output = model_client.complete(
                    [
                        messages[0],
                        {"role": "user", "content": content},
                    ]
                )
                thought, action = parse_output(output)

                fout.write(
                    json.dumps(
                        {
                            "processed_frame": processed_frame,
                            "instruction": instruction,
                            "raw_output": output,
                            "thought": thought,
                            "action_string": action,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                fout.flush()
            except Exception as exc:
                print("Error:", exc)
                print(
                    "Raw model output:",
                    repr(output) if output is not None else "<not received>",
                )
                print(traceback.format_exc())
                action = [EMPTY_ACTION] * 6


class LoadFailedError(RuntimeError):
    def __init__(self, save_name, result, attempts):
        super().__init__(f"Failed to restore Cyberpunk save {save_name!r}: {result}")
        self.save_name = save_name
        self.attempts = attempts


def _restore_for_task(env, task, task_set_save):
    """Apply the Genshin restore_save switch to Cyberpunk save loading."""
    save_name = task_set_save or getattr(task, "save_name", None)

    # CyberpunkTask.init_task() normally loads task.save_name. The runner owns
    # restoration here so --no-restore-save can reliably disable it and a save
    # is never loaded twice.
    task.save_name = None
    if not restore_save or not save_name:
        return save_name

    result = env.restore(save_name)
    result_code = result[0] if isinstance(result, tuple) else result
    if result_code != 0:
        raise LoadFailedError(save_name, result, env.last_restore_attempts)
    return save_name


def _run_eval(model_client, evaluation_tasks, test_rounds):
    def create_env():
        env = CyberpunkEnv(
            obs_fps=5,
            action_fps=30,
            pause_waiting=PAUSE_WAITING,
            capture=CAPTURE,
            monitor_index=MONITOR_INDEX,
        )
        env.bridge.eval_event_archive_path = EXECUTION_DATA_PATH + ".events.jsonl"
        return env

    cyberpunk = create_env()
    result_file = open(TASK_RESULT_PATH, "a", encoding="utf-8")

    try:
        for round_index in range(test_rounds):
            print(f"Starting evaluation round {round_index + 1}/{test_rounds}")

            last_task = read_last_task(TASK_RESULT_PATH)
            final_task = evaluation_tasks[-1]["tasks"][-1]
            need_recover = bool(last_task and last_task != final_task)

            for task_set in evaluation_tasks:
                tasks = list(task_set["tasks"])
                task_set_save = task_set.get("game_save")

                if need_recover:
                    if last_task in tasks:
                        tasks = tasks[tasks.index(last_task) + 1 :]
                        need_recover = False
                    else:
                        continue

                for task_name in tasks:
                    for crash_attempt in range(CRASH_RETRIES + 1):
                        save_name = None
                        cur_step = 0
                        try:
                            cyberpunk.bridge.archive_before_load()
                            cyberpunk.bridge.eval_task_id = task_name
                            cyberpunk.bridge.eval_phase = "loading"
                            task = task_registry.make(task_name)
                            if MAX_STEPS is not None:
                                task.max_step = MAX_STEPS
                            print(f"[task-loading] {task_name}", flush=True)
                            try:
                                save_name = _restore_for_task(cyberpunk, task, task_set_save)
                            except LoadFailedError as exc:
                                result_file.write(json.dumps({
                                    "task": task_name, "game_save": exc.save_name,
                                    "round": round_index + 1, "status": "load_failed",
                                    "steps": 0, "max_steps": task.max_step, "environment_steps": 0,
                                    "done": False, "truncated": False,
                                    "info": {"failure_reason": "load_failed", "error": str(exc),
                                             "load_attempts": exc.attempts, "load_attempt_count": len(exc.attempts),
                                             "event_archive_path": cyberpunk.bridge.eval_event_archive_path},
                                }, ensure_ascii=False) + "\n")
                                result_file.flush()
                                print(f"[load_failed] {task_name}: {exc}; continuing to next task", flush=True)
                                break
                            instruction = "自由游玩" if no_instruction else task.prompt

                            global messages
                            messages = copy.deepcopy(BEGIN_MESSAGE)
                            messages[0]["content"] = system_prompt.replace(
                                "<instruction>", instruction
                            )

                            try:
                                obs = cyberpunk.qidong(task)
                            except ObjectiveBindingError as exc:
                                result_file.write(json.dumps({
                                    "task": task_name, "game_save": save_name,
                                    "round": round_index + 1, "status": "load_failed",
                                    "steps": 0, "max_steps": task.max_step, "environment_steps": 0,
                                    "done": False, "truncated": False,
                                    "info": {"failure_reason": "objective_snapshot_unavailable", "error": str(exc),
                                             "expected_objective": task.start_objective,
                                             "load_attempts": cyberpunk.last_restore_attempts,
                                             "load_attempt_count": len(cyberpunk.last_restore_attempts),
                                             "event_archive_path": cyberpunk.bridge.eval_event_archive_path},
                                }, ensure_ascii=False) + "\n")
                                result_file.flush()
                                print(f"[objective_snapshot_unavailable] {task_name}: {exc}; continuing to next task", flush=True)
                                break
                            cyberpunk.bridge.eval_phase = "evaluation"
                            done = False
                            truncated = False
                            info = {}
                            model_client.reset()
                            cur_step = 0
                            with ExitStack() as stack:
                                generator = send_processed_image(model_client, save_path=EXECUTION_DATA_PATH)
                                stack.callback(generator.close)
                                next(generator)

                                while not done and not truncated:
                                    cur_step += 1
                                    action, thought = generator.send((obs, instruction))
                                    print(
                                        f"Step: {cur_step}, Instruction: {instruction}, "
                                        f"Thought: {thought}, Action: {action}"
                                    )
                                    obs, _, done, truncated, info = cyberpunk.step(action, thought=thought)
                                    print(f"Step: {cur_step}, Done: {done}, Truncated: {truncated}, Info: {info}")
                                    sys.stdout.flush()

                                    if reasoning and thought and not no_instruction:
                                        messages = copy.deepcopy(BEGIN_MESSAGE)
                                        instruction = thought
                                        messages[0]["content"] = system_prompt.replace("<instruction>", instruction)

                            if task_name.startswith("FineLevelQuest/") and not done:
                                info["failure_reason"] = "death" if info.get("died") else "step_limit" if truncated else "not_reached"
                            info["crash_recoveries"] = crash_attempt
                            info["event_archive_path"] = cyberpunk.bridge.eval_event_archive_path
                            result_file.write(
                                json.dumps(
                                    {
                                        "task": task_name,
                                        "status": "evaluated",
                                        "game_save": save_name,
                                        "round": round_index + 1,
                                        "steps": cur_step,
                                        "max_steps": task.max_step,
                                        "environment_steps": cyberpunk.cur_step,
                                        "done": done,
                                        "truncated": truncated,
                                        "info": info,
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                            result_file.flush()
                            log_local_result(TASK_RESULT_PATH)
                            break
                        except GameProcessExited as exc:
                            # Recreate input monitoring and capture, and discard
                            # the interrupted task/model state before reloading.
                            cyberpunk.close()
                            cyberpunk.bridge.archive_before_load()
                            if not restore_save or not save_name:
                                raise RuntimeError(
                                    "Cannot recover game crash: save restoration is disabled or no task save is configured."
                                ) from exc
                            if crash_attempt == CRASH_RETRIES:
                                result_file.write(json.dumps({
                                    "task": task_name, "game_save": save_name,
                                    "round": round_index + 1, "status": "evaluated",
                                    "steps": cur_step, "max_steps": task.max_step,
                                    "environment_steps": cyberpunk.cur_step,
                                    "done": False, "truncated": True,
                                    "info": {"failure_reason": "game_crashed", "error": str(exc),
                                             "crash_recoveries": crash_attempt,
                                             "event_archive_path": cyberpunk.bridge.eval_event_archive_path},
                                }, ensure_ascii=False) + "\n")
                                result_file.flush()
                                print(f"[crash-recovery] {task_name}: exhausted {CRASH_RETRIES} retries; continuing to next task", flush=True)
                                cyberpunk = create_env()
                                break
                            print(
                                f"[crash-recovery] {task_name}: {exc} "
                                f"Restarting from task save ({crash_attempt + 1}/{CRASH_RETRIES}).",
                                flush=True,
                            )
                            cyberpunk = create_env()

            statistics_path = process_jsonl_to_statitics_csv(TASK_RESULT_PATH)
            log_local_result(statistics_path)
    finally:
        result_file.close()
        try:
            cyberpunk.close()
        finally:
            cyberpunk.bridge.archive_before_load()

    log_local_result(TASK_RESULT_PATH)
    log_local_result(EXECUTION_DATA_PATH)
    statistics_path = process_jsonl_to_statitics_csv(TASK_RESULT_PATH)
    log_local_result(statistics_path)

    if CAPTURE != "none" and Path(EXECUTION_DATA_PATH).is_file() and Path(EXECUTION_DATA_PATH).stat().st_size:
        process_jsonl_to_video(EXECUTION_DATA_PATH, os.path.dirname(EXECUTION_DATA_PATH))
        log_local_result(EXECUTION_DATA_PATH.replace(".jsonl", ".mp4"))


def select_tasks_from(evaluation_tasks, start_task=None):
    if start_task is None:
        return evaluation_tasks
    for index, task_set in enumerate(evaluation_tasks):
        if start_task in task_set["tasks"]:
            selected = copy.deepcopy(evaluation_tasks[index:])
            selected[0]["tasks"] = selected[0]["tasks"][task_set["tasks"].index(start_task):]
            return selected
    raise ValueError(f"Start task not found in selected task set: {start_task}")


from eval.stop_control import stoppable_evaluation


@stoppable_evaluation
def main(evaluation_tasks, test_rounds=1):
    from eval.genshin.model_client import make_model_client

    with make_model_client() as model_client:
        model_client.check_server_config(reasoning=reasoning, log_path=EXECUTION_DATA_PATH)
        _run_eval(model_client, evaluation_tasks, test_rounds)


def parse_args(defaults):
    parser = argparse.ArgumentParser(
        description="Run Cyberpunk paused task evaluation with Genshin-aligned settings."
    )
    parser.add_argument(
        "--test-rounds",
        type=int,
        default=defaults["test_rounds"],
    )
    parser.add_argument(
        "--evaluation-model-name",
        default=defaults["evaluation_model_name"],
    )
    parser.add_argument("--task-result-path", default=defaults["task_result_path"])
    parser.add_argument(
        "--execution-data-path",
        default=defaults["execution_data_path"],
    )
    parser.add_argument(
        "--no-instruction",
        action="store_true",
        default=defaults["no_instruction"],
        help="Force the model instruction to 自由游玩 throughout each task.",
    )
    parser.add_argument(
        "--reasoning",
        action=argparse.BooleanOptionalAction,
        default=defaults["reasoning"],
    )
    parser.add_argument(
        "--restore-save",
        action=argparse.BooleanOptionalAction,
        default=defaults["restore_save"],
    )
    parser.add_argument(
        "--task-set",
        choices=sorted(TASK_SET_MAP),
        default=defaults["task_set"],
    )
    parser.add_argument(
        "--capture",
        choices=["none", "dxcam", "wgc"],
        default=defaults["capture"],
    )
    parser.add_argument(
        "--monitor-index",
        type=int,
        default=defaults["monitor_index"],
        help="WGC monitor number (1-based; default: 1).",
    )
    parser.add_argument(
        "--pause-waiting",
        action=argparse.BooleanOptionalAction,
        default=defaults.get("pause_waiting", True),
    )
    parser.add_argument("--start-task", help="Start at this task ID, including all following tasks.")
    parser.add_argument(
        "--max-steps", type=int, default=None,
        help="Override the environment-step budget for each task (100 is about 20s of actions at 5 FPS). Omit to use task config.",
    )
    parser.add_argument(
        "--crash-retries", type=int, default=3,
        help="Retries of the current task after game crashes, in addition to the initial attempt (default: 3). Exhaustion records failure and skips to the next task; 0 skips immediately.",
    )
    args = parser.parse_args()
    try:
        args.evaluation_tasks = select_tasks_from(TASK_SET_MAP[args.task_set], args.start_task)
    except ValueError as exc:
        parser.error(str(exc))

    if args.crash_retries < 0:
        parser.error("--crash-retries must be >= 0")
    if args.test_rounds < 1:
        parser.error("--test-rounds must be >= 1")
    if args.monitor_index < 1:
        parser.error("--monitor-index must be >= 1")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be >= 1")
    return args


if __name__ == "__main__":
    settings = {
        "test_rounds": 5,
        "evaluation_model_name": "cyberpunk_reasoning_test0905",
        "task_result_path": None,
        "execution_data_path": None,
        "reasoning": False,
        "no_instruction": True,
        "restore_save": True,
        "task_set": "story32",
        "capture": "wgc",
        "monitor_index": 1,
        "pause_waiting": True,
    }
    args = parse_args(settings)
    configure_runtime(args)
    main(args.evaluation_tasks, args.test_rounds)
