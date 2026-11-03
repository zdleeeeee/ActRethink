import argparse
import base64
import traceback
import cv2
import numpy as np
from env.genshin.genshin_env import GenshinEnv, EMPTY_KEYBOARD_ACTION, EMPTY_ACTION

from eval.genshin.evaluation_tasks import *
from eval.evaluation_results_analysis import process_jsonl_to_statitics_csv
from eval.visualize_evaluation_jsonl import process_jsonl_to_video
from eval.utils import string_to_button, reset_grasscutter_config, read_last_task, parse_output
from eval.genshin.prompt import SYSTEM_PROMPT
from eval.genshin.model_client import make_model_client
import json
import copy
from pathlib import Path
import sys
import os

TASK_RESULT_PATH = None
EXECUTION_DATA_PATH = None
MONITOR_INDEX = 1

system_prompt = ""

BEGIN_MESSAGE = []
messages = list()


def configure_runtime(args):
    global MONITOR_INDEX
    global reasoning
    global restore_save
    global EVALUATION_MODEL_NAME
    global TASK_RESULT_PATH
    global EXECUTION_DATA_PATH
    global system_prompt
    global BEGIN_MESSAGE

    reasoning = args.reasoning
    MONITOR_INDEX = args.monitor_index
    restore_save = args.restore_save
    EVALUATION_MODEL_NAME = args.evaluation_model_name

    thinking_mode = "Adaptive Thinking" if reasoning else "Instant"
    system_prompt = SYSTEM_PROMPT.replace("<thinking_mode>", thinking_mode)
    BEGIN_MESSAGE = [{"role": "system", "content": system_prompt}]

    init_save_path(
        task_result_path=args.task_result_path,
        execution_data_path=args.execution_data_path,
    )

    # Keep the existing behavior: Grasscutter is configured for instant mode.
    reset_grasscutter_config(False)

def init_save_path(task_result_path=None, execution_data_path=None):
    global TASK_RESULT_PATH
    global EXECUTION_DATA_PATH

    TASK_RESULT_PATH = task_result_path or "task_results/" + EVALUATION_MODEL_NAME + ".jsonl"
    EXECUTION_DATA_PATH = execution_data_path or "execution_data/" + EVALUATION_MODEL_NAME + ".jsonl"

    Path(TASK_RESULT_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(EXECUTION_DATA_PATH).parent.mkdir(parents=True, exist_ok=True)

def log_local_result(path):
    if path:
        print(f"Saved local result: {path}")

def resize_image(img, target_resolution):
    # For your sanity, do not resize with any function than INTER_LINEAR
    img = cv2.resize(img, target_resolution, interpolation=cv2.INTER_LINEAR)
    return img

def process_frame(frame):
    frame = cv2.cvtColor(frame, code=cv2.COLOR_BGR2RGB)
    frame = np.asarray(np.clip(frame, 0, 255), dtype=np.uint8)
    frame = resize_image(frame, (1280, 720))
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    _, encoded_frame = cv2.imencode('.jpg', frame_bgr)
    base64_str = base64.b64encode(encoded_frame).decode('utf-8')
    # base64_str = f"data:image/jpeg;base64,{base64_str}"
    # frame = encoded_frame.tobytes()
    return base64_str

def send_processed_image(model_client, host='localhost', port=1234, max_retries=3, save_path=None):
    # 保存到jsonl文件，每个样本一行
    if save_path is None:
        save_path = EXECUTION_DATA_PATH
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    action = None
    thought = ""

    with open(save_path, 'a', encoding='utf-8') as fout:
        while True:
            output = None
            try:
                global messages
                frame, instruction = yield action, thought
                processed_frame = process_frame(frame)   # 这里得到图片字符串或者PIL/numpy


                output = model_client.complete([
                    messages[0],
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": f"data:image/jpeg;base64,{processed_frame}"}
                        ]
                    }
                ])

                thought, action = parse_output(output)

                obj = {
                    "processed_frame": processed_frame,
                    "instruction": instruction,
                    "raw_output": output,
                    "thought": thought,
                    "action_string": action,
                }
                fout.write(json.dumps(obj, ensure_ascii=False) + '\n')
                fout.flush() # 重要！实时写入

            except Exception as e:
                print("Error:", e)
                print("Raw model output:", repr(output) if output is not None else "<not received>")
                print(traceback.format_exc())
                action = [EMPTY_ACTION] * 6
                continue

def _run_eval(model_client, evaluation_tasks, test_rounds):
    yuanshen = GenshinEnv(
        obs_fps=5,
        action_fps=30,
        pause_waiting=True,
        capture="wgc",
        monitor_index=MONITOR_INDEX,
    )
    f = open(TASK_RESULT_PATH, "a", encoding="utf-8")
    from eval.stop_control import register_cleanup
    register_cleanup(f.close)

    for r in range(test_rounds):
        print("starting a round of evaluation")

        last_task = read_last_task(TASK_RESULT_PATH)
        need_recover = last_task and last_task != evaluation_tasks[-1]["tasks"][-1]

        for task_set in evaluation_tasks:
            tasks = task_set["tasks"]
            game_save = task_set["game_save"]
            account = task_set["account"] if task_set.get("account") else "test0423"
            password = task_set["password"] if task_set.get("password") else "test0423"

            if need_recover:
                if last_task in tasks:
                    tasks = tasks[tasks.index(last_task)+1:]
                    need_recover = False
                else:
                    continue


            if restore_save:
                yuanshen.restore(game_save, account=account, password=password)

            for task_name in tasks:
                task = task_registry.make(task_name)
                instruction = task.prompt
                global messages
                messages = copy.deepcopy(BEGIN_MESSAGE)
                messages[0]["content"] = system_prompt.replace("<instruction>", instruction)

                obs = yuanshen.qidong(task)
                done = truncated = False
                model_client.reset()
                generator = send_processed_image(model_client, save_path=EXECUTION_DATA_PATH)
                # generator = send_processed_image_no_action()
                action = next(generator)


                cur_step = 0
                while not done and not truncated:
                    cur_step += 1
                    action, thought = generator.send((obs, instruction))
                    print(f"Step: {cur_step}, Instruction: {instruction}, Thought: {thought}, Action: {action}")
                    obs, r, done, truncated, info = yuanshen.step(action, thought = thought)
                    print(f"Step: {cur_step}, Done: {done}, Truncated: {truncated}, Info: {info}")
                    sys.stdout.flush()

                    if reasoning and thought:
                        messages = copy.deepcopy(BEGIN_MESSAGE)
                        instruction = thought
                        messages[0]["content"] = system_prompt.replace("<instruction>", instruction)

                json_line = {
                    "task": task_name,
                    "steps": cur_step,
                    "done": done,
                    "info": info
                }
                f.write(json.dumps(json_line, ensure_ascii=False) + "\n")
                f.flush()
                log_local_result(TASK_RESULT_PATH)

            save_path = process_jsonl_to_statitics_csv(TASK_RESULT_PATH)
            log_local_result(save_path)
    f.close()
    yuanshen.close()

    log_local_result(TASK_RESULT_PATH)
    log_local_result(EXECUTION_DATA_PATH)
    save_path = process_jsonl_to_statitics_csv(TASK_RESULT_PATH)
    log_local_result(save_path)

    process_jsonl_to_video(EXECUTION_DATA_PATH, os.path.dirname(EXECUTION_DATA_PATH))

    video_path = EXECUTION_DATA_PATH.replace('.jsonl', '.mp4')
    log_local_result(video_path)


from eval.stop_control import stoppable_evaluation


@stoppable_evaluation
def main(evaluation_tasks, test_rounds=1):

    with make_model_client() as model_client:
        model_client.check_server_config(reasoning=reasoning, log_path=EXECUTION_DATA_PATH)
        _run_eval(model_client, evaluation_tasks, test_rounds)


def parse_args(defaults):
    parser = argparse.ArgumentParser(
        description="Run Genshin paused main-story task evaluation."
    )
    parser.add_argument(
        "--test-rounds",
        type=int,
        default=defaults["test_rounds"],
        help="Number of evaluation rounds.",
    )
    parser.add_argument(
        "--evaluation-model-name",
        default=defaults["evaluation_model_name"],
        help="Name used for default output filenames.",
    )
    parser.add_argument(
        "--task-result-path",
        default=defaults["task_result_path"],
        help="Task result JSONL path; derived from the model name when omitted.",
    )
    parser.add_argument(
        "--execution-data-path",
        default=defaults["execution_data_path"],
        help="Execution data JSONL path; derived from the model name when omitted.",
    )
    parser.add_argument(
        "--reasoning",
        action=argparse.BooleanOptionalAction,
        default=defaults["reasoning"],
        help="Enable adaptive-thinking prompt behavior.",
    )
    parser.add_argument(
        "--restore-save",
        action=argparse.BooleanOptionalAction,
        default=defaults["restore_save"],
        help="Restore the configured game save before each task set.",
    )
    parser.add_argument(
        "--monitor-index",
        type=int,
        default=defaults.get("monitor_index", 1),
        help="WGC monitor number (1-based; default: 1).",
    )
    args = parser.parse_args()

    if args.test_rounds < 1:
        parser.error("--test-rounds must be >= 1")
    if args.monitor_index < 1:
        parser.error("--monitor-index must be >= 1")

    return args

if __name__ == "__main__":
    # main story evaluation
    # settings = {
    #     "test_rounds": 5,
    #     "evaluation_model_name": "reasoning_test0901",
    #     "task_result_path": None,
    #     "execution_data_path": None,
    #     "reasoning": True,
    #     "restore_save": True,
    #     "monitor_index": 1,
    # }
    # args = parse_args(settings)

    # evaluation_task_sets = evaluation_task_set_navigation

    # instruct evaluation
    settings = {
        "test_rounds": 5,
        "evaluation_model_name": "instruct_test0901",
        "task_result_path": None,
        "execution_data_path": None,
        "reasoning": False,
        "restore_save": True,
        "monitor_index": 1,
    }
    args = parse_args(settings)
    # evaluation_task_sets = [evaluation_task_set_lv20, evaluation_task_set_lv40]
    evaluation_task_sets = evaluation_task_set_filtered
    


    # evaluation_task_sets = boss_combat_task
    # evaluation_task_sets = bc_tasks

    # evaluation_task_sets = [{
    #     "tasks": [f"NavigationQuest/task14"],
    #     "game_save": f"test0603_task14",
    #     "account": "test0603",
    #     "password": "test0603",
    # }]
    # evaluation_task_sets = [{
    #     "tasks": [f"NavigationQuest/task15"],
    #     "game_save": f"test0423_lv20",
    #     "account": "test0423",
    #     "password": "test0423",
    # }]

    configure_runtime(args)
    main(evaluation_task_sets, args.test_rounds)
