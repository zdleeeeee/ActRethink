import base64
import traceback
import cv2
import numpy as np
from env.genshin.genshin_env import GenshinEnv, EMPTY_KEYBOARD_ACTION, EMPTY_ACTION

from eval.genshin.evaluation_tasks import *
from eval.evaluation_results_analysis import process_jsonl_to_statitics_csv
from eval.visualize_evaluation_jsonl import process_jsonl_to_video
from eval.utils import reset_grasscutter_config, parse_output
from eval.genshin.prompt import SYSTEM_PROMPT
import json
import requests
import json
import copy
from pathlib import Path
import sys
import os

IP = "fdbd:dc03:c:15::17"
PORT = "9773"
API_URL = os.getenv("OPENAI_API_URL", f'http://[{IP}]:{PORT}/v1/chat/completions')
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "Genshin_model")

reasoning = False
restore_save = False

CONVERSATION_TURNS = 15  # set 1 for no history
EVALUATION_MODEL_NAME = "test0429"
TASK_RESULT_PATH = None
EXECUTION_DATA_PATH = None

if reasoning:
    system_prompt = SYSTEM_PROMPT.replace("<thinking_mode>", "Adaptive Thinking")
else:
    system_prompt = SYSTEM_PROMPT.replace("<thinking_mode>", "Instant")

# reset_grasscutter_config(reasoning)
reset_grasscutter_config(False)

PAYLOAD = {
    "model": OPENAI_MODEL,
    "messages": [],
    "max_tokens": 2048,
    "temperature": 1.0,
    "top_p": 1.0,
    "stream": False
}

BEGIN_MESSAGE = [
    {
        "role": "system",
        "content": system_prompt
    },
]
messages = list()

def init_save_path():
    global TASK_RESULT_PATH
    global EXECUTION_DATA_PATH
    
    TASK_RESULT_PATH = "task_results/" + EVALUATION_MODEL_NAME + ".jsonl"
    EXECUTION_DATA_PATH = "execution_data/" + EVALUATION_MODEL_NAME + ".jsonl"

    dir_path = os.path.dirname(TASK_RESULT_PATH)
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
    dir_path = os.path.dirname(EXECUTION_DATA_PATH)
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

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

def send_processed_image(host='localhost', port=1234, max_retries=3, save_path=EXECUTION_DATA_PATH):
    # 保存到jsonl文件，每个样本一行
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    action = None
    thought = ""

    with open(save_path, 'a', encoding='utf-8') as fout:
        while True:
            try:
                global messages
                frame, instruction = yield action, thought
                processed_frame = process_frame(frame)   # 这里得到图片字符串或者PIL/numpy

                if len(messages) > CONVERSATION_TURNS * 2 + 1:
                    messages.pop(1)
                    messages.pop(1)

                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": f"data:image/jpeg;base64,{processed_frame}"}
                        ]
                    }
                )
                
                # 请求头
                headers = {
                    "Content-Type": "application/json"
                }

                PAYLOAD["messages"] = messages
                from eval.stop_control import current_stop
                stop = current_stop()
                post = requests.post if stop is None else lambda *a, **kw: stop.call(requests.post, *a, **kw)
                response = post(API_URL, headers=headers, data=json.dumps(PAYLOAD))
                # response.raise_for_status()

                output = response.json()["choices"][0]["message"]["content"]
                messages.append(
                    {
                        "role": "assistant",
                        "content": output
                    }
                )

                thought, action = parse_output(output)

                obj = {
                    "processed_frame": processed_frame,
                    "instruction": instruction,
                    "thought": thought,
                    "action_string": action,
                }
                fout.write(json.dumps(obj, ensure_ascii=False) + '\n')
                fout.flush() # 重要！实时写入

            except Exception as e:
                print("Error:", e)
                print(traceback.format_exc())
                action = [EMPTY_ACTION] * 6
                continue


from eval.stop_control import stoppable_evaluation


@stoppable_evaluation
def main(evaluation_tasks):
    yuanshen = GenshinEnv(obs_fps=5, action_fps=30, pause_waiting=True)
    f = open(TASK_RESULT_PATH, "a", encoding="utf-8")
    from eval.stop_control import register_cleanup
    register_cleanup(f.close)

    print("starting one evaluation run")

    task_set = evaluation_tasks[0]
    game_save = task_set["game_save"]
    account = task_set["account"] if task_set.get("account") else "test0423"
    password = task_set["password"] if task_set.get("password") else "test0423"

    if restore_save:
        yuanshen.restore(game_save, account=account, password=password)

    task = ""
    task_name = "free_task"
    instruction = "自由游玩"
    global messages
    messages = copy.deepcopy(BEGIN_MESSAGE)
    messages[0]["content"] = system_prompt.replace("<instruction>", instruction)

    obs = yuanshen.qidong(task)
    yuanshen.max_step = 999999999999
    done = truncated = False
    generator = send_processed_image(save_path=EXECUTION_DATA_PATH)
    action = next(generator)

    cur_step = 0
    while not done and not truncated:
        cur_step += 1
        action, thought = generator.send((obs, instruction))
        print(f"Step: {cur_step}, Instruction: {instruction}, Thought: {thought}, Action: {action}")
        obs, r, done, truncated, info = yuanshen.step(action, thought=thought)
        print(f"Step: {cur_step}, Done: {done}, Truncated: {truncated}, Info: {info}")
        sys.stdout.flush()

        if reasoning and thought:
            messages = copy.deepcopy(BEGIN_MESSAGE)
            instruction = thought
            messages[0]["content"] = system_prompt.replace("<cur_thought>", instruction)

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

if __name__ == "__main__":
    # evaluation_task_sets = evaluation_task_set_navigation
    evaluation_task_sets = [evaluation_task_set_lv20, evaluation_task_set_lv40]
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

    init_save_path()

    main(evaluation_task_sets)
