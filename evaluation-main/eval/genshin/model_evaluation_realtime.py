import base64
import traceback
import time
import cv2
import numpy as np
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from env.genshin.genshin_env import GenshinEnv, NUM_CHUNK, EMPTY_MOUSE_ACTION, EMPTY_ACTION, EMPTY_KEYBOARD_ACTION

from eval.genshin.evaluation_tasks import *
from eval.evaluation_results_analysis import process_jsonl_to_statitics_csv
from eval.visualize_evaluation_jsonl import process_jsonl_to_video
from eval.utils import reset_grasscutter_config, string_to_button, parse_keyboard, parse_mouse
from eval.genshin.prompt import IF_SYSTEM_PROMPT, REASONING_SYSTEM_PROMPT
import json
import requests
import copy
from pathlib import Path
import sys
import os
import queue
import threading

reasoning = False
restore_save = False
streaming_output = False
sliding_window = False # When the dialogue length reaches the number of rounds, clear context if False, use sliding window if True


CONVERSATION_TURNS = 10  # set 1 for no history
# EVALUATION_MODEL_NAME = "without general data reasoning test"
EVALUATION_MODEL_NAME = "test0429"
TASK_RESULT_PATH = None
EXECUTION_DATA_PATH = None
FORCE_THINKING = False
MAX_THOUGHT_DURATION = 50


API_URLS = []
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "0")
OPENAI_THINKING_MODEL = os.getenv("OPENAI_THINKING_MODEL", "1")
OPENAI_API_URL = os.getenv("OPENAI_API_URL")

IP = "fdbd:dc01:28:45::17"
PORT = "10607"
API_URLS.append(OPENAI_API_URL or f"http://[{IP}]:{PORT}/v1/chat/completions")


cur_request_instance = 0
current_conversation_turn = 0
thought_duration = 0

if reasoning:
    system_prompt = REASONING_SYSTEM_PROMPT
else:
    system_prompt = IF_SYSTEM_PROMPT
    FORCE_THINKING = False

reset_grasscutter_config(reasoning)
# reset_grasscutter_config(True)

streaming_message = [
    {
        "role": "system",
        "content": system_prompt
    },
]

action_queue = queue.Queue()
thought_queue = queue.Queue()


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

def make_image_message(processed_frame):
    return {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": f"data:image/jpeg;base64,{processed_frame}"}
        ]
    }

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
    # data_url = f"data:image/jpeg;base64,{base64_str}"
    # frame = encoded_frame.tobytes()
    return base64_str

def create_session():
    """创建带连接池和重试策略的session"""
    session = requests.Session()
    
    # 配置重试策略
    retry_strategy = Retry(
        total=3,
        backoff_factor=0.1,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    
    # 配置HTTP适配器，启用连接池和keep-alive
    adapter = HTTPAdapter(
        max_retries=retry_strategy,
        pool_connections=10,  # 连接池大小
        pool_maxsize=20,      # 最大连接数
        pool_block=False
    )
    
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    
    # 设置keep-alive
    session.headers.update({
        'Connection': 'keep-alive',
        'Content-Type': 'application/json'
    })
    
    return session

def change_curr_goal_4_reasoning_task(thought):
    global streaming_message, reasoning, current_conversation_turn, thought_duration, FORCE_THINKING

    if reasoning and thought:
        thought_queue.put(thought)
        streaming_message[0]["content"] = system_prompt.replace("<cur_thought>", thought)
        current_conversation_turn = 0

    if FORCE_THINKING:
        thought_duration = 0


def send_processed_image_streaming(frame, instruction, save_path=EXECUTION_DATA_PATH, cur_step = 0, session=None, request_instance_index=0, conversation_turn_index=0):
    # 保存到jsonl文件，每个样本一行
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    response = None
    thought = None
    global streaming_output

    try:
        global streaming_message, thought_duration, FORCE_THINKING, MAX_THOUGHT_DURATION
        processed_frame = process_frame(frame)   # 这里得到图片字符串或者PIL/numpy
        need_think = FORCE_THINKING and thought_duration >= MAX_THOUGHT_DURATION

        if conversation_turn_index == 0:
            tmp_messages = copy.deepcopy(streaming_message)
            tmp_messages.append(make_image_message(processed_frame))
        else:
            tmp_messages = [make_image_message(processed_frame)]

        tmp_message = {
            "model": OPENAI_THINKING_MODEL if need_think else OPENAI_MODEL,
            "messages": tmp_messages,
            "max_tokens": 1000,
            "temperature": 1,
            "top_p": 1,
            "stream": streaming_output,
        }
        
        post_url = API_URLS[request_instance_index]
        
        if session:
            response = session.post(
                post_url,
                json=tmp_message,
                stream=streaming_output,  # 关键：启用流式接收
                timeout=(3,3)
            )
        else:
            response = requests.post(
                post_url,
                json=tmp_message,
                stream=streaming_output,  # 关键：启用流式接收
                timeout=(3,3)
            )
        response.raise_for_status()
            
        chunk_num = 0
        raw_response = ""
        thought = ""
        action_string = ""
        mouse_action = EMPTY_MOUSE_ACTION
        if streaming_output:
        # 逐个处理流式响应
            for line in response.iter_lines(decode_unicode=True):
                if line.strip() and line.startswith("data: "):
                    data_str = line[6:]  # 去掉 "data: " 前缀
                    
                    if data_str == "[DONE]":
                        break
                    
                    try:
                        chunk_data = json.loads(data_str)
                        
                        # 提取内容
                        if 'choices' in chunk_data and len(chunk_data['choices']) > 0:
                            delta = chunk_data['choices'][0].get('delta', {})
                            content = delta.get('content', '')
                            # print(cur_step, chunk_num, ":" ,content)
                            if not content or content == '\n':
                                continue
                            if chunk_num == 0:
                                if content.startswith("<|action_start|>"):
                                    mouse_string = content
                                else:
                                    thought, mouse_string = content.split("<|action_start|>")
                                    thought = thought.replace("<|thought_start|>", "").replace("<|thought_end|>", "")
                                    change_curr_goal_4_reasoning_task(thought)
                                
                                action_string = mouse_string
                                mouse_action = parse_mouse(mouse_string)

                            elif chunk_num <= 6:
                                temp_action = parse_keyboard(content)
                                action_queue.put((mouse_action, temp_action))
                                action_string += content
                            
                            raw_response += content
                            chunk_num += 1

                    except json.JSONDecodeError:
                        print(f"⚠️  无法解析JSON: {data_str[:100]}...")
            while chunk_num <= NUM_CHUNK:
                action_queue.put((mouse_action, []))
        else:
            raw_response = response.json()["choices"][0]["message"]["content"]
            thought, action_string = raw_response.split('<|action_start|>')
            thought = thought.replace('<|im_start|>', '').replace('<|thought_start|>', '').replace('<|thought_end|>', '').strip()
            change_curr_goal_4_reasoning_task(thought)
            action_string = "<|action_start|>" + action_string
            actions = string_to_button(action_string)
            for action in actions:
                action_queue.put(action)

        print("raw response:", raw_response)

        obj = {
            "timestamp": time.time(),
            "processed_frame": processed_frame,
            "instruction": instruction,
            "thought": thought if thought else instruction,
            "action_string": action_string,
        }
        with open(save_path, 'a', encoding='utf-8') as fout:
            fout.write(json.dumps(obj, ensure_ascii=False) + '\n')
            fout.flush() # 重要！实时写入

    except Exception as e:
        print(cur_step, "Error:", e)
        print(traceback.format_exc())
        with open("debug.json", "w", encoding="utf-8") as f:
            json.dump(streaming_message, f, indent=4, ensure_ascii=False)
        for _ in range(6):
            action_queue.put((EMPTY_MOUSE_ACTION, []))

from eval.stop_control import stoppable_evaluation


@stoppable_evaluation
def main(evaluation_tasks, test_rounds=1):
    yuanshen = GenshinEnv(obs_fps=5, action_fps=30, pause_waiting=False)
    f = open(TASK_RESULT_PATH, "a", encoding="utf-8")
    from eval.stop_control import register_cleanup
    register_cleanup(f.close)
    sessions = [create_session() for _ in range(len(API_URLS))]


    for r in range(test_rounds):
        print("starting a round of evaluation")
        for task_set in evaluation_tasks:
            tasks = task_set["tasks"]
            game_save = task_set["game_save"]
            account = task_set["account"] if task_set.get("account") else "test0423"
            password = task_set["password"] if task_set.get("password") else "test0423"
            
            if restore_save:
                yuanshen.restore(game_save, account=account, password=password)  

            for task_name in tasks:
                task = task_registry.make(task_name)
                # instruction = "通关秘境。" #task.prompt
                instruction = task.prompt
                global streaming_message, thought_duration
                if reasoning:
                    streaming_message[0]["content"] = system_prompt.replace("<cur_thought>", instruction)
                else:
                    streaming_message[0]["content"] = system_prompt.replace("<instruction>", instruction)
                
                
                obs = yuanshen.qidong(task)
                done = truncated = False
                while not action_queue.empty():
                    action_queue.get()
                for _ in range(NUM_CHUNK):
                    action_queue.put(EMPTY_ACTION)

                if FORCE_THINKING:
                    thought_duration = 0
                
                cur_step = 0
                global cur_request_instance, current_conversation_turn
                while not done and not truncated:
                    thought = ""
                    cur_step += 1

                    while action_queue.empty():
                        yuanshen.step(EMPTY_ACTION, thought = thought, one_step = True, immediate = True, protect_keys = ['ALT', 'E', 'LMB'])
                    
                    print("action_queue:", action_queue.qsize())

                    t = threading.Thread(target=send_processed_image_streaming, args=(obs, instruction, EXECUTION_DATA_PATH, cur_step, sessions[cur_request_instance], cur_request_instance, current_conversation_turn))
                    t.daemon = True
                    t.start()
                    cur_request_instance = (cur_request_instance + 1) % (len(API_URLS))
                    current_conversation_turn = (current_conversation_turn + 1)
                    if not sliding_window:
                        current_conversation_turn = current_conversation_turn % (CONVERSATION_TURNS)

                    curr_action_num = 1
                    executed_action = []
                    while True:
                        while action_queue.empty():
                            yuanshen._check_stop()
                            time.sleep(0.001)
    
                        action = action_queue.get()
                        
                        if not thought_queue.empty():
                            thought = thought_queue.get()

                        executed_action.extend(action)
                        if curr_action_num == NUM_CHUNK:
                            print(f"Step: {cur_step}, Instruction: {instruction}, Thought: {thought}, Action: {executed_action}")
                            obs, r, done, truncated, info = yuanshen.step(action, thought = thought, one_step = True)
                            print(f"Step: {cur_step}, Done: {done}, Truncated: {truncated}, Info: {info}")
                            sys.stdout.flush()
                            break
                        else:
                            yuanshen.step(action, thought = thought, one_step = True, immediate = True)
                        
                        curr_action_num += 1
                        
                    if reasoning and thought:
                        instruction = thought

                    thought_duration += 1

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
    test_rounds = 5

    # evaluation_task_sets = evaluation_task_set_navigation
    # evaluation_task_sets = [evaluation_task_set_lv20, evaluation_task_set_lv40]
    evaluation_task_sets = [evaluation_task_set_lv40]
    # evaluation_task_sets = [evaluation_task_set_npc]
    # evaluation_task_sets = boss_combat_task
    # evaluation_task_sets = evaluation_task_set_navigation_new_split
    # evaluation_task_sets = [{
    #     "tasks": [f"NavigationQuest/task16"],
    #     "game_save": f"test0603_task14",
    #     "account": "test0603",
    #     "password": "test0603",
    # }]

    init_save_path()

    main(evaluation_task_sets, test_rounds)
