"""
Paused, one-observation-delayed asynchronous Genshin evaluation.

The game is still suspended between environment steps.  While action_t is
executed, the model processes obs_t.  The returned action is therefore used
on the next environment step, when the newest observation is obs_{t+1}.

The first step is a warm-up no-op because no action from an earlier
observation exists yet.
"""

import copy
import json
import os
import sys
import traceback
from eval.stop_control import stopping_executor as ThreadPoolExecutor
from pathlib import Path

from env.genshin.genshin_env import GenshinEnv, EMPTY_ACTION
from eval.cyberpunk.model_evaluation_pause_tasks import parse_args
from eval.genshin import model_evaluation_pause_tasks as paused

from eval.genshin.evaluation_tasks import *


def _infer_action(
    model_client,
    frame,
    instruction,
    system_message,
    save_path,
    observation_index,
):
    """Run one blocking model request in the inference worker thread."""
    output = None
    processed_frame = None
    try:
        processed_frame = paused.process_frame(frame)
        output = model_client.complete(
            [
                system_message,
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": (
                                f"data:image/jpeg;base64,{processed_frame}"
                            ),
                        }
                    ],
                },
            ]
        )
        thought, action = paused.parse_output(output)

        record = {
            "observation_index": observation_index,
            "processed_frame": processed_frame,
            "instruction": instruction,
            "raw_output": output,
            "thought": thought,
            "action_string": action,
        }
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "a", encoding="utf-8") as fout:
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()

        return thought, action
    except Exception as exc:
        print(f"Observation {observation_index} inference error:", exc)
        print(
            "Raw model output:",
            repr(output) if output is not None else "<not received>",
        )
        print(traceback.format_exc())
        return "", [EMPTY_ACTION] * 6


def _run_eval_async(model_client, evaluation_tasks, test_rounds):
    # pause_waiting=True is intentional: after every step, the game remains
    # suspended while the worker finishes (if inference is slower than action).
    yuanshen = GenshinEnv(
        obs_fps=5,
        action_fps=30,
        pause_waiting=True,
        capture="wgc",
        monitor_index=paused.MONITOR_INDEX,
    )
    result_file = open(paused.TASK_RESULT_PATH, "a", encoding="utf-8")

    try:
        for _round_index in range(test_rounds):
            print("starting a round of asynchronous paused evaluation")

            last_task = paused.read_last_task(paused.TASK_RESULT_PATH)
            need_recover = (
                last_task
                and last_task != evaluation_tasks[-1]["tasks"][-1]
            )

            for task_set in evaluation_tasks:
                tasks = task_set["tasks"]
                game_save = task_set["game_save"]
                account = task_set.get("account") or "test0423"
                password = task_set.get("password") or "test0423"

                if need_recover:
                    if last_task in tasks:
                        tasks = tasks[tasks.index(last_task) + 1 :]
                        need_recover = False
                    else:
                        continue

                if paused.restore_save:
                    yuanshen.restore(
                        game_save,
                        account=account,
                        password=password,
                    )

                for task_name in tasks:
                    task = paused.task_registry.make(task_name)
                    instruction = task.prompt
                    paused.messages = copy.deepcopy(paused.BEGIN_MESSAGE)
                    paused.messages[0]["content"] = (
                        paused.system_prompt.replace(
                            "<instruction>",
                            instruction,
                        )
                    )

                    # qidong() captures obs_0 and then suspends the game.
                    obs = yuanshen.qidong(task)
                    done = truncated = False
                    info = {}
                    model_client.reset()

                    # There is no action based on obs_-1, so step 1 advances
                    # with a no-op while obs_0 is inferred in the background.
                    action = [EMPTY_ACTION] * 6
                    thought = ""
                    action_observation_index = None
                    observation_index = 0
                    cur_step = 0

                    with ThreadPoolExecutor(
                        max_workers=1,
                        thread_name_prefix="genshin-model-inference",
                    ) as executor:
                        while not done and not truncated:
                            cur_step += 1

                            # Copy the frame before resuming the game.  Some
                            # capture backends reuse their underlying buffer.
                            frame_snapshot = obs.copy()
                            prompt_snapshot = copy.deepcopy(
                                paused.messages[0]
                            )
                            pending = executor.submit(
                                _infer_action,
                                model_client,
                                frame_snapshot,
                                instruction,
                                prompt_snapshot,
                                paused.EXECUTION_DATA_PATH,
                                observation_index,
                            )

                            print(
                                f"Step: {cur_step}, "
                                f"executing action from observation "
                                f"{action_observation_index}, "
                                f"inferring observation {observation_index}, "
                                f"Instruction: {instruction}, "
                                f"Thought: {thought}, Action: {action}"
                            )

                            # step() resumes the game, executes the previous
                            # action, captures the new observation, then pauses.
                            obs, reward, done, truncated, info = yuanshen.step(
                                action,
                                thought=thought,
                            )

                            # If inference is not ready, waiting here is safe:
                            # step() has already suspended the game.
                            next_thought, next_action = pending.result()

                            print(
                                f"Step: {cur_step}, Done: {done}, "
                                f"Truncated: {truncated}, Info: {info}"
                            )
                            sys.stdout.flush()

                            if paused.reasoning and next_thought:
                                paused.messages = copy.deepcopy(
                                    paused.BEGIN_MESSAGE
                                )
                                instruction = next_thought
                                paused.messages[0]["content"] = (
                                    paused.system_prompt.replace(
                                        "<instruction>",
                                        instruction,
                                    )
                                )

                            # At the next iteration the environment is at
                            # obs_{t+1}, but this action came from obs_t.
                            action = next_action
                            thought = next_thought
                            action_observation_index = observation_index
                            observation_index += 1

                    json_line = {
                        "task": task_name,
                        "steps": cur_step,
                        "done": done,
                        "info": info,
                    }
                    result_file.write(
                        json.dumps(json_line, ensure_ascii=False) + "\n"
                    )
                    result_file.flush()
                    paused.log_local_result(paused.TASK_RESULT_PATH)

                save_path = paused.process_jsonl_to_statitics_csv(
                    paused.TASK_RESULT_PATH
                )
                paused.log_local_result(save_path)
    finally:
        result_file.close()
        yuanshen.close()

    paused.log_local_result(paused.TASK_RESULT_PATH)
    paused.log_local_result(paused.EXECUTION_DATA_PATH)
    save_path = paused.process_jsonl_to_statitics_csv(
        paused.TASK_RESULT_PATH
    )
    paused.log_local_result(save_path)

    paused.process_jsonl_to_video(
        paused.EXECUTION_DATA_PATH,
        os.path.dirname(paused.EXECUTION_DATA_PATH),
    )
    video_path = paused.EXECUTION_DATA_PATH.replace(".jsonl", ".mp4")
    paused.log_local_result(video_path)


from eval.stop_control import stoppable_evaluation


@stoppable_evaluation
def main(evaluation_tasks, test_rounds=1):

    with paused.make_model_client() as model_client:
        model_client.check_server_config(reasoning=paused.reasoning, log_path=paused.EXECUTION_DATA_PATH)
        _run_eval_async(model_client, evaluation_tasks, test_rounds)


if __name__ == "__main__":
    # settings = {
    #     "test_rounds": 3,
    #     "evaluation_model_name": "navigation_reasoning_test_async",
    #     "task_result_path": None,
    #     "execution_data_path": None,
    #     "reasoning": True,
    #     "restore_save": True,
    #     "monitor_index": 1,
    # }
    # args = paused.parse_args(settings)
    # paused.configure_runtime(args)
    # main(paused.evaluation_task_set_navigation, args.test_rounds)

    settings = {
        "test_rounds": 1,
        "evaluation_model_name": "instruct_test0901",
        "task_result_path": None,
        "execution_data_path": None,
        "reasoning": False,
        "restore_save": True,
        "monitor_index": 1,
    }
    args = paused.parse_args(settings)
    #evaluation_task_sets = [evaluation_task_set_lv20, evaluation_task_set_lv40]
    # evaluation_task_sets = evaluation_task_set_filtered
    evaluation_task_sets = evaluation_task_set_navigation
    paused.configure_runtime(args)
    main(evaluation_task_sets, args.test_rounds)



# $env:MODEL_API_URL="http://47.116.72.60:24025/v1/chat/completions"; python -m eval.genshin.model_evaluation_pause_tasks_async --evaluation-model-name async_notp_0927_run1 --no-reasoning --test-rounds 1
