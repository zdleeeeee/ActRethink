"""Paused, one-observation-delayed asynchronous Cyberpunk evaluation.

Like the Genshin async runner, infer obs_t while executing the previous
observation's action, then wait with the game suspended. Start with a no-op.
Cyberpunk-specific save loading, event archives and crash recovery are retained.
"""

import copy
import json
import os
import sys
import traceback
from eval.stop_control import stopping_executor as ThreadPoolExecutor
from pathlib import Path

from env.const_var import EMPTY_ACTION
from eval.cyberpunk import model_evaluation_pause_tasks as paused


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
        content = ([{
            "type": "image_url",
            "image_url": f"data:image/jpeg;base64,{processed_frame}",
        }] if processed_frame else [])
        output = model_client.complete(
            [
                system_message,
                {
                    "role": "user",
                    "content": content,
                },
            ]
        )
        thought, action = paused.parse_output(output)

        record = {
            "observation_index": observation_index,
            "step": observation_index + 1,
            "executed_action_observation_index": (
                observation_index - 1 if observation_index else None
            ),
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
    def create_env():
        env = paused.CyberpunkEnv(
            obs_fps=5,
            action_fps=30,
            pause_waiting=True,
            capture=paused.CAPTURE,
            monitor_index=paused.MONITOR_INDEX,
        )
        env.bridge.eval_event_archive_path = paused.EXECUTION_DATA_PATH + ".events.jsonl"
        return env

    cyberpunk = create_env()
    result_file = open(paused.TASK_RESULT_PATH, "a", encoding="utf-8")

    try:
        for round_index in range(test_rounds):
            print(f"Starting evaluation round {round_index + 1}/{test_rounds}")

            last_task = paused.read_last_task(paused.TASK_RESULT_PATH)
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
                    for crash_attempt in range(paused.CRASH_RETRIES + 1):
                        save_name = None
                        cur_step = 0
                        try:
                            cyberpunk.bridge.archive_before_load()
                            cyberpunk.bridge.eval_task_id = task_name
                            cyberpunk.bridge.eval_phase = "loading"
                            task = paused.task_registry.make(task_name)
                            if paused.MAX_STEPS is not None:
                                task.max_step = paused.MAX_STEPS
                            print(f"[task-loading] {task_name}", flush=True)
                            try:
                                save_name = paused._restore_for_task(cyberpunk, task, task_set_save)
                            except paused.LoadFailedError as exc:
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
                            instruction = "自由游玩" if paused.no_instruction else task.prompt

                            paused.messages = copy.deepcopy(paused.BEGIN_MESSAGE)
                            paused.messages[0]["content"] = paused.system_prompt.replace(
                                "<instruction>", instruction
                            )

                            try:
                                obs = cyberpunk.qidong(task)
                            except paused.ObjectiveBindingError as exc:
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
                            # Match Genshin: warm up with a no-op, then execute
                            # the previous observation's action during inference.
                            action = [EMPTY_ACTION] * 6
                            thought = ""
                            action_observation_index = None
                            observation_index = 0
                            with ThreadPoolExecutor(
                                max_workers=1,
                                thread_name_prefix="cyberpunk-model-inference",
                            ) as executor:
                                while not done and not truncated:
                                    cur_step += 1
                                    frame_snapshot = obs.copy() if obs is not None else None
                                    prompt_snapshot = copy.deepcopy(paused.messages[0])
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
                                        f"executing action from observation {action_observation_index}, "
                                        f"inferring observation {observation_index}, "
                                        f"Instruction: {instruction}, "
                                        f"Thought: {thought}, Action: {action}"
                                    )
                                    obs, _, done, truncated, info = cyberpunk.step(
                                        action, thought=thought,
                                    )
                                    # step() suspends the game before we wait.
                                    next_thought, next_action = pending.result()
                                    print(f"Step: {cur_step}, Done: {done}, Truncated: {truncated}, Info: {info}")
                                    sys.stdout.flush()

                                    if paused.reasoning and next_thought and not paused.no_instruction:
                                        paused.messages = copy.deepcopy(paused.BEGIN_MESSAGE)
                                        instruction = next_thought
                                        paused.messages[0]["content"] = paused.system_prompt.replace(
                                            "<instruction>", instruction,
                                        )

                                    action = next_action
                                    thought = next_thought
                                    action_observation_index = observation_index
                                    observation_index += 1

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
                            paused.log_local_result(paused.TASK_RESULT_PATH)
                            break
                        except paused.GameProcessExited as exc:
                            # Recreate input monitoring and capture, and discard
                            # the interrupted task/model state before reloading.
                            cyberpunk.close()
                            cyberpunk.bridge.archive_before_load()
                            if not paused.restore_save or not save_name:
                                raise RuntimeError(
                                    "Cannot recover game crash: save restoration is disabled or no task save is configured."
                                ) from exc
                            if crash_attempt == paused.CRASH_RETRIES:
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
                                print(f"[crash-recovery] {task_name}: exhausted {paused.CRASH_RETRIES} retries; continuing to next task", flush=True)
                                cyberpunk = create_env()
                                break
                            print(
                                f"[crash-recovery] {task_name}: {exc} "
                                f"Restarting from task save ({crash_attempt + 1}/{paused.CRASH_RETRIES}).",
                                flush=True,
                            )
                            cyberpunk = create_env()

            statistics_path = paused.process_jsonl_to_statitics_csv(paused.TASK_RESULT_PATH)
            paused.log_local_result(statistics_path)
    finally:
        result_file.close()
        try:
            cyberpunk.close()
        finally:
            cyberpunk.bridge.archive_before_load()

    paused.log_local_result(paused.TASK_RESULT_PATH)
    paused.log_local_result(paused.EXECUTION_DATA_PATH)
    statistics_path = paused.process_jsonl_to_statitics_csv(paused.TASK_RESULT_PATH)
    paused.log_local_result(statistics_path)

    if paused.CAPTURE != "none" and Path(paused.EXECUTION_DATA_PATH).is_file() and Path(paused.EXECUTION_DATA_PATH).stat().st_size:
        paused.process_jsonl_to_video(paused.EXECUTION_DATA_PATH, os.path.dirname(paused.EXECUTION_DATA_PATH))
        paused.log_local_result(paused.EXECUTION_DATA_PATH.replace(".jsonl", ".mp4"))


from eval.stop_control import stoppable_evaluation


@stoppable_evaluation
def main(evaluation_tasks, test_rounds=1):
    from eval.genshin.model_client import make_model_client

    with make_model_client() as model_client:
        model_client.check_server_config(reasoning=paused.reasoning,
                                         log_path=paused.EXECUTION_DATA_PATH)
        _run_eval_async(model_client, evaluation_tasks, test_rounds)


if __name__ == "__main__":
    args = paused.parse_args({
        "test_rounds": 5,
        "evaluation_model_name": "cyberpunk_async",
        "task_result_path": None,
        "execution_data_path": None,
        "reasoning": False,
        "no_instruction": True,
        "restore_save": True,
        "task_set": "story32",
        "capture": "wgc",
        "monitor_index": 1,
        "pause_waiting": True,
    })
    if not args.pause_waiting:
        raise SystemExit("Cyberpunk async requires --pause-waiting, matching Genshin async.")
    paused.configure_runtime(args)
    main(args.evaluation_tasks, args.test_rounds)

# $env:MODEL_API_URL = "http://47.116.72.60:24028/v1/chat/completions"
# $runName = "cyberpunk_Qwen3.5-9B-General-Game-Stage2-4000_fine_level_async_$(Get-Date -Format yyyyMMdd_HHmmss)"
# python -m eval.cyberpunk.model_evaluation_pause_tasks_async --task-set fine_level --max-steps 3000 --test-rounds 1 --evaluation-model-name $runName