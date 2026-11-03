"""Run the 0817 screenshot/model/action loop on an already-open game.

From the repository root:
    python -m eval.genshin.model_evaluation_pause_direct
    python -m eval.genshin.model_evaluation_pause_direct --instruction "自由探索" --max-steps 100

Uses the same .env/model_client configuration as model_evaluation_pause_tasks.
No task registry, save restoration, task initialization, or game launch is needed.
"""

import argparse
import base64
from datetime import datetime
import json
from pathlib import Path
import sys


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instruction", default="自由游玩")
    parser.add_argument("--max-steps", type=int, default=0,
                        help="Number of model/action turns; 0 runs until Ctrl+C.")
    parser.add_argument("--monitor-index", type=int, default=1,
                        help="WGC monitor number (1-based; default: 1).")
    parser.add_argument("--reasoning", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pause-waiting", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--execution-data-path", default=None,
                        help="Defaults to execution_data/direct_<timestamp>.jsonl.")
    args = parser.parse_args(argv)
    if args.max_steps < 0:
        parser.error("--max-steps must be >= 0")
    if args.monitor_index < 1:
        parser.error("--monitor-index must be >= 1")
    if not args.instruction.strip():
        parser.error("--instruction must not be empty")
    return args


def process_frame(frame):
    import cv2
    import numpy as np

    # Match the 0817 image preprocessing and JPEG encoding.
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = np.asarray(np.clip(frame, 0, 255), dtype=np.uint8)
    frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(".jpg", frame)
    if not success:
        raise RuntimeError("Failed to encode game screenshot")
    return base64.b64encode(encoded).decode("utf-8")


def run_loop(game, model_client, args, fout, *, prompt_template=None):
    from env.const_var import EMPTY_ACTION, NUM_CHUNK
    from eval.utils import parse_output

    instruction = args.instruction
    thinking_mode = "Adaptive Thinking" if args.reasoning else "Instant"
    if prompt_template is None:
        from eval.genshin.prompt import SYSTEM_PROMPT
        prompt_template = SYSTEM_PROMPT
    template = prompt_template
    system_prompt = template.replace("<thinking_mode>", thinking_mode)
    model_client.reset()
    # reset(None) only attaches to the process/capture; task.init_task is skipped.
    game._refocus_game_window()
    obs = game.reset(task=None)
    step = 0
    while args.max_steps == 0 or step < args.max_steps:

        processed_frame = process_frame(obs)
        output = model_client.complete([
            {"role": "system", "content": system_prompt.replace("<instruction>", instruction)},
            {"role": "user", "content": [
                {"type": "image_url",
                 "image_url": f"data:image/jpeg;base64,{processed_frame}"}
            ]},
        ])
        error_details = {}
        try:
            thought, action = parse_output(output)
        except Exception as exc:
            # Parsing may fail before an action exists; preserve the exact response.
            _, marker, action_text = str(output).partition("<|action_start|>")
            raw_action = marker + action_text if marker else None
            print(f"Step: {step + 1}, Parse error: {exc}", flush=True)
            print(f"Raw model output: {output!r}", flush=True)
            print(f"Raw action: {raw_action!r}", flush=True)
            print("Parsed action: <unavailable: parsing failed>", flush=True)
            thought = ""
            action = [EMPTY_ACTION] * NUM_CHUNK
            print(f"Using empty action: {action}", flush=True)
            error_details = {
                "raw_action": raw_action,
                "parse_error": str(exc),
                "fallback": "empty_action",
            }
        step += 1
        fout.write(json.dumps({
            "step": step,
            "processed_frame": processed_frame,
            "instruction": instruction,
            "raw_output": output,
            "thought": thought,
            "action_string": action,
            **error_details,
        }, ensure_ascii=False) + "\n")
        fout.flush()
        print(f"Step: {step}, Instruction: {instruction}, Thought: {thought}, Action: {action}",
              flush=True)
        obs, _, done, truncated, info = game.step(action, thought=thought)
        if done or truncated:
            print(f"Stopped: done={done}, truncated={truncated}, info={info}", flush=True)
            break
        if args.reasoning and thought:
            instruction = thought


from eval.stop_control import stoppable_evaluation


@stoppable_evaluation
def main(argv=None, *, process_names=None, prompt_template=None):
    args = parse_args(argv)
    from env.game_suspend import GENSHIN_PROCESS_NAMES, list_game_processes
    from env.genshin.genshin_env import GenshinEnv, suspend_lock
    from eval.genshin.model_client import make_model_client

    process_names = GENSHIN_PROCESS_NAMES if process_names is None else process_names
    game_pid = list_game_processes(process_names)
    if game_pid is None:
        raise RuntimeError(f"未检测到游戏进程 {process_names}，请先打开游戏并进入可操作画面。")

    save_path = Path(args.execution_data_path or
                     f"execution_data/direct_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Connecting to open game PID={game_pid}; instruction={args.instruction}", flush=True)
    print(f"Execution log: {save_path.resolve()}. Press Ctrl+C to stop.", flush=True)

    try:
        with make_model_client() as model_client:
            model_client.check_server_config(reasoning=args.reasoning, log_path=save_path)
            game = GenshinEnv(obs_fps=5, action_fps=30,
                              pause_waiting=args.pause_waiting, max_step=float("inf"),
                              capture="wgc", monitor_index=args.monitor_index)
            game.process_names = list(process_names)
            game.game_pid = game_pid
            try:
                with save_path.open("a", encoding="utf-8") as fout:
                    run_loop(game, model_client, args, fout, prompt_template=prompt_template)
            finally:
                # Stop the watchdog before resuming so it cannot re-pause on exit.
                try:
                    with suspend_lock:
                        game.running = False
                        game.resume_env()
                finally:
                    game.close()
    except KeyboardInterrupt:
        print("Stopped by Ctrl+F12 or Ctrl+C.", flush=True)


if __name__ == "__main__":
    main()
