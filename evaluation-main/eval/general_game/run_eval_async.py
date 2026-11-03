"""Real-time general game runner with one-observation-delayed inference."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from env.const_var import EMPTY_ACTION, NUM_CHUNK
from eval.async_inference import infer_action, write_record
from eval.genshin.model_evaluation_pause_direct import process_frame


def run_loop(game, model_client, args, fout, *, prompt_template):
    from eval.utils import parse_output

    instruction = args.instruction
    mode = "Adaptive Thinking" if args.reasoning else "Instant"
    template = prompt_template.replace("<thinking_mode>", mode)
    model_client.reset()
    game._refocus_game_window()
    obs = game.reset(task=None)
    thought, action = "", [EMPTY_ACTION] * NUM_CHUNK
    step = 0
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="general-game-inference")
    try:
        while args.max_steps == 0 or step < args.max_steps:
            pending = executor.submit(
                infer_action, model_client, obs.copy() if obs is not None else None,
                instruction, {"role": "system", "content": template.replace("<instruction>", instruction)},
                step, process_frame, parse_output,
            )
            step += 1
            print(f"Step: {step}, Instruction: {instruction}, Thought: {thought}, Action: {action}",
                  flush=True)
            obs, _, done, truncated, info = game.step(action, thought=thought)
            thought, action, record = pending.result()
            write_record(fout, record, step, step - 2 if step > 1 else None)
            if done or truncated:
                print(f"Stopped: done={done}, truncated={truncated}, info={info}", flush=True)
                break
            if args.reasoning and thought:
                instruction = thought
    finally:
        # InterruptibleModel abandons its HTTP wait when this event is set.
        # This also handles Ctrl+C or environment failures during step().
        game.stop_event.set()
        executor.shutdown(wait=True, cancel_futures=True)


def main(argv=None):
    from eval.general_game.model_evaluation_pause_tasks_async import main as run
    run(argv, asynchronous=True, paused=False)


if __name__ == "__main__":
    main()
