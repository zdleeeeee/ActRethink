"""Attach to an open game and run paused, one-observation-delayed inference.

No task registry, game launching, or save restoration is involved.
Press Ctrl+F12 or Ctrl+C to stop.
"""

import argparse
from datetime import datetime
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def parse_args(argv=None, *, paused=False):
    parser = argparse.ArgumentParser(description=(__doc__ if paused else
        "Manually open a game and run real-time evaluation. Press Ctrl+F12 to stop."))
    parser.add_argument("--instruction", default="自由游玩")
    parser.add_argument("--process-name", required=paused,
                        help="Running game executable name, e.g. GTA5.exe (used for focus and pause)")
    parser.add_argument("--game", help="Name in eval/system_prompts; omit to choose interactively")
    parser.add_argument("--start-delay", type=float, default=0 if paused else 5,
                        help="Seconds before focusing/controlling the game (default: %(default)s)")
    parser.add_argument("--monitor-index", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0, help="0 runs until Ctrl+F12")
    parser.add_argument("--reasoning", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--execution-data-path", type=Path)
    args = parser.parse_args(argv)
    if args.process_name is not None:
        args.process_name = args.process_name.strip()
        if not args.process_name:
            parser.error("--process-name must not be empty")
    if not args.instruction.strip():
        parser.error("--instruction must not be empty")
    if not 0 <= args.start_delay < float("inf"):
        parser.error("--start-delay must be finite and >= 0")
    if args.monitor_index < 1 or args.max_steps < 0:
        parser.error("--monitor-index must be >= 1 and --max-steps must be >= 0")
    return args


def load_prompt(args):
    prompt_dir = Path(__file__).resolve().parents[1] / "system_prompts"
    paths = sorted(prompt_dir.glob("*.txt"), key=lambda path: path.stem.casefold())
    games = {path.stem: path for path in paths}
    if not games:
        raise ValueError(f"没有找到游戏提示词：{prompt_dir}")
    if args.game is None:
        print(f"请选择游戏提示词（{prompt_dir}）：", flush=True)
        for index, path in enumerate(paths, 1):
            print(f"  {index}. {path.stem}")
        while True:
            try:
                choice = input("输入游戏编号或完整游戏名：").strip()
            except EOFError as exc:
                raise ValueError("无法交互选择，请用 --game 指定目录中的游戏名。") from exc
            if choice in games:
                args.game = choice
                break
            if choice.isdecimal() and 1 <= int(choice) <= len(paths):
                args.game = paths[int(choice) - 1].stem
                break
            print("选择无效，请输入列表中的编号或完整游戏名。", flush=True)
    if args.game not in games:
        raise ValueError(f"提示词目录中没有游戏 {args.game!r}；不传 --game 可查看并选择。")
    path = games[args.game]
    prompt = path.read_text(encoding="utf-8-sig")
    if not prompt.strip():
        raise ValueError(f"Empty system prompt: {path}")
    print(f"使用游戏提示词：{path}", flush=True)
    return prompt


def main(argv=None, *, asynchronous=True, paused=True):
    args = parse_args(argv, paused=paused)
    prompt = load_prompt(args)
    from env.general_game.general_game_env import GeneralGameEnv
    from eval.general_game.runtime import InterruptibleModel, StopController
    from eval.genshin.model_client import make_model_client
    if asynchronous:
        from eval.general_game.run_eval_async import run_loop
    else:
        from eval.genshin.model_evaluation_pause_direct import run_loop

    save_path = args.execution_data_path or Path(
        f"execution_data/general_game_{'pause_' if paused else ''}{'async_' if asynchronous else ''}{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Execution log: {save_path.resolve()}", flush=True)
    print("Press Ctrl+F12 to stop at any time (Ctrl+C also works).", flush=True)
    try:
        with StopController() as stop, make_model_client() as client:
            stop.call(client.check_server_config, reasoning=args.reasoning, log_path=save_path)
            model = InterruptibleModel(client, stop)
            # Reset before the countdown so server setup cannot consume switch time.
            model.reset()
            if args.process_name:
                print(f"模型已就绪，{args.start_delay:g} 秒后聚焦游戏进程 {args.process_name}。", flush=True)
            else:
                print(f"模型已就绪，请在 {args.start_delay:g} 秒内切回已打开的游戏。", flush=True)
            stop.wait(args.start_delay)
            game = GeneralGameEnv(obs_fps=5, action_fps=30, pause_waiting=paused,
                                  max_step=float("inf"), capture="wgc",
                                  monitor_index=args.monitor_index, stop_event=stop.event,
                                  process_name=args.process_name)
            try:
                with save_path.open("a", encoding="utf-8") as fout:
                    run_loop(game, model, args, fout, prompt_template=prompt)
            finally:
                game.close()
    except KeyboardInterrupt:
        print("Stopped. Model-controlled keys and mouse buttons released.", flush=True)


if __name__ == "__main__":
    main()
