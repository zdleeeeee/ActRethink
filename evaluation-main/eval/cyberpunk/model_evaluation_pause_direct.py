"""Run the Genshin direct runner with the Cyberpunk process and prompt.

Only process identification and the prompt differ. Image/action helpers, model client,
environment, defaults, logging, and cleanup all come from the Genshin runner.
"""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval.genshin.model_evaluation_pause_direct import main as run_genshin_direct


def main(argv=None):
    # Keep --help independent of Windows runtime dependencies.
    from eval.genshin.model_evaluation_pause_direct import parse_args
    parse_args(argv)
    from env.game_suspend import CYBERPUNK_PROCESS_NAMES
    from eval.cyberpunk.prompt import SYSTEM_PROMPT
    return run_genshin_direct(
        argv, process_names=CYBERPUNK_PROCESS_NAMES, prompt_template=SYSTEM_PROMPT
    )


if __name__ == "__main__":
    main()
