"""Install this repo's CET bridge mod into the Cyberpunk 2077 mod folder.

After running this, click "Reload all mods" in the CET overlay (~) so the
new init.lua takes effect, or restart the game.
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from env.cyberpunk.cet_bridge import MOD_DIR, MOD_DIR_ENV

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(REPO_DIR, "init.lua")
DST = os.path.join(MOD_DIR, "init.lua")
EXTRA_MODULES = ("GameUI.lua", "GameSession.lua", "save_loader.lua")


def _confirm_create_mod_dir(path):
    prompt = (
        f"Mod dir does not exist:\n  {path}\n"
        "Create it? [Y/n]: "
    )
    try:
        answer = input(prompt).strip().lower()
    except EOFError:
        answer = ""
    return answer in {"", "y", "yes"}


def _ensure_mod_dir(path, assume_yes=False):
    if os.path.isdir(path):
        return True
    if not assume_yes and not _confirm_create_mod_dir(path):
        return False
    os.makedirs(path, exist_ok=True)
    print(f"created mod dir: {path}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Install the Cyberpunk CET bridge mod")
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Create the CET mod directory without prompting if it is missing.",
    )
    args = parser.parse_args()

    if not os.path.isfile(SRC):
        print(f"ERROR: {SRC} not found", file=sys.stderr)
        sys.exit(1)

    if not MOD_DIR:
        print(
            "ERROR: CP2077 mod dir is not configured. "
            f"Set {MOD_DIR_ENV}.",
            file=sys.stderr,
        )
        sys.exit(1)

    if not _ensure_mod_dir(MOD_DIR, assume_yes=args.yes):
        print("aborted: mod dir was not created", file=sys.stderr)
        print(
            f"Set {MOD_DIR_ENV}.",
            file=sys.stderr,
        )
        sys.exit(1)

    copied = [(SRC, DST)]
    shutil.copy2(SRC, DST)
    for module_name in EXTRA_MODULES:
        src = os.path.join(REPO_DIR, module_name)
        dst = os.path.join(MOD_DIR, module_name)
        if os.path.isfile(src):
            shutil.copy2(src, dst)
            copied.append((src, dst))

    for src, dst in copied:
        src_size = os.path.getsize(src)
        print(f"copied {src_size} bytes")
        print(f"  src: {src}")
        print(f"  dst: {dst}")
    print()
    print("Mod installed successfully.")
    print()
    print("Next: open the CET overlay (~) and click 'Reload all mods'")
    print("      (or restart the game) for changes to take effect.")


if __name__ == "__main__":
    main()
