"""Install only configured fine-level saves without replacing existing saves."""

import argparse
import hashlib
from pathlib import Path
import shutil

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "env/cyberpunk/tasks/task_config"


def manifest(folder):
    return {str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in folder.rglob("*") if path.is_file()}


def install(source, destination, config=CONFIG_DIR / "fine_level_quest.yaml"):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    tasks = yaml.safe_load(Path(config).read_text(encoding="utf-8"))["FineLevelQuest"]
    pending = []
    existing = 0
    # Validate every source and collision before copying anything.
    for task in tasks.values():
        name = task["save_name"]
        source_name = task.get("source_save_name", name)
        for folder_name in (name, source_name):
            if folder_name in {".", ".."} or Path(folder_name).name != folder_name or "/" in folder_name or "\\" in folder_name:
                raise ValueError(f"Invalid save folder name: {folder_name!r}")
        src, dst = source / source_name, destination / name
        if not (src / "sav.dat").is_file() or not list(src.glob("metadata*.json")):
            raise ValueError(f"Incomplete source save: {src}")
        if dst.exists():
            if not dst.is_dir() or manifest(src) != manifest(dst):
                raise FileExistsError(f"Existing save differs; refusing to replace: {dst}")
            existing += 1
        else:
            pending.append((src, dst))
    for src, dst in pending:
        shutil.copytree(src, dst)
    return len(pending), existing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    if args.destination is None:
        from env.cyberpunk.onekey_reset import _default_save_dir
        args.destination = Path(_default_save_dir())
    copied, existing = install(args.source, args.destination)
    print(f"Installed {copied}; identical existing saves {existing}; destination: {args.destination}")


if __name__ == "__main__":
    main()
