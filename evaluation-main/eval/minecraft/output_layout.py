"""Canonical B0 output paths and read compatibility for historical layouts."""
from pathlib import Path


def episode_videos(root):
    root = Path(root)
    # New: task/seed_N/repeat_NNN/video. Old: task/batch/stamp/seed_N_repeat_NNN/stamp/video.
    return sorted(set(root.glob('seed_*/*/video/*.mp4')) |
                  set(root.glob('batch/*/seed_*/*/video/*.mp4')))


def batch_reports(root):
    root = Path(root)
    direct = [root / 'report.json'] if (root / 'report.json').is_file() else []
    return sorted(set(direct) | set(root.glob('batch/*/report.json')))


def episode_file(root, name):
    root = Path(root)
    direct = root / name
    if direct.is_file():
        return direct
    return next(iter(sorted(root.glob('*/' + name))), None)
