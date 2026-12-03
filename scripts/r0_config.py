"""Load experiment settings without changing the process environment."""

import argparse
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/r0/simple30.json"


def read_config(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = set(json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))) - {
        "annotate_video"
    }
    expected |= {"annotate_video"} if "annotate_video" in data else set()
    expected |= {"idle_hold_ticks"} if "idle_hold_ticks" in data else set()
    expected |= {"coordination_config"} if "coordination_config" in data else set()
    expected |= {"flat_episode"} if "flat_episode" in data else set()
    if type(data.get("flat_episode", False)) is not bool:
        raise ValueError("flat_episode must be boolean")
    if set(data) != expected:
        raise ValueError(f"configuration fields differ: {sorted(set(data)^expected)}")
    if (
        data["time_mode"] != "realtime"
        or data["action_mapping"] != "v2"
        or data["scoring"] != "skipped"
    ):
        raise ValueError("R0 requires realtime/v2 with scoring skipped")
    if data["evaluation_mode"] != "mcu" or not isinstance(data["reasoning"], bool):
        raise ValueError("invalid evaluation mode or reasoning flag")
    if not isinstance(data["actor_env"], dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in data["actor_env"].items()
    ):
        raise ValueError("actor_env must contain string keys and values")
    for key in (
        "process_poll_seconds",
        "service_poll_seconds",
        "resource_poll_seconds",
        "cleanup_timeout",
        "control_exit_grace",
    ):
        if (
            not isinstance(data[key], (int, float))
            or not math.isfinite(data[key])
            or data[key] <= 0
        ):
            raise ValueError(f"invalid {key}")
    if not isinstance(data["setup_retry_limit"], int) or data["setup_retry_limit"] < 0:
        raise ValueError("invalid setup_retry_limit")
    for key in (
        "gpu",
        "port",
        "repeats",
        "max_len",
        "max_context_images",
        "resource_poll_seconds",
    ):
        if type(data[key]) is not int:
            raise ValueError(f"{key} must be an integer")
    if (
        not isinstance(data["seeds"], list)
        or not data["seeds"]
        or any(type(x) is not int for x in data["seeds"])
    ):
        raise ValueError("seeds must be a nonempty integer list")
    if data["baseline"] not in ("R0", "R2"):
        raise ValueError("unsupported baseline")
    if (data["baseline"] == "R2") != bool(data.get("coordination_config")):
        raise ValueError("R2 requires coordination_config; R0 must not enable it")
    if type(data.get("idle_hold_ticks", 0)) is not int or data.get(
        "idle_hold_ticks", 0
    ) not in (0, 1):
        raise ValueError("idle_hold_ticks must be 0 or 1")
    if "annotate_video" in data and type(data["annotate_video"]) is not bool:
        raise ValueError("annotate_video must be boolean")
    return data


def validate_legacy_actor(settings, run_dir):
    """Check new environment settings against actual startup evidence of an old run."""
    startup = None
    with (run_dir / "actor_events.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row.get("event") == "startup":
                startup = row
                break
    if startup is None:
        raise ValueError("legacy run has no actor startup evidence")
    runtime = startup.get("runtime_settings", {})
    aliases = {
        "FORCE_THINKING_STEPS": "force_thinking_steps",
        "REASONING_HISTORY_ROUNDS": "reasoning_history_rounds",
    }
    operational = {
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "MODEL_TIMEOUT",
        "NO_PROXY",
    }
    for key, value in settings.actor_env.items():
        if key in operational:
            continue
        actual = runtime.get(key, startup.get(aliases.get(key, key)))
        if str(actual) != value:
            raise ValueError(f"legacy actor setting changed: {key}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Single-GPU R0 collection")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--shared-config-dir", type=Path)
    p.add_argument("--episode-path", type=Path)
    # Existing commands remain valid; explicit CLI overrides win over the profile.
    path_args = ("tasks-file", "model-path")
    int_args = ("gpu", "port", "repeats", "max-len", "max-context-images")
    float_args = (
        "game-timeout",
        "wall-timeout",
        "setup-timeout",
        "video-timeout",
        "service-timeout",
        "reserve-gib",
        "min-free-gib",
    )
    for name in path_args:
        p.add_argument("--" + name, type=Path)
    for name in int_args:
        p.add_argument("--" + name, type=int)
    for name in float_args:
        p.add_argument("--" + name, type=float)
    p.add_argument("--actor-python")
    p.add_argument("--seeds", nargs="+", type=int)
    a = p.parse_args(argv)
    data = read_config(a.config)
    for key, value in data.items():
        if not hasattr(a, key) or getattr(a, key) is None:
            setattr(a, key, value)
    for key in ("tasks_file", "task_directory", "actor_launcher"):
        path = Path(getattr(a, key))
        setattr(a, key, path if path.is_absolute() else ROOT / path)
    if getattr(a, "coordination_config", None):
        path = Path(a.coordination_config)
        a.coordination_config = path if path.is_absolute() else ROOT / path
    a.model_path = Path(a.model_path or os.environ.get("MODEL_PATH", ""))
    a.actor_python = a.actor_python or os.environ.get("FP8_PYTHON")
    a.resolved_config = {
        key: (
            str(getattr(a, key))
            if isinstance(getattr(a, key), Path)
            else getattr(a, key)
        )
        for key in data
    }
    if not (a.model_path / "config.json").is_file() or not a.actor_python:
        p.error("set MODEL_PATH/FP8_PYTHON or pass --model-path/--actor-python")
    if (
        a.gpu < 0
        or not 1024 <= a.port <= 65535
        or a.repeats < 1
        or len(set(a.seeds)) != len(a.seeds)
    ):
        p.error("invalid GPU, port, seeds or repeats")
    for n in (
        "game_timeout",
        "wall_timeout",
        "setup_timeout",
        "video_timeout",
        "service_timeout",
        "reserve_gib",
        "min_free_gib",
    ):
        if not math.isfinite(getattr(a, n)) or getattr(a, n) <= 0:
            p.error(f"invalid {n}")
    if a.max_len < 4096 or a.max_context_images < 1:
        p.error("invalid context limits")
    if not math.isclose(a.game_timeout / 0.2, round(a.game_timeout / 0.2)):
        p.error("game budget must be a multiple of0.2s")
    return a
