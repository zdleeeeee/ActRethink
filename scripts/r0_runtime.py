"""Pure command/environment builders shared by the R0 supervisor and tests."""

import os


def actor_environment(settings, plan, run_dir, server_root):
    env = {**os.environ, **settings.actor_env}
    env.update(
        MODEL_PATH=plan["model_path"],
        FP8_ROOT=str(server_root),
        FP8_PYTHON=settings.actor_python,
        CUDA_VISIBLE_DEVICES=str(settings.gpu),
        PORT=str(settings.port),
        MAX_LEN=str(settings.max_len),
        MAX_CONTEXT_IMAGES=str(settings.max_context_images),
        MODEL_API_URL=f"http://127.0.0.1:{settings.port}/v1/chat/completions",
        FP8_LOG_FILE=str(run_dir / "actor_events.jsonl"),
        MINECRAFT_SYSTEM_PROMPT_FILE=str(run_dir / "minecraft_system_prompt.txt"),
    )
    if getattr(settings, 'shared_config_dir', None):
        env['MINECRAFT_SYSTEM_PROMPT_FILE'] = str(settings.shared_config_dir / 'prompts/minecraft.txt')
        env['EXPERIMENT_SHARED_CONFIG'] = str(settings.shared_config_dir)
        if (settings.shared_config_dir/'network.json').exists():
            env['R2_DNS_CONFIG'] = str(settings.shared_config_dir/'network.json')
    return env


def episode_command(settings, project_root, task_path, seed, output_dir):
    command = [
        "bash",
        str(project_root / "scripts/mcu_python.sh"),
        str(project_root / "evaluation-main/eval/minecraft/run_eval.py"),
        "--task-config",
        str(task_path),
        "--seed",
        str(seed),
        "--time-mode",
        settings.time_mode,
        "--evaluation-mode",
        settings.evaluation_mode,
        "--reasoning" if settings.reasoning else "--no-reasoning",
        "--max-steps",
        "0",
        "--game-timeout",
        str(settings.game_timeout),
        "--wall-timeout",
        str(settings.wall_timeout),
        "--output-dir",
        str(output_dir),
        "--direct-output",
    ]

    if getattr(settings, "coordination_config", None):
        command += [
            "--coordination-config",
            str(settings.coordination_config) if getattr(settings, 'shared_config_dir', None) else str(settings.run_dir / "r2/coordination.json"),
        ]
    command += ["--idle-hold-ticks", str(getattr(settings, "idle_hold_ticks", 0))]
    return command
