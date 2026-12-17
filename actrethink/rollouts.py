"""Stage 03 collection through the existing realtime controller and R2 coordinator."""
import base64
import hashlib
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from dataclasses import asdict
from .core import TaskSpec
from .environments.watcher import WatcherEnvironment
from .rewards import CheckpointReward
from .storage import append, freeze, write_json


def legacy_imports():
    root = Path(__file__).resolve().parents[1]
    source = str(root / "evaluation-main")
    if source not in sys.path:
        sys.path.insert(0, source)
    return root


def portable_context(context, output):
    """Store only causal server-returned messages; do not guess server history."""
    if not context or context.get("schema") != 1:
        return {"context_verified": False}
    messages, images = [], []
    for message in context["messages"]:
        content = message["content"]
        if isinstance(content, str):
            text = content
        else:
            parts = []
            for part in content:
                if part["type"] == "text":
                    parts.append(part["text"])
                elif part["type"] == "image_url":
                    url = part["image_url"]
                    url = url["url"] if isinstance(url, dict) else url
                    if not url.startswith("data:image/") or ";base64," not in url:
                        raise ValueError("training capture requires inline image bytes")
                    raw = base64.b64decode(url.split(",", 1)[1], validate=True)
                    name = "context_images/" + hashlib.sha256(raw).hexdigest() + ".jpg"
                    path = Path(output) / name
                    path.parent.mkdir(exist_ok=True)
                    if not path.exists():
                        path.write_bytes(raw)
                    images.append(name)
                    parts.append("<image>")
                else:
                    raise ValueError(f"unsupported context part: {part['type']}")
            text = "".join(parts)
        messages.append({"role": message["role"], "content": text})
    return {"context_verified": True, "training_messages": messages, "training_images": images}


class CapturingClient:
    def __init__(self, client, output):
        self.client, self.output = client, output
        self.contexts = {}
        self.index = 0
        client.capture_training_context = True

    def complete(self, messages, **kwargs):
        index = self.index
        self.index += 1
        reply = self.client.complete(messages, **kwargs)
        self.contexts[index] = portable_context(getattr(self.client, "last_training_context", None), self.output)
        return reply


class WatcherEvaluator:
    """Existing controller evaluator contract, backed by Watcher rather than MCU."""
    def __init__(self, environment):
        self.env = environment
        self.result = {"status": environment.last_feedback.status, "reason": ""}

    def check_wall(self):
        if self.result["status"] == "running" and self.env.deadline is not None and time.monotonic() >= self.env.deadline:
            self.env.finish("truncated", "wall_timeout")
            self.result = {"status": "truncated", "reason": "wall_timeout"}
        return self.result

    def update(self, info, ticks, **kwargs):
        feedback = self.env.last_feedback
        if feedback.status != "running":
            self.result = {"status": feedback.status, "reason": feedback.reason or feedback.status}
        return self.result

    def state(self):
        result = {**self.result, "backend": "watcher-minestudio-1.16.5",
                  "completed": list(self.env.last_feedback.completed)}
        if hasattr(self.env, "evaluation_result"):
            result["evaluation"] = self.env.evaluation_result
        else:
            result["evaluation_mode"] = "legacy_ordered_checkpoints"
        return result


class ControlBridge:
    def __init__(self, environment, output):
        self.environment, self.output = environment, output
        self.action_mapping = "v2"

    def prepare_actions(self, actions):
        return self.environment.adapter.prepare_actions(actions)

    def begin_execution(self, tick, source, observation_index):
        self.environment.execution_context = {"controller_tick": tick,
                    "source": source, "observation_index": observation_index}

    def step_tick(self, prepared):
        observation, feedback, terminated, truncated = self.environment.step_tick(prepared)
        append(self.output / "private" / "feedback.jsonl", asdict(feedback))
        # Controller sees only the execution metadata needed for its tick log.
        # Simulator state is deliberately kept out of this boundary.
        return observation.image, feedback.reward, terminated, truncated, {
            "adapter": self.environment.last_execution}


def collect(config, output):
    root = legacy_imports()
    from env.minecraft.minecraft_env import MinecraftEnvAdapter
    from eval.minecraft.recording import VerifiedRecordCallback
    from eval.minecraft.realtime import run_realtime_loop
    from eval.minecraft.run_eval import encode_rgb_frame
    from eval.genshin.model_client import make_model_client
    task = TaskSpec(**config["task"])
    task.validate()
    from .timing import validate_timing
    time_mode = validate_timing(config)
    coordination_settings = None
    if config.get('coordination_config'):
        from eval.minecraft.coordination import load_config
        coordination_settings = load_config(config['coordination_config'])
    from .environments.watcher import scenario_for
    scenario_for(task)
    for name in ("seed", "settle_ticks"):
        if type(config[name]) is not int or config[name] < 0:
            raise ValueError(f"explicit nonnegative {name} required")
    reward = None
    if task.evaluation is None:
        reward = CheckpointReward(**config["reward"])
    else:
        from .fact_rewards import RewardSpec
        from .task_specs import load_spec
        from .environments.fact_watcher import CAPABILITIES
        load_spec(task.evaluation).validate(CAPABILITIES)
        RewardSpec(**config["reward"]).validate(CAPABILITIES)
    output = Path(output)
    if output.exists():
        raise FileExistsError("episode output exists; collect into a fresh directory")
    output.mkdir(parents=True)
    (output / "frames").mkdir()
    freeze(output / "config.json", config)
    recorder = VerifiedRecordCallback(str(output / "video"), fps=20, frame_type="pov")
    env = None
    summary = {"status": "running", "steps": 0, "valid_actions": 0, "fallback_actions": 0,
               "original_instruction": task.instruction, "task_revision": task.revision}
    state = None
    try:
        with make_model_client() as client:
            client.check_server_config(reasoning=config["reasoning"], log_path=output / "execution.jsonl")
            write_json(output / "server.json", client.server_health)
            if not client.server_health.get("training_context_export"):
                raise RuntimeError("server lacks verified context export; restart the updated reasoning_reprefill service")
            if config.get("expected_model") and Path(client.server_health.get("model_path", "")).resolve() != Path(config["expected_model"]).resolve():
                raise RuntimeError("server is not running the expected model checkpoint")
            client.reset()
            adapter = MinecraftEnvAdapter(seed=config["seed"], settle_ticks=config["settle_ticks"], callbacks=[recorder])
            if task.evaluation is None:
                env = WatcherEnvironment(adapter, reward, log=output / "private" / "watcher.jsonl", recorder=recorder)
            else:
                from .environments.fact_watcher import FactWatcherEnvironment
                env = FactWatcherEnvironment(adapter, config["reward"], log=output / "private" / "watcher.jsonl")
            env.execution_time_mode = time_mode
            observation = env.reset(task)
            evaluator = WatcherEvaluator(env)
            captured = CapturingClient(client, output)
            args = SimpleNamespace(max_steps=0, reasoning=config["reasoning"], action_mapping="v2",
                                   idle_hold_ticks=0, evaluation_mode="watcher", coordination_config=None,
                                   time_mode=time_mode)
            if config.get("coordination_config"):
                args.coordination_config = config["coordination_config"]
                args.coordination_settings = coordination_settings
            template = (root / "evaluation-main/eval/system_prompts/Minecraft.txt").read_text(encoding="utf-8")
            template = template.replace("<thinking_mode>", "Adaptive Thinking" if config["reasoning"] else "Instant")
            state = {"image": observation.image}
            def emit(record):
                if "event" not in record and "observation_index" in record:
                    record.update(captured.contexts.pop(record["observation_index"], {"context_verified": False}))
                append(output / "execution.jsonl", record)
            if evaluator.result["status"] == "running":
                run_realtime_loop(ControlBridge(env, output), captured, args, output, template,
                                  task.instruction, evaluator, summary, state, emit, encode_rgb_frame)
            else:
                summary.update(session_reusable=True, stop_reason="initial_goals_met",
                               time_mode=time_mode, realtime={"control_wall_seconds": 0., "ticks": 0})
            if evaluator.result["status"] == "running":
                env.finish("aborted", summary.get("stop_reason", "controller_stopped"))
                evaluator.result = {"status": "aborted", "reason": summary.get("stop_reason", "controller_stopped")}
            summary["task_outcome"] = evaluator.state()
            summary["status"] = "completed"
    except BaseException as exc:
        summary.update(status="error", error_type=type(exc).__name__)
        if env is not None:
            env.finish("error", type(exc).__name__)
        raise
    finally:
        if env is not None and hasattr(env, "evaluation_result"):
            summary["task_evaluation"] = env.evaluation_result
            summary["reward_valid"] = env.reward_result.value is not None
        try:
            if state is not None:
                from PIL import Image
                Image.fromarray(state["image"]).save(output / "final.png")
            summary["video"] = recorder.save()
        except BaseException as exc:
            summary.update(status="error", video_error=type(exc).__name__)
            raise
        finally:
            try:
                if env is not None:
                    env.close()
            finally:
                write_json(output / "report.json", summary)
    return summary
