"""Unified manual/model runner for Cyberpunk story evaluations."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid

from eval.cyberpunk.model_client import (
    MODEL_PROVIDER_CHOICES,
    make_model_client,
    make_user_message,
)
from eval.cyberpunk.prompt import SYSTEM_PROMPT
from eval.cyberpunk.story_eval import load_story_suite
from eval.cyberpunk.utils import extract_action_string, parse_output, process_frame


DEFAULT_RESULT_PATH = "task_results/cyberpunk_story_eval.jsonl"
DEFAULT_EXECUTION_DIR = "execution_data/cyberpunk_story_eval"


def _write_jsonl(path, obj):
    if not path:
        return
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _session_id():
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"


def _base_result(scenario, controller, timeout_minutes, session_id):
    return {
        "scenario_id": scenario.id,
        "suite": scenario.suite,
        "controller": controller,
        "save_name": scenario.save_name,
        "prompt": scenario.prompt,
        "target": {
            "type": scenario.target_type,
            "quest_hash": scenario.quest_hash,
            "quest_title": scenario.quest_title,
            "segment": scenario.segment,
        },
        "success": None,
        "status": None,
        "outcome": None,
        "done": False,
        "elapsed_seconds": 0.0,
        "configured_timeout_seconds": timeout_minutes * 60.0,
        "reference_duration_minutes": scenario.reference_duration_minutes,
        "reference_kind": scenario.reference_kind,
        "steps": 0,
        "info": {},
        "matched_event": None,
        "last_relevant_event": None,
        "tracked_objective": None,
        "current_objective_hash": None,
        "current_objective_description": None,
        "error": None,
        "session_id": session_id,
        "timestamp": time.time(),
    }


def _finish_result(result, outcome, started_at, info=None, error=None):
    info = dict(info or {})
    tracked_objective = info.get("tracked_objective")
    result.update(
        {
            "success": outcome == "pass",
            "status": "SUCCESS" if outcome == "pass" else "FAIL",
            "outcome": outcome,
            "done": outcome == "pass",
            "elapsed_seconds": time.time() - started_at,
            "info": info,
            "matched_event": info.get("matched_event"),
            "last_relevant_event": info.get("latest_relevant_event"),
            "tracked_objective": tracked_objective,
            "current_objective_hash": (
                tracked_objective.get("hash") if tracked_objective else None
            ),
            "current_objective_description": (
                tracked_objective.get("description") if tracked_objective else None
            ),
            "error": error,
            "timestamp": time.time(),
        }
    )
    return result


def _tracked_objective_summary(bridge):
    try:
        response, snapshot = bridge.list_tracked_objective(wait=0.8)
    except Exception as exc:
        return {
            "hash": None,
            "description": None,
            "error": str(exc),
        }

    snapshot = snapshot or {}
    if isinstance(response, str) and response.startswith("ERROR"):
        return {
            "hash": None,
            "description": None,
            "error": response,
        }
    objective = snapshot.get("objective")
    tracked = snapshot.get("tracked")
    if not objective and (tracked or {}).get("class") == "gameJournalQuestObjective":
        objective = tracked
    objective = objective or {}
    quest = snapshot.get("quest") or {}
    return {
        "hash": objective.get("hash"),
        "description": (
            objective.get("description")
            or objective.get("title")
            or objective.get("title_raw")
        ),
        "state": objective.get("state"),
        "quest_hash": quest.get("hash"),
        "quest_title": quest.get("title") or quest.get("title_raw"),
        "response": response,
    }


def _finish_runtime_result(result, outcome, started_at, info, bridge):
    info = dict(info or {})
    if outcome != "pass":
        info["tracked_objective"] = _tracked_objective_summary(bridge)
    return _finish_result(result, outcome, started_at, info)


def run_scenario(
    scenario,
    controller="manual",
    timeout_minutes=None,
    result_path=DEFAULT_RESULT_PATH,
    model_provider="mock",
    capture="wgc",
    model_step_interval=0.2,
    conversation_window=5,
    verbose=False,
):
    timeout_minutes = float(timeout_minutes or scenario.timeout_minutes)
    session_id = _session_id()
    started_at = time.time()
    result = _base_result(scenario, controller, timeout_minutes, session_id)

    if sys.platform != "win32":
        result = _finish_result(
            result,
            "error",
            started_at,
            error="Cyberpunk evaluation requires native Windows Python",
        )
        _write_jsonl(result_path, result)
        return result

    try:
        if controller == "manual":
            result = _run_manual(scenario, result, timeout_minutes, verbose=verbose)
        else:
            result = _run_model(
                scenario,
                result,
                timeout_minutes,
                model_provider=model_provider,
                capture=capture,
                model_step_interval=model_step_interval,
                conversation_window=conversation_window,
                verbose=verbose,
            )
    except KeyboardInterrupt:
        result = _finish_result(result, "aborted", started_at, result.get("info"))
    except Exception as exc:
        result = _finish_result(
            result, "error", started_at, result.get("info"), error=str(exc)
        )

    _write_jsonl(result_path, result)
    return result


def _run_manual(scenario, result, timeout_minutes, verbose=False):
    from env.cyberpunk.cyberpunk_env import CyberpunkEnv
    from env.cyberpunk.tasks.story_quest import StoryQuest

    task = StoryQuest(scenario=scenario)
    env = None
    started_at = time.time()
    deadline = started_at + timeout_minutes * 60.0
    info = {}
    try:
        env = CyberpunkEnv(
            capture="none",
            enable_input=False,
            pause_waiting=False,
            action_duration=scenario.poll_interval_seconds,
        )
        env.reset(task)
        print(
            f"READY {scenario.id} | target={scenario.quest_title} "
            f"| reference={scenario.reference_duration_minutes}m "
            f"| timeout={timeout_minutes:g}m",
            flush=True,
        )
        last_status = 0.0
        while True:
            state = env.bridge.read_state(max_age=3.0)
            events, env.event_offset = env.bridge.read_events_since(env.event_offset)
            done, info = task.auto_finish(events, state=state)
            result["steps"] += 1

            if done:
                return _finish_runtime_result(result, "pass", started_at, info, env.bridge)
            if info.get("quest_failed"):
                return _finish_runtime_result(
                    result, "quest_failed", started_at, info, env.bridge
                )
            if info.get("died"):
                return _finish_runtime_result(result, "died", started_at, info, env.bridge)
            if time.time() >= deadline:
                return _finish_runtime_result(
                    result, "timeout", started_at, info, env.bridge
                )

            if verbose and time.time() - last_status >= 10.0:
                remaining = max(deadline - time.time(), 0.0)
                print(
                    f"WAIT {scenario.id} | remaining={remaining:.0f}s "
                    f"| active_seen={info.get('target_seen_active')}",
                    flush=True,
                )
                last_status = time.time()
            time.sleep(scenario.poll_interval_seconds)
    finally:
        if env is not None:
            env.close()


def _run_model(
    scenario,
    result,
    timeout_minutes,
    model_provider,
    capture,
    model_step_interval,
    conversation_window,
    verbose=False,
):
    from env.const_var import NUM_CHUNK
    from env.cyberpunk.cyberpunk_env import CyberpunkEnv
    from env.cyberpunk.tasks.story_quest import StoryQuest

    if model_step_interval <= 0:
        raise ValueError("--model-step-interval must be positive")
    if conversation_window < 0:
        raise ValueError("--conversation-window must be >= 0")

    client = make_model_client(model_provider)
    task = StoryQuest(scenario=scenario)
    env = None
    started_at = time.time()
    deadline = started_at + timeout_minutes * 60.0
    info = {}
    execution_path = os.path.join(DEFAULT_EXECUTION_DIR, f"{result['session_id']}.jsonl")
    result["model_provider"] = model_provider
    result["capture"] = capture
    result["execution_data_path"] = execution_path
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT.replace("<thinking_mode>", "Instant").replace(
                "<instruction>", scenario.prompt
            ),
        }
    ]
    history = []

    try:
        env = CyberpunkEnv(
            capture=capture,
            enable_input=True,
            pause_waiting=False,
            action_duration=model_step_interval / NUM_CHUNK,
        )
        obs = env.reset(task)
        while True:
            if time.time() >= deadline:
                return _finish_runtime_result(
                    result, "timeout", started_at, info, env.bridge
                )

            processed_frame = process_frame(obs)
            user_message = make_user_message(processed_frame, scenario.prompt)
            raw_response = client.complete(
                processed_frame=processed_frame,
                instruction=scenario.prompt,
                messages=messages + history,
                user_message=user_message,
            )
            thought, action = parse_output(raw_response)
            obs, _reward, done, truncated, info = env.step(action, thought=thought)
            result["steps"] += 1

            _write_jsonl(
                execution_path,
                {
                    "session_id": result["session_id"],
                    "scenario_id": scenario.id,
                    "step": result["steps"],
                    "timestamp": time.time(),
                    "input": {
                        "instruction": scenario.prompt,
                        "screenshot_base64": processed_frame,
                        "request": getattr(client, "last_request", None),
                    },
                    "output": {
                        "response": getattr(client, "last_response", None),
                        "raw_response": raw_response,
                        "action_string": extract_action_string(raw_response),
                        "thought": thought,
                        "info": info,
                        "done": done,
                        "truncated": truncated,
                    },
                },
            )

            history.extend(
                [user_message, {"role": "assistant", "content": raw_response}]
            )
            max_messages = conversation_window * 2
            if max_messages == 0:
                history.clear()
            elif len(history) > max_messages:
                del history[:-max_messages]

            if verbose:
                print(
                    f"STEP {result['steps']} | done={done} truncated={truncated} "
                    f"| info={info}",
                    flush=True,
                )
            if done:
                return _finish_runtime_result(result, "pass", started_at, info, env.bridge)
            if info.get("quest_failed"):
                return _finish_runtime_result(
                    result, "quest_failed", started_at, info, env.bridge
                )
            if info.get("died"):
                return _finish_runtime_result(result, "died", started_at, info, env.bridge)
            if truncated:
                return _finish_runtime_result(
                    result, "timeout", started_at, info, env.bridge
                )
    finally:
        if env is not None:
            env.close()


def _print_scenarios(suite, as_json=False):
    rows = [scenario.to_dict() for scenario in suite.scenarios]
    if as_json:
        print(json.dumps({"suite": suite.name, "scenarios": rows}, ensure_ascii=False, indent=2))
        return
    print(f"suite={suite.name} scenarios={len(rows)} config={suite.config_path}")
    for scenario in suite.scenarios:
        reference = (
            f"{scenario.reference_duration_minutes:g}m"
            if scenario.reference_duration_minutes is not None
            else "-"
        )
        print(
            f"{scenario.id}\t{'enabled' if scenario.enabled else 'disabled'}\t"
            f"{scenario.save_name}\t{scenario.quest_title}\t"
            f"reference={reference}\ttimeout={scenario.timeout_minutes:g}m"
        )


def _select_scenarios(
    suite,
    task_id=None,
    include_disabled=False,
    continue_from_task=False,
):
    if task_id:
        scenario = suite.get(task_id)
        if not scenario.enabled and not include_disabled:
            raise ValueError(
                f"Scenario {scenario.id} is disabled; use --include-disabled to run it"
            )
        if not continue_from_task:
            return [scenario]
        start_index = suite.scenarios.index(scenario)
        return [
            item
            for item in suite.scenarios[start_index:]
            if item.enabled or include_disabled
        ]
    return [
        scenario
        for scenario in suite.scenarios
        if scenario.enabled or include_disabled
    ]


def _make_parser():
    parser = argparse.ArgumentParser(description="Run Cyberpunk story evaluations")
    parser.add_argument("--config", default=None, help="Story suite YAML path")
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="List configured scenarios")
    list_parser.add_argument("--suite", default="story32")
    list_parser.add_argument("--json", action="store_true")

    run_parser = subparsers.add_parser("run", help="Run one scenario or a suite")
    selection = run_parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--task", help="Exact scenario ID")
    selection.add_argument("--suite", help="Run every scenario in the suite")
    run_parser.add_argument(
        "--controller", choices=["manual", "model"], default="manual"
    )
    run_parser.add_argument("--timeout-minutes", type=float, default=None)
    run_parser.add_argument("--result-path", nargs="?", const="", default=DEFAULT_RESULT_PATH)
    run_parser.add_argument(
        "--model-provider", choices=MODEL_PROVIDER_CHOICES, default="mock"
    )
    run_parser.add_argument("--capture", choices=["none", "dxcam", "wgc"], default="wgc")
    run_parser.add_argument("--model-step-interval", type=float, default=0.2)
    run_parser.add_argument("--conversation-window", type=int, default=5)
    run_parser.add_argument(
        "--include-disabled",
        action="store_true",
        help="Include enabled: false scenarios in a suite or explicit task run.",
    )
    run_parser.add_argument(
        "--continue",
        dest="continue_run",
        action="store_true",
        help="With --task, continue through later enabled scenarios in config order.",
    )
    run_parser.add_argument("--verbose", action="store_true")
    return parser


def _configure_utf8_output():
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            reconfigure(encoding="utf-8", errors="replace")


def main():
    _configure_utf8_output()
    args = _make_parser().parse_args()
    suite = load_story_suite(args.config, validate_saves=True)
    requested_suite = getattr(args, "suite", None)
    if requested_suite and requested_suite != suite.name:
        raise ValueError(
            f"Config defines suite {suite.name!r}, not {requested_suite!r}"
        )

    if args.command == "list":
        _print_scenarios(suite, as_json=args.json)
        return

    if args.timeout_minutes is not None and args.timeout_minutes <= 0:
        raise ValueError("--timeout-minutes must be positive")
    if args.continue_run and not args.task:
        raise ValueError("--continue requires --task")
    scenarios = _select_scenarios(
        suite,
        task_id=args.task,
        include_disabled=args.include_disabled,
        continue_from_task=args.continue_run,
    )
    results = []
    for scenario in scenarios:
        result = run_scenario(
            scenario,
            controller=args.controller,
            timeout_minutes=args.timeout_minutes,
            result_path=args.result_path,
            model_provider=args.model_provider,
            capture=args.capture,
            model_step_interval=args.model_step_interval,
            conversation_window=args.conversation_window,
            verbose=args.verbose,
        )
        results.append(result)
        print(
            f"RESULT {result['scenario_id']}: {result['status']} "
            f"(outcome={result['outcome']}, elapsed={result['elapsed_seconds']:.1f}s)",
            flush=True,
        )
        if not result["success"]:
            print(
                "TRACKED_OBJECTIVE "
                f"hash={result['current_objective_hash']} "
                f"description={result['current_objective_description']!r}",
                flush=True,
            )
        print(
            json.dumps(
                {
                    "scenario_id": result["scenario_id"],
                    "success": result["success"],
                    "status": result["status"],
                    "outcome": result["outcome"],
                    "elapsed_seconds": result["elapsed_seconds"],
                    "current_objective_hash": result["current_objective_hash"],
                    "current_objective_description": result[
                        "current_objective_description"
                    ],
                    "error": result["error"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if result["outcome"] in {"aborted", "error"}:
            break

    print(
        json.dumps(
            {
                "suite": suite.name,
                "controller": args.controller,
                "result_count": len(results),
                "success_count": sum(result["success"] for result in results),
                "fail_count": sum(not result["success"] for result in results),
                "outcomes": {
                    outcome: sum(result["outcome"] == outcome for result in results)
                    for outcome in sorted({result["outcome"] for result in results})
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
