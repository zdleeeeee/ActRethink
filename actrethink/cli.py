"""Small CLI: explicit inputs, no implicit experiments or background processes."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from .storage import read_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("collect", "train", "round", "job", "course-check", "evaluate", "self-train"):
        command = sub.add_parser(name)
        command.add_argument("config", type=Path)
        if name in ("collect", "round", "job", "evaluate", "self-train"):
            command.add_argument("--output", type=Path, required=True)
    command = sub.add_parser("export")
    command.add_argument("episode", type=Path)
    command.add_argument("review", type=Path)
    command.add_argument("--output", type=Path, required=True)
    command = sub.add_parser("merge")
    command.add_argument("artifact", type=Path)
    command.add_argument("--output", type=Path, required=True)
    command = sub.add_parser("review")
    command.add_argument("config", type=Path)
    command.add_argument("video", type=Path)
    command.add_argument("--instruction", required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--replay", action="store_true")
    command = sub.add_parser("checkpoint-check")
    command.add_argument("path", type=Path)
    command = sub.add_parser("relabel")
    command.add_argument("facts", type=Path)
    command.add_argument("evaluation", type=Path)
    command.add_argument("reward", type=Path)
    command.add_argument("--output", type=Path, required=True)
    command = sub.add_parser("reconcile")
    command.add_argument("round_dir", type=Path)
    command.add_argument("phase")
    command.add_argument("result", type=Path)
    command.add_argument("evidence", type=Path, help="JSON mapping artifact paths to SHA256")
    command = sub.add_parser('self-train-reconcile')
    command.add_argument('run_dir', type=Path)
    command.add_argument('phase')
    command.add_argument('result', type=Path)
    command.add_argument('evidence', type=Path)
    args = parser.parse_args(argv)
    if args.command == 'self-train':
        from .self_training.runner import run
        result = run(read_json(args.config), args.output)
    elif args.command == 'self-train-reconcile':
        from .self_training.runner import reconcile
        reconcile(args.run_dir, args.phase, read_json(args.result), read_json(args.evidence))
        result = {'reconciled': args.phase}
    elif args.command == "collect":
        from .rollouts import collect
        result = collect(read_json(args.config), args.output)
    elif args.command == "train":
        from .training.lora import LoRABackend
        result = asdict(LoRABackend().train(read_json(args.config)))
    elif args.command == "merge":
        from .core import ModelArtifact
        from .training.lora import merge_adapter
        result = asdict(merge_adapter(ModelArtifact(**read_json(args.artifact)), args.output))
    elif args.command == "checkpoint-check":
        from .training.lora import inspect_checkpoint
        result = inspect_checkpoint(args.path)
    elif args.command == "relabel":
        from .relabel import relabel
        result = relabel(args.facts, read_json(args.evaluation), read_json(args.reward), args.output)
    elif args.command == "export":
        from .datasets import export_reviewed
        result = {"samples": len(export_reviewed(args.episode, read_json(args.review), args.output))}
    elif args.command == "course-check":
        from .curricula import validate_course
        result = validate_course(read_json(args.config))
    elif args.command == "review":
        from .teachers import Teacher
        result = Teacher(read_json(args.config)).review(args.video, args.instruction, args.output,
                                                        replay=args.replay)
    elif args.command == "job":
        from .jobs import run_job
        result = run_job(read_json(args.config), args.output)
    elif args.command == "evaluate":
        from .evaluation import evaluate_suite
        result = evaluate_suite(read_json(args.config), args.output)
    elif args.command == "reconcile":
        from .orchestration import LearningRound
        LearningRound(args.round_dir, read_json(args.round_dir / "round.json")).reconcile(
            args.phase, read_json(args.result), read_json(args.evidence))
        result = {"reconciled": args.phase}
    else:
        from .workflow import run_round
        result = run_round(read_json(args.config), args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
