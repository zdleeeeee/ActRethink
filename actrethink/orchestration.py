"""Recoverable phase journal. Failed/incomplete mutations are never auto-replayed."""
from pathlib import Path
import time
from .storage import digest, freeze, read_json, write_json, exclusive

PHASES = ("diagnose", "course", "collect", "dataset", "train", "evaluate", "accept")


class LearningRound:
    def __init__(self, root, config):
        self.root = Path(root)
        freeze(self.root / "round.json", config)

    def reconcile(self, phase, result, evidence):
        """Explicitly recover a completed external mutation after checking its files."""
        with exclusive(self.root / ".runtime" / "round.lock"):
            self._reconcile(phase, result, evidence)

    def _reconcile(self, phase, result, evidence):
        import hashlib
        if phase not in PHASES or not evidence:
            raise ValueError("known phase and concrete artifact evidence required")
        path = self.root / f"{phase}.json"
        saved = read_json(path)
        if saved["status"] == "completed":
            raise ValueError("phase is already complete")
        verified = {}
        for filename, expected in evidence.items():
            artifact = Path(filename)
            actual = hashlib.sha256(artifact.read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"reconciliation evidence differs: {filename}")
            verified[str(artifact.resolve())] = actual
        write_json(path, {"status": "completed", "input_digest": saved["input_digest"],
                          "output": result, "reconciliation_evidence": verified})

    def run(self, handlers):
        with exclusive(self.root / ".runtime" / "round.lock"):
            return self._run(handlers)

    def _run(self, handlers):
        if set(handlers) != set(PHASES):
            raise ValueError("all learning-round handlers must be explicitly supplied")
        outputs = {}
        for phase in PHASES:
            path = self.root / f"{phase}.json"
            if path.exists():
                saved = read_json(path)
                if saved["input_digest"] != digest(outputs):
                    raise ValueError(f"upstream artifacts changed before {phase}")
                if saved["status"] != "completed":
                    raise RuntimeError(f"{phase} was interrupted; reconcile its artifacts before resuming")
                outputs[phase] = saved["output"]
                continue
            write_json(path, {"status": "running", "input_digest": digest(outputs)})
            started = time.monotonic()
            try:
                result = handlers[phase](dict(outputs))
            except BaseException as exc:
                write_json(path, {"status": "failed", "input_digest": digest(outputs),
                                  "error_type": type(exc).__name__})
                raise
            write_json(path, {"status": "completed", "input_digest": digest(outputs), "output": result,
                              "wall_seconds": time.monotonic() - started})
            outputs[phase] = result
        return outputs
