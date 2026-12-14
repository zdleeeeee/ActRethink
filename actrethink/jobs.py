"""External launcher boundary; argv only, no shell interpolation or hidden defaults."""
import os
from pathlib import Path
import subprocess
from .storage import freeze, read_json, write_json


def run_job(config, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("job directory exists; reconcile before resubmission")
    command = config["argv"]
    if not isinstance(command, list) or not command or any(not isinstance(v, str) for v in command):
        raise ValueError("external job requires an explicit argv list")
    if not Path(config["cwd"]).is_dir():
        raise ValueError("external job cwd does not exist")
    result_path = Path(config["result_file"])
    if not result_path.is_absolute():
        result_path = Path(config["cwd"]) / result_path
    if result_path.exists():
        raise FileExistsError("external job result already exists; refusing stale results")
    freeze(output / "job.json", config)
    environment = {**os.environ, **config.get("env", {})}
    with (output / "stdout.log").open("wb") as stdout, (output / "stderr.log").open("wb") as stderr:
        try:
            result = subprocess.run(command, cwd=config["cwd"], env=environment,
                    stdout=stdout, stderr=stderr, shell=False,
                    timeout=config.get("timeout_seconds"),
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        except BaseException as exc:
            write_json(output / "status.json", {"status": "interrupted", "error_type": type(exc).__name__})
            raise
    write_json(output / "status.json", {"status": "completed" if result.returncode == 0 else "failed",
                                         "exit_code": result.returncode})
    if result.returncode:
        raise RuntimeError(f"external job failed ({result.returncode}); inspect {output}")
    return read_json(result_path)
