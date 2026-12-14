"""Launch the official MineStudio 1.16.5 engine with Java 8."""

from contextlib import contextmanager
import os
from pathlib import Path
import hashlib
import json
import shutil
import socket
import subprocess
import tempfile
import time


@contextmanager
def native_engine(java, directory, work, log_path, *, mod_probe=None):
    jar = (directory / 'engine/build/libs/mcprec-6.13.jar').resolve()
    if not jar.is_file():
        raise FileNotFoundError(jar)
    if mod_probe is not None:
        mods = work / 'mods'
        mods.mkdir()
        shutil.copyfile(mod_probe, mods / 'mcu-watcher.jar')
    with socket.socket() as reservation:
        reservation.bind(('127.0.0.1', 0))
        port = reservation.getsockname()[1]
    with log_path.open('w', encoding='utf-8') as engine_log:
        process = subprocess.Popen(
            [str(java), '-Djava.net.preferIPv4Stack=true', '-Xmx2G', '-jar', str(jar),
             f'--envPort={port}', '--gameDir=.'], cwd=work, stdin=subprocess.DEVNULL,
            stdout=engine_log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
        )
        try:
            deadline = time.monotonic() + 75
            while time.monotonic() < deadline and process.poll() is None:
                log = log_path.read_text(encoding='utf-8', errors='replace')
                if f'Start MalmoEnvServer on port {port}' in log and 'CLIENT enter state: DORMANT' in log:
                    yield port
                    return
                time.sleep(0.3)
            raise RuntimeError(f'MineStudio engine did not become ready. See {log_path}')
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if mod_probe is not None:
                staged = work / 'mods/mcu-watcher.jar'
                loaded = (work / 'mcu-watcher/events.jsonl').is_file()
                evidence = {'staged_in_mods': staged.is_file(), 'fabric_entrypoint_ran': loaded,
                            'sha256': hashlib.sha256(staged.read_bytes()).hexdigest()}
                log_path.with_name('fabric-probe.json').write_text(json.dumps(evidence, indent=2) + '\n', encoding='utf-8')


@contextmanager
def open_native_sim(java, engine_dir, log_path, *, mod_probe=None, callbacks=None, obs_size=(224, 224)):
    """Open an existing-engine connection, including on Windows."""
    engine_dir = Path(engine_dir).resolve()
    log_path = Path(log_path).resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MINESTUDIO_DIR', str(engine_dir))
    os.environ.setdefault('MALMO_MINECRAFT_OUTPUT_LOGDIR', str(log_path.parent))
    from minestudio.simulator import MinecraftSim
    from minestudio.simulator.minerl.env.malmo import MinecraftInstance

    with tempfile.TemporaryDirectory(prefix='watcher-', dir=engine_dir) as work:
        with native_engine(Path(java).resolve(), engine_dir, Path(work), log_path, mod_probe=mod_probe) as port:
            env = MinecraftSim(action_type='env', callbacks=callbacks or [], obs_size=obs_size, num_empty_frames=10)
            instance = MinecraftInstance(port=port, working_dir=work, existing=True)
            instance.launch(daemonize=True)
            instance.had_to_clean = False
            env.env.instances.append(instance)
            try:
                yield env
            finally:
                env.close()
