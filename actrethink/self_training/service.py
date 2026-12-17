"""Explicit lifecycle for a single owned inference process, never shared services."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.request
from urllib.parse import urlparse
from ..storage import freeze, write_json


class WindowsProcessJob:
    """Kernel-owned descendant boundary; closing the job kills only its members."""
    def __init__(self, process):
        import ctypes
        from ctypes import wintypes
        class Limits(ctypes.Structure):
            _fields_ = [('PerProcessUserTimeLimit', ctypes.c_int64),
                        ('PerJobUserTimeLimit', ctypes.c_int64), ('LimitFlags', wintypes.DWORD),
                        ('MinimumWorkingSetSize', ctypes.c_size_t), ('MaximumWorkingSetSize', ctypes.c_size_t),
                        ('ActiveProcessLimit', wintypes.DWORD), ('Affinity', ctypes.c_size_t),
                        ('PriorityClass', wintypes.DWORD), ('SchedulingClass', wintypes.DWORD)]
        class IO(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in
                        ('ReadOperationCount', 'WriteOperationCount', 'OtherOperationCount',
                         'ReadTransferCount', 'WriteTransferCount', 'OtherTransferCount')]
        class Extended(ctypes.Structure):
            _fields_ = [('BasicLimitInformation', Limits), ('IoInfo', IO),
                        ('ProcessMemoryLimit', ctypes.c_size_t), ('JobMemoryLimit', ctypes.c_size_t),
                        ('PeakProcessMemoryUsed', ctypes.c_size_t), ('PeakJobMemoryUsed', ctypes.c_size_t)]
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel, self.handle = kernel, kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = Extended()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if (not kernel.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits))
                or not kernel.AssignProcessToJobObject(self.handle, int(process._handle))):
            error = ctypes.get_last_error()
            self.close()
            raise ctypes.WinError(error)

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


def validate_service(config):
    required = {'argv', 'cwd', 'env', 'health_url', 'api_url', 'startup_seconds',
                'poll_seconds', 'request_seconds', 'shutdown_seconds', 'health_matches'}
    if required - config.keys():
        raise ValueError(f'missing service settings: {sorted(required - config.keys())}')
    if not config['argv'] or not all(isinstance(v, str) for v in config['argv']):
        raise ValueError('explicit service argv required')
    if not isinstance(config['env'], dict) or not all(isinstance(v, str) for v in config['env'].values()):
        raise ValueError('service environment values must be strings')
    if not isinstance(config['health_matches'], dict):
        raise ValueError('explicit health capability mapping required')
    if not Path(config['cwd']).is_dir():
        raise ValueError('service cwd does not exist')
    import math
    for name in ('startup_seconds', 'poll_seconds', 'request_seconds', 'shutdown_seconds'):
        if type(config[name]) not in (int, float) or not math.isfinite(config[name]) or config[name] <= 0:
            raise ValueError(f'explicit positive service {name} required')
    for name in ('health_url', 'api_url'):
        url = urlparse(config[name])
        if url.scheme != 'http' or url.hostname not in ('127.0.0.1', 'localhost', '::1'):
            raise ValueError('owned service must use a local HTTP endpoint')
    if urlparse(config['api_url']).netloc != urlparse(config['health_url']).netloc:
        raise ValueError('health and inference must identify the same service')


class OwnedService:
    def __init__(self, config, model, output):
        validate_service(config)
        self.config, self.model, self.output = config, str(Path(model).resolve()), Path(output)
        self.process = None
        self.job = None

    def __enter__(self):
        config = self.config
        endpoint = urlparse(config['health_url'])
        with socket.socket(socket.AF_INET6 if endpoint.hostname == '::1' else socket.AF_INET) as probe:
            probe.settimeout(config['request_seconds'])
            if probe.connect_ex((endpoint.hostname, endpoint.port or 80)) == 0:
                raise RuntimeError('service port already occupied; no existing process will be touched')
        freeze(self.output / 'service.json', {'config': config, 'model': self.model})
        if (self.output / 'owner.json').exists():
            raise RuntimeError('prior service owner requires inspection; refusing automatic restart')
        expand = lambda value: value.replace('{model}', self.model)
        environment = {**os.environ, **{k: expand(v) for k, v in config['env'].items()}}
        self.stdout = (self.output / 'stdout.log').open('wb')
        self.stderr = (self.output / 'stderr.log').open('wb')
        try:
            options = ({'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt'
                       else {'start_new_session': True})
            self.process = subprocess.Popen([expand(v) for v in config['argv']], cwd=config['cwd'],
                    env=environment, stdout=self.stdout, stderr=self.stderr, **options)
            if os.name == 'nt':
                self.job = WindowsProcessJob(self.process)
            write_json(self.output / 'owner.json', {'pid': self.process.pid, 'model': self.model})
            deadline = time.monotonic() + config['startup_seconds']
            while True:
                if self.process.poll() is not None:
                    raise RuntimeError('owned service exited before readiness; inspect stderr.log')
                try:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError('owned service startup budget exhausted')
                    with urllib.request.urlopen(config['health_url'],
                            timeout=min(config['request_seconds'], remaining)) as response:
                        health = json.load(response)
                except (OSError, ValueError):
                    if time.monotonic() >= deadline:
                        raise TimeoutError('owned service startup budget exhausted') from None
                    time.sleep(min(config['poll_seconds'], max(0, deadline - time.monotonic())))
                    continue
                if Path(health.get('model_path', '')).resolve() != Path(self.model):
                    raise RuntimeError('service checkpoint identity mismatch')
                if health.get('training_context_export') is not True:
                    raise RuntimeError('service lacks verified context export')
                if any(health.get(k) != v for k, v in config['health_matches'].items()):
                    raise RuntimeError('service capabilities differ from declared configuration')
                write_json(self.output / 'ready.json', health)
                return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *args):
        try:
            if self.process is not None:
                if self.process.poll() is None:
                    if os.name == 'nt':
                        self.process.terminate()
                    else:
                        os.killpg(self.process.pid, signal.SIGTERM)
                    try:
                        self.process.wait(timeout=self.config['shutdown_seconds'])
                    except subprocess.TimeoutExpired:
                        if os.name == 'nt':
                            self.process.kill()
                        else:
                            os.killpg(self.process.pid, signal.SIGKILL)
                        self.process.wait()
                write_json(self.output / 'closed.json', {'pid': self.process.pid,
                           'exit_code': self.process.returncode})
        finally:
            if self.job is not None:
                self.job.close()
            elif self.process is not None and os.name != 'nt':
                # The leader may exit before a child; its isolated process group
                # still belongs to this service invocation.
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            self.stdout.close()
            self.stderr.close()

    @contextmanager
    def client_environment(self):
        """Legacy HTTP client reads its URL from the environment; run is serial."""
        old = os.environ.get('MODEL_API_URL')
        os.environ['MODEL_API_URL'] = self.config['api_url']
        try:
            yield
        finally:
            if old is None:
                os.environ.pop('MODEL_API_URL', None)
            else:
                os.environ['MODEL_API_URL'] = old
