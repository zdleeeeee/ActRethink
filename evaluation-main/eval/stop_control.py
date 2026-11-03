"""Shared global stop scope for game evaluation entry points."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import wraps

from eval.general_game.runtime import StopController


_scope = ContextVar('evaluation_stop_scope', default=None)


def current_stop():
    scope = _scope.get()
    return scope[0] if scope else None


def register_cleanup(callback):
    scope = _scope.get()
    if scope:
        scope[1].callback(callback)


def stoppable_evaluation(function):
    @wraps(function)
    def run(*args, **kwargs):
        if current_stop() is not None:
            return function(*args, **kwargs)
        with StopController() as stop, ExitStack() as cleanup:
            token = _scope.set((stop, cleanup))
            print('Press Ctrl+F12 anywhere to stop (Ctrl+C also works in the terminal).', flush=True)
            try:
                return function(*args, **kwargs)
            except KeyboardInterrupt:
                print('Evaluation stopped.', flush=True)
            finally:
                stop.event.set()
                try:
                    cleanup.close()
                finally:
                    _scope.reset(token)
    return run


class StoppableModel:
    """Keep every per-task reset; only HTTP work runs in a daemon thread."""
    def __init__(self, client, stop):
        self.client, self.stop = client, stop

    def __getattr__(self, name):
        value = getattr(self.client, name)
        if name in {'reset', 'complete', 'check_server_config'}:
            return lambda *args, **kwargs: self.stop.call(value, *args, **kwargs)
        return value


@contextmanager
def stopping_executor(*args, **kwargs):
    executor = ThreadPoolExecutor(*args, **kwargs)
    try:
        yield executor
    except BaseException:
        stop = current_stop()
        if stop:
            stop.event.set()
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
