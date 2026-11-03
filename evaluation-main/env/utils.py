import threading


def run_with_timeout(func, timeout_seconds, *args, **kwargs):
    error_holder = {}

    def target():
        try:
            func(*args, **kwargs)
        except Exception as exc:
            error_holder["error"] = exc

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(timeout_seconds)

    if worker.is_alive():
        raise TimeoutError(f"{func.__name__} timed out after {timeout_seconds}s")
    if "error" in error_holder:
        raise error_holder["error"]
