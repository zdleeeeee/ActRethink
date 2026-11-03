import json
import os
import time


class EventLog:
    """Offset-based reader for the CET mod's JSONL event stream."""

    def __init__(self, path, normalizer=None):
        self.path = path
        self.normalizer = normalizer or (lambda event: event)

    def ensure_exists(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        for attempt in range(5):
            try:
                with open(self.path, "a", encoding="utf-8"):
                    pass
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.025)

    def clear(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        for attempt in range(5):
            try:
                with open(self.path, "w", encoding="utf-8"):
                    pass
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.025)

    def size(self):
        for attempt in range(5):
            try:
                return os.path.getsize(self.path)
            except FileNotFoundError:
                return 0
            except PermissionError:
                if attempt == 4:
                    return 0
                time.sleep(0.025)
        return 0

    def read_since(self, offset=0):
        """Return (events, new_offset), leaving partial trailing lines unread."""
        self.ensure_exists()
        file_size = self.size()
        if offset is None or offset < 0 or offset > file_size:
            offset = 0

        events = []
        new_offset = offset
        for attempt in range(5):
            try:
                with open(self.path, "rb") as f:
                    f.seek(offset)
                    while True:
                        line_start = f.tell()
                        raw_line = f.readline()
                        if not raw_line:
                            new_offset = f.tell()
                            break
                        if not raw_line.endswith(b"\n"):
                            new_offset = line_start
                            break
                        line = raw_line.decode("utf-8", errors="replace")
                        try:
                            events.append(self.normalizer(json.loads(line)))
                        except json.JSONDecodeError:
                            pass
                        new_offset = f.tell()
                break
            except PermissionError:
                if attempt == 4:
                    return [], offset
                time.sleep(0.025)

        return events, new_offset

    def tail(self, poll_interval=0.1):
        """Yield normalized events appended after tail starts."""
        offset = self.size()
        while True:
            events, offset = self.read_since(offset)
            if events:
                for event in events:
                    yield event
            else:
                time.sleep(poll_interval)
