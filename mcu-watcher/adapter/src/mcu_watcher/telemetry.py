"""Version 1 watcher events. This module requires only the Python standard library."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import uuid


class EventWriter:
    def __init__(self, file, backend, clock):
        self.file = Path(file) if file is not None else None
        self.session = str(uuid.uuid4())
        self.backend = backend
        self.clock = clock
        self.seq = 0
        if self.file:
            self.file.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event, **data):
        self.seq += 1
        row = {
            'schema': 1,
            'backend': self.backend,
            'session': self.session,
            'seq': self.seq,
            'at_utc': datetime.now(timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z'),
            'clock': self.clock,
            'event': event,
            **data,
        }
        if self.file:
            with self.file.open('a', encoding='utf-8') as writer:
                writer.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
        return row


def events(path, *, follow=False, interval=0.1):
    """Yield whole records, even when the producer appends a line in several writes."""
    path = Path(path)
    if follow:
        while not path.exists():
            time.sleep(interval)
    with path.open('rb') as reader:
        while True:
            mark = reader.tell()
            line = reader.readline()
            if line.endswith(b'\n'):
                row = json.loads(line)
                if row.get('schema') != 1:
                    raise ValueError(f'Unsupported watcher event schema {row.get("schema")}')
                yield row
            elif not follow:
                break
            else:
                reader.seek(mark)
                time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description='Read or follow MCU Watcher JSONL events')
    parser.add_argument('file', type=Path)
    parser.add_argument('--follow', action='store_true')
    parser.add_argument('--task', help='Only events for this task ID')
    args = parser.parse_args()
    try:
        for row in events(args.file, follow=args.follow):
            if args.task is None or args.task == row.get('task'):
                print(json.dumps(row, ensure_ascii=False), flush=True)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
