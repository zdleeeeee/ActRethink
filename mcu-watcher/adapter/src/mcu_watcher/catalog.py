"""Export authored task definitions without requiring Minecraft or the MCU clone."""

import argparse
import json
from pathlib import Path
import re

from .catalog_tasks import TASKS


FAMILIES = {'craft': '制作与加工', 'make': '世界内建造与操作', 'combat': '战斗与实体交互',
            'mine': '采掘与采集', 'explore': '移动与发现'}
SCOPES = {'objective': '可量化', 'bounded': '可量化 · 局部规格', 'partial': '部分可量化'}
CAPABILITIES = {
    'inventory', 'equipment', 'stat', 'menu', 'slot', 'block', 'shape', 'coverage', 'near', 'region',
    'ray_block', 'entity', 'player', 'using', 'world_time', 'light', 'biome', 'can_harvest', 'nearby', 'event', 'any',
}
EVENTS = {
    'break', 'harvest', 'pickup', 'place', 'spawn', 'damage', 'death', 'shield_block', 'use_block',
    'craft', 'take_slot', 'consume', 'drop', 'fluid_reaction', 'shear', 'sleep',
}
def descendants(checks):
    for condition in checks:
        yield condition
        if condition['kind'] == 'any':
            yield from descendants(condition['checks'])


def validate_specs(tasks=TASKS):
    id_pattern = re.compile(r'[a-z][a-z0-9_]*')
    ids = set()
    for task in tasks:
        if not id_pattern.fullmatch(task['id']) or task['id'] in ids:
            raise ValueError(f'Invalid or repeated watcher: {task["id"]}')
        ids.add(task['id'])
        if task['family'] not in FAMILIES or task['scope'] not in SCOPES or not task['steps']:
            raise ValueError(f'Invalid watcher metadata: {task["id"]}')
        bindings = set()
        steps = set()
        for step in task['steps']:
            if not id_pattern.fullmatch(step['id']) or step['id'] in steps or not step['checks'] or step['hold'] < 1:
                raise ValueError(f'Invalid step: {task["id"]}/{step["id"]}')
            steps.add(step['id'])
            for condition in descendants(step['checks']):
                if condition['kind'] not in CAPABILITIES:
                    raise ValueError(f'Unknown capability: {condition["kind"]}')
                if condition['kind'] == 'event' and condition['event'] not in EVENTS:
                    raise ValueError(f'Unknown event: {condition["event"]}')
                for variable in condition.get('linked', {}).values():
                    if variable not in bindings:
                        raise ValueError(f'Unbound event reference {task["id"]}/{step["id"]}/{variable}')
                bindings.update(condition.get('capture', {}).values())
    return ids


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def resource(path, *, tasks=TASKS):
    validate_specs(tasks)
    write_json(path, {'schema': 1, 'minecraft': '26.3', 'tasks': tasks})



def main():
    parser = argparse.ArgumentParser(description="Export or check the built-in MCU Watcher task data")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path)
    group.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.output is not None:
        resource(args.output)
        print(f"Wrote {len(TASKS)} tasks to {args.output}")
    else:
        validate_specs()
        expected = {"schema": 1, "minecraft": "26.3", "tasks": TASKS}
        actual = json.loads(args.check.read_text(encoding="utf-8"))
        if actual != json.loads(json.dumps(expected)):
            raise SystemExit(f"{args.check} is stale. Regenerate it with --output.")
        print(f"Verified {len(TASKS)} built-in task definitions")


if __name__ == "__main__":
    main()
