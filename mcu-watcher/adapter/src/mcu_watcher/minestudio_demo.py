"""Run six published Watcher profiles on the unmodified MineStudio engine."""

import argparse
import json
from pathlib import Path

from .minestudio import SCENARIOS, step_actions, watcher_callbacks
from .native import open_native_sim
from .telemetry import events


SCRIPTS = {
    'throw_a_snowball': (('use', 6),),
    'lay_carpet': (('use', 6),),
    'make_fire_with_flint_and_steel': (('use', 6),),
    'collect_dirt': (('attack', 24), ('forward', 16)),
    'mine_iron_ore': (('attack', 38), ('forward', 16)),
    'plant_wheats': (
        ('use', 6), ('', 4), ('hotbar.2', 2), ('', 2), ('use', 6), ('', 4),
        ('hotbar.3', 2), ('', 2), ('use', 32), ('', 4), ('attack', 8), ('forward', 16),
    ),
}


def actions(env, script):
    for key, length in script:
        for _ in range(length):
            action = env.noop_action()
            if key:
                action[key] = 1
            yield action


def exercise(env, task, log, *, negative=False):
    env.callbacks = watcher_callbacks(task, log=log)
    _, info = env.reset()
    for _, _, terminated, truncated, info in step_actions(env, actions(env, (('', 60),))):
        if info['watcher']['status'] != 'preparing':
            break
    script = (('hotbar.1', 1), ('', 2))
    if not negative:
        script += (*SCRIPTS[task], ('', 12))
    else:
        script += (('', 24),)
    for _, _, terminated, truncated, info in step_actions(env, actions(env, script)):
        if info['watcher']['status'] in ('passed', 'failed') or terminated or truncated:
            break
    status = info['watcher']
    if negative:
        assert status['status'] == 'running' and 'throw' not in status['completed'], status
    else:
        assert status['status'] == 'passed', (status, info.get('voxels'), info.get('player_pos'))
    rows = list(events(log))
    splits = [row for row in rows if row['event'] == 'split']
    assert [row['goal'] for row in splits] == status['completed']
    return {**status, 'negative': negative, 'splits': [
        {'goal': row['goal'], 'tick': row['elapsed_ticks'], 'proof': row['proof']} for row in splits
    ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--java', type=Path, required=True, help='Existing 64-bit Java 8 executable')
    parser.add_argument('--engine-dir', type=Path, required=True, help='MineStudio engine installation directory')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--task', choices=sorted(SCENARIOS), action='append')
    parser.add_argument('--probe-fabric', type=Path, help='Also stage the modern Fabric JAR in this isolated engine')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    with open_native_sim(args.java, args.engine_dir, args.out / 'engine.log', mod_probe=args.probe_fabric) as env:
        for task in args.task or SCRIPTS:
            result = exercise(env, task, args.out / f'{task}.jsonl')
            results.append(result)
            print(f'{task} passed with {len(result["splits"])} timed checkpoints', flush=True)
        control = exercise(env, 'throw_a_snowball', args.out / 'control.jsonl', negative=True)
        print('Idle snowball control rejected', flush=True)
    report = {'backend': 'minestudio-1.16.5', 'tests': results, 'negative_control': control}
    (args.out / 'results.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
