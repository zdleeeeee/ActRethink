"""Watcher checkpoints over MineStudio 1.1.6 observations and env actions."""

from dataclasses import dataclass, field
from math import dist, floor
import time

from .telemetry import EventWriter


VOXEL_RANGE = (-3, 3, -2, 2, -3, 3)
TARGET = (0, 81, 2)
PAD = (0, 80, 2)


def game_id(name):
    return str(name).removeprefix('minecraft:')


def check(kind, **fields):
    return {'kind': kind, **fields}


def have(item, amount=1):
    return check('inventory', item=item, minimum=amount)


def equipped(item):
    return check('equipment', item=item, slot='mainhand')


def delta(field, item, amount=1):
    return check('delta', field=field, item=item, minimum=amount)


def block(pos, name):
    return check('block', pos=tuple(pos), item=name)


@dataclass(frozen=True)
class Goal:
    id: str
    label: str
    checks: tuple[dict, ...]


@dataclass(frozen=True)
class Scenario:
    id: str
    pitch: int
    loadout: str
    setup: tuple[str, ...]
    ready: tuple[dict, ...]
    goals: tuple[Goal, ...]
    timeout_steps: int = 1000

    def commands(self):
        return [
            '/gamerule sendCommandFeedback false',
            '/tp @s 0.5 86 0 0 0', '/gamerule doMobSpawning false',
            '/clear @s', '/fill -5 81 -5 5 86 8 minecraft:air',
            '/fill -5 80 -5 5 80 8 minecraft:smooth_stone',
            '/weather clear', '/time set day',
            f'/replaceitem entity @s hotbar.0 minecraft:{self.loadout}',
            *self.setup,
            f'/tp @s 0.5 81 0 0 {self.pitch}',
        ]


def goal(id, label, *checks):
    return Goal(id, label, checks)


def harvest(id, material, tool, drop):
    return Scenario(id, 25, f'{tool} 1', (f'/setblock 0 81 2 minecraft:{material}',), (block(TARGET, material),), (
        goal('locate', 'Reach the marked block', check('near', pos=TARGET, maximum=3), block(TARGET, material)),
        goal('tool', 'Use the supplied tool', equipped(tool)),
        goal('break', 'Break the marked block', delta('mine_block', material), block(TARGET, 'air')),
        goal('pickup', 'Pick up its product', delta('pickup', drop), delta('inventory', drop)),
    ))


SCENARIOS = {item.id: item for item in (
    Scenario('throw_a_snowball', 0, 'snowball 16', (), (), (
        goal('equip', 'Hold a snowball', equipped('snowball')),
        goal('throw', 'Use a snowball', delta('use_item', 'snowball')),
        goal('consumed', 'Confirm the snowball left the inventory', delta('inventory', 'snowball', -1)),
    )),
    Scenario('lay_carpet', 34, 'white_carpet 1', ('/setblock 0 80 2 minecraft:gold_block',),
             (block(PAD, 'gold_block'), block(TARGET, 'air')), (
        goal('equip', 'Hold the white carpet', equipped('white_carpet')),
        goal('locate', 'Reach the marked pad', check('near', pos=PAD, maximum=3), block(PAD, 'gold_block')),
        goal('cover', 'Cover the marked pad', block(TARGET, 'white_carpet'), delta('inventory', 'white_carpet', -1)),
    )),
    Scenario('make_fire_with_flint_and_steel', 34, 'flint_and_steel 1', ('/setblock 0 80 2 minecraft:netherrack',),
             (block(PAD, 'netherrack'), block(TARGET, 'air')), (
        goal('equip', 'Hold flint and steel', equipped('flint_and_steel')),
        goal('ignite', 'Use the igniter by the marker', delta('use_item', 'flint_and_steel')),
        goal('fire', 'See fire at the target coordinate', block(TARGET, 'fire')),
    )),
    harvest('collect_dirt', 'dirt', 'wooden_shovel', 'dirt'),
    harvest('mine_iron_ore', 'iron_ore', 'stone_pickaxe', 'iron_ore'),
    Scenario('plant_wheats', 34, 'iron_hoe 1', (
        '/setblock 0 80 2 minecraft:dirt', '/setblock 1 79 2 minecraft:smooth_stone',
        '/setblock 1 80 2 minecraft:water',
        '/replaceitem entity @s hotbar.1 minecraft:wheat_seeds 16',
        '/replaceitem entity @s hotbar.2 minecraft:bone_meal 16',
    ), (block(PAD, 'dirt'), block(TARGET, 'air')), (
        goal('till', 'Till the marked dirt', block(PAD, 'farmland')),
        goal('plant', 'Sow next to water', block(TARGET, 'wheat'), block((1, 80, 2), 'water')),
        goal('harvest', 'Harvest and collect wheat', block(TARGET, 'air'), delta('pickup', 'wheat'), delta('inventory', 'wheat')),
    )),
)}


def observe_voxels(info, player_position):
    """Translate sparse player-relative voxel records into world coordinates."""
    values = info.get('voxels')
    if isinstance(values, dict):
        values = values.get('voxels', [])
    result = {}
    bx, by, bz = (floor(coordinate) for coordinate in player_position)
    for cell in values if values is not None else ():
        if isinstance(cell, dict) and {'x', 'y', 'z'} <= cell.keys():
            name = cell.get('name', cell.get('type'))
            if name is not None:
                result[(bx + int(cell['x']), by + int(cell['y']), bz + int(cell['z']))] = game_id(name)
    return result


@dataclass
class Snapshot:
    position: tuple[float, float, float]
    pitch: float
    hand: dict[str, str]
    blocks: dict[tuple[int, int, int], str]
    inventory: dict[str, int]
    stats: dict[str, dict[str, int]]
    health: float | None

    @classmethod
    def from_info(cls, info):
        pose = info.get('player_pos')
        if not pose:
            return None
        totals = {}
        for stack in info.get('inventory', {}).values():
            item = game_id(stack['type'])
            quantity = int(stack['quantity'])
            if quantity:
                totals[item] = totals.get(item, 0) + quantity
        fields = {name: {game_id(key): int(value) for key, value in info.get(name, {}).items()}
                  for name in ('use_item', 'mine_block', 'pickup', 'craft_item', 'kill_entity')}
        hands = {name: game_id(stack['type']) for name, stack in info.get('equipped_items', {}).items()}
        health = info.get('health')
        if isinstance(health, dict):
            health = health.get('life', health.get('health'))
        position = tuple(float(pose[axis]) for axis in ('x', 'y', 'z'))
        return cls(position, float(pose['pitch']), hands, observe_voxels(info, position),
                   totals, fields, float(health) if health is not None else None)

    def count(self, field, item):
        values = self.inventory if field == 'inventory' else self.stats.get(field, {})
        return values.get(item, 0)

    def public(self):
        return {'position': self.position, 'pitch': self.pitch, 'held': self.hand.get('mainhand'),
                'health': self.health, 'inventory': self.inventory}


def evaluate(rule, now, baseline):
    item = rule.get('item')
    kind = rule['kind']
    if kind == 'inventory':
        amount = now.count('inventory', item)
        return {'item': item, 'count': amount} if amount >= rule['minimum'] else None
    if kind == 'equipment':
        slot = rule['slot']
        return {'slot': slot, 'item': item} if now.hand.get(slot) == item else None
    if kind == 'delta':
        field = rule['field']
        before, after = baseline.count(field, item), now.count(field, item)
        bound = rule['minimum']
        result = after - before >= bound if bound >= 0 else after - before <= bound
        return {'field': field, 'item': item, 'initial': before, 'current': after} if result else None
    if kind == 'block':
        pos = rule['pos']
        actual = now.blocks.get(pos)
        inferred = actual is None and item == 'air' and (pos[0], pos[1] - 1, pos[2]) in now.blocks
        return {'position': pos, 'block': item, 'sparse_air': inferred} if actual == item or inferred else None
    if kind == 'near':
        center = tuple(axis + .5 for axis in rule['pos'])
        measured = dist(now.position, center)
        return {'position': now.position, 'distance': measured} if measured <= rule['maximum'] else None
    raise ValueError(f'Unsupported MineStudio sensor {kind}')


@dataclass
class Round:
    id: int
    wait_steps: int = 0
    step: int = 0
    started_ns: int = 0
    status: str = 'preparing'
    baseline: Snapshot | None = None
    splits: list[dict] = field(default_factory=list)


class WatcherRunner:
    """Consume one stock MineStudio observation for each env.step result."""

    def __init__(self, scenario, log=None, *, manage_boundaries=True):
        self.scenario = SCENARIOS[scenario] if isinstance(scenario, str) else scenario
        self.manage_boundaries = manage_boundaries
        self.writer = EventWriter(log, 'minestudio-1.16.5', 'env_step')
        self.round = Round(0)

    def reset(self, info):
        if self.round.status == 'running':
            self.emit('finished', status='aborted', reason='environment_reset')
        self.round = Round(self.round.id + 1)
        return self.feed(info, tick=False)

    def emit(self, event, **data):
        current = self.round
        elapsed = (time.monotonic_ns() - current.started_ns) // 1_000_000 if current.started_ns else 0
        return self.writer.emit(event, run=current.id, task=self.scenario.id, elapsed_ticks=current.step,
                                elapsed_ms=int(elapsed), **data)

    def ready(self, snapshot):
        if snapshot is None or dist(snapshot.position, (.5, 81, .5)) >= .2 or abs(snapshot.pitch - self.scenario.pitch) >= .2:
            return False
        return all(evaluate(rule, snapshot, snapshot) is not None
                   for rule in (have(self.scenario.loadout.split()[0]), *self.scenario.ready))

    def feed(self, info, *, tick=True, ended=False):
        snapshot = Snapshot.from_info(info)
        current = self.round
        if current.status == 'preparing':
            if self.ready(snapshot):
                current.status = 'running'
                current.started_ns = time.monotonic_ns()
                current.baseline = snapshot
                self.emit('started', goals=[goal.id for goal in self.scenario.goals], state=snapshot.public())
            elif tick:
                current.wait_steps += 1
                if current.wait_steps >= 60 or ended:
                    current.status = 'failed'
                    self.emit('finished', status='failed', reason='fixture_not_ready')
        elif current.status == 'running' and tick:
            current.step += 1
        if current.status == 'running' and snapshot is not None:
            for checkpoint in self.scenario.goals[len(current.splits):]:
                observations = [evaluate(test, snapshot, current.baseline) for test in checkpoint.checks]
                if any(observed is None for observed in observations):
                    break
                evidence = [{'kind': test['kind'], 'observed': observed}
                            for test, observed in zip(checkpoint.checks, observations)]
                current.splits.append(self.emit('split', goal=checkpoint.id, step=len(current.splits) + 1,
                                                proof=evidence, state=snapshot.public()))
            if len(current.splits) == len(self.scenario.goals):
                current.status = 'passed'
                self.emit('finished', status='passed', reason='all_goals_met', state=snapshot.public())
        if self.manage_boundaries and current.status == 'running' and (ended or current.step >= self.scenario.timeout_steps):
            current.status = 'failed'
            self.emit('finished', status='failed', reason='environment_done' if ended else 'timeout')
        return {
            'schema': 1, 'backend': 'minestudio-1.16.5', 'clock': 'env_step', 'run': current.id,
            'task': self.scenario.id, 'status': current.status, 'step': current.step,
            'completed': [row['goal'] for row in current.splits],
            'next': self.scenario.goals[len(current.splits)].id if current.status in ('preparing', 'running') else None,
            'total': len(self.scenario.goals),
        }


def watcher_callbacks(scenario, *, log=None):
    """Install scenario commands, voxel sampling, and the watcher in that order."""
    from minestudio.simulator.callbacks import CommandsCallback, MinecraftCallback, VoxelsCallback

    runner = WatcherRunner(scenario, log)

    class Callback(MinecraftCallback):
        def after_reset(self, sim, obs, info):
            return obs, {**info, 'watcher': runner.reset(info)}

        def after_step(self, sim, obs, reward, terminated, truncated, info):
            state = runner.feed(info, ended=terminated or truncated)
            return obs, reward, terminated, truncated, {**info, 'watcher': state}

        def before_close(self, sim):
            if runner.round.status == 'running':
                runner.round.status = 'aborted'
                runner.emit('finished', status='aborted', reason='environment_closed')

    return [CommandsCallback(runner.scenario.commands()), VoxelsCallback(list(VOXEL_RANGE)), Callback()]


def step_actions(env, actions):
    """Run one native MineStudio action per frame and stop on an environment episode boundary."""
    for action in actions:
        result = env.step(action)
        yield result
        if result[2] or result[3]:
            return
