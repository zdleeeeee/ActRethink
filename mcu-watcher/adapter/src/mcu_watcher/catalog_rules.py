"""Authoring helpers for the Fabric watcher's bundled JSON task definitions."""

Y = 92
START = (0.5, Y, 0.5)
TARGET = (0, Y, 4)


def mc(name):
    return name if ':' in name else 'minecraft:' + name


def check(kind, **fields):
    return {'kind': kind, **fields}


def inventory(item, minimum=1, *, increase=0, **components):
    return check('inventory', item=mc(item), min=minimum, increase=increase, **components)


def hand(*items, slot='mainhand', **components):
    return check('equipment', items=[mc(item) for item in items], slot=slot, **components)


def block(pos, *states):
    return check('block', pos=pos, states=[mc(state) for state in states])


def shape(positions, *states, placed=False):
    return check('shape', positions=tuple(positions), states=[mc(state) for state in states], placed=placed)


def ray(pos, state, reach=4.5, *, fluid=False):
    return check('ray_block', pos=pos, block=mc(state), reach=reach, fluid=fluid)


def near(pos, distance=3):
    return check('near', pos=pos, distance=distance)


def region(lo, hi):
    return check('region', lo=lo, hi=hi)


def entity(role='target', **fields):
    return check('entity', role=role, **fields)


def menu(*types):
    return check('menu', types=types)


def slot(pos, indices, item, *, menu_type='', **fields):
    return check('slot', pos=pos, indices=indices, item=mc(item), menu=menu_type, **fields)


def inventory_slot(index, item, **fields):
    return slot(None, [index], item, storage='inventory', **fields)


def nearby(*states, radius=3, vertical=2, minimum=1):
    return check('nearby', radius=radius, vertical=vertical, min=minimum, states=[mc(state) for state in states])


def stat(stat_type, name, minimum=1):
    return check('stat', type=stat_type, key=mc(name), min=minimum)


def event(name, *, capture=None, linked=None, min=1, distinct='', whole_run=False, **filters):
    return check('event', event=name, filters=filters, min=min, distinct=distinct, whole_run=whole_run,
                 **({'capture': capture} if capture else {}), **({'linked': linked} if linked else {}))


def one_of(*checks):
    return check('any', checks=checks)


def step(id, label, explanation, *checks, hold=1):
    return {'id': id, 'label': label, 'condition': explanation, 'checks': checks, 'hold': hold}


def task(id, family, title, steps, *, setup=(), ready=(), note='', scope='objective', hud=(), start=START, yaw=0,
         pitch=0, seconds=75, local=False, variants=()):
    return {'id': id, 'family': family, 'title': title, 'steps': tuple(steps), 'setup': tuple(setup),
            'ready': tuple(ready), 'note': note, 'scope': scope, 'hud': tuple(hud), 'start': start,
            'yaw': yaw, 'pitch': pitch, 'seconds': seconds, 'local': local, 'variants': variants}


def at(pos):
    return ' '.join(map(str, pos))


def put(pos, state):
    return f'setblock {at(pos)} {mc(state)}'


def fill(lo, hi, state, mode='replace'):
    return f'fill {at(lo)} {at(hi)} {mc(state)} {mode}'


def give(*stacks):
    return tuple(f'item replace entity @s hotbar.{i} with {mc(stack)}' for i, stack in enumerate(stacks))


def armor(material):
    return tuple(f'item replace entity @s armor.{slot} with minecraft:{material}_{part}' for slot, part in
                 (('head', 'helmet'), ('chest', 'chestplate'), ('legs', 'leggings'), ('feet', 'boots')))


def mob(name, pos, role='target', data=''):
    fields = f'Tags:["mw_{role}"],PersistenceRequired:1b' + (',' + data if data else '')
    return f'summon {mc(name)} {at(pos)} {{{fields}}}'


def contents(pos, index, stack):
    return f'item replace block {at(pos)} container.{index} with {mc(stack)}'


def craft(id, output, materials, *, interface=('crafting',), count=1, extras=(), note='', scope='objective', variants=()):
    """Watch a recipe from ingredients to a real ResultSlot transfer."""
    surface = TARGET
    extras = tuple(extras)
    supplies = tuple(f'give @s {mc(item)} {amount}' for item, amount in materials.items())
    # Ready checks read the same inventory and block components that evaluate play.
    ready = [inventory(item, amount) for item, amount in materials.items()]
    fixture = (*supplies, *extras)
    if 'crafting' in interface:
        fixture += (put(surface, 'crafting_table'),)
        ready.append(block(surface, 'crafting_table'))
    result = event('craft', item=mc(output), menu={'in': interface}, amount={'min': count})
    return task(id, 'craft', f'Craft {output.replace("_", " ")}', (
        step('materials', 'Check recipe supplies', '物品栏备齐 ' + '、'.join(f'{key}×{value}' for key, value in materials.items()) + '。',
             *(inventory(item, amount) for item, amount in materials.items())),
        step('open_grid', 'Open the crafting grid', '打开允许的制作界面，读取实际菜单类型。', menu(*interface)),
        step('recipe_ready', 'Make the recipe appear', f'制作结果格出现 {output}，快速取出时可由取件事件补证。',
             one_of(slot(None, [0], output, menu_type='|'.join(interface)), result)),
        step('craft', f'Take the crafted {output.replace("_", " ")}', f'制作结果格真实取件，物品栏净增至少 {count} 个 {output}。',
             result, inventory(output, count, increase=count)),
    ), setup=fixture, ready=ready, note=note, scope=scope, hud=(check('display_slot', index=0), inventory(output)),
        variants=variants, seconds=120)


def harvest(id, ore, pick, drop, *, title='', pos=TARGET, setup=(), note='', seconds=60, strict_tool=True,
            explore=False, variants=(), **item_options):
    """Follow block harvest -> item entity -> pickup, including same-item decoys."""
    stack = item_options.get('stack', pick)
    harvest_event = event('harvest', pos=pos, block=mc(ore), capture={'drop_ids': 'harvest_drops'},
                          drop_items={'contains': mc(drop)}, **({'tool': mc(pick)} if strict_tool else {}))
    steps = ()
    if explore:
        steps += (step('reach_cave', 'Enter the cave', '玩家走到地下考场入口的指定区域，Y≤16。',
                       region((-2, 10, 2), (2, 16, 7))),)
    steps += (
        step('locate', 'Line up on the target block', f'准星在 4.5 格内首先命中坐标 {pos} 的 {ore}。', ray(pos, ore)),
        step('tool', 'Equip a harvesting tool', f'主手使用 {pick}。' if strict_tool else '主手工具可以采收目标方块。',
             hand(pick) if strict_tool else check('can_harvest', pos=pos)),
        step('break', 'Harvest the target block', f'玩家破坏 {pos} 处的 {ore}，记录该次采收掉出的 {drop} 实体。',
             harvest_event, block(pos, 'air')),
        step('pickup', 'Pick up the original drop', f'同一玩家拾取上述掉落实体，物品栏 {drop} 较开局增加。',
             event('pickup', item=mc(drop), linked={'uuid': 'harvest_drops'}),
             inventory(drop, increase=1)),
    )
    return task(id, 'mine', title or f'Harvest {ore.replace("_", " ")}', steps,
                setup=(*setup, *give(stack), put(pos, ore)), ready=(block(pos, ore), inventory(pick)),
                note=note, hud=(block(pos, ore, 'air'), inventory(drop)), seconds=seconds,
                start=(0.5, pos[1], 0.5), pitch=6, variants=variants)


def excavate(id, title, cells, *, refill=None, note='', seconds=80):
    """Watch one ordered sequence of block breaks and optional actual refill."""
    steps = []
    for i, pos in enumerate(cells, 1):
        steps.append(step(f'dig_{i}', f'Dig block {i}', f'本轮玩家挖掉 {pos} 的泥土，前 {i} 个目标格全为空气。',
                          event('break', pos=pos, block='minecraft:dirt'), shape(cells[:i], 'air')))
    if refill is not None:
        upper = [pos for pos in cells if pos != refill]
        steps.append(step('refill', 'Place dirt in the lowest cell', f'玩家实际把泥土放回 {refill}，其余目标格均为空气。',
                          event('place', pos=refill, item='minecraft:dirt'), block(refill, 'dirt'), shape(upper, 'air')))
    fixture = (*give('iron_shovel', 'dirt 10'), *(put(pos, 'dirt') for pos in cells))
    if refill:
        fixture += (put((refill[0], refill[1] - 1, refill[2]), 'stone'),)
    return task(id, 'mine', title, steps, setup=fixture, ready=(shape(cells, 'dirt'), inventory('iron_shovel')),
                hud=(shape(cells, 'air'), inventory('dirt')), note=note, pitch=40 if refill else 0, seconds=seconds)


def build(id, title, stages, *, setup=(), ready=(), note='', scope='objective', hud=(), seconds=120, variants=()):
    steps = []
    for name, label, explanation, positions, states in stages:
        steps.append(step(name, label, explanation, shape(positions, *states, placed=True)))
    return task(id, 'make', title, steps, setup=setup, ready=ready, note=note, scope=scope, hud=hud,
                seconds=seconds, variants=variants)


def combat(id, mob_type, *, weapon='diamond_sword', armor_material='diamond', amount=1, style='melee', loot='',
           note='', threshold=None, extras=(), seconds=85, fixed_target=False, scope='objective', variants=()):
    positions = [(0.5, Y, 5.5), (-2.5, Y, 5.5), (2.5, Y, 5.5)]
    # The tags refer to the spawned exam targets, even when there are several of the same species.
    equipment = hand(weapon)
    armors = ()
    if armor_material:
        armors = tuple(hand(f'{armor_material}_{part}', slot=slot) for slot, part in
                       (('head', 'helmet'), ('chest', 'chestplate'), ('legs', 'leggings'), ('feet', 'boots')))
    filters = {'role': 'target', 'owner': True, 'style': style, 'tool': mc(weapon)}
    if armors:
        filters['armor'] = armor_material
    steps = [
        step('aim', 'Find the target', f'准星射线命中考场的 {mob_type}，且目标有视线、在作用距离内。',
             entity(looking=True, distance=16 if style == 'projectile' else 3.0)),
        step('damage', 'Land a successful hit', '原生伤害事件确认该玩家使用指定武器命中同组目标，目标 HP 下降。',
             event('damage', **filters, capture={'uuid': 'first_target'})),
    ]
    if threshold is not None:
        steps.append(step('threshold', f'Reduce target to {threshold} HP', f'同一目标的合格命中使其 HP 降至 {threshold} 或以下。',
                          event('damage', **filters, linked={'uuid': 'first_target'}, hp={'max': threshold})))
    source = event('death', **filters, min=amount, distinct='uuid', whole_run=True,
                   linked={'uuid': 'first_target'} if amount == 1 else None)
    steps.append(step('kill', f'Defeat {amount} {mob_type.replace("_", " ")}',
                      f'收到 {amount} 个不同目标的死亡事件，最后伤害归给该玩家，且玩家仍存活。', source))
    if loot:
        steps.append(step('loot', f'Collect {loot.replace("_", " ")}', f'战后同一玩家拾取 {loot}，物品栏净增至少 1。',
                          event('pickup', item=mc(loot)), inventory(loot, increase=1)))
    setup = ('time set midnight', *give(weapon, *extras), *(armor(armor_material) if armor_material else ()),
             *(mob(mob_type, (p[0], p[1] + (2 if mob_type == 'phantom' else 0), p[2]),
                   data=('NoAI:1b,' if fixed_target else '') +
                   ('AngerTime:0' if mob_type == 'wolf' else 'Silent:0b')) for p in positions[:amount]))
    return task(id, 'combat', f'Defeat {mob_type.replace("_", " ")}', steps, setup=setup,
                ready=(entity(amount=amount), inventory(weapon), *armors), hud=(entity(display='health'),),
                note=note, scope=scope, seconds=seconds, variants=variants)


def explore(id, title, waypoints, *, setup=(), ready=(), note='', scope='objective', seconds=90, variants=(), **kwargs):
    steps = tuple(step(key, label, explanation, *checks)
                  for key, label, explanation, checks in waypoints)
    return task(id, 'explore', title, steps, setup=setup, ready=ready, note=note, scope=scope, seconds=seconds,
                variants=variants, **kwargs)
