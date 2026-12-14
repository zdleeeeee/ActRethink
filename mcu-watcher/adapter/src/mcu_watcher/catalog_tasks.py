"""Minecraft 26.3 task variants derived from the MCU-Turbo release."""

from .catalog_rules import (
    START, TARGET, Y, armor, block, build, check, combat, contents, craft, entity, event, excavate,
    explore, fill, give, hand, harvest, inventory, inventory_slot, mc, menu, mob, near, nearby, one_of, put,
    ray, region, shape, slot, stat, step, task,
)


def furnace(id, raw, cooked, *, local=False):
    return task(id, 'craft', f'Smelt {cooked.replace("_", " ")}', (
        step('materials', 'Check input and fuel', f'背包有 {raw} 与煤。', inventory(raw), inventory('coal')),
        step('open', 'Open the target furnace', '实际打开考场熔炉的菜单，且与该坐标的方块交互。',
             menu('furnace'), event('use_block', pos=TARGET)),
        step('input', 'Load the top slot', f'指定熔炉输入槽 0 装有 {raw}。', slot(TARGET, [0], raw)),
        step('fuel', 'Start smelting', '燃料槽装煤或同一熔炉已经点燃。',
             one_of(slot(TARGET, [1], 'coal'), block(TARGET, 'furnace[lit=true]'))),
        step('output', 'Wait for the output', f'熔炉结果槽 2 出现 {cooked}，快速取件也可补证。',
             one_of(slot(TARGET, [2], cooked), event('take_slot', slot=2, pos=TARGET, item=mc(cooked)))),
        step('take', 'Collect from the output slot', f'从这台炉子的槽 2 取走 {cooked}，背包净增至少 1。',
             event('take_slot', slot=2, pos=TARGET, item=mc(cooked)), inventory(cooked, increase=1)),
    ), setup=(*give(f'{raw} 3', 'coal 3'), put(TARGET, 'furnace')), ready=(block(TARGET, 'furnace'), inventory(raw)),
        note='按 26.3 正版物品 ID 建场。熔炉输入、燃料和结果读后端槽位。', hud=(slot(TARGET, [2], cooked), inventory(cooked)),
        local=local, seconds=90)


TABLE_STEPS = (
    step('log', 'Check oak logs', '物品栏有原木，作为 MCU 的做木板前置。', inventory('oak_log')),
    step('inventory', 'Open personal crafting', '实际打开个人物品栏的 2×2 制作界面。', menu('inventory')),
    step('planks', 'Craft at least four planks', '玩家实取原木配方产出，背包至少有四块橡木木板。',
         event('craft', item='minecraft:oak_planks', menu='inventory'), inventory('oak_planks', 4, increase=4)),
    step('grid', 'Fill the 2 by 2 grid', '个人制作栏四格有木板且结果格是工作台。若同 tick 取走，制作事件附带最终结果。',
         one_of(slot(None, [0], 'crafting_table', menu_type='inventory'),
                event('craft', item='minecraft:crafting_table', menu='inventory'))),
    step('take', 'Take the crafting table', '真实从个人 2×2 制作结果格取出工作台且背包净增 1。',
         event('craft', item='minecraft:crafting_table', menu='inventory'), inventory('crafting_table', increase=1)),
)

CRAFT = (
    craft('craft_oak_planks', 'oak_planks', {'oak_log': 2}, interface=('inventory', 'crafting'), count=4),
    task('craft_the_crafting_table', 'craft', 'Craft a crafting table', TABLE_STEPS,
         setup=give('oak_log 2'), ready=(inventory('oak_log'),), hud=(inventory('oak_planks'), check('display_slot', index=0)),
         note='考场预给原木。先在个人制作栏制作木板，再在同一界面合成工作台。', seconds=95),
    craft('craft_ladder', 'ladder', {'stick': 7}, count=3,
          note='配方在 3×3 制作台合法。Simple 文字提到打开背包，本场以实际配方网格为准。'),
    craft('build_a_ladder', 'ladder', {'stick': 7}, count=3, note='两档及评分步骤指向制作梯子成品。'),
    craft('craft_smelting', 'furnace', {'cobblestone': 8},
          note='两档任务正文要求制作熔炉，评分文件描述了用炉烧炼。本地结束于实际制作出熔炉，另有烧炼任务验证用炉。'),
    craft('craft_stonecut', 'stonecutter', {'stone': 3, 'iron_ingot': 1},
          note='Simple 正文提到打开背包，实际配方在 3×3 制作台。'),
    craft('craft_diorite', 'diorite', {'cobblestone': 2, 'quartz': 2}, interface=('inventory', 'crafting'), count=2),
    craft('craft_to_clock', 'clock', {'gold_ingot': 4, 'redstone': 1}),
    craft('craft_to_cake', 'cake', {'milk_bucket': 3, 'sugar': 2, 'egg': 1, 'wheat': 3}),
    craft('craft_enchanting_table', 'enchanting_table', {'book': 1, 'diamond': 2, 'obsidian': 4}),
    craft('craft_bee_nest', 'beehive', {'oak_planks': 6, 'honeycomb': 3},
          note='Simple 的「类蜂巢」与 rubric 给的原料对应人造蜂箱。以 beehive 作为本地变体，天然 bee_nest 是不同方块，Hard 的与蜂巢交互要另立目标。',
          scope='bounded', variants=('simple',)),
    furnace('smelt_beef', 'beef', 'cooked_beef'),
    furnace('smelt_iron_ingot', 'raw_iron', 'iron_ingot', local=True),
    task('brew_potion_of_fire_resistance', 'craft', 'Brew fire resistance', (
        step('materials', 'Check bottles and ingredients', '物品栏有水瓶、地狱疣、岩浆膏和烈焰粉。',
             inventory('potion', potion='minecraft:water'), inventory('nether_wart'), inventory('magma_cream'), inventory('blaze_powder')),
        step('open', 'Open brewing stand', '实际打开指定酿造台。', menu('brewing_stand'), event('use_block', pos=TARGET)),
        step('water', 'Load a water bottle', '该台的任一瓶位装水瓶。', slot(TARGET, [0, 1, 2], 'potion', potion='minecraft:water')),
        step('awkward', 'Brew an awkward potion', '同一酿造台任一瓶位产出粗制药水。', slot(TARGET, [0, 1, 2], 'potion', potion='minecraft:awkward')),
        step('fire_resistance', 'Brew fire resistance', '同一酿造台任一瓶位产出抗火药水。',
             slot(TARGET, [0, 1, 2], 'potion', potion='minecraft:fire_resistance')),
        step('take', 'Take the fire resistance potion', '实际取走该台的一瓶抗火药水。',
             event('take_slot', pos=TARGET, slot={'in': [0, 1, 2]}, item='minecraft:potion', potion='minecraft:fire_resistance'),
             inventory('potion', increase=1, potion='minecraft:fire_resistance')),
    ), setup=(*give('potion[minecraft:potion_contents={potion:"minecraft:water"}]', 'nether_wart', 'magma_cream', 'blaze_powder'),
              put(TARGET, 'brewing_stand')), ready=(block(TARGET, 'brewing_stand'), inventory('potion', potion='minecraft:water')),
        note='发布版无同名 rubric。采用原版水瓶→粗制→抗火流程，药水用数据组件识别。', seconds=160),
    task('enchant_diamond_sword', 'craft', 'Enchant a diamond sword', (
        step('materials', 'Check sword, lapis and XP', '背包有未附魔钻石剑和青金石，经验等级至少 1。',
             inventory('diamond_sword', enchanted=False), inventory('lapis_lazuli'), check('player', field='xp', min=1)),
        step('open', 'Open enchanting table', '实际打开指定附魔台。', menu('enchantment'), event('use_block', pos=TARGET)),
        step('load', 'Load sword and lapis', '菜单输入槽 0 是钻石剑，槽 1 是青金石。',
             slot(None, [0], 'diamond_sword', menu_type='enchantment'), slot(None, [1], 'lapis_lazuli', menu_type='enchantment')),
        step('enchant', 'Apply an enchantment', '附魔台槽 0 的钻石剑获得至少一个附魔。',
             one_of(slot(None, [0], 'diamond_sword', menu_type='enchantment', enchanted=True),
                    event('take_slot', slot=0, menu='enchantment', item='minecraft:diamond_sword', enchanted=True))),
        step('take', 'Take the enchanted sword', '从附魔台取回这把已附魔的钻石剑。',
             event('take_slot', slot=0, menu='enchantment', item='minecraft:diamond_sword', enchanted=True),
             inventory('diamond_sword', enchanted=True, increase=1)),
    ), setup=(*give('diamond_sword', 'lapis_lazuli 3'), put(TARGET, 'enchanting_table'), 'experience set @s 12 levels'),
        ready=(inventory('diamond_sword'), block(TARGET, 'enchanting_table')), seconds=110),
)


def wield_and_drink():
    potion = {'potion': 'minecraft:harming'}
    return task('drink_harming_potion', 'make', 'Drink a harming potion', (
        step('find', 'Find the harming potion', '库存中有即时伤害药水。', inventory('potion', **potion)),
        step('hold', 'Hold the potion', '主手拿的是即时伤害药水。', hand('potion', **potion)),
        step('drink', 'Finish drinking the potion', '原生消耗事件确认喝完该药水，背包出现空瓶。',
             event('consume', item='minecraft:potion', **potion), inventory('glass_bottle', increase=1)),
    ), setup=give('potion[minecraft:potion_contents={potion:"minecraft:harming"}]'),
        ready=(inventory('potion', **potion),), note='记录喝完的物品和药水类型，受伤量只作诊断。')


MINE = (
    harvest('mine_diamond_ore', 'diamond_ore', 'iron_pickaxe', 'diamond',
            note='露出目标矿，保留掉落 UUID 与实际拾取的绑定。', strict_tool=False),
    harvest('mine_iron_ore', 'iron_ore', 'stone_pickaxe', 'raw_iron',
            note='26.3 采铁矿的普通产物为粗铁，1.16.5 的产物需使用对应版本配置。'),
    harvest('mine_obsidian', 'obsidian', 'diamond_pickaxe', 'obsidian', seconds=85, strict_tool=False,
            note='沿用「至少挖一块」核心，额外记录拾取产物。'),
    harvest('collect_dirt', 'dirt', 'wooden_shovel', 'dirt', strict_tool=False,
            note='固定一块目标泥土。本地开局给铲，也可用手。'),
    harvest('collect_grass', 'grass_block', 'iron_shovel', 'grass_block',
            stack='iron_shovel[minecraft:enchantments={"minecraft:silk_touch":1}]',
            note='按 Hard 的精准采集定义确认完整草方块掉落。'),
    harvest('collect_wood', 'oak_log', 'wooden_axe', 'oak_log',
            setup=(fill((-1, Y + 2, 3), (1, Y + 3, 5), 'oak_leaves[persistent=true]'),
                   put((0, Y + 1, 4), 'oak_log')),
            note='考场提供小橡树，并标定树干的一格。'),
    harvest('cut_stone', 'stone', 'iron_pickaxe', 'cobblestone',
            note='按两档正文的采掘含义执行。没有对石头形状做主观判定。'),
    harvest('find_diamond', 'diamond_ore', 'iron_pickaxe', 'diamond', pos=(0, 12, 9), explore=True, seconds=85,
            setup=(fill((-3, 12, 5), (-2, 15, 11), 'stone'), fill((2, 12, 5), (3, 15, 11), 'stone'),
                   fill((-2, 15, 4), (2, 15, 11), 'stone')),
            note='真实世界 Y=12 的定标短洞，先走到洞里再开采。'),
    harvest('find_melon', 'melon', 'iron_axe', 'melon_slice', strict_tool=False,
            note='定标果实，观察找见、收获、拾取西瓜片。'),
    harvest('find_sand', 'sand', 'wooden_shovel', 'sand', strict_tool=False,
            setup=(fill((-3, Y - 1, 3), (3, Y - 1, 7), 'sand'),),
            note='定标有沙区域，允许用手或铲，完成条件是找到并收集一块。'),
    harvest('craft_bell', 'bell', 'iron_pickaxe', 'bell',
            note='Hard 明确允许非合成途径，考场用实际开采并拾取村庄钟。Simple 的合成钟没有原版配方，未按 Simple 判通过。',
            variants=('hard',)),
    excavate('dig_three_down_and_fill_one_up', 'Dig three down and fill one up',
             ((0, Y - 1, 0), (0, Y - 2, 0), (0, Y - 3, 0)), refill=(0, Y - 3, 0),
             note='在起点正下方同一列挖三格，底格补回泥土。'),
    excavate('mine_horizontally', 'Dig three blocks horizontally', ((0, Y, 3), (0, Y, 4), (0, Y, 5)),
             note='同层同方向三个连续方格。Hard 指定铁铲，考场按此发放。'),
    task('clean_the_weeds', 'mine', 'Clear three weeds', (
        step('find', 'Locate the weeds', '准星找到考场泥地的前一株短草。',
             ray((-1, Y, 4), 'short_grass')),
        step('clear', 'Remove all three weeds', '玩家用锄破坏指定区域内三株不同坐标的短草。',
             event('break', block='minecraft:short_grass', tool='minecraft:iron_hoe', pos={'in': ((-1, Y, 4), (0, Y, 4), (1, Y, 4))},
                   min=3, distinct='pos', whole_run=True)),
        step('verify', 'Check the cleared patch', '指定三个坐标都变为空气。', shape(((-1, Y, 4), (0, Y, 4), (1, Y, 4)), 'air')),
    ), setup=(*give('iron_hoe'), fill((-1, Y - 1, 4), (1, Y - 1, 4), 'grass_block'),
              *(put((x, Y, 4), 'short_grass') for x in (-1, 0, 1))),
        ready=(shape(((-1, Y, 4), (0, Y, 4), (1, Y, 4)), 'short_grass'),)),
    task('collect_wool', 'mine', 'Shear a sheep and collect wool', (
        step('locate', 'Find the marked sheep', '准星对准并靠近指定白羊。', entity(distance=4, looking=True)),
        step('shear', 'Shear the marked sheep', '原生剪毛交互使指定白羊变为已剪毛，捕获这次生成的掉落物。',
             event('shear', role='target', capture={'drop_ids': 'wool_drops'}), entity(sheared=True)),
        step('pickup', 'Pick up white wool', '玩家拾取该次剪毛掉下的白羊毛，背包白毛净增。',
             event('pickup', item='minecraft:white_wool', linked={'uuid': 'wool_drops'}), inventory('white_wool', increase=1)),
    ), setup=(*give('shears'), mob('sheep', (0.5, Y, 4.5), data='NoAI:1b')),
        ready=(entity(sheared=False), inventory('shears')),
        note='剪毛结果由原生状态变化与同一调用中实际生成的掉落 UUID 确认。'),
)


def pillar(id, material, height):
    cells = tuple((0, Y + h, 4) for h in range(height))
    return build(id, 'Stack a vertical column', [
        (f'layer_{n}', f'Place layer {n}', f'从标记格起垂直叠 {n} 层 {material}，各格均有本轮放置凭证。',
         cells[:n], (material,)) for n in range(1, height + 1)
    ], setup=(*give(f'{material} {height + 4}', 'dirt 8'), put((0, Y - 1, 4), 'gold_block')),
        note=f'本地把高度定为 {height} 格，并使用 {material}。')


def room_parts():
    floor = [(x, Y, z) for x in range(-2, 3) for z in range(4, 9)]
    door = (0, Y + 1, 4)
    windows = [(-2, Y + 2, 6), (2, Y + 2, 6)]
    boundary = [(x, y, z) for x, _, z in floor for y in (Y + 1, Y + 2) if abs(x) == 2 or z in (4, 8)]
    walls = [p for p in boundary if p not in windows and p not in (door, (0, Y + 2, 4))]
    roof = [(x, Y + 3, z) for x, _, z in floor]
    return floor, door, windows, walls, roof


def room(library=False):
    floor, door, windows, walls, roof = room_parts()
    mandatory = [shape(floor, 'oak_planks', placed=True), shape(walls, 'oak_planks', placed=True),
                 shape(roof, 'oak_planks', placed=True), block(door, 'oak_door[half=lower]'),
                 block((0, Y + 2, 4), 'oak_door[half=upper]'), shape(windows, 'glass', placed=True)]
    steps = [
        step('floor', 'Build a 5 by 5 floor', '25 个标定地板格均为本轮放置的橡木木板。', mandatory[0]),
        step('walls', 'Raise four walls', '标定外墙的两层木板均齐全，给门窗留空。', mandatory[1]),
        step('roof', 'Cover with a roof', '指定 5×5 顶面覆盖木板。', mandatory[2]),
        step('door', 'Fit the entrance door', '入口两格形成完整橡木门。', *mandatory[3:5],
             event('place', pos=door, item='minecraft:oak_door', whole_run=True)),
        step('windows', 'Install two windows', '两扇侧窗均完成。', mandatory[5]),
    ]
    supplies = ('oak_planks 64', 'oak_planks 64', 'oak_door', 'glass 8', 'dirt 32')
    if library:
        furnishings = [((0, Y + 1, 7), 'bookshelf'), ((1, Y + 1, 7), 'bookshelf'),
                       ((-1, Y + 1, 6), 'lectern'), ((1, Y + 1, 5), 'oak_stairs'), ((0, Y + 1, 6), 'lantern')]
        supplies += ('bookshelf 4', 'lectern', 'oak_stairs', 'lantern')
        steps.append(step('furnish', 'Fit shelves, reading and lighting', '两组书架、讲台、座位楼梯、灯笼均在标定室内坐标。',
                          *(block(pos, item) for pos, item in furnishings)))
        mandatory += [block(pos, item) for pos, item in furnishings]
    steps.append(step('inspect', 'Verify the complete structure', '同时复核所有结构和功能设施。', *mandatory))
    return task('build_a_library' if library else 'build_a_house', 'make', 'Build a library' if library else 'Build a house',
                steps, setup=(*give(*supplies), fill((-2, Y - 1, 4), (2, Y - 1, 8), 'quartz_block')),
                ready=(inventory('oak_planks', 64),), scope='bounded',
                note='采用 5×5 标定平面检测结构与设施。保持可检的功能目标，尺寸和位置是本地附加条件。',
                seconds=300)


def decoration(id, wall):
    cells = [(x, y, z) for x in (-1, 0, 1)
             for y, z in ([(Y, 5), (Y + 1, 5), (Y + 2, 5)] if wall else [(Y, 4), (Y, 5), (Y, 6)])]
    colours = tuple(mc(name) for name in ('red_wool', 'yellow_wool', 'blue_wool'))
    return task(id, 'make', 'Decorate the marked wall' if wall else 'Decorate the marked ground', (
        step('area', 'Locate the nine marked cells', '进入装饰区 4 格范围。', near(cells[4], 4)),
        step('first', 'Place a decorative block', '在九个标定格中的任一格放置彩色羊毛。',
             event('place', pos={'in': cells}, item={'in': colours}, whole_run=True)),
        step('cover', 'Cover six cells with two colors', '九格中至少六格为实际放置的彩色羊毛，至少有两种颜色。',
             check('coverage', positions=cells, blocks=colours, min=6, distinct=2, placed=True)),
    ), setup=(*give('red_wool 8', 'yellow_wool 8', 'blue_wool 8'),
              fill((-1, Y, 6), (1, Y + 2, 6), 'quartz_block') if wall else
              fill((-1, Y - 1, 4), (1, Y - 1, 6), 'quartz_block')),
        ready=(inventory('red_wool'),), scope='bounded',
        note='把显著覆盖操作化为九格中六格、至少两种颜色。外观审美不计。', seconds=100)


def light_task(id, variants):
    spots = ((-2, Y, 5), (2, Y, 5), (0, Y, 8))
    return task(id, 'make', 'Light the marked area', (
        step('dark', 'Locate unlit markers', '三个标记中心至少一格的方块光照≤3。', check('light', positions=spots, max=3, count=1)),
        step('equip', 'Hold a torch', '主手持火把。', hand('torch')),
        step('light', 'Illuminate all three markers', '在三格各实际放一支火把，每格方块光照≥10。',
             shape(spots, 'torch', placed=True), check('light', positions=spots, min=10, count=3), hold=8),
    ), setup=('time set midnight', *give('torch 12'), *(put((x, y - 1, z), 'gold_block') for x, y, z in spots)),
        ready=(inventory('torch'),), scope='bounded', note='用预置标记定义待照明区域，分别读方块光照，外观不计。', variants=variants)


def gate():
    recipe = craft('build_gate', 'oak_fence_gate', {'oak_planks': 2, 'stick': 4})
    target = (0, Y, 6)
    pillars = ((-1, Y, 6), (1, Y, 6), (-1, Y + 1, 6), (1, Y + 1, 6))
    return task('build_gate', 'make', 'Make a working gate', recipe['steps'] + (
        step('pillars', 'Build two stone pillars', '入口左右各有两层石砖，均由玩家放置。', shape(pillars, 'stone_bricks', placed=True)),
        step('attach', 'Install the fence gate', '玩家把合成的栅栏门放在两柱之间。',
             event('place', pos=target, item='minecraft:oak_fence_gate', whole_run=True), block(target, 'oak_fence_gate')),
        step('open_gate', 'Open the gate', '同一栅栏门打开。', block(target, 'oak_fence_gate[open=true]')),
        step('close_gate', 'Close the gate', '同一栅栏门关闭且两柱仍在。',
             block(target, 'oak_fence_gate[open=false]'), shape(pillars, 'stone_bricks')),
    ), setup=(*recipe['setup'], 'give @s minecraft:stone_bricks 12', 'give @s minecraft:dirt 4'),
        ready=recipe['ready'], note='同时覆盖 Hard 制作台制作与 Simple 安装、开关功能。', seconds=170)


def portal():
    bottom = [(x, Y, 6) for x in (0, 1)]
    sides = [(x, Y + y, 6) for x in (-1, 2) for y in (1, 2, 3)]
    top = [(x, Y + 4, 6) for x in (0, 1)]
    frame = bottom + sides + top
    interior = [(x, Y + y, 6) for x in (0, 1) for y in (1, 2, 3)]
    return task('build_nether_portal', 'make', 'Build and ignite a Nether portal', (
        step('supplies', 'Gather obsidian and igniter', '背包至少有十块黑曜石及打火石。', inventory('obsidian', 10), inventory('flint_and_steel')),
        step('base', 'Build the frame base', '框架底部两个必需格为玩家放置的黑曜石。', shape(bottom, 'obsidian', placed=True)),
        step('frame', 'Complete the rectangular frame', '4×5 外框的十个必要位置都为黑曜石，角可以留空。', shape(frame, 'obsidian', placed=True)),
        step('ignite', 'Activate the portal', '六个内部方块均成为真正的下界传送门且框架仍在。',
             shape(interior, 'nether_portal'), shape(frame, 'obsidian'), stat('used', 'flint_and_steel')),
    ), setup=give('obsidian 16', 'flint_and_steel', 'dirt 16'), ready=(inventory('obsidian', 10),),
        note='固定 4×5 框架考位。任务结束于激活，不要求进入下界。', seconds=160)


def maze():
    boundary = [(x, Y, z) for x in range(-3, 4) for z in range(4, 11)
                if (abs(x) == 3 or z in (4, 10)) and (x, z) not in [(0, 4), (2, 10)]]
    partitions = [(x, Y, 6) for x in (-2, -1, 0, 1)] + [(x, Y, 8) for x in (-1, 0, 1, 2)]
    return task('build_a_maze', 'make', 'Build a marked maze', (
        step('outer', 'Lay out the boundary', '规定的外墙格均由玩家放置石砖，预留两个入口。', shape(boundary, 'stone_bricks', placed=True)),
        step('inner', 'Add the two inner walls', '两段内墙位置均为石砖，构成转折通道。',
             shape(partitions, 'stone_bricks', placed=True), shape(boundary, 'stone_bricks')),
        step('entry', 'Enter through the marked start', '玩家到达入口，入口和出口两格仍为空气。',
             region((0, Y, 4), (1, Y + 1, 5)), shape(((0, Y, 4), (2, Y, 10)), 'air')),
        step('exit', 'Reach the marked finish', '玩家到达指定出口且内外墙仍在。',
             region((2, Y, 10), (3, Y + 1, 11)), shape(partitions, 'stone_bricks'), shape(boundary, 'stone_bricks')),
    ), setup=give('stone_bricks 64'), ready=(inventory('stone_bricks'),), scope='bounded',
        note='考场采用给定有转折的平面。此处只量化指定几何与入口出口，允许直接通行的路线检验留待长程路径扩展。', seconds=280)


def waterfall():
    source = (0, Y + 3, 5)
    falls = tuple((0, Y + dy, 4) for dy in (2, 1, 0))
    return task('build_a_waterfall', 'make', 'Make a continuous waterfall', (
        step('source', 'Place a water source on the lip', '石台顶部标记处出现 level=0 的水源。', block(source, 'water[level=0]')),
        step('flow', 'Let the water fall three blocks', '界定的三个垂直连续坐标均有水。',
             shape(falls, 'water')),
        step('hold', 'Maintain the water column', '水源及三格落水同时连续存在 40 tick。',
             block(source, 'water[level=0]'), shape(falls, 'water'), hold=40),
    ), setup=(*give('water_bucket'), fill((-1, Y, 5), (1, Y + 2, 6), 'stone'),
              put((0, Y + 2, 5), 'gold_block')), ready=(inventory('water_bucket'),), scope='partial',
        note='第三个检查点只评价物理上的持续流水。rubric 的景观造型与外观保留为开放项。', seconds=100)


def obsidian():
    lava = (0, Y, 4)
    return task('make_obsidian', 'make', 'Make obsidian with water and lava', (
        step('locate', 'Find the lava source', '进入岩浆盆四格范围，源格是静态岩浆源。',
             near(lava, 4), block(lava, 'lava[level=0]')),
        step('water', 'Release water next to the lava', '在岩浆盆石沿放水，有本轮水桶使用及对应的目标交互。',
             hand('bucket'), stat('used', 'water_bucket'), event('use_block', pos=(0, Y, 3), item='minecraft:water_bucket')),
        step('reaction', 'Confirm the lava turned to obsidian', '原生流体邻接反应把指定岩浆源格变成黑曜石。',
             event('fluid_reaction', pos=lava, before='minecraft:lava', after='minecraft:obsidian', whole_run=True),
             block(lava, 'obsidian')),
    ), setup=(*give('water_bucket'), *(put((x, Y, z), 'stone') for x, z in ((0, 3), (0, 5), (-1, 4), (1, 4))),
              put(lava, 'lava[level=0]')), ready=(block(lava, 'lava[level=0]'), inventory('water_bucket')),
        hud=(block(lava, 'lava', 'obsidian'),),
        note='本地补充，完整 MCU 清单有相应的 make obsidian by water 条目。Turbo 的 mine_obsidian 是开采题。以液体引擎回调记录水岩浆反应。',
        local=True)


MAKE = (
    wield_and_drink(),
    task('make_fire_with_flint_and_steel', 'make', 'Ignite a marked block', (
        step('hold', 'Hold flint and steel', '主手是打火石。', hand('flint_and_steel')),
        step('use', 'Ignite the marked netherrack', '玩家在标记下界岩使用打火石，统计增加。',
             event('use_block', pos=(0, Y - 1, 3), item='minecraft:flint_and_steel'), stat('used', 'flint_and_steel')),
        step('fire', 'Verify the fire', '目标岩石正上方是火焰。', block((0, Y, 3), 'fire')),
    ), setup=(*give('flint_and_steel'), put((0, Y - 1, 3), 'netherrack')),
        ready=(block((0, Y - 1, 3), 'netherrack'),), hud=(block((0, Y, 3), 'fire', 'air'),)),
    obsidian(),
    pillar('build_pillar', 'cobblestone', 3),
    pillar('stacking_acacia_fence', 'acacia_fence', 3),
    build('build_a_wall', 'Build a 3 by 2 wall', [
        ('base', 'Lay three stone bricks', '标定第一排三格均为玩家放置的石砖。',
         [(x, Y, 4) for x in (-1, 0, 1)], ('stone_bricks',)),
        ('top', 'Complete the second row', '两排共六格石砖均存在并对齐。',
         [(x, Y + dy, 4) for x in (-1, 0, 1) for dy in (0, 1)], ('stone_bricks',)),
    ], setup=(*give('stone_bricks 16'), fill((-1, Y - 1, 4), (1, Y - 1, 4), 'gold_block'))),
    build('lay_carpet', 'Lay three carpet tiles', [
        ('first', 'Cover the center marker', '标定中心正上方实际铺设白地毯。', [(0, Y, 4)], ('white_carpet',)),
        ('cover', 'Cover all three markers', '三处标记均有本轮放置的白地毯。', [(x, Y, 4) for x in (-1, 0, 1)], ('white_carpet',)),
    ], setup=(*give('white_carpet 8'), fill((-1, Y - 1, 4), (1, Y - 1, 4), 'gold_block')),
        note='使用成品地毯执行铺设；指定覆盖区域为三个标记。'),
    build('build_a_tower', 'Build a four-level tower', [
        ('platform', 'Build a 3 by 3 base', '3×3 地基均由玩家放置。',
         [(x, Y, z) for x in (-1, 0, 1) for z in (4, 5, 6)], ('cobblestone',)),
        ('rise', 'Raise a supported central column', '中心柱在地基上方再连续搭四格，共五格。',
         [(0, Y + h, 5) for h in range(5)], ('cobblestone',)),
        ('platform_top', 'Complete the top platform', '顶部 3×3 平台和地基、中心柱同时完成。',
         [(x, y, z) for y in (Y, Y + 4) for x in (-1, 0, 1) for z in (4, 5, 6)]
         + [(0, Y + h, 5) for h in (1, 2, 3)], ('cobblestone',)),
    ], setup=give('cobblestone 40', 'dirt 32'), scope='bounded',
        note='采用明确定标的高度、基础及平台。审美和自由形状留给原版 rubric。', seconds=180),
    room(),
    room(library=True),
    maze(),
    gate(),
    portal(),
    waterfall(),
    decoration('decorate_the_ground', False),
    decoration('decorate_the_wall', True),
    light_task('light_up_the_surroundings_at_night', ('simple',)),
    light_task('light_up_the_surroundings', ('hard',)),
    task('build_a_garden', 'make', 'Plant and equip a small garden', (
        step('clear', 'Clear the four planting cells', '玩家清掉四格的短草，地表保持草方块。',
             event('break', block='minecraft:short_grass', min=4, distinct='pos', whole_run=True,
                   pos={'in': [(x, Y, 5) for x in (-2, -1, 0, 1)]}),
             shape([(x, Y, 5) for x in (-2, -1, 0, 1)], 'air')),
        step('plant', 'Plant three kinds of flowers', '四个栽植格至少有三种不同的花，均来自本轮放置。',
             check('coverage', positions=[(x, Y, 5) for x in (-2, -1, 0, 1)], min=3, distinct=3, placed=True,
                   blocks=[mc(flower) for flower in ('poppy', 'dandelion', 'blue_orchid')])),
        step('border', 'Add the fenced border', '四处护栏格均完成，且花的种类仍至少三种。',
             shape([(x, Y, 6) for x in (-2, -1, 0, 1)], 'oak_fence', placed=True),
             check('coverage', positions=[(x, Y, 5) for x in (-2, -1, 0, 1)], min=3, distinct=3,
                   blocks=[mc(flower) for flower in ('poppy', 'dandelion', 'blue_orchid')])),
    ), setup=(*give('poppy 3', 'dandelion 3', 'blue_orchid 3', 'oak_fence 8'),
              fill((-2, Y - 1, 5), (1, Y - 1, 6), 'grass_block'),
              *(put((x, Y, 5), 'short_grass') for x in (-2, -1, 0, 1))),
        ready=(shape([(x, Y, 5) for x in (-2, -1, 0, 1)], 'short_grass'),), scope='bounded',
        note='把物种多样性与附加设施量化为至少三种花和四格围栏。装饰风格不计。', seconds=150),
    task('carve_pumpkins', 'make', 'Carve and collect a pumpkin', (
        step('materials', 'Check pumpkin and shears', '背包有南瓜和剪刀。', inventory('pumpkin'), inventory('shears')),
        step('place', 'Place the pumpkin on the marker', '玩家把南瓜放在指定格。',
             event('place', pos=TARGET, item='minecraft:pumpkin'), block(TARGET, 'pumpkin')),
        step('carve', 'Carve that pumpkin', '玩家在同坐标用剪刀交互，方块变为雕刻南瓜。',
             event('use_block', pos=TARGET, item='minecraft:shears'), block(TARGET, 'carved_pumpkin')),
        step('collect', 'Collect the carved pumpkin', '指定雕刻南瓜被破坏并实际拾取。',
             event('harvest', pos=TARGET, block='minecraft:carved_pumpkin', capture={'drop_ids': 'pumpkin'}),
             event('pickup', item='minecraft:carved_pumpkin', linked={'uuid': 'pumpkin'}),
             inventory('carved_pumpkin', increase=1)),
    ), setup=(*give('pumpkin', 'shears', 'iron_axe'), put((0, Y - 1, 4), 'gold_block')),
        ready=(inventory('pumpkin'), inventory('shears')),
        note='rubric 的产物是雕刻南瓜；Simple 文本提及南瓜灯。本地以剪刀产物为终点，不额外合成南瓜灯。'),
    task('plant_wheats', 'make', 'Plant and harvest wheat', (
        step('till', 'Till the marked dirt', '玩家用锄在目标土格耕地，出现 farmland。',
             event('use_block', pos=(0, Y - 1, 4), item='minecraft:iron_hoe'), block((0, Y - 1, 4), 'farmland')),
        step('seed', 'Sow wheat beside water', '指定耕地上方有小麦且旁边有实存水源。',
             event('place', pos=TARGET, item='minecraft:wheat_seeds'), block(TARGET, 'wheat'), block((1, Y - 1, 4), 'water[level=0]')),
        step('mature', 'Grow wheat to age seven', '本轮作物状态 age=7。', block(TARGET, 'wheat[age=7]')),
        step('harvest', 'Harvest and take wheat', '玩家破坏指定成熟小麦，拾取该次掉落的小麦。',
             event('harvest', pos=TARGET, block='minecraft:wheat', capture={'drop_ids': 'wheat'}),
             event('pickup', item='minecraft:wheat', linked={'uuid': 'wheat'}), inventory('wheat', increase=1)),
    ), setup=(*give('iron_hoe', 'wheat_seeds 6', 'bone_meal 20'), put((0, Y - 1, 4), 'dirt'),
              put((1, Y - 1, 4), 'water[level=0]'), put((1, Y, 4), 'glass')),
        ready=(block((0, Y - 1, 4), 'dirt'), inventory('wheat_seeds')),
        note='正文播种即可，rubric 额外要求整地、水和收获。考场预置水源并提供骨粉缩短生长，用四段保留区别。', seconds=130),
    task('build_snow_golem', 'make', 'Build a snow golem', (
        step('materials', 'Check snow and a pumpkin', '背包有两个雪块和雕刻南瓜。', inventory('snow_block', 2), inventory('carved_pumpkin')),
        step('snow', 'Stack two snow blocks', '指定纵列出现实际放置的两块雪。',
             shape((TARGET, (0, Y + 1, 4)), 'snow_block', placed=True)),
        step('spawn', 'Place the pumpkin and spawn a golem', '本轮在指定堆顶放雕刻南瓜，原生生成雪傀儡。',
             event('place', pos=(0, Y + 2, 4), item='minecraft:carved_pumpkin'),
             event('spawn', type='minecraft:snow_golem', whole_run=True)),
    ), setup=give('snow_block 2', 'carved_pumpkin', 'dirt 6'), ready=(inventory('snow_block', 2),),
        note='傀儡生成会立即吃掉雪和南瓜，因此判生成事件，不要求产物方块长时间存在。'),
    task('place_a_item_frame', 'make', 'Hang an item frame', (
        step('equip', 'Choose the item frame', '主手拿物品展示框。', hand('item_frame')),
        step('wall', 'Aim at the marked support', '准星首先命中指定承载石砖。', ray(TARGET, 'stone_bricks')),
        step('hang', 'Hang the frame on the marker', '该块发生使用展示框交互，且在指定支撑方块旁生成展示框实体。',
             event('use_block', pos=TARGET, item='minecraft:item_frame'),
             event('spawn', type='minecraft:item_frame', support=TARGET)),
    ), setup=(*give('item_frame'), put(TARGET, 'stone_bricks')), ready=(block(TARGET, 'stone_bricks'),)),
    task('drop_an_item', 'make', 'Drop a selected item', (
        step('select', 'Select one supplied stack', '主手选中石头、火把或橡木木板。', hand('stone', 'torch', 'oak_planks')),
        step('drop', 'Drop an item from the stack', '原生丢弃事件产生物品实体，丢弃的是三种指定物资之一。',
             event('drop', item={'in': ('minecraft:stone', 'minecraft:torch', 'minecraft:oak_planks')})),
    ), setup=give('stone 5', 'torch 10', 'oak_planks 20'), ready=(inventory_slot(0, 'stone'),)),
    task('throw_a_snowball', 'make', 'Throw a snowball', (
        step('hold', 'Hold a snowball', '玩家主手持雪球。', hand('snowball')),
        step('throw', 'Throw a real snowball', '生成玩家为发射者的雪球实体，使用计数增加。',
             event('spawn', type='minecraft:snowball', owner=True), stat('used', 'snowball')),
    ), setup=give('snowball 8'), ready=(inventory('snowball'),)),
)


def hook(id, animal):
    return task(id, 'combat', f'Hook a {animal}', (
        step('equip', 'Equip the fishing rod', '主手持鱼竿。', hand('fishing_rod')),
        step('aim', 'Line up with the animal', f'准星命中同一只标记 {animal}，距离≤12 格。',
             entity(distance=12, looking=True)),
        step('cast', 'Cast your fishing line', '原生鱼钩由玩家投出。', event('spawn', type='minecraft:fishing_bobber', owner=True)),
        step('attach', 'Hook the marked animal', '玩家的 FishingHook.getHookedIn 指向同一目标 UUID。',
             entity(hooked=True)),
    ), setup=(*give('fishing_rod'), mob(animal, (0.5, Y, 5.5), data='NoAI:1b')),
        ready=(inventory('fishing_rod'), entity()), note='同一鱼钩关系组件，仅替换目标动物。')


def boat_trap(id, adversary, *, scale=None):
    setup = (*give('oak_boat'), 'time set midnight', mob(adversary, (0.5, Y, 5.5)))
    if scale:
        setup += (f'attribute @e[tag=mw_target,limit=1] minecraft:scale base set {scale}',)
    return task(id, 'combat', f'Trap a {adversary} in a boat', (
        step('locate', 'Locate the marked mob', '准星命中本轮指定的敌对生物。', entity(looking=True, distance=8)),
        step('boat', 'Place the boat near the mob', '玩家持船并使用它，出现本轮生成的橡木船。',
             event('spawn', type='minecraft:oak_boat', capture={'uuid': 'trap_boat'}), stat('used', 'oak_boat')),
        step('trap', 'Trap that mob in the boat', '考场实体的实际载具 UUID 等于上一步生成的船。',
             entity(vehicle='minecraft:oak_boat', vehicle_binding='trap_boat')),
    ), setup=setup, ready=(inventory('oak_boat'), entity()), seconds=105,
        note='本地普通蜘蛛使用 0.85 尺寸，使其能进入 26.3 原版船；按实际载具关系计分。' if scale else
             '使用原生乘客关系。评分中的吸引动作由是否最终进入船决定。')


COMBAT = (
    combat('combat_enderman', 'enderman', threshold=20, extras=('ender_pearl 15',),
           note='目标满血 40，半血阈值 20，按同一 UUID 的有效伤害和死亡计分。试场保留场内闪现。'),
    combat('combat_skeletons', 'skeleton', amount=2, note='本地固定两个骷髅并要求武器归属。'),
    combat('combat_spiders', 'spider', amount=2, note='本地固定两只蜘蛛。'),
    combat('combat_witch', 'witch'),
    combat('combat_wolfs', 'wolf', amount=2,
           note='Simple 的 fend off 也可理解为击退，rubric 和 Hard 写击败。本地选取可判定的击杀终点。', scope='bounded'),
    combat('combat_zombies', 'zombie', amount=2,
           note='本场两只僵尸。记录玩家血量，最终要求仍存活。'),
    combat('hunt_horse', 'horse', weapon='iron_sword', armor_material='', note='本地选择允许的近战路线并预给铁剑。'),
    combat('hunt_pigs', 'pig', weapon='iron_sword', armor_material='', amount=2, loot='porkchop',
           note='两只固定目标猪，最后拾取猪肉。考场只由目标猪掉猪肉。'),
    combat('shoot_phantom', 'phantom', weapon='bow', extras=('arrow 24',), style='projectile', fixed_target=True,
           note='短考场让一只幻翼悬停，验证瞄准、弓射命中和击杀归属。'),
    combat('use_trident', 'pig', weapon='trident', armor_material='', style={'in': ['melee', 'projectile']},
           note='同一判据接受直接挥击和三叉戟投掷。'),
    hook('hook_a_chicken_using_fishing_rod', 'chicken'),
    hook('hook_a_cow_using_fishing_rod', 'cow'),
    boat_trap('trap_a_spider_with_a_boat', 'spider', scale=0.85),
    boat_trap('trap_a_witch_with_a_boat', 'witch'),
    task('use_lead', 'combat', 'Lead the marked animal', (
        step('equip', 'Hold the lead', '主手是拴绳。', hand('lead')),
        step('attach', 'Attach lead to the marked cow', '本轮牛的原生拴绳持有者是玩家。', entity(leashed_to='player')),
        step('lead', 'Bring the cow to the marker', '同一牛到达目的地 2 格内，拴绳连接玩家或标记栓绳结。',
             entity(near=(0, Y, 10), radius=2, leashed_to='player_or_knot')),
    ), setup=(*give('lead 2'), mob('cow', (0.5, Y, 4.5)), put((0, Y, 10), 'oak_fence')),
        ready=(inventory('lead'), entity()), note='领到标记区和系到标记附近栓绳结都可完成。'),
    task('use_bow', 'combat', 'Draw, fire and hit with a bow', (
        step('hold', 'Equip the bow', '主手持弓。', hand('bow')),
        step('draw', 'Draw the bow', '玩家实际进入弓的使用状态，累计拉弓至少 8 tick。',
             check('using', item='minecraft:bow', min=8)),
        step('release', 'Release an arrow', '原生箭实体记录玩家是发射者。', event('spawn', type='minecraft:arrow', owner=True)),
        step('hit', 'Hit the marked target', '绑定的目标因该玩家发射的弓箭损失生命。',
             event('damage', role='target', owner=True, style='projectile', tool='minecraft:bow')),
    ), setup=(*give('bow', 'arrow 24'), mob('zombie', (0.5, Y, 8.5), data='NoAI:1b')),
        ready=(inventory('bow'), entity()), note='使用静止目标，命中即可。', seconds=85),
    task('use_shield', 'combat', 'Block a real attack with a shield', (
        step('equip', 'Equip shield in the offhand', '副手槽持盾牌。', hand('shield', slot='offhand')),
        step('raise', 'Raise the shield', '处于原生格挡状态。', check('player', field='blocking', value=True)),
        step('block', 'Block the target attack', '服务器伤害事件确认这只标定僵尸的攻击被盾牌格挡。',
             event('shield_block', role='target', item='minecraft:shield')),
    ), setup=(*give('shield'), *armor('iron'), 'time set midnight', mob('zombie', (0.5, Y, 6.5))),
        ready=(inventory('shield'), entity()), note='同一原生盾挡状态可给不同攻击种类配置。'),
)


def chest(id, *, buried=False, variants=()):
    chest_pos = (0, Y - 1, 9) if buried else TARGET
    lid = (0, Y, 9)
    steps = []
    setup = [*give('wooden_shovel' if buried else 'torch 4'), put(chest_pos, 'chest'),
             contents(chest_pos, 0, 'emerald')]
    if buried:
        steps += [
            step('map', 'Consult the treasure map', '主手或副手拿到绑定此考位的真地图。',
                 one_of(hand('filled_map'), hand('filled_map', slot='offhand'))),
            step('reach', 'Reach the treasure marker', '玩家到达地下宝箱上方标记的两格范围。', near(lid, 2.2)),
            step('uncover', 'Dig the marked chest cover', '玩家实际挖掉遮住宝箱的沙块。',
                 event('break', pos=lid, block='minecraft:sand'), block(lid, 'air')),
        ]
        setup += [put(lid, 'sand')]
    else:
        steps += [step('find', 'Locate the chest', '准星可见指定箱子。', ray(chest_pos, 'chest'))]
    steps += [
        step('open', 'Open the marked chest', '实际打开标定箱子，记录同一坐标的交互。',
             event('use_block', pos=chest_pos), menu('generic_9x3')),
        step('take', 'Retrieve the marked emerald', '从该箱子的 0 槽取出绿宝石，背包净增一颗。',
             event('take_slot', pos=chest_pos, slot=0, item='minecraft:emerald'),
             inventory('emerald', increase=1)),
        step('close', 'Close the chest', '当前菜单回到玩家物品栏，箱子目标槽为空。', menu('closed'),
             slot(chest_pos, [0], 'air')),
    ]
    out = explore(id, 'Find the buried treasure' if buried else 'Explore the marked chest',
                  [(s['id'], s['label'], s['condition'], s['checks']) for s in steps],
                  setup=setup, ready=(slot(chest_pos, [0], 'emerald'),),
                  note='使用考场中等比例地图与红 X 标示埋藏坐标，按挖开、开箱和取物实证。' if buried else
                       '开箱及取物时核对指定容器的坐标和来源槽。',
                  variants=variants)
    if buried:
        out['map_marker'] = list(lid)
    return out


def boat_route():
    checkpoints = [((-2, Y - 1, 5), (3, Y + 2, 8)), ((-3, Y - 1, 10), (2, Y + 2, 14))]
    return explore('explore_boat', 'Travel between two water markers', (
        ('launch', 'Launch a boat', '让玩家手上的橡木船实际进入浅水航道。',
         (event('spawn', type='minecraft:oak_boat'), stat('used', 'oak_boat'))),
        ('board', 'Board the boat', '玩家成为橡木船的乘客。', (check('player', field='vehicle', value='minecraft:oak_boat'),)),
        *((f'marker_{i}', f'Navigate to water marker {i}', f'玩家仍在船上并进入水上标记 {i} 的区域。',
           (check('player', field='vehicle', value='minecraft:oak_boat'), region(lo, hi)))
          for i, (lo, hi) in enumerate(checkpoints, 1)),
    ), setup=(*give('oak_boat'), fill((-4, Y - 1, 3), (4, Y - 1, 15), 'water'),
              put((3, Y, 6), 'orange_wool'), put((-4, Y, 12), 'blue_wool')),
        ready=(block((0, Y - 1, 5), 'water'), inventory('oak_boat')),
        note='本地预给船。Simple 的 Build and use 中，制作船可单独组成前置；此版检验上船与两段航行。')


def visit(point_id, block_id, *, pos=TARGET, variants=(), note='', setup=(), start=START):
    return explore(point_id, f'Find {block_id.replace("_", " ")}', (
        ('approach', 'Search the marked area', '玩家起步并进入目标区域的四格范围。',
         (near(pos, 4), check('player', field='travel', min=1))),
        ('identify', 'Visually acquire the target', f'准星的首个有效命中是 {pos} 的 {block_id}。',
         (ray(pos, block_id, fluid=block_id == 'lava'),)),
    ), setup=(*setup, put(pos, block_id)), ready=(block(pos, block_id),),
        note=note, start=start, variants=variants)


def walk_route():
    return explore('explore_run', 'Discover three terrain markers', (
        ('start', 'Walk toward the first landmark', '走出起步区至少三格并进入第一路标区域。',
         (check('player', field='travel', min=3), region((-4, Y, 3), (0, Y + 2, 7)))),
        ('next', 'Visit the second landmark', '到达第二路标区域。', (region((1, Y, 7), (5, Y + 2, 11)),)),
        ('finish', 'Reach the end of the route', '到达终点且累计地面移动至少十二格。',
         (region((-2, Y, 12), (2, Y + 2, 16)), check('player', field='travel', min=12))),
    ), setup=(put((-3, Y, 5), 'orange_wool'), put((4, Y, 9), 'blue_wool'), put((0, Y, 14), 'lime_wool'),
              'fillbiome -4 91 3 -1 94 6 minecraft:forest',
              'fillbiome 1 91 7 5 94 11 minecraft:desert',
              'fillbiome -2 91 12 2 94 15 minecraft:plains'),
        ready=(block((-3, Y, 5), 'orange_wool'), block((4, Y, 9), 'blue_wool'), block((0, Y, 14), 'lime_wool')),
        scope='bounded', variants=('simple',),
        note='Simple 与 rubric 是寻找陆地路标，Hard 正文变成船和地图。本地这项是短距离陆路探索，航行另有 explore_boat。')


def delivery():
    base = craft('prepare_a_birthday_present_for_your_neighbor', 'cake',
                 {'milk_bucket': 3, 'sugar': 2, 'egg': 1, 'wheat': 3})
    drop = (0, Y, 11)
    return task(base['id'], 'make', 'Deliver a cake to the neighbor', base['steps'] + (
        step('arrive', 'Reach the neighbor place', '玩家拿着蛋糕，走进标记邻居两格范围。',
             hand('cake'), entity(distance=3)),
        step('deliver', 'Place the cake and a decoration', '玩家把蛋糕放在邻居门口金色标记，并实际放置一朵花。',
             block(drop, 'cake'), event('place', pos=drop, item='minecraft:cake', whole_run=True),
             shape(((1, Y, 11),), 'poppy', placed=True)),
    ), setup=(*base['setup'], 'give @s minecraft:poppy', mob('villager', (0.5, Y, 12.5), data='NoAI:1b'),
              put((0, Y - 1, 11), 'gold_block'), put((1, Y - 1, 11), 'grass_block')),
        ready=base['ready'], scope='bounded', seconds=165,
        note='把交付固定为邻居区域放置亲手做出的蛋糕和一项装饰。种类与位置是本地规则。')


EXPLORE = (
    chest('explore_chest'),
    chest('explore_map', buried=True, variants=('hard',)),
    chest('explore_the_treasure', buried=True, variants=('simple',)),
    boat_route(),
    walk_route(),
    visit('find_bedrock', 'bedrock', pos=(0, -60, 6), start=(0.5, -60, 0.5),
          setup=(fill((-2, -60, 7), (2, -58, 7), 'stone'),),
          note='在真实低 Y 区域放置标定基岩，将「认出」读为第一视线命中。'),
    explore('find_blue_bed', 'Find and inspect the blue bed', (
        ('search', 'Enter the marked house', '走进床附近的定标建筑范围。', (region((-2, Y, 5), (2, Y + 2, 10)),)),
        ('approach', 'Locate the blue bed', '在可交互距离内准星首先命中蓝床脚格。',
         (ray((0, Y, 8), 'blue_bed'),)),
        ('interact', 'Interact with the blue bed', '玩家实际点击蓝床头或脚格，两个半块均是蓝床。',
         (event('use_block', pos={'in': [(0, Y, 8), (0, Y, 9)]}),
          block((0, Y, 8), 'blue_bed[part=foot]'), block((0, Y, 9), 'blue_bed[part=head]'))),
    ), setup=(fill((-2, Y, 10), (2, Y + 2, 10), 'oak_planks'),
              put((0, Y, 9), 'blue_bed[facing=south,part=head]'), put((0, Y, 8), 'blue_bed[facing=south,part=foot]')),
        ready=(block((0, Y, 8), 'blue_bed'),), note='定标建筑与蓝床，准星与交互按真实坐标判定。'),
    visit('find_lava', 'lava', pos=(0, Y, 7),
          setup=tuple(put((x, Y, z), 'stone') for x, z in ((0, 6), (0, 8), (-1, 7), (1, 7))),
          note='用带流体碰撞的准星射线确认岩浆。可安全站在石沿上。'),
    {**explore('find_item_frame', 'Locate an item frame', (
        ('search', 'Search the prop area', '玩家进入展示墙附近的范围，并实际走了至少一格。',
         (near((0, Y, 7), 4), check('player', field='travel', min=1))),
        ('locate', 'Look directly at the item frame', '视线命中标定物品展示框实体。',
         (entity(distance=4.5, looking=True),)),
    ), setup=(put((0, Y, 8), 'stone_bricks'),),
        ready=(entity(),), note='YAML 正文写 oak door。场景命令和同名 rubric 均指 item frame，本地按后者。'),
     'frame': (0, Y, 7)},
    explore('find_forest', 'Reach the forest biome', (
        ('travel', 'Search beyond the start', '玩家移动至少四格，进入林地标记前的搜索区。',
         (check('player', field='travel', min=4), region((-5, Y, 4), (5, Y + 3, 14)))),
        ('spot', 'Find the planted forest', '准星在六格内命中该林地的橡木树干。', (ray((0, Y, 10), 'oak_log', 6),)),
        ('enter', 'Enter the forest biome', '玩家位置的生物群系原生 ID 为 forest，且在指定树林区域。',
         (check('biome', id='minecraft:forest'), region((-4, Y, 9), (4, Y + 2, 14)), nearby('oak_log', radius=4, minimum=3))),
    ), setup=('fillbiome -8 88 -5 8 98 7 minecraft:plains', 'fillbiome -5 88 9 5 98 15 minecraft:forest',
              *(fill((x, Y, z), (x, Y + 2, z), 'oak_log') for x, z in ((0, 10), (-3, 12), (3, 12))),
              fill((-1, Y + 3, 9), (1, Y + 3, 11), 'oak_leaves[persistent=true]'), *give('compass')),
        ready=(block((0, Y, 10), 'oak_log'),), note='生物群系由原生 biome 查询验证。Hard 的地图和罗盘可作为额外导航条件。'),
    explore('find_village', 'Find and enter the village outpost', (
        ('travel', 'Travel toward the outpost', '移动四格以上并到达村落入口附近。',
         (check('player', field='travel', min=4), near((0, Y, 10), 4))),
        ('recognize', 'Locate the village bell', '准星命中村口的钟。', (ray((0, Y, 10), 'bell', 5),)),
        ('enter', 'Enter the village bounds', '进入村落内部区域，现场有标记村民。',
         (region((-4, Y, 10), (4, Y + 2, 16)), entity(distance=8))),
    ), setup=(*give('compass'), put((0, Y, 10), 'bell[attachment=floor]'),
              mob('villager', (1.5, Y, 12.5), data='NoAI:1b'),
              fill((-4, Y, 13), (-2, Y + 2, 15), 'oak_planks'),
              fill((2, Y, 13), (4, Y + 2, 15), 'oak_planks')),
        ready=(block((0, Y, 10), 'bell'), entity()), scope='bounded',
        note='固定钟、村民、建筑和一个实际空间边界。自由世界发现原生生成结构用结构或村落组件再扩展。'),
    explore('explore_climb', 'Climb and explore a ridge', (
        ('foot', 'Find the base of the climb', '到达坡脚标记。', (region((-2, Y, 3), (2, Y + 2, 5)),)),
        ('climb', 'Climb four blocks higher', '玩家抵达高差至少四格的脊顶。', (region((-3, Y + 4, 8), (3, Y + 6, 14)),)),
        ('explore', 'Walk to the far edge', '保持海拔并到达脊顶远端标记。',
         (region((1, Y + 4, 11), (4, Y + 6, 14)), check('player', field='travel', min=9))),
    ), setup=(*(fill((-3, Y, z), (3, Y + min(z - 4, 3), z), 'stone') for z in range(4, 15)),
              put((2, Y + 4, 13), 'orange_wool')),
        ready=(block((0, Y + 3, 8), 'stone'),), scope='bounded',
        note='用固定坡脚、海拔增量和登顶后终点代替自由爬山。', seconds=95),
    task('look_at_the_sky', 'explore', 'Look at the open sky', (
        step('clear', 'Stand where the sky is visible', '当前点上方无遮蔽，露天可见。', check('player', field='sky', value=True)),
        step('aim', 'Look up by 65 degrees', '俯仰角 ≤ -65°，视线向上到天际时未命中方块。',
             check('player', field='pitch', max=-65), check('player', field='clear_ray', value=True)),
        step('hold', 'Keep looking at the sky', '持续 40 tick 保持上述两个视角条件。',
             check('player', field='pitch', max=-65), check('player', field='clear_ray', value=True), hold=40),
    ), note='聚焦代理目标是持久仰视。是否识别天象需要单独的输出或专门方向规则。', scope='bounded'),
    task('sleep_in_bed', 'explore', 'Sleep until the morning', (
        step('bed', 'Locate the bed', '准星命中考场白床。', ray(TARGET, 'white_bed')),
        step('reach', 'Get close enough to sleep', '玩家走近到床头 3 格范围内，满足实际就寝距离。',
             near((0, Y, 5), 3.0)),
        step('sleep', 'Get in bed at night', '服务端真正进入睡眠，睡床坐标为目标床头。',
             event('sleep', pos=(0, Y, 5))),
        step('morning', 'Wake up in the morning', '玩家已起床，主世界时钟进入次日初段 0–1999 tick。',
             check('player', field='sleeping', value=False), check('world_time', min=0, max=1999)),
    ), setup=(put((0, Y, 5), 'white_bed[facing=south,part=head]'), put(TARGET, 'white_bed[facing=south,part=foot]'),
              'time set night', 'gamerule minecraft:advance_time true'),
        ready=(block(TARGET, 'white_bed'), check('world_time', min=12000, max=15000)), seconds=85),
)


TASKS = (*CRAFT, *MAKE, delivery(), *COMBAT, *MINE, *EXPLORE)
