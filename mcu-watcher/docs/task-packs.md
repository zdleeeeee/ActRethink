# 编写 Watcher 任务包

题包是 UTF-8 JSON。安装 [Python 工具](agent-integration.md) 后，可以调用现有模板生成 JSON，也可以直接编辑。模板调用与生成文件都能放在自己的项目版本控制中。Mod 加载 `config/mcu-watcher/tasks/*.json`。任务 ID 与内置题相同会覆盖原题，两个外部文件使用同一 ID 会报错。把题包放进实例后重启，或进考场执行 `/mcu_watch reload`。请审阅题包的 `setup`。它会在考场里运行 Minecraft 命令。

配置错误会写入 Minecraft 日志和 Watcher 的 `config_error` 事件。游戏首次启动遇到无效的配置时用内置题库和默认 HUD。运行中执行 `/mcu_watch reload` 失败则继续使用上一次有效配置，修复后可以再次加载。

## 用模板新增一题

在本 repo 根目录安装 `python -m pip install -e ./adapter`。把示例的输出路径换成你的实例目录并运行即可。

```python
from pathlib import Path

from mcu_watcher.catalog import resource
from mcu_watcher.catalog_rules import harvest

gold = harvest(
    'mine_gold_ore_demo', 'gold_ore', 'iron_pickaxe', 'raw_gold',
    title='Mine gold and pick up its own drop', pos=(0, 92, 4),
    seconds=60, note='Use the supplied iron pickaxe in this exam.',
)
resource(Path('config/mcu-watcher/tasks/gold.json'), tasks=[gold])
```

开题命令为 `/mcu_watch start mine_gold_ore_demo`。按顺序检查准星、主手、开采和拾取。采收时绑定真实掉落 UUID。单独 `/give` 一份同名物品无法满足拾取判据。已有的五类常用模板在 [catalog_rules.py](../adapter/src/mcu_watcher/catalog_rules.py)。

| 场景 | 模板及常见组合 |
| --- | --- |
| 制作或加工 | `craft`，组合 `menu`、`slot`、`inventory` 与 `craft`／`take_slot` 事件。自定义加工可从实际炉槽和原生取件事件开始。 |
| 世界内操作和建造 | `build`，组合 `block`、`shape`、`coverage`、`light` 和 `place`／`use_block`／`fluid_reaction`。同一外观可以另外要求本轮玩家实际放置。 |
| 战斗及实体交互 | `combat`，组合 `entity`（角色、视线、血量等）、装备、`damage`、`death`。可用 UUID 连接多个分步。 |
| 采掘及采集 | `harvest` 或 `excavate`，分别验证开采与原掉落的归属，或按顺序验证特定方块的挖掘和回填。 |
| 移动及探索 | `explore`，组合 `region`、`near`、`ray_block`、`nearby`、`biome` 或 `player.travel`。 |

## 用分步规格组合传感器

题包根对象为 `{"schema": 1, "minecraft": "26.3", "tasks": [...]}`。完整可用的 JSON 见 [内置题库](../src/main/resources/microeval/watcher_catalog.json)。推荐先在 [catalog_tasks.py](../adapter/src/mcu_watcher/catalog_tasks.py) 里找类似任务。

- 任务需有 `id`、`family`、`title`、`steps`。`id` 和步骤 ID 用小写英文字母、数字及下划线，首字符为字母。`family` 可用 `craft`、`make`、`combat`、`mine`、`explore`，与 F8 的分类对应。
- `setup` 是开局命令列表，按 26.3 的语法填写，每项省略开头的 `/`。`start` 是 `[x,y,z]`，`yaw`、`pitch` 是开局朝向。默认模板以 `(0.5,92,0.5)` 起步。基础重置范围为 X −10 到 10、Z −6 到 18，纵向基于起始高度。`ready` 是开题前必须满足的状态条件，例如工具已发放、指定方块存在。`seconds` 为按 20 tick/s 定义的游戏内时间预算。
- 一步包含 `id`、`label`、`condition`、`checks` 和 `hold`。`label` 显示在 HUD，`condition` 供人或 agent 阅读，`checks` 才驱动判定。一步内默认所有检查都满足。用 `one_of(...)` 表达候选条件。`hold` 是连续满足的服务器 tick 数，瞬时单次事件、采收和取件通常用 `hold=1`。
- `inventory_slot(0, "stone")` 读取玩家物品栏第一格。`slot(pos, [0], "iron_ore")` 读取指定坐标容器的第 0 格。配方网格使用对应菜单类型及其槽位索引，例如个人制作栏 0 为结果，1–4 为原料。制作步骤可结合结果槽读取和原生取件事件，支持玩家很快取完结果。
- 事件可用 `capture` 把事件字段保存成变量，再用 `linked` 在后续步骤引用。检查引擎默认从上一个已确认事件继续，`whole_run=True` 可在整轮查找事件。带长时间状态的步骤尽量在最后设定复核，先前通过的步骤会留在日志里。
- `hud` 可选，用于配置实时展示。`scope` 用 `objective`、`bounded` 或 `partial` 标明规格，`note` 记录取舍，`variants` 可记录适用的来源档位。

已有的检查名与事件名可以在 [Python 校验清单](../adapter/src/mcu_watcher/catalog.py) 中查阅，字段通过 [WatcherSensors](../src/main/java/org/mcuwatcher/WatcherSensors.java) 和 [WatcherEvents](../src/main/java/org/mcuwatcher/WatcherEvents.java) 解析。新增传感器时更新 Java 实现和校验清单，写一题最小正例与可构造的反例。对题包优先验证三件事，开局 `ready` 达标、真实动作按序产生分段、提前发放同名道具或在错误坐标操作不会跳过事件。

修改内置题库时，把改动落在 `catalog_tasks.py` 后重新生成资源。

```sh
python -m mcu_watcher.catalog --output src/main/resources/microeval/watcher_catalog.json
python -m mcu_watcher.catalog --check src/main/resources/microeval/watcher_catalog.json
```
