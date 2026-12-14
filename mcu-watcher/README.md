# MCU Watcher

Minecraft Java 26.3 Fabric 微评测 Mod。内置 **87 个任务、323 个检查点**，覆盖制作与加工、世界内操作、战斗与实体、采掘与收集、移动与探索。每轮先搭建独立考场，再按顺序检查原生游戏状态和玩家事件。HUD 显示当前任务与分段时间，JSONL 保留判定当时的状态、事件证据和时间。任务和计时可离线运行。

内置题库从 MCU-Turbo 的 Simple／Hard 整理而来，包含 85 个上游对应任务和 2 个本地补充题。`scope: "bounded"` 表示检查明确限定的场景，`scope: "partial"` 表示只计可客观复现的子目标，例如固定瀑布的水源和连续下落水柱。任务按本地考场规格评分。 [MCU 源码及任务](https://github.com/CraftJarvis/MCU) · [MCU 论文](https://arxiv.org/abs/2310.08367)

## 安装并开始一轮

1. 在 HMCL 或其他启动器中创建 **Minecraft Java 26.3** 实例，使用 **Java 25** 和 **Fabric Loader 0.20.1**。将 `mcu-watcher-0.3.0.jar` 和 `fabric-api-0.169.0+26.3.jar` 放进该实例的 `mods/`。这套版本是本地验证组合。SpeedRunIGT 可选，只有安装后才会接收分段。
2. 启动游戏，创建一个单人考试存档，开启允许作弊／命令。建议用超平坦世界并在原点附近进入主世界。进入后输入 `/mcu_watch enable`。启用标记保存在当前存档，后续进入同一存档时直接选题即可。
3. 在游戏画面按 **F8**，可以按英文题名或任务 ID 搜索，右侧按钮切换类别。点击一条结果，再点**开始**。等待考场加载，按左上角 HUD 的当前步骤操作。
4. HUD 显示 **PASSED** 就完成了。按 F8 选下一题或重试，点击**结束**可中止当前题。退出前可以查看 `mcu-watcher/events.jsonl`。

**请用专用存档。** 开题会改原点附近的地形和实体，清空背包、经验和状态效果，重置游戏规则、时间及天气，再发放本题道具。仅支持在已启用的本地单人主世界开始评测。若提示区块未加载，请回到原点附近，等区块出现后再开题。

| 游戏内入口 | 用途 |
| --- | --- |
| `/mcu_watch enable` | 给当前考试存档启用 Watcher。需要允许命令。 |
| `/mcu_watch start <task_id>` | 直接开题。Tab 补全任务 ID。 |
| `/mcu_watch status` | 查看运行、通过、失败或中止以及完成步数。 |
| `/mcu_watch stop` | 中止当前题，写入终态。 |
| `/mcu_watch reload` | 重新读取题包与设置。需要允许命令。已开始的回合沿用开题时的定义。 |

F8 可以在 Minecraft 的“选项 → 控制 → 按键绑定 → MCU Watcher”修改。菜单按钮和提示内置简体中文与英文，题名、HUD 步骤使用任务定义中的标签。

#### 六个上手任务

| 搜索 ID | 在游戏里怎么做 | HUD 的步骤 |
| --- | --- | --- |
| `craft_the_crafting_table` | 按 E，在个人 2×2 格子放 1 个橡木原木并取出木板。四格各放 1 块木板，取出工作台。 | 确认原木 → 打开制作格 → 取出木板 → 四格有木板 → 取出工作台 |
| `mine_diamond_ore` | 手持铁镐，对准面前露出的钻石矿，按住左键采掉，再走过去拾取原掉落。 | 准星命中 → 工具合格 → 采收指定矿 → 拾取同一个掉落实体 |
| `dig_three_down_and_fill_one_up` | 保持站在起点，鼠标向正下方，用铁铲挖三格。按 2 换泥土，看向坑底，跳起时右键放 1 块。 | 依次挖三格 → 补回最底格且上两格保持空 |
| `make_fire_with_flint_and_steel` | 用手中的打火石右键点前方地面上红色下界岩的顶面。 | 持打火石 → 在指定下界岩点火 → 上方出现火焰 |
| `combat_enderman` | 穿着已配好的钻石甲，持钻石剑靠近并对准末影人。左键攻击，等攻击冷却再挥剑，追踪闪现后的目标。 | 对准考场末影人 → 首次有效伤害 → 同一目标血量 ≤20 → 玩家击杀 |
| `explore_run` | 依次跑到橙色、蓝色、绿色羊毛路标旁。三个路标的 (X, Z) 是 (−3, 5)、(4, 9)、(0, 14)。 | 到橙色区且累计移动 ≥3 格 → 到蓝色区 → 到绿色区且累计移动 ≥12 格 |

## 设置

实例首次启动会生成 `config/mcu-watcher/settings.json`。在 F8 菜单切换 HUD 会写入文件。手动编辑参数后，在有命令权限的考场用 `/mcu_watch reload`，也可以重启游戏。

| 键 | 默认值 | 含义 |
| --- | --- | --- |
| `hudVisible` | `true` | 是否叠加任务进度。录制纯视觉 agent 输入时可以关闭。 |
| `hudAnchor` | `"top-left"` | `"top-left"` 或 `"top-right"`。 |
| `maxHudSteps` | `8` | 同屏步骤行数，可用范围 3–10。 |
| `showLiveState` | `true` | 展示任务定义的实时状态，例如钻石计数或目标血量。 |
| `speedRunIgt` | `true` | 在装有兼容 SpeedRunIGT 时同步其计时器。 |

## DIY 与 agent 接入

- [编写任务包](docs/task-packs.md)。新增或覆盖任务时把 JSON 放到 `config/mcu-watcher/tasks/`。常见采矿、制作、建造、战斗和探索可直接改参数。新类型可以组合现有判据，或给 Java 引擎添加传感器。
- [键鼠 agent、Python 和 MineStudio](docs/agent-integration.md)。实时 Minecraft 走原生键鼠与 JSONL，兼容已有桌面控制器。MCU 的 MineStudio 1.16.5 走 Python 回调和原生 `env.step()`，附有六题复现实验和负例。

## 从源码构建

本目录可以单独作为 Git 仓库。安装 JDK 25，将 `JAVA_HOME` 指向该 JDK。Gradle Wrapper 会获取构建依赖。

```powershell
.\gradlew.bat build
```

```sh
bash gradlew build
```

发布或安装使用 `build/libs/mcu-watcher-0.3.0.jar`。同目录的 `-sources.jar` 用于阅读源码。开发时可用 `gradlew runClient` 启动测试客户端。`.github/workflows/build.yml` 检查题库与源码是否同步，并产出构建文件。

```text
src/main/java/org/mcuwatcher/       游戏界面、设置、判定引擎和实时传感器
src/main/resources/               Fabric 元数据、语言和打包用题库
adapter/                          Python 遥测、任务模板、MineStudio 适配
docs/                             题包和 agent 接入文档
```

License: MIT. See [LICENSE](LICENSE).

### English quick start

Run the release JAR with Minecraft Java 26.3, Java 25, Fabric Loader 0.20.1 and Fabric API 0.169.0+26.3. Create a disposable single-player world with commands enabled, type `/mcu_watch enable` near the Overworld origin, then press **F8** to select and start a task. Use `/mcu_watch status` for a concise result. Per-checkpoint evidence is appended to `<instance>/mcu-watcher/events.jsonl`. Install the Python package with `python -m pip install -e ./adapter`. Custom JSON task packs go in `<instance>/config/mcu-watcher/tasks/`. The same Python package provides six stock MineStudio 1.16.5 profiles via `watcher_callbacks()`.
