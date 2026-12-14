# 键鼠 agent、Python 和 MineStudio

Watcher 的判据与策略分开。桌面客户端接收原生键鼠，MineStudio 接收 `env.step(action)`。两端都能写同一版 JSONL 遥测。模型、屏幕采集、控制频率、动作解码与推理循环由你的 agent 配置。

## HMCL 或其他实时客户端

1. 在专用单人考场用 F8 或 `/mcu_watch start <task_id>` 开题。你已有的键鼠控制器可以输入同样的命令和动作。使用游戏画面作观测时，可在 F8 或配置里隐藏 Watcher HUD。
2. agent 用原生 Minecraft 控制键游玩。先读到对应任务的 `started` 再开始执行，读到 `split` 更新当前目标，读到 `finished` 收回按键、保存结果或换题。用 `session` 和 `run` 区分追加文件中的多次运行。
3. 在本项目目录安装轻量 Python 工具并读取游戏实例的日志，无需 MineStudio 或模型 API。

```sh
python -m pip install -e ./adapter
python -m mcu_watcher.telemetry /path/to/instance/mcu-watcher/events.jsonl --follow --task mine_diamond_ore
```

也可用 `from mcu_watcher.telemetry import events` 在自己的循环里读取。`follow=True` 是阻塞迭代，适合在独立读线程运行。脚本会从文件开头读取，接入已有日志时需要按最新 `session` 和 `run` 筛选。`--task` 只筛任务 ID。HUD 和日志代码无需额外进程或 TCP 接口。

## MCU 的 MineStudio 1.16.5

MCU 使用的官方 `mcprec-6.13.jar` 通过其 1.16.5 引擎入口启动。本项目的 Fabric JAR 需要 26.3、Java 25、Fabric Loader 和对应的游戏类。实测把同一发行 JAR 放入独立旧引擎的 `mods/` 后，旧引擎能继续玩，Watcher 的 Java 入口未运行。这里用 MineStudio 的 Python 回调推进分步。

### 安装与复现

已验证组合为 Python 3.10、MineStudio 1.1.6、64 位 Java 8。将官方 `engine.zip` 解压后，`--engine-dir` 应指向包含 `engine/build/libs/mcprec-6.13.jar` 的目录。在 Windows，下面的入口会以临时游戏目录和本地端口启动官方 JAR，然后把 Python 接到运行中的引擎。 [固定引擎归档](https://huggingface.co/CraftJarvis/SimulatorEngine/tree/48d4809cfddc7e2b85295e8c39b3c5e8c6d46ae7)

```powershell
python -m pip install -e './adapter[minestudio]' 'numpy<2' 'opencv-python-headless==4.8.0.74'
python -m mcu_watcher.minestudio_demo --java 'C:/Path/To/Java8/bin/java.exe' --engine-dir 'C:/MineStudio' --out build/minestudio-check
```

更换 `--out` 可以再跑一轮。`--task <id>` 限定任务，可复用。复现入口驱动真实游戏动作，写入 `results.json`、每题 JSONL 和引擎日志，另用空动作验证雪球不会通过。增加 `--probe-fabric build/libs/mcu-watcher-0.3.0.jar` 会额外记录放入旧引擎的 JAR 哈希及 Java 入口是否运行。

### 接入策略

已经由 MineStudio 管理引擎时，可直接用 `MinecraftSim(action_type='env', callbacks=watcher_callbacks(...))`。用上述 Windows 官方 JAR 启动方式时，把回调装到 `open_native_sim` 返回的环境中。

```python
from pathlib import Path

from mcu_watcher.minestudio import watcher_callbacks
from mcu_watcher.native import open_native_sim

with open_native_sim(Path(r'C:\Java8\bin\java.exe'), Path(r'C:\MineStudio'),
                     Path('runs/engine.log')) as env:
    env.callbacks = watcher_callbacks('throw_a_snowball', log='runs/watcher.jsonl')
    obs, info = env.reset()
    while info['watcher']['status'] == 'preparing':
        obs, _, terminated, truncated, info = env.step(env.noop_action())
        if terminated or truncated:
            break

    if info['watcher']['status'] == 'running':
        image = obs['image']  # 策略可以从这里读取当前画面
        action = env.noop_action()
        action['use'] = 1     # 可替换为你的策略解码出的原生动作
        obs, reward, terminated, truncated, info = env.step(action)
        print(info['watcher'])
```

动作键来自环境的 `env.noop_action()`，例如 `forward`、`attack`、`use`、`camera`、`hotbar.1`。`step_actions(env, iterable)` 可逐项执行一段动作，保持环境原有的 episode 边界。`info['watcher']` 有 `task`、`status`、`completed`、`next`、`total`。可用 `watcher_callbacks()` 前传入自定义 `Scenario`。若还需要其他 MineStudio 回调，把回调追加到这个列表，并保留它们各自的 `info` 字段。 [MineStudio 接口说明](https://craftjarvis.github.io/MineStudio/simulator/design-principles.html)

默认提供 `throw_a_snowball`、`lay_carpet`、`make_fire_with_flint_and_steel`、`collect_dirt`、`mine_iron_ore`、`plant_wheats`。六题使用库存、手持物、玩家位置、附近体素和游戏统计。MineStudio 的铁矿产物是 `iron_ore`。旧环境仍需新的观测接口才能复用 26.3 Fabric 中的制作网格、精确击杀归属或原掉落 UUID 判据。六题的公开实现见 [minestudio.py](../adapter/src/mcu_watcher/minestudio.py)。

## JSONL 事件 Schema 1

每条记录含 `schema`、`backend`、`clock`、`session`、`seq`、`at_utc` 和 `event`。回合内还有 `run`、`task`。

| `event` | 典型字段 |
| --- | --- |
| `started` | `goals` 为有序 ID，另有开局状态或初始判定。 |
| `split` | `goal`、从 1 开始的 `step`、`elapsed_ticks`、`elapsed_ms`、`state` 和 `proof`。 |
| `finished` | `status`（`passed`、`failed` 或 `aborted`）、`reason` 及后端提供的终态字段。 |

`backend=fabric-26.3` 的 `clock` 是 `server_tick`。`backend=minestudio-1.16.5` 使用 `env_step`，此时 `elapsed_ticks` 计的是观察到的环境步。`elapsed_ms` 是各后端自己的单调时钟耗时，包含实时等待或调用侧推理的影响。在汇总时保留后端、时钟与场景规格，分别比较不同模式的耗时。
