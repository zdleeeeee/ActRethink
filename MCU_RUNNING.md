# Minecraft 环境运行说明

2026-11-04 已实测：服务器上 reset、step、截图、前进、转向以及 STEVE-1 单任务视频输出。

## 源码修改

`patches/` 用来保存**对第三方源码的修改记录**。

比如 `MCU/` 被 `.gitignore` 忽略，它里面修改过的 `run_task.py` 不会被主项目 Git 追踪。因此，我们将改动保存成：

```text
patches/mcu-run-task.patch
```

这个补丁记录了原文件与修改版的差异，包括 YAML 解析修正、官方 MineStudio API 适配和单任务测试参数等。

以后重新下载相同版本的 MCU，可以在 `ActRethink/` 下执行：

```bash
git -C MCU apply ../patches/mcu-run-task.patch
```

就能恢复这些修改。

**它用于保存和复现改动，运行程序时不会自动读取，也不需要每次运行都应用。**

## 运行时选择

使用 Conda `mcu` 环境中的 **MineStudio 1.1.6**，MCU 提供任务 YAML 和评测脚本。
不要设置 `PYTHONPATH=.../MCU`：MCU 自带的 `minestudio` 快照不完整，缺少
`online` 模块，且 `mc_constants.1.16.json` 被截断，无法作为独立运行时。
此前建议直接使用内置副本，已被实际验证推翻。无需恢复独立 MineStudio Git 仓库。

现有环境已具备 Python 3.10、JDK 8、Xvfb、模拟器引擎及相关依赖。
本次没有重新安装或卸载包。完整已安装版本见 `results/minecraft_smoke/environment.txt`。

## 最小环境验证（无需模型）

在 ActRethink 根目录执行：

```bash
bash scripts/mcu_python.sh scripts/minecraft_smoke.py
```

脚本使用独立 Xvfb 显示和 CPU 软件渲染；默认可见 GPU 为 0。
通过 `MCU_ENV_PREFIX` 可指定其他 Conda 环境路径。
它先等待任务初始化稳定，再执行 30 步前进和 10 步转向，检查坐标、视角和图像。
`info` 中的坐标仅用于测试断言，不作为模型输入。

输出位于 `results/minecraft_smoke/`：

- `reset.png`、`forward.png`、`turn.png`：三个阶段的截图。
- `episode_1.mp4`：执行视频。
- `report.json`：检查结果和实际导入路径。

实测移动 6.216 格、转向 60.000°，画面为 640×360 RGB。

## MCU 原任务脚本（STEVE-1 基线）

```bash
bash scripts/mcu_python.sh MCU/MCU_benchmark/run_task.py \
  --difficulty simple --task combat_enderman --steps 20 --episodes 1
```

实测该命令对应的 20 步单任务流程正常退出并保存视频。这验证接口和执行，
不表示成功击败末影人，也不是 stage3 的能力评测。

全部 simple 任务使用默认 600 步、每任务 2 局：

```bash
bash scripts/mcu_python.sh MCU/MCU_benchmark/run_task.py --difficulty simple
```

本次未执行完整任务集。默认视频目录为 `MCU/MCU_benchmark/output/steve_simple/<任务>/`。
也可以使用 `--output-dir` 指定路径。目录已有视频时跳过；重测请指定新的输出目录。

原脚本已修正：

- 使用 YAML 解析器，只读取 `custom_init_commands`，不把 Hydra defaults 当作命令。
- 使用真实的 `text` 指令，而非文件名替代。
- 使用 MineStudio 1.1.6 的 `get_action`、condition 输入和分局状态初始化。
- 添加单任务、步数、局数、设备与输出目录参数。
- 无论成功或异常都调用 `env.close()`，正常结束后保存视频。

MCU 目录由主项目忽略；补丁保存在 `patches/mcu-run-task.patch`。重新下载相同版本
MCU 后可运行 `git -C MCU apply ../patches/mcu-run-task.patch` 恢复这些更改。
解析回归测试：

```bash
~/miniconda3/envs/mcu/bin/python tests/test_mcu_task_parser.py
```

## 非致命启动日志

本次运行仍会出现 Narrator、Realms 和 OptiFine 纹理相关日志；实际截图、动作执行、
模型推理和视频写入均通过。排障时以最终 traceback、进程退出码和验证结果为依据。
当前软件渲染配置用于功能验证，尚未测量或优化实时吞吐。

## 通用动作 adapter

代码：`evaluation-main/env/minecraft/minecraft_env.py`。
接口为 `reset(task_config=None)`、`step(actions, thought=None)` 和 `close()`。
`reset` 接受 MCU YAML 路径或配置字典，只读取 `custom_init_commands` 和 `text`；
它不是完整的 Hydra 任务加载器，任务成功判定需另外接入。
返回的 observation 只有 RGB 数组，内部状态保留在 `info` 供评测使用。

```bash
~/miniconda3/envs/mcu/bin/python tests/test_minecraft_adapter.py
bash scripts/mcu_python.sh scripts/minecraft_adapter_smoke.py
```

真实测试经过已有 `parse_output()`，结果写到 `results/minecraft_adapter_smoke/`。
不调用模型服务器。

动作约定：

- 输入为解析后的六段 `(mouse, keys)`；每段 1/30 秒，共 200 ms。
- 每轮推进四个 Minecraft tick（20 Hz），按 tick 时间中点采样按键；短于 tick
  的按键变化可能丢失。鼠标按时间重叠积分，保留整个 chunk 的总位移。
- `camera=[pitch, yaw]`，鼠标向右增加 yaw，向下增加 pitch。
  `degrees_per_pixel=0.15` 是可配置的初始标度，尚未校准 stage3 的最佳灵敏度。
- 支持 WASD、Space、Shift、Ctrl、LMB/RMB/MMB、E、Q、数字 1–9。
  不支持的按键报错，且在整轮执行前校验，不静默忽略。
- 滚轮向上选择前一个快捷栏槽位，向下选下一个；reset 显式选择槽位 1。
  每段滚轮是独立事件，因此六段各一个 notch 会切换六次。
- 空按键表示释放；终止/截断后停止执行剩余 tick，需要再次 reset。
- 当前是同步 tick 驱动：推理等待期间不会主动推进环境，尚无持续实时执行线程。
- 第一版针对第一人称控制；背包 GUI 的光标、文本输入及完整 Windows 键盘语义
  不在已验证范围内，不应据此声称所有通用键鼠操作已等价支持。

初始化命令会在世界预热后按顺序执行，每条命令后推进 `settle_ticks`（默认 20）
以等待传送目标区块加载。建造测试场景应先传送加载区域、生成平台，再最后传送到
期望出生点，避免角色在建造过程中下落。该等待会推进游戏时间；战斗任务的刷怪
命令顺序和预热长度需要按任务配置。它不保证任意 YAML 自动满足成功或重置条件。

2026-11-05 adapter 实测：7 项自动化检查通过；真实模拟器经 `parse_output`
输入前进动作移动 6.648 格，右转 90.000°，第二次 reset 恢复到
`(0.5, 100, 0.5)` 且 yaw=0。报告、截图和两局视频在上述结果目录。
这验证了 adapter 与模拟器闭环，不包含 stage3 模型推理或任务成功率。
