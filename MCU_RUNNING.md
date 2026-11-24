# Minecraft 环境运行说明

2026-11-07：默认 B0 已切换为 MCU 原任务与完整六维视频评分，支持本地 VLM。
最新运行步骤见 [scripts/B0_RUNNING.md](scripts/B0_RUNNING.md)。下文原生击杀评分
属于历史验收协议，复现时须显式 `--evaluation-mode native`；其成功率语义不能
用于新视频评分。历史结果不变，尚未验收真实评审模型。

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

## 早期底层环境验证记录（无需模型）

2026-11-24整理：旧底层 smoke 脚本已删除；下述步骤与结果保留作历史证据。
当前环境与动作验收使用 `bash scripts/mcu_python.sh scripts/minecraft_adapter_smoke.py`，
它同时覆盖移动、转向、微小鼠标输入与reset；新结果写入独立的adapter smoke目录。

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
~/miniconda3/envs/mcu/bin/python tests/upstream/test_mcu_task_parser.py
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

## Stage3 同步闭环入口

从 ActRethink 根目录执行。先启动独立、支持 `/health`、`/reset` 和
`/v1/chat/completions` 的模型服务，再运行客户端。`MODEL_API_URL` 和
`OPENAI_API_URL` 优先于 `MODEL_BASE_URL`，请避免残留地址覆盖本次配置。

```bash
NO_PROXY=127.0.0.1,localhost \
MODEL_BASE_URL=http://127.0.0.1:8002 \
MODEL_TIMEOUT=120 \
bash scripts/mcu_python.sh evaluation-main/eval/minecraft/run_eval.py \
  --task-config tasks/minecraft/platform_observe.yaml \
  --max-steps 20 --reasoning --output-dir results/minecraft_stage3
```

也可指定 `MCU/MCU_benchmark/task_configs/simple/<任务>.yaml`；仅支持该文件中的
初始化命令和 `text`，不自动加载 Hydra defaults 或成功评估器。
`--instruction` 覆盖 YAML 的目标；`--seed` 默认 0；`--degrees-per-pixel` 默认
0.15；`--settle-ticks` 默认 20；`--max-steps 0` 持续运行，Ctrl+C 退出。

该入口沿用 general game 的 HTTP client、`parse_output()`、图片 JPEG 编码和
thought 更新 instruction 行为。MineStudio RGB 会先显式转换为编码器所需的 BGR，
发送图片为 1280×720。推理与动作同步执行，不存在首轮空动作或最后动作未执行的
异步管线行为。服务端管理历史，客户端每轮只发送 system 和当前图片。

每次运行创建新的时间戳子目录：

- `config.json`：任务、初始完整 prompt、模型连接配置、服务端 health 与运行时版本。
- `execution.jsonl`：输入图片路径、instruction、原始输出、thought、解析动作、
  已执行动作、耗时、reward、终止标志与错误。执行异常时标记执行未确认，不声称
  整个动作已执行。
- `frames/*.jpg`：实际发送给模型的输入图片；`final.png` 为结束画面。
- `video/episode_*.mp4`：模拟器录像（包含初始化）；`report.json` 为汇总。

解析或按键校验失败时执行空动作并记录回退，连续三轮失败停止。HTTP 和环境错误
记录后退出；无论正常结束、异常或 Ctrl+C，均尝试关闭环境并保存汇总。
`valid_actions` 和 `fallback_actions` 分开计数，该报告不判定游戏任务成功。

自动化验证：

```bash
~/miniconda3/envs/mcu/bin/python tests/test_minecraft_eval.py
~/miniconda3/envs/mcu/bin/python tests/test_minecraft_adapter.py
~/miniconda3/envs/mcu/bin/python tests/upstream/test_mcu_task_parser.py
```

### 原推理服务与本机硬件限制

在兼容原 FP8 运算的机器上，可用原服务启动方式（按机器设置 Python 环境和
stage3 模型路径）：

```bash
cd qwen3.5-weihao-history_reasoning_1004
CUDA_VISIBLE_DEVICES=0 \
MODEL_PATH=/public1/zed/Qwen3.5-9B-General-Game-Stage3 \
PORT=8002 bash start.sh \
  --context-scheme reasoning_reprefill --reasoning-history-rounds 15 \
  --force-thinking-steps 135 --max-context-images 135 --idle-reset-secs 3600
```

默认 FA3 要求 Hopper；兼容的其他 GPU 需要显式 `ATTENTION_BACKEND=fa2` 和对应
依赖。A100 即使使用 FA2 也无法直接运行原服务：2026-11-05 实测原推理所需
`torch._scaled_mm` 报错，仅支持计算能力 >=9.0 或 8.9，A100 为 8.0。
这不是替换模型权重就能解决的问题。

已增加同一 stage3 权重的 BF16 兼容服务，并完成真实 20 轮验收，见下文。
独立服务 `.venv` 继承 `megatron-sft` 基础包，只在本地 overlay 中安装
causal-conv1d 和匹配的 huggingface-hub；没有修改原训练环境。

## A100 的 BF16 兼容服务与实测结果

启动服务（独占一个游戏会话；不要在其他实验使用时调用其 `/reset`）：

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/serve_stage3_bf16.sh
```

默认监听 `127.0.0.1:8002`，模型路径为
`/public1/zed/Qwen3.5-9B-General-Game-Stage3`。`BF16_PYTHON` 可覆盖服务解释器。
环境与实现说明见 [model_serving/README.md](model_serving/README.md)。
然后按上面的 Minecraft 命令运行。服务端 JSONL 写到
`logs/stage3-bf16-server.jsonl`。服务默认思考历史 15、强制间隔 135、
最大上下文 131072，`/health` 返回后端和模型路径并由客户端存档。

兼容后端保留原始 assistant 前缀、自定义 thought/action 协议、分阶段采样、
ReasoningSlidingHistory 和 system 改变时重置历史的语义。区别是：HF 标准 BF16
生成、SDPA 注意力、标准图片预处理，每轮完整 prefill；不使用原 FP8、MTP、
自定义 CUDA graphs 或跨请求 KV 复用。因此本次延迟不能代表原服务的实时性能。

2026-11-05 真实验收目录：
`results/minecraft_stage3_bf16/20261105_143232_424676/`。

- 正常完成 20 轮，20 个合法动作，0 次回退；最后一轮动作已执行，环境正常关闭。
- 20 张实际输入 JPEG 均可读取，原始输出与解析／执行动作逐轮对应。
- 视频 `video/episode_1.mp4` 可读取，242 帧、20 fps，包含初始化过程。
- `report.json` 保存验收与核对结果；`config.json` 保存后端差异和服务配置。
- 这 20 轮没有观察到 thought 输出；未达到 135 轮，因此真实强制思考和长上下文
  尚未实测。思考调度、system 重置与历史压缩另有自动化测试。
- 单轮请求平均 10.865 秒，最小 1.545 秒，最大 20.374 秒；包含首次编译／预热及
  上下文增长，只是本次功能测试的观察值，不是正式延迟基准。
- 任务为平台移动／观察，证明链路可运行，不判定任务完成或 Minecraft 能力。

查看结果：

```bash
cat results/minecraft_stage3_bf16/20261105_143232_424676/report.json
# execution.jsonl 为每轮日志；frames/ 为模型实际输入；final.png 为最后画面。
```

后端测试：

```bash
~/miniconda3/envs/mcu/bin/python tests/test_bf16_service.py
qwen3.5-weihao-history_reasoning_1004/.venv/bin/python tests/test_bf16_api.py
```

## 僵尸战斗、强制思考与带文字视频

任务配置为 `tasks/minecraft/combat_zombie_arena.yaml`：固定竞技场、照明、钻石剑和
护甲，生存模式下对抗一只正常 AI 的僵尸。它是战斗与输出诊断任务，没有自动
击杀判定器。初始化命令只影响本次模拟器世界。

为尽快覆盖 thought 输出，本次测试将强制思考间隔设为 **1**，每轮都输出自定义
thought。这是导出功能测试设置，不是建议的正式基线频率。请在专用服务中使用：

```bash
CUDA_VISIBLE_DEVICES=0 FORCE_THINKING_STEPS=1 \
BF16_LOG_FILE="$PWD/logs/stage3-bf16-combat-server.jsonl" \
bash scripts/serve_stage3_bf16.sh
```

运行战斗：

```bash
NO_PROXY=127.0.0.1,localhost \
MODEL_API_URL=http://127.0.0.1:8002/v1/chat/completions \
MODEL_TIMEOUT=300 MODEL_MAX_TOKENS=1024 \
bash scripts/mcu_python.sh evaluation-main/eval/minecraft/run_eval.py \
  --task-config tasks/minecraft/combat_zombie_arena.yaml \
  --max-steps 30 --reasoning --output-dir results/minecraft_combat_thinking
```

导出工具兼容旧日志的 `processed_frame`/`action_string`，以及 Minecraft 的图片
路径、`parsed_action`/`executed_action`。新版支持 CLI：

```bash
~/miniconda3/envs/mcu/bin/python evaluation-main/eval/visualize_evaluation_jsonl.py \
  --jsonl results/minecraft_combat_thinking/20261105_231049_497065/execution.jsonl \
  --output-dir results/minecraft_combat_thinking/20261105_231049_497065/annotated \
  --fps 5 --hold-seconds 2
```

每条决策在其输入截图下展示 instruction、真实 thought、解析动作、执行动作、
原始输出及推理耗时；有错误时显示错误和回退状态。文字过长会分页，逐页停留
2 秒，不裁掉思考内容。视频是方便阅读的决策回放，不是实际推理等待时间或原速
游戏录像。纯游戏视频仍在 `video/episode_1.mp4`。

中文字体通过 `--font` 或 `ACTRETHINK_VIDEO_FONT` 指定；当前服务器已安装
`~/.local/share/fonts/NotoSansCJKsc-Regular.otf`，工具会自动查找。
若其他服务器缺少中文字体，可下载同一字体：

```bash
mkdir -p ~/.local/share/fonts
curl --fail --location \
  https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf \
  --output ~/.local/share/fonts/NotoSansCJKsc-Regular.otf
```

2026-11-05 实测结果：

- 正常执行 30 轮，30 个有效动作、0 次回退，30 轮均产生真实 thought。
- `annotated/execution.mp4`：1280×1080、5 fps、300 帧、60 秒，所有帧已解码核对。
- `annotated/preview.png` 为实际视频首帧；`execution.export.json` 为导出清单。
- `report.json` 已附视频验证信息；最后画面仍可见僵尸，30 轮内未完成击杀。
- 沿用 general game 的 thought 替换 instruction 行为，system 改变会重置历史。
  视频中的判断只是模型输出，不能当作已发生的动作或任务成功证据。

导出工具测试：

```bash
~/miniconda3/envs/mcu/bin/python tests/test_video_export.py
```

本次还提供了浏览器兼容版本 `annotated/execution-h264.mp4`（H.264/yuv420p，
300 帧，已解码验证）。OpenCV 默认导出 MPEG-4 Part 2，若编辑器不能播放，可转换：

```bash
ffmpeg -i annotated/execution.mp4 -c:v libx264 -preset fast -crf 20 \
  -pix_fmt yuv420p -movflags +faststart -an annotated/execution-h264.mp4
```


## 第四步：固定任务、评分与重复运行（2026-11-06）

新任务为 `tasks/minecraft/combat_zombie_fixed.yaml`，标识 `combat_zombie_fixed_v1`。
原先的平台与战斗原型配置保留，不自动赋予任务成功判定。

### 固定条件与评分

- 同一 seed、石制封闭竞技场、固定出生位置与朝向、满生命、全新钻石剑与护甲；普通难度、午夜、关闭自然刷怪。
- 唯一目标为指定位置的满血僵尸。初始化时暂时关闭 AI，检查数量、标签、位置和生命；正式开始前恢复 AI，战斗中正常移动与攻击。
- 每局检查玩家位置、朝向、生命、装备与目标审计标记。未通过记为 `invalid_initial_state`，不请求模型动作。
- 成功：原生 `kill_entity.zombie` 相对初始化统计增加至少 1。失败：玩家死亡或环境提前终止；连续三次无效输出也记失败。
- 默认预算：60 秒**游戏时间**（1200 tick，最多 300 个动作块），600 秒**回合墙钟时间**，另有 300 秒初始化上限。游戏预算必须是 0.2 秒的整数倍。
- 游戏时间只计算正式动作；墙钟从初始化检查通过后开始，包含推理、截图和动作执行。截止前最后一个动作块产生的击杀有效；墙钟已到后的结果不采纳。先判死亡，再判击杀。
- 保存最终图像、关闭模拟器与视频收尾不计入任务墙钟；批量入口另给 30 秒清理宽限。清理失败记录运行错误并中止批次，已完成的评分保留。

当前 MineStudio 的 `mobs` 查询不返回敌对僵尸，因此用 Minecraft 命令断言将初始化检查结果写入地下单方块标记，再用原生 voxel 查询读取。该标记不进入画面；目标计数、评分遥测和检查结果也不放入模型消息。它只审计初始化，正式进度始终使用原生击杀统计。固定初始条件不保证整条轨迹完全确定，僵尸 AI 仍有随机性。

### 运行命令

在仓库根目录运行。使用专用模型服务，批量入口每局会调用 `/reset`，不要与其他实验共享同一服务会话。

```bash
# 选择空闲 GPU；模型服务配置沿用前文 BF16 启动方式。
CUDA_VISIBLE_DEVICES=0 PORT=8002 bash scripts/serve_stage3_bf16.sh
```

另一个终端运行三次相同 seed 的正式预算试验：

```bash
NO_PROXY=127.0.0.1,localhost \
MODEL_API_URL=http://127.0.0.1:8002/v1/chat/completions MODEL_TIMEOUT=600 \
bash scripts/mcu_python.sh evaluation-main/eval/minecraft/run_batch.py \
  --task-config tasks/minecraft/combat_zombie_fixed.yaml \
  --seeds 0 --repeats 3 --max-steps 0 --reasoning --evaluation-mode native
```

`--seeds 0 1 2 --repeats 3` 为每个 seed 重复三次。`--game-timeout`、`--wall-timeout`、`--setup-timeout` 可覆盖预算；`--no-reasoning` 可用于对照。`--max-steps 0` 表示按任务预算运行，非零步数提前耗尽记为超时，不等同于完成任务。

批次保存 `batch_config.json`、`episodes.jsonl`、`report.json`；每局独立子进程、模拟器、输出目录和日志。每局保存原有截图、原始回复、执行动作及视频，另增：

- `initial_state.json`：初始条件检查及原生状态快照。
- `execution.jsonl` 的 `evaluation`：逐步击杀增量、游戏 tick、时间和任务状态。
- `episode_started.json` / `episode_finished.json`：回合计时边界，区分回合与清理。
- `report.json` 的 `task_outcome`：任务结果；顶层 `status` 单独表示运行是否正常结束。
- `watchdog.json`：子进程退出码和初始化／回合／清理超时原因。

配置保存任务文件 SHA256、实际预算、seed、完整提示词、服务 health 和模型参数。比较实验应固定这些配置并检查每局初始化；不能只比较最后一帧。批次遇到初始化错误、基础设施错误或墙钟超时会中止，避免继续污染同一服务会话；游戏超时和正常失败允许继续。远端 HTTP 推理超时后可能仍在计算，需确认专用服务空闲后再手动重跑。

汇总分别报告 success / failure / timeout / invalid_initial_state / error，以及运行错误数。成功率分母仅包含前三类，必须同时报告被排除的错误数；清理异常时也应查看单局运行状态。尚未实现多实验并行共享一个模型服务。

### 本轮实测范围

1. `scripts/diagnostics/minecraft_fixed_task_smoke.py --repeats 3`：静态脚本攻击，仅验证任务和原生评分；三次初始化通过、三次击杀成功，均为 120 tick（6 秒游戏时间）。结果：`results/minecraft_fixed_task_smoke/20261106_120801_788283/report.json`。
2. 同一 stage3 权重、BF16 服务、Adaptive Thinking：三次相同 seed，各运行 0.4 秒游戏预算（两轮动作），三次初始化通过、六个有效动作、零回退，均正确判为 `game_timeout`。结果：`results/minecraft_fixed_stage3_regression/20261106_120816_000545/report.json`。GPU0–3 当时被占用，实测使用 GPU4 的专用 8002 服务。

3. 清理边界修复后，再用最终代码运行一次 0.2 秒游戏预算：初始化通过、1 个有效动作、0 回退、正常评分超时、0 运行错误；评分结束标记与最终报告一致，录像已逐帧解码。结果：`results/minecraft_fixed_final_regression/20261106_121331_519817/report.json`。

第二项刻意使用极短预算来验证重复运行和超时，**不能据此评估 stage3 的战斗成功率**。此处的短预算验证不构成模型能力基线；后续完整预算单局实测见下节。沿用现有 thought 替换 instruction 的策略，本步未修改该策略。

任务评分相关测试：

```bash
~/miniconda3/envs/mcu/bin/python -m unittest discover -s tests -p 'test_fixed_task.py'
~/miniconda3/envs/mcu/bin/python -m unittest discover -s tests -p 'test_scored_episode.py'
~/miniconda3/envs/mcu/bin/python -m unittest discover -s tests -p 'test_minecraft_batch.py'
```


## Stage3 完整预算实测（2026-11-06）

已通过正常 `run_batch.py → run_eval.py → HTTP client → stage3 → adapter` 流程完整运行一局固定僵尸任务，默认 60 秒游戏／600 秒墙钟预算，未使用固定动作脚本。

- 原生击杀计数增加 1，任务成功；26 轮有效动作、0 回退。
- 游戏时间 5.2 秒（104 tick），回合墙钟时间 122.89 秒，成功后正常提前结束；初始化审计通过，worker 退出码 0、watchdog 无超时。
- 指定 stage3 权重、GPU0、BF16 兼容服务；Adaptive Thinking 开启，强制思考间隔保持默认 135，思考历史 15 轮。本局没有输出 thought，未触发 thought 替换 instruction。
- 原始录像包含初始化，共 36.45 秒；标注回放每轮停留 2 秒，共 52 秒。三份 MP4（含标注 H.264 兼容版）均已逐帧解码检查，截图与执行日志对应。
- 专用服务已关闭；该结果仅为一局实测，不代表稳定成功率。

[完整结果与视频入口](results/minecraft_stage3_full/20261106_full_stage3/RUN.md)、[校验记录](results/minecraft_stage3_full/20261106_full_stage3/verification.json)。
