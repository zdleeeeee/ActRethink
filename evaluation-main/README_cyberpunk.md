## 仓库结构和 Repo 说明

```text
evaluation/
├── dist/
│   └── CP2077 JSONL Recorder vYYYYMMDD.exe  # 已打包好的 JSONL 录制 GUI。
├── env/
│   ├── const_var.py                 # 两个环境共用的动作常量。
│   ├── game_suspend.py              # 两个环境共用的进程暂停、恢复和进程查找工具。
│   ├── input_wrapper.py             # 键鼠输入封装。
│   ├── task_registry.py             # 两个环境共用的任务注册器类。
│   ├── utils.py                     # 两个环境共用的运行辅助函数。
│   ├── capture_test/                # 截图后端测试脚本。
│   └── cyberpunk/
│       ├── cyberpunk_env.py         # Cyberpunk 环境封装，负责观测、动作执行和任务交互。
│       ├── tasks/                   # 任务实现和 task_config YAML 配置。
│       ├── mod/                     # CET 文件桥接 mod 源文件和安装脚本。
│       ├── saves/                   # 可安装到 CP2077 Saved Games 目录的评测存档。
│       ├── onekey_reset.py          # 存档加载、checkpoint 创建和恢复工具。
│       ├── message_monitor.py       # 本地状态、任务和事件流监控入口。
│       ├── jsonl_recorder_gui.py    # JSONL 录制器 GUI 源码入口。
│       ├── cet_bridge.py            # Cyberpunk 特有的 CET 文件桥通信 client。
│       ├── event_log.py             # 事件日志读取、偏移维护和事件标准化工具。
│       ├── align_jsonl.py           # 原始 JSONL -> aligned JSONL。
│       ├── signal_subtitle.py       # aligned JSONL -> ASS 字幕 / 硬字幕视频。
│       └── instruction/             # aligned JSONL -> 小事件分割 + LLM 标注包。
├── eval/
│   └── cyberpunk/
│       ├── evaluation_tasks.py      # 预定义的 Cyberpunk 评测任务集合。
│       ├── model_evaluation_pause_tasks.py # 暂停环境版本的正式任务 eval。
│       ├── install_fine_level_saves.py # 按 YAML 安装 fine-level 评测存档副本。
│       ├── smoke_tests.py           # 本地 bridge、任务和事件链路 smoke test。
│       ├── model_client.py          # mock 和 OpenAI-compatible 模型客户端。
│       ├── prompt.py                # Cyberpunk 评测使用的系统提示词。
│       └── utils.py                 # 模型输出解析和动作解析工具。
├── pipeline_instruction.sh          # 单 session 端到端流程：align -> instruction -> 烧字幕。
├── requirements.txt
├── setup.py
├── README_genshin.md
├── README_cyberpunk.md
└── README.md
```

Repo 说明：

- `env/cyberpunk/mod/init.lua` 是游戏内 CET mod 入口；修改后需要重新安装 mod，并在 CET overlay 里 **Reload all mods** 或重启游戏。
- `env/cyberpunk/cet_bridge.py` 通过文件 I/O 和游戏内 CET mod 通信。
- `env/cyberpunk/message_monitor.py` 提供命令行 monitor 和 JSONL 录制能力。
- `env/cyberpunk/jsonl_recorder_gui.py` 是 GUI 源码；`dist/CP2077 JSONL Recorder vYYYYMMDD.exe` 是可直接双击运行的 GUI。
- 文件桥没有 request id，不建议同时运行多个会写命令的进程，例如 monitor 和 eval runner 同时运行。

## 安装

### 安装 Python 依赖

所有命令默认从仓库根目录 `evaluation/` 运行：

```bash
cd evaluation
python -m pip install -r requirements.txt
python -m pip install -e .
```

### GUI 一键安装 CET 和 Bridge

面向普通用户分发时，推荐只提供 `dist\CP2077 JSONL Recorder vYYYYMMDD.exe`。GUI 的“安装配置”页可以完成：

- 自动检测或手动选择 Cyberpunk 2077 游戏目录。
- 从 exe 内置资源安装或更新 Cyber Engine Tweaks。
- 从 exe 内置资源安装或更新本仓库的 `cp2077_bridge` CET mod。
- 自动保存 `cp2077_bridge` 目录，后续可以直接开始采集 signal。

GUI 安装完成后，在 CET overlay 中点击 **Reload all mods**，或者重启游戏。最终 bridge 目录应类似：

```text
D:\SteamLibrary\steamapps\common\Cyberpunk 2077\bin\x64\plugins\cyber_engine_tweaks\mods\cp2077_bridge\init.lua
```

开发调试时也可以继续使用命令行入口，但普通用户不需要配置 `CP2077_MOD_DIR` 或运行 Python 命令。

## 常用入口

### 构建离线分发 exe

打包前先把 Cyber Engine Tweaks 解压后的 `bin` 目录放到：

```text
env\cyberpunk\cet\bin
```

期望至少存在：

```text
env\cyberpunk\cet\bin\x64\plugins\cyber_engine_tweaks.asi
```

`env\cyberpunk\mod` 中的 `init.lua`、`GameUI.lua`、`GameSession.lua` 会作为 `cp2077_bridge` 资源一并打入 exe。

```powershell
python -m pip install pyinstaller
python -m PyInstaller --onefile --windowed --paths . --name CP2077JsonlRecorder0624 --add-data "env\cyberpunk\mod;env\cyberpunk\mod" --add-data "env\cyberpunk\cet;env\cyberpunk\cet" env\cyberpunk\jsonl_recorder_gui.py
```

`--name` 会同时决定 exe 文件名和 GUI 显示版本。推荐使用 `CP2077JsonlRecorder0624` 这类无空格名称，打包出的窗口标题会显示为 `CP2077 JSONL Recorder 0624`，左侧导航会显示 `CP2077 Recorder 0624`。如果使用 `CP2077JsonlRecorder-20260624` 或 `CP2077 JSONL Recorder v20260624`，版本会显示为 `v20260624`。

录制开始时 JSONL 会先写一行 `data.type=cp2077.RecorderSession` 的环境信息，其中 `data.data.collector.version` 会记录采集器版本，例如 `0624` 或 `v20260624`。

### 开发/验证命令

```bash
# 验证 mod 能正常读取数据。
python -m env.cyberpunk.message_monitor

# 列出本地游戏存档。
python -m env.cyberpunk.onekey_reset ckpt list

# 安装 repo 内置评测存档到游戏存档目录。
python -m env.cyberpunk.onekey_reset ckpt install --all

# Manual smoke test：加载 task set 的 game_save，等待手动操作触发完成事件。
python -m eval.cyberpunk.smoke_tests --mode wait-event --task-set find_car --event-wait-timeout 300 --result-path ''

# 正式模型 eval：运行 navigation task set。
python -m eval.cyberpunk.model_evaluation_pause_tasks --task-set navigation
```

## Story Quest Eval

Story Quest Eval 用于依次运行并通过 32 个预设的 Cyberpunk 2077 任务。每个任务
包含对应的起始存档、任务目标、参考时长和运行超时。

任务配置位于 `env/cyberpunk/tasks/task_config/story_quest.yaml`。默认运行超时为
5 分钟；可以在配置中为单个任务设置 `timeout_minutes`，也可以通过命令行
`--timeout-minutes` 覆盖本次运行所选任务的超时。

### 快速开始

使用原生 Windows PowerShell，并确保 Cyberpunk 2077 和 CET Bridge 已安装。

1. 安装仓库中的评测存档（只需执行一次）：

```powershell
python -m env.cyberpunk.onekey_reset ckpt install --all
```

2. 列出当前已安装的存档：

```powershell
python -m env.cyberpunk.onekey_reset ckpt list
```

3. 推荐从“义体大夫”开始运行。每个任务超时 20 分钟，结束后自动加载下一个
   enabled 任务：

```powershell
python -m eval.cyberpunk.run_eval run `
  --task "StoryQuest/01_义体大夫" `
  --controller manual `
  --timeout-minutes 20 `
  --verbose `
  --continue
```

临时停用某个任务时不要注释整个 YAML block，设置：

```yaml
StoryQuest:
  00_救人:
    enabled: false
```

`--suite story32` 会自动跳过 disabled 任务；需要强制运行时加
`--include-disabled`。

### `run` 命令参数

基础格式：

```powershell
python -m eval.cyberpunk.run_eval run [参数]
```

`--task` 和 `--suite` 必须选择一个，且不能同时使用。

| Flag | 默认值 | 说明 |
|---|---|---|
| `-h`, `--help` | — | 显示 `run` 子命令帮助。 |
| `--task TASK` | — | 运行一个精确的任务 ID，例如 `StoryQuest/01_义体大夫`。 |
| `--suite SUITE` | — | 运行整个任务集合；当前使用 `story32`。 |
| `--controller {manual,model}` | `manual` | `manual` 由玩家操作、程序负责判定；`model` 由模型输出键鼠动作。 |
| `--timeout-minutes MINUTES` | 任务配置值 | 覆盖本次所选全部任务的超时；任务配置默认是 5 分钟。 |
| `--result-path PATH` | `task_results/cyberpunk_story_eval.jsonl` | 指定结果 JSONL；只写 `--result-path` 而不提供路径时关闭结果文件。 |
| `--continue` | 关闭 | 只能与 `--task` 配合；当前任务结束后按 YAML 顺序继续后续 enabled 任务。 |
| `--include-disabled` | 关闭 | 同时运行配置中 `enabled: false` 的任务。 |
| `--verbose` | 关闭 | 输出等待倒计时、步骤和判定状态。 |
| `--model-provider {mock,mock-forward,api}` | `mock` | 模型控制器；`api` 使用配置的模型 API，另外两个用于链路测试。 |
| `--capture {none,dxcam,wgc}` | `wgc` | 模型观察的截图后端；manual 模式不使用该参数。 |
| `--model-step-interval SECONDS` | `0.2` | 每次模型动作覆盖的游戏时间，只影响 model 模式。 |
| `--conversation-window COUNT` | `5` | 发送给模型的历史交互轮数；设为 `0` 禁用历史，只影响 model 模式。 |

自定义配置文件是入口的全局参数，必须写在 `run` 前面：

```powershell
python -m eval.cyberpunk.run_eval `
  --config "D:\path\to\story_quest.yaml" `
  run `
  --task "StoryQuest/01_义体大夫" `
  --controller manual
```

更多运行示例：

```powershell
# 查看场景、存档、参考时长和实际超时。
python -m eval.cyberpunk.run_eval list --suite story32

# 加载一个存档；玩家手动操作，程序只监听并判断结果。
python -m eval.cyberpunk.run_eval run `
  --task "StoryQuest/00_救人" `
  --controller manual

# 人工连续运行全部场景；每项结束后自动加载下一存档。
python -m eval.cyberpunk.run_eval run `
  --suite story32 `
  --controller manual

# 从指定任务开始，并在结束后自动运行后续 enabled 任务。
python -m eval.cyberpunk.run_eval run `
  --task "StoryQuest/00_救人" `
  --controller manual `
  --continue

# 本次运行将所有任务超时覆盖为 20 分钟。
python -m eval.cyberpunk.run_eval run `
  --suite story32 `
  --controller manual `
  --timeout-minutes 20

# 使用视觉模型控制游戏。
python -m eval.cyberpunk.run_eval run `
  --task "StoryQuest/00_救人" `
  --controller model `
  --model-provider api `
  --capture wgc
```

每项结束会明确打印 `SUCCESS` 或 `FAIL`。运行结果默认追加到
`task_results/cyberpunk_story_eval.jsonl`，状态会区分
`pass`、`timeout`、`died`、`quest_failed`、`aborted` 和 `error`。模型模式的
逐步截图、请求和动作记录位于 `execution_data/cyberpunk_story_eval/`。任务失败时
还会打印并记录结束时当前追踪 objective 的 `hash` 和 `description`。

## Fine-level Quest Eval

配置位于 [`fine_level_quest.yaml`](env/cyberpunk/tasks/task_config/fine_level_quest.yaml)，
任务集为 `fine_level`，包含按 CSV `is_eval_ckpt=1` 选出的 **173 个节点**。
每个节点从独立存档开始，按 YAML 顺序连续执行；原 `story32` 任务集不变。

### 获取和安装存档

Fine-level 存档包 `more_checkpoints` 需单独获取，未随 Git 仓库分发。
当前未提供下载链接；请向存档提供者获取该目录或压缩包，解压到本机。
以下以 `E:\BaiduNetdiskDownload\more_checkpoints` 为例，源目录下应直接包含
`00_救人` 等 checkpoint 子目录，每个子目录包含 `sav.dat` 和 `metadata*.json`。

在 Windows PowerShell 的仓库根目录执行：

```powershell
python -m eval.cyberpunk.install_fine_level_saves 'E:\BaiduNetdiskDownload\more_checkpoints'
```

工具读取 YAML 的 `source_save_name`，只安装选中的 173 个存档，目标目录默认是
`%USERPROFILE%\Saved Games\CD Projekt Red\Cyberpunk 2077`；可用 `--destination` 指定其他目录。
安装后的名称使用 YAML 的 `save_name`，带 `fine_level__` 前缀。内容相同的已有副本跳过，
内容不同的同名副本报错，不覆盖。仓库内置存档的 `ckpt install --all` 不代替这一步。

夜曲系列的源目录应使用 `Op_55 N_1`，例如
`29_夜曲 Op_55 N_1_00_在余烬与华子见面`。如果拿到旧包，先将这些目录名中的
`Op.55 N.1` 改为 `Op_55 N_1`；实测带句点的旧目录名不会出现在游戏存档列表中。
YAML 的任务 ID 仍保留原名，安装工具不会自动改名源目录。

### 单独加载 checkpoint

先完成上方 CET / Bridge 安装，再加载游戏目录中的副本：

```powershell
python -m env.cyberpunk.onekey_reset ckpt load 'fine_level__00_救人'

# 夜曲使用修正后的存档目录名。
python -m env.cyberpunk.onekey_reset ckpt load 'fine_level__29_夜曲 Op_55 N_1_00_在余烬与华子见面'
```

参数是已安装的 `save_name`，不是 `FineLevelQuest/...` 任务 ID。
该命令只加载存档，不调用模型或执行评测；加载成功后可手动查看游戏现场。
如果报 `found 0`，表示游戏存档列表中没有匹配名称，尚未发出实际加载指令。

### 连续模型评测

先启动模型服务。此入口使用共享模型客户端，除 `/v1/chat/completions` 外，
服务还需支持 `/reset` 和返回 Qwen 上下文配置的 `/health`；具体启动方式见
[`QWEN_SERVER_LAUNCH.md`](QWEN_SERVER_LAUNCH.md)。下面使用 Instant 模式，
服务的 `force_thinking_steps` 不能大于 0（通常设为 `-1`）。

```powershell
$env:PYTHONUTF8 = '1'
$env:MODEL_API_URL = 'http://127.0.0.1:8000/v1/chat/completions'
$env:MODEL_NAME = 'Genshin_model'
$env:NO_PROXY = 'localhost,127.0.0.1'
$runName = "cyberpunk_fine_level_$(Get-Date -Format yyyyMMdd_HHmmss)"

python -m eval.cyberpunk.model_evaluation_pause_tasks `
  --task-set fine_level `
  --start-task 'FineLevelQuest/00_救人' `
  --test-rounds 1 `
  --evaluation-model-name $runName `
  --monitor-index 1 `
  --capture wgc `
  --restore-save `
  --pause-waiting `
  --no-reasoning
```

`--start-task` 指定起始任务并继续后续所有 enabled 节点，无需加 `--continue`。
每个节点完成或达到步数上限后加载下一个。默认使用 YAML 的步数预算；快速检查
读档和切换可加 `--max-steps 100`。这仍会调用真实模型；`--capture none` 仅关闭截图，
不提供图像输入。当前入口默认使用“自由游玩”指令，任务成功判定仍按 YAML 执行。

前 172 段以到达 YAML 指定的下一目标为成功，最后一段以完成自身目标为成功。
终点必须匹配 objective hash 和 quest hash。剧情自动推进导致起点变化或暂时没有
追踪目标时，只记录 `info.load_diagnostics`，不因此判为读档失败。
读档最多尝试 4 次，仍失败则记录 `load_failed` 并继续下一个节点。

结果保存到 `task_results/<runName>.jsonl` 和同名 CSV；动作记录位于
`execution_data/<runName>.jsonl`，事件归档为 `<runName>.jsonl.events.jsonl`。
`evaluated` 表示已进入评测，不等于任务成功；任务是否完成看 `done`。
CSV 单独统计加载失败，不将其混入模型任务成功率。

## Signal JSONL 录制

JSONL 录制可以通过两种方式启动：已经打包好的 Windows exe 或命令行。两种方式写出的行格式一致，都是 `r_time + data` JSONL。

### 方式一：exe 图形界面启动

仓库内提交了已打包好的 GUI：

```text
dist\CP2077 JSONL Recorder vYYYYMMDD.exe
```

双击 exe 后可以在图形界面里启动或停止 JSONL 录制。GUI 支持：

- 在“安装配置”页一键安装或更新 CET 和 `cp2077_bridge`。
- 自动检测或手动选择 Cyberpunk 2077 游戏目录。
- 自动配置 CET Bridge Mod 目录。
- 配置 JSONL 输出目录；每次开始录制都会自动生成新的时间命名文件。
- 配置是否写入 `StateSnapshot` 和 state interval。
- 配置 monitor 调试刷新：tracked objective、quests、journal。
- 查看当前录制状态、行数统计、最近事件和历史 JSONL 文件列表。

GUI 配置保存位置：

```text
%USERPROFILE%\.cp2077_jsonl_recorder\config.json
```

### 方式二：命令行启动

默认写到 `CP2077_MOD_DIR` 指向的 CET mod 目录，文件名是 monitor 启动时间：

```powershell
python -m env.cyberpunk.message_monitor monitor --write-jsonl
```

指定输出目录：

```powershell
python -m env.cyberpunk.message_monitor monitor --write-jsonl --jsonl-dir execution_data/cyberpunk_signals
```

指定完整输出文件：

```powershell
python -m env.cyberpunk.message_monitor monitor --write-jsonl --jsonl-path execution_data/cyberpunk_signals/test.jsonl
```

默认只记录事件，不写状态快照。需要写 `StateSnapshot` 时：

```powershell
python -m env.cyberpunk.message_monitor monitor --write-jsonl --jsonl-state
python -m env.cyberpunk.message_monitor monitor --write-jsonl --jsonl-state-interval 2
```

需要同时打开任务/目标调试刷新时：

```powershell
python -m env.cyberpunk.message_monitor monitor --write-jsonl --verbose
```

写状态快照时，monitor 会先检查 `Cyberpunk2077.exe` 是否正在运行，再读取 `state.json`；同时只接受最近 3 秒内被 CET 更新过的 `state.json`。如果游戏没启动、正在加载、或 CET 没有继续写状态，旧的 `state.json` 不会被当成当前 `StateSnapshot` 写入 JSONL。

### 录制行格式

```json
{"r_time":"2026-05-22T10:25:16.195","data":{"type":"cp2077.StateSnapshot","data":{"is_in_combat":0,"is_hacking_ui":0}}}
{"r_time":"2026-05-22T10:25:17.196","data":{"type":"cp2077.event.CombatStarted","data":{"eventName":"CombatStarted","eventBody":{"combatState":1}}}}
```

事件来自 `events.jsonl` 的标准化事件流；状态快照用于保留 `is_dialogue`、`is_in_combat`、`is_in_vehicle`、`is_hacking_ui` 这类持续状态。

### 录制后处理

生成带视频时间的 aligned JSONL：

```powershell
python -m env.cyberpunk.align_jsonl `
  --jsonl "D:\path\to\signals.jsonl" `
  --video "D:\path\to\video.mkv"
```

只保留落在视频范围内的行：

```powershell
python -m env.cyberpunk.align_jsonl `
  --jsonl "D:\path\to\signals.jsonl" `
  --video "D:\path\to\video.mkv" `
  --video-only
```

生成 signal 硬字幕视频：

```powershell
python -m env.cyberpunk.signal_subtitle --jsonl signals.jsonl --video video.mkv --burn-in
```

## Signal Reference

`message_monitor monitor` 默认只显示状态快照和最近事件，不主动扫描 quest/journal/tracked objective。需要调试任务面板时加 `--verbose`，此时才会周期性运行 `LIST_QUESTS`、`LIST_JOURNAL` 和 `LIST_TRACKED_OBJECTIVE`。

标准化后的事件都从 `events.jsonl` 读取，Python 端统一成 `eventName` / `eventBody`。

### 快照类 Signals

| Signal | 字段 |
|---|---|
| 角色状态 | `x`, `y`, `z`, `fwd_x`, `fwd_y`, `fwd_z`, `heading`, `health`, `stamina`, `is_dead`, `is_moving`, `is_dialogue`, `scene_tier`, `is_in_menu`, `menu`, `submenu`, `is_in_combat`, `combat_state`, `combat_source`, `is_in_vehicle`, `vehicle_camera`, `vehicle_source`, `is_hacking_ui`, `is_scanner`, `is_quick_hack`, `hacking_context`, `hacking_source`, `game_time` |
| 当前 active quest 列表 | `tracked_hash`，每个 quest 的 `hash`, `state`, `type`, `title`, `title_raw` |
| Active quest 进度树 | quest/phase/objective 节点的 `hash`, `class`, `state`, `title`, `depth`, parent/quest/phase context, `tracked`, `child_count` |
| 当前追踪目标 | tracked entry 及其 `objective`, `phase`, `quest` 上下文；每个 entry 包含 `hash`, `class`, `state`, `title`, `title_raw`, `tracked` |
| 背包物品列表 | `items: [{id, qty}]` |
| 装备槽列表 | `items: [{slot, slot_index, id, empty, source}]` |
| 单个物品数量 | `id`, `qty`, `source` |
| UI 菜单状态 | `is_in_menu`, `menu`, `submenu`, `source` |

任务 state 枚举：`0 Undefined`、`1 Inactive`、`2 Active`、`3 Succeeded`、`4 Failed`。任务 type 枚举包括 `MainQuest`、`SideQuest`、`MinorQuest`、`StreetStory`、`CyberPsycho`、`Contract`、`VehicleQuest`、`ApartmentQuest`。

完整背包枚举目前是 best-effort；需要稳定判定 pickup/buy task 时，优先使用 `ItemAdded` 事件或单个物品数量。装备槽枚举采用 snapshot diff；装备、卸下或丢弃当前装备会产生 `EquipmentChanged`。

### 标准事件流

| 类型 | `eventName` | 主要字段 |
|---|---|---|
| 任务事件 | `QuestStarted`, `QuestSucceeded`, `QuestFailed`, `QuestStateChanged` | `questHash`, `title`, `type`, `from`, `to` |
| 追踪目标变化 | `TrackedObjectiveChanged`, `TrackedObjectiveCleared` | tracked/from/to hash、title、class，以及 quest/phase/objective context |
| 目标状态变化 | `TrackedObjectiveStateChanged`, `ObjectiveStateChanged` | `hash`, `title`, `class`, `from`, `to`, `objectiveHash`, `phaseHash`, `questHash` 等 |
| 地图传送/位置跳变 | `FastTravelRequested`, `FastTravelCompleted`, `PositionJump` | `fromX`, `fromY`, `fromZ`, `toX`, `toY`, `toZ`, `distance`, `durationMs`, `source` |
| 通用菜单开关状态 | `UiMenuStateChanged` | `from`, `to`, `isInMenu`, `source` |
| 菜单页面导航 | `UiMenuNav` | `menu`, `submenu`, `fromMenu`, `fromSubmenu`, `scenario`, `rawItem`, `source` |
| 界面打开请求 | `UiActionRequested` | `menu`, `submenu`, `actionName`, `actionType`, `actionValue` |
| 游戏/存档 session | `GameSessionStarted`, `GameSessionEnded`, `SaveLoaded`, `GameSaved` | `saveName`, `saveIndex`, `saveLocation`, `saveQuest`, `saveTimestamp`, `sessionKey`, `isTemporary`, `isLoaded`, `isPaused`, `source` |
| NPC 对话/场景 | `DialogueStarted`, `DialogueEnded` | `from`, `to`, `sceneTier`, `source` |
| 战斗状态 | `CombatStarted`, `CombatEnded`, `CombatStateChanged` | `from`, `to`, `isInCombat`, `combatState`, `combatSource`, `source` |
| 载具状态 | `VehicleEntered`, `VehicleExited`, `VehicleCameraChanged` | `from`, `to`, `isInVehicle`, `vehicleCamera`, `vehicleSource`, `source` |
| 骇客/扫描界面 | `ScannerOpened`, `ScannerClosed`, `QuickHackOpened`, `QuickHackClosed` | `from`, `to`, `isHackingUi`, `isScanner`, `isQuickHack`, `hackingContext`, `hackingSource`, `source` |
| 扫描器 UI 文本 | `ScannerUiText` | `uiTextKind`, `uiText`, `uiTextRaw`, `uiTextArgIndex`, `uiTextSource`, `uiTextObjectDebug`, `uiTextSeq`, `uiTextHistory`, `isScanner`, `isQuickHack`, `hackingContext`, `hackingSource`, `source` |
| 扫描目标/可用动作 | `ScannerTargetChanged`, `ScannerContext` | `targetId`, `targetName`, `targetClass`, `targetRecordId`, `targetGroups`, `targetX/Y/Z`, `isTargetEnemy`, `targetConfidence`, `availableActions`, `availableActionCount`, `primaryAction`, `distance`, `uiTextHistory`, `source` |
| 扫描/快速破解输入诊断 | `ScannerInputAction`, `QuickHackActionCandidate` | `actionName`, `normalizedAction`, `actionType`, `actionValue`, `actionObject`, `targetName`, `availableActions`, `primaryAction`, `quickHackActionConfidence`, `quickHackActionSource`, `uiTextHistory`, `source` |
| 快速破解执行 | `QuickHackUsed`, `QuickHackDataSelected` | `targetId`, `targetName`, `targetClass`, `targetConfidence`, `actionName`, `quickHackActionConfidence`, `quickHackActionSource`, `quickHackDataName`, `quickHackDataActionId`, `quickHackDataRecordId`, `quickHackDataActionRecordId`, `quickHackDataTargetId`, `quickHackDataTargetName`, `quickHackDataDebug`, `normalizedAction`, `actionType`, `actionValue`, `source` |
| 角色成长 | `LevelChanged`, `AttributeBought`, `NewPerkBought`, `PerkBought` | `from`, `to`, `levelType`, `attributeType`, `perkType`, `ownerId`, `source` |
| 周围单位死亡 | `NearbyEnemyDied`, `NearbyUnitDied` | `entityId`, `entityName`, `distance`, `radius`, `isEnemy`, `enemyConfidence`, `killConfirmed`, `killNumber`, `targetGroups`, `playerX/Y/Z`, `npcX/Y/Z`, `source` |
| 装备槽变化 | `EquipmentChanged` | `slot`, `slotIndex`, `fromItemId`, `toItemId`, `source` |
| 背包事件 | `ItemAdded`, `ItemRemoved` | `itemId`, `quantity` |

`UiMenuStateChanged` 只表示菜单是否打开；Hub 内切换 Map/Inventory/Character 这种页面导航看 `UiMenuNav`。`UiActionRequested` 是输入请求级信号，不保证 UI 一定成功打开。

### 重要信号说明

- `GameSessionStarted` / `GameSessionEnded` 表示玩家进入或离开实际 gameplay world；`SaveLoaded` 表示一次读档完成后玩家重新拿到控制权。
- `DialogueStarted` / `DialogueEnded` 当前基于 `sceneTier >= 3` 判断，更准确地说是对话/剧情 scene 信号；大多数 NPC 对话能抓到，但某些剧情镜头也会触发。
- `CombatStarted` / `CombatEnded` 基于 `is_in_combat` 派生；目前 raw `combat_state=1` 视为 active combat，`2` 视为退出/冷却尾段。
- `VehicleEntered` / `VehicleExited` 表示玩家是否在载具上/车内；`VehicleCameraChanged` 记录第一/第三人称镜头切换。
- `ScannerOpened` / `ScannerClosed` 对应扫描界面；`QuickHackOpened` / `QuickHackClosed` 对应目标 quickhack 列表。
- `ScannerUiText` 是扫描器 UI 文本流，主要用于审计和诊断。`uiTextKind=quickhack` 表示 UI 上出现了某个 quickhack 名称，`uiTextKind=target` 表示 UI 上出现了扫描目标名；它不等价于玩家已经执行了 quickhack。
- `ScannerTargetChanged` 记录扫描目标变化；`ScannerContext` 记录当前目标可见的 quickhack/设备动作列表，例如 `availableActions=摄像头控制、关闭、引开敌人`。
- `QuickHackUsed` 是快速破解执行信号。优先使用 `quickHackActionConfidence=quickhack_data` 的记录；它来自 `QuickhacksListGameController.ApplyQuickHack` 的 `QuickhackData` / `m_selectedData`，能绑定执行瞬间的目标和 quickhack。`actionName` 是对外显示名，`quickHackDataName` 保留游戏内部或原始名，例如设备 quickhack 内部可能是 `远程解除`，最终显示为 `关闭`。
- `QuickHackDataSelected` 是 quickhack 选中态调试信号，默认不写入事件流；需要排查选择/执行不同步时才打开。`QuickHackActionCandidate` 是输入级兜底诊断信号，不作为最终 quickhack 使用判定。
- `LevelChanged` 记录人物等级提升；`AttributeBought`、`NewPerkBought`、`PerkBought` 记录属性点和专长点购买成功后的变化。
- `NearbyEnemyDied` / `NearbyUnitDied` 默认关注附近 35m 内死亡单位；`isEnemy`、`enemyConfidence`、`targetGroups` 用于审计目标分类。

## 评测存档

Fine-level 的外部存档获取、安装及加载步骤见[Fine-level Quest Eval](#fine-level-quest-eval)。

默认 Windows 存档目录：

```text
C:\Users\Administrator\Saved Games\CD Projekt Red\Cyberpunk 2077
```

当前随 repo 分发的存档：

| Save folder | Purpose |
|---|---|
| `eval_find_car` | 用于 `QuestObjectiveSucceeded/find_car`，也作为 `NavigateTo/task1` 的固定起点。 |
| `eval_pick_up_item` | 用于 `PickupItem/kyubi`，作为 `pickup` task set 的固定起点。 |

安装 repo 内置存档到游戏存档目录：

```bash
python -m env.cyberpunk.onekey_reset ckpt repo-list
python -m env.cyberpunk.onekey_reset ckpt install eval_find_car
python -m env.cyberpunk.onekey_reset ckpt install --all
```

加载某个 checkpoint：

```bash
python -m env.cyberpunk.onekey_reset ckpt load eval_find_car
```

`ckpt load` 会自动启动游戏（如果尚未运行），处理标题页和加载画面的“按空格继续”，
通过游戏返回的存档名称列表匹配真实索引，并在连续确认进入游戏场景后报告成功。
角色位置会与存档 metadata 对比并作为诊断信息输出，但不会作为失败条件，因为超梦、
赛博空间及其他脚本场景的运行时坐标可能与 metadata 不同。找不到名称或加载超时仍会
报错，且不会回退到索引 0。
存档目录必须已安装；例如 `28_裂头蚴4` 可直接作为 `load` 的参数。

更新这部分代码后，需要安装配套 Bridge（包含 `save_loader.lua`），并重启游戏或在 CET 中 Reload all mods：

```powershell
python -m env.cyberpunk.mod.install_mod --yes
python -m env.cyberpunk.onekey_reset ckpt load "28_裂头蚴4"
```

Quicksave 当前游戏状态，并复制成新的评测 checkpoint：

```bash
python -m env.cyberpunk.onekey_reset ckpt save --name eval_pick_up_item
```
