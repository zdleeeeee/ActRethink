# R0 单 GPU 批量采集

## 配置与代码分层（2026-11-25重构）

- `configs/r0/simple30.json`：实验参数、任务清单、预算、资源策略和actor环境开关。
- `.env.r0.local`：机器路径与运行环境；示例见根目录`.env.r0.example`，不提交本机配置。
- `scripts/r0_config.py`：配置读取、校验和命令行覆盖，不修改全局`os.environ`。
- `scripts/r0_runtime.py`：构建actor环境和单局命令，不调度任务或启动进程。
- `scripts/run_r0_suite.py`：调度、进程生命周期、证据与恢复。

一份清单定义多个任务，不生成每任务脚本。共享配置中的相对路径以项目根目录解析；
换机器只调整本机环境文件。优先级为显式CLI覆盖实验JSON，模型/Python路径由本机环境提供。

```bash
bash scripts/run_r0.sh --config configs/r0/simple30.json \
  --run-dir /mnt/d/ActRethink-runtime/runs/new-r0 --dry-run
```

新run保存`config.resolved.json`并将完整解析配置纳入manifest及冻结校验。
旧manifest保留原格式恢复比较，另从旧actor启动日志核对新配置中的actor环境参数；
不会改写旧manifest来绕过校验。旧命令行参数仍兼容，不必逐任务维护启动命令。

2026-11-25。使用仓库内 `qwen3.5-weihao-history_reasoning_1004/server.py`，
不使用 `/home/dministrator/qwen3.5-open` 或 BF16 兼容服务。
该版本默认 FA3 面向 Hopper；本机5090显式配置其FA2路径，关闭不适用的LLM prefill graph。
目前依赖导入已核对；导入检查不能代替完整权重加载和本版本真实闭环验收。

默认读取原 `scripts/b0_simple30.json` 的30个simple任务，顺序不变。
单卡 `--gpu 0`，任务/seed全部串行；默认seeds0/1/2、各1次，共90局。
默认realtime、v2动作、reasoning；保留现有thought更新策略。评分跳过，
`unscored`不表示零分或失败。不存在 `--gpus` 多卡参数。

控制游戏预算60秒，**控制墙钟60秒**；初始化300秒、录像300秒、清理30秒另计。
外层watchdog仅给控制器额外1秒发布终止标记，控制器自身预算仍为60秒。
服务加载上限600秒。每局使用独立actor进程；本机每次加载的开销不计入控制墙钟，
所以90局总耗时会明显超过90分钟。GPU忙则等待，不停止其他任务。

## 启动（WSL Ubuntu终端）

`.env.r0.local`需包含本机 `MODEL_PATH`、`FP8_PYTHON`、`MCU_ENV_PREFIX`、
`JAVA_HOME`、`CUDA_HOME`。FP8_ROOT必须指向本仓库上述原推理目录。
确认原服务依赖已安装，输出放本地磁盘；不要使用NFS或空间不足的C盘。

```bash
cd /mnt/c/Users/Administrator/Desktop/zed/ActRethink
# 完整列出90局计划，不写文件、不查询GPU、不调用模型。
bash scripts/run_r0.sh \
  --run-dir /mnt/d/ActRethink-runtime/runs/r0-simple30-20261125 \
  --gpu 0 --dry-run

# 实际启动：一个GPU，不要使用旧八卡命令。
bash scripts/run_r0.sh \
  --run-dir /mnt/d/ActRethink-runtime/runs/r0-simple30-20261125 \
  --gpu 0
```

推荐首次先用另一run目录 `--seeds 0` 验证30局，再运行3seed批次；不能给同一批次
更改seed集合。此文命令不会被自动执行；本轮只做dry-run与回归验证。

## 停止、恢复与证据

```bash
touch /mnt/d/ActRethink-runtime/runs/r0-simple30-20261125/STOP
# 确认旧进程已退出后：
rm /mnt/d/ActRethink-runtime/runs/r0-simple30-20261125/STOP
bash scripts/run_r0.sh \
  --run-dir /mnt/d/ActRethink-runtime/runs/r0-simple30-20261125 \
  --gpu 0 --resume
```

resume拒绝模型配置/导出索引、推理源码、任务清单、seed、预算、端口、GPU等条件变化。
prompt和任务在首次运行时冻结，恢复时校验快照，不读取新的live prompt。
`ledger.json`原子写入，每个已记录的尝试（包括失败）都不重跑。
崩溃后若已有episode report则补记；无报告的中断目录保留为`.interrupted.*`后重试。
2026-11-25恢复修复：初始化失败时`video: null`合法，汇总记为录像缺失。
对控制尚未开始、0 tick且明确发生在MineStudio `_send_mission` 的连接断开，
允许一次重试；原目录完整保留为`.setup_failed.*`。重试次数由磁盘归档计数，
跨resume仍有界。模型解析错误、正常预算结束或其他失败不会因此重跑。
run锁与GPU锁在子进程退出后才释放；SIGINT/STOP会清理本轮自己启动的worker和actor。

布局：`simple/000_collect_dirt/seed_0/repeat_000/`，内含`config.json`、
`execution.jsonl`、`ticks.jsonl`、`report.json`、原始录像与watchdog证据。
顶层`manifest.json`、`frozen_hashes.json`、`ledger.json`、`status.json`保存配置和进度；
`actor_service.log`、`actor_events.jsonl`保留原服务日志。
不会自动生成评分或标注视频；现有导出工具仍可离线使用。

旧B0入口、调度/存储模块及操作指南已删除，历史复现请从Git历史取回。
保留 `b0_simple30.json` 作为指定任务清单；新R0不复用旧批次目录。

2026-11-25任务修复：上游`build_a_wall`的11×11×4实心填充区原先包含角色身体，
现通过`patches/mcu-build-wall-init.patch`将相同尺寸区域移到脚下（相对Y为-4至-1）。
材料和目标不变。旧批次的冻结任务、ledger和视频不修改；旧版本该任务应标记为
初始化配置缺陷，后续补测使用新run，不与原版无标记混合汇总。


### 挖掘补测：有界按键延续（2026-11-25）

配置 `configs/r0/mining6.hold1.json` 使用原 simple30 中的 6 个方块采集／挖掘任务，3 seeds，共 18 局。`idle_hold_ticks=1`：只有下一次 S1 推理仍在途时，在四 tick 动作耗尽后最多延续上一有效动作的持续按键 1 tick（50ms）；相机、滚轮、背包切换等一次性输入不重放，快捷栏保持当前选择。继续等待则释放；非法动作回退不触发延续。默认配置仍为 0，不改旧 R0 协议。

`ticks.jsonl` 的 source 分为 model / hold / idle；report 单列 held_ticks、idle_hold_ticks 和 effective_action_coverage。原 action_coverage 仍只统计模型动作 tick，避免悄悄改变旧指标含义。延续也可能多走／多挖 50ms，故作为独立实验配置；不据此保证任务完成。

后台补测新目录：`D:/ActRethink-runtime/runs/r0-mining6-hold1-20261125_235225`；原 90 局目录与 ledger 不变。本批仍使用仓库原 FP8 服务（包含上下文图像恢复修复），60秒游戏／控制墙钟，跳过评分。因此与旧批次相比同时包含服务修复，分析时需明确，不能将全部差异归因于按键延续。

2026-11-27：新增annotate_video配置，采集后释放actor再额外导出annotated/review.mp4，原视频保留；布局与离线命令见scripts/R2_RUNNING.md的“带侧栏的逐tick标注视频”。
