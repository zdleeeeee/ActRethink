# 本机 R0 准备与运行

2026-11-25更新：批量入口见 [R0_BATCH.md](R0_BATCH.md)。当前强制使用本仓库
`qwen3.5-weihao-history_reasoning_1004/server.py` 的原FP8服务，单GPU串行，
控制墙钟默认60秒。下述11月24日SM120分支的性能结果属于历史验收，不能当作
当前指定目录版本的实测结果。当前指定版本已通过FA2依赖导入，完整加载/闭环待验收。

2026-11-24。本机使用 Ubuntu-22.04 WSL2；Windows 的 Python 不作为 Minecraft
运行时。隔离环境位于 `/home/dministrator/actrethink-runtime/{mcu-native,actor-native}`，
Java 8 位于 `/usr/lib/jvm/java-8-openjdk-amd64`。机器配置保存在仓库根目录
`.env.r0.local`（忽略文件）；执行入口为 `scripts/r0_local.sh`。

`mcu-native` 使用 Python 3.11，通过 `.pth` 只读继承既有
`/home/dministrator/inference/.venv` 的 Torch 2.10/CUDA 12.8；
`actor-native` 使用 Python 3.13 的 system-site-packages 覆盖环境，只读继承
Miniconda base 的 Torch 2.12/CUDA 13 与已编译 causal-conv1d，覆盖安装
Transformers 5.14.1 配套服务依赖。旧环境不修改。此组合与服务器旧
Torch 2.8 环境不同，不能直接混合性能结果。依赖版本应随 run 保存。

MineStudio 按本项目模拟器路径安装；未安装其训练、数据集与 pyrender 等
无关可选功能，因此不作为完整 MineStudio 训练环境使用。

模型为用户选定的
`ltzheng/Qwen3.5-9B-General-Game-Stage3-Final5-Balanced`，分支
`from-s1-final13498-final5-balanced-s42-lr2e5-20261108-checkpoint-1000`，
commit `0ce77d111209d050d2e9dcf5711cb540af410c21`。
Windows 路径 `D:\models\Qwen3.5-9B-General-Game-Stage3-Final5-Balanced`，
WSL 对应 `/mnt/d/models/Qwen3.5-9B-General-Game-Stage3-Final5-Balanced`。
项目讨论称其为 stage4，原始仓库和训练说明仍使用 Stage3 命名；保留来源名称。

## 检查与启动

在 Ubuntu-22.04 终端进入仓库：

```bash
cd /mnt/c/Users/Administrator/Desktop/zed/ActRethink
bash scripts/r0_local.sh check-runtime
# 包含权重下载完成记录与文件大小检查；下载未完成时必须失败。
bash scripts/r0_local.sh check
```

准备完成后，先检查 `nvidia-smi`、端口 8002 和当前运行任务。独占服务在终端一启动：

```bash
bash scripts/r0_local.sh serve
```

终端二可执行无模型的真实 adapter 验收，输出独立时间戳目录：

```bash
bash scripts/r0_local.sh adapter
```

真实模型短接口验收示例，需确认模型服务 `/health` 就绪后手动运行：

```bash
bash scripts/r0_local.sh run \
  --task-config MCU/MCU_benchmark/task_configs/simple/collect_dirt.yaml \
  --seeds 0 --repeats 1 --reasoning \
  --game-timeout 10 --wall-timeout 30 --setup-timeout 300 --video-timeout 300 \
  --output-dir "/mnt/d/ActRethink-runtime/runs/r0-interface-$(date +%Y%m%d_%H%M%S)"
```

入口显式使用 `--time-mode realtime --evaluation-mode mcu`。这是采集，尚未调用
MCU 视觉评分。短局只用于验收，不能当正式 R0 结果；`collect_dirt` 初始已有
64 dirt，需看新增获取与地形变化。正式任务与预算按 Stage 02 计划冻结。
`session_reusable=false` 时先关闭并重启自己的 actor，再恢复剩余 seed。

## 当前配置的边界

当前本机 `.env.r0.local` 已选择 `R0_ACTOR_BACKEND=fp8`，由
`scripts/serve_stage4_fp8.sh` 调用本仓库 `qwen3.5-weihao-history_reasoning_1004/server.py`，
使用 Miniconda base Python、CUDA 13.3 工具链，在5090上显式选择FA2。
不自动替换成外部SM120分支；实际优化开关须以本版本启动日志为准。
`R0_ACTOR_BACKEND=bf16` 仍保留兼容服务入口；切换后端必须另建批次。

此前本机 actor 复用 HF BF16/SDPA 兼容服务，采用 prefix cache。初始配置为
8192 token、8 张上下文图片、15 轮 reasoning history、不强制周期 thought；
这些是 24GB GPU 的接口验收起点，尚未校准为正式 stage4 R0 条件。
客户端仍启用 reasoning，沿用现有 thought 更新策略；这不代表每轮有 thought。
服务 `/health` 和单局配置需随实验保存，比较组使用相同设置。

2026-11-24延迟诊断补充：该兼容服务在真实180秒轨迹中服务延迟中位约644ms，
其中decode中位465ms；不能据此认为本机优化引擎也只能达到该速度。本机另有
`/home/dministrator/qwen3.5-open`（检查时commit `1438757`），其源码与说明包含
SM120 FP8、CUDA Graph、T4 MTP优化，旧BF16 R0批次未使用。
后端切换需另建配置并验收动作/历史/采样语义。诊断证据见
`results/r0_latency_diagnostics_20261124/report.json`。

随后原FP8 server已对同一checkpoint、同一录制观测序列重放40轮，全部可解析；
剔除前5轮后端到端延迟p50=106.65ms、p95=192.10ms。它使用原生FP8/grammar/MTP
及phase默认设置，生成历史也会不同，不作为仅改变数值后端的严格消融。
证据目录：`D:\ActRethink-runtime\diagnostics\fp8-20261124_175545`。

原FP8随后完成180秒真实realtime长测试：延迟p50=127.82ms、p95=208.89ms，
动作块覆盖97.08%，874轮有效动作、0回退，19.9805 ticks/s；原始录像3662帧
完整校验通过。记录见 `results/r0_fp8_20261124_180053/report.json`，仍跳过评分。

环境、模型下载校验、真实引擎 reset/step、模型闭环与实时吞吐是不同验收项。
检查通过不代表完整闭环通过。正式验收核对 `ticks.jsonl`、`report.json` 中的
tick/s、model/idle 覆盖、overrun、观察年龄与录像帧数，以平均至少 19 ticks/s
为短验收目标，未达到时如实记录。

MineStudio 安装依据：[官方安装说明](https://craftjarvis.github.io/MineStudio/overview/installation.html)。
运行使用官方 MineStudio 1.1.6，不将 MCU 内置 minestudio 放入 PYTHONPATH。
引擎来源固定为 `CraftJarvis/SimulatorEngine` commit
`48d4809cfddc7e2b85295e8c39b3c5e8c6d46ae7`，资源放在
`/home/dministrator/actrethink-runtime/minestudio`。

## 本机验收记录（2026-11-24）

- mcu 环境 realtime 12 项、adapter 10 项、单局闭环 14 项通过。
- actor 环境 API 3 项、prefix 3 项、小型真实 Qwen3.5 一致性 1 项、服务状态 3 项通过；GPU BF16 运算及 causal-conv1d 内核实测通过。
- 真实 adapter reset、移动、90°转向、微小鼠标输入、再次 reset 通过。
- 真实 Minecraft＋350ms 合成回复的 realtime 短检查：100 tick／5 秒，19.9976 ticks/s，0 overrun，48 model tick／52 idle tick；录像 242 帧全部解码通过（包含初始化）。此为环境验收，不是 stage4 闭环或任务成绩。
- 证据在 `D:\ActRethink-runtime\checks\realtime-probe-20261124_163412`；实际依赖快照在 `D:\ActRethink-runtime\environment`。

复查 realtime 环境可运行：

```bash
set -a; source .env.r0.local; set +a
bash scripts/mcu_python.sh scripts/diagnostics/minecraft_realtime_probe.py \
  --output-dir "/mnt/d/ActRethink-runtime/checks/realtime-probe-$(date +%Y%m%d_%H%M%S)"
```

C 盘宿主空间紧张，日志、录像及新下载均使用 D 盘。不要把已有 WSL 虚拟磁盘的
逻辑空闲空间当作 C 盘可用空间；本轮没有停止用户的 WSL 登录会话去压缩虚拟磁盘。
