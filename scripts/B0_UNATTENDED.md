# 全量 B0 后台任务交接

2026-11-23 realtime 更新：新suite默认 `--time-mode realtime`；暂停对照显式传
`--time-mode synchronous`。旧manifest缺字段按synchronous解释，恢复旧任务时必须显式选择该模式，
禁止跨模式续采集。时间协议、日志与短验收见 [B0_RUNNING.md](B0_RUNNING.md)。
CPU验收不代表真实GPU闭环已通过。

2026-11-12：新版suite要求`--run-dir`位于本地磁盘，拒绝NFS；可用`--archive-dir`
指定网络盘归档。运行中所有日志、标记、视频、STOP和锁都在本地目录，采集/评分结束并
释放模型服务/GPU后才复制。归档最多等待`--archive-timeout 300`秒，超时不会删除本地数据。
这解决输出NFS阻塞监督的问题；模型权重仍从原路径读取，不能据此保证加载权重不受NFS影响。
当前本地NVMe专用目录：`/mnt/cfm_nvme_20261105/actrethink-user`（已创建，未启动新评测）。
不要用家目录或/tmp存整批录像：本机系统盘在本次检查时仅约2.3GB可用。


历史八卡批次（2026-11-10 23:57启动，已于11-11退出，存在采集/录像/评分错误）：
`/public1/zed/ar/b0/simple30_8gpu_20261110_235700`，tmux `b0-8gpu-20261110_235700`。
GPU0–7独立等候空闲，每60秒检查；30任务×3seed=90局，采集后自动评分。
查看：`tail -f /public1/zed/ar/b0/simple30_8gpu_20261110_235700/supervisor.log`。
初始8worker均waiting_for_gpu，仅说明后台排队成功；实际进度查status.json及workers/gpu_N/status.json。


2026-11-10提示词更新：新批次会冻结`minecraft_system_prompt.txt`和SHA256，恢复时使用
该快照并校验完整性；不要编辑快照。旧Simple30无该快照，不能用新版入口直接续采集，
请新建run-dir以免混用提示词。旧视频仍可离线评分。
明确的Model API断连失败允许一次整局重试，原始失败证据在任务的`failed_attempts/`，
最终`collection.json`记录`infrastructure_retry_pairs`。正常失败、预算超时或人工中断不因此重跑。
重启probe不会把TIME_WAIT当作服务监听，但真实端口占用仍会报错等待；不会终止其他服务。


## 多GPU并行入口（2026-11-10）

`run_b0_suite.py --gpus ...` 在每张指定的空闲卡上部署一份独立模型服务，由动态
任务队列分配任务；同任务内的seed/repeat保持串行。采集全部结束后并行运行本地
MCU视频评审。它加速整批任务，单局模型的推理速度不因此改变。省略`--gpus`
保留单卡入口；所有新运行固定使用v2动作映射，不再提供切换参数。

```bash
cd /home/user/ActRethink
# 先验证清单/seed/端口；不创建目录、不加载模型。
~/miniconda3/envs/mcu/bin/python scripts/run_b0_suite.py \
  --run-dir /mnt/cfm_nvme_20261105/actrethink-user/simple30_v2_multigpu \
  --archive-dir /public1/zed/ar/b0/simple30_v2_multigpu \
  --gpus 0 1 2 3 4 5 6 7 --difficulty simple --tasks-file scripts/b0_simple30.json \
  --seeds 0 1 2 --repeats 1 --dry-run

# 确认GPU编号与磁盘空间后，在tmux内运行。
tmux new -s b0-multigpu
~/miniconda3/envs/mcu/bin/python -u scripts/run_b0_suite.py \
  --run-dir /mnt/cfm_nvme_20261105/actrethink-user/simple30_v2_multigpu \
  --archive-dir /public1/zed/ar/b0/simple30_v2_multigpu \
  --gpus 0 1 2 3 4 5 6 7 --difficulty simple --tasks-file scripts/b0_simple30.json \
  --seeds 0 1 2 --repeats 1
```

run-dir请换成自己的新批次。Ctrl+b再d离开tmux；断开SSH后继续运行。
只采集加`--collect-only`，之后对同run-dir去掉该参数即可进行评分，已完成采集跳过。
恢复时可改变GPU列表/端口部署；任务、seed、repeat、动作版本和时间预算不可改变。
这不会自动接管仍在运行的旧Simple30队列，也不要同时用两条命令操作同一run-dir。

归档失败后只重试复制，无需重新加载模型：

```bash
~/miniconda3/envs/mcu/bin/python scripts/b0_storage.py \
  --run-dir /mnt/cfm_nvme_20261105/actrethink-user/simple30_v2_multigpu \
  --archive-dir /public1/zed/ar/b0/simple30_v2_multigpu --timeout 300
```

本地`archive_status.json`区分archived/archive_pending/archive_error，日志在archive.log。
目标目录仅接受空目录或同一run身份，不覆盖无关批次，不删除源文件。只有复制成功才写
目标`archive_complete.json`；若先前复制卡在内核NFS等待，继承的本地archive锁会阻止重复复制。
本地目录是恢复入口，网络盘是归档副本；manifest/report内绝对路径仍指向本地，不要删除本地
或直接在归档目录续采集。停止请touch本地run/STOP，归档阶段尚未同步最新进度是正常的。

历史8GPU批次的配置缺少新版video_timeout，且manifest含旧绝对路径，不能简单复制到本地
后运行resume。现有恢复针对新版兼容配置；旧结果保留，补测需新run或另外制定显式迁移方案，
不能把旧的部分运行当成已经补齐。本次修复未自动重启旧批次。

默认`--port-base 18100`，按GPU列表顺序使用成对端口：18100/18101、18102/18103等。
并行的第二批应换端口范围，例如`--port-base 18300`，避免端口冲突。worker的actor
会话/前缀缓存完全隔离，不能把多个环境指向同一服务。GPU编号为宿主nvidia-smi编号。
占用卡等待空闲，不终止其他进程；忙卡等待前不领取任务，其余卡可继续消耗队列。
新版本之间使用用户级GPU flock防止争卡，无法替代对外部训练/旧服务的占用检查。

结果仍是`<run>/simple/000_task/seed_N/repeat_NNN/`，不多套GPU分片目录：

- `status.json`：整批阶段和进度；`collection_summary.json`：采集汇总。
- `workers/gpu_N/status.json`：各卡当前任务、等待原因、服务PID。
- `workers/gpu_N/actor_service.log`、`judge_service.log`、health和actor_events：独立服务证据。
- `suite_evaluation.json`：统一MCU评分汇总、按难度统计、缺失视频和采集错误。
- `deployments/<启动时间>/`：当次GPU/端口/CPU线程配置及并行协调器源码快照。

停止：`touch <run>/STOP`；删除STOP后运行相同run-dir恢复。Ctrl+C也会协调停止并
清理自己启动的服务/环境。恢复保留已有尝试记录；若中断留下没有ledger的
单局目录，会补记`runtime_status=interrupted / reason=unrecorded_interruption`，保留全部文件，
退出batch让suite重启actor后继续剩余seed。不会重跑该中断局。旧`collection.json`若有
missing_pairs会归档为`collection.previous.<时间>.json`后继续补缺，不重跑已有失败。资源等待最多约60秒响应，正在进行的评分HTTP请求可能
等到返回或600秒超时；不终止其他实验。错误/STOP均释放GPU锁，保留已写入结果。

默认`--cpu-threads 2`限制各worker的OMP/BLAS/MKL/软件渲染线程；CPU/磁盘IO可能
成为瓶颈，多卡不会保证线性加速。磁盘低于`--reserve-gib 8`时等待，不自动删数据。
短验收可显式传`--game-timeout .4 --wall-timeout 120 --setup-timeout 180`，这些预算
写入manifest并在恢复时核对；正式默认仍是60/600/300秒，短验收不能算正式任务表现。

双GPU短采集已实测通过，报告入口：
`/public1/zed/ar/b0/parallel_smoke_20261110_2132`。两局各0.4秒、2轮有效动作，
验证独立服务和并行闭环；多卡评分与正式预算加速比尚未实测。

## 当前simple30队列（2026-11-09）

新批次：`/public1/zed/ar/b0/simple30_20261109_161411`；tmux为
`b0-simple30-20261109_161411`。30个simple代表任务、seed0/1/2各一局，共90局，
清单含选取理由，全部使用官方rubric。启动验收状态waiting_for_gpu，尚未开始游戏。
断线后队列继续等待，空闲时自动采集，结束后进行独立游戏模型的探索性MCU评分。

```bash
cat /public1/zed/ar/b0/simple30_20261109_161411/status.json
tail -f /public1/zed/ar/b0/simple30_20261109_161411/supervisor.log
```

新建同配置队列：在tmux中运行（run-dir换成新目录；旧目录则恢复同一批）：

```bash
~/miniconda3/envs/mcu/bin/python scripts/run_b0_suite.py \
  --run-dir /public1/zed/ar/b0/你的新批次 \
  --difficulty simple --tasks-file scripts/b0_simple30.json \
  --seeds 0 1 2 --repeats 1
```

此处repeats=1表示每个seed只做一局。某seed中断后会重启自己的服务，补剩余seed，
不静默跳过其他seed。任务配置、选择理由与模型冻结在suite_manifest.json和
task_selection.json；已有记录不覆盖。大批次默认仅保留原始视频与执行证据，
annotation按需导出。恢复当前队列使用launch.json中的resume_command，引用冻结清单。

## 旧全量批次记录

2026-11-09 输出管理更新：新suite在任务目录直接写batch汇总，单局为
`<run>/simple/000_task/seed_0/repeat_000/`（hard/compositional同理），不再有
内部batch/时间戳目录。已有suite按旧manifest兼容读取；已记录任务不重跑。
新版半途恢复复用任务下的seed/repeat记录，不覆盖已尝试局。标注导出统一为
H.264/yuv420p/faststart，需要ffmpeg/libx264；原始评分视频不受影响。

以下为旧批次启动交接，状态已过期：该批次在两局后停止，当前状态须读取status.json，
不能根据本页启动记录认为仍在排队或运行。最新研究/工程记录见
[Stage 01](../plan/stage-01-b0-evaluation-and-inference.md)。

2026-11-07 已实际启动宿主机 tmux，断开 SSH／结束聊天后仍由服务器进程运行。

- session：`b0-full-20261107_005326`
- 结果：`/public1/zed/ar/b0/full_20261107_005326`
- 最近一次启动索引：`/public1/zed/ar/b0/LATEST_FULL.json`
- 共182配置：simple83、hard82、compositional17；每项seed0、重复1次。
- 游戏60秒、墙钟600秒、初始化300秒；当前同步协议不把推理等待算作游戏时间。

启动验收时全部GPU被其他训练占用，状态是 `waiting_for_gpu`，不是已经开始
游戏推理。每60秒检查一次，按编号选择显存占用<1GiB、空闲显存≥30000MiB、
利用率<5%的GPU。不终止其他进程。磁盘小于8GiB剩余时释放自己的服务并等待。
共享结果盘启动时仅剩约14GB，后续空间变化可能使队列暂停。

## 查看／停止／恢复

```bash
cat /public1/zed/ar/b0/full_20261107_005326/status.json
tail -f /public1/zed/ar/b0/full_20261107_005326/supervisor.log
tmux attach -t b0-full-20261107_005326
```

tmux中 Ctrl+b 再 d 可离开；不要用Ctrl+C脱离。正常停止可创建STOP文件：

```bash
touch /public1/zed/ar/b0/full_20261107_005326/STOP
```

资源等待中最多约60秒响应；执行／加载阶段会检查并清理自己的进程；若正在
发起视觉评审请求，可能等待请求返回或600秒超时。也可在tmux中按Ctrl+C。

若状态为error或主机重启，检查日志和 launch.json 中的恢复命令。删除STOP后
在新tmux运行同一 `--run-dir` 即恢复，已记录的采集结果（包括失败）不会重跑。
失败保持首轮一次尝试的语义；如需重测失败，应单独建第二轮实验，不删除证据。
模型服务启动失败自动重试最多3次，之后记录error等待人工处理。

## 采集和评审

`scripts/run_b0_suite.py` 管理专用端口18002/18003和自己启动的服务。
采集按任务顺序执行，保存原始视频和决策截图/日志；不批量生成大型标注视频，
以控制磁盘占用。需要时可用现有视频导出工具从execution.jsonl补导。
基础设施/墙钟错误后，先停止自己启动的stage3服务，再启动干净会话继续。

所有采集完成后关闭stage3，加载 `/public1/gagent/models/Qwen3.5-9B-General-Game`
作无历史、多图本地评审；其服务代码是 `model_serving/vlm_judge_server.py`。
这是另一份游戏训练权重，不是独立通用评审模型，质量尚未校准。上游使用GPT-4o，
本地替代结果标为exploratory，不能声称复现GPT-4o或直接拿作已校准的论文结论。

162项复用官方rubric；20项缺失rubric（simple2、hard1、compositional17）用
MCU原 `rule_system_prompt.txt` 和任务文本在本地生成，保存原始回复及
`criteria_provenance.json`，明确标generated。无法生成／无法评分会记录error，
不捏造分数、不默默排除。

每任务 `collection.json` 记录采集状态、所选batch和报告，旧中断batch保留但
不会重复计入评分。每局mcu_rating保存评审原文、六维分数及请求attempts。
`suite_evaluation.json` 保存总结果、按难度汇总、逐项错误、官方/生成rubric来源
和采集状态。部分视频可供诊断，须结合collection_status区分基础设施错误。
全部结束自动关闭自己启动的服务，状态可能为completed或completed_with_errors。

CPU回归已通过；因GPU被占用，真实评审后端加载及评分可靠性尚未实测。
