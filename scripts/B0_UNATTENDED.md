# 全量 B0 后台任务交接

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
