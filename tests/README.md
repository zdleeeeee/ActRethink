# 测试入口

任务事实与简化评测：`python -m unittest discover -s tests -p test_task_facts.py -v`。
覆盖三值事实、当前／历史进展、独立终局与额外指标、首次奖励去重、重标与版本保护、六题正反例及新环境替身接入。
不需要游戏、模型或API；CI同时运行此组及原Stage03测试。

Stage03：`python -m unittest discover -s tests -p 'test_stage03.py' -v`。
覆盖Watcher替身与realtime控制器集成、奖励去重、训练数据审核／mask、课程和阶段恢复；
同时检查vendored Watcher题库与源码一致。无需游戏、API或GPU，需NumPy。
`test_stage03_torch.py`需要torch、Transformers及PEFT，检查真实LoRA梯度、保存恢复及合并；
缺依赖时明确跳过。使用与真实验收边界见`docs/STAGE03.md`。

按需R2：`test_failure_coordination.py` 覆盖困难信号、长按保护、证据因果性、求助和分段实机替身闭环；`test_experiment_matrix.py` 覆盖配对轮换、有界恢复、守护心跳和人工标签保留。守护进程测试需Linux，CPU替身测试不调用API或GPU。

`test_r0_suite.py`：新R0单卡批量采集的dry-run、STOP、恢复、冻结输入和actor清理。

从仓库根目录执行。主项目测试保留现有文件名，避免破坏单模块运行命令；
共用的 `FakeSim`、`Env`、`Client`、`ScoredEnv` 与任务数据位于 `minecraft_fixtures.py`，
测试模块之间不互相导入。

| 文件组 | 用途 |
| --- | --- |
| `test_minecraft_*.py` | 动作映射、暂停／实时闭环、批次与录像 |
| `test_fixed_task.py`、`test_scored_episode.py` | 原生评分、初始条件、预算及私有状态权限 |
| `test_mcu_evaluation.py`、`test_vlm_judge.py` | MCU视频评分与judge生成停止符 |
| `test_b0_*.py`、`test_output_layout.py` | 启动、suite、多卡、存储及结果恢复 |
| `test_bf16_*.py` | 模型服务、HTTP接口、输入预处理与前缀缓存 |
| `test_video_export.py` | 标注视频导出 |
| `upstream/test_mcu_task_parser.py` | 外部MCU checkout补丁；缺少checkout或导入依赖时跳过 |

Minecraft、批次和suite测试主要在Linux的mcu环境运行；模型服务测试需对应服务环境依赖。
CPU替身测试不代表真实Minecraft、GPU模型或实时吞吐验收通过。

```bash
bash scripts/mcu_python.sh -m unittest discover -s tests -p 'test_minecraft_realtime.py'
bash scripts/mcu_python.sh -m unittest discover -s tests -p 'test_minecraft_adapter.py'
# 外部补丁测试可单独运行，也会被tests目录的unittest discovery发现。
bash scripts/mcu_python.sh -m unittest discover -s tests/upstream
```

真实环境动作验收保留 `scripts/minecraft_adapter_smoke.py`。
旧固定僵尸脚本移至 `scripts/diagnostics/minecraft_fixed_task_smoke.py`，仅验证原生评分，
从根目录用 `bash scripts/mcu_python.sh scripts/diagnostics/minecraft_fixed_task_smoke.py --repeats 3`
运行；不调用模型，不作为MCU质量评分或模型能力结果。

旧 B0 调度器专属测试已随旧入口删除；当前批量调度回归使用 `test_r0_suite.py`。

R2 CPU 协调与实时闭环：`python -m unittest discover -s tests -p test_minecraft_coordination.py`；使用替身 S2，无外部 API 调用。

固定 system 前缀／原 FP8 warm/cold 消息准备：`python -m unittest discover -s tests -p test_minecraft_fixed_prefix.py`。无 GPU 或外部 API。

逐tick标注视频：`python -m unittest discover -s tests -p test_review_video.py`，覆盖时序隔离、动作表示和主区域缩放。

## 多轮固定规则自训练

`python -m unittest discover -s tests -p 'test_self_training.py' -v` 覆盖多轮模型传递、配额和历史回放、去重、场景隔离、成功轨迹过滤、动作监督掩码、停止／恢复及真实本地 HTTP 服务生命周期；不调用外部 API、Minecraft 或 GPU。

暂停推理采集／评测：`python -m unittest discover -s tests -p 'test_minecraft_pause.py' -v`。覆盖推理期间不推进tick、动作后新画面、部分动作、真实上下文导出、可选墙钟保护及Stage03入口。`test_r2_periodic_check.py` 同时检查 realtime 的20秒和 pause 的400tick语义；不调用外部S2。
