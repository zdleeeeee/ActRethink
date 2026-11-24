# B0：MCU 任务与完整视频评测

## Realtime 时间协议（2026-11-23）

新运行默认 `--time-mode realtime`，单局、batch、run_b0、suite 均支持；
暂停版对照需显式 `--time-mode synchronous`。旧配置缺少此字段视为 synchronous，
不能跨模式 resume，也不要把新实时结果并入旧暂停批次。

环境由唯一线程按20Hz逐tick推进；执行当前200ms动作块时，后台根据最新截图推理下一块。
提前返回的结果等当前块结束后应用；回复较慢时释放按键、相机和滚轮归零，世界继续推进，
不延续上一块鼠标增量。保留当前快捷栏。最多一个请求在途，不积压动作。
模型、历史与原 thought 更新目标策略保持原样；本次没有接入 stage4 或 GPT。

`execution.jsonl` 记录观察、请求与执行时间/tick；`ticks.jsonl` 逐tick记录实际动作和
model/idle来源；`report.json` 的 realtime 字段记录实际tick/s、空档、动作覆盖、重叠tick和延迟。
`inference_overlap_seconds` 按重叠tick数/20统计，是游戏时间；真实墙钟用各请求和执行时间戳计算。
原始视频覆盖推理等待期间的环境推进，可能包含初始化；标注视频仍是逐决策阅读版，不是实时回放。
若单tick耗时超过50ms，记录overrun，不快速补跑；未达到19 ticks/s须如实报告。

控制预算结束时不等HTTP返回；迟到回复不会执行。`session_reusable=false` 表示当前服务
不能直接开始下一局，batch会停止；suite释放并重启自己管理的actor后继续未尝试seed。
独立run_b0需按停止提示重启专用服务再resume。录像保存/校验期限与控制预算仍分开。

真实短验收（先检查GPU、服务和STOP，使用新本地目录）：

```bash
MODEL_API_URL=http://127.0.0.1:8002/v1/chat/completions MODEL_TIMEOUT=600 \
bash scripts/mcu_python.sh evaluation-main/eval/minecraft/run_batch.py \
  --task-config tasks/minecraft/combat_zombie_fixed.yaml --seeds 0 --repeats 1 \
  --time-mode realtime --evaluation-mode mcu --game-timeout 10 --wall-timeout 30 \
  --output-dir /mnt/cfm_nvme_20261105/actrethink-user/realtime-smoke
```

验收检查等待期间游戏画面变化、model动作块与后续请求时间重叠、空档按键释放、
录像帧数与初始化＋实际tick一致、平均控制吞吐至少19 ticks/s。
当前只完成CPU模拟验收；真实Minecraft/模型/录像闭环仍待服务器验收。

2026-11-12存储修复：后台suite使用本地`--run-dir`＋可选`--archive-dir`，操作见
[B0_UNATTENDED.md](B0_UNATTENDED.md)。单次run_b0入口仍沿用显式输出路径，若直接调用它，
也应指定本地`--run-dir`；本次NFS隔离与自动归档由suite入口负责。

2026-11-12录像修复：控制预算结束后，单独允许300秒保存/校验录像，再给30秒关闭环境。
可通过`--video-timeout 300`调整保存期限。正式MP4仅在完整解码与帧数核对后发布；
失败文件保留为.mp4.partial，不参与评分。新参数进入batch配置，旧批次不能静默混用resume。


2026-11-09 更新。默认：MCU 原任务 → stage3 → 原始视频 → MCU 抽帧、官方
prompt/rubric → 独立视觉模型 → 六维 0–10 分。B0 不再调用自定义击杀评分，
不据 VLM 分数推断二元成功率。旧原生评分只供历史复现，需在底层 runner 显式
传 `--evaluation-mode native`；旧代码、测试和 results 保留。

2026-11-10：通用操作prompt已更新，新增长按/释放、射箭、盾牌、床、船及GUI操作说明，
完整GUI仍待实机验收。请用新run目录测试；多GPU/suite入口会冻结提示词快照及哈希，
旧无快照suite拒绝继续采集以免混用新旧条件。断连重试与证据归档规则见[B0_UNATTENDED.md](B0_UNATTENDED.md)。

## 动作修复版 v2（2026-11-10）

模型和prompt仍输出六段按键；Minecraft运行入口固定使用v2，不再提供动作映射参数。
旧legacy批次拒绝续采集；历史结果保留，评分读取仍兼容。
**下一轮用新run目录显式启用v2，不要在旧run上切换版本或混合比较。**

```bash
# 无模型调用，检查参数已传到batch。
bash scripts/run_b0.sh --dry-run --tasks collect_dirt --seeds 0
# 在专用模型服务可用时启动一个新批次。
bash scripts/run_b0.sh --collect-only --difficulty simple \
  --tasks collect_dirt --seeds 0 1 2 --repeats 1
```

`run_eval.py`、`run_batch.py`和`run_b0_suite.py`同样支持此参数。suite恢复时沿用
manifest冻结版本；显式请求不同版本会拒绝。run_b0/batch的resume也拒绝版本变化。

v2保留鼠标浮点总量并直接分给四tick，滚轮总量只分配一次；按键保留中点规则，
对未被中点覆盖的连续按住区间补一个最大重叠tick（相同重叠取较早tick）。
33ms短按会近似为50ms；6→4无法保证所有按下/释放边沿都无损。
实际引擎没有注册的动作（当前Q/drop）会记录错误并按现有规则回退空动作，
不会伪装成成功执行。`execution.jsonl`中`adapter.tick_actions`记录实际提交的tick，
包含camera、按键和快捷栏；`executed_action`继续保留六片请求格式。

独立静态环境验收（不调用模型）：

```bash
OMP_NUM_THREADS=1 bash scripts/mcu_python.sh scripts/minecraft_adapter_smoke.py
```

结果写到`results/minecraft_adapter_smoke_v2/`。2026-11-10本机实测通过：累计转向90°、
20次dx=1约+3°、20次dy=-1约-3°。这只验收静态动作链路，不等于模型任务表现，
也不代表完整GUI/丢物品支持。

## 多GPU整批运行

多GPU使用`run_b0_suite.py --gpus 0 1 2 3`，每卡独立服务、动态分配任务，采集和
视频评审均支持并行；同一任务内的seed串行。完整tmux命令、STOP/恢复与日志位置见
[B0_UNATTENDED.md](B0_UNATTENDED.md)。`run_b0.sh`仍是连接已有单个服务的入口。

## tmux 中采集

```bash
cd /home/user/ActRethink
tmux new -s b0
nvidia-smi
ss -ltnp 'sport = :8002'
mkdir -p /public1/zed/ar/b0/services
# 先确认 GPU0 空闲，否则换空闲 GPU，不终止他人实验。
CUDA_VISIBLE_DEVICES=0 PORT=8002 \
BF16_LOG_FILE=/public1/zed/ar/b0/services/stage3-bf16.jsonl \
bash scripts/serve_stage3_bf16.sh
```

stage3 服务独占，每局 reset。保留 Adaptive Thinking、默认间隔135、历史15、
最大图片135，以及原目标更新策略。等待模型加载后，Ctrl+b 再 c 新建窗口：

增量预处理更新后需重启自己的服务才能生效，启动命令不变，默认
`KV_CACHE_MODE=prefix`。`/health` 中应出现
`input_preparation: new_images_only_with_grid_metadata`；warm日志应为
`processed_images=1`、`prefill_images=1`，完整重建时可大于1。
CPU预处理基准见 [BF16_PERFORMANCE.md](../model_serving/BF16_PERFORMANCE.md)，
尚不能据此保证60秒游戏可在600秒墙钟内跑完。新旧代码结果使用不同批次。

```bash
cd /home/user/ActRethink
# 验证计划：不创建结果、不访问模型、不启动 Xvfb。
bash scripts/run_b0.sh --dry-run --tasks collect_dirt mine_iron_ore combat_zombies --seeds 0
# 先一局，不需要评审服务。
bash scripts/run_b0.sh --collect-only --tasks combat_zombies --seeds 0 --repeats 1
# 确认后 3任务 × 3seed × 1次 = 9局。
bash scripts/run_b0.sh --collect-only --difficulty simple \
  --tasks collect_dirt mine_iron_ore combat_zombies --seeds 0 1 2 --repeats 1
```

`--difficulty` 支持 simple/hard/compositional；默认 simple，任务默认
combat_zombies。自定义配置用可重复的 `--task-config`，与 `--tasks` 二选一。
相对路径以仓库为基准。每项须有同名官方 rubric；自定义目录用 `--criteria-dir`。
缺少 rubric 在开始前报错，不静默跳过或生成替代标准。

默认每局游戏60秒、墙钟600秒、初始化300秒，可分别用 `--game-timeout`、
`--wall-timeout`、`--setup-timeout` 改动，游戏预算须为0.2秒倍数。不使用原生
成功信号提前结束。预算结束为 unscored（待视频评审），不是任务失败。
墙钟超时／环境错误会停止批次，防止远端还在计算时复用会话。

Ctrl+b 再 d 脱离，`tmux attach -t b0` 返回。Ctrl+C 等待 worker 清理。
默认每次启动创建一个新run目录；seed/repeat共享这个run，但各自独立记录。
也可用 `--run-dir /public1/zed/ar/b0/my_collect_dirt` 指定确切目录。结束后关闭
自己启动的模型服务。

若批次中止，先检查日志并重启专用server，再用相同任务、seeds、repeats和预算恢复：

```bash
bash scripts/run_b0.sh --collect-only --difficulty simple \
  --tasks collect_dirt --seeds 0 1 2 --repeats 1 \
  --run-dir /public1/zed/ar/b0/你的原run目录 --resume
```

仅支持新版layout-v2目录。已经记录的尝试（包含失败/超时）不会重跑，只补未尝试
的seed/repeat；失败重测应新建run。若进程硬退出留下未记录的半成品，明确报错，
不自动覆盖。配置变化也拒绝恢复；恢复时新health/代码快照保存在 `resumes/`。

## 本地 VLM 视频评分

支持具有多图输入能力的本地 OpenAI Chat Completions 兼容服务。模型由用户
部署，本项目不自动下载／启动评审模型。执行服务和评审服务使用独立端口会话。
显存不足时，采集结束先关闭 stage3，再部署评审模型：

```bash
cd /home/user/ActRethink
export MCU_JUDGE_BASE_URL=http://127.0.0.1:8003/v1
export MCU_JUDGE_MODEL=你的视觉模型服务中的模型ID
# 无鉴权的本地服务无需密钥；有鉴权可在终端设置 MCU_JUDGE_API_KEY。
export NO_PROXY="${NO_PROXY:-},127.0.0.1,localhost"
bash scripts/evaluate_b0.sh --run-dir /public1/zed/ar/b0/实际时间戳
```

使用采集时打印的实际目录，评分不启动 Minecraft 或 Xvfb。
`MCU_JUDGE_TIMEOUT` 默认600秒。也可配置远程视觉 API。
若 GPU 资源允许同时运行执行和评审服务，设好上述变量后不带 `--collect-only`
运行 B0，即可自动完成采集和评分。

评分失败、截断或格式不符保存 error 和原始回复，不记零分。重跑评分命令会
重试未完成项、复用成功项；每次请求保存独立 attempts 目录。一个 run 固定其
评审结果；改变模型变量不会重新评分已成功项，比较评审模型须另建评审目录。

## 结果

默认 `/public1/zed/ar/b0/<北京时间时间戳>/`：

```text
<run>/
  manifest.json, summary.json, server_health.json, ...
  000_collect_dirt/
    task.yaml, criteria.txt, batch_config.json, episodes.jsonl, report.json, console.log
    seed_0/
      repeat_000/
        config.json, execution.jsonl, report.json, watchdog.json, ...
        frames/
        video/episode_1.mp4
        annotated/execution.mp4
      repeat_001/                 # --repeats 2 时
    seed_1/repeat_000/
```

只有顶层run自动添加时间戳，任务内不再嵌套 `batch/<时间戳>` 或episode时间戳。
任务级report是汇总，repeat内report是单局结果。评审读取同时兼容旧目录。

- `manifest.json`、`server_health.json`、git版本/diff、任务/prompt/rubric快照。
- `summary.json`：采集和评分运行状态。
- `mcu_evaluation.json`：逐视频评分、逐任务均值、按局均值、按任务宏平均、
  错误／待评分数、预期局数、已记录局数、缺视频数、采集批次报告。
- 每局 `execution.jsonl`、`frames/`、`report.json`、`video/episode_1.mp4`。
- 每局 `mcu_rating/episode_1/rating.json`、`response.json`、`answer.txt`、
  `attempts/<请求编号>/`：原始回复、采样索引、模型配置和请求状态。不保存密钥。
- `annotated/execution.mp4`：给人阅读输入/thought/动作的标注视频；H.264、
  yuv420p、faststart，支持浏览器/IDE预览，不会传给评审模型。需要PATH中有带
  libx264的ffmpeg；编码成功后才原子发布。默认导出，`--no-annotated` 可节省时间。

旧版mp4v标注视频可修复（原版保留为 `execution.mpeg4-original.mp4`）：

```bash
~/miniconda3/envs/mcu/bin/python evaluation-main/eval/visualize_evaluation_jsonl.py \
  --repair-video /你的单局目录/annotated/execution.mp4
```

2026-11-07/08三seed历史结果的统一查看入口：
`/public1/zed/ar/b0/collect_dirt_20261107_235818_review/`。
该目录仅通过软链接整理旧局，不移动原数据、不新增实验，也不用来resume。

六维：Task Progress、Action Control、Error Recognition and Correction、
Creative Attempts、Task Completion Efficiency、Material Selection and Usage。
全部为0–10分，只有有效评分进入均值；不是成功率。缺局或评审错误使评分命令
非零退出。中止批次已有视频可单独评分，但须同时检查采集错误和缺局数。

## 对应上游和限制

沿用 MCU `auto_eval/prompt/single_rating_prompt.txt`、同名 `criteria_files`
和原抽帧规则：每25帧取一帧，超过60张时改为每70帧取一帧。这不是60张硬上限，
长视频可能输入很多图。输入仅为任务名、rubric、原始视频帧，不含 actor thought
或内部评测信息。视频可能包含初始化。

修正上游硬编码 API、相对路径依赖、同任务多局结果覆盖、缺失标准静默跳过和
无效结果进入均值的问题。这是 MCU evaluation 协议适配，不是逐字复现脚本。
执行使用 stage3键鼠adapter、20Hz录像和同步step协议，与上游示例agent、步数、
录像fps不同，不能直接横比原论文分数。defaults 不作完整Hydra展开，与上游
基础读取器只取 commands/text 的方式一致；未承诺全部任务和GUI操作可运行。

先小批验证和人工抽查。本地模型能接入不代表其评分已可靠；正式论文需校准
评审模型。stage3自评只应标为探索条件，并与独立评审区分。
