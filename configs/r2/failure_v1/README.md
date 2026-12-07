# 按需 R2 首版

2026-12-05：event配置显式选择`coordinator_type: r2`和`periodic_check_seconds: 20`。这是R2专属的事件＋兜底核查策略：自最近一次实际请求发出计墙钟，任意触发来源都重置计时；有请求在途时不并发，到期后在可用时核查。通用EventCoordinator无此定时器。取消问题kind分类，统一取证window_seconds/max_images，保留原策略默认的20秒/16图；source只作触发溯源。其他原有预算不变。新实验仍为三个复合任务×seed0×3repeat，使用新时间戳，旧结果不改。

当前完整复合任务评测配置为 `composite_event9.json`：仅按需R2，三个自定义任务、seed0、每任务repeat3次，共9局，沿用180秒预算。紧凑布局直接沿用旧批次的类别/编号任务/seed/repeat路径，例如 `compositional/000_actrethink_combat_zombie_skeleton/seed_0/repeat_000/`；不再增加episodes或episode文件夹。公共config与内部.runtime仍各保留一份，旧结果不搬动。

新紧凑布局通过矩阵配置 `compact_output: true` 启用；单局流程验收配置为 `compact_review1.json`。公共配置只保存于run/config，单局证据直接写run/episodes/<任务>/seed_N/repeat_N，不再套完整suite或episode目录；私有锁、心跳、actor运行日志和作业恢复记录进入.runtime。根目录manifest/status/episodes.jsonl/summary.json/human_review.csv用于查阅；顶层STOP仍有效。S2原始请求和响应分别保存于单局s2_requests，事件日志只保留请求引用、响应正文及usage摘要，不重复Base64或完整reasoning。旧布局继续兼容，旧结果不迁移。截图和双视频的保存策略不变。

2026-12-03 回复审计：旧27局72次S2完成记录中47次正文为空且finish_reason=length，4次为截断正文，另有2次网络超时。max_completion_tokens包含内部reasoning，不能当作最终指导字数。新配置4096总输出预算、60秒请求/年龄预算；正文仍要求简短，不采用length截断的回复，日志和视频明确显示预算耗尽。三个任务文本＋合成图实网复验通过，真实游戏中的复杂failure仍待重测。任务text只含初始配置和目标，自定义/评分信息移至actrethink_metadata；协作规则集中在evaluation-main/eval/system_prompts/Minecraft_coordination.txt，仅启用R2时注入system。

2026-12-03 网络修复与本轮评测：`composite_event27.json` 仅按需R2，3个自定义任务×seed0/1/2×repeat0/1/2，共27局、各180秒；重复有独立目录并保留恢复计数。机器环境变量 `R2_DNS_CONFIG` 可指向 `configs/network/s2_doh.json`，仅S2客户端经HTTPS DNS解析模型域名，使用DNS TTL缓存，保持原域名SNI与证书校验，不固定模型服务器IP、不修改系统DNS、不安装后台系统服务。机器变量和密钥不提交，DNS配置和实现哈希进入新批次清单。

2026-12-03 更新：S2证据改为动作块开始前的执行画面＋随后实际执行的逐tick输入；不发送S1原始六片提案或决策截图，不合并输入。按实际边界选取最近连续片段，图片数量超预算则缩短窗口，缺失边界图显式记录。旧dense_fps/dense_tail_seconds参数仅作旧配置兼容，不再控制取图。

S1用“求助：……”报告困难，用“阶段完成：阶段；可见证据；请求下一目标”请求推进；报告由S2结合画面核实，不自动视作成功。S2正常plan通常10至30字，仅明确failure时增加必要操作细节，通常50字以内。

新增 `composite_matrix.json`：combat僵尸→骷髅、额外采泥→建柱、采木→木板→工作台，3任务×2seed×3条件=18局、各180秒。任务文本明确配置的初始物资与定量要求，均为自定义非官方任务。入口命令将matrix.json换为composite_matrix.json；此矩阵不自动串联旧验收，尚未实机验证，不应与旧任务成绩混合。日志区分初始化、主动求助、阶段完成和规则请求，可用于人工分析求助漏报、错误完成判断及提示遵循。

2026-12-03 更新：event与periodic条件默认从第一帧发起一次S2任务初始化，无S2对照仍不调用。此请求独立于困难检测，包含在调用预算中，S1继续异步执行；初始化回复不会冒充实时状态。网络异常记录脱敏原因分类，失败／空回复／过期回复不再永久锁住去重，每个来源＋问题＋指导版本最多尝试3次，沿用冷却，不在HTTP线程盲目重试。

新批次正常结果改为 `episodes/<条件>/<任务>/seed_N/episode/`，该seed目录保留suite配置和服务日志；调度输入位于`inputs/`，只在实际重试时生成`retries/`。不再创建`cells/`或`attempt_0/`。验收仍独立保存在`acceptance/`，用于防止验收数据混入正式配对统计。旧路径和旧证据不迁移，修改源码和任务后须新建批次。

MCU现为普通源码目录，来源见`MCU/UPSTREAM.md`；任务文本的初始物资属于事先告知的实验配置，不代表在线读取背包。collect_dirt和craft_oak_planks已经改为中文定量目标，自定义复合任务位于`compositional/actrethink_collect_wood_craft_table.yaml`，不是官方标准任务或自动评分结果。

`suite.json` 保存共同的执行条件，`matrix.json` 定义任务、seed、轮换顺序和守护参数，`off/periodic/event.json` 定义协调条件。凭据与机器路径仍来自 `.env.r0.local`，不写入配置。

```bash
bash scripts/run_experiment.sh --config configs/r2/failure_v1/matrix.json \
  --run-dir /mnt/d/ActRethink-runtime/runs/r2-failure-NEW --dry-run

bash scripts/run_experiment.sh --config configs/r2/failure_v1/matrix.json \
  --run-dir /mnt/d/ActRethink-runtime/runs/r2-failure-NEW
```

先执行 acceptance 中的采泥、合成两局，各180秒；两局运行、录像及标注完整、至少10个有效决策且至少收到一次接纳指导，才启动36局正式配对实验。验收数据单独保存。未触发求助导致没有指导也会阻止正式批次，需要检查机制，不能伪造一次求助来通过验收。

后台使用 Linux `nohup` 或 tmux。已有 GPU 服务不终止，资源不足时等待。重新执行同一命令会读取清单和 ledger；配置或源码变化拒绝混入旧批次。不要在排队或运行后修改被冻结的代码和配置。

顶层 `STOP` 停止验收或正式实验；停止不会自动恢复。`heartbeat.json` 显示正式矩阵当前组合和阶段；验收时查看 `acceptance/heartbeat.json`。`guardian.json` 记录自动恢复。每个组合的suite位于`episodes/<条件>/<任务>/seed_N/`，重试另存`retries/<组合>/attempt_N/`，旧证据不覆盖。自动恢复从局首重跑，不延续半局游戏状态；每组合最多两次。正常结束或已记录的模型行为错误不自动重试。

`matrix_status.json` 为调度状态，`matrix_ledger.json` 为已记录组合。CPU通过不等于游戏验收；completed也不代表任务成功。正式实验结束后生成 `metrics.json` 与待人工填写的 `human_review.csv`，再次汇总不会覆盖人工填写内容：

```bash
python scripts/summarize_experiment_matrix.py --run-dir /path/to/matrix
```

本地规则只识别部分低变化、重复交互模式，任务进展未知；长按占比较高的单一操作被保护，可能漏掉自信但错误的操作。连续证据缓存有界，编码丢帧和滞后随请求记录。短密集帧不等于上传完整视频，也不保证捕捉到了鼠标光标。

本轮没有训练检测器，没有语义过时判别模型，没有自动裁剪或引入结构化状态。S1求助可靠性、规则误报漏报、指导落实及费用均需实测和人工复核；远端结束时在途请求的费用可能缺失，不能记零。
