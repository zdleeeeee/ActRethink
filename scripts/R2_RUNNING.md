# R2 固定周期在线指导

2026-11-30：新增按需协调及三条件配对入口，见 [failure_v1 操作说明](../configs/r2/failure_v1/README.md)。下文为旧周期 R2 的运行和协议记录；旧配置保持兼容。新实验的游戏／控制墙钟均为180秒，独立验收通过后运行36局，含外层心跳守护与有界恢复。

R2 复用单 GPU supervisor 和原目录 FP8 服务，无 world model。`run_r0.sh` 是共享入口；通过配置选择 R0/R2，不按任务新增脚本。游戏与控制墙钟均为 60 秒，初始化和录像另计，跳过评分。

## 配置与运行

1. 在 `model_env` 指定的环境变量（默认 `R2_MODEL`）中设置实际模型名。服务须支持多图 Chat Completions、JSON object 输出及 `max_completion_tokens`；不自动降级模型或协议。
2. 在运行环境设置 `R2_BASE_URL`（可为根地址或含 `/v1` 的地址；根地址自动补 `/v1`）、`R2_API_KEY` 和 `R2_MODEL`。密钥不写入 JSON 或日志；也可配置在已忽略的 `.env.r0.local`。机器的 GPU、模型路径、Python 环境仍用现有 R0 配置。
3. 先检查计划，再用新的输出目录启动：

```bash
bash scripts/run_r0.sh --config configs/r2/simple30.json \
  --run-dir /mnt/d/ActRethink-runtime/runs/r2-simple30-NEW --gpu 0 --dry-run

bash scripts/run_r0.sh --config configs/r2/simple30.json \
  --run-dir /mnt/d/ActRethink-runtime/runs/r2-simple30-NEW --gpu 0
```

续跑原命令追加 `--resume`；STOP、资源锁及每局 actor 重启沿用 R0。R0 与 R2 不可跨配置恢复。单局调试也可直接给 `run_eval.py` 传 `--coordination-config configs/r2/coordination.json --time-mode realtime`。

## 调度与通信

- 首次 S2 请求在 100 tick（5 秒环境进展）发出，以后每 5 秒检查；最多一个在途请求，忙则跳过，不排队、不补发。每局最多 12 次，无自动 HTTP 重试。
- 最近 10 秒每秒缓存一张截图，均匀选择最多 8 张；同时提供这段时间内实际已执行的逐 tick 输入、当前 thought、目标与策略。不提供评测遥测或未来动作。
- 等待 GPT 时环境继续 20Hz 推进。编码和网络均在后台；主线程只接收结果、维护策略和日志。
- 返回 JSON 的四个字段为 `focus / strategy / expected_progress / applicability`。非法回复和网络错误保留当前策略，等待下个周期。最终目标、S2 策略、S1 thought 分别保留。
- 不打断已执行中的四 tick 动作或在途 S1 请求。新策略用于下一次 S1 请求，版本随请求和实际动作记录。R2 不做预测或额外的过时过滤；观测年龄和适用条件供事后分析。
- 结束后不等待 S2、也不应用晚到指导；每局独立实例与队列，晚到结果不会进入下一局。远端 HTTP 可能继续计算，不能宣称取消或免计费。

## 证据与边界

批次冻结 R2 配置、完整提示词、源码哈希；每局有 `coordination.config.json`、`coordination.jsonl`、`s2_requests/*.request.json`。请求包含图像数据，日志不可当作不含画面的摘要公开。完整响应保存原始 usage（包括服务提供的推理 token 明细）；report 汇总已收到的 token 用量，实际费用未知记 null。结束时仍在途的请求用量可能缺失，须结合提供商账单，不能按零费用计算。

`s2_applied` 表示策略被控制器接纳，`s2_used_by_s1` 表示已放入 S1 请求，均不代表模型理解或任务完成。对照实验使用相同知识与协议；旧 R0 保留 thought 替换 instruction 的历史语义，新 R2 的目标保持也是实验差异，不能把差异全部归因于 GPT 在线指导。需要时补相同目标保持协议的无 S2 对照。

目前验证为 CPU 替身协作闭环及调度回归；尚未验收真实 GPT＋FP8＋Minecraft，不代表能力提升或性能达标。

2026-11-26 API实测：当前网关的 deepseek-flash 能正确识别双图颜色、形状、位置；此前 Pro 测试不代表 Flash。模型通过 R2_MODEL 配置。双图小请求耗时25.6秒，正式多图／长历史请求的延迟和完整游戏协作仍待验收，不把HTTP成功作为视觉验收依据。临时诊断入口及smoke配置已清理，识别证据保留于results/r2_smoke_20261126/flash_vision_probe.json。


## 当前默认：分段指导 segmented_control_v3

按用户修订，指导只在本段第一条user消息发送一次，后续只有截图。新指导内容不同才在下次S1推理前/reset，丢弃旧图像、回复与thought；模型输入不再包含guidance_version或逐轮重复的s1_thought。指导相同不会因内部关联编号递增而重置。编号仅在日志中用于关联。

服务端在容量／思考边界冷重建时补回当前段指导一次，热请求不重复；会话/reset清除旧锚点。切段目前连同S一起重新prefill，不是跨段保留S缓存。v1仍保留；旧v2实现与专属诊断器已删除，历史对照结果和driver快照保留于results/prefix_ab_20261126。修改协议需新run，不在已有批次resume。真实GPU/S2验收待执行。


## 默认跨段复用 system 状态（2026-11-26）

当前非流式推理路径默认使用单条system快照，无启用开关或额外profile。沿用 `configs/r2/smoke3.json` 或 `simple30.json`，修改代码后必须新建run。

仅缓存system，不包含指导和截图。按实际system token前缀与executor身份匹配；前缀不同时替换快照。第一次将system与后续消息分开prefill，保存KV、GDN卷积／递归状态、MTP KV、MTP图输入缓冲区及游标。切段/reset清除旧段历史，下次冷prefill恢复匹配的system快照，再计算新指导与截图；进程重启后需重新建立快照。

恢复采用原位复制，保持CUDA Graph缓冲区地址稳定；缓存仅一条，额外GPU显存尚未单独量化。建立新快照前清零MTP图输入，避免继承上一会话内容。请求日志的system_prefix_cache记录命中和saved_tokens；recomputed_prefill_tokens表示实际重算长度，n_prefill_tok仍为逻辑输入长度。

GPU固定轨迹对照、两组数值恢复及CPU回归证据见results/prefix_segments_20261126。该结果不代表端到端游戏收益或任意输入都已验收。旧启用开关与专用profile已删除，历史结果不重写。


## 段指导文本前缀缓存（2026-11-26）

在原 system 单条快照之外，当前再保存一条“system＋当前段首指导文本＋消息头”的快照。仅当首个 user 内容以当前指导锚点开头、紧接图像时启用，边界取第一枚 vision_start 之前，不缓存任何图像、assistant 回复或 thought。

同段 thought／容量触发冷重建时，匹配的完整文本前缀可恢复，省去 system 和指导的重复 prefill；保留的思考轮和图像仍重算。指导改变后完整文本键不匹配，只复用 system，计算新指导并替换段快照。缓存按真实 token 前缀与 executor 身份匹配，恢复沿用 KV/GDN/MTP 原位复制；不改变旧段清理、历史裁剪和动作策略。非流式默认路径生效，无新增配置开关。

日志沿用 system_prefix_cache 字段，saved_tokens 表示总复用长度；control_hit 表示段文本快照命中，saved_control_tokens 表示额外省下的段首文本长度（包括 user 消息头）。recomputed_prefill_tokens 继续记录实际重算长度。热请求直接沿用状态，不依赖快照命中。

57项相关CPU测试及真实原FP8四请求HTTP/MTP验收通过，证据 results/control_prefix_20261126。测试中 system 为34 token，同指导完整前缀为75/76 token；换指导仅复用34，同指导重建额外省41/42。此为短诊断输入，不能当作正式Minecraft prompt长度、端到端加速或与旧未拆分计算数值完全一致的证明。新增快照的显存与复制成本未单独测量。旧批次结果不改，后续运行使用新目录。


## 通用上下文协议与职责边界（2026-11-26）

当前客户端／原FP8服务使用 `persistent_user_prefix_v1`。`/health.context_protocol` 声明能力。该协议替代服务端识别 `segment_guidance` 的旧实现；非流式段首请求在原 Chat Completions body 中增加：

```json
{"context": {"reset": true, "persistent_user_prefix": "与当前user首个text块完全一致的稳定文本"}}
```

协调层（SegmentContext）决定指导内容是否变化、是否开始新段；realtime负责组装消息和传输声明；model_client负责能力检查和HTTP序列化；context_protocol负责通用声明校验；服务端负责会话状态、冷重建时恢复声明文本、token边界验证及KV/GDN/MTP快照。服务端不解析指导JSON，也不认识任务、指导版本或S2。稳定前缀可用于其他应用。

声明必须同时提供reset=true与非空文本，并与当前user首个text块一致；非法声明在重置会话前返回400，流式请求暂不支持声明。合法请求在同一次服务端处理内清理旧会话、登记新前缀、重建历史并推理，段首不再分两次HTTP调用reset和complete。首段同样显式声明；段内普通请求省略context，原R0／普通API调用保持原样。未声明时服务端不再从消息内容猜测持久前缀。旧客户端需要更新，新的R2客户端对未声明能力的旧服务明确报错。

会话完整reset清理声明；原生thought／容量缓存重建保留声明并按需补回文本。缓存仍以真实token前缀匹配，不信任客户端段编号，不缓存截图或思考历史。指导改变清旧段、同段复用前缀的行为保持不变，模型prompt内容未因此修改。为恢复一致性，批次还冻结model_client源码哈希，旧run不可混入本次协议改动。

93项相关CPU回归以及真实原FP8四请求HTTP/MTP验收通过；任意文本前缀可命中、换前缀只复用system，错误声明返回400。证据results/context_contract_20261126。未调用S2或启动Minecraft，不据此宣称游戏收益或端到端提速。


## 带侧栏的逐tick标注视频（2026-11-27）

新批次配置 `annotate_video: true` 会在每局采集完成并释放自有actor后，额外生成 `annotated/review.mp4`（1920×1080，H.264/yuv420p），原始 `video/episode_1.mp4` 保留。设置false可只采集原视频。标注错误记入ledger.annotation_error，不改原始采集报告；编码和解码验证不计入游戏／控制60秒预算。

左侧显示S2最新已返回的指导（若API提供可见reasoning_content也显示）与S1最新thought；新段清thought。长文本分页轮换。右上等比放大游戏画面；右下并列展示原始六组按键及总鼠标量、实际四个执行tick，并高亮当前tick。初始化、等待推理、hold延续单列；额外hold不伪装成原四tick。不存在的第四tick显示未执行。

采用原录像完整帧序列，末N帧映射ticks.jsonl中的N个控制tick，前面的帧显示初始化。以tick日志monotonic选择当时已返回的S2/S1文本，不提前展示未来指导。四个实际动作是整块离线回看，并非模型当时预知的结果。视频按20fps游戏tick顺序播放，不强行冒充精确墙钟视频；初始化帧不具有逐帧墙钟证据。导出检查报告／tick／录像帧数一致，编码后逐帧解码验证，拒绝覆盖已有视频。

可离线为已有局额外生成，无需模型、GPU或API：

```bash
bash scripts/mcu_python.sh evaluation-main/eval/minecraft/review_video.py \
  --episode /path/to/seed_1/repeat_000
```

可用 `--output /new/path/review.mp4` 指定新文件，`--font /path/to/CJK-font.ttc` 指定字体。本机WSL可自动发现Windows微软雅黑。原决策截图分页导出器仍保留，与此次逐tick回放不同。

已用真实采泥旧录像生成样例 `D:/ActRethink-runtime/runs/r2-smoke3-20261126_181534/simple/000_collect_dirt/seed_1/repeat_000/annotated/review-layout-v2.mp4`，1262帧全部解码通过；23项视频／调度相关回归通过。旧录像和报告未修改。


2026-11-27 更新：按用户确认，当前S2返回协议为三个非空字符串字段 `focus / strategy / expected_progress`，不再要求applicability。提示词字段清单与校验器保持一致，并增加契约测试。历史四字段结果不改。

四tick标注现在仅使用通用按键符号（LB/RB/MB、WASD、Space、Shift、Ctrl、One–Nine）与dx/dy。Minecraft到该表示的转换位于env/minecraft/input_format.py，渲染器只处理通用keys/mouse，便于后续适配其他环境。鼠标位移由实际camera与本局degrees_per_pixel反算；快捷栏选择显示One–Nine，不反推不存在于实际日志中的滚轮事件。

新的单局采泥验证：`D:/ActRethink-runtime/runs/r2-review1-20261127_003831`，60秒控制、接纳2条中文指导并进入实际动作请求，S2传输错误0，1261帧原始／标注录像均完整。视频 `simple/000_collect_dirt/seed_1/repeat_000/annotated/review.mp4`，预览与证据results/review1_20261127。此前缺字段的一局和中止的一局均保留；未将其当作有效协作结果。API原生可见推理可能仍为英文，最终指导正文为中文。


## 中文指导与输入状态修正（2026-11-27）

当前S2提示正文及业务字段使用中文：最终目标、执行模型当前思考、当前指导、观察截止刻、截图游戏秒数、已执行输入等。HTTP协议字段保留接口规范的英文。最终目标仍保留任务原文，不自动翻译或改变MCU任务定义。动作使用通用按键符号与鼠标位移；快捷栏选择单列“快捷栏状态”，不是按键。

建议输出“执行重点／操作策略／预期进展”，尽量150字以内，但代码不再检查固定字段名或字段数量。非空JSON对象按原字段接纳，非空纯文本也可接纳；空回复／网络错误仍拒绝。JSON object请求模式保留，纯文本兼容用于不完全遵循该模式的服务。长英文reasoning_content是提供商返回的原生推理，不是最终指导；其原文仍留日志，不注入S1，标注视频默认只显示最终content。本修改不等于关闭服务商推理、保证其语言或减少费用。

四tick中的One此前由每tick重复的hotbar.1字段反推，是显示错误。该字段仅表明adapter维持选中槽位，现从keys中移除；原始六片若输出One仍原样展示，不把选择状态伪装成物理按键。底层动作执行与原日志不改。

27项相关CPU回归通过（协调8、视频3、分段3、realtime13）。同一旧采泥轨迹的纯指导重渲染为 annotated/review-guidance-only.mp4，1261帧完整验证。此视频不代表本次新prompt的实测输出，未额外启动游戏或付费API。


## 在线信息权限：仅屏幕和输入事件（2026-11-27）

按用户明确约束，除任务文本、模型自身回复与协作消息外，S1/S2在线证据只有屏幕和实际执行的按键、鼠标位移、滚轮。不得提供选中槽位、背包、血量、坐标或其他结构化游戏状态。此前新增的快捷栏状态已移除，不再作为S2输入或专门的通用记录字段。

通用输入契约在eval/input_events.py，只接受keys/mouse/wheel，额外字段直接拒绝。适配器在六片映射为四tick的执行边界记录源输入，成功step后发布tick_inputs；不从hotbar等引擎输出反推数字键。数字键和滚轮只有源命令存在才记录。空档延续仅保留持续按键，鼠标/滚轮/数字键不重放。realtime将这些输入写入ticks.jsonl.input并传给S2；S2不再接触原始引擎动作字典。

适配器为实现滚轮操作而维护的内部变量仍属执行实现细节，不提供模型。原始引擎命令及私有评测证据仅用于离线审计；它们不进入在线输入。新标注优先使用源输入tick_inputs；旧日志只做有限显示兼容，不能反推出遗失的数字键/滚轮事件。

50项相关CPU回归通过：输入记录1、adapter10、协调9、realtime13、视频3、suite14；包含结构化状态字段拒绝、维持槽位不产生数字键、真实数字键和滚轮记录。未启动付费API或真实游戏，新执行输入记录链路仍需后续实机验收。

2026-11-27 simple30后台批次：按当前配置30任务×seed1，共30局；原FP8、60秒realtime、跳过评分、额外标注视频，idle_hold_ticks缺省0。运行目录 `/mnt/d/ActRethink-runtime/runs/r2-simple30-20261127_011134`，启动元数据results/r2_simple30_20261127/launch.json。首启动批次010742发现S2 HTTP400后停止保留证据；对同一请求移除强制response_format后API成功，现协调器不再强制JSON输出模式，仍接受非空JSON对象或纯文本，9项协调回归通过。此次没有处理延续动作职责重构。

2026-11-27 simple30恢复：016_explore_chest初始化握手失败（0步），随后归档rename PermissionError导致整批退出，ledger仅16局。现对目录归档增加cleanup_timeout范围内的PermissionError重试，永久受阻的setup归档保留失败并继续下一任务。17项调度回归通过。冻结manifest与全部输入一致，ledger/status已备份recovery_20261127_103325，原失败局归档.setup_failed.*；同目录从剩余14局后台恢复，PID568，日志supervisor_resume_20261127_103325.log。证据results/r2_simple30_recovery_20261127/report.json。不能把这次初始化故障当作模型任务失败。
