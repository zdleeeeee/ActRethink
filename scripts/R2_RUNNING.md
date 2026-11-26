# R2 固定周期在线指导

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
