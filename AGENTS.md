# ActRethink：项目交接与工作约定

2026-12-05 R2周期核查：按用户要求删除问题kind分类，统一既有20秒/16图执行证据窗口，source仅为触发来源。R2Coordinator独立实现最近实际HTTP发送后20秒墙钟兜底；任意请求重置，忙时不并发/不堆积，可用后发起到期核查，通用EventCoordinator无此timer。event配置显式选择r2，后续变体可不选用。95项Linux CPU通过。新实验仍三个任务×seed0×3repeat、各180秒，保留当前用户prompt修改，旧批次不覆盖；状态见新run目录，证据results/r2_periodic20_20261205。

2026-12-03 本周R2设计总览见plan/stage-02-event-driven-r2-design.md，按模块说明当前真实实现、参数历史、输入权限和已知不足。网络/协调/输出/额外游戏prompt已分别提交1d75846、60689ed、42ac28f、622f6bc。最新9局已结束：8运行完成、1连续非法输出失败，S2调用16/接纳15/超时1，双视频9/9完整，阶段完成报告0，全部未评分，不能据此认定任务成功或阶段协作可靠。

2026-12-03 用户要求恢复旧批次风格：紧凑布局不再包含episodes层，直接类别/编号任务/seed/repeat（如compositional/000_任务/seed_0/repeat_000）。公共config和内部.runtime去重保留，旧结果不迁移。composite_event9配置三个自定义复合任务、仅event、seed0、每任务3repeat，共9局，其他已确认预算不变。90项Linux CPU回归通过，新批次状态以运行目录为准。

2026-12-03 紧凑输出单局验收：compact_review1启用compact_output，共享config只冻结一次；单局直写episodes/<task>/seed_N/repeat_N，内部锁/心跳/actor日志/作业状态置于.runtime，无inputs/cells/attempt_0/episode套层。S2请求图片仅存请求文件，事件日志保留引用和响应摘要，原始响应单独保存。89项Linux CPU通过；真实采木→木板→工作台seed0/repeat0、180秒流程完成，S2两次均接纳且进入601条执行记录，0请求错误/截断，原始及标注均3657帧完整验证。run=D:/ActRethink-runtime/runs/r2-compact-review1-20261203_171637，证据results/r2_compact_output_20261203/verification.json；仅流程验收，未评分，不代表任务成功。

## 用户约定：新增固定限制须先确认

未经用户明确要求，不得擅自新增固定限制，包括但不限于token预算、回复字数硬上限、超时、调用次数、重试次数、阈值和强制截断。若认为确有必要，应先说明拟限制的内容、原因及对行为、成本和实验结果的影响，询问用户并获得明确同意后再实施；不能把建议值或未获确认的默认值当作授权。本条不自动撤销已有配置，也不替代用户已明确授权的限制。

2026-12-03 回复审计与提示精简：旧27局已结束，72次S2完成含47次空正文length、4次截断正文、2次网络超时。新配置4096总输出token（含reasoning），请求与观测年龄60秒；拒绝length回复并明确显示预算耗尽。初始化只询问当前第一步。三项自定义任务text去掉实验身份与通信协议，身份留元数据；协作规则独立system片段Minecraft_coordination.txt，按用户格式另起一行报告阶段完成/求助。87项Linux CPU通过；原DoH上游当前超时，新增经验证的国内DoH主上游。三个任务文本＋合成灰图实网探测均返回完整简短正文，1.9至3.0秒；未进行真实游戏重测或启动新批次。证据results/r2_response_audit_20261203。

2026-12-03 DNS修复：WSL默认DNS及公共UDP DNS不稳定，S2通过R2_DNS_CONFIG启用应用内HTTPS DNS，保留解析TTL和原域名TLS/SNI校验，不固定模型IP。系统DNS改动已撤回，未安装被审批拒绝的systemd服务。20次独立解析＋3次文本＋3次12合成图请求通过，86项Linux CPU回归通过。新composite_event27配置仅event条件，三自定义任务×seed0/1/2×3repeat=27局，各180秒，重复路径独立；真实状态以新run目录为准。证据results/r2_network_20261203，不将连通性验证当作任务成功。

2026-12-03 阶段协作与证据更新：S1新增“阶段完成：阶段；证据；请求下一目标”，S2核实后推进plan，正常指导10至30字、failure时才补必要细节。S2输入为执行前截图＋随后实际逐tick输入，按真实动作块配对、不合并、不传原始六片提案或决策图；hold/idle单列，截断及缺失边界记录。三项自定义复合任务明确初始物资与定量要求，composite_matrix配置18局，未启动实机或恢复旧批次。81项Linux CPU回归通过，证据results/r2_execution_pairs_20261203；这不能证明S1阶段判断或求助能力已可靠。

2026-12-03 修正：MCU改为普通源码目录，嵌套Git元数据备份.tmp/mcu-upstream-git，来源与许可证边界见MCU/UPSTREAM.md，未自动commit。两项simple任务提示明确初始物资和定量目标，新增自定义采木→木板→工作台任务。按需/周期S2默认第一帧初始化，网络错误脱敏分类、失败去重释放且最多3次尝试；KV重建允许继续裁剪最旧thought直至可容纳，当前单轮仍超限则507。新矩阵去掉cells/attempt_0并采用flat episode，验收目录仍独立保留。旧结果不改，不自动重启旧冻结批次；真实网络故障恢复与GPU容量恢复仍待实机验证。

2026-11-30 按需R2首版：新增thought显式求助、保守纯视觉/键鼠规则、连续后台证据缓存和按问题密集帧取证；原FP8服务与动作协议不改。配置入口configs/r2/failure_v1，统一矩阵入口scripts/run_experiment.sh，六任务×2seed×三条件=36局，各180秒；先采泥/合成独立验收，再进入正式实验。独立guardian检查心跳和阶段期限，意外中断保留attempt并有界恢复，STOP不重启。74项Linux CPU回归通过，旧五局回放已检查长按误报保护；不代表失败检测能力或游戏收益通过。证据results/r2_failure_v1_20261130；GPU已有其他服务，实机状态需查看新运行目录。额外历史录像外发API验证被自动审批拒绝，未执行；不能通过新入口绕过旧数据上传限制。

2026-11-27 用户明确在线权限：S1/S2只读屏幕与按键/鼠标（含滚轮），
除任务和通信文本，不提供快捷栏、背包、坐标、血量等结构化状态。
通用事件白名单keys/mouse/wheel，执行层直接记录tick_inputs，不反推槽位。
50项CPU回归通过；新链路实机待验收。

2026-11-27 中文通信修正：S2业务字段中文化，建议中文短指导，不再限定输出字段，
仅拒绝空回复。历史动作使用通用keys/mouse，快捷栏只作状态，不再显示为按住One。
标注默认只显示最终content，原生reasoning_content仍留日志。27项CPU通过，新prompt未实机重跑。

2026-11-27 当前S2协议按用户确认改为三字段focus/strategy/expected_progress；
四tick视频使用通用键鼠符号，环境映射位于env/minecraft/input_format.py。
新采泥单局接纳2条中文指导，原始/标注1261帧验证通过，证据results/review1_20261127。

2026-11-26 职责解耦：R2段首用persistent_user_prefix_v1元数据原子reset＋complete；
服务端不再识别segment_guidance，仅处理通用持久文本前缀与缓存。health协商能力，
无元数据普通请求保持兼容。93项CPU及原FP8四请求HTTP/MTP验收通过；
证据results/context_contract_20261126，未因此验收完整游戏。

2026-11-26 段指导缓存：原FP8非流式默认增加当前段文本快照（system＋指导，首图之前），
同段thought/容量冷重建可复用，换指导仅复用system，不保留旧图或thought。
57项CPU及四请求真实HTTP/MTP验收通过；证据results/control_prefix_20261126。

2026-11-26 当前R2分段协议：指导仅在段首发送，改变指导时清理旧段与thought；
原FP8非流式服务默认跨段复用system快照，无启用开关或额外profile。
55项相关CPU回归与三段六请求真实HTTP＋MTP验收通过（S命中且旧段历史清空）。
证据results/prefix_default_20261126；完整游戏收益未因此验收，旧结果不改。

2026-11-25 R2首版：新增可选异步协调模块和 configs/r2，复用单GPU supervisor，
每5秒环境进展调用一次GPT，忙则跳过；目标、指导、thought分离。31项CPU回归通过，
真实GPT＋原FP8＋Minecraft尚待验收；模型与凭据需配置。操作见scripts/R2_RUNNING.md。

2026-11-25 清理：已移除 scripts 下旧 B0 启动器、调度/存储模块、操作指南及专属测试；
历史复现请从 Git 历史取回，下文旧 B0 命令仅供历史参考。保留 b0_simple30.json 供 R0 使用。
当前 R0 已完成 90 局采集，其中 15 局服务 KV 溢出恢复图像错配、5 局连续非法动作退出；
全部跳过评分，详见 results/r0_errors_audit_20261125/report.json。服务图像错配已修复，51 项 CPU 回归及真实 processor 验证通过；GPU 溢出恢复端到端待验收。

2026-11-25 R0批量入口：scripts/run_r0.sh → run_r0_suite.py，固定使用仓库内
qwen3.5-weihao-history_reasoning_1004/server.py 原FP8服务；禁止替换成外部
/home/dministrator/qwen3.5-open或BF16。单GPU --gpu 0串行，沿用b0_simple30.json，
默认3 seeds×1次=90局；realtime，游戏/控制墙钟均60秒，初始化/录像另计，跳过评分。
支持STOP、冻结输入、ledger恢复和每局重启自有actor。操作见scripts/R0_BATCH.md。
指定原服务已完成真实批量采集，但存在上述错误；勿引用此前
外部SM120分支的128ms结果作为当前原目录版本的性能。旧B0代码见Git历史。

2026-11-24目录整理：删除旧底层minecraft_smoke，保留adapter真实引擎验收；旧原生评分脚本
移至scripts/diagnostics/minecraft_fixed_task_smoke.py，MCU补丁测试移至tests/upstream/。
测试共用替身与数据统一在tests/minecraft_fixtures.py，不再从其他test模块导入。测试入口见tests/README.md。

2026-11-23 realtime工程：Minecraft新CLI运行默认--time-mode realtime，环境唯一线程20Hz逐tick推进，
当前四tick动作与下一次单请求推理重叠；动作耗尽释放按键，相机/滚轮归零，保留快捷栏。
同步对照显式--time-mode synchronous；旧无字段配置按synchronous，禁止跨模式resume。
新增ticks.jsonl与realtime报告；未完成HTTP时session_reusable=false，batch停止，suite重启actor后恢复剩余seed。
不改变旧thought更新策略，不接入stage4/GPT/WM。CPU模拟已验流水线；真实Minecraft/模型/录像及19tick/s待验收。
操作见scripts/B0_RUNNING.md。下方“只有同步协议”与Stage02的实现前状态为历史描述。

2026-11-23研究定位澄清：核心是让通用反应模型与强大大模型有效协调，实现任务性能与成本的权衡。
stage4＋GPT是当前实验载体；world model是候选辅助机制，收益待验证。此前已广泛搜集／筛选相关工作，
当前判断高度贴近该目标的工作较少；PPA等仅有部分机制相关，目标与执行器仍有明显差异，勿默认称为直接近邻。
后续研究与论文按此定位组织，展示性能—成本关系；近邻稀少需文献比较支撑，不等于已证明新颖性或无人研究。
最新定位与实验安排见plan/stage-02-realtime-baselines-and-diagnostics.md；下方旧研究顺序以该文最新澄清为准。

2026-11-12 22:35用户授权第00 collect_dirt seed0单局补测，tmux
b0-retest-000-s0-20261112_223552已启动，suite PID3562275。当前验证为waiting_for_gpu，
8卡均有外部genesis_particle_video进程各约3976MiB；未启动actor，不抢占/终止其他任务。
本地run=/mnt/cfm_nvme_20261105/actrethink-user/b0_retest_000_seed0_20261112_223552，
完成采集＋评分后归档至旧批次simple/000_collect_dirt/retests/seed_0_20261112_223552。
原run=/public1/zed/ar/b0/simple30_8gpu_20261110_235700；原seed0文件和原汇总未改。
旧任务/prompt/rubric哈希与当前一致，预算60/600/300＋video300，计划仅1局。
后台launch.py会写retest_verification.json核对录像帧数和rated，再有界归档；本次只验收排队，
不能宣称真实闭环通过。后续查本地status.json/supervisor.log，断开SSH不影响tmux。


2026-11-12带练修复第3步已实施：suite要求本地run-dir，可选archive-dir在服务/GPU释放后
独立有界复制，保留本地证据；归档继承锁，卡住时禁止重叠复制或续采集。NVMe独立目录
/mnt/cfm_nvme_20261105/actrethink-user已创建，未启动新GPU测试或修改旧结果。
兼容resume把无ledger单局补记interrupted，退出以重启actor后继续剩余seed；有missing_pairs
的collection重新排队并保留previous，恢复有上限，ledger原子替换。冻结destination不能
指向run外或NFS；无summary也保留规范batch路径。CPU非API129项：127通过2跳过。
旧八卡缺video_timeout且有原绝对路径，不能直接搬目录resume；补测需新run或显式迁移。
模型权重仍从NFS读取；单次run_b0入口不自动归档，需显式选本地输出。真实Minecraft/judge待验收。
操作见scripts/B0_UNATTENDED.md；下方旧“尚未修复”段落为历史状态。


2026-11-12带练修复第2步已实施：显式保存录像后写video_saved，再env.close；录像预算300秒与
cleanup30秒分开，--video-timeout已贯通launcher/batch/suite并扩大外层期限。
VerifiedRecordCallback写.mp4.partial、完整解码验帧后rename发布，编码2线程，失败清理不重试。
CPU合成1200帧/60秒验证通过；回归合计120通过2跳过。真实Minecraft仍待验收，NFS/断点恢复下一步。


2026-11-12带练修复第1步已实施：local judge合并模型EOS与tokenizer聊天EOS，显式传generate，
finish_reason使用相同集合。新增2项CPU停止符/生成路径回归及原7项MCU评分测试通过；
真实9B评分仍待验收。录像保存/watchdog与NFS恢复尚未修复，下一轮继续分步教学。


2026-11-12八卡结果审计：旧八卡队列已11-11 12:56 completed_with_errors退出(code1)。
00–07遇/public1 NFS故障（kernel02:51报不响应、10:55恢复），只尝试seed0且没有ledger，恢复逻辑直接终结任务。
录像在finished标记后才同步编码，30秒cleanup watchdog打断保存；008骷髅seed0执行60秒但仅986帧/49.3秒，
至少43/67配对视频确定少帧。评分继承EOS248044而漏掉聊天im_end248046，67次调用全2048token/length；rated0。
审计证据results/b0_suite_audit_20261112/summary.json及Stage01工程记录；本轮仅调查，未重跑/修改原结果或实现修复。


2026-11-12研究建议：已阅读用户新增stage-01-paper-reading-2.md并核对五篇原文/作者网页。
文献计划已合并压缩，现以用户澄清的“保持原任务、按证据修订执行策略”为定位：S1可自主执行较完整片段，
S2诊断路线、操作或知识问题，不每秒下发原子目标。TaskFrame每任务规划一次，约1秒是控制器历史窗口。
首版agent设计见该文第5节：原目标/focus/策略分离、异步S2快照、最多一个在途请求、版本和episode隔离；
先固定周期与同协议无S2对照。该设计尚未实现，不改旧runner的thought策略或后台实验。
P2P仅作控制能力分支，3A-VLA作训练抽象参考；DashVMC/1.3M DOOM不安排主线复现。
若选执行偏离/失败恢复，须精读DoReMi等直接近邻，不能把TaskFrame的局限直接当新颖性证明。


最新运行快照（2026-11-10 23:57）：用户授权八卡等待队列已在tmux
`b0-8gpu-20261110_235700`启动，run=/public1/zed/ar/b0/simple30_8gpu_20261110_235700。
30 simple×3 seed×1次=90局，GPU0–7独立等待/领取任务，端口18500–18515；全部采集后自动评分。
首次检查8卡均被其他任务占用，8worker均waiting_for_gpu，未启动模型；后续必须重新查状态。
运行CLI已移除--action-mapping并固定v2，旧legacy拒绝续采集；下文旧“无后台/显式传参”仅为历史记录。


最后更新：2026-11-12。此文件供新对话快速建立上下文。下面区分已验证结果与研究计划；运行服务、GPU 占用和工作区状态必须重新检查。

2026-11-10新增多GPU部署：`scripts/run_b0_suite.py --gpus 0 1 2 3`，每卡独立服务、
端口和会话，采集/评分分阶段动态领取任务，同任务seed串行。结果布局不变，worker
证据在`workers/gpu_N/`；支持dry-run、collect-only、STOP/恢复和GPU独占锁。
新批次已固定使用v2，不再提供动作映射CLI参数。真实GPU1/2各0.4秒、两任务并行采集验收通过，
各2轮有效动作/0回退，测试服务已释放；未实测多卡judge或完整预算吞吐。
详见Stage01工程记录与scripts/B0_UNATTENDED.md；旧Simple30仍保持原配置。
此前工作已提交`06b569a`，多GPU功能是其后的新增改动，勿混淆提交范围。

2026-11-10动作只读审计发现：共享parse_mouse的整数除6丢失鼠标/滚轮余量（wheel±1变0）；
adapter中点采样漏掉第2/5片独有短按；q→drop虽通过FakeSim，实际HumanSurvival动作空间没有drop，
底层序列化会忽略该字段。实际XML为LowLevelInputs=true，相机0.15尺度不能仅凭度数文档认定已校准。
完整证据与修正边界见Stage01工程记录。初版以opt-in接入动作映射v2，后已按用户要求固定为新运行默认；
相关任务失败须区分接口限制，旧测试通过不代表动作协议等价。当前新run固定v2，无需参数；旧legacy批次拒绝续采集，历史评分仍兼容。v2保留鼠标总量/滚轮、补丢失短按、拒绝引擎缺失键，记录实际tick；
resume拒绝跨版本，详见scripts/B0_RUNNING.md。真实静态局已验证微小输入：20次dx=1约+3°、
20次dy=-1约-3°，大幅转向也通过；未验收完整GUI、未开展正式预算v2模型B0，后续双GPU短验收见上段。

2026-11-09输出管理：新B0/suite仅顶层run带时间戳，任务下为seed_N/repeat_NNN，
无内部batch/episode时间戳。run_b0的--run-dir/--resume补未尝试组合，不覆盖已记录失败，
配置不一致拒绝恢复，旧布局仍可评审。annotation改H.264/yuv420p/faststart原子输出，
已有/public1/zed/ar/b0下4份旧标注已转码并保留原版，均完整解码及帧数验证。
三seed历史结果软链接入口：/public1/zed/ar/b0/collect_dirt_20261107_235818_review/。
具体命令见scripts/B0_RUNNING.md，背景见现有Stage01文档。

## 最新评测入口（2026-11-07）

BF16服务已新增精确前缀缓存：`KV_CACHE_MODE=prefix`为默认，`off`回退原每轮
完整prefill。策略/历史不变，复用连续段，边界重建；日志新增prefill/decode和
实际重算token数。见 [BF16_PERFORMANCE.md](model_serving/BF16_PERFORMANCE.md)。
CPU小型真实Qwen3.5多图一致性已验证；现进一步只处理新图，旧图仅存hash/grid，
前缀失配重建全图；phase状态在设备端更新。health的input_preparation应为
new_images_only_with_grid_metadata。32图CPU预处理样本753→36ms，不能当端到端倍数；
9B A100新旧配对加速幅度尚待实测。原GraphExecutor是FP8/MTP CUDA Graph，未直接移植。
正式比较新建批次、记录cache_mode，不能静默与旧off结果混用。

全量后台队列已实现，但首批在生成两段视频后于 2026-11-07 01:18 停止，
未完成182配置采集，也未进入评分。结果 `/public1/zed/ar/b0/full_20261107_005326`。
STOP文本提到外部H3训练，身份与归属未核实；不能据此宣称本项目在训练。
最新工程状态、评分配置及验证边界见
[Stage 01：B0评测与推理](plan/stage-01-b0-evaluation-and-inference.md)，
操作见 [B0_UNATTENDED.md](scripts/B0_UNATTENDED.md)。运行前重查宿主GPU和STOP。
另一份游戏权重仅作exploratory评审；20份缺失rubric支持生成，不能冒充官方标准。

用户已要求将默认 B0 评分改为 MCU 视频 evaluation。`scripts/run_b0.sh`
现在读取 MCU 原任务，运行 stage3 并保存原始视频，再使用上游 prompt、逐任务
rubric、25/70 帧采样和独立 VLM 的六维 0–10 分；不使用原生击杀计数提前判成功。
`--collect-only` 可先采集，之后用 `scripts/evaluate_b0.sh --run-dir ...` 评分，
通过 `MCU_JUDGE_BASE_URL`、`MCU_JUDGE_MODEL` 接入本地多图 VLM。
操作见 [B0_RUNNING.md](scripts/B0_RUNNING.md)。尚未完成真实评审模型验收，
不能把合成视频／模拟 API 回归写成真实 stage3 或评分可靠性结果。

下文固定僵尸原生评分和历史成功率口径只适用于旧实验；复现须显式传
`--evaluation-mode native`。旧模块保留用于复现，不是 B0 默认路径。新 MCU
报告为视频分数，不能套用旧 success/failure 分母或宣称二元成功率。
现有原始目标／thought 更新策略仍不修改。


### 2026-11-10：服务断连和提示词版本

旧Simple30盾牌seed0为3轮后API Connection refused（0.6游戏秒），不是盾牌动作解析失败；
actor正常关闭但信号来源未知。当前无后台B0，旧结果未修改/未重启。
suite新增一次整局基础设施断连重试，原文件和行归档failed_attempts，正常失败/超时/中断不重试；
collection记录infrastructure_retry_pairs。端口probe复用TIME_WAIT但拒绝真实监听。
新suite冻结minecraft_system_prompt.txt+SHA256；run_eval读取MINECRAFT_SYSTEM_PROMPT_FILE，
每局config记录来源和哈希。旧无快照suite不能直接续采集新prompt，请新建批次。
Minecraft提示已补通用交互，移除Q和禁止背包操作限制；完整GUI仍未实机验收，MCU原任务与评分不改。

## 1. 项目与当前阶段

ActRethink 研究**通用游戏 VLM 的异步快慢协作**。团队已有能观察画面、输出思考和通用键鼠动作的游戏模型，目前使用 stage3 权重。团队反馈其视角与操作能力较好；是否缺乏有效反思仍是待验证假设。

核心问题是在延迟和计算预算下：

- 何时值得调用额外反思？
- 应选择哪些历史画面和实际执行动作作为证据？
- 慢建议返回后是否仍适用，如何使其落实为有效策略变化？

长期记忆、开放式建造、世界模型不作为当前主线。Minecraft 用于固定出生点、装备、明确目标的单元任务，不要求从生存开局玩到通关。末影龙战斗仍是重要诊断候选；目前只验证了普通僵尸任务，尚未实现末影龙任务。

基础接入四步已完成基础验收：环境 reset/step、通用动作 adapter、stage3 HTTP 闭环与视频、固定任务评分与重复运行。**异步快慢系统、持续推进环境及论文级基线比较尚未实现。** 当前下一大阶段是机制阅读、任务/失败诊断与基线设计，不要自行认定已经选定创新算法。

## 2. 优先阅读的项目记录

1. [文献优先级、机制对照与基线计划](plan/stage-01-literature-priorities-and-baselines.md)：最新研究讨论，优先于早期路线中的待办。
2. [MCU_RUNNING.md](MCU_RUNNING.md)：安装、运行、实测范围、结果与复现命令的主要依据。
3. [第一阶段复盘](plan/stage-01-review-and-next-experiments.md)：目标更新问题与实验控制。其“正式预算待测”等旧描述需结合 MCU_RUNNING.md 最新实测理解。
4. [早期研究路线](plan/stage-00-research-roadmap.md)：研究背景；“等待新代码”等状态已过期，不要据此重新开始安装或接入。

用户通常用中文交流，希望解释简洁、清楚，也希望通过读代码提高工程能力。区分模型能力、接口验收、同步实验与真实异步结果；不要将单局成功写成稳定成功率。

## 3. 文献取舍与基线共识

论文保存在 [references/](references/)。优先级：

1. **System Switch**：事件/不确定性触发、建议与覆盖、计划持续执行、离线与闭环收益的差异。
2. **Real-Time Reasoning Gym / AgileThinker**：与 System Switch 同属核心优先级；研究持续推进时间协议、并行线程、中间推理共享和预算分配。
3. **ReDAct**：动作不确定性与预算校准，作为调用机制参考。
4. **DSADF**：能力感知分工的补充参考，当前不复现其训练。**Dualformer退出主动阅读、实现和B3计划**，仅作单模型可控推理背景；它的随机推理轨迹训练不是当前双模型协调问题。

DPT-Agent 不纳入主线。DoReMi 仅对约束/detect 有有限参考；REFLECT 的分层失败复盘是否有用，待基线失败分析后决定。不要重新建议优先搭建完整记忆或复盘 pipeline。

机制阅读应统一比较：模型能力、观测权限、历史内容、触发、通信、控制权、建议时效、时间与预算、消融、迁移成本。记录论文/代码证据与适配差异，不把概念相关等同于直接方法基线。

拟定基线（尚未完整开展）：

| 组别 | 配置 |
| --- | --- |
| B0 | stage3 独立运行，保留原生 Adaptive Thinking |
| B1 | stage3 执行，另一 stage3 实例后台反思 |
| B2 | stage3＋外部慢模型，固定周期、固定历史窗口、统一建议接口 |
| B3 | 相同模型组合下，满足适用条件并保留核心机制的既有方法适配；标清与inspired控制的区别 |
| Ours | 相同条件下测试我们的候选机制，具体算法未定 |

先 B0 全量初筛与文献机制对照并行，确认可修正失败后做 B2，随后补 B1；根据主问题选择 B3，不必复现所有论文。只胜过 B0 能说明协作有用，不能单独证明协调创新。比较统一 harness、目标更新、模型后端、任务和预算；同时记录实际计算与延迟，不以相同调用次数冒充相同成本。

架构讨论的当前建议：先建最小共用运行框架，选择性适配既有协调机制，不以整套迁移作者仓库为前提；这不是已经选定方法或获准实现新架构。System Switch在线慢侧本就是VLM，主要迁移障碍是结构化状态、宏动作和置信度接口；AgileThinker需可读推理流与相同时间协议；ReDAct的核心是动作UQ＋大模型动作替代，改成后台文字建议只能标为inspired。详见文献计划第8–9节。机制对照固定非研究因素，但不能强行抹去已有方法的通信/控制权机制来制造公平。当前实际覆盖批次为simple30×3seed，不是全量MCU。

## 4. 代码地图与实际流程

主要流程：`run_batch.py → run_eval.py → 现有 HTTP client/parse_output → MinecraftEnvAdapter → MineStudio`。

| 路径 | 职责 |
| --- | --- |
| `evaluation-main/env/minecraft/minecraft_env.py` | MinecraftEnvAdapter：任务初始化、RGB 观察、六段通用动作校验/执行、清理 |
| `evaluation-main/eval/minecraft/run_eval.py` | 单局同步截图→推理→解析→执行；截图、原始回复、thought、实际动作、耗时与错误日志 |
| `evaluation-main/eval/minecraft/task_evaluation.py` | 初始条件审计、原生计数增量评分、失败与超时 |
| `evaluation-main/eval/minecraft/run_batch.py` | seed/repeat 的独立 worker、进程组 watchdog、清理和批次汇总 |
| `evaluation-main/eval/system_prompts/Minecraft.txt` | 当前 Minecraft 操作/输出提示词 |
| `evaluation-main/eval/visualize_evaluation_jsonl.py` | 将 execution.jsonl 导出为带输入、思考与动作的标注视频 |
| `model_serving/bf16_server.py` | A100 可运行的同权重 BF16 兼容服务 |
| `qwen3.5-weihao-history_reasoning_1004/` | 用户提供的原优化服务与推理代码；理解原生思考、历史及输出协议的参考 |
| `evaluation-main/eval/general_game/` | 原 general game client/runtime 流程，接入时复用了其 HTTP client 与解析器 |
| `tasks/minecraft/` | 平台观察、战斗原型、固定僵尸任务 |
| `scripts/diagnostics/minecraft_fixed_task_smoke.py` | **静态脚本动作**验证初始化和评分；不调用 stage3，也不生成模拟器视频 |
| `tests/` | adapter、任务解析、闭环、评分、批次、BF16 服务和视频导出测试 |

每局开始重置服务端；每轮客户端发送当前 system 和截图，历史由服务端管理。不要因请求包含 system 就假设没有历史，也不要将完整 HTTP prompt 与 KV cache 混为一谈。

动作约定：解析后六段 `(mouse, keys)`，每段 1/30 秒，总计 200 ms；adapter 每轮推进四个 20 Hz tick。legacy按键按tick中点采样，短按可能丢失；鼠标重叠积分只保持已取整解析总量。v2用Minecraft专用浮点解析、整轮鼠标总量除4、滚轮只执行一次，并为未被中点覆盖的按住区间补一个tick。模型图片为 RGB，经明确转换编码成 1280×720 JPEG。adapter键表不等于真实引擎能力（尤其Q/drop），未验证完整背包 GUI 操作。

## 5. 环境、模型与启动

从仓库根目录执行命令。本机路径：

- stage3：`/public1/zed/Qwen3.5-9B-General-Game-Stage3`。
- Minecraft：`/home/user/miniconda3/envs/mcu`，官方 **MineStudio 1.1.6**。
- BF16 服务 Python：`qwen3.5-weihao-history_reasoning_1004/.venv/bin/python`。
- `MCU/` 是忽略的上游 checkout，固定版本及补丁见 README、`patches/mcu-run-task.patch`。

MCU 内置 `minestudio` 副本不完整，运行使用安装包；不要把 MCU 根目录放入 PYTHONPATH，也无需额外 clone 一个 MineStudio。`scripts/mcu_python.sh` 会清理 PYTHONPATH，配置 Java、Xvfb 与 CPU 软件渲染；环境和 client 均可在 Linux 服务器运行，无需 Windows 桌面。

原优化服务的 FP8 路径在本机 A100 不可用，用户已授权使用**同一 stage3 权重的 BF16 兼容后端**。它使用 Transformers/SDPA；新版支持连续段精确前缀状态复用，旧版每轮完整prefill可用KV_CACHE_MODE=off复现。它不具有原服务的FP8、MTP/CUDA graph性能，其延迟不能当作原优化服务延迟。配置保存到health/config，不在主要对照中随意混用后端。

先检查 GPU 和已有服务，优先 GPU0，忙则按顺序选择。不得终止其他用户/实验进程。使用专用端口和服务：每局会 `/reset`，当前不能多实验共享一个会话。结束时关闭自己启动的服务。上次完整实测服务已关闭，但新对话仍应检查当前状态。

```bash
# 终端一：确认 GPU/端口可用后启动
CUDA_VISIBLE_DEVICES=0 PORT=8002 bash scripts/serve_stage3_bf16.sh

# 终端二：一局正式预算的真实模型流程
NO_PROXY=127.0.0.1,localhost \
MODEL_API_URL=http://127.0.0.1:8002/v1/chat/completions MODEL_TIMEOUT=600 \
bash scripts/mcu_python.sh evaluation-main/eval/minecraft/run_batch.py \
  --task-config tasks/minecraft/combat_zombie_fixed.yaml \
  --seeds 0 --repeats 1 --max-steps 0 --reasoning --evaluation-mode native
```

服务默认强制思考间隔 135、思考历史 15、最大图片数 135，使用 reasoning_reprefill 语义。**开启 reasoning 不代表每轮都有 thought**。每轮强制思考是另一实验条件，不要无说明地切换。`--max-steps 0` 表示运行至任务结束/预算耗尽。

## 6. 已验证结果与证据

四步实现的主要提交：`3d251b8` adapter；`50d74b8` stage3/BF16/视频；`957ebd0` 固定任务与评测流程。当前 git 状态以现场检查为准；上一轮新增文献计划和部分 PDF 尚未提交，不要丢弃或自动提交它们。

最新真实 stage3 单局结果入口：

- `results/minecraft_stage3_full/20261106_full_stage3/RUN.md`
- 同目录 `verification.json`；其 `episode` 给出单局相对路径。
- 单局中 `execution.jsonl`、`frames/`、`final.png`、`video/episode_1.mp4`、`annotated/execution-h264.mp4`。

结果：固定僵尸任务初始化通过；**26 轮有效动作、0 回退、原生僵尸击杀增量 1，成功**。游戏推进 104 tick / 5.2 秒，回合墙钟约 122.89 秒；默认预算 60 秒游戏 / 600 秒墙钟，成功后提前结束。Adaptive Thinking 开启，但本局 **0 条 thought**，未到 135 轮强制间隔。三份 MP4 已逐帧解码验证。该结果是一局接入实测，不能写成稳定成功率或实时控制成功。

更早的三次静态脚本击杀位于 `results/minecraft_fixed_task_smoke/20261106_120801_788283/`，仅证明任务评分；两轮/一轮的 stage3 短预算回归仅验证初始化、超时与清理。不要把它们算作模型能力实验，也不要声称静态 smoke 已导出视频。

过去验收合计通过 50 项测试（mcu 环境非 API 47 项、服务环境 API 3 项）；这是历史结果，修改后应按影响范围重新验证。示例：

```bash
~/miniconda3/envs/mcu/bin/python -m unittest discover -s tests -p 'test_fixed_task.py'
~/miniconda3/envs/mcu/bin/python -m unittest discover -s tests -p 'test_scored_episode.py'
~/miniconda3/envs/mcu/bin/python -m unittest discover -s tests -p 'test_minecraft_batch.py'
qwen3.5-weihao-history_reasoning_1004/.venv/bin/python tests/test_bf16_api.py
```

## 7. 已知限制与必须保留的语义

- **同步时间协议**：目前环境只在 step 时推进，推理等待期间不会自然流逝游戏时间。视频阅读时长、含初始化的录像时长、正式游戏时间和墙钟时间不同，必须分开报告。
- **thought 更新目标问题**：原 general game 在非空 thought 后执行 `instruction = thought`，Minecraft 保留了此行为。固定操作模板没有整段消失，但原始目标可能不再可见；system 变化会触发服务历史重置。历史包含视觉/动作对话信息。
- 用户要求先记录问题，**不要擅自修改该策略**。候选改进是固定操作规则与原始目标，区分子目标和战术反思；“仅完成后更新”不应禁止未完成时调整战术。它尚未实现/验证，主要对照需统一策略或单独消融。
- **评分权限**：原生 kill_entity、health、位置/装备和初始化 marker 仅用于评测，不能偷偷输入模型。固定僵尸任务还审计唯一目标的初始位置/生命；初始化冻结 AI，正式开始恢复。MineStudio mobs 查询不能直接当作僵尸列表，当前使用私有 marker 审计。
- **失败处理**：解析/不支持动作记录原始输出并回退空动作，连续三轮停止；HTTP/环境错误记录后退出。模型生成动作与实际执行动作必须分开记录。
- **结果语义**：运行 status 和 task_outcome 分开；成功率分母为 success/failure/timeout，同时报告被排除的初始化/基础设施错误。墙钟超时后远端请求可能仍在计算，不应盲目复用会话继续跑。
- **任务范围**：adapter 不是 MCU 完整评测框架，不保证任意 YAML/Hydra 配置直接可运行。任务需要初始审计、成败依据、游戏/墙钟预算和重复检查。

## 8. 下一阶段建议与边界

依据最新研究文档推进：B0 全量初筛与核心论文机制对照并行 → 代表性可评分任务重复诊断与 B0 失败分布 → 慢帮助闭环诊断 → B2/B1 与持续推进 → 选择主要协调切口并比较 B3/Ours。不要提前宣称慢模型有帮助、建议时效是唯一瓶颈或已形成论文贡献。

本轮为文献分析与文档整合，不因此自动启动训练、恢复停止批次、修改目标策略、实现新架构或提交 git。后续以新请求确定具体行动，已有代码与结果应保留，避免重复搭建完成的基础环境。

## 9. plan 文档维护约定

新计划按研究阶段命名为 `stage-XX-<稳定主题>.md`，日期放正文；同阶段同主题持续更新，implementation、review、update 合并维护，不为每次修改另开文件。阶段沿用早期路线的 00–06；当前为 Stage 01（B0 与失败诊断），与模型 checkpoint stage3 无关。

所有 plan 文档统一采用 stage 前缀；文献计划作为文献与基线共识入口，早期两份记录保留作历史依据。近期三份工程计划已合入 [stage-01-b0-evaluation-and-inference.md](plan/stage-01-b0-evaluation-and-inference.md)。操作细节保留在代码附近的运行指南，plan 引用即可。文档始终区分论文陈述、源码核对、我们的假设，以及已实现、已验证和尚待验收。
