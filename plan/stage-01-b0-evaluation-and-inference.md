# Stage 01：B0 的 MCU 评测接入、后台运行与推理优化

## 2026-11-12 22:35：第00任务seed0补测已排队

用户要求补测collect_dirt seed0并保存在对应位置。仅1任务×1seed×1次，正式60游戏秒/
600墙钟秒/300初始化秒，另video300；任务、system prompt、rubric哈希与旧八卡批次一致。
使用修复后的服务/录像/本地落盘，不改旧目标策略或动作v2，不覆盖旧seed0及原汇总。

本地：`/mnt/cfm_nvme_20261105/actrethink-user/b0_retest_000_seed0_20261112_223552`。
归档：`/public1/zed/ar/b0/simple30_8gpu_20261110_235700/simple/000_collect_dirt/retests/seed_0_20261112_223552`。
独立tmux：`b0-retest-000-s0-20261112_223552`；suite PID3562275。启动验证planned_episodes=1，
当前waiting_for_gpu：8卡均有外部genesis_particle_video进程各约4GB，不与之抢卡。
空闲后自动采集、关闭actor、启动judge评分、释放服务；launch.py再核对report、video_saved、
记录帧数=解码帧数且至少1200、恰好1条rated，写retest_verification后有界归档。
当前仅验证后台排队成功，尚无新的模型/录像/评分结果；失败证据也会保留并归档。
旧批次根汇总继续代表旧运行，不把这次补测静默合并为旧结果。


## 2026-11-12：带练修复第3步——本地运行、独立归档与中断补记

根因已由旧八卡审计确认：NFS不响应时，输出、状态标记扫描、STOP与服务日志都可能阻塞，
所以仅增加wall timeout无效。本步让suite把整个run放在本地，归档从运行关键路径分离。

- [x] suite真实执行前按Linux mountinfo检查本地文件系统，拒绝NFS/tmpfs；冻结任务destination必须在原run内，防止复制manifest后仍写旧NFS路径。服务目录与任务目录也检查解析后的挂载类型。
- [x] `--archive-dir / --archive-timeout`：服务/GPU释放后启动独立复制进程，rsync临时文件＋延迟发布；超时有界返回，保留本地数据。复制进程继承本地锁，NFS内核阻塞时不叠加复制；不合并无关归档，不删除源文件。
- [x] batch在兼容配置的resume中，把无ledger的已有局补记为interrupted，不覆盖、不推断成功；本次调用先中止，suite重启actor后继续缺失seed。ledger改临时文件＋rename，减少半行记录。
- [x] 旧终态有missing_pairs时保留previous记录重新排队；无report但有partial目录时允许有限次补记恢复，无进展重试有上限。

读代码顺序：`b0_storage.require_local_directory`→`archive_run/copy_worker`→
`run_batch.main`中episode_root已存在的分支→`Suite.collect`→`ParallelRunner.run`的pending筛选。
教学重点：单局文件是证据，ledger是已提交的尝试记录；两者必须一致，但中断后不能凭缺失记录
覆盖证据或宣称完成。归档成功与实验完成也是两个独立状态。

当前已创建用户独立NVMe目录`/mnt/cfm_nvme_20261105/actrethink-user`，系统盘仅约2.3GB空闲；
未启动新GPU批次、未改变旧8GPU结果。模型权重仍位于NFS，本步不承诺消除加载阶段的远程读阻塞。
单次run_b0仍需显式选择本地目录；本步自动归档/运行目录检查在suite入口。
旧8GPU的batch缺video_timeout且manifest含原绝对路径，拒绝直接迁移resume；补测用新批次或另做
显式迁移，不能静默改配置。网络归档保留绝对本地路径与run身份，本地run仍是续跑入口。
验收：CPU非API129项，127通过、2项环境差异跳过；Python编译与diff空白检查通过。
覆盖真实rsync复制/重复归档/无关目录拒绝、模拟复制卡住有界返回、归档锁阻止续采集、
partial补记且不覆盖、重启后继续seed1/2、有missing_pairs的八卡重新排队、无report仍定位batch。
独立审查指出旧manifest绝对路径漏洞，已补本地/范围检查。未做真实NFS断网注入或Minecraft/GPU验收。
操作命令维护在scripts/B0_UNATTENDED.md。


## 2026-11-12：带练修复第2步已实施——独立录像期限与完整性发布

`run_episode`在控制结束后显式调用录像器save，成功后写`video_saved.json`，再env.close。
watchdog保留setup/control预算，并分别按control-finished→video-saved（默认300秒）及
video-saved→进程退出（30秒）监督；分别报告video_timeout和cleanup_timeout。
`--video-timeout`已由run_b0/suite传入batch、记录并冻结配置，suite外层期限也包含录像预算。
状态JSON改为临时文件＋rename，减少监督读到半写文件的情况；关键路径仍访问NFS，下一步处理本地落盘。

新增项目内`VerifiedRecordCallback`，继承上游帧采集，保留pov/20fps/初始化帧和缓冲后编码。
H264/yuv420p/veryfast/CRF23，显式限制2编码线程；写`.mp4.partial`，flush关闭后完整解码，
实际帧数等于记录帧数才原子rename为正式.mp4。失败保留partial，环境清理不重试失败写出。
这样临时文件不进入评分发现器，也不会把录像保存失败误记为控制任务没有完成。

验收：先复现旧cleanup_timeout误杀，再通过录像/清理独立超时的真实子进程回归；
实际CPU编码、完整解码、短编码拒绝、KeyboardInterrupt不发布与幂等保存通过。
非API119项（117通过、2跳过）＋服务API3项通过，共120通过、2跳过；独立审查未发现重要问题。
另用重复的1280×720合成画面验证1200帧→20fps→60.0秒：
`results/minecraft_recording_smoke_20261112_175105/report.json`。这不是Minecraft或动态画面性能实验。
当前尚未重跑真实Minecraft整局；NFS本地落盘、原先00–07不完整记录恢复仍待下一步。
旧batch_config无video_timeout字段会拒绝直接resume；原始结果保留，后续补测使用新目录/明确恢复工具。


## 2026-11-12：带练修复第2步计划——录像阶段与收尾阶段

按已授权的下一步修复，保持原有pov/20fps/初始化画面及控制预算。
- [x] 先写子进程回归：录像保存超过cleanup grace但仍在video budget内不得中断；录像卡住与环境清理卡住分别超时。
- [x] run_episode显式保存录像后写video_saved标记，再关闭环境；watchdog分配独立video timeout（默认300秒）与cleanup grace。
- [x] 项目内RecordCallback子类写.mp4.partial，限制编码线程、完整解码核对帧数后原子发布；失败不发布，不修改site-packages。
- [x] launcher/batch/suite记录并传递video timeout、修正外层总期限；CPU真实编码和流程回归验收，记录真实Minecraft尚待验证的边界。

本步仍保留缓冲后编码，重点是阶段、有限时限与完整性发布；NFS本地落盘/独立心跳属于下一步。


## 2026-11-12：带练修复第1步——judge聊天结束符

按用户希望学习代码的要求分步修复。本步新增`merge_eos_token_ids`，合并模型默认EOS
和tokenizer.eos_token_id，显式传给generate，并用同一集合判断finish_reason。
测试先复现未传聊天EOS的失败，再通过CPU替身验证两种EOS均返回stop、非EOS达到预算仍返回length，
以及int/list/None配置合并。新增tests/test_vlm_judge.py 2项＋原MCU评分7项通过，diff检查通过。
这只证明停止符传递与结束状态处理；尚未加载真实9B模型验收评分生成/语义可靠性。
录像保存与watchdog、NFS本地落盘及不完整任务恢复仍待下一步修复。


## 2026-11-12：八卡批次结果审计——NFS阻塞、录像被中断、评分停止符遗漏

用户指出00–07缺失、008骷髅seed0视频49秒但执行300轮、评分全失败。本轮只读核对原始结果、
宿主内核日志、安装的MineStudio记录器和实际Transformers配置，未重跑/改写该批次。
逐任务机器可读审计：[summary.json](../results/b0_suite_audit_20261112/summary.json)。

批次`simple30_8gpu_20261110_235700`已于2026-11-11 12:56:38以completed_with_errors退出（code1），
并非90局完整成功：90计划，74份episode config、66条episode ledger、67份report、68个视频文件；
其中1个视频无法解码，67次实际评分均失败。30任务的collection状态为29 error、1 collected。

1. **00–07：共享存储故障叠加恢复缺口。** kernel journal记录11-11 02:51:06 NFS server
   `10.36.119.33 not responding, still trying`，10:55:32才记录OK；这是/public1所在服务器。
   八局都从02:46左右开始，在02:48左右停止正常推进，仅执行约67–81轮；存储恢复后被超时清理。
   `run_batch.py`监督循环在NFS上每50ms递归rglob标记，本身也可能阻塞，不能保证墙钟watchdog独立有效。
   首批每任务只尝试seed0，episodes.jsonl为0行，各collection returncode124、missing全部3对。
   Suite.collect在没有新增ledger时停止恢复并写terminal collection_error（约第361行），所以没有补seed1/2。
   结果是8个已启动但未入ledger的局＋16个未启动的局，共24个计划组合缺少ledger；不是只缺16条记录。

2. **视频：结束标记早于同步录像编码，固定30秒收尾限时会打断写出。** run_eval.py先写
   episode_finished.json，再调用env.close；MineStudio.close先调用RecordCallback.before_close，
   其_save_episode才同步遍历缓存的全部pov图编码H264。run_batch从finished标记起30秒就SIGINT，
   从而可能中断编码并在context manager退出时只封装已编码前缀。008骷髅seed0确有300有效动作、
   1200tick、60游戏秒、0回退；report为cleanup_error，watchdog为cleanup_timeout。
   ffprobe逐帧计数986，20fps，49.300秒；完整解码通过但内容不足，不能用修改fps或延长最后一帧修复。
   本局控制阶段495.23墙钟秒，控制结束不等于录像写完。67个有report和采样帧数的配对视频中，
   43个编码帧数小于实际game_ticks（尚未扣除额外初始化帧），因此至少43个确定不完整。
   共52条ledger为failed＋cleanup_timeout，不是52局模型任务失败；其余也可能在录像完成后卡在环境关闭。
   020_plant_wheats/seed1视频还报moov atom not found，对应wall_timeout、returncode -9，属于未封装完成。

3. **评分：漏配聊天结束符，重复生成触发length拒绝。** local judge没有显式配置EOS，
   从checkpoint config继承的是248044=`<|endoftext|>`；tokenizer的聊天结束符是248046=`<|im_end|>`。
   CPU调用GenerationConfig.from_model_config确认248046不在停止符中；generate和finish_reason检查均只用默认EOS。
   67份原始response全部completion_tokens2048、finish_reason=length，尾部重复数字/空白等；
   62份含可解析的六维汇总，另5份字段不合法。mcu_evaluation在finish_reason检查处先拒绝，因此0份rated。
   EOS遗漏是确认的配置缺陷；原始token IDs未保存，不能逐次证明模型何时输出im_end，修复后仍需真实评分验收。
   全部74条rating结果为67次length、6条任务无视频占位、1条无法解码；不是74次API模型调用。
   默认模型为游戏BC权重，格式通过也不自动证明评分可信；不能放宽length校验把旧分数直接作为正式结果。

修复建议（本轮未实施）：关键输出先落本地scratch再校验/同步到NFS，监督计时与心跳不依赖远端rglob；
为基础设施异常保留可恢复的逐局终态与归档，补未尝试seed而不是直接终结任务；
将控制结束、录像完成与环境清理分开记录，录像采用持续/独立编码、可配置保存期限、原子发布并校验实际帧数；
judge显式纳入tokenizer聊天EOS，保存原始token停止证据，先做一局格式和人工评分核对，再决定批量评分与更换judge。
应先完成少量完整60秒采集＋视频完整性＋真实评分的端到端验收，再安排正式补测。


## 2026-11-10 23:57：八卡空闲等待队列已启动，运行入口固定v2

用户授权在8张GPU空闲后自动部署。宿主实查GPU0–7各约25.8–26.0GiB、利用率100%，
未终止任何已有任务。新批次`/public1/zed/ar/b0/simple30_8gpu_20261110_235700`，
tmux `b0-8gpu-20261110_235700`，supervisor PID386539（需现场重查）。
GPU0–7各一个固定卡worker，actor/judge端口18500–18515，CPU线程每worker2；
每60秒检查资源，谁先空闲谁领取任务，全部采集后自动进行本地MCU视频评分。
任务为原simple30代表集、seed0/1/2、每seed一次，共90局；新prompt快照哈希
`a60286be42135c5b7ba61dce7252db69aba478ffc29d7ccf78b278f40ba9edd0`。
首次验收：8个worker均waiting_for_gpu，后台进程/tmux存活，未启动模型或环境，0局已完成。
断开SSH/本对话不影响tmux；日志supervisor.log、worker状态workers/gpu_N/status.json，
退出后由launch_detached.py写exit_status.json；停止在该run根目录创建STOP。

按用户要求，run_b0、suite、run_batch、run_eval及adapter smoke运行入口移除
`--action-mapping`，统一固定v2，配置仍记录版本供审计。parser/adapter默认v2；
内部legacy分支仅保留历史代码测试，不对运行CLI开放。旧legacy suite/batch拒绝续采集，
旧视频评分兼容。此前文档中要求显式传参或默认legacy的说明是历史状态，已被本段替代。

验证：非API111项（109通过、2跳过）、API3项通过；编译/diff检查通过；
独立只读审查未发现重要问题。八卡dry-run确认为90局、8份独立服务配置；
本次仅验证真实后台等待状态，尚无新批次完整预算采集/评分结果。




## 2026-11-10：推理服务断连恢复与通用操作提示更新

用户指出旧Simple30的`028_use_shield/seed_0/repeat_000/console.log`报错。
实查该局3轮有效动作、0回退，推进0.6游戏秒；第4轮请求18002时Connection refused。
Narrator、Realms和缺失纹理日志不是该Python异常的直接原因。actor日志有正常关闭流程，
但无法从现存日志确认发信号者；不能宣称发现或消除了外部终止源。seed1后来记录为interrupted。
旧批次仅28份任务collection、86份视频，未生成总评分；本轮未恢复、重写或删除其结果。

修复范围：
- suite对明确的Model API连接拒绝、连接重置、RemoteDisconnected且report.status=failed
  的单局做至多一次整局重试，重启自己拥有的actor和模拟器，绝不在丢失历史后原局续跑。
  失败目录及原episodes行保存在任务的`failed_attempts/seed_N_repeat_NNN/`；评分发现器不采纳该目录。
  最终collection记录`infrastructure_retry_pairs`，后续分析必须报告基础设施重试，不能把它当模型自我纠错。
  正常任务失败、预算超时和人工中断不在此自动重试范围内。再次断连保留错误结果。
- 启动端口probe与uvicorn一致使用SO_REUSEADDR，关闭后的TIME_WAIT不再被误判为监听占用；
  真实监听仍拒绝绑定，不接管别人的服务。历史Address already in use可能涉及该问题，不能断言每次均同因。
- 新suite冻结`minecraft_system_prompt.txt`及SHA256，通过环境变量传入run_eval；每局config同时记录
  模板来源、哈希及完整初始system。恢复校验快照完整性。未冻结prompt的旧suite拒绝新版采集，
  请另建run-dir使用增强提示；历史结果仍可用原评分入口离线评审。
- Minecraft操作说明补充跨轮长按/释放、游戏时间、射箭、举盾、床、船、放置与合成GUI的通用机制；
  去掉“只能用已提供物品/不许背包拖拽”的限制，移除真实动作空间缺失的Q及无效Alt说明。
  保持六片动作协议、Adaptive Thinking、thought更新目标策略不变，不改MCU任务YAML、初始化或rubric。
  GUI说明只描述预期输入方式，尚未完成真实光标移动、拖拽、取出成品的端到端验收。

已完成实际TCP端口关闭/复用、归档限次重试、任务级恢复及prompt快照消费回归；
本次未启动GPU模型或重测真实盾牌局，不能将代码回归当作任务完成率或GUI能力验收。
最终验收：非API 111项（109通过、2跳过）＋服务环境API 3项通过，共112通过、2跳过；
独立审查指出的归档中断恢复与继承环境绕过旧prompt保护已修正，新增回归通过，复审无其他重要发现。


创建／更新：2026-11-07。研究阶段：01，独立基线与失败诊断。合并原 MCU evaluation integration、全量 B0 后台运行、BF16 prefix-cache 三份实现记录，作为本阶段同主题的唯一进度入口。研究问题与文献见[文献机制及基线计划](stage-01-literature-priorities-and-baselines.md)。

## 1. 总体状态与验证边界

已实现默认 MCU 视频评测、可恢复后台采集/评分队列，以及 BF16 精确前缀缓存。**182 配置全量测试与评估尚未完成；9B GPU 加速幅度也未测定。** 以下运行状态是 2026-11-07 已检查的历史快照，后续须查看状态文件和宿主进程确认，不能据此认定任务仍在运行。

本轮保留原模型权重、Adaptive Thinking、六段键鼠动作、thought 更新目标的原有策略。同步环境只在 step 推进；没有实现真实持续世界或异步快慢研究系统。没有修改忽略的 MCU checkout、下载权重、终止其他实验或提交 git。

## 2. MCU 默认评测链路

默认 B0 流程为：原 MCU 任务配置 → stage3 闭环 → 模拟器原始视频 → 上游采帧规则 → 逐任务 rubric 与 single_rating_prompt → 独立视觉模型六维 0–10 评分 → 逐局、逐任务汇总。原生击杀计数不再用于默认 MCU 模式提前判成功；旧实验通过显式 `--evaluation-mode native` 复现，不与视频分数混算成功率。

- 采样保留 stride 25；若选中帧数超过 60，切换 stride 70。**这不是硬性最多 60 帧**。
- 快照并哈希任务、prompt、rubric 等资源；judge 仅看原始视频采样帧，不接收 actor thought、标注视频或私有评测数值。
- 适配上游硬编码 API、文件路径、重复结果覆盖及无效响应解析等问题，不宣称逐字复现上游脚本。要求完整六维响应与最终评分头，缺配置或评分失败保留证据，不填造分数。
- 支持独立的本地或远程 OpenAI 兼容多图接口：`MCU_JUDGE_BASE_URL`、`MCU_JUDGE_MODEL`，以及可选 `MCU_JUDGE_API_KEY`；密钥不写入快照。actor 与 judge 使用不同端点/会话。
- `--collect-only` 可先采集，之后通过 `scripts/evaluate_b0.sh --run-dir ...` 离线评分。保留每次请求、原始回复、pending/interrupted 状态和失败证据；计划内视频缺失需报告并非零退出，不静默缩小分母。
- 单局 MCU 模式按预算运行，不意外使用默认 100 步上限；保留 HTTP 等待上限、worker watchdog、任务名规范化和逐局不覆盖规则。运行状态与评分结果分别记录。

操作入口：[B0_RUNNING.md](../scripts/B0_RUNNING.md)。实现主要在 `evaluation-main/eval/minecraft/mcu_evaluation.py`、`run_eval.py`、`run_batch.py` 及 `scripts/run_b0.py`。

## 3. 全量后台队列与评分配置

初筛共 **182 配置**：simple 83、hard 82、compositional 17；每配置 seed 0 一局。预算游戏 60 秒、墙钟 600 秒、初始化 300 秒。单次覆盖只用于发现任务适配与失败分布，不能当稳定能力统计。

官方 rubric 有 162 份，缺失 20 份：simple 的 `brew_potion_of_fire_resistance`、`explore_the_treasure`，hard 的 `light_up_the_surroundings`，以及全部 17 个 compositional。代码支持用 MCU `rule_system_prompt.txt` 生成缺失 rubric，并标记 generated；**支持生成不代表本批已完成生成或评分**，不得冒充官方标准。

上游评审代码使用 GPT-4o。用户同意优先参考 MCU 模型设置，无合适可用推荐时使用另一份现有模型；当前队列配置以本地 `/public1/gagent/models/Qwen3.5-9B-General-Game` 作探索性 judge，actor 为 `/public1/zed/Qwen3.5-9B-General-Game-Stage3`。前者也属游戏模型，不能假定等价于上游 GPT-4o，更不能直接支持论文级评分可靠性。

`scripts/run_b0_suite.py` 管理 detached supervisor、任务快照和原子状态。专用 actor/judge 端口为 18002/18003；先采集，释放 actor 后再启动 judge。选择 GPU 要求占用低于 1 GiB、利用率低于 5%、空闲显存至少 30000 MiB；磁盘保留至少 8 GiB，不足时等待，不删除他人文件。基础设施错误后只重启自己的服务，启动最多尝试三次；检查 STOP，支持断点恢复。信号转入清理路径，恢复时选择各任务最新批次，避免旧 attempt 重复计数；已记录的采集结果含失败按一次尝试策略跳过，重试失败需显式安排。

操作入口：[B0_UNATTENDED.md](../scripts/B0_UNATTENDED.md)。不要通过另一个实验对共享 actor 调用 `/reset`。

## 4. 已启动批次为何只有两个视频

批次目录：`/public1/zed/ar/b0/full_20261107_005326`。最初 tmux 为 `b0-full-20261107_005326`，supervisor PID 为 1733049；这些是历史标识，不保证当前仍存在。

| 时间／任务 | 已检查事实 | 应如何解读 |
| --- | --- | --- |
| 00:53 启动 | 初始 waiting_for_gpu，写入 182 配置和 162 份 rubric 快照 | 启动排队不等于完成测试 |
| 00:56:55 / 00:58:04 | GPU0 开始加载／第一任务开始 | 至少短暂获得过可运行资源 |
| `brew_potion_of_fire_resistance` | 61 轮有效动作、0 回退；244 tick＝12.2 秒游戏时间；600 秒墙钟耗尽；原始视频约 20.3 秒 | 未评分的墙钟超时，不能算药水任务成功；视频时长与正式游戏时间不同 |
| `build_a_garden` | 63 轮、12.6 秒游戏时间、395.14 秒墙钟；视频约 24.7 秒 | 运行被中断，没有完整预算结果 |
| 01:18 创建 STOP；01:18:39 stopped | supervisor 停止，tmux 随后不存在；未进入视觉评分 | 只产生两段采集视频，其余 180 配置未启动 |

STOP 文本提到为 nodes 1/4/7/8 的 “H3 final teacher training” 暂停。**这只是外部标记内容，创建者、任务归属与实际训练身份未核实**；不能认定是本项目训练，也不能单凭显存占用判断进程用途。后续检查曾见宿主 GPU 的 VLLM worker 占用，但历史占用不代替当前检查。本轮文献任务不移除 STOP、不重启全量评测。

## 5. BF16 推理延迟诊断与优化

历史两局中，早期轮次约 1.1–1.5 秒，到第 61 轮约 10.9 秒；输出仍仅约 20–30 token，而完整输入增长至约 58k token。首个任务推理等待合计约 584.86 秒，中位数 6.34 秒、最大 24.85 秒。原 BF16 每轮重做完整视觉编码与 LM prefill，是已识别的代码开销；**GPU 竞争在这些历史日志中的贡献未量化**，不能据此单因归责或推算优化倍数。

参照原 `server.py` 的连续段缓存语义，现有兼容服务新增：

- 默认 `KV_CACHE_MODE=prefix`，`off` 恢复原全量 prefill。精确核对 token 前缀、四轴 M-RoPE 位置及历史图像身份，复用 Transformers attention KV 与混合模型 recurrent state。
- 热路径仅对新图像做 vision、对新后缀做语言 prefill；末尾尚未进入缓存的采样 token 留待下一轮处理。
- system 变化、历史压缩、前缀不匹配、reset 或任何后端错误时丢弃状态并重建。不裁剪不支持回滚的 recurrent cache。
- 保留原 thought/action phase sampling、最大生成长度和 EOS 规则。初版前缀缓存仍构造完整 processor 输入；本轮增量优化见第 7 节。仍构造完整逻辑 token/位置，不能声称历史增长后端到端耗时恒定。
- health/日志增加预处理、prefill、decode、cached/prefill token 数与实际 prefill 图像数；CUDA 计时记录实际阶段开销。没有加入 FP8、MTP 或 CUDA graphs。

实现为 `model_serving/bf16_prefix.py`、`bf16_server.py` 与启动脚本；配置和操作见 [BF16_PERFORMANCE.md](../model_serving/BF16_PERFORMANCE.md)。新正式结果使用新批次，记录 cache mode 和代码版本，不与旧 off 数据静默合并。若确需延续旧推理条件，应显式使用 `KV_CACHE_MODE=off`；恢复停止批次须另行检查状态及停止原因。

## 6. 验证记录与未完成验收

以下均为前次代码实施时的验证记录，本轮仅整理文档，没有重新运行 GPU/评测实验：

| 范围 | 历史验证结果 | 能支持的结论 |
| --- | --- | --- |
| MCU 评测接入初版 | 61 项非 API 测试；合成 MP4 解码、mock judge、launcher 到 prepare-only 子进程；shell 与多任务 dry-run | 采帧、解析、资源与错误边界；不证明真实 judge 可靠性 |
| MCU 后续回归 | 67 项通过、1 项因该环境 Transformers kernel API 差异跳过 | 队列、评测与相关回归；不能与初版数量相加 |
| BF16 实际服务环境 CPU | 10 项通过，含 API 及真实 tiny 多模态 Qwen3.5 hybrid 模型 | 四个空间 image token、非零 M-RoPE delta 下 cached/full 生成 token 一致、logits 在设定容差内；不是 9B GPU 速度结果 |
| 工程检查 | shell 语法、CLI help、diff 空白检查通过 | 入口与格式，不替代实际部署验收 |

尚待完成：空闲 GPU 上同输入的 off/prefix 配对计时、真实本地 judge 部署与人工抽查、缺失 rubric 生成与审核、全量采集和评分、代表任务多 seed 重复。评分时区分 timeout、interrupted、初始化／基础设施错误与有效视频分数，不能把失败响应或缺视频变成零分。

## 7. 后续维护

### 多GPU并行部署与评测（2026-11-10）

目标：通过独立任务并行降低整批用时，保持模型、动作协议、任务预算和评分流程。
采用一张GPU一套actor/judge服务与独占worker，共用任务队列动态领取任务；同任务内
seed/repeat仍串行，避免共用单会话服务。相比模型跨卡切分，此方案复用现有单卡9B
后端；相比静态分片，动态队列减少不同任务耗时导致的空闲。属于本次实现选择。

- [x] 先以测试固定GPU独占锁、独立端口/日志、GPU选择和忙卡等待行为。
- [x] 参数化Suite服务端口/GPU与日志目录，保持无新参数的单卡路径兼容。
- [x] 新增并行协调器：采集/评分两阶段任务队列，统一汇总、停止与异常清理。
- [x] CLI支持`--gpus`、`--port-base`、`--collect-only`与无副作用`--dry-run`；
      运行配置/动作版本冻结，恢复允许改变部署GPU但不改变实验条件。
- [x] 回归覆盖任务恰好领取一次、两worker实际并行、独立会话、STOP/异常清理、
      部分恢复及统一输出；完成CPU回归并更新现有指南。真实多GPU吞吐须另行实测。

结果仍为`<run>/<difficulty>/<index_task>/seed_N/repeat_NNN`，worker服务证据单独放
`<run>/workers/gpu_N/`；不把GPU分片嵌入任务结果路径。GPU只使用显式列表中的空闲卡，
使用主机用户级flock避免本项目新队列争卡，不终止其他作业。CPU软件渲染环境按worker
限制线程，剩余磁盘低于预留时等待；不宣称N卡必然N倍加速。

实现：`scripts/b0_parallel.py`管理两个阶段的线程任务队列；线程仅协调独立的
模型/批量环境进程，不在一个模型会话上并发请求。`run_b0_suite.py`复用原采集/评分，
参数化服务端口、GPU、日志和CPU线程，GPU锁在最终清理时释放。忙卡在领取任务前等待，
队列被其他卡耗尽后退出等待；资源等待最多约60秒响应。错误会通知其他worker停止，
清理自己的进程，保存已写入结果。评分请求可能等到600秒超时，不能承诺立刻停止。

默认单卡入口兼容；新多卡部署配置每次写`deployments/<时间>/`，允许恢复时更换GPU
或端口，但动作版本、seed、repeat、时间预算和任务选择不变。增加时间预算参数用于
小型验收，正式默认仍为游戏60秒/墙钟600秒/初始化300秒。`--dry-run`不写文件、不
访问GPU或模型。未自动迁移或重置旧Simple30队列。

真实双GPU采集验收已完成：`/public1/zed/ar/b0/parallel_smoke_20261110_2132`。
GPU1/2分别使用18400/18402 actor端口并行运行collect_dirt和explore_climb，seed0各一局，
v2、每局0.4秒游戏预算；每局2轮有效动作、0回退、8tick，两局运行时间重叠，均保存
视频/日志并标为collected。结束后已确认两个自有模型PID退出、GPU1/2释放。
这只是并行闭环验收，不是任务成功率或完整预算吞吐对比；未实测多卡本地judge评分。
第一次/home下验收因剩余约2.8GiB正确触发8GiB磁盘预留等待，已通过该测试run自己的
STOP停止；正式验收改用空余约58GiB的/public1，不降低预留或删除用户数据。

最终回归：MCU环境103项，101通过、2项既有kernel API差异跳过；服务环境API
3项通过。新增12项并行测试覆盖实际线程重叠、任务恰好领取一次、GPU锁、各worker
actor/judge地址、忙卡不占任务、STOP/失败清理、无副作用dry-run、采集后恢复及预算冻结。
真实短测再次以相同run-dir恢复，0个待采集任务、不加载服务，两份execution.jsonl的
SHA256均保持不变。`git diff --check`通过。
独立审查发现并修复故障/停止状态竞争：peer的协作KeyboardInterrupt可能抢先掩盖
原始worker故障。现在join后检查全部future，优先报告真实错误；确定性回归已先失败
再通过，复审确认修正，无其他实质发现。

已有改动已先提交为`06b569a`（动作映射、B0工具和文献记录）；本节多卡实现为随后
新增改动，尚未自动提交。操作命令与目录说明维护在`scripts/B0_UNATTENDED.md`。

### 动作映射 v2 修复（2026-11-10）

用户授权修复上述审计发现的问题，保持模型六段输出协议与原prompt不变。
Minecraft专用parser新增`eval/minecraft/actions.py`；共享PC/GTA解析器不改。
鼠标不再整数除6，六片日志保留浮点意图，adapter直接将整轮总量除4；
滚轮作为整轮离散总事件只放到首片执行，正方向仍向前选快捷栏并取模。
按键默认保持中点采样，对完全未被中点覆盖的连续按住区间补一个最大重叠tick，
同分取较早tick，避免第2/5片短按直接消失。此为明确的时间近似，不能保证
所有高频按下/释放边沿无损；不将多个键的状态加和成次数。

v2根据真实noop动作集合验证键映射；缺少drop时拒绝Q，按既有无效输出策略记录并
回退空动作，不修改已安装MineStudio或假装支持丢物品。日志新增实际提交到
模拟器的`adapter.tick_actions`，不把六片生成意图称为底层实际动作。
相机倍率暂沿用0.15，用真实静态环境单独核验，不凭源码推断更改低层传输。

四个入口均支持`--action-mapping v2`，并在config/manifest冻结版本；resume拒绝
跨版本。为保护仍在运行的Simple30，缺省仍是legacy，新一轮必须显式传v2并
使用新run目录；旧manifest无此字段按legacy解释，旧命令与恢复配置保持兼容。
本轮只读确认旧队列仍运行explore_boat，未重置actor/停止队列/改写已有结果。
操作与独立静态验收命令见`scripts/B0_RUNNING.md`。

验证：MCU环境非API共91项，89通过、2项既有kernel API差异跳过；服务环境API
3项通过。直接在MCU环境跑全发现FastAPI缺失，随后按项目两个环境分开验证；
沙箱内API测试停滞已终止，宿主本地通信环境通过，无遗留测试进程。
`git diff --check`通过。新回归覆盖小鼠标/正负滚轮总量、六个位置短按、
实际tick日志、缺失drop、v2从launcher/suite传到worker，以及恢复拒绝跨版本。

独立真实MineStudio静态局（不调用模型、不重置B0服务）通过：前进约6.6479格，
5轮dx=120实际yaw变化90.00001°；20轮dx=1实际yaw变化2.999876°，
20轮dy=-1实际pitch变化-2.9999983°；再次reset恢复初始位置和视角。
报告与图像/视频：`results/minecraft_adapter_smoke_v2/report.json`。
因此在**本机已安装运行环境、该静态视角场景**下0.15尺度和微小位移均有实测支持，
没有仅凭Java源码推断量化并修改传输。不能外推为原PC像素标定或完整GUI支持。
滚轮/短按/拒绝Q目前为adapter回归验证，尚未逐项完成真实GUI/物品状态验收；
没有启动新v2模型B0评测，也没有将旧Simple30任务表现计入v2结果。

### 动作翻译只读审计（2026-11-10）

本轮只核对协议、解析器、adapter及已安装MineStudio 1.1.6源码/生成的任务XML，
运行现有adapter测试与CPU反例，不修改执行代码、prompt或当前队列。结论：
基本键位和时长映射成立，但**动作翻译并非完整等价**，不能将相关失败全部归因于模型。

| 项目 | 已核对事实 | 判定与影响 |
| --- | --- | --- |
| 连续移动/攻击与时长 | W/A/S/D、Space、Shift/Ctrl、LB/RB等映射对应env动作；6×1/30秒映射4×1/20秒 | Python映射及持续状态测试通过，保持200ms；不证明任意短输入都等价 |
| 鼠标总量 | `eval/utils.py::parse_mouse`对dx/dy先除6再向零取整，再重复6次 | raw `1 -1`→总量`0 0`；`7 -7`→`6 -6`。有损来自共享解析器，不是adapter重叠积分本身；不能宣称原总位移完整保持 |
| 滚轮 | 同一解析函数将wheel整数除6后重复；adapter再将各片整数当快捷栏格数 | `wheel=1/-1`均变0；7变成总共6。若按prompt整轮总量理解，小滚轮事件完全消失 |
| 单片短按 | adapter `_convert`中点取样，四tick分别读取原片索引0/2/3/5 | 第2、5片独有的键会丢失。六个位置分别放一次E，结果为 `[1,0,0,0]`、全0、`[0,1,0,0]`、`[0,0,1,0]`、全0、`[0,0,0,1]`；不只是持续时间近似 |
| Q丢物品 | adapter的KEYS含`q:drop`，但安装环境的SIMPLE_KEYBOARD_ACTION不含drop，实际HumanSurvival action_space也无drop | `_multiagent.py::_process_action`只遍历已注册actionables，额外drop字段被忽略；当前Q不能靠这个映射完成。FakeSim人为含drop，旧测试掩盖了此差异 |
| 数字快捷栏/滚轮方向 | hotbar.1–9真实存在；adapter正wheel减slot并取模 | 数字选择及adapter内部方向核对通过；滚轮先前的解析损失仍存在 |
| 相机尺度 | CameraAction文档为pitch/yaw度；但实际spec XML启用`LowLevelInputs=true`，Java低层分支将camera乘3取整后发FakeMouse | `[dy,dx]`顺序与字段定义一致，但`degrees_per_pixel=0.15`尚未通过实机yaw/pitch响应校准。底层还有灵敏度/整数化，不能仅用FakeSim的camera求和断言等价PC鼠标像素 |
| 背包/合成GUI | 原prompt已声明未支持自由光标；低层引擎有FakeMouse/GUI机制，但当前adapter没有验收完整GUI动作 | 不能把配方任务失败直接解释为规划不足；也不应仅据源码存在GUI类就声称当前能正常拖拽/合成 |

只读快照：`simple30_20261109_161411`中57份episode日志、15631条无错误且已执行的记录。
其中8810条raw dx/dy与解析后六片求和不同（为取整损失，不代表8810次任务失败）；
90条非零raw wheel全部变0。按中点规则，键完全只出现在丢弃片中的记录包括LB 1、
S 1、A 2、D 1、Space 1、W 1；这是日志的确定性重放分析，不是新增实机执行。
批次仍在变化，以上不是最终汇总。现有7项adapter测试通过只说明其既有合同，
不覆盖这些协议等价性/真实动作空间问题。

后续修正应单独设动作协议/adapter版本：核对原PC与训练语义；鼠标保留总量并正确
处理浮点/低层量化，滚轮作为离散总事件分配；区分持续状态与点击边沿，给30→20Hz
转换定义可验证的近似规则；Q需真实注册drop handler或明确拒绝，不能只给dict加字段。
另外记录实际四tick输入而不只记录六片意图。先在独立静态校准局验收相机、滚轮、
短按和丢物品，再做新的少量B0回归；当前批次保留旧版本标识，不静默混入修正结果。

### Simple30代表性覆盖批次（2026-11-09）

用户要求30个simple任务、三种seed、不做额外repeat。清单及选取理由维护在
`scripts/b0_simple30.json`，本批冻结为run下的`task_selection.json`。覆盖采集5、
挖掘2、战斗3、合成3、建造3、交互4、种植/动物4、移动2、视角控制1、工具3，
共30任务，全部有官方rubric。不是随机样本或完整MCU覆盖，不据此概括全部任务能力。

实际配置：seeds 0/1/2，每seed一局（CLI repeats=1），共90局；每局60秒游戏、
600秒墙钟、300秒初始化，保留原生思考/目标策略。suite已支持筛选清单与多seed，
某seed超时/清理错误后先关自己的actor，再在同一任务目录补未尝试组合；已有
失败不重跑，单次调用无进展时停止该任务恢复循环并明确记录missing_pairs。
采集后用已有独立游戏checkpoint作探索性MCU评分；不批量生成大型annotation，
保留原始视频、截图与日志，可按需导出H.264。

2026-11-09 16:14（Asia/Shanghai）已启动tmux
`b0-simple30-20261109_161411`，supervisor PID3347074；结果
`/public1/zed/ar/b0/simple30_20261109_161411`。已验收30份任务快照、90局计划、
tmux存活。宿主8卡均被已有作业占用，实际状态为**waiting_for_gpu，0局已开始**；
每60秒自动检查空闲卡，不干预其他作业。当前以run内status.json为准，不能把
排队描述为已采集。停止/恢复见run内RUN.md及launch.json。

验证：MCU非API共84项，82通过、2项kernel API差异跳过；最新suite专项7项通过，
包括30任务唯一性/官方rubric、冻结90局manifest、各seed中止后的继续采集及平铺目录。

### 输出目录与 annotation 修复（2026-11-09）

目标：单次运行仅一个顶层run目录，任务下按 `seed_N/repeat_NNN/` 存一局，去除batch和episode重复时间戳；显式resume保留已尝试结果，补未尝试组合，不覆盖旧局。run_b0与suite使用同一布局，评测兼容旧目录；旧suite继续按其快照布局恢复。annotation改H.264/yuv420p/faststart并原子发布，失败不留下半成品；已生成MPEG-4视频保留原版后转码。

- [x] 按systematic-debugging定位顶层目录分裂和视频编码；新增seed×repeat布局、resume/no-overwrite与视频编码测试。
- [x] run_eval/run_batch支持精确输出路径；run_b0支持同run恢复，suite共用布局与读取约定。
- [x] 替换annotation编码并修复已有视频，验证帧数与完整解码。
- [x] 运行相关回归，更新指南和本阶段记录，不启动新的模型评测。

根因：先前一次性后台脚本在每次超时后重新调用launcher，因而为三个seed创建三个顶层run；run_batch和run_eval又各自追加时间戳，形成冗余嵌套。现后台脚本也改为固定run-dir＋resume，同一组始终同根；未重新启动该脚本。repeat与seed均有独立但无额外时间戳的目录，拒绝覆盖已记录局或无终态记录的半成品。恢复时保留原快照，新调用证据存resumes/。旧suite和旧评审目录继续兼容。

四份已有annotation的ffprobe结果为MPEG-4/mp4v（可解码但IDE/浏览器兼容差），现均转为H.264/yuv420p/faststart，保持帧数与时长，ffmpeg全片解码通过，原版备份为execution.mpeg4-original.mp4。修复记录：`/public1/zed/ar/b0/services/annotation_repair_20261109_145622.json`。2026-11-07/08三局原数据不搬动，统一软链接查看入口为`/public1/zed/ar/b0/collect_dirt_20261107_235818_review/`；更正：三局均完成60秒游戏预算，单局为unscored/game_budget；批次错误实际为cleanup_timeout，不能写成墙钟超时，也不能将未评分视频当成功率。

验证：MCU非API共81项，79通过、2项因kernel API差异跳过；覆盖2seed×2repeat、超时后同run恢复、拒绝配置变化/覆盖、suite精确目录、旧/新视频发现、H.264编码与faststart、修复原版保留和失败导出不发布半成品。Python编译及diff空白检查通过。此轮未更改模型推理、动作、评分或运行预算，也未启动GPU评测。

### 增量预处理与采样开销优化（本轮实施）

沿用原 `server.py::_tokenise` 的图像/文本分离思路及现有 `ReasoningSlidingHistory`，保留完整逻辑 token/M-RoPE 校验。只保存旧图像哈希与 grid，不缓存旧 pixel_values；warm 只处理新增图片，校验失配则全量重建。off 模式保留官方全量 processor 作为对照。采样 phase 改为在设备上增量更新，保留温度、top-p、强制思考与 EOS 语义。原 CUDA Graph 依赖 FP8/MTP/自定义缓存，当前不直接复用，也不宣称已实现 BF16 graph。

- [x] 先写真实 checkpoint processor 的输入逐项一致性与 warm 新图计数测试，覆盖旧图替换、历史压缩和失配重建。
- [x] 实现仅处理新图的输入路径并接入 HFBackend；新增 processed_images/input_rebuilt 日志，保持 reset/error 清理。
- [x] 以旧 phase 全量扫描为参考验证新采样器各阶段的分布一致性，包含 BF16 温度标量舍入。
- [x] 跑服务环境回归与 CPU tiny 多模态模型一致性，记录真实 processor 的 1/多图耗时，不冒充端到端 GPU 测速；更新运行文档。

本轮验证：服务环境 BF16 16/16 通过；MCU 非 API 共 74 项，72 通过、2 项因 kernel API 不同跳过（两项 tiny 模型均在服务环境通过）。shell、Python 编译与 diff 空白检查通过。沙箱内 TestClient 阻塞，已停止该次测试，在宿主完成 CPU 回归；未触碰用户运行的服务或 GPU 实验。

CPU 8线程、实际1280×720帧重复组成32图历史，3次中位数：官方完整 processor 752.87ms，新图路径35.77ms；1图26.36→18.33ms。参考输入已解码，新图路径包含新帧解码，逐项校验数值一致；不含模型、HTTP和位置计算。仅说明预处理收益，9B端到端及decode收益待测。health新增 `input_preparation=new_images_only_with_grid_metadata`，用户重启专用服务后生效。

同 Stage、同主题更新本文，在此追加简短变更和验收证据；新研究阶段才按 `stage-XX-<topic>.md` 新建必要记录。工程可运行与研究有效性分别验收，当前不认定已完成 Stage 01。

- 2026-11-07：完成 MCU 默认路径、后台队列及 BF16 前缀缓存的代码实施与 CPU 回归；全量批次在两份视频后停止，评分与 9B 性能验收未完成。
- 2026-11-07：合并三份工程计划，纠正旧启动状态，统一文档命名与进度入口；没有启动或恢复实验。
- 2026-11-07：完成仅新图预处理及设备端phase状态更新，补充输入/采样/失配重建验收与CPU基准；原CUDA Graph因FP8/MTP接口不兼容未直接复用。
- 2026-11-07 23:58（Asia/Shanghai）：用户授权重测 collect_dirt，GPU0 新版服务＋tmux `b0-dirt-20261107_235818` 已启动，首轮真实推理返回。初始结果 `/public1/zed/ar/b0/20261107_235836_770396`，后台状态与日志 `/public1/zed/ar/b0/services/collect_dirt_20261107_235818/`。原命令 seeds 0/1/2、各一局、collect-only，预算60游戏/600墙钟不变。若批次超时中止，仅重启自己的服务并补未尝试seed；最终自行释放actor。此为启动快照，未宣称三局已完成；后续状态以status.json为准。

2026-11-09核对标注时长：三个seed分别300轮，300/308/311页，每页2秒，因此标注长600/616/622秒；游戏均60秒，单局墙钟约401.61/485.39/574.49秒。已更正此前“这三局均墙钟超时”的误述；episodes.jsonl均为cleanup_timeout。结束清理超时仍需独立排查，本次未修改导出节奏或清理逻辑。
