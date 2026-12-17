# Stage 03：使用与实现边界

2026-12-17更新：Stage03 的 `collect`、`evaluate`、`self-train` 已支持 `time_mode: "pause"`；推理时不推进环境，任务按 tick 预算终止，pause 下 R2 按最近实际发送后400 tick核查。新采集／自训练模板显式选择 pause，旧无字段配置仍为 realtime。

2026-12-16更新：新增固定规则多轮 SFT、任务／数据配额、经验库和自有服务管理，详见文末“固定规则多轮自训练”；真实游戏与 GPU 更新尚未验收。

2026-12-15更新：新增“任务事实 → 固定评测／独立奖励”模式，详见文末；
新的collection模板默认显式选择简化评测，旧配置不声明evaluation时仍使用下文的原顺序检查模式。

框架依据Stage 03-02研究方案：S2组织练习，S1产生真实操作经验，更新S1后独立评估。
目前交付的是可调用的实现和CPU验证，尚未完成真实游戏、目标模型GPU训练或能力提升验收。

## 安装与入口

从仓库根目录运行。纯协议、奖励、课程、数据审核及编排仅需Python 3.10+：

```sh
python -m pip install -e .
python -m pip install -e ./mcu-watcher/adapter
python -m actrethink --help
```

实际游戏使用原有Linux MineStudio 1.1.6环境、Java 8、录像依赖与FP8服务环境。
不要将MCU目录加入PYTHONPATH。Stage03使用安装的MineStudio，不加载MCU题库或视频评分资源。
`mcu-watcher`已作为源码纳入仓库，MIT许可与来源见其UPSTREAM.md；嵌套Git元数据保留在忽略的`.tmp`备份。

SFT在独立Linux/CUDA环境安装`.[sft]`；torch需按目标CUDA环境安装兼容wheel。
参考opensima训练工程的torch 2.8.0、Transformers 5.14.1、PEFT 0.20.0、Accelerate 1.14.0约定，
不执行其安装脚本，不要求Megatron、Slurm、Transformer Engine或WandB。
该参考工程的全参训练、视觉塔更新及MTP训练未直接迁入首版LoRA后端。

## 1. 任务与采集

复制`configs/stage03/collection.template.json`到本地配置，填写任务与模型参数。
`game_ticks`是正式20Hz环境tick预算，`preparation_ticks`是场景未就绪时允许额外等待的tick。
按用户确认，采集、评测及自训练模板统一使用 `game_ticks: 2400`，即120秒游戏时间；任务成功可提前结束。该值为可修改的实验配置，不是框架硬上限，旧运行配置不迁移。
`wall_seconds`从ready后计真实耗时，包括推理等待；pause 下可显式设为 null，只按 game_ticks 限制任务；填正值则额外启用真实墙钟保护。其他预算 null 仍须填写。
`settle_ticks`使用现有adapter初始化语义。不会继承Watcher原有1000步／60步固定值。

```sh
python -m actrethink collect local/collection.json --output run/stage03/new-episode
```

使用已有MODEL_API_URL、MODEL_PATH等运行约定，连接独占会话的已启动S1服务。
必须重启更新后的原FP8服务并使用`reasoning_reprefill`，或更新后的BF16服务；
health需声明`training_context_export=true`。通过`expected_model`可检查服务实际checkpoint路径。
框架不会启动、抢占或关闭其他实验的模型服务。若报告`session_reusable=false`，必须先恢复自有服务，不能继续复用会话。

采集使用共用控制器，顶层 `time_mode` 可选 `pause` 或 `realtime`。pause 下按“截图→等待S1→执行四tick动作块→再截图”串行运行，无推理期间的 idle/hold tick，无预先推理下一动作，也不使用50ms墙钟节拍等待；游戏时间仍定义为实际tick数除以20。realtime 保留原流水线和墙钟预算要求。未填写模式的旧配置仍为 realtime，不自动改变旧实验。

`coordination_config`指向现有R2配置即可沿用局中S2，null表示独立S1。pause 下 R2 在最近任意一次实际HTTP发送后400个实际tick到期；忙时不并发、不累计补发，空闲后发起到期核查。realtime 仍按20秒真实墙钟。S2保持后台异步，返回指导作用于后续S1请求，不打断当前动作；S2观测新鲜度在 pause 下按游戏tick年龄检查，HTTP超时与真实耗时日志仍使用墙钟。20秒游戏证据窗口／16图和原动作映射保持一致。

使用 pause 时，在采集配置顶层设置 `"time_mode": "pause"`，任务内设置 `"wall_seconds": null`，并将 `game_ticks` 填为实验选定的整数预算。`evaluate` 的每个 episode、`self-train` 的每个 collection.config 和验证 episode 均分别填写这些字段；同一评测套件不混合 pause/realtime。切换模式应新建 run／suite，冻结配置禁止跨模式续跑。

独立评测可复制 `configs/stage03/evaluation.template.json`，填写模型路径、任务预算和 seed 后运行 `python -m actrethink evaluate local/evaluation.json --output run/stage03/new-evaluation`。局中 S2 在固定规则自训练中也可显式配置；固定的是学习组织规则。`wall_seconds: null` 只关闭整局墙钟保护，S1 的 `MODEL_TIMEOUT` 和 S2 配置内的 HTTP timeout 仍按真实时间生效，应针对实际模型服务显式配置，未新增默认超时值。

`report.time_mode` 标记模式；为兼容现有统计，`report.realtime` 字段也用于 pause 的实际tick和真实耗时统计，其中 idle/hold/overlap 均为零。成功完成效率优先比较 `mean_success_game_ticks`，`mean_success_wall_seconds` 仍反映包含推理的真实成本。录像按实际环境推进帧记录，不人为插入推理等待帧。本模式通过 Stage03 命令使用，旧 `run_eval.py` 的 synchronous 历史入口不等同于此模式。

产物：

- `config.json`、`server.json`：冻结任务、奖励和服务配置。
- `execution.jsonl`、`ticks.jsonl`：提案、真实执行及时间关系。
- `frames/`、`context_images/`：当前决策与实际服务历史引用。
- `private/watcher.jsonl`、`private/feedback.jsonl`：环境侧判定和训练奖励，不发送给S1/S2。
- `video/`、`final.png`、`report.json`：完整录像和工程／任务结果，分别报告。

Watcher的六个MineStudio任务可用`scenario: {"stock": "任务ID"}`引用。
自定义scenario必须包含`pitch/loadout/setup/ready/goals`，goals含`id/label/checks`。
当前传感器为inventory、equipment、delta、block、near；不支持Fabric的制作网格、事件UUID等完整能力。
检查点用于奖励前仍需实际操作正例和可构造反例验收，不能仅凭配置校验认定判据可靠。

## 2. S2复盘与课程

填写`teacher.template.json`，凭据只从指定环境变量读取：

```sh
python -m actrethink review local/teacher.json run/episode/video/episode_1.mp4 \
  --instruction '原始任务指令' --output run/review
```

仅对本轮已授权外发的材料使用远程API；本命令不意味着允许外发历史录像。
输入只含任务和视频像素，不传私有判定日志。按显式`frames_per_request`分段，覆盖全部帧；
所有片段分析后汇总，不会以近期窗口冒充完整复盘。`--replay`严格要求匹配的保存响应。
这是完整覆盖方案，成本可能较高；目前没有自行加入采样或截断预算。

课程为`{"tasks": [TaskSpec...], "dependencies": {"task_id": ["前置任务ID"]}}`。
用`course-check`验证传感器支持、场景和无环依赖；实际课程必须再经历环境验收。
课程代码提供固定、随机、最弱项优先和S2选择接口，调度与训练分开。
弱项模块保存时间范围、上下文、观察事实、原因假设与可信度，不设跨游戏primitive词表。

## 3. 审核与SFT数据

成功整局不自动等于所有操作正确。导出要求提供审核JSON，例如：

```json
{
  "revision": "review-v1",
  "channel": "snowball",
  "split_group": "held-out-scene-family-id",
  "segments": [{
    "observation_index": 0,
    "verdict": "correct",
    "training_instruction": "投掷一个雪球。",
    "thought_correct": true
  }]
}
```

```sh
python -m actrethink export run/episode local/review.json --output run/dataset
```

审核可以由独立检查流程产生，不强制由人逐条批准；目前视觉复盘正文不会自动变成可信正标签。
导出检查实际完整四tick执行、原始动作解析、服务上下文和thought审核。
拒绝部分执行、fallback、无可靠历史的目标。六片原始输出作为监督，四tick记录只作执行证据。

转换原始instruction时，在审核项中额外提供`context_reviewed: true`、完整合法`messages`和`images`；
不能只改一行指令却保留旧提示。转换不得引入当时未见的图像。
图像路径相对episode，导出时内容寻址复制成独立数据集。子任务与原任务使用各自合法instruction，
不得拼接不同reset下的片段冒充完整任务。

数据格式沿用opensima的`messages＋images＋game/channel`，增加`target_message`与来源元数据。
只监督当前assistant及EOS，全部历史、用户文本、图像和padding屏蔽。
模板token前缀不一致时拒绝近似mask；超过显式max_tokens时报告，不静默截断。
train和validation的`source.group`不得相交；最终测试应另外固定。

## 4. 训练、导出与评测

填写`sft.template.json`后：

```sh
python -m actrethink checkpoint-check /path/to/original-checkpoint
python -m actrethink train local/sft.json
python -m actrethink merge run/training/model_artifact.json --output run/merged-checkpoint
```

首版仅支持未量化的safetensors基础权重。原服务是在加载后量化FP8，不能据服务名推断磁盘dtype。
冻结视觉塔、aligner、embedding、输出头和MTP；仅语言模型线性层挂LoRA，并保存匹配模块名。
已有特殊token必须存在，不重新添加或改变ID。adapter、可恢复训练checkpoint与合并部署模型分开。
LoRA本身不会训练出新的MTP头。合并导出时逐原始shard补回HF未加载的附加张量，
包括原MTP权重，生成相应safetensors索引并记录补回的key；已更新权重优先，绝不覆盖。
保留原资源后仍须验收原FP8加载、动作输出及推测解码性能。

独立评测使用`evaluate`：配置含`suite_revision`、`expected_model`和`episodes`数组，
每个episode是完整采集配置。先由自有服务管理器部署对应checkpoint，再运行评测。
评测套件固定，使用独立场景；与训练奖励不共用可变评分目标。
当前汇总任务通过率、局数和平均控制墙钟；其他控制质量指标需补充验证器，不能用格式正确率替代。

RL接口只交付轨迹与能力协议，不实现PPO／GRPO等更新。
后端要求log-prob等字段时必须真实提供，现有HTTP服务不具备的能力明确报错。

## 5. 学习轮次、外部作业与恢复

`round`配置的`phases`必须包含diagnose/course/collect/dataset/train/evaluate/accept，
每项为`{"kind": "操作", "args": {...}}`。工作流实现可查看`actrethink/workflow.py`。
参数内`{"$ref": "train.merged_model"}`引用已完成阶段的输出，不做字符串或shell插值。
可用操作为review、course、collect、dataset、train、evaluate、accept与受阶段限制的external。

`configs/stage03/round.template.json`展示各阶段连接方式，所有null和空argv需实际填写。
dataset外部作业应完成审核及export，输出数据集路径；train配置可用`$ref`引用该路径。
evaluate外部作业负责部署`train.merged_model`、运行固定evaluate套件、退出时关闭自有服务，
输出metrics等证据。它们是明确的项目接入点，模板不会伪装成无人配置即可运行的自动学习。

部署／批量调度可以接external：本地可信配置明确指定argv、cwd、env、result_file及可选timeout_seconds。
执行不经shell；S2课程响应不能声明外部作业。外部作业须负责其自有服务生命周期，
结果文件需在本次作业中新建，并记录模型／数据身份，不能拿旧文件充当新结果。

阶段完成后原子写journal；完成阶段恢复时跳过。失败或中断的训练不自动重新提交，
检查实际产物后用`reconcile round_dir phase result.json evidence.json`确认已完成，
evidence为文件路径到SHA256的映射。不完整训练应通过train配置的resume_from显式续训，
然后再reconcile该阶段。预算和接纳阈值未配置时不自行补值；空接纳规则不升级模型。

本轮框架负责一轮显式课程与产物。下一轮通过新的round目录启动，保留版本边界；
自主持续探索、Fabric客户端控制、视觉奖励模型和具体RL算法均未实现。

## 测试与真实验收

```sh
python -m unittest discover -s tests -p test_stage03.py -v
python -m unittest discover -s tests -p test_stage03_torch.py -v
```

第一组为CPU接口／数据／Watcher替身验证；第二组需torch+PEFT并检查真实梯度与adapter恢复。
本机缺少训练依赖，GPU、目标模型processor、真实Minecraft、FP8合并模型加载均需在对应环境验收。
真实验收还应包括无动作反例、错误位置和提前发物品反例、录像完整性、子能力迁移、完整任务以及能力保持。

2026-12-12本地选定回归：66项中62通过、4跳过；语法编译与diff检查通过。
详细边界见`results/stage03_framework_20261212/report.json`。
Windows沙箱的tempfile 0700目录ACL阻止读写，本次测试启动器仅将mkdir mode映射为0777，
并使用`-X utf8`读取旧测试日志；未修改生产文件权限逻辑。Linux CI按正常unittest命令运行。

## 2026-12-15：事实、简化评测与奖励重标

在task中增加`"evaluation": {"builtin": "throw_a_snowball"}`即可使用新模式。
支持原六题的简化规格和额外的`craft_the_crafting_table`、`combat_zombie`示例；
额外场景必须显式声明evaluation，尚未实机验收。僵尸场景是专用实验世界中的类别击杀，
会清除该实验世界的僵尸再生成目标，不能当作指定实体UUID判定或用于共享世界。

新模式的reward配置为`revision/success_reward/failure_reward/components`，不再使用checkpoint_weights。
所有权重仍须显式填写；`components`可以为空，此时只使用终局奖励。
组件形式为`{"name": {"predicate": {...}, "weight": 已确认权重, "mode": "first"或"current"}}`。
first只奖励一次；current允许持续奖励，应自行检查是否会诱导拖延或刷分。

自定义evaluation包含revision、success、progress、metrics、constraints：

```json
{
  "revision": "craft-table-v1",
  "success": {"kind": "delta", "field": "inventory", "item": "crafting_table", "minimum": 1},
  "progress": {
    "materials": {"mode": "ever", "predicate": {"kind": "inventory", "item": "oak_planks", "minimum": 4}}
  },
  "metrics": {"remaining_health": {"field": "health"}},
  "constraints": {}
}
```

数量在这里是任务要求，不是新的训练预算。支持inventory、delta、equipment、block、near、compare，
以及all、any和ever组合；新增可信组件通过`register_component`注册。
缺失数据为unknown，当前结果不会由缺失位置推断为空气。必需传感器不受后端支持时在采集前拒绝，
解析器支持但实际引擎没返回的数据仍为未知；可选进展未知不影响已证实的终局成功。
health不会推断成死亡次数，攻击按键也不会推断成目标受到伤害。

每个episode保存`private/facts.jsonl`、`evaluations.jsonl`、`rewards.jsonl`和冻结的两个spec文件。
事实流tick 0为初始基线，不对应策略动作；之后逐tick记录model/hold/idle执行来源。
外部终止是单独的episode_end记录，不伪造新一帧状态。旧格式没有这些证据时不会自动适配重标。

```sh
python -m actrethink relabel run/episode/private/facts.jsonl \
  run/episode/private/evaluation_spec.json local/new-reward.json --output run/relabel/new-rewards.json
```

重标只允许改reward，不允许改固定evaluation定义；缺少新奖励所需事实时，写出
`valid_for_training=false`、奖励null及缺失原因并报错，不生成伪有效回报。
线上采集遇到必需奖励事实缺失也停止并保留证据，不把兼容标量当作零奖励继续采集。
若只做评测，可显式配置空components及两个终局权重均为0；此时未知成功结果仍能被记录，
回报确定为0，不将它解释成已知成功或失败。
这不是PPO实现，也不能让旧策略轨迹自动满足on-policy要求。

任务结果包含独立的success、progress、completion_time、metrics和termination。
成功率仅对结果已知且非中断／基础设施异常的有效局计算，同时报告有效局数、未知和异常数量；
旧顺序模式与新模式不能混在同一套件。同一任务版本的定义指纹不一致时拒绝复用旧评测缓存。

测试：`python -m unittest discover -s tests -p test_task_facts.py -v`。
本轮仍未运行真实游戏、GPU训练、外部VLM或Fabric客户端。

2026-12-15本轮验收：86项测试中82通过、4因缺依赖跳过，其中新事实／判据／重标测试20项。
详细证据见`results/stage03_task_facts_20261215/report.json`；不代表真实游戏判据已经可靠或模型能力改善。
## 固定规则多轮自训练（2026-12-16）

新入口：

```bash
python -m actrethink self-train configs/stage03/my-self-training.json --output /absolute/path/to/new-run
```

从 `configs/stage03/self-training.template.json` 复制配置。除 pause 下用于关闭墙钟保护的 `wall_seconds: null` 外，其他 `null`、模型路径、服务命令、端口和接纳标准须明确填写；模板不能直接运行。实现设计见 [Stage 03-05](../plan/stage-03-05-fixed-rule-self-training.md)。旧 `round` 命令保持兼容。

- `rounds` 的长度是 SI 轮次数；每项 `collection` 的长度是该轮采集局数。增加任务或不同 seed/repeat 时增加对应 episode，`group` 填真实场景来源组。
- 固定规则自训练允许局中 S2 指导：每局 `collection.config.coordination_config` 指向已有 R2 配置，或设为 `null` 使用独立 S1；验证 episode 同样可独立配置。它与固定课程／配额分开，pause 下仍沿用上文的 tick 时间协议。轮汇总 `collection_s2_calls` 统计实际采集调用，`organization_cost` 单独记录课程组织成本；自动导出的训练上下文保留实际指导。对照实验应保持指导条件一致。
- `dataset.quotas` 分别为每个 task 的 `current` 和 `history` 指定 `samples` 与 `replacement`。第一轮没有历史数据时，历史配额应为零；未来轮次按实验设计填写。配额单位是当前轮监督样本，不是整局。
- `training` 使用现有 LoRA 参数；轮次运行器注入 base_model、train_file、output_dir 和 revision。`training_environment` 显式选择训练 GPU；`service.env` 独立指定推理 GPU。两阶段串行，不抢占或关闭外部服务。
- 服务 `argv`／`env` 中的 `{model}` 替换为该阶段权重路径，不经 shell；直接启动真正的服务器。原 FP8 服务用 `MODEL_PATH`，BF16 服务需在 argv 传 `--model-path {model}`。运行器不自动转换权重或切换后端；SFT 初始权重必须非量化。
- 服务必须提供 `/health` 的 `model_path`、`training_context_export=true`；`health_matches` 可固定后端能力值。启动、轮询、请求、关闭时长全部显式配置。API 与 health 须为同一本地服务。
- `evaluation` 用于验证接纳，显式列出原任务及能力保持场景；`acceptance` 使用现有 minimum/maximum 标准，空配置拒绝启动。最终测试应单独运行 `evaluate`，不能反馈调度。

评测增加逐任务版本指标，例如 `task/throw_a_snowball/snowball-simple-v1/success_rate`、`unknown_count` 和 `valid_episode_count`，可在 acceptance 中分别约束旧能力和判定覆盖率，避免只看整体平均成功率。标准及数值仍由实验配置决定。遇到尚有请求在途的不可复用会话，多轮入口关闭自有服务并在下一局前重新启动，不重采上一局；独立 evaluate 默认仍要求调用方处理服务重启。

数据采用成功轨迹自模仿，任务成功不代表每个操作正确。自动路径只监督 action，保留但不监督 thought；不自动改写指令或删除额外提示。`ExperienceStore` 保存每局筛选结果，所有原始轨迹仍在 episode 目录。

输出包括 `config.json`、`inputs.json`、`journal/`、`experience/`、`round_NNNN/`、`current_model.json`、`status.json`。每轮含计划、原始采集、数据快照、模型、评测与汇总。`training/exposure/*.json` 分进程／恢复调用统计实际训练 forward 曝光与监督 token，`training_metrics.json` 记录优化步数；轮汇总聚合这些记录，不把配额当作实际曝光。

创建 run 根目录的 `STOP` 文件可在阶段边界停止；采集阶段会完成整批 episode 后停止。删除后重新执行同一命令可继续。已完成阶段不会自动重跑；异常阶段需要核实具体产物后：

```bash
python -m actrethink self-train-reconcile /absolute/path/to/run round_0000_train result.json evidence.json
```

`result.json` 是该阶段应返回的完整结果，`evidence.json` 为真实产物绝对路径到 SHA256 的映射。仅对已核实完成的工作进行 reconcile；未完成的训练可先用原配置与显式 resume_from 通过 train 命令恢复，再核对并接入。失败的服务阶段须先核查并关闭自有残留进程；锁和 owner 文件不自动接管。样本不足会留下 shortages.json，不会隐式补采或改配额；若要修改预定义实验规则，应建立新版本运行。

当前仅完成代码与替身验收，未证明真实模型更新可用或任务能力提高。
