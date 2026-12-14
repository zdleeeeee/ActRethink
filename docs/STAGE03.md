# Stage 03：使用与实现边界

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

复制`configs/stage03/collection.template.json`到本地配置并填写所有null。
这些null是待确认实验设置，不是可运行默认预算。`game_ticks`是正式20Hz环境tick预算，
`preparation_ticks`是场景未就绪时允许额外等待的tick，`wall_seconds`从ready后计。
`settle_ticks`使用现有adapter初始化语义。不会继承Watcher原有1000步／60步固定值。

```sh
python -m actrethink collect local/collection.json --output run/stage03/new-episode
```

使用已有MODEL_API_URL、MODEL_PATH等运行约定，连接独占会话的已启动S1服务。
必须重启更新后的原FP8服务并使用`reasoning_reprefill`，或更新后的BF16服务；
health需声明`training_context_export=true`。通过`expected_model`可检查服务实际checkpoint路径。
框架不会启动、抢占或关闭其他实验的模型服务。若报告`session_reusable=false`，必须先恢复自有服务，不能继续复用会话。

采集调用已有realtime控制器。`coordination_config`指向现有R2配置即可沿用局中S2；
null表示独立S1采集。R2的20秒机制、16图证据和动作映射未修改。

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
