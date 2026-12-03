# Stage 02：实时快慢协作基线与实证诊断

2026-12-03 当前R2代码与本周实验复盘见 [按需R2模块设计](stage-02-event-driven-r2-design.md)，涵盖执行证据、plan/failure通信、请求门控、缓存、网络和输出恢复；本文保留总体研究与基线安排。

创建：2026-11-15；更新：2026-11-23。状态：依据导师讨论更新研究与实验计划，本文不代表stage4接入、GPT协作或world model已实现／验收。研究stage与模型checkpoint编号无关。

**当前重点：以stage4为S1、GPT接口为S2，研究实时协作中的通信、信息供给与调用成本，以及world model能否改善这些问题。** 本阶段承接[Stage 01文献计划](stage-01-literature-priorities-and-baselines.md)，后续安排以“和导师讨论后”的结论为准。先取得少量可信轨迹，再确定预测目标与训练方式；world model收益有限也应如实记录。

## 研究定位补充（2026-11-23）

**核心问题：如何让一个通用的反应模型与一个强大的大模型有效协调，实现任务性能与成本之间的权衡。** stage4＋GPT是当前实验载体，Minecraft是验证环境；研究围绕两类模型之间的信息交换、指导落实、调用分配与实时协同展开。性能包含任务表现与响应能力，成本需同时记录API费用、计算与延迟。World model是服务于这一问题的候选机制，其用途和收益需通过对照验证。

此前已搜集和筛选较多相关工作；当前判断是高度贴近这一目标的工作较少。PPA虽有并行规划／执行机制，其技能库执行器、多agent协作与我们的通用反应模型协调目标仍有明显差异。后续按具体机制和实验条件选择参考与对照，不为寻找一个“最接近的系统”而改变研究问题。

论文中可着重阐明这一问题定位与已有工作的差异；“直接近邻较少”是当前文献调研判断，需结合具体比较支撑，不能直接写成无人研究或已证明新颖性。实验应展示不同协调策略下的性能—成本关系，而非只证明加入大模型后成绩提高。

# 暂定重点

看了一下 Optimus-1 感觉经验整合、记忆检索、目标规划已经做得很不错了，长程任务的规划已经很难再改进了？（如果要改进，我认为或许突破口在于optimus-1和MP5这一类的agent通过复杂的模块划分，利用人工先验设计了固定的思考过程，这种方式并不适合泛化；optimus-3使用MoE的架构，或许存在训练复杂的问题），所以我们的重点不应该在于搭建一个规划系统，而在于慢模型已经有某些知识的情况下，如何高效地与快模型协同，重点在于这个过程。还有个重点就是如何应用世界模型到这里面去（这样做的优势在哪？能否针对某个具体的问题？）。

- 关于 bench：我们或许可以直接将解决任务相关的信息提供给 s2，因为我们的重点不在于经验复用和信息检索，而在于快慢系统协同的问题。（仅为个人设想，不一定有道理）

重点：

- 如何使用世界模型补偿s2的观察过时的问题（需要基线证明这个问题确实存在，并且这一项要求我们必须使用 realtime 作为条件）
- 快慢系统的协同问题（需要基线证明确实存在协同困难的问题）：
  - 如何让s2高效、准确地理解当前状况（比如任务完成情况、环境、自身状态、s1当前策略，直接读取游戏 state 感觉也并非不行？），进而提出建议修改s1的行为模式。
  - 如何让s2的建议准确地被s1所理解并应用。
  - 如何设置s2接管的方式和程度，尽可能提高s1的推理效率，降低s1的推理负担。
- 针对我们的研究目的，需要如何选择任务，如何设计测试

关于基线：

- Optimus-1的研究的层次与我们有较大差异，不适合作为基线。
- 目前可能可以尝试 optimus-3（明确为s1/s2领域研究，使用的MoE的架构，通过 layer router 在单个模型上实现动态推理深度，进而实现 s1/s2）；Parallelized Planning-Acting（plan-act 双线执行，虽然不完全算 s1/s2，但实现了 realtime 且有双系统协作的部分，并且能够[纠错](#Parallelized-Planning-Acting-(PPA) "从这点来看可能比近期的 TaskFrame 做得还要好一些，TaskFrame 尚未公开源码")；SPIKE api调用MoE大模型，非realtime，无需训练，可以借鉴trigger；System Switch 游戏类型不同，操作为固定选项，需要改造，不一定适合作为基线。

## 和导师讨论后

- **s1和s2的通信语言**：自然语言、latent、state-action、图片？
- 如今stage4能够很好地根据一个明确的指令执行任务，我们可以将stage4作为s1，然后我们的s2需要使用gpt接口。
- gpt这种强大的通用大模型能力十分强大（比如另一位同学测试过fable+stage4玩天国拯救，fable甚至能够根据游戏过程推理出一个完整的地图，并且在很短的时间内打通关了）；但是大模型推理耗时长，而且成本很高，不适合长期高频调用。因此我们需要用worldmodel来解决s2的时延问题，以及尽可能为s2补齐更多的信息，还可以尝试让world model与s1一同决定何时 trigger s2。当然 world model 的用处是否足够大，还需验证，就算验证出作用不够大也算一种成果。我们通过这种方式，平衡成本和模型能力。

- Optimus-3与我们的研究目标区别较大；PPA可参考其并行与中断机制，但其工作目标与执行器也有明显差异，不将其默认视为直接近邻。

## stage3测试

- combat 尚可，但缺乏战术，不懂得躲避，打末影人容易死；
- 采集和建造等任务缺乏训练和经验；
- instruction 会被最新的 thought 替换，可能导致忘记原本的目标；
- 破坏应该一直按住LB，但容易输出成断断续续的按下，导致一直无法破坏方块（system prompt已经提示了基本的操作，但模型并不总是完全理解/遵循）。

## 精读（baseline candidates）

### Optimus-3

Qwen2.5-VL-7B，实验环境 Minecraft（MineRL）。

- **Dual-Router MoE**: 
  - Task Router(a fine-tuned lightweight Sentence-BERT) selects route for each step
  - layer router aligns reasoning depth
  - **S1: Action**
  - **S2: Planning, Captioning, Embodied QA, Grounding, Reflection**
- **知识增强数据生成（OptimusM4）**：利用合成依赖图、专家模型和环境反馈，从游戏轨迹构造推理数据，减少通用VLM缺乏Minecraft知识造成的幻觉。
- **DGRPO**：同时奖励思考过程和最终答案；规划检查材料依赖与步骤，视觉任务惩罚幻觉，避免只看答案正确而忽略推理错误。
- **Realtime**: 图9报告平均单动作推理低于50ms，满足20Hz控制要求；未展示“S2思考时S1持续行动”的机制（单个模型，应该是没有实现）。
  - without layer router, per-action inference time is about 100~120ms -> during s2 thinking it may not make it realtime
- **Game and Tasks**
  - **Minecraft**
  - **Long-Horizon**：67个多步骤任务，覆盖木、石、铁、金、钻石、红石、护甲7组，从不同出生位置执行。
  - **Open-ended**：随机位置和初始物资，要求先理解背包／环境，再规划并制作木镐、石剑、铁锭、金铲或钻石剑；5任务平均成功率60%，钻石剑35%。另用MineSys2单独测试上述5类S2能力。
- **Insight**: 它主要解决统一模型的能力学习与效率，尚未回答慢建议过时或S1如何落实在线修正；子任务完成的判断靠调用游戏内state得到。

### [**SPIKE**](https://arxiv.org/pdf/2605.18636 "SPIKE: An Adaptive Dual Controller Framework for Cost-Efficient Long-Horizon Game Agents")

- test-time controller allocation without additional agent training(backend: Qwen3.5-397B-A17B/GPT-5.4/Gemini-3.1-pro)
- **Not Realtime**, latency per step: 43.5s(Qwen), 27.9s(GPT), 33.8s(Gemini)
- s2: strategic controller
- s1: reactive controller, not passive with bounded local correction(绕开障碍物/调整位置/换工具), cannot change subgoal; local correction fails -> return to event trigger
- event trigger deliberation
  - $g_t \in \{0,1\}$ selects whether upgrade at $t$:
  - $g_t = \mathbb{I}[(c_t \ge T) \lor (d_t > \tau_v) \lor (z_t \ge \tau_z) \lor (r_t \ge \tau_r \land z_t \ge \tau_{rz}) \lor (\ell_t \ge \tau_\ell)]. \quad (3)$
  - **$c_t$**: 自上次战略调用以来经过的反应式步数, **周期性刷新**
  - **$d_t$**: 视觉不连续度. $d_t = 1 - \cos(\phi(v_t), \phi(v_{t-1}))$，相邻两帧截图的视觉特征余弦距离超过阈值 $\tau_v$ 触发. 画面突然变化（切场景、菜单弹出、视角跳变）后，原战略提案的前提可能失效，计划变"过时"
  - **$z_t$**: 进度停滞计数. 基于 runner 反馈的确定性进度计数器 $q_t$，$\Delta_t = q_t - q_{t-1}$；$\Delta_t > 0$ 时 $z_t = 0$，否则 $z_t = z_{t-1}+1$；$z_t \ge \tau_z$ 触发. 连续多步任务进度没有推进，说明局部执行陷入僵局
  - **$r_t$**: 行为重复度. 统计最近 $W$ 个动作内的行为循环；需与停滞同时满足（$r_t \ge \tau_r \land z_t \ge \tau_{rz}$）才触发. 反复执行相似动作且没有进展——单独重复不触发，避免对无害重复过度反应
- hierachical memory: 
  - State-Action Memory Bank (SA-MB): a low-latency local action prior for Reactive execution
  - State-Action Knowledge Graph (SA-KG): a strategic evidence graph for checking and replanning(optimus-1 has a similiar mechanism)
- games:
  - **STARDOJO 2d open-world**: farming, crafting, exploration, combat, social (no game state api, watching screen directly)
  - **Red Dead Redemption 2 (RDR2)**: 3D open-world; 13 navigation/following/search/protection/combat tasks. SR 56.4±7.7% vs. CRADLE 43.6±7.7%; tokens/step 3.4k vs. 6.6k, latency/step 54.1s vs. 102.2s.
- Insight: maybe our world model can also serve as some kind of trigger? 

### Parallelized Planning-Acting (PPA)

- backend: Qwen-Plus(2.5); Qwen-VL-Plus for multimodal experiments
- **Realtime**
- **Planning thread**: system/task prompt + latest self observation + team chat + current action -> `{skill: func(args), interrupt: true/false, reason: ...}`
  - observations mainly **structured game state**: health, hunger, position, equipment, inventory, nearby blocks/entities/players; teammates' latest observations available through shared memory
  - repeated planning cycles; no fixed wall-clock planning interval specified
- **Acting thread**: Mineflayer **skill library**, **not another reasoning model**; navigation, mining, crafting, smelting, combat, communication; DAG of prerequisite materials/tools, automatically resolve dependencies for item collection
- **Dual threads + interruptible execution**: single-slot action buffer; newest pending action overwrites the previous pending one. LLM judges whether the new action has higher priority -> interrupt current skill and switch; otherwise finish current skill, then fetch the pending action
- Centralized memory: continuously updated observations, team chat, action history; observation summaries shared after planning, explicit chat actions during execution
- **Game and tasks**: Minecraft Java 1.19.4; multi-agent cooperation/competition
  - Resource collection: 3-agent vs. single-agent collection
  - Boss combat: teams of 3/5/10
  - **PvP**: 2v2 and 3v3; parallelized vs. serialized, including switching targets and prioritizing healing
- Results: diamond armor collection 13.7min (3 agents) vs. 28.3min (1 agent); Ender Dragon SR 0%/41.7%/91.7% for 3/5/10 agents. team-size effects; parallel-vs-serial comparisons in Fig. 3–4, with the serial ablation also disabling interruption.
- **Insight**: useful reference for continuing execution during slow planning and replacing pending commands without a backlog; skill duration can hide planning latency. Structured state + autonomous skill APIs differ substantially from our visual keyboard/mouse S1; latest-buffer replacement alone does not validate whether a returned plan still fits the current situation.

### System Switch

**组件。** Freedoom2/doomLaya提供符号状态和可选命令；typed actor（如Laya）输出命令/武器选择及置信度；gate读取近期执行；慢侧在线使用Qwen3.6视觉reasoner；低层executor将高层命令落实为按钮，并报告执行状态。离线thinker评测只用文本，在线才加入截图。

```mermaid
flowchart LR
    E[游戏与执行反馈] --> O[状态与可选命令]
    O --> S1[S1 typed actor]
    S1 --> C[命令选择]
    C --> X[低层 executor]
    X --> E
    O --> G[事件 gate]
    S1 --> G
    G -->|触发且无在途请求| S2[S2 视觉 reasoner]
    S2 -->|switch 覆盖命令| C
    S2 -.->|advise 注入 thought| S1
```

**一轮怎样运行：**

1. 每0.5秒游戏时间请求决策，输入为游戏内部读出的结构化字段（状态）和固定给出两道多选题：
   - command 题：选项固定为 7 个——attack（打可见敌人）、collect（捡物品）、open door（开门）、go to exit（去出口）、retreat（撤退）、explore（探索）、wait（等待）。
   - weapon 题：选武器。；actor照常回答，executor继续把命令变成操作。
2. gate检查低置信、停滞、不可执行、命令循环、缺乏新区域等信号，并结合在途请求/活动计划/冷却限制。
3. 触发时，将截图、状态、候选命令、历史和先前thought发给S2；S2生成thought与命令。等待期间游戏和快执行继续，不暂停等它。
4. doomLaya 的执行器是规则**代码**：给定一个意图（上面的7个选项之一），不读取模型思考，它内部做目标选择 + 移动/转向/开火。
5. S2返回后的控制方式，有如下几种变体：
   - `advise`：thought 追加进 actor 状态，不覆盖。失败——训练过的 actor 无视建议。
   - `switch`：覆盖命令
   - `commit`：延长计划执行，直到完成、不可行、受伤或到达45s上限（原本为1s）
   - `rule control`：同门、同 commit，但用固定 explore 代替思考。覆盖和开门与 thinker 变体持平，但死得更多——说明闭环收益主要来自"承诺去探索"，thinker 的贡献是存活。[论文§4](https://arxiv.org/html/2610.09683v1#S4)

**源码与时间边界。** [switch.py固定提交](https://github.com/dexmac221/system-switch/blob/ef51f89c198a0a947b56f2da89c135292937cfc5/src/switch.py)中，`predict/gate/think`承担上述协调；计划计时从结果到达开始，不代表旧观测仍有效。底层ViZDoom虽为同步API，harness持续按实时时钟推进，不能等同于我们推理时暂停的step闭环。

**与我们最相关的部分：** 何时介入、给建议还是覆盖、如何让修正持续执行。

**Insight**: 改造为baseline -> 可以将s1和低层executor直接替换为我们的qwen。主要就是应用它的gate。射击游戏改为Minecraft。

## 当前方案：stage4执行、GPT指导、world model辅助协作

目标是在任务表现、响应速度和调用成本之间取得更好的平衡。stage4执行明确指令的能力来自导师讨论中的反馈，仍需在本项目任务与实时协议下验收；同学的其他游戏案例作为方向参考，不记为本项目实验结果。

| 组件 | 职责 | 待验证问题 |
| --- | --- | --- |
| **S1：stage4** | 根据最新画面、最终目标和S2的当前指导持续执行，保留局部反应能力 | 能执行哪些粒度的指令？延迟与动作覆盖是否满足实时任务？ |
| **S2：GPT接口** | 理解任务与执行历史，安排子目标、诊断困难、修订策略 | 怎样供给信息、怎样表达指导，才能让S1落实？需要多久调用一次？ |
| **World model：候选辅助模块** | 根据已有观察与执行行为补充信息、预测变化，并可与S1共同判断是否调用S2 | 相比无预测、最新观察再检查及简单触发规则，收益是否足以覆盖自身成本？ |

**通信语言是待研究变量。** 先用自然语言短指令建立可解释的参照，再按失败比较state-action摘要或图片／示例。latent通信需要可访问的模型接口与对齐方式，不能默认GPT API支持直接交换内部latent，也不预先承诺训练该接口。两方向分别考虑：S1→S2怎样报告实际执行与困难，S2→S1怎样给出可执行的指导。

S1输入中分开保留最终目标、当前子目标／策略与自身thought；新协作协议不再用thought覆盖最终目标。此为待实现设计，旧runner与历史结果保留原语义。S1显式思考先按stage4实际接口固定，开关思考仅在有需要时做消融，不再作为两条主方案的分界。

World model保留三种可独立检验的用途：**信息补全、延迟补偿、辅助trigger**。预测对象可以是决策相关事件、可见状态或视觉表征，由实际困难决定；预测需考虑S1仍在执行，不能使用尚未发生的真实动作或未来状态作为在线输入。训练数据可从首批运行积累，不必等所有基线完成；先验证简单原型，避免同时训练通信、预测和gate而无法解释收益。

## 两条测试线：共同框架协作诊断与相关机制对照

### 主线：stage4＋GPT的共同框架

复用Minecraft v2动作adapter、MCU任务与已有记录／录像设施，先核对stage4权重、提示与服务兼容性；不假定旧stage3 BF16服务和参数可以直接沿用。GPT具体模型、版本、推理配置、图像输入与费用口径在运行前确定并随run冻结。以下R编号为修订后的实验配置；已有run若使用旧定义，保留原配置，不能按新定义重命名或混合汇总。

| 编号 | 配置 | 首先回答的问题 |
| --- | --- | --- |
| **R0** | stage4独立执行，无S2、无world model | 在选定任务上，执行能力与实时吞吐的边界是什么？ |
| **R1** | R0＋开始时一次GPT目标分解／策略 | 一次性高质量指导能改善多少？ |
| **R2** | stage4＋固定周期GPT在线指导，无world model | 持续观察与修订是否有用？帮助是否落实，成本与过时问题在哪里？ |
| **R3** | R2＋world model信息补全或延迟补偿，保持相同调用规则 | 在相同S2调用条件下，预测／补全能否改善指导与执行？两种用途分开消融 |
| **R4** | stage4＋GPT，比较简单规则、S1求助、S1＋world model触发 | 在匹配调用预算下，能否减少无效调用、漏掉的困难和恢复延迟？ |

先做R0–R2；R3／R4根据轨迹中的具体问题选择小规模验证，不一次跑完整矩阵。R3需与“返回后读取最新观察再检查”比较，并计入再检查成本；R4先使用与R2相同的信息接口，避免将触发与输入变化混在一起。

首轮通信参照为“最终目标＋当前执行重点＋短策略＋预期进展”。先用人工明确指令诊断S1能否执行，再用GPT指导闭环；人工帮助单列，不算自动协作成绩。任务知识／操作说明可显式提供给GPT，以减少检索因素，但需冻结同一资料，并为R0提供相同可用知识；不提供本局未来轨迹或答案证据。

**信息权限单独定义。** 纯视觉输入为基础条件；若结构化游戏state能帮助区分“信息不足”与“推理／协作失败”，允许设置额外诊断组，列明字段及可见范围，并对比较组保持一致。真实state、模型估计和world model预测分别记录，不能将特权state组的收益归因于预测能力。

### 对照线：按研究问题选择相关机制

- **PPA作为部分机制参考。** 按需要核对并行规划、单槽缓冲和中断机制；原生短测仅用于理解这些机制，不把其多agent技能系统的目标等同于通用反应模型与强大大模型的协调。
- 原生PPA使用结构化状态、Mineflayer技能库及多agent协作；原生表现单表记录。将快执行侧换成stage4、慢侧换成GPT后属于机制适配，需保留／说明并行与中断规则，并标明与原实现的差异，不能直接引用其论文成绩作为共同框架基线。
- 共同框架中先比较固定周期指导与PPA式更新／中断；SPIKE／System Switch的trigger仅在研究调用分配时选择性适配。缺失的状态／置信度信号需明确处理，简化方案标为inspired。
- Optimus-3保留作能力与效率背景；Optimus-1／JARVIS-1不再作为默认安装与验收顺序。原生系统安装受阻时记录具体问题，继续主线通信与实时测试。

共同框架比较固定S1、S2、任务、信息／动作权限和预算，只改变待研究机制。原生环境独立安装；运行保存源码commit、模型revision、依赖、任务和命令，不覆盖既有MCU／MineStudio环境。

## 实时实验的最小协议

2026-11-23工程更新：现有Minecraft单模型runner已接入realtime流水线，环境逐tick推进、当前动作与下一次推理重叠，默认空档释放按键；暂停版通过`--time-mode synchronous`保留。CPU模拟验证与真实验收边界见[scripts/B0_RUNNING.md](../scripts/B0_RUNNING.md)。stage4／GPT／world model尚未接入，真实Minecraft与模型闭环仍待验收。

- 环境由唯一控制线程按20Hz推进；先核对stage4动作块的时长和解析协议，再按tick执行。S1串行单请求，从最新可用画面发起推理，不积压旧请求；记录生成动作与实际执行tick的对应关系。
- 动作块耗尽后的默认行为先在短验收中确定并冻结。释放按键与有限时长延续可能显著影响挖掘等长按任务，需诊断后选共同配置；相机／滚轮增量不能无界重复。旧v2或stage3测试通过不代表stage4动作覆盖已达标。
- R2先以每5秒环境进展时间检查一次作为起点，最多一个在途GPT请求，忙则跳过；首次在线请求在5秒时发出。周期根据测得延迟与费用调整时新建配置，不能逐局随意改变；R4另记触发原因、跳过次数、冷却与预算上限。
- GPT初始输入可采用最近10秒、最多8张均匀采样截图、实际动作摘要、目标／策略和可选S1报告；这是待校准起点。记录快照截止时间、请求开始／返回、建议应用时间，防止把过时观察误当当前状态。
- S2返回完整短策略，在下一次S1请求前应用；始终保留最终目标。记录策略版本、来源观察、适用条件和是否被S1实际使用。PPA式中断另作对照，在tick边界替换动作并记录丢弃部分。
- World model预测注明起始观察、已知动作、预测时刻与不确定性；实际后续状态只用于事后评估。若使用预测的未来动作，标记为模型假设，不与真实执行混淆。
- 记录实际tick/s、游戏时间／墙钟比、S1／S2／world model延迟及动作覆盖。排除startup、reset和录像编码后，短验收以平均至少19 ticks/s为目标；吞吐不足单独报告，不通过放慢游戏掩盖延迟。
- 首先使用实测GPT延迟。后续延迟压力测试只增加结果释放等待；超过目标延迟时按实际值报告。R1预规划时间与费用单列，任务计时从环境推进开始。

stage4服务参数、上下文长度、显式思考与采样设置先独立校准，再在各组固定；旧stage3的135／35图或强制思考参数不直接作为stage4默认值。S2并行不解决S1自身动作生成不足，必须同时看动作空档和任务进展。

## 首批任务与执行顺序

### 先验收执行与通信，再选择协作诊断任务

先从现有MCU配置取少量任务，核对stage4接入和明确指令执行；这些小任务用于诊断控制与接口，不要求全部进入后续GPT／world model矩阵。

| 候选任务 | 诊断用途 | 验收关注 |
| --- | --- | --- |
| `collect_dirt` | 持续挖掘、长按与目标保持 | 原配置预给64 dirt；检查新增获取与地形变化，不用已有物品判完成 |
| `mine_iron_ore` | 目标定位、工具与持续操作 | 核对初始矿石、工具和新增采集 |
| `explore_chest` | 接近、转向与交互 | 以打开UI的证据区分“接近”与“完成交互” |
| `make_fire_with_flint_and_steel` | 单次交互与及时停止 | 火焰出现后是否仍错误重复操作 |

协作诊断再从已有任务或单列dev场景中选2–3类：**搜索／绕行、有限步骤采集制作、需要及时调整的动态场景**。分别观察S2能否补知识／修正路线、推进阶段，以及指导是否因环境变化过时。动态场景可含战斗，但需先确认S1基本控制能力；不沿用“战斗全部排除”的限制，也不预设战斗一定最能体现收益。制作任务先验收GUI，避免把接口失败归因于协作。

每个新任务先seed0确认初始化与日志，再做seeds 0／1／2、各1次探索性配对。短接口测试可用60秒环境预算、120秒控制墙钟上限；多步骤任务单独设定足够预算并在组间一致。startup、reset、录像另设期限；不能用短任务统一预算截断长规划后宣称方法无效。

### 按可解释结果逐步交付

- [ ] **A：stage4接口与实时验收。** 明确权重／服务／动作／思考配置，得到同一简单任务的暂停与实时轨迹；检查视频、长按、动作空档、目标保留及模拟GPT等待期间的环境推进。
- [ ] **B：通信与GPT帮助诊断。** 对少量轨迹比较人工明确指导与GPT指导，确认S1可执行的指令粒度；测GPT时延、token、费用，先跑通自然语言接口，再决定是否比较图片或state-action。
- [ ] **C：小规模R0／R1／R2。** 在2–3个诊断任务、各3 seeds取得配对结果；分析在线帮助的收益与成本，记录建议正确却未落实、信息不足、过时和执行能力不足等情况。
- [ ] **D：PPA机制对照。** 在共同框架比较更新／中断策略；原生短测按需要交错进行，单列技能和状态权限，不让完整系统复现阻塞主线。
- [ ] **E：world model最小原型。** 从C的轨迹选择信息补全或延迟补偿之一，积累“当前证据＋执行行为＋后续状态／事件”样本，做R3及无预测／最新观察再检查对照；训练与评测按episode／场景隔离。
- [ ] **F：调用分配与成本曲线。** 比较固定周期、简单事件规则、S1求助及S1＋world model触发，匹配调用预算并报告实际总成本；需要时再组合已单独验证的预测与触发模块。

每项完成即分析。S1执行不了正确指令时先定位能力／动作接口；GPT看不清状况时先比较输入证据；指导正确但未落实时先比较通信方式；建议过时才检验预测补偿；大量冗余调用则检验trigger。无需等全部问题都出现，也不强求world model在每类任务上有收益。

## 结果记录、分析与下一步决策

每局保存原始视频、时间对齐的画面与实际动作、S1原输出、GPT完整请求／回复、指导版本、时间戳和任务／模型／提示哈希；额外保存world model输入、预测和事后真实结果。运行先落本地磁盘，服务释放后再有界归档；既有存储和录像修复的真实验收仍需单独确认。

| 类别 | 最小记录 |
| --- | --- |
| 表现 | MCU六维原分、人工复核的完成／进展证据；dev任务单列评价依据，无有效评分记缺失 |
| 实时性 | 各模块延迟p50/p95、观察到执行的年龄、tick/s、动作覆盖与空档、S2等待及指导使用延迟 |
| 通信与协作 | 输入形式、指令粒度、建议正确性／实施情况／过时情况、子目标切换、中断与恢复时间 |
| World model | 预测对象／时距、误差与不确定性、补充信息是否正确、对指导和任务结果的影响 |
| 触发 | 请求／完成／使用／跳过次数、原因、漏检与无效调用；人工事件标注仅供事后评估 |
| 成本 | GPT输入输出及可见推理token、实际API费用、S1／world model运行开销、训练成本单列、预规划与再检查成本 |
| 失败 | 初始化／接口／控制／知识／信息不足／指导错误／忽略指导／过时／预测错误／基础设施，可多标签并附视频时间点 |

信息权限随配置保存；若提供背包、位置等真实state，注明谁能读取，不能称为纯视觉条件。模型版本、通信格式、资料与预算改变时另建配置；stage3历史观察不直接算stage4能力证据。人工完成标签与MCU分数分别报告，3 seeds只作探索性结果，先展示逐局证据再汇总。

**每次分析回答：发生了什么？实际画面与动作证据是什么？最小可检验解释是什么？下一项最便宜的区分实验是什么？** 结果重点比较任务表现与总成本的关系，而非只看更少调用或更高预测精度。匹配调用预算仍需报告真实token、费用与计算开销。

**World model的价值保持开放。** 信息补全、延迟补偿和trigger应分别与简单替代方法比较；预测准确但不改变决策、误差抵消收益或额外开销过高，均需保留。若只有特定任务或延迟范围有效，限定结论，不将负结果改写为“还需更大模型”。

本轮仅更新计划，未接入stage4／GPT、训练world model或启动后台实验；具体工程与运行另行确定。


### 2026-11-25：R0 推理服务上下文恢复修复

范围：继续使用仓库内原 FP8 server，不改 thought 更新、历史保留策略、时间预算或旧批次结果。

实施计划与验收：
1. 已定位：15 局 HTTP 500 均先遇 KV 溢出，恢复时图像占位符与图像数据数量不一致。
2. 已修复：`_tokenise` 在模板调用前深拷贝消息，阻止 Transformers 原地规范化污染重试输入；`_parse_user_content` 同时接受 OpenAI `image_url` 和 HuggingFace `image` 消息。
3. 已验证：新增重复多图 tokenization 和 warm→overflow→cold 恢复回归，连同已有缓存测试共 51 项 CPU 测试通过。移除模板深拷贝后两项新增测试均失败（负对照）。本机已安装 Transformers＋实际 checkpoint processor 确认存在原地修改，修复后重复双图处理保持消息不变且图像对齐。
4. 尚待：真实 FP8 GPU 服务主动触发 KV 溢出的端到端验收。CPU 测试与 processor 验证不代表 GPU/MTP 性能或真实游戏补测通过。

冷重建后仍装不下的请求沿用已有容量检查，返回 507；不通过无限重试、丢弃思考历史或扩大预算掩盖容量不足。5 局非法动作停止属于独立问题，本次未修改。

后续补测须新建 run，冻结修复后的服务哈希；原 90 局与 ledger 保留，不在旧批次静默混入新服务。操作配置沿用 `scripts/R0_BATCH.md`。


### 2026-11-25：R2 首版工程实现

方案：复用原 FP8 服务、realtime adapter 与批量 supervisor；新增独立 `coordination.py`，将实验参数放在 `configs/r2/`，密钥通过环境变量配置。按每 5 秒环境进展触发，最多一个在途请求，忙则跳过。最近 10 秒最多 8 图＋实际执行输入作为 S2 证据；S2 输出执行重点、短策略、预期进展与适用条件。目标、指导、thought 分离，新策略只在下次 S1 请求使用，不打断现有动作。

实施顺序：配置和协议校验 → 异步协调器与请求留档 → realtime 可选挂接 → 复用 supervisor 冻结输入与恢复 → CPU 调度／闭环回归。R0 原语义保留，R2 与旧 R0 的目标保持差异需在分析中声明；公平归因需补同协议无 S2 对照。

实现及操作见 [R2_RUNNING.md](../scripts/R2_RUNNING.md)。当前仅验证替身闭环和 CPU 回归；真实 GPT、FP8、Minecraft 联合验收及费用核对仍待执行，不自动启动付费批量。无 world model、知识检索或事件触发实现。

R2 首版验收：5 项协调／替身闭环、12 项既有 realtime、14 项共享调度回归通过（共 31 项）。覆盖固定周期、忙时跳过、调用上限、多图采样、超时降级、非法建议、跨局隔离、目标与 thought 分离及 R2 profile 复用。此计数为 CPU 验证，不是实际任务或 GPT 成功率。

2026-11-25 挖掘诊断：新增可选 `idle_hold_ticks=1`（50ms）短空档延续，默认仍释放；仅延续上一有效动作持续按键，不重放相机、滚轮或背包切换。13 项 realtime＋14 项 suite 回归通过。原 simple30 筛出 6 项×3 seeds，新目录后台补测已启动，尚无完成结论；路径及配置见 scripts/R0_BATCH.md。本批包含原 FP8 上下文恢复修复，比较时注明条件差异。

2026-11-26 R2真实小批次验收：按用户配置使用 deepseek-flash（不是GPT），原FP8＋Minecraft，采泥／采木／打僵尸各seed1、60秒、hold1，共3局正常完成、录像完整、运行错误0。每局4次S2提交，3条指导均在后续实际动作请求中使用；总9条指导返回耗时9.59–15.04秒，期间环境持续推进，约19.98–19.99tick/s。每局结束另有1条在途请求弃用，远端可能仍计费；已收到响应合计411205 token，实际费用未知。此为接口／协作闭环验收，跳过评分，不能宣称任务成功或协作增益。证据 results/r2_smoke3_20261126/verification.json；原结果位于 D:/ActRethink-runtime/runs/r2-smoke3-20261126_181534。


### 2026-11-26：R2 固定 system 前缀与动态控制消息

问题证据：首个真实三任务批次有 13 次 `system_prompt_changed`，S2 指导与 S1 thought 拼在 system 内，使更新时同时丢弃 KV/MTP/GDN 和显式历史。缓存失效不是单纯多算几个 token，还会改变可见历史。

计划与落实：
1. 已实现 `fixed_system_v2`：system 固定操作规则、最终目标与指导解释协议，单局内不随指导或 thought 改变。每轮 user 的 text 控制字段包含完整最新指导、版本与 S1 thought，与截图一起发送；最终目标仅在 system 中固定。
2. 最新指导明确替代旧版本，不修改已有历史或 KV；每轮重发完整当前指导，避免稀疏历史压缩后失去指导。原 FP8 server 已完整保留 user text，热路径只 prefill 当前 user 消息，无需改后端缓存实现。
3. 新配置 `s1_context_protocol` 已加入 R2 配置并随批次冻结。当前配置选 v2；旧文件缺字段仍按 `dynamic_system_v1` 解释。R0 不变；不得在旧 run 中切协议 resume，也不覆盖已有三局结果。
4. CPU 验收：针对固定 system、策略替换、warm→cold 后最新控制文本、真实 realtime 消息组成的测试通过；相关 realtime/suite/原服务回归合计 85 项通过。未执行新付费 API 或 GPU 性能测试。
5. 后续 GPU 对照：固定相同截图／动作／指导文本及其到达轮次，对比 v1/v2 的 system_prompt_changed 次数、保留历史、cold_start、重算 token、prefill 延迟及 p50/p95。v2 在单局 system 不变时，该原因的 reset 应为 0；容量和 thought 边界触发的 reasoning_reprefill 单列，不宣称缓存永不重建。两协议看到的历史不同，不能把闭环表现差异全部解释成缓存速度。
6. 再进行少量真实任务复验，确认指导理解、任务进展、tick/s 和费用。每轮重复指导会增加输入 token；需要用实际测量评估收益，再考虑增量指导或更换窗口策略，不一次改变所有因素。

源码：`eval/minecraft/coordination.py::s1_context` 与 realtime 消息构造。详细运行协议见 `scripts/R2_RUNNING.md`。


### 2026-11-26：v1/v2 原 FP8 GPU 固定轨迹对照

已完成：RTX5090 D v2 / GPU0，仓库原服务与执行器、同一权重、8192上下文；回放首批采泥轨迹每4轮抽样共67轮，采用v1→v2→v2→v1，每协议134轮。截图、指导／thought更新和历史动作回复完全相同。为固定回复，诊断器用真实GPU prefill将已录制assistant token写入缓存，替代自由采样；没有运行自回归/MTP decode，因此结果仅说明prefill／缓存行为，不是端到端时延、实时游戏成绩或正式服务吞吐。没有新增S2 API调用。

| 指标 | dynamic_system_v1 | fixed_system_v2 |
| --- | ---: | ---: |
| system_prompt_changed重置 | 8 | 0 |
| 容量／思考边界reasoning_reprefill重置 | 28 | 54 |
| cold turn | 36 | 56 |
| prefill token总数 | 179510 | 290832 |
| prefill p50 / p95（ms） | 83.68 / 294.55 | 129.32 / 356.48 |

总token计全部轮；延迟剔除每遍首个冷启动轮，三轮内核预热不计。结论：v2消除指导更新清空历史，但本轨迹prefill token增加约62%，p50增加约55%。两协议历史保留不同，v2每轮重复控制文本也增加输入，不能将结果称为缓存加速。需要进一步区分动态文本长度和保留历史的贡献；先测有界历史／同历史对照，再决定是否引入按版本增量指导（后者必须处理容量重建后指导仍可见），不要直接改默认窗口来追求数字。

证据：`results/prefix_ab_20261126/`；完整原始输入与四遍逐轮记录在 `D:/ActRethink-runtime/runs/prefix-ab-20261126-v1v2-attempt2`。首个诊断尝试在GPU加载前因冻结prompt路径错误退出，目录保留；修正读取路径后本次成功，不改旧游戏结果。


### 2026-11-26：按用户修订为分段控制上下文

当前协议改为 `segmented_control_v3`：首轮 S→[C1+I1]→A1；指导未变时 S→[C1+I1]→A1→I2→A2；新指导到来后重置旧段，S→[C2+I3]→A3。当前S1输入不含指导版本，也不额外重复最新thought；本段内模型原生thought仍可作为历史保留，切段丢弃旧段thought。内容相同但请求编号不同的指导不会切段。

实现：SegmentContext对完整指导做稳定序列化比较，只在段首输出控制文本；新段在下一次S1 HTTP前串行/reset，在推理线程执行，不阻塞20Hz环境。为保证原服务reasoning_reprefill清理历史后指导仍可见，服务端单独保存当前段控制锚点，只在冷重建且保留历史已失去锚点时补一次；API/session reset同时清除锚点。原R0与旧v1/v2协议不变。

缓存语义：段内复用；切段暂时完整重置KV/MTP/GDN并重算S，不声称跨段保留S的计算状态。要只保留S的KV，还必须正确恢复相应GDN/MTP/位置状态，需独立实现与验收。本次先保证用户指定的逻辑上下文，不复用含旧指导因果信息的状态。

指导版本仅保留为日志关联编号，不输入S1，用来关联请求、指导采纳和执行动作，不承担模型推理功能。协议改变新建run，旧结果保留。CPU三轮消息、指导去重、冷重建锚点、会话清理、异步切段与原回归验证通过；真实GPU与付费S2复验尚未执行。

2026-11-26 清理：按用户要求删除 fixed_system_v2 的消息构造、配置选项、专属测试及 fp8_prefix_replay 诊断器；保留 segmented_control_v3 和历史 v1。旧对照结果与 results/prefix_ab_20261126/driver_used.py 作为证据保留，不作为运行入口。清理后36项相关CPU回归通过。


### 2026-11-26：v1／分段／分段system快照三组GPU对照

同一首批采泥轨迹，每4轮取样67轮，三组按A/B/C/C/B/A各两遍134轮。原FP8执行器、相同截图／历史回复／指导到达轮；无付费S2调用或真实游戏。本次为GPU prefill-only诊断，不是端到端生成时延。

| 指标 | v1动态system | 分段v3 | 分段＋system快照 |
| --- | ---: | ---: | ---: |
| 重算prefill token | 179510 | 178160 | 130280 |
| prefill p50 ms | 84.72 | 84.52 | 83.66 |
| prefill p95 ms | 295.89 | 303.32 | 119.59 |

分段本身与v1基本持平；system快照减少约26.9%重算token，相比分段p95下降约60.6%，p50变化很小。延迟不计每遍首轮，计入split prefill和快照复制；固定回复的teacher prefill不计。容量／thought重建30次在分段两组一致，快照也可复用在这些冷重建上，收益不能全部归因于指导切段。

实现为独立system_prefix_cache.py，原FP8服务通过SYSTEM_PREFIX_CACHE=1显式启用，默认关闭。完整保存和原位恢复KV、GDN、MTP及游标，不通过仅截短KV假装复用。快照仅一条且匹配实际system token；进程重启丢失。第一次数值验证发现遗漏MTP图输入缓冲区，补齐后重新测量。两组GPU输入下，恢复与独立重算split-system路径的logits、实际MTP生成token及权威KV/GDN/MTP状态逐位一致（eager prefill提案控制为确定性，decode保留原路径）；不宣称与原unsplit路径逐位一致。新增快照CPU回归及51项原服务回归通过。尚未验收新开关下真实S2＋Minecraft整局，显存快照开销未单独量化。

证据：results/prefix_segments_20261126；完整逐轮记录在D:/ActRethink-runtime/runs/prefix-segments-20261126-compare-attempt3。操作及显式开启配置见scripts/R2_RUNNING.md。


### 2026-11-26：system跨段复用设为默认

按用户要求取消SYSTEM_PREFIX_CACHE开关，原非流式FP8前向默认使用SystemPrefixCache，删除有／无缓存的条件分支和smoke3.system-prefix专属配置。仍保存命中／节省token／实际重算token的观测字段，health报告single_entry策略，不再报告enabled开关。沿用普通R2配置启动新run。

相关55项CPU回归通过。新增真实原FP8 HTTP＋MTP验收：同一system三段，每段两请求，共6次200响应；段2／3首次请求均命中system快照（每次复用56个system token），每段首轮历史计数均0，确认复用S且清理旧段历史。一次诊断因原请求日志未输出命中字段无法完成断言（6次推理已成功），补齐日志后重跑通过；两次数据均保留。新增证据results/prefix_default_20261126/verification.json。服务已清理，不调用付费S2、未运行新的Minecraft整局，因此不把接口验收称为游戏收益或覆盖所有输入。

2026-11-26 段内指导缓存：原FP8非流式默认扩展一条system＋段首指导文本快照，截止首枚vision_start之前；同段冷重建命中，换指导仅复用system。不缓存截图或thought，不改变历史策略。57项CPU回归、四请求真实HTTP/MTP验收通过（额外节省41/42诊断token），见results/control_prefix_20261126；完整游戏性能、额外显存和旧计算数值等价仍未验收。

2026-11-26 职责解耦：引入通用persistent_user_prefix_v1请求元数据，段生命周期仍在协调层，runtime组装原子切段请求，服务端不再解析segment_guidance。缓存与冷重建保持通用前缀状态，能力通过health协商；普通无元数据请求不变。93项CPU＋四请求真实FP8 HTTP/MTP及错误声明400验收通过，见results/context_contract_20261126，非完整游戏验收。操作和接口见scripts/R2_RUNNING.md。

2026-11-27 轨迹可视化：独立review_video导出器复用原始完整录像，在左栏显示已返回S2指导/可见推理与S1 thought，右上游戏、右下原六片/实际四tick。标注按tick和monotonic对齐，真实样例1262帧完整解码，23项回归通过；不作为任务评分。批量配置启用采集后额外导出，不覆盖原视频，细节见scripts/R2_RUNNING.md。

2026-11-27 单局视频与协议验证：按用户确认S2改为三字段focus/strategy/expected_progress；执行四tick显示通用键鼠符号，后端映射与渲染解耦。新的60秒采泥局接纳2条中文指导且后续执行请求使用，两类录像1261帧均完整，见results/review1_20261127。期间发现prompt/校验器字段不一致，失败与中止记录保留；不宣称任务成功或稳定协作收益。

2026-11-27 展示与通信修正：S2业务字段／建议字段中文化，取消固定字段校验、保留非空回复检查；输入历史为通用按键和鼠标，快捷栏状态不再误标数字键。视频不再默认展示供应商原生英文reasoning_content，原文仍在日志。27项CPU回归通过，旧采泥重渲染1261帧通过；新prompt完整游戏和实际费用未因此验收。

2026-11-27 信息权限收紧：按用户要求S1/S2仅用屏幕和按键/鼠标输入（另有任务与通信文本），删除S2快捷栏状态字段。通用输入只允许keys/mouse/wheel；四tick输入直接在执行边界记录，不从引擎状态反推。50项CPU回归通过，实际新链路尚待实机验收，旧结果不改。

2026-11-27 已按用户授权后台启动simple30 R2（当前seed1，共30局），入口和路径见results/r2_simple30_20261127/launch.json。启动发现强制JSON模式与当前请求不兼容，旧批次停止保留；移除该参数并通过同请求真实API及9项CPU验证后新目录重启。原FP8、60秒、评分跳过，后续以status和ledger核对结果，不预先宣称完成。

2026-11-27 R2队列修复：第17项初始化故障后目录归档PermissionError使调度器退出；修复有界归档重试及永久受阻时继续下一任务，17项回归通过。原模型/任务/prompt及冻结输入一致，备份16局ledger，从剩余14局后台续跑，详见results/r2_simple30_recovery_20261127/report.json。
