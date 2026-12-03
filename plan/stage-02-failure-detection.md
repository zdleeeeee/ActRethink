# Stage 02：失败监测与按需 S2 协调

当前工程实现、模块数据流和本周验证边界统一见 [按需R2设计与复盘](stage-02-event-driven-r2-design.md)；本文继续保留失败检测文献与候选机制分析。

2026-12-03 更新：在线S2只接收执行边界截图与实际逐tick输入，不发送S1原始六片提案和决策截图，不合并操作；证据预算不足时缩短最近连续窗口。新增S1阶段完成报告，由S2核实后推进plan；正常指导通常10至30字，failure时才增加必要细节。新增两类自定义复合任务及18局配置（3任务×2seed×3条件），用于区分提示遵循、阶段判断、困难求助和操作能力；CPU回归不能替代实机判断，未启动新GPU测试或旧批次恢复。

2026-12-03 修正：两项simple任务明确静态初始物资与定量完成条件，自定义采木→木板→工作台任务单独标注；MCU普通源码纳入主仓库工作区，来源见MCU/UPSTREAM.md。S2在第一帧独立初始化任务步骤，随后按需触发，S1异步执行。失败去重释放、每问题有界尝试、错误脱敏分类；稀疏thought容量不足继续裁剪。新批次路径简化，旧结果不改。78项Linux CPU回归通过（results/r2_fixes_20261203/cpu_regression.json）；本轮未执行网络或GPU实机验收，不能宣称原URLError底层原因已解决。

2026-11-30 工程实现：已新增 thought 显式求助、纯屏幕／实际输入规则、后台连续 JPEG 环形缓存、分类证据选择、按需门控及三条件配对调度。服务端未增加业务逻辑。配置和操作见 [failure_v1](../configs/r2/failure_v1/README.md)。首轮为六任务×seed1/2×无S2／周期／按需，共36局，每局180秒；先独立验收，后进入正式批次。CPU及回放证据保存 results/r2_failure_v1_20261130；实机验收和实验状态以运行目录为准，不将代码完成解释为协作收益已验证。

更新：2026-11-30。用途：从失败监测、按需取证与推理成本出发重新设计S1／coordinator／S2协作，不以现有R2实现为设计约束。本轮分析用户筛选的 `references/detection/` 五篇PDF，并核对SPIKE、System Switch、ReDAct。论文事实、源码核对和我们的候选方案分别标注；机器人策略不能直接等同于通用游戏S1。

## 1. 当前问题与研究边界

**S1与coordinator在执行中监测failure／执行困难，按具体情况触发S2；不按固定周期向S2传截图、要求它持续检查或给指导。** coordinator可以持续处理本地观察，采集频率与S2调用时机是两回事。因此重点是：

- 如何辨别failure cases，以及执行偏离、即将失败、正常阶段切换。
- S1如何向S2发起request；发起request之后S1该怎么做：等待、继续操作，还是调整局部行为？
- 如果S1／coordinator不具备合理发起S2的能力，可以训练。
- 我们的coordinator（World Model）能否同时充当failure detector与request gate，利用预测能力决定何时求助？
- 对识别不出物体的问题，如场景中的铁矿或物品栏图标：可以尝试S2提供标注图等识别引导，也可能需要训练S1。需区分能力、指令与信息不足。
- 识别出failure之后，先明确要S2回答什么，再选择证据。鼠标错过物品可能涉及物品／格子识别、鼠标移动幅度或定位误差，需连续画面与细动作对齐；战术调整可能需要更长历史。不能将所有问题统一为几张断续截图。
- 证据的时间连续性、时长、空间分辨率与动作粒度，要与S2响应速度和API成本共同设计；目标是在有效帮助的前提下减少不必要的传输和推理。

**三件事应分开评估：S1正在／可能失败；现在值得调用S2；S2给出的帮助能够被S1落实。** 高不确定、画面新奇、无明显变化都只是信号，不自动等于失败，更不自动证明S2有用。反复挖掘、蓄力、等待熔炼可属正常；操作稳定、自信但挖错对象则可能失败。

本专题以failure驱动的协作为设计起点：**检测什么、何时求助、提供什么证据、等待时做什么，应围绕同一次执行困难共同决定。** 整体目标仍是通用反应模型与强大大模型的性能—成本权衡，WM是待验证手段。

## 2. 筛选论文：监测量如何产生

### 2.1 Sentinel-VLA：学习“当前是否需要推理”

依据：[本地PDF](<../references/detection/Sentinel-VLA A Metacognitive VLA Model with Active Status Monitoring for Dynamic Reasoning and Erro.pdf>)，§3.1–3.2、算法1、附录A.2–A.3；本地版本为arXiv:2605.01191v2。

**论文机制。** 图像与任务先经过VLM expert；Status Monitor用可学习的`[MONITOR]` query通过cross-attention读取VLM的KV，再由MLP＋softmax输出四种状态：

| 状态 | 触发的计算 |
| --- | --- |
| Initial | 生成初始计划 |
| Normal | 复用已有thought memory，不生成新thought |
| New-subtask | 更新当前子任务 |
| Error | 生成恢复计划、当前子任务与错误反思 |

action expert再利用图像、任务、状态及thought生成动作。**Status Monitor是联合训练的专门分类模块，每个决策时间步都监测** 正常时省的是新增思考，图像理解／VLM特征计算仍需进行。

**状态标签从哪里来。** EC-Gen向RLBench关键waypoint注入交互错误（未正确抓取／释放）、空间偏移和错误对象，并插入恢复路径。附录明确：轨迹前5步标Initial；非错误子任务开头5步标New-subtask；注入错误waypoint对应执行子序列最后10步标Error；其余Normal。反思来自错误类别与任务模板；动作、thought及monitor分别有监督损失。这是有标签的合成轨迹训练，不能解释成无需训练的自我意识。上述时间标签也不等于人工逐帧确定的首次不可恢复时刻。

**Insights**: 
- Status Monitor（learnable [MONITOR], cross-attention with vlm's kv cache, output 4 status）、vlm reason and update memory, Action expert(inputs: observation, task instrucion, Status, Memory)
- EC-Gen(training dataset: 11,000 trajectories & 2.6 million transitions), Self-Evolving Continual Learning 了解
- Performance on LIBERO-LONG(model’s long-horizon generalization) Sentinel-VLA (90.7%); PI0 (85.2%); OpenVLA (53.7%)

### 2.2 DoReMi：把当前策略变成可检查的执行约束

依据：[本地PDF](<../references/detection/DoReMi Grounding Language Model by Detecting and Recovering from Plan-Execution Misalignment.pdf>)，§III-A–C、算法1及实验；本地版本为arXiv:2307.00329v4／IROS 2024。

**论文机制。** LLM选下一低层skill，并结合已执行步骤生成当前应维持的自然语言约束，例如搬运时“仍持有盒子”。执行期间把当前相机图和约束转成`Is the constraint c satisfied?`，VLM只答Yes／No。每隔`Δt=0.2s`检查约束；只要某项不满足，就中止当前skill，把违反的约束加入planner上下文并重规划。正常skill完成则进入下一步。

**监测器与成本。** 原文使用**预训练BLIP-2**，报告单次短答案查询小于0.1秒；不是用GPT多图长推理每0.2秒检查。多条约束的总耗时、图像处理和硬件仍需测量，原频率不能直接当作我们API能达到的频率。它对“执行中本应一直成立的条件”更直接，不是任意最终目标进展评分器。complex scene: collect a small dataset and finetune the VLM using the parameter-efficient LoRA method.

**对我们。** 当前策略可附带两类可观察条件：**invariant**（执行中应维持，如目标仍在可操作范围）和**progress expectation**（在一段时间内应看到的变化，如方块破坏阶段推进）。检测器明确返回满足／违背／不可判断；遮挡或目标不可见不能一律当No。证据既要支持发现约束违背，也要帮助S2区分对象识别、定位和操作等原因；监测结果用于修订策略，不必改写最终目标或每次重建完整任务计划。

约束生成与约束检测是不同工作：S1／coordinator可维护当前预期，S2在被请求时补充或修订；高频检查由本地视觉模块／小模型／规则完成并测成本。若靠S2持续判断，只是把固定指导改成固定“检查调用”，没有实现预期节省。原DoReMi会abort skill，但论文机制不规定我们异步等待S2时采用何种游戏操作，需根据错误后果与S1可用能力设计。

### 2.3 FAIL-Detect：用成功轨迹建立正常分数带

依据：[本地PDF](<../references/detection/Can We Detect Failures Without Failure Data Uncertainty-Aware Runtime Failure Detection for Imitati.pdf>)，§IV-A/B、表I、附录A/B；本地版本arXiv:2503.08558v3／RSS 2025。

**两阶段，而不是一个固定分类器。** 先将观察／预测动作变成异常标量`D_t`，再在成功rollouts上校准随时间变化的阈值`η_t`，当`D_t > η_t`报警。候选分数包括密度、RND、动作平滑度和一致性等，不能将所有候选都称为作者最终必须组合的模块。

**核心新分数logpZO怎么来。** 在成功观察（可含策略图像特征及机器人状态）上训练**CNF**；将当前观察沿ODE映射到噪声空间得到`z_t`，用其高斯先验下的低似然／`||z_t||²`作异常信号。它绕过直接计算原观察空间似然所需的散度积分。**这是分布建模，不是预测执行某动作后的未来观察**，不能因为使用flow就称为WM。

**阈值怎么来。** successful calibration rollouts形成时间序列分数，functional conformal prediction构造单侧上界`μ_t + h_t`。其统计意义是在分布／交换性等条件成立时控制一条新的成功轨迹被误报的概率；不是“报警后有1−α概率真的失败”，也不保证失败检出率。跨游戏、跨策略或S2干预后的新分布不能直接继承保证。

**对我们。** 适合失败标注不足、但有可信成功轨迹时建立normality baseline；不是无需数据／训练。成功样本需有明确的进展或结果依据，接口错误轨迹应另分。不同任务、执行阶段、策略与观察形式会产生不同特征分布，按回合时间直接对齐可能把正常的快慢差异当异常；阶段条件化是候选改动，不是该论文已替我们验证的结论。

### 2.4 SAFE：在S1内部特征上训练便宜的failure probe

依据：[本地PDF](<../references/detection/SAFE Multitask Failure Detection for Vision-Language-Action Models.pdf>)，§3–4、附录B.2、D.2、E.1；本地版本arXiv:2506.09937v2。

**输入与分数。** 读取VLA最后层、进入token logits或动作velocity field之前的特征`e_t`，训练小网络。SAFE-MLP逐时刻输出`σ(g(e_t))`并累加；SAFE-LSTM读取特征历史、输出归一化分数。MLP累积分数不是概率，不能用0.5作为通用failure阈值。两者再用成功校准轨迹的functional CP得到时变阈值。

**监督从哪里来。** 训练需要成功和失败rollouts，但仅需整局成功／失败标签，不要求精确失败起点；论文让失败／成功轨迹上的分数分别偏高／低。其优点是数据标注相对便宜；风险是把“最终失败”与“此刻已失败”混淆，早期分数也可能学到初态或任务难度，而不是可修正的执行偏离。必须单独做failure onset与闭环求助收益验证。

**成本与适配。** 原文小MLP／LSTM的额外开销很低，但**前提是VLA内部特征已经编码了“成功/失败”信息**（我们的S1不一定能够分辨成功/失败，其次我们的S1是VLM而非VLA），不能忽略提取／传输特征的成本。论文比较了DINOv2／CLIP与VLA内部特征，后者总体更有利；外部视觉encoder与S1内部特征应分别验证，不能默认等价。监测特征需与对应观察和动作对齐，并保留对定位误差等问题有用的局部细节。

**对我们。** 若积累了成功与失败轨迹，这是比立即训练完整WM更便宜的强对照。训练／校准／测试按episode、seed和任务分开；不能将同局相邻帧随机拆开。训练区分行为失败与基础设施错误，加入正常长按、正常等待、相似视觉下不同目标等负例。若希望监测结果进一步决定S2所需证据，除了failure分数，还需验证错误类型与相关时间／空间区域的识别能力。测试时检测器只读过去信息，最终结果标签只用于离线监督。

### 2.5 FIPER：观察新奇 AND 动作不确定，持续出现才报警（参考价值较高）

依据：[本地PDF](<../references/detection/Failure Prediction at Runtime for Generative Robot Policies.pdf>)，§4.1–4.3、附录A、B.1、C.4与D；本地版本arXiv:2510.09459v2／NeurIPS 2025。

**观察分数RND-OE。** 复用并冻结策略的观察encoder；随机target network固定，predictor仅在成功观察特征上学习匹配target。两者输出的L2差距越大，表示当前特征偏离成功经验的程度越大。在窗口内，连续异常叠加超过某个阈值后才报警，见公式2。它不是WM的下一帧预测残差。

**动作分数ACE。** 对**相同观察历史及相同策略上下文**采样`B`个未来action chunks；在每个预测时刻、每个动作维度上分箱估计熵，再跨预测时刻求和。分箱规则依据校准数据设定；不是用连续两次真实决策的差异、不是只看已执行按键的重复率，也不是直接把动作文本token entropy当ACE。其目的是适应合法的多模态动作，简单方差／相邻chunk不一致未必代表失败。（需要确认vla上计算熵的方法能否迁移到我们的vlm上）

**组合。** 观察与动作分数分别在`w_O/w_A`窗口内求和；只有二者都超过对应阈值才报警：

$$
F_t=\mathbf{1}[\sum s_{\mathrm{RND}}>\gamma_{O,t}]\;\land\;\mathbf{1}[\sum s_{\mathrm{ACE}}>\gamma_{A,t}].
$$

仅新奇可能仍能正常泛化；仅动作分散可能是多种合法路线。AND有助于压误报，也可能漏掉“自信地做错”的失败，不能当作全类型gate。论文比较CP band、CP常量阈值和简单时变分位数；后者不继承同样的轨迹级CP保证。形式保证针对ID成功轨迹的误报，而非跨域失败检出；原文还说明严格保证需训练与校准数据分离，实验复用了数据，不能忽略这一证据边界。

**数据和代价。** 无需失败样本，但需成功rollouts训练RND与校准；论文模拟使用50条、真实任务10条，不能直接作为我们所需样本量。附录动作采样批量按任务为30、32或256；这不是“多采两条就免费得到置信度”。迁移时必须固定观察、历史与策略上下文，**不能连续发同一截图、同时改变历史，来冒充独立同条件采样**；还需将多采样的计算与延迟纳入gate收益比较。

**对我们与WM的启示。** 先借鉴“互补证据＋持续窗口＋成功轨迹校准”，不把FIPER整体硬移植为键鼠gate。WM候选可在实际动作条件下预测未来特征／进展，再用预测风险或事后残差监测；但预测准确仍可能稳定执行错误目标，残差大也可能仅因画面随机性。若要识别“自信但错”，必须加入目标／策略相关进展证据。原FIPER没有验证WM或S2帮助价值，需与无WM检测器比较。

## 3. SPIKE：各监测值到底从哪里来，是否保留

依据：[本地PDF](<../references/SPIKE An Adaptive Dual Controller Framework for Cost-Efficient Long-Horizon Game Agents.pdf>)，§3.2、附录A.3／D／E／G；另核对[官方源码](https://github.com/wencanjiang/SPIKE/tree/297996ee0ffb170e4754eaa0a6c5cf4ac3f61feb)，固定commit `297996ee0ffb170e4754eaa0a6c5cf4ac3f61feb`。以下区分论文公式与公开实现，不将其完全等同。

### 3.1 论文gate：五项取OR

$$
g_t=\mathbf{1}[c_t\ge T\;\lor\;d_t>\tau_v\;\lor\;z_t\ge\tau_z\;\lor\;(r_t\ge\tau_r\land z_t\ge\tau_{rz})\;\lor\;\ell_t\ge\tau_\ell].
$$

| 监测值 | 论文定义与来源 | 源码核对／迁移判断 |
| --- | --- | --- |
| `c_t`：刷新计数 | 上次Strategic调用后的Reactive步骤数；默认`T=4` | scheduler计数器，容易实现；这是周期保险，不是failure证据，4步也不是4秒 |
| `d_t`：画面变化 | `1−cos(φ(v_t),φ(v_{t−1}))`，默认阈值0.35 | **默认无需CLIP或VLM。** `image_embedder.py`对图像EXIF校正、灰度化、双线性缩至32×32、展平、除255、均值中心化、L2归一化；`env_detector.py`用点积得余弦相似度。容易借鉴，但第一人称转头会强烈变化，不能认定失败 |
| `q_t/Δ_t/z_t`：进展／停滞 | shared runner反馈构造进展计数；`Δ_t=q_t−q_{t−1}`，有进展清零，否则累加；默认`z≥4` | 源码读取`task_eval.quantity/current_quantity/final_quantity`及`completed`，还比较obs中的position、inventory、chosen item、menu等。`state_changed`会把位置／物品／菜单变化算作变化；实现的zero-progress主要在productive action无变化时累加，并非所有tick。不是单靠截图的通用目标进展模型 |
| `r_t`：重复 | 最近动作的同动作尾部长度，默认窗口5；`r≥5`且`z≥2`升级 | 源码先统一动作字符串的空格、引号和标点再计连续相同尾部；另有正反`move(x,y)`振荡检查。不是语义等价判断，更不是判断“长按一定无效”。键鼠块需单独定义相似度并排除hold／idle来源 |
| `ℓ_t`：失败等级 | 0正常、1局部问题、2硬错误／低进展循环、3反复硬错误使计划失效；默认2升级 | **公开`FailureDetector`主体是规则和计数，不是训练出的视觉失败模型。** 信号来自执行错误、无executed skills、超时、无进展、重复、位置提示和振荡；加权得分、连续失败及当前brain共同决定等级和升级 |

具体实现来源：[image_embedder.py](https://github.com/wencanjiang/SPIKE/blob/297996ee0ffb170e4754eaa0a6c5cf4ac3f61feb/agent/cradle/runner/image_embedder.py)、[scheduler.py](https://github.com/wencanjiang/SPIKE/blob/297996ee0ffb170e4754eaa0a6c5cf4ac3f61feb/agent/cradle/runner/scheduler.py)、[failure_detector.py](https://github.com/wencanjiang/SPIKE/blob/297996ee0ffb170e4754eaa0a6c5cf4ac3f61feb/agent/cradle/runner/failure_detector.py)、[stardojo_react_agent.py](https://github.com/wencanjiang/SPIKE/blob/297996ee0ffb170e4754eaa0a6c5cf4ac3f61feb/agent/stardojo/stardojo_react_agent.py)。

### 3.2 失败等级并不意味着“免费读懂当前任务”

源码权重是exec_error=1.0、invalid_action=0.7、timeout=0.5、no_progress=0.4、task_drift=0.3、repetitive_action=0.45、position_mismatch=0.6、oscillation=0.5；little brain下分数≥1.5等条件可升级。仅慢但状态已变化的timeout会被降级，单纯无进展和多信号复合失败也有不同计数。scheduler还会因无suggestions、fast LLM不可用、强制replan等额外路由；**实际系统不只包含论文的五项OR公式。**

其中`task_drift`主要是“重复且状态未变”的规则，不是学习到的语义目标偏离；`position_mismatch`会从已有subtask reasoning／history中的“move closer”“not adjacent”等字样匹配。`no executed skills`依赖其skill执行器；模型原始键鼠合法，不代表我们能知道动作是否生效。论文的self-reflection prompt还会产出success、progress evidence、failure level等记录，需要模型调用的部分应计费，不能因为最后gate是布尔规则就忽略上游信息生成。

作者称这些字段是所有方法共享的runner feedback、没有privileged game-state API；但源码确实消费结构化obs和`task_eval`。**这不能推出本项目只给截图时也能得到相同字段。** 无论上游信息在原benchmark如何允许，不能把我们的评分背包／坐标／成功标记偷偷输入gate。论文附录G也承认仅截图＋低层输入时，F1–F3需依赖视觉差分、动作历史和估计进展，分级会更嘈杂。

### 3.3 取舍

**保留作轻量规则gate参考，降级为机制适配／inspired对照；当前不优先复现整套SPIKE。** 可借鉴灰度差分、重复＋无进展的联合条件、分级恢复、超时与行为错误区分。任务相关进展需要我们另做检测器，缺失时必须记unknown，不能用私有state补齐后仍声称纯视觉公平比较。若实验最终只比较同模型下的failure detection，可不将整套SPIKE列为主方法基线；引用其规则思想即可。

此外，SPIKE默认仍有周期刷新，不能称为纯failure-trigger；其调用与“step”围绕完整游戏操作／模型流程，不能直接当作我们监测窗口或调用频率的默认值。

## 4. System Switch与ReDAct：同为gate，决定的事情不同

依据：[System Switch本地PDF](<../references/System Switch When Should a Fast Decision Model Stop and Think.pdf>)，§4、§5.2–5.4；[ReDAct本地PDF](<../references/ReDAct Uncertainty-Aware Deferral for LLM Agents.pdf>)，§3–4、附录A/B；版本分别arXiv:2610.09683v1与2604.07036v1。

| 维度 | System Switch | ReDAct |
| --- | --- | --- |
| 主要问题 | 实时执行中何时让慢reasoner介入，返回的计划如何持续生效 | 本次小模型动作是否可信，不可信时是否交给大模型重做 |
| gate信号 | actor的typed候选top probability，加位置／执行可行性／命令历史／探索进展 | 小模型**动作生成阶段**的token概率统计；不是整段自由思考的置信度 |
| 时机 | 可在已经停滞、循环或命令执行失败后触发，也可因持续低置信度触发 | 动作尚未执行时，先小模型提案、算UQ，再接纳或拒绝 |
| 调用后的控制 | 游戏与快侧继续；慢结果可覆盖为命令／plan，有commit持续执行与退出条件；另比较只追加文字的advise | 拒绝本步小模型提案，大模型独立推理后给替代动作，再执行；不是后台返回文字建议 |
| 校准重点 | 置信度是否区分正确／错误（AUROC）、进展触发和commit的闭环效果 | 在校准轨迹上选阈值，使大模型平均调用数接近目标预算K |
| 迁移前提 | typed命令概率、坐标／地图格、执行器反馈并非纯视觉键鼠条件自动具有的信息 | 需要token logprobs，MTE还需每位置词表分布熵；须定义哪些概率可读、对应哪段动作及获取成本 |

### 4.1 System Switch五个信号

- **unsure**：连续3个决策的top probability低于阈值；论文typed Laya用0.3、base用0.65，不能跨模型当固定置信界。
- **stuck**：5秒移动不足48地图单位，且视野内无敌人；不能将站定战斗误报为导航卡住。
- **blocked**：最近6条命令中至少3条不可执行；来自命令执行器，不是普通键鼠输出解析成功／失败。
- **loop**：过去15秒至少80%的决策为同一命令。
- **novelty**：15秒未进入新128-unit地图格；含真实空间／地图信息，不是像素embedding新奇度。

慢侧输入截图、state、可选命令、历史和前次thought；输出thought与命令。commit变体保持plan至完成／不可执行、伤害突增或45秒，避免每个快决策覆盖慢计划。只把建议附给actor的advise变体暴露出“建议被忽略”的问题；原闭环没有变体通关，不能把离线置信度deferral提升写成真实任务成功。

**我们可借鉴执行进展与不确定性互补、计划持续时间和退出条件。** 但它的低置信度不保证因果上可修正；首先要验证我们的置信度分数有区分力，而不是直接用softmax大小做gate。

### 4.2 ReDAct的UQ究竟算什么

先生成reasoning，再独立进行action selection；UQ只对动作序列`y_1…y_L`计算。令`p_i`为目标模型在当前位置给实际生成token的概率：

- **SP**：`−Σ log p_i`，即负序列log-probability，长回复会受长度影响。
- **PPL**：本地论文附录公式写作`−(1/L)Σ log p_i`，实际为平均NLL；通常所称perplexity还需取exp。阅读／适配时保留论文公式，不能混用数值阈值。
- **MTE**：`(1/L)Σ H(p(·|history,y_<i))`，需要词表分布，而不只是生成token的一个logprob。

分数超过校准阈值则拒绝小模型动作；大模型从头推理并输出替代动作。阈值按开发轨迹的大模型平均调用预算K选择，**不是CP的误报保证，也不是直接训练失败识别器**。文本ALFWorld／MiniGrid的action选择与我们的鼠标连续量、多键组合不同；格式token与键名概率也可能反映语法熟练度而非任务正确性。

**两者不能合并成“entropy gate”的同一方法。** System Switch的top probability是typed候选命令分布，ReDAct是生成动作文本的token分布；前者多事件＋异步计划协调，后者以单步拒绝／替换为核心。若只保留ReDAct阈值、改成后台文字指导，应称ReDAct-inspired；若只用System Switch的重复规则，也不是完整复现。

## 5. 面向失败的coordinator、S2证据与训练设计

以下为我们的设计建议，不是上述论文已经验证的结论。**S1可主动报告困难，coordinator独立检查实际执行及进展；综合证据决定是否请求S2，并选择要回答的问题和输入形式。** S1未报告不等于正常，coordinator检测到异常也不应默认只发一段“失败摘要”。

### 5.1 连续保留本地证据，按事件选择S2输入

执行期间保留可回溯的连续画面和时间对齐的实际键鼠输入。触发时需要能查看失败之前、操作过程和操作之后，不能等检测到问题才开始采集。**本地连续记录不等于持续上传给S2**；取证范围、压缩和上传由事件需求决定，缓存时长与采样精度通过验证选择，不先固定为稀疏截图窗口。

| 需要S2解决的问题 | 优先证据 | 需要保留的细节 |
| --- | --- | --- |
| 鼠标错过物品／格子、点击未生效 | 覆盖移动前、移动中和点击后的短连续片段；目标／邻格及鼠标附近局部高清画面；同步鼠标移动与按键轨迹 | 区分识别错对象、选错格子、移动幅度不合适、坐标变换或定位误差；不能只凭首尾图推断鼠标中途经过哪里 |
| 物品／场景对象识别困难 | 局部高清图或连续近景，加保留布局的全局视图；必要时包含悬停提示、选择状态变化 | 不能只降分辨率后靠多帧弥补图标细节，也不能裁掉格子相对位置和上下文 |
| 持续操作无进展 | 操作开始至停滞的连续／分段片段、实际按键持续时间、目标可见变化 | 区分正常长按、正常等待、动作没有持续执行、工具或距离错误；先确认时间过程再判断失败 |
| 战术／路线／阶段调整 | 更长历史、关键转折的连续片段、细动作轨迹与策略变化；稳定过程可摘要 | 让S2知道之前试过什么、何时开始无效、环境怎样变化；不能仅看当前危险画面下结论 |

对鼠标／定位问题，视觉里的目标位置、可观测鼠标位置、发出的移动命令和实际执行输入应分别记录并对齐。命令中的dx／dy不等于已经观察到的鼠标位移；若画面没有捕获鼠标，也不能假装轨迹已知。局部裁剪／标注要保留原图坐标关系，感知得到的位置应标注不确定性。

S2可以接收视频，或能保留事件时间顺序的密集帧序列；具体形式取决于模型／API能力及实测时间采样，**“上传视频”不自动保证关键鼠标运动会被模型看到**。输入组织应围绕待判别原因，避免把连续片段再次等间隔抽稀到丢失关键事件。战术问题则需要同时保留较长时间跨度，不能要求所有事件都用同样的短片段。

### 5.2 取证、响应速度与API成本共同优化

coordinator的候选职责不只是输出failure分数，还包括识别问题类型、定位相关时间段／区域，并决定给S2多少证据。可在保留因果过程的前提下，对操作失败采用短、密、局部清晰的输入；对战术失败采用较长历史摘要＋关键连续片段。证据不足时可以针对缺失信息补充观察／追加请求，但不默认每次都多轮调用，也不只追求减少图片数。

比较的对象应是**在可接受响应时间和总成本下，S2能否正确诊断并给出可落实的帮助**。同时记录片段时长、模型实际获得的帧／分辨率、动作信息量、传输与预处理时间、输入／输出token、API费用及指导到达时是否仍有效。短输入更快但漏掉鼠标越过格子的过程，或长视频保留大量无关等待，都是需要实证比较的取舍。

触发后的S1行为也按情况选择：当前行为仍有效时继续；若错误操作会扩大损失，则停止相关交互、局部修正或低风险等待；动态任务中可继续已掌握的操作。等待S2不等于暂停世界，也不等于机械重复上一动作。返回的帮助应针对该次困难，能够是识别引导、定位／操作修正或战术修订；不能默认每次都需要一份新计划。

### 5.3 检测器与WM的训练路线

| 路线 | 最小可验证问题 | 数据／接入成本 |
| --- | --- | --- |
| 规则＋外部进展检测 | 观察变化、动作历史和少量语义判断能否找出可修正的停滞？ | 先离线标注事件；不能把检测用的大模型调用当免费 |
| SAFE-inspired轻量probe | S1特征或固定视觉特征能否预测执行困难，并跨任务泛化？ | 成功／失败轨迹；白盒与外部特征分别评估其信息量和成本 |
| FAIL-Detect／FIPER-inspired | 只有成功数据时，正常性与不确定性能否降低误报？ | 训练＋校准；FIPER动作多采样可能成为主要成本，不默认进入首版 |
| WM coordinator | 已知观察＋**实际执行动作**下，预测未来进展／风险是否带来额外有效求助？ | 训练时可使用后续真值，在线只能使用截至当前信息；目标相关预测要定义清楚 |

WM可产生两类不同信号：①预测未来风险，在执行前给预警；②等后续观察到来后比较预测残差，是延迟的执行偏离证据。二者不能混称。画面预测误差小仍可能自信地走错路线；误差大也可能只是随机粒子／镜头变化。应比较无WM视觉probe、简单进展规则及同成本S2检查，不能只与完全无监测对照。

**我们要学的最终对象更接近“当前策略继续执行的困难＋S2介入的预期收益”。** 第一阶段先学failure，不将其直接命名为helpfulness。后者可通过配对继续执行／加入指导轨迹、人工明确指导诊断及实际执行证据检验，避免把“调用后后来成功”直接当作因果帮助标签。
