# 1. DashVMC: Real-Time Discrete World Model Control in Geometry Dash

发表时间/出处：2026年9月，NeurIPS 2026 Workshop (PTA) 

ActRethink/references/world-model/DashVMC Real-Time Discrete World Model Control in Geometry Dash.pdf

核心思路：针对实时游戏无法等待策略计算的痛点，在《几何冲刺》中学习紧凑的动作条件世界模型。控制器先通过行为克隆初始化，再完全在冻结的世界模型想象 rollout 中用 PPO 精炼，部署时跳过视觉生成，在消费级 GPU 上实现了 60Hz 的捕获-动作循环 。

值得关注的点：展示了在严格实时约束下，利用学习到的世界模型进行“离线想象训练、在线极速反应”的可行性。

## 先看数据的基本单位：一帧 = 64 个 token

原始输入是一张 RGB 截图。经过预处理（裁剪 → 灰度 → Sobel 边缘 → 缩放到 64×64），再经卷积自编码器压成 **4 通道 8×8 的 latent map**，即 64 个空间位置，每个位置用 iFSQ 量化成 1 个整数 token ID（取值来自 1000 个隐式码）。

## 四个模块各自的输入输出

### Tokenizer（视觉 tokenizer，3.1 节）

- **输入**：一张 64×64 的 Sobel 边缘图
- **输出**：64 个 token ID（8×8 网格）
- 结构：卷积自编码器（三个 stride-2 下采样）+ iFSQ 量化
- **部署时**：只用它的**编码器**（把画面变成 64 个 token）；解码器只用来可视化"梦境"，动作模型不需要

### 动力学 Transformer（3.2 节）

- **输入**：最近 **4 个"帧-动作"对**。每个帧块 = 64 个视觉 token + 1 个 ALIVE/DEATH 状态 token；动作 token 插在帧块之间。最后再加一个 **masked block**（占位块，表示"请预测下一帧"）
- **输出**（一次前向，并行）：
  - **下一帧的 64 个 token**（不是逐 token 自回归，而是一次帧内双向注意力性预测全部 64 个位置）
  - 一个 **ALIVE/DEATH 分数**（下一帧会不会死）
  - 一个 **时间摘要 h_t**（256 维向量，取自最近动作 token 位置的隐状态），供动作模型使用

### 动作模型 / 控制器（3.3 节）

- **输入**：当前帧的 64 个 token（编码后） + 动力学模型给的 **h_t**
- **输出**：
  - **跳跃概率**（二值动作：跳 / 不跳）
  - **价值**（critic）
  - 一个 8 动作辅助输出（当前 + 未来 7 步的动作预测）
- 结构：两层卷积 + max pooling → 256 维特征，与 h_t 拼接 → 三个头。总共只有 45,546 参数

### 解码器

- **输入**：64 个 token
- **输出**：重建的画面
- **只用于可视化**，训练时算重建损失，部署时完全不用

## 三种"运行场景"

### 场景 A：训练动力学模型（离线）

```
录像帧序列 → tokenizer 编码 → 4帧+动作的序列 → 动力学Transformer → 预测下一帧64 token + 死亡分
与真实下一帧 token 算损失
```

### 场景 B：在"梦境"里用 PPO 精炼动作模型（离线，3.3 节）

```
从录像取一个4帧上下文
   ↓
动作模型看当前帧(+h_t) → 输出跳跃概率 → 采样动作 a
   ↓
动力学模型(冻结) 吃 [上下文 + a] → 预测下一帧64 token + 死亡分 + 新 h_t
   ↓
这个"预测的下一帧"被当作真实下一帧，反馈进上下文
   ↓
重复最多45步，得到一条"想象 episode"
   ↓
用 PPO 更新动作模型（动力学模型始终冻结）
```

### 场景 C：部署到实时游戏（3.4 节，基线路径）

**部署时不做视觉生成**。

```
实时截图 → 预处理 → tokenizer编码器 → 64 token → 追加到GPU常驻上下文
   ↓
动力学Transformer 只跑 context prefill，产出 h_t（不预测下一帧！）
   ↓
动作模型(当前帧token + h_t) → 跳跃概率 → 派发键盘事件
   ↓
下一帧截图，循环（必须16.67ms内完成）
```

**spatial-only 变体**：不使用 h_t ，动作模型只看当前帧的 64 token。动力学模型仍然用于生成 PPO 的想象 rollout，但**不在实时控制路径里**。在 live 表现上，去掉 h_t 后没有一致下降（Back on Track 和 Polargeist 反而更好，Stereo 和 INSANE Nerfed 略差）。作者的解释：这个游戏主要是反应式的——当前帧的 64 个 token 已经暴露了附近几何和角色位置，近期历史主要用来消歧滚动和垂直速度，所以 h_t 的边际价值有限，换成需要记忆的环境，h_t 会重要得多。

## limitations

游戏场景较为简单，测试数据较少，泛化性未知。

# 2. TaskFrame: Connecting Task-Level Planning with Frame-Level Control for Game Agents

发表时间/出处：2026年10月，arXiv:2610.40276

ActRethink/references/TaskFrame Connecting Task-Level Planning with Frame-Level Control for Game Agents.pdf

核心思路：提出分层“规划器-控制器”框架，解决单一模型难以兼顾高层任务推理与低延迟动作控制的问题。视觉语言规划器将目标分解为原子指令，其隐藏状态作为连续目标嵌入缓存复用；因果 Transformer 控制器结合该嵌入与近期观测，逐步输出键鼠动作与相机移动。在 Minecraft 中战斗成功率优于基线 。

值得关注的点：为“慢思考（规划）+ 快反应（控制）”的实时智能体架构提供了具体实现方案。

## Limitations

- 不会自己判断原子目标何时完成：依赖外部执行协议来切到下一个 goal；失败后不会重新规划。
- 控制器只看约 1 秒历史：对长程任务太短（这也解释了原始 stone 任务 0% 的失败——需要搜索）。
- mine 任务接近饱和：TaskFrame 和 JARVIS-VLA-7B 都几乎全成功，该类别无法区分模型；主要区分度来自 kill 任务。
- 规划器仍低于 Gemini：9B 规划器在 SSF1 和 Task2 上都低于两个零样本 Gemini Flash，作者只声称"超过 GPT-4o 和 Qwen3.5-397B-A17B"。

# 3. Playing DOOM with 1.3M Parameters: Specialized Small Models vs Large Language Models for Real-Time Game Control

发表时间/出处：2026年4月，arXiv:2604.07385

ActRethink/references/real-time/TaskFrame Connecting Task-Level Planning with Frame-Level Control for Game Agents.pdf

核心思路：用一个仅 130 万参数的专用小模型（ModernBERT 编码器 + 哈希嵌入）在《DOOM》中实现实时控制，每步决策仅 31ms。在 defend_the_center 场景中，10 局取得 178 次击杀，远超参数量大它数万倍的 Nemotron-120B、Qwen3.5-27B 和 GPT-4o-mini 的总和（13 次）。

值得关注的点：对“通用大模型是否适合实时游戏控制”提出了有力反证，强调领域专用小模型在延迟和实际表现上的巨大优势。

## Limitations

- 无 strafe 动作：受 spectator 模式原生控制限制，动作空间只有 4 个，比完整 DOOM 动作空间窄；这简化了任务，也限制了对"人类级 DOOM 操作"的声称。
- LLM 侧的比较有不对等：LLM 每帧是新 prompt、无记忆、无策略提示、CoT 可能被 200 token 截断（标准模型），意味着 benchmark 测的是"零样本 LLM 在无记忆、无提示、文本输入下的表现"，而非 LLM 能力上限。

# 4. Scaling Behavior Cloning Improves Causal Reasoning: An Open Model for Real-Time Video Game Playing (Pixels2Play / P2P)

发表时间/出处：2026年1月，arXiv:2601.04575 

ActRethink/references/real-time/Scaling Behavior Cloning Improves Causal Reasoning An Open Model for Real-Time Video Game Playing.pdf

核心思路：开源了基于 8300+ 小时人类游戏数据的通用实时游戏基座模型 P2P。采用仅解码器 Transformer 直接从像素预测键鼠动作，150M 模型推理速度可达 80Hz，1.2B 模型也可达 40Hz，能在消费级显卡上实时运行，并在 DOOM、Quake、Roblox 等游戏中达到接近人类水平 。

值得关注的点：目前少有的在数据、代码、权重上全面开源的实时通用游戏智能体工作，且系统性地验证了行为克隆的缩放定律。

# 5. 3A-VLA: Abstraction-Aligned Action Learning for Vision-Language Agents in 3D Game Worlds

发表时间/出处：2026年9月，NeurIPS 2026 

ActRethink/references/abstraction/3A-VLA Abstraction-Aligned Action Learning for Vision-Language Agents in 3D Game Worlds.pdf

核心思路：针对 3D 开放世界和竞技 PvP 的高动态场景，引入“意图抽象”与“环境语义抽象”，将冗长指令和稠密视觉流压缩为可操作的语义基元与空间可供性表示，并通过抽象对齐重加权模块在训练中强化可靠的动作监督。在 Minecraft 和《和平精英》中达到 SOTA，并零样本泛化到 Valorant、CS2、GTA V 等 。

值得关注的点：从表征层面解决实时动态场景中“稀疏可操作信号提取”的问题，提升了 VLA 模型在高速对抗中的实用性。

## 整体框架

输入观测 x_v 和语言指令 x_i，记 X = (x_v, x_i)，专家动作为 A。3A-VLA 在标准自回归 VLA 上增加两个紧凑的抽象目标：

意图目标 y_ia ∈ V_ia^{L_ia}：短意图关键词序列

环境语义目标 y_esa：展平的粗粒度战术类别语义网格

两者仅作辅助训练信号，推理时省略。全部组件实现在一个自回归因果 Transformer θ 里，从 Qwen2-VL-7B 初始化；同一骨干在训练时同时预测专家动作和 IA/ESA 目标，推理时只用动作预测。

## Limitations

单帧、反应式：3A-VLA 仍是单帧反应策略，缺乏显式时序记忆和长程规划，限制了在长时 FPS 任务中的自主性。

ESA 缺乏显式地形和碰撞几何：限制细粒度可通行性推理。

指令消歧只是部分成功：Minecraft 相反指令对照中成功率为 7.5/14.3/17.8%，虽显著高于随机（2.3/4.2/5.1%），但远未解决，距 Minecraft 训练参考仍有差距。

抽象只在训练时用：推理丢弃 IA/ESA，意味着部署时无法显式检查或干预抽象表示；可解释性收益主要停留在训练/分析阶段。

增强标注成本上升明显：最简单版约 8 GPU 小时，增强版（GPT-4o + 完整 RAG 的 IA、微调 SegFormer 的 ESA）要 $260 + 16 人时，只换来 +4.6 点（40.4% → 45.0%），边际收益递减。

Minecraft 提升幅度有限：GUI 组只从 33.3/32.5% 到 34.7/34.8%，作者归因于抽象对视觉动态控制更有效，但也说明方法并非对所有任务类型都同样有效。