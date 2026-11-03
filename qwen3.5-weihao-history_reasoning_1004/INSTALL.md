# 默认推理环境与跨机器安装

2026-09-29：主目录已接入 GH200 上验证过的完整单卡推理优化。
`bash start.sh` 和直接运行 `server.py` 都采用 `runtime_defaults.py`，不再依赖实验目录中的启动脚本。
本机私有路径不属于新机器的安装配置；模型权重没有改动。

## 默认设置

| 项目 | 默认 |
|---|---|
| Attention | FA3，BF16；缺包或不支持的 GPU 明确报错，不静默切回 FA2 |
| CUDA Graph | ViT、LLM prefill、speculative preamble 开启 |
| KV | sliding，135 图片，MAX_LEN=TRAIN_LEN=131072 |
| 滑动/同步 | 原地 KV+RoPE 融合、CPU layout、批量 D2H |
| Decode | FP8 位操作解码、GDN T4 融合、BK512/BK256/M1 配置、保持求和顺序的并行 sampler |
| Draft | 随代码附带的 4096 表：保留4066，替换30；不修改主模型词表 |
| Thinking | force-thinking-steps=-1，不加入通用 think 模板；不是输出 grammar 约束 |

仅是单卡服务，未开启 TP4、ViT cuDNN attention、MTP fused attention 或 FP8 attention。
环境变量可以覆盖默认值；CLI 可覆盖窗口/图片数/端口等。`TRAIN_LEN` 必须匹配模型实际训练长度；换模型时显式调整。
默认不注入固定历史、测速 seed 或 profiler。启动日志记录实际优化开关。

## 支持范围

- 默认 FA3 为 Hopper SM90：GH200 已实测；H100/H200/H20 属同一内核架构，但新机器仍需运行 smoke 和模型回归。
- 支持 Linux x86_64 / aarch64 安装流程；两种 CPU 架构必须分别构建扩展，不能复制本机 ARM64 wheel 给 x86。
- Python 3.10 为已验证版本；安装脚本接受 3.10–3.13，其他 Python 版本不属于本轮验证范围。
- 完整 CUDA 12.x 开发工具链（至少12.3，推荐12.9）、nvcc、C++编译器、Python开发头文件和 venv 必须可用。Torch 固定 cu129。
- RTX 5090/SM120 不能用此 Hopper FA3 构建。显式 FA2 对照需要另装匹配的 FA2；这不表示整个默认优化组合已在5090上验证。
- 集群上在已有计算/构建节点编译，不在登录节点编译 CUDA 扩展。

## 安装

在目标机器拉取包含本次修改的分支，进入代码目录后直接安装环境：

```bash
git clone --branch weihao/perf-staging https://github.com/game-agent-open/qwen3.5.git
```

已有 checkout 时更新到包含本次修改的 commit。以源码目录启动为部署方式；`pyproject.toml` 用于同步依赖元数据，
不能代替 CUDA 扩展安装，也不宣称普通 Python wheel 已封装全部模型资产。

```bash
cd qwen3.5
# Python/CUDA 路径按目标机填写。编译内存不足时降低 MAX_JOBS。
PYTHON_BIN=python3.10 CUDA_HOME=/usr/local/cuda MAX_JOBS=4 bash install_inference.sh
.venv/bin/python check_install.py --smoke
MODEL_PATH=/absolute/path/to/checkpoint CUDA_VISIBLE_DEVICES=0 bash start.sh
```

脚本创建独立 `.venv`，不修改调用者的训练环境。可以设置 `VENV_DIR` 改位置；启动时传同一个 `VENV_DIR`。
已有兼容环境可直接设 `PYTHON_BIN=/path/to/python` 启动，但先运行 `check_install.py --smoke`。
安装脚本不复制任何机器的已有 `.so`，FA3 与 causal-conv1d 在目标机按实际 Torch/Python/CPU ABI 构建。

固定核心版本：Torch2.8.0/cu129、torchvision0.23.0、Triton3.4.0、transformers5.14.1、
FLA/fla-core0.5.2、causal-conv1d1.6.2.post1。其他依赖见 `requirements-inference.txt`。
FA3 固定上游 commit `e9cf2c1651d2303191eb40a739a3c135fda00999`，与实测源码一致；
启用 BF16、head_dim96/256、KV append、split、GQA；没有降低现有 attention 精度。
`pip freeze` 写入 `.venv/inference-freeze.txt`。这些顶层包固定版本，传递依赖并非完整 hash lock。

FA3 setup 会下载其固定的辅助 CUDA 编译工具；目标机需要访问 GitHub、PyPI/PyTorch wheel 源及 NVIDIA 下载源。
可用 `PIP_INDEX_URL`、`TORCH_INDEX_URL` 和已有代理配置，但不要把凭据写进脚本。
ARM/SBSA 环境若缺少数学库头文件，设置 `CPLUS_INCLUDE_PATH` 指向对应 SDK include；不要照抄其他机器的 SDK 路径。
如需 FA2 对照，安装时额外设置 `INSTALL_FA2=1`，启动时设置 `ATTENTION_BACKEND=fa2`。

模型可手动下载并设置 `MODEL_PATH`；也可明确设置 `MODEL_REPO`，可选 `MODEL_REVISION` 和 `MODEL_CHECKPOINT` 子目录。
入口不再默默下载旧的 checkpoint-18000。使用与模型匹配的 action tokenizer；当前 4096 表针对 checkpoint-622-hf-mtp 的 token ID。
本表已核对 system prompt 85 个合法按键的空格前缀编码和7225种双键组合。

## History reasoning 推理

使用 history reasoning SFT 模型时，启动服务选择 `reasoning_sliding`：

```bash
MODEL_PATH=/path/to/checkpoint bash start.sh \
  --context-scheme reasoning_sliding \
  --reasoning-history-rounds 15 \
  --force-thinking-steps 120
```

`--reasoning-history-rounds N` 控制最多保留多少轮 reasoning 图片/user/assistant
对话，默认 15；也可通过 `REASONING_HISTORY_ROUNDS` 设置默认值，命令行优先。
允许任意非负整数，0 表示不保留历史。当前连续段的帧数上限直接使用已有
`--force-thinking-steps N`：N > 0 时最多 N 帧，并按原有调度强制思考；
N <= 0 时关闭强制思考和固定帧数切段，仅由新 reasoning 或 KV 容量触发切段。
没有独立的默认 120 帧限制；`--cycle-images` 仅用于已有 sawtooth 模式。
上例最多输入 135 张图片（15 轮历史 + 120 当前帧），新模式不使用
`--max-context-images` 裁剪 reasoning 前缀。

只有包含完整、非空 `<|thought_start|>…<|thought_end|>`，且规范化后与最近
reasoning 不同的轮次进入历史；按时间保留最新 N 轮，普通执行帧不进入该缓存。
新 reasoning 轮纳入当前段输出后，该轮的图片和完整回答进入历史，当前连续段清空。
连续段达到帧数上限时也清空，但保留 reasoning 历史。切段使用与 sliding 相同的
KV 搬移和逆向 RoPE 旋转，不重新 prefill 历史图片。新 reasoning 到来时，先删除
历史与当前轮之间的普通执行帧，把当前轮向前移动并按被删帧的 M-RoPE 位置跨度
旋转 K；再移除超出轮数上限的最早 reasoning，并移动、旋转其后的存活轮次。
V 只搬移，MTP 缓存按对应范围搬移并旋转，GDN 卷积和循环状态按 sliding 保持。
下一次请求复用已有历史缓存，只 prefill 新图片和上一保留轮尚未写入的结束 token。
KV 容量不足时会尝试仅移除当前连续段；若历史前缀和当前请求仍超过容量，
返回 507。新任务 `/reset`、idle timeout 或 system 变化会清空两部分历史。
`reasoning_sliding` 不与强制重算完整上下文的 `--stateless` 同时使用。

Windows 评估端在 `temp/evaluation` 目录执行：

```powershell
$env:MODEL_API_URL="http://SERVER:8000/v1/chat/completions"
python -m eval.genshin.model_evaluation_pause_tasks_async --context-scheme reasoning_sliding
```

也可用 `--reasoning-sliding` 别名。评估会自动开启 Adaptive Thinking，从 `/health`
读取历史轮数，并保持原任务为总体目标；新 thought 不再改写 system 的当前目标。
服务端和评估端模式必须一致。上例的 15/120 对齐 history SFT，调整参数会改变上下文布局。

更新后需重启服务再运行评估。执行记录 JSONL 会保存本次推理实际使用的 reasoning
历史，包括每轮图片、完整回答、思考、动作和来源帧编号，以及当前系统提示词。
视频脚本会自动展示全部已保存历史，按时间排列并完整换行显示文本；同一视频
保持固定画面尺寸和原有帧率。旧日志没有历史快照时仍沿用原有展示方式。

CPU 回归（不加载权重）：`python test_reasoning_sliding.py`，另有
`test_cache_range_sliding.py` 验证中间 KV/MTP 删除和旋转，
`test_reasoning_cache_integration.py` 验证 20 轮 reasoning 的缓存及位置数值；
`test_server_history.py` 和 `test_thinking_schedule.py` 验证原模式与思考调度。

## 容器

```bash
docker build --build-arg MAX_JOBS=4 -t qwen35-fa3 .
docker run --rm --gpus 'device=0' -p 8000:8000 \
  -v /absolute/path/to/checkpoint:/model:ro \
  -e MODEL_PATH=/model qwen35-fa3
```

Dockerfile 复用同一安装脚本，并包含 prompt、draft词表和全部 helper；没有硬编码 x86_64/cp310 的第三方 wheel URL。
镜像按目标 CPU 架构构建。镜像构建阶段只检查导入；GPU smoke 必须在运行节点执行：

```bash
docker run --rm --gpus 'device=0' --entrypoint /app/.venv/bin/python \
  qwen35-fa3 /app/check_install.py --smoke
```

## 验证与回退

计算 kernel 来自已有逐 bit/真实135图HTTP验证版本。本次只整合入口和依赖，旧实验快照保持原样。
`check_install.py --imports-only` 无需 GPU，检查依赖接口；`--smoke` 检查实际 BF16 attention、KV append 和 causal-conv。
首次启动还包含 JIT/Graph capture，不能与预热后的计时比较。正式迁移应再用同模型/同样本做输出和延迟回归。
FA2→FA3 与此前 draft 词表替换不是全链路 bit-exact 改动，未完成游戏成功率 A/B。
本次没有可用的原 allocation，也没有启动新 GPU job；新环境完整编译、Docker build 和跨机器 GPU smoke 未在本次执行。

如需关闭新增 sampler / tile：

```bash
SPEC_SAMPLE_EXACT_PARALLEL=0 DECODE_GEMM_TP4_BK256=0 DECODE_GEMM_TP4_M1=0 \
  MODEL_PATH=/path/to/checkpoint bash start.sh
```

dequant/GDN T4 是代码级改动，完整回退需要使用旧版本代码；仅关闭环境变量不能撤销这两项改动。
实验结果、测速脚本和部署包不属于安装依赖，也不随本次运行代码提交。
