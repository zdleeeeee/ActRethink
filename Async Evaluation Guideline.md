Async Evaluation Guideline

# Server: H20/H100

Ssh 到服务器：

window机器本地sshkeygen

```Plain
ssh-keygen -t ed25519 -C ”machine_id“
```

ssh配置

Host 47.116.72.60

  HostName 47.116.72.60

  User testserver

登录到testserver上添加该密钥：

## Code

https://github.com/game-agent-open/qwen3.5/tree/weihao/fa3-inference-defaults

This content is only supported in a Feishu Docs

## Install & Run

### 1. 安装独立环境

```bash
git clone --branch weihao/fa3-inference-defaults https://github.com/game-agent-open/qwen3.5.git
cd qwen3.5
git checkout 16c8bd84d811921dbe0cc749ad63a5e65e2b71bb

原命令
PYTHON_BIN=python3.10 CUDA_HOME=/usr/local/cuda VENV_DIR="$PWD/.venv-fa3" \
  MAX_JOBS=4 bash install_inference.sh

改成命令
PYTHON_BIN="$(python -c 'import sys; print(sys.executable)')" \
CUDA_HOME=/usr/local/cuda \
VENV_DIR="$PWD/.venv-fa3" \
MAX_JOBS=4 \
bash install_inference.sh
```

| 参数 / 条件    | 说明                                                         |
| -------------- | ------------------------------------------------------------ |
| 系统 / GPU     | Linux x86_64 或 aarch64；Hopper GPU（H100/H200/GH200）；此 FA3 构建不适用于 RTX 5090 |
| 安装前置       | git、C++ 编译器、Python 开发头文件与 venv、CUDA nvcc；驱动须支持 Torch cu129 |
| `git checkout` | 固定到本次部署的代码版本                                     |
| `PYTHON_BIN`   | 安装用 Python，推荐 3.10                                     |
| `CUDA_HOME`    | CUDA 开发工具链路径；本机为 `/usr/local/cuda`（12.6），脚本支持 CUDA 12.3+ 的 12.x |
| `VENV_DIR`     | 新的独立环境目录；不复制其他机器的 venv 或 CUDA 扩展         |
| `MAX_JOBS`     | 编译并行数；内存不足时降低                                   |
| 下载网络       | 安装节点需能访问 GitHub、PyPI、PyTorch 与 NVIDIA 下载源      |
| 固定核心版本   | Torch 2.8.0+cu129、transformers 5.14.1、Triton 3.4.0、FA3 3.0.0、FLA 0.5.2；其余见 `requirements-inference.txt` |

### 2. 下载模型

```bash
# 私有模型需要登录；交互输入 HF token
.venv-fa3/bin/hf auth login

.venv-fa3/bin/hf download ltzheng/Qwen3.5-9B-General-Game \
  --revision checkpoint-4183 --local-dir /absolute/path/to/models/game-4183
```

| 参数                         | 说明                                                         |
| ---------------------------- | ------------------------------------------------------------ |
| 仓库名                       | 替换为需要部署的 Hugging Face 模型仓库                       |
| `--revision checkpoint-4183` | 下载该模型的 checkpoint-4183 版本                            |
| `--local-dir`                | 模型保存目录；启动时作为 `MODEL_PATH`；已有完整模型可跳过下载 |

### 3. 启动服务

```bash
cd /absolute/path/to/qwen3.5

# 选择一张可用 GPU
export CUDA_VISIBLE_DEVICES=0

.venv-fa3/bin/python check_install.py --smoke
mkdir -p logs
MODEL_PATH=/absolute/path/to/models/game-4183 \
ATTENTION_BACKEND=fa3 MAX_LEN=131072 TRAIN_LEN=131072 \
.venv-fa3/bin/python -u server.py \
  --host 0.0.0.0 --port 8000 \
  --context-scheme sliding --max-context-images 135 \
  --kv-window 131072 --idle-reset-secs 3600 \
  --force-thinking-steps -1 --log-file logs/server.jsonl
```

| 参数                                | 说明                                                         |
| ----------------------------------- | ------------------------------------------------------------ |
| `CUDA_VISIBLE_DEVICES=0`            | 使用 GPU 0，按目标机器的可用卡号修改                         |
| `.venv-fa3/bin/python -u server.py` | 直接用独立环境启动服务；`-u` 实时输出日志，终端需保持运行    |
| `MODEL_PATH`                        | 含 `config.json`、tokenizer 和完整权重的模型目录             |
| `ATTENTION_BACKEND=fa3`             | 使用 FlashAttention 3                                        |
| `MAX_LEN=131072`                    | KV cache 最大 token 容量                                     |
| `TRAIN_LEN=131072`                  | 模型训练上下文长度；按模型调整                               |
| `--host 0.0.0.0`                    | 监听服务器全部网卡                                           |
| `--port 8000`                       | 此服务的 HTTP 端口                                           |
| `--context-scheme sliding`          | 滑动窗口，淘汰最旧历史                                       |
| `--max-context-images 135`          | 最多保留 135 张图，含当前图                                  |
| `--kv-window 131072`                | KV 滑动窗口 token 上限，与 `MAX_LEN` 保持一致                |
| `--idle-reset-secs 3600`            | 空闲超时重置会话，单位秒                                     |
| `--force-thinking-steps 135`        | 只选一个值：`-1` 关闭强制思考（仍可自主思考）；`1` 每轮强制思考；正整数 `N` 表示前 `N-1` 轮未思考时，第 `N` 轮强制思考（如 `135`）。思考或会话重置后重新计数 |
| `--log-file`                        | 各阶段耗时等 JSONL 日志                                      |
| `DRAFT_VOCAB`                       | 默认项目中的 `draft_vocab.json`，4096 个 draft token         |
| 默认优化                            | ViT / LLM prefill / decode preamble CUDA Graph、融合 KV 滑动、decode 优化；见 `runtime_defaults.py` |

### 4. 检查与客户端访问

```bash
# 服务器上检查
curl -fsS http://127.0.0.1:8000/health

# 客户端检查；将 SERVER_IP 替换为服务器 IP
curl -fsS http://SERVER_IP:8000/health
```

| 地址                                        | 说明                                         |
| ------------------------------------------- | -------------------------------------------- |
| `http://SERVER_IP:8000/v1/chat/completions` | 模型请求接口；客户端需能访问服务器 IP 和端口 |

# Client：游戏机

## Code

https://github.com/game-agent-open/evaluation

This content is only supported in a Feishu Docs

This content is only supported in a Feishu Docs

## Install

Pip install -e .

## Run

原神和2077之外的游戏 （功能未经全面测试）

```SQL
$env:MODEL_API_URL="http://47.116.72.60:8000/v1/chat/completions"; python -m eval.general_game.model_evaluation_pause_tasks_async --process-name "GTA5.exe" --game "GTA5"

游戏需提前打开；不启动游戏、不加载任务。
按进程名自动聚焦，默认让模型自由游玩。
异步执行动作和推理，步骤之间暂停游戏。
按 Ctrl+F12 停止，恢复游戏并释放按键。
--game 是提示词名称，省略后可交互选择。
MODEL_PATH=/home/testserver/models/weihaotan-gi_insr_0916_128K-a1e1c402 ATTENTION_BACKEND=fa3 MAX_LEN=131072 TRAIN_LEN=131072 .venv-fa3/bin/python -u server.py   --host 0.0.0.0 --port 8001 --context-scheme sliding --max-context-images 135   --kv-window 131072 --idle-reset-secs 3600   --force-thinking-steps -1 --log-file logs/server.jsonl

Start-Sleep -Seconds 10;$env:MODEL_API_URL="http://47.116.72.60:8001/v1/chat/completions"; python -m eval.genshin.model_evaluation_pause_tasks_async --evaluation-model-name async_notp_0927_run1 --no-reasoning --test-rounds 5


本地启动
$env:MODEL_PATH = 'D:\projects\models\weihaotan-gi_insr_0916_128K-a1e1c402' $env:ATTENTION_BACKEND='fa3' $env:MAX_LEN=131072 $env:TRAIN_LEN=131072 python -u 
server.py   --host 0.0.0.0 --port 8000 --context-scheme sliding --max-context-images 135   --kv-window 131072 --idle-reset-secs 3600   --force-thinking-steps -1 --log-file logs/server.jsonl
```
