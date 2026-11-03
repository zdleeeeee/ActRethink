# Instruction / Reasoning 服务启动与评测

两种测试都使用 `sliding` 滑动窗口，最多包含 135 张图片（含当前图片）。
上下文和强制思考参数在 Qwen3.5 服务端设置，evaluation 负责选择提示词模式和执行任务。

## 运行位置与版本

- 服务端命令在运行模型的 Linux / 容器环境、`qwen3.5` 仓库目录中执行，使用 Bash。
- 评测命令在 Windows 的 `evaluation` 仓库目录中执行，使用 PowerShell。
- 暂停评测默认截取第一个屏幕（`--monitor-index 1`）。多屏环境可用
  `--monitor-index 2` 选择第二个屏幕；该参数适用于原神同步、异步、direct
  入口，以及赛博朋克暂停评测和 direct 入口。
- Qwen3.5 需要包含 `weihao/perf-staging` 分支的提交 `bdc8495` 或后续版本：
  `--force-thinking-steps 135` 表示前 134 轮未思考时，第 135 轮强制思考。
- 修改服务端启动参数后需要重启服务。下面两套命令分别运行，切换时先停止上一套服务。
- 模型选择沿用服务端的 `MODEL_PATH`；未设置时，`start.sh` 根据
  `MODEL_REPO` / `MODEL_CHECKPOINT` 下载模型。两组对比实验应使用相同 checkpoint。

## Instruction 测试

服务端：

```bash
MAX_LEN=131072 bash start.sh \
  --context-scheme sliding \
  --max-context-images 135 \
  --force-thinking-steps -1 \
  --idle-reset-secs 3600
```

evaluation：

```powershell
# 替换为实际服务地址；start.sh 默认监听 8000。
$env:MODEL_BASE_URL = "http://<服务端地址>:8000"
python -m eval.genshin.model_evaluation_pause_tasks --no-reasoning --test-rounds 5 --evaluation-model-name instruction_sliding135
```

`--no-reasoning` 使用 Instant 提示词；`--force-thinking-steps -1` 关闭服务端强制思考。

## Reasoning 测试

服务端：

```bash
MAX_LEN=131072 bash start.sh \
  --context-scheme sliding \
  --max-context-images 135 \
  --force-thinking-steps 135 \
  --idle-reset-secs 3600
```

evaluation：

```powershell
$env:MODEL_BASE_URL = "http://<服务端地址>:8000"
python -m eval.genshin.model_evaluation_pause_tasks --reasoning --test-rounds 5 --evaluation-model-name reasoning_sliding135
```

`--reasoning` 使用 Adaptive Thinking 提示词，并将非空 thought 更新为后续目标。
模型可以提前主动思考；连续前 134 轮未思考时，第 135 轮强制以
`<|thought_start|>` 开始输出。思考后重新计数，并非始终按任务的第 135、270 步触发。

## 参数含义与两端配合

| 参数 | 含义 |
| --- | --- |
| `MAX_LEN=131072` | 服务端分配的 KV token 容量，显存需求与该值相关；不是图片数量 |
| `--context-scheme sliding` | 逐轮淘汰最旧历史，不按固定轮数整体清空 |
| `--max-context-images 135` | 最多保留 134 轮历史图片，加当前图片 |
| `--force-thinking-steps -1 / 135` | 关闭强制思考 / 前 134 轮未思考时，第 135 轮强制思考 |
| `--idle-reset-secs 3600` | 距上次请求完成超过 3600 秒时，下次请求触发空闲重置 |

- 普通滑动淘汰不会清零思考计数；新任务 `/reset`、系统提示词变化、空闲重置、
  KV 溢出重置等会清零。因此 135 张图是窗口上限，不保证每轮都有这么多历史。
- evaluation 不再设置 `conversation_turns` 或 `context_reset_turns`，只在新任务开始时重置。
- `--reasoning` 只切换模式，不切换任务集。当前脚本使用 lv20 / lv40 任务集；
  若需 navigation 任务，在脚本中选择对应 `evaluation_task_sets`。
- `--evaluation-model-name` 是日志命名标签，不决定服务端加载哪个模型。
- 若 `.env` 或当前环境已配置 `MODEL_API_URL` / `OPENAI_API_URL`，它们优先于
  `MODEL_BASE_URL`；请同步更新或移除旧地址。

## 检查实际配置

```powershell
Invoke-RestMethod "http://<服务端地址>:8000/health" | Format-List
```

确认 `context_scheme=sliding`、`max_context_images=135`，以及对应的
`force_thinking_steps=-1` 或 `135`。`max_len` 应为 `131072`。

evaluation 启动时也会读取 `/health`，打印配置，并追加保存到
`<执行日志路径>.server.jsonl`。Instant 模式若遇到服务端正数强制思考间隔，会报错停止。
