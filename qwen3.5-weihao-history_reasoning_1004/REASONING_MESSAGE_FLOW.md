# Genshin 推理、Message 与 KV Cache 流程

本文记录当前 Genshin evaluation 与 Qwen3.5 `server.py` 之间的完整推理逻辑。重点说明 `instruction`、`thought`、`messages`、服务端历史和 KV cache 如何配合，以及不同运行情况会发生什么。

## 1. 涉及的主要代码

- Evaluation 主循环：`evaluation/eval/genshin/model_evaluation_pause_tasks_mainstory.py`
- Evaluation HTTP 客户端：`evaluation/eval/genshin/model_client.py`
- 模型服务：`qwen3.5/server.py`
- Prompt 定义：`evaluation/eval/genshin/prompt.py`

## 2. 核心概念

### 2.1 原始 instruction

每个任务开始时：

```python
instruction = task.prompt
```

它是任务的原始目标，例如“前往蒙德城喷泉”。Evaluation 将它填入 system prompt 的 `<instruction>`：

```python
messages[0]["content"] = system_prompt.replace("<instruction>", instruction)
```

### 2.2 thought / reasoning

模型输出经过 `parse_output(output)` 后被拆成：

```python
thought, action = parse_output(output)
```

- `action` 是当前这一轮马上执行的键鼠动作。
- `thought` 是模型给出的阶段性推理或下一步目标。
- Adaptive Thinking 模式仍要求模型同时输出 action；thought 不会代替当前动作。

当 `reasoning=True` 且 `thought` 非空时，Evaluation 会把 thought 提升为下一轮的新 instruction：

```python
if reasoning and thought:
    messages = copy.deepcopy(BEGIN_MESSAGE)
    instruction = thought
    messages[0]["content"] = system_prompt.replace("<instruction>", instruction)
```

因此 thought 的含义是“下一轮开始使用的当前目标”，不是单纯追加到对话中的备注。

### 2.3 Evaluation 侧的 messages

在 pause task 主流程里，Evaluation 每次实际发送的内容只有：

```python
[
    messages[0],          # 当前 system prompt
    current_image_message # 当前截图
]
```

Evaluation 侧不在这个列表中显式附带旧轮次。旧轮次由服务端管理。

### 2.4 服务端 history

非 streaming 请求完成后，服务端保存：

```python
_state.history.append(cur_user)
_state.history.append({"role": "assistant", "content": reply})
```

其逻辑结构是：

```text
user(image 1), assistant(reply 1),
user(image 2), assistant(reply 2),
...
```

### 2.5 KV cache

KV cache 保存已经 prefill/decode 过的模型上下文。system prompt、旧图片、旧回复已经进入 KV 后，下一轮通常只需 prefill 最新图片，不必重新计算完整历史。

`_state.turn_kv_counts` 记录各轮在 KV 中占用的 token 数，用于按轮淘汰旧缓存。

## 3. 一轮 evaluation 的完整时序

```text
当前 obs + 当前 instruction
        |
        v
generator.send((obs, instruction))
        |
        v
生成当前图片消息
        |
        v
model_client.complete([system, current image])
        |
        v
server 拼接/恢复上下文并运行模型
        |
        v
parse_output -> thought, action
        |
        v
环境执行 action，产生下一轮 obs
        |
        +-- reasoning=False 或 thought 为空
        |       保持当前 system/instruction
        |
        +-- reasoning=True 且 thought 非空
                thought 成为下一轮 instruction
                system prompt 随之改变
```

注意时间关系：产生 thought 的图片是本轮旧 `obs`；thought 被提升以后，与它拼接的是执行本轮 action 后得到的下一轮新 `obs`。

## 4. 服务端如何处理 messages

### 4.1 HTTP 入口

服务端收到客户端消息后，取出：

```python
sys_msgs = client_msgs[:sys_end]
cur_user = client_msgs[-1]
```

然后利用服务端历史重建逻辑上下文：

```python
messages = sys_msgs + copy.deepcopy(_state.history) + [copy.deepcopy(cur_user)]
```

所以正常非 streaming 情况下，模型的逻辑上下文是：

```text
当前 system prompt
+ 服务端保留的旧 user/assistant 轮次
+ 当前 image
```

### 4.2 Token 化和图片处理

`_tokenise()` 使用 Qwen chat template 将消息转成文本模板，并手动添加 assistant header：

```python
text = processor.apply_chat_template(...)
       + "<|im_start|>assistant\n"
```

随后：

1. 文本被 tokenizer 转成 token IDs；
2. image URL 被解码；
3. 图片被预处理成 `pixel_values` 和 `grid_thw`；
4. chat template 中的 image placeholder 被扩展为相应数量的 image tokens；
5. `_executor.prefill()` 写入 KV cache；
6. `_executor.run()` 或 `run_streaming()` 生成回复。

### 4.3 首 token 决定 action 或 thought

默认 `--force-action-thought-start` 开启时，正常采样的第一个 token 只允许二选一：

```text
<|action_start|>
<|thought_start|>
```

如果关闭该选项，第一个 token 可从完整词表采样。

`--force-thinking-steps N` 大于 0 时，如果前 N-1 轮都没有以 `<|thought_start|>` 开始，第 N 轮会强制选择 `<|thought_start|>`。例如设置 135，前 134 轮未思考时，第 135 轮强制思考。主动或强制思考、会话重置后重新计数；普通 sliding 窗口淘汰不会清零计数。设置 1 时每轮强制思考，小于等于 0 时关闭。

服务端只依据回复的第一个 token 判断该轮是否 started thinking。

## 5. 各种运行情况

### 情况 A：新任务开始

Evaluation 在每个任务开始前调用：

```python
model_client.reset()
```

它请求服务端 `POST /reset`，清空旧任务的：

- KV cache；
- `_state.history`；
- `_state.system_prompt`；
- 当前 episode 的轮次和 thinking 计数。

下一次请求是 cold start，只 prefill：

```text
原始任务 system prompt + 第一张 image
```

### 情况 B：模型只输出 action，没有 thought

条件：

```python
thought == ""
```

结果：

- 执行 action；
- instruction 不变；
- system prompt 不变；
- 服务端复用原 KV cache；
- 下一轮通常只 prefill 新 image。

这是成本最低的增量推理路径。

### 情况 C：`reasoning=True`，模型输出新 thought

当前轮先执行模型同时输出的 action。环境返回下一轮新截图后：

1. Evaluation 将 thought 写入下一轮 system prompt；
2. 服务端发现 `system != _state.system_prompt`；
3. 服务端清空旧 KV 和 `_state.history`；
4. 服务端丢弃请求入口已经拼接到局部 `messages` 中的旧历史；
5. 只使用以下内容重新 cold prefill：

```python
[
    {"role": "system", "content": latest_reasoning_system_prompt},
    {"role": "user", "content": latest_image},
]
```

即：

```text
最新 thought 形成的 system prompt + 执行动作后的最新 image
```

旧截图、旧 assistant 回复和旧 KV 都不会进入这个新 reasoning 阶段。

### 情况 D：连续多轮产生不同 thought

只要每轮形成的 system prompt 字符串与服务端记录不同，每次都会：

```text
清空历史/KV -> 最新 thought system + 最新 image -> cold prefill
```

因此连续改变 reasoning 会牺牲 KV 增量复用，但可以保证新阶段不受旧历史污染。

### 情况 E：新产生的 thought 与当前 instruction 完全相同

服务端通过 system prompt 字符串是否变化来识别新 reasoning 阶段：

```python
system != _state.system_prompt
```

如果模型再次生成了完全相同的 thought，最终 system prompt 也完全相同，服务端不会认为阶段发生变化，因此：

- 不会 reset；
- 会继续复用 KV；
- 会保留当前阶段的历史。

换言之，当前实现检测的是“system 内容变化”，不是“本轮是否产生过 thought”这一事件。

### 情况 F：产生过 thought 后，后续某轮 thought 为空

Evaluation 没有恢复原始任务，而是继续保留上一次 thought：

```text
instruction = 最近一次非空 thought
```

因为 system 不再变化，服务端从这一轮开始继续做普通增量推理和历史积累。

### 情况 G：`reasoning=False`

system prompt 的 thinking mode 是 `Instant`。即使解析结果意外包含非空 thought，以下条件仍为假：

```python
if reasoning and thought:
```

因此：

- thought 可以被记录并传给环境；
- thought 不会替换 instruction；
- 原始任务 system prompt 保持不变；
- 服务端不会因为该 thought 清空上下文。

注意：服务端的 `--force-thinking-steps` 是独立机制。即使 Evaluation 使用 `reasoning=False`，若服务端仍配置正数 N，它依然可能在达到阈值后强制 `<|thought_start|>`。但该 thought 不会被 Evaluation 提升为新目标。

### 情况 H：达到历史图片窗口上限

`--max-context-images N` 表示显式上下文最多保留 N 个带图片的轮次，其中包括当前图片。因此服务端 Python history 最多保留 `N - 1` 个已完成轮次。

下一轮请求到来时，如果 Python history 比 KV 中记录的轮次数少，服务端会从 KV 淘汰最旧轮次，使二者重新对齐，然后 prefill 当前图片。

Evaluation 的 `conversation_turns` 会通过 `--max-context-images` 传给服务端。

### 情况 I：KV 容量不足

- 非 streaming：`_check_capacity(..., auto_evict=False)` 不会自动腾空间，容量不足时返回 HTTP 507，提示裁剪历史或调用 `/reset`。
- Streaming：`auto_evict=True`，会优先逐轮淘汰最旧 KV；请求完成后还会按 `--kv-window` 继续淘汰过长上下文。

### 情况 J：显式 `POST /reset`

`POST /reset` 在下一次 HTTP chat 请求构造 `messages` 之前发生，因此下一次请求不会拼入旧服务端 history。这是真正的新 episode 清空。

### 情况 K：idle timeout

当距离上一次完成请求超过 `--idle-reset-secs`，下一次推理开始时会触发 `idle_timeout` reset。

当前非 streaming 路径有一个实现细节：HTTP 入口会先把旧 `_state.history` 复制进局部 `messages`，之后 `_handle_chat()` 才检查 idle timeout。reset 会清空状态对象，但不会清空已经创建的局部 `messages`。因此 idle reset 后，这份局部旧历史仍可能被重新 prefill。

这与 system prompt 变化路径不同：system 变化路径已经显式构造 `fresh_messages`，保证只保留最新 system 和 image。若 idle timeout 也要求彻底丢弃历史，需要另行采用相同的 fresh-message 处理。

### 情况 L：`--stateless`

Stateless 模式在每次请求前清空模型 KV，但有意保留 Python history。随后完整 history 会被重新 prefill。

因此这里的 stateless 含义是：

```text
不跨请求复用 KV 计算结果
```

而不是：

```text
完全不使用历史上下文
```

它适合用作无 KV 复用的性能或正确性基线。

### 情况 M：streaming 请求

Streaming 路径直接通过 SSE 逐 token 返回结果，并依赖服务端 KV 管理历史。它不会像非 streaming 路径一样把 user/assistant 对追加进 `_state.history`；连续上下文主要存在于 KV 和 `turn_kv_counts` 中。

system prompt 发生变化时，仍然执行相同规则：清空旧状态，只以最新 reasoning system prompt 和当前 image 重新 cold prefill。

当前 Genshin `model_client.complete()` 设置的是：

```python
"stream": False
```

所以正常 evaluation 使用的是非 streaming 分支。

### 情况 N：模型调用或解析异常

`send_processed_image()` 捕获异常后会把 action 设为空动作并继续循环：

```python
action = [EMPTY_ACTION] * 6
```

当前异常分支没有同时执行 `thought = ""`。如果异常发生前 `thought` 曾经非空，生成器可能在异常轮返回上一次遗留的 thought，进而让 Evaluation 误以为产生了新 reasoning。这是当前实现需要留意的边缘情况。

## 6. 正常 Adaptive Thinking 示例

假设原始目标是：

```text
前往蒙德城喷泉
```

### 第 1 轮

输入：

```text
system：当前目标 = 前往蒙德城喷泉
user：image 1
```

输出：

```text
thought：先沿道路前进并寻找城门
action：按住 W
```

环境执行 action，产生 `image 2`。

### 第 2 轮

Evaluation 将 thought 提升为目标。由于 system 改变，服务端清空旧阶段，只输入：

```text
system：当前目标 = 先沿道路前进并寻找城门
user：image 2
```

如果第 2 轮只输出 action，没有 thought，则第 3 轮继续沿用这个 system，并通过 KV 增量加入 `image 3`。

## 7. 状态变化速查表

| 情况 | instruction/system | 服务端 history | KV cache | 下一轮输入 |
|---|---|---|---|---|
| 新任务 `/reset` | 原始任务 | 清空 | 清空 | 原始 system + 首图 |
| action-only | 不变 | 保留并追加 | 复用并追加 | 缓存历史 + 新图 |
| 新 thought 且 reasoning 开启 | 替换为 thought | 清空 | 清空 | thought system + 新图 |
| thought 为空 | 保持最近目标 | 保留并追加 | 复用并追加 | 缓存历史 + 新图 |
| reasoning 关闭 | 保持原始任务 | 保留并追加 | 复用并追加 | 原 system + 新图 |
| 相同 thought 再次出现 | system 字符串不变 | 保留并追加 | 复用并追加 | 缓存历史 + 新图 |
| history 超窗口 | 不变 | 裁掉最旧轮次 | 对齐时淘汰最旧轮次 | 保留窗口 + 新图 |
| stateless | 不变 | 保留 | 每轮重建 | 完整 history + 新图 |
| system 变化 | 新 system | 清空 | 清空 | 新 system + 最新图 |

## 8. 关键结论

1. 模型真正读取的任务目标来自 system message，不是 `generator.send()` 中的局部 `instruction` 参数。
2. `generator.send((obs, instruction))` 中的 instruction 当前主要用于执行日志；影响模型下一轮行为的是更新后的 `messages[0]`。
3. 普通 action-only 轮次使用 KV 增量推理，只增加最新图片。
4. 新 thought 在 Adaptive Thinking 模式下会成为下一轮 system 目标。
5. system prompt 变化时，当前实现会彻底切断旧 reasoning 阶段，只保留“最新 reasoning system + 最新 image”。
6. 是否触发阶段切换取决于 system prompt 字符串是否变化；完全相同的 thought 不会触发 reset。
7. 服务端的强制 thinking 设置与 Evaluation 的 `reasoning` 开关是两个独立层面的配置。

## Reasoning sliding：旧历史旋转，最新 reasoning 重新 prefill

`--context-scheme reasoning_sliding` 保留最近 `--reasoning-history-rounds` 轮 thought。
出现新的非空且不同的 thought 时，按以下顺序处理：

1. 如果 history 超出轮数上限，先淘汰最早的 reasoning 轮次。保留部分的 KV 向前搬移，
   K 按被删除轮次的 M-RoPE 位置跨度回旋，紧接在 system prompt 后；system 本身不移动。
2. 删除当前连续执行段，包括刚生成的最新 reasoning 轮次的 KV/MTP 和未写入的尾 token。
   最新 reasoning 的原始 user（含 obs）与完整 assistant 回复保留在消息历史中，标记为待重算。
3. 下一请求将这份完整 user/assistant 对与新 obs 拼在一起 prefill，位置从旧 history 尾部继续。
   不复用最新 reasoning 在旧执行段中生成的 KV。之后的普通 action 请求继续增量 prefill。

例如原缓存为 `system | H1 H2 H3 | action... | H4`，历史上限为 3：
先删除 H1 并回旋剩余位置，再删除 action 段与旧 H4 缓存。
下一轮使用 `system | H2 H3` 的保留 KV，重新 prefill `H4 的 user/assistant | 新 obs`。

连续段达到 `--force-thinking-steps` 上限时，同样删除执行段并重新 prefill 最新 thought 对。
KV 容量不足时先移除最早的旧 thought，再清理执行段并安排最新 thought 重算；若仍不足，
继续从最早的旧 thought 淘汰。最新 thought 对与当前请求单独仍放不下时返回 507。
历史上限为 0 时不保留或重算 thought 对，只保留 system 前缀。

最新 thought 的 KV/RoPE 以独立轮次记账，图像使用压缩后的 M-RoPE 跨度；
其 MTP 桶计为 0，因为联合 prefill 的 draft seed 属于新 obs。
GDN recurrent/conv 状态仍沿用 sliding 的保留策略，未回滚或完整重建；
因此这不是与完整历史冷启动等价的重算。流式和非流式路径使用相同流程。
`/health.reasoning_replay_pending` 表示最新 thought 是否正在等待下一请求重算。

## History reasoning 全量重新 prefill 模式

`--context-scheme reasoning_reprefill` 使用与 `reasoning_sliding` 相同的历史选择规则：
保留最近 `--reasoning-history-rounds` 轮不同的非空 thought，每轮包含原始用户图像和完整 assistant 回复。
出现新 thought、连续段达到 `--force-thinking-steps` 上限，或容量不足而丢弃连续执行段时，
清空 KV、MTP、GDN 和位置计数。下一帧从位置 0 重新 prefill system、全部保留的 reasoning 轮次及当前用户帧，
不搬移或旋转旧 reasoning KV。段内普通 action 帧仍使用增量缓存；重复 thought 不触发新段。
历史消息、thought 去重状态和 episode/强制思考计数在缓存清空时保留。

使用当前 GPU1 配置启动：

```bash
bash serve_gpu1_reasoning_reprefill.sh
```

也可在通用启动命令上指定：

```bash
MODEL_PATH=/path/to/checkpoint bash start.sh \
  --context-scheme reasoning_reprefill --reasoning-history-rounds 15 \
  --force-thinking-steps 120
```

日志中段切换的 `reasoning_segment.kv_reused` 为 `false`，下一请求 `cold_start` 为 `true`。
此模式会增加段切换后第一帧的 prefill 开销。`turn_kv_counts` 的首个桶包含整段重新 prefill 的历史，
因此 `cached_turns` 表示缓存记账桶数；历史 thought 轮数以 `reasoning_rounds` 为准。

## Reasoning reprefill + action sliding

`--context-scheme reasoning_reprefill_action_sliding` 在新 thought 出现时保留最近的 reasoning 轮次，
清空 KV/MTP/GDN，并在下一帧重新 prefill 全部保留历史。没有新 thought 时，action 帧按
`--action-window-frames` 指定的窗口逐帧滑动，不再因为执行段达到帧数上限而清空整个段。

默认窗口为 120 帧，包含当前输入帧：第 121 帧进入前移除第 1 个 action 轮次，保留最近 119 轮再输入当前帧。
reasoning 历史不计入 action 窗口。重算出的 reasoning 前缀单独记账，滑动只删除最旧的 action KV/MTP，
并对其后 action 的 RoPE 位置回旋；reasoning 前缀不动，GDN 在 action 滑动期间保持。
出现不同的非空 thought 才结束该段；重复 thought 按原有去重规则继续留在 action 窗口。
容量不足时也逐轮移除最旧 action，直到可容纳请求；若 reasoning 前缀加当前请求仍放不下，返回 507。

```bash
ACTION_WINDOW_FRAMES=120 bash serve_gpu1_reasoning_reprefill_action_sliding.sh
```

通用启动参数：

```bash
MODEL_PATH=/path/to/checkpoint bash start.sh \
  --context-scheme reasoning_reprefill_action_sliding \
  --reasoning-history-rounds 15 --action-window-frames 120
```

此模式的窗口与 `--force-thinking-steps` 独立。专用启动脚本默认关闭强制思考（`-1`），
等待模型自行产生新 reasoning；如需定期强制思考，仍可显式设置 `FORCE_THINKING_STEPS`。
`/health` 和启动日志中的 `action_window_frames` 显示窗口长度。
