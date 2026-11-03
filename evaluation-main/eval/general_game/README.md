# General game

先手动打开任意 PC 游戏并进入可操作画面，再从仓库根目录启动：

```powershell
python -m eval.general_game.run_eval_async --game "GTA5" --instruction "自由探索"
```

模型连接就绪后有 5 秒切回游戏。持续截图、请求模型、执行键鼠动作，直到按下全局 **Ctrl+F12**（左右 Ctrl 均可），也支持终端 Ctrl+C。停止时释放模型按住的键鼠，游戏保持打开。模型请求等待期间也可停止；已发送的服务器请求可能继续计算，但返回结果不会再执行。

系统提示词必须从 `eval/system_prompts` 目录选择。不指定 `--game` 时会列出目录中的游戏，输入编号或完整游戏名后继续；指定 `--game` 时直接读取对应的 `<游戏名>.txt`，名称不存在则报错。

```powershell
python -m eval.general_game.run_eval_async --instruction "探索当前场景"
python -m eval.general_game.run_eval_async --game "黑神话" --start-delay 10 --monitor-index 1
```

模型配置沿用仓库根目录 `.env` 中的 `MODEL_BASE_URL` / `MODEL_API_URL`、`MODEL_NAME`、`MODEL_API_KEY` 等，连接现有模型服务；服务需支持原有 `/health` 配置检查和 `/reset` 协议。

游戏环境实现在 `env/general_game/general_game_env.py` 的 `GeneralGameEnv(gym.Env)`，评测入口只负责选提示词、调用模型和保存轨迹。环境沿用原神和 2077 的 `reset(task=None, seed=None, options=None)`、`step` 五元组、`_execute`、`_execute_one_step`、`_execute_no_op_action`、`render`、`close` 接口，默认观察频率 5Hz、动作频率 30Hz，使用同一键鼠封装。与已有环境一致，最后一个时间片的按键保持到下一次动作更新，停止、异常或达到步数上限时释放。

`run_eval_async` 不启动游戏、不读档、不初始化任务、不暂停进程，不依赖原神消息监控或 2077 CET bridge。游戏在模型推理时继续运行。倒计时结束后，环境在 `reset` 时记录当前前台游戏窗口，并在动作执行前重新聚焦该窗口。也可传 `--process-name` 按进程名定位窗口。

环境支持与现有环境一致的 WGC、DXCam、OBS 截图后端，以及测试用的 `capture='none'` / `enable_input=False`。评测入口默认使用 WGC，`--monitor-index` 从 1 开始；游戏应位于所选屏幕上。

默认无限运行；`--max-steps N` 可限制模型轮数，`--no-reasoning` 切换 Instant 模式。实时入口轨迹默认保存到 `execution_data/general_game_async_<时间>.jsonl`，也可用 `--execution-data-path` 指定。

实时异步入口示例：

```powershell
python -m eval.general_game.run_eval_async --game "GTA5" --instruction "自由探索"
```

异步入口首轮执行空动作，同时推理初始截图；之后每轮执行上一轮推理产生的动作，同时推理当前截图。推理较慢时会等本轮结果，再进入下一轮，游戏始终不暂停。`--max-steps` 包含首轮空动作，最后一轮产生的动作不会执行。Ctrl+F12 和 Ctrl+C 仍可停止并释放按键。日志默认保存到 `execution_data/general_game_async_<时间>.jsonl`，`observation_index` 表示本轮推理的截图编号（从 0 开始），`executed_action_observation_index` 表示本轮实际执行动作所依据的截图编号（首轮为 null）；`action_string` 是本轮新推理出的动作。

需要像原神异步评测一样在步骤之间暂停游戏时，使用以下入口（游戏必须已打开并进入可操作画面）。参数解析、提示词加载和启动逻辑已合并到此文件，原 `run_eval.py` 已删除：

```powershell
python -m eval.general_game.model_evaluation_pause_tasks_async --process-name "GTA5.exe" --game "GTA5" --instruction "自由探索"
```

`--process-name` 必填，填写任务管理器“详细信息”中的游戏进程名（包含 `.exe`，不区分大小写）。它同时用于定位游戏窗口和暂停/恢复进程；找不到可见窗口或多个游戏实例同名时会报错。`--game` 仅用于选择系统提示词，省略时交互选择。入口不加载任务、不读档、不启动游戏；默认指令为“自由游玩”，模型就绪后立即自动聚焦游戏，`--start-delay` 默认 0。

暂停版沿用异步入口的首轮空动作和延后一轮执行规则：执行动作时恢复游戏，同时推理上一张截图；步骤结束后暂停游戏等待推理结果。Ctrl+F12、Ctrl+C、异常或步数上限退出时恢复游戏并释放按键。默认无限运行，日志写入 `execution_data/general_game_pause_async_<时间>.jsonl`。底层 `GeneralGameEnv` 使用 `pause_waiting=True, process_name="GTA5.exe"` 启用此模式，仍不接受任务对象。

2077 的任务评测也有异步入口，复用同步版本的任务集、读档和统计参数，默认在步骤之间暂停游戏：

```powershell
python -m eval.cyberpunk.model_evaluation_pause_tasks_async --task-set story32 --test-rounds 1 --evaluation-model-name cyberpunk_async --no-reasoning
```

2077 异步版本采用同样的首轮空动作、延后一轮执行和日志编号规则。默认输出为 `task_results/cyberpunk_async.jsonl` 和 `execution_data/cyberpunk_async.jsonl`，可通过原有路径参数覆盖。
