# Genshin 环境说明

Instruction / Reasoning 两套服务端及评测启动命令见
[Qwen3.5 启动说明](QWEN_SERVER_LAUNCH.md)。

## 安装

暂停评测（同步、异步和 direct 入口）的上下文窗口和强制思考由 Qwen3.5
服务端管理。evaluation 不再接受 `--conversation-turns` 和
`--context-reset-turns`，只在新任务或 direct 会话开始时调用 `/reset`。

| 配置位置 | 参数 |
| --- | --- |
| evaluation | 任务集、`--test-rounds`、`--reasoning`、存档恢复、日志路径 |
| evaluation `.env` | `MODEL_BASE_URL`、`MODEL_MAX_TOKENS`、`MODEL_TIMEOUT` |
| Qwen3.5 启动参数 | `--force-thinking-steps`、`--max-context-images`、`--context-scheme`、`--cycle-images`、`--idle-reset-secs` |
| Qwen3.5 环境变量 | `MODEL_PATH`、`MAX_LEN` |

滑动窗口使用 `--context-scheme sliding --max-context-images N`；周期清空使用
`--context-scheme sawtooth --cycle-images N`。Instant 评测（`--no-reasoning`）
应配合服务端 `--force-thinking-steps -1`。重置会清零强制思考计数，因此周期
清空间隔不应短于希望触发的强制思考间隔。

这些入口启动时要求 `/health` 返回 Qwen3.5 的上下文和思考配置，检查模式
冲突，并将实际配置追加保存到 `<执行日志路径>.server.jsonl`。读取失败或
配置冲突会终止启动。该检查也用于赛博朋克暂停评测。
当前 Qwen3.5 服务端不读取请求中的 `temperature` / `top_p`，也不通过
请求中的 `model` 切换已加载模型。

所有命令默认从仓库根目录 `evaluation/` 运行：

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

将 `GC-Hui` 安装至和根目录 `evaluation` 平行的路径下。

## 仓库结构

```text
evaluation/
├── env/
│   ├── const_var.py                # 两个环境共用的动作常量。
│   ├── game_suspend.py             # 两个环境共用的进程暂停、恢复和进程查找工具。
│   ├── input_wrapper.py            # 两个环境共用的键鼠输入封装。
│   ├── task_registry.py            # 两个环境共用的任务注册器类。
│   ├── utils.py                    # 两个环境共用的运行辅助函数。
│   ├── capture_test/               # 不同截图后端的测试脚本，主要使用 dxcam。
│   └── genshin/
│       ├── genshin_env.py          # 原神环境封装，负责观测、动作执行和任务交互。
│       ├── tasks/
│       │   ├── genshin_task.py     # 任务基类，包含通用任务逻辑和工具方法。
│       │   ├── *_*.py              # 各类具体任务实现。
│       │   ├── config.yaml         # 任务运行所需的公共配置。
│       │   └── task_config/        # 各个任务实例的 YAML 配置。
│       ├── onekey_reset.py         # 一键自动重启游戏登录对应账号和存档。
│       ├── message_monitor.py      # 本地消息监听服务。
│       ├── proxy_settings.py       # 系统代理开关工具。
│       └── __init__.py
├── eval/
│   ├── genshin/
│   │   ├── evaluation_tasks.py     # 预定义的原神评测任务集合。
│   │   ├── model_evaluation_pause_tasks.py # inference 时环境暂停版本的任务 eval。
│   │   ├── model_evaluation_pause_free_exploration.py # inference 时环境暂停版本的大世界探索 eval。
│   │   ├── model_evaluation_realtime.py # real-time inference 版本的任务 eval。
│   │   └── prompt.py               # 原神评测使用的系统提示词。
│   ├── evaluation_results_analysis.py 
│   ├── visualize_evaluation_jsonl.py
│   └── utils.py
├── requirements.txt                 # 根目录统一依赖文件。
├── setup.py                         # 根目录安装入口。
├── README_genshin.md                # 原神环境说明。
├── README_cyberpunk.md              # Cyberpunk 环境和 CET bridge 说明。
└── README.md
```

### 说明

- `env/genshin` 存放原神环境运行相关代码，包括环境封装、任务系统、恢复工具和服务入口。
- `env/genshin/tasks` 存放所有具体任务实现，以及任务实例对应的 YAML 配置。
- `eval/genshin` 存放原神评测相关代码，包括评测脚本、任务集合定义和提示词。
- `env/utils.py` 存放两个环境共用的运行辅助函数，例如 `run_with_timeout`。
