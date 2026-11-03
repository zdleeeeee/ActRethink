# GameAgent Evaluation

`evaluation` 是 Genshin Impact 和 Cyberpunk 2077 的统一环境与评测仓库，包含两个游戏的环境封装、任务配置、评测入口，以及可复用的共享模块。

原神与 2077 的评测入口均支持全局 **Ctrl+F12** 停止，游戏处于前台时也有效；终端处于前台时也可按 **Ctrl+C**。停止后恢复暂停的游戏并释放模型按住的键鼠。任务评测和直接游玩在等待模型返回时也可停止，迟到的模型结果不会再执行。原神旧实时入口同样支持停止。

## 安装

所有命令默认从仓库根目录 `evaluation/` 运行：

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

Genshin 需要将 `GC-Hui` 放在与 `evaluation` 平行的目录下。

游戏专属配置和更详细说明见：

- [README_genshin.md](README_genshin.md)
- [README_cyberpunk.md](README_cyberpunk.md)
- [General game：手动打开任意游戏，启动模型，Ctrl+F12 停止](eval/general_game/README.md)

## 仓库结构

```text
evaluation/
├── env/
│   ├── const_var.py                  # 共用的动作常量。
│   ├── game_suspend.py               # 共用的进程查找、暂停和恢复工具。
│   ├── input_wrapper.py              # 共用的键鼠输入封装。
│   ├── task_registry.py              # 共用的 TaskRegistry 类。
│   ├── utils.py                      # 共用的运行辅助函数。
│   ├── capture_test/                 # 截图后端测试脚本。
│   ├── genshin/
│   ├── cyberpunk/
│   └── general_game/                # 通用游戏环境 GeneralGameEnv。
├── eval/
│   ├── genshin/
│   ├── cyberpunk/
│   ├── general_game/                # 任意游戏的手动启动入口。
│   ├── evaluation_results_analysis.py # 评测 JSONL 结果统计和 CSV 汇总工具。
│   ├── utils.py                       # 模型输出解析工具。
│   └── visualize_evaluation_jsonl.py  # 将评测 JSONL 轨迹可视化为视频的工具。
├── requirements.txt
├── setup.py
├── README_genshin.md                # Genshin 环境说明。
├── README_cyberpunk.md              # Cyberpunk 环境和 CET bridge 说明。
└── README.md
```
