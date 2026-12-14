# Asynchronous Reflection for Real-Time Game Agents

## Minecraft environment

Use official MineStudio 1.1.6 installed in the Conda `mcu` environment for the
runtime. MCU supplies task configurations and evaluation scripts. Its bundled
`minestudio` snapshot is incomplete; do not put the MCU root on `PYTHONPATH`.
See [MCU_RUNNING.md](MCU_RUNNING.md) for verified setup and execution commands.
Local Windows/WSL2 preparation and realtime R0 commands are documented in
[scripts/R0_LOCAL.md](scripts/R0_LOCAL.md).
Single-GPU Simple30 batch collection: [scripts/R0_BATCH.md](scripts/R0_BATCH.md).

MCU upstream: https://github.com/CraftJarvis/MCU

Pinned source: `9321ac9e4d1f4b23e1f444b65567ababcf79985c`.
The `MCU/` checkout is ignored; local task-runner changes are preserved in
`patches/mcu-run-task.patch`. A separate MineStudio Git checkout is unnecessary.

```bash
git clone https://github.com/CraftJarvis/MCU.git MCU
git -C MCU checkout 9321ac9e4d1f4b23e1f444b65567ababcf79985c
git -C MCU apply ../patches/mcu-run-task.patch
git -C MCU apply ../patches/mcu-build-wall-init.patch
```

## Stage 03 learning framework

弱项驱动的Watcher评测、S2课程、经验审核与LoRA SFT入口：
[使用与验收说明](docs/STAGE03.md)。从根目录运行 `python -m actrethink --help`。
当前CPU框架已实现；真实游戏、目标模型训练和能力提升需分别验收。
