# Asynchronous Reflection for Real-Time Game Agents

## Minecraft environment

Use official MineStudio 1.1.6 installed in the Conda `mcu` environment for the
runtime. MCU supplies task configurations and evaluation scripts. Its bundled
`minestudio` snapshot is incomplete; do not put the MCU root on `PYTHONPATH`.
See [MCU_RUNNING.md](MCU_RUNNING.md) for verified setup and execution commands.

MCU upstream: https://github.com/CraftJarvis/MCU

Pinned source: `9321ac9e4d1f4b23e1f444b65567ababcf79985c`.
The `MCU/` checkout is ignored; local task-runner changes are preserved in
`patches/mcu-run-task.patch`. A separate MineStudio Git checkout is unnecessary.

```bash
git clone https://github.com/CraftJarvis/MCU.git MCU
git -C MCU checkout 9321ac9e4d1f4b23e1f444b65567ababcf79985c
git -C MCU apply ../patches/mcu-run-task.patch
```
