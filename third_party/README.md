# Minecraft dependencies

Downloaded on 2026-11-03. Source checkout only; runtime dependencies, game
assets, rendering, and simulator startup have not been installed or verified.

| Repository | Upstream | Commit |
| --- | --- | --- |
| MineStudio | https://github.com/CraftJarvis/MineStudio | `278aa8553668d591339dbf30d281594ed06ee882` |
| MCU | https://github.com/CraftJarvis/MCU | `9321ac9e4d1f4b23e1f444b65567ababcf79985c` |

MineStudio is a full clone. MCU is a shallow clone because the original full
clone encountered a TLS connection failure. Both checkouts are ignored by the
parent repository; this file records their provenance.

To reproduce from the ActRethink directory:

```bash
git clone https://github.com/CraftJarvis/MineStudio.git third_party/MineStudio
git -C third_party/MineStudio checkout 278aa8553668d591339dbf30d281594ed06ee882
git clone https://github.com/CraftJarvis/MCU.git third_party/MCU
git -C third_party/MCU checkout 9321ac9e4d1f4b23e1f444b65567ababcf79985c
```

Next: create an isolated Python environment, install JDK 8 and rendering
dependencies following MineStudio's installation documentation, then verify a
simulator reset/step smoke test before integrating the stage3 model.

MCU includes its own `minestudio` tree. Check import resolution and compatibility
before installing or running both repositories together.
