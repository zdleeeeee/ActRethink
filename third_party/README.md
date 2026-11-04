# Minecraft dependencies

Downloaded on 2026-11-03. Source checkout only; runtime dependencies, game
assets, rendering, and simulator startup have not been installed or verified.

| Repository | Upstream | Commit |
| --- | --- | --- |
| MCU | https://github.com/CraftJarvis/MCU | `9321ac9e4d1f4b23e1f444b65567ababcf79985c` |

MCU is a shallow clone because the original full clone encountered a TLS
connection failure. It is ignored by the parent repository; this file records
its provenance. The separate MineStudio checkout was removed on 2026-11-03;
we will initially use MCU's bundled `minestudio` source tree.

To reproduce from the ActRethink directory:

```bash
git clone https://github.com/CraftJarvis/MCU.git third_party/MCU
git -C third_party/MCU checkout 9321ac9e4d1f4b23e1f444b65567ababcf79985c
```

Next: create an isolated Python environment, install JDK 8 and rendering
dependencies following MineStudio's installation documentation, then verify a
simulator reset/step smoke test before integrating the stage3 model.

MCU includes simulator, callbacks, and MineRL source, but has no top-level
installation metadata. Its upstream README still instructs `pip install
MineStudio`. Dependency installation remains to be resolved and pinned in the
isolated environment; deleting the separate clone does not install dependencies.

When running MCU scripts, put the absolute MCU repository root first on
`PYTHONPATH` and verify `minestudio.__file__` points into this checkout. Do not
assume launching a script under `MCU_benchmark/` automatically imports the bundled
package. Simulator startup has not yet been tested.
