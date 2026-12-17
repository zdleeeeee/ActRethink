# Vendored MCU Watcher

Source: https://github.com/T-Eric/mcu-watcher

Imported commit: `c54965d8f51ff0be10383a51f68ff6901cda3120`.
License: MIT; preserve `LICENSE` and `adapter/LICENSE`.

The clean nested Git metadata was moved to the parent repository's ignored
`.tmp/mcu-watcher-upstream-git` on 2026-12-12. This is ordinary vendored source,
not a submodule. No upstream source has been removed.

Local change: `WatcherRunner(..., manage_boundaries=False)` allows the parent
environment to distinguish truncation from failure. The default remains true
for existing users; task predicates and the Fabric catalog are unchanged.

2026-12-15: added `facts.py`, `predicates.py`, and `task_evaluation.py` as
independent Python interfaces for observed facts, three-valued predicates and
fixed task evaluation. Original stock scenario definitions and Fabric catalog
semantics are unchanged. ActRethink's simplified profiles have separate versions.

ActRethink integration lives in its own environment adapter. The Fabric 26.3
catalog and the six MineStudio 1.16.5 scenarios have different sensor coverage;
the latter does not implement the complete Fabric task catalog.
