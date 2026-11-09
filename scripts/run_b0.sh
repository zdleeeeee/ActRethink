#!/usr/bin/env bash
set -euo pipefail
act_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Planning/help do not need a display or any Minecraft processes.
for act_arg in "$@"; do
  if [[ "$act_arg" == --dry-run || "$act_arg" == --help || "$act_arg" == -h ]]; then
    unset PYTHONPATH
    exec "${MCU_ENV_PREFIX:-$HOME/miniconda3/envs/mcu}/bin/python" "$act_root/scripts/run_b0.py" "$@"
  fi
done
exec bash "$act_root/scripts/mcu_python.sh" "$act_root/scripts/run_b0.py" "$@"
