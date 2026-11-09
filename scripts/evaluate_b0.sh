#!/usr/bin/env bash
set -euo pipefail
act_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
unset PYTHONPATH
exec "${MCU_ENV_PREFIX:-$HOME/miniconda3/envs/mcu}/bin/python" \
  "$act_root/evaluation-main/eval/minecraft/mcu_evaluation.py" "$@"
