#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
if [[ -f "$root/.env.r0.local" ]]; then
  set -a; source "$root/.env.r0.local"; set +a
fi
exec "${MCU_ENV_PREFIX:-$HOME/miniconda3/envs/mcu}/bin/python" "$root/scripts/run_r0_suite.py" "$@"
