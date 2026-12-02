#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
if [[ -f "$root/.env.r0.local" ]]; then
  set -a; source "$root/.env.r0.local"; set +a
fi
exec "${MCU_ENV_PREFIX:?Set MCU_ENV_PREFIX}/bin/python" scripts/run_experiment_matrix.py "$@"
