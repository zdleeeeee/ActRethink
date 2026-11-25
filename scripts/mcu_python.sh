#!/usr/bin/env bash
set -euo pipefail
# Keep the incomplete MCU/minestudio snapshot out of the runtime import path.
unset PYTHONPATH
mcu_prefix="${MCU_ENV_PREFIX:-$HOME/miniconda3/envs/mcu}"
export PATH="$mcu_prefix/bin:$PATH"
export JAVA_HOME="${JAVA_HOME:-$mcu_prefix}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export LIBGL_ALWAYS_SOFTWARE=1
export ALSOFT_DRIVERS=null
exec xvfb-run -a -s '-screen 0 1280x720x24' "$mcu_prefix/bin/python" "$@"
