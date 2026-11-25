#!/usr/bin/env bash
# Local WSL setup is kept in ignored .env.r0.local; no formal runs start implicitly.
set -euo pipefail
act_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$act_root"
config="${R0_LOCAL_CONFIG:-$act_root/.env.r0.local}"
[[ -f "$config" ]] || { echo "Missing local configuration: $config" >&2; exit 1; }
set -a
source "$config"
set +a
mode="${1:-check}"
shift || true
case "$mode" in
  check|check-runtime)
    "$MCU_ENV_PREFIX/bin/python" -c 'import cv2, numpy, av, yaml, orjson, requests; import minestudio; from minestudio.simulator import MinecraftSim; print("Minecraft imports OK:", minestudio.__file__)'
    "$BF16_PYTHON" -c 'import torch, transformers, fastapi, uvicorn; from transformers import Qwen3_5ForConditionalGeneration; print("Actor imports OK:", torch.__version__, transformers.__version__); assert torch.cuda.is_available(); x=torch.ones((16,16),device="cuda"); print("GPU:",torch.cuda.get_device_name(0),"matmul:",(x@x)[0,0].item())'
    "$JAVA_HOME/bin/java" -version
    command -v xvfb-run ffmpeg
    if [[ "${R0_ACTOR_BACKEND:-bf16}" == fp8 ]]; then
      (cd "${FP8_ROOT:?}" && "${FP8_PYTHON:?}" check_install.py --imports-only)
      echo "Original FP8 source: $(git -C "$FP8_ROOT" rev-parse HEAD)"
    fi
    if [[ "$mode" == check ]]; then
      "$BF16_PYTHON" -c 'import json,os; from pathlib import Path; p=Path(os.environ["MODEL_PATH"]); v=json.loads((p/"download_verification.json").read_text()); assert v["revision"]==os.environ["R0_MODEL_REVISION"]; assert all((p/f["name"]).stat().st_size==f["size"] for f in v["verified"]); print("Model download verified:",v["revision"])'
    fi
    ;;
  serve)
    [[ -f "$MODEL_PATH/download_verification.json" ]] || { echo 'Model download is incomplete; run check first.' >&2; exit 1; }
    case "${R0_ACTOR_BACKEND:-bf16}" in
      fp8) exec bash scripts/serve_stage4_fp8.sh "$@" ;;
      bf16) exec bash scripts/serve_stage3_bf16.sh "$@" ;;
      *) echo "Unknown R0_ACTOR_BACKEND: $R0_ACTOR_BACKEND" >&2; exit 2 ;;
    esac
    ;;
  adapter)
    exec bash scripts/mcu_python.sh scripts/minecraft_adapter_smoke.py --output-dir "$HOME/actrethink-runtime/checks/adapter-$(date +%Y%m%d_%H%M%S)" "$@"
    ;;
  run)
    # Pass task and budgets explicitly; realtime is also the underlying CLI default.
    exec bash scripts/mcu_python.sh evaluation-main/eval/minecraft/run_batch.py --time-mode realtime --evaluation-mode mcu --game-timeout 60 --wall-timeout 60 "$@"
    ;;
  *) echo 'Usage: bash scripts/r0_local.sh {check|check-runtime|serve|adapter|run [batch arguments]}' >&2; exit 2 ;;
esac
