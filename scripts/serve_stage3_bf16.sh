#!/usr/bin/env bash
set -euo pipefail
act_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
act_python="${BF16_PYTHON:-$act_root/qwen3.5-weihao-history_reasoning_1004/.venv/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
exec "$act_python" "$act_root/model_serving/bf16_server.py" \
  --model-path "${MODEL_PATH:-/public1/zed/Qwen3.5-9B-General-Game-Stage3}" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8002}" \
  --max-len "${MAX_LEN:-131072}" \
  --cache-mode "${KV_CACHE_MODE:-prefix}" \
  --force-thinking-steps "${FORCE_THINKING_STEPS:-135}" \
  --reasoning-history-rounds "${REASONING_HISTORY_ROUNDS:-15}" \
  --max-context-images "${MAX_CONTEXT_IMAGES:-135}" \
  --log-file "${BF16_LOG_FILE:-$act_root/logs/stage3-bf16-server.jsonl}" "$@"
