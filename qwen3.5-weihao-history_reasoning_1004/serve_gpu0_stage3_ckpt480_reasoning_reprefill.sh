#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

: "${MODEL_PATH:=/mnt/raid/data/zwt/models/Qwen3.5-9B-General-Game-Stage3/checkpoint-480}"
export MODEL_PATH
export CUDA_VISIBLE_DEVICES=0
# Use the full MTP vocabulary rather than the 4096-token shortlist.
export DRAFT_VOCAB=0
export MAX_LEN="${MAX_LEN:-131072}"
export TRAIN_LEN="${TRAIN_LEN:-131072}"
export PYTHONUNBUFFERED=1
export PYTHON_BIN="${PYTHON_BIN:-/home/wtzhang/opensima/qwen3.5/.venv-fa3/bin/python}"
export PORT="${PORT:-8002}"
mkdir -p logs

exec bash start.sh \
  --host "${HOST:-0.0.0.0}" \
  --port "$PORT" \
  --context-scheme reasoning_reprefill \
  --reasoning-history-rounds "${REASONING_HISTORY_ROUNDS:-15}" \
  --force-thinking-steps "${FORCE_THINKING_STEPS:-135}" \
  --max-context-images "${MAX_CONTEXT_IMAGES:-135}" \
  --kv-window "$MAX_LEN" \
  --idle-reset-secs "${IDLE_RESET_SECS:-3600}" \
  --log-file "${LOG_FILE:-logs/gpu0-stage3-ckpt480-reasoning-reprefill-force135.jsonl}" \
  --run-note "physical_gpu=0 model=$MODEL_PATH reasoning_history=${REASONING_HISTORY_ROUNDS:-15} continuous_limit=${FORCE_THINKING_STEPS:-135} code=history_reasoning_1004 cache=reprefill checkpoint=480" \
  "$@"
