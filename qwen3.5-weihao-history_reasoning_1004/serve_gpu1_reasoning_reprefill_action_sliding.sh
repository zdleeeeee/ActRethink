#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

: "${MODEL_PATH:=/mnt/raid/data/zwt/hf_cache/hub/models--WeihaoTan--gg_r_his_3epoch/snapshots/48394c24d20f2f55f732200e0eda47c60e12e218}"
export MODEL_PATH
export CUDA_VISIBLE_DEVICES=1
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
  --context-scheme reasoning_reprefill_action_sliding \
  --reasoning-history-rounds "${REASONING_HISTORY_ROUNDS:-15}" \
  --force-thinking-steps "${FORCE_THINKING_STEPS:--1}" \
  --action-window-frames "${ACTION_WINDOW_FRAMES:-120}" \
  --max-context-images "${MAX_CONTEXT_IMAGES:-135}" \
  --kv-window "$MAX_LEN" \
  --idle-reset-secs "${IDLE_RESET_SECS:-3600}" \
  --log-file "${LOG_FILE:-logs/gpu1-gg-r-his-3epoch-ckpt340-reasoning-reprefill-action-sliding.jsonl}" \
  --run-note "physical_gpu=1 model=$MODEL_PATH reasoning_history=${REASONING_HISTORY_ROUNDS:-15} action_window=${ACTION_WINDOW_FRAMES:-120} force_thinking=${FORCE_THINKING_STEPS:--1} code=history_reasoning_1004 cache=reprefill_action_sliding checkpoint=340" \
  "$@"
