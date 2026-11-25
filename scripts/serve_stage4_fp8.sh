#!/usr/bin/env bash
set -euo pipefail
act_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
original_root="$act_root/qwen3.5-weihao-history_reasoning_1004"
if [[ -n "${FP8_ROOT:-}" && "$(realpath "$FP8_ROOT")" != "$(realpath "$original_root")" ]]; then
  echo "R0 requires original repository server: $original_root" >&2; exit 1
fi
export FP8_ROOT="$original_root"
: "${FP8_PYTHON:?Set FP8_PYTHON to its verified Python interpreter}"
: "${MODEL_PATH:?Set MODEL_PATH to the verified stage4 checkpoint}"
[[ -f "$FP8_ROOT/server.py" ]] || { echo "Missing original FP8 server: $FP8_ROOT" >&2; exit 1; }
# The bundled FA3 build is Hopper-only; explicitly use its FA2 path on 5090.
export ATTENTION_BACKEND="${ATTENTION_BACKEND:-fa2}"
export LLM_PREFILL_GRAPH="${LLM_PREFILL_GRAPH:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MAX_LEN="${MAX_LEN:-131072}"
export TRAIN_LEN="${TRAIN_LEN:-131072}"
export MAX_CONTEXT_IMAGES="${MAX_CONTEXT_IMAGES:-135}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
if [[ -n "${CUDA_HOME:-}" ]]; then export PATH="$CUDA_HOME/bin:$PATH"; fi
cd "$FP8_ROOT"
exec "$FP8_PYTHON" server.py --host "${HOST:-127.0.0.1}" --port "${PORT:-8002}" \
  --context-scheme reasoning_reprefill --max-context-images "$MAX_CONTEXT_IMAGES" \
  --reasoning-history-rounds "${REASONING_HISTORY_ROUNDS:-15}" \
  --force-thinking-steps "${FORCE_THINKING_STEPS:--1}" --idle-reset-secs 3600 \
  --log-file "${FP8_LOG_FILE:?Set FP8_LOG_FILE to a dedicated run log}" "$@"
