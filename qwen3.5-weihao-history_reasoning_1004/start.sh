#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export APP_DIR="${APP_DIR:-$SCRIPT_DIR}"
[[ -f "$APP_DIR/server.py" ]] || { echo "Missing server.py in $APP_DIR" >&2; exit 1; }
export APP_DIR="$(cd -- "$APP_DIR" && pwd)"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    cat <<'EOF'
Usage: MODEL_PATH=/path/to/checkpoint bash start.sh [server arguments]
Defaults: FA3, ViT/LLM/decode graphs, sliding135, 128K, rebalanced draft4096.
Uses .venv/bin/python if installed; override with PYTHON_BIN or VENV_DIR.
Alternative download: MODEL_REPO=owner/repo [MODEL_REVISION=sha] [MODEL_CHECKPOINT=subdir].
Install: bash install_inference.sh  |  Verify: .venv/bin/python check_install.py --smoke
Environment settings override runtime_defaults.py. See INSTALL.md for portability.
History reasoning: --context-scheme reasoning_sliding --reasoning-history-rounds 15
  Reasoning history rounds are configurable (>=0); --force-thinking-steps N also
  caps current segments at N frames. <=0 disables the cap. No separate frame limit.
  Use --context-scheme reasoning_reprefill to rebuild all retained thought rounds
  after each segment boundary, clearing KV/MTP/GDN instead of rotating caches.
  Use --context-scheme reasoning_reprefill_action_sliding --action-window-frames 120
  to slide action frames until a new thought triggers reprefill. The window includes
  the incoming frame; --force-thinking-steps is independent (omit to disable).
  REASONING_HISTORY_ROUNDS sets the default history size.
EOF
    exit 0
fi
if [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ -x "${VENV_DIR:-$APP_DIR/.venv}/bin/python" ]]; then
        PYTHON_BIN="${VENV_DIR:-$APP_DIR/.venv}/bin/python"
    else
        PYTHON_BIN=python3
    fi
fi
if [[ "$PYTHON_BIN" == */* ]]; then
    PYTHON_BIN="$(cd -- "$(dirname -- "$PYTHON_BIN")" && pwd)/$(basename -- "$PYTHON_BIN")"
fi
export PYTHONPATH="$APP_DIR${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON_BIN" "$APP_DIR/check_install.py"
if [[ -z "${MODEL_PATH:-}" ]]; then
    : "${MODEL_REPO:?Set MODEL_PATH or MODEL_REPO explicitly; the installer does not choose model weights}"
    MODEL_PATH=$("$PYTHON_BIN" - <<'PYMODEL'
import os
from pathlib import Path
from huggingface_hub import snapshot_download
subdir = os.environ.get('MODEL_CHECKPOINT', '').strip('/')
root = snapshot_download(os.environ['MODEL_REPO'], revision=os.environ.get('MODEL_REVISION'),
                         allow_patterns=[subdir + '/**'] if subdir else None)
print(Path(root) / subdir)
PYMODEL
)
    export MODEL_PATH
fi
[[ -f "$MODEL_PATH/config.json" ]] || { echo "No config.json in MODEL_PATH=$MODEL_PATH" >&2; exit 1; }
export MODEL_PATH="$(cd -- "$MODEL_PATH" && pwd)"
cd "$APP_DIR"
exec "$PYTHON_BIN" "$APP_DIR/server.py" --host "${SERVER_HOST:-0.0.0.0}" --port "${PORT:-8000}" "$@"
