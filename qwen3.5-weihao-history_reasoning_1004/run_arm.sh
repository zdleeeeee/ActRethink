#!/bin/bash
# Launch the server for one arm of the context-scheme comparison.
#
#   ./run_arm.sh streaming                       # pause-task harness, game suspended
#   HARNESS=realtime GAME=running ./run_arm.sh streaming   # realtime harness
#   ./run_arm.sh sawtooth     # 30-frame cycle then hard reset
#   ./run_arm.sh recompute    # full re-prefill of the 15-frame history per turn
#
# Then drive evaluation/eval/genshin/model_evaluation_pause_tasks*.py from the
# Windows side against http://<wsl-ip>:8000/v1.  The harness suspends the game
# during inference, so all three arms are game-paused and their latencies are
# directly comparable; a game-running log is not (see progress.md, "The game
# contends for the GPU").
#
# Run the same task set, in the same order, for all three arms.  Everything else
# below is held fixed on purpose: the arm is the only variable.
set -euo pipefail

ARM="${1:-}"
# checkpoint-2422 is the genshin LLaVA-0.19 128k BC SFT snapshot.  Its tokenizer is
# exported correctly -- 38 added tokens, the action set at 248077-248081 -- so it
# needs no assembly step and MODEL_PATH points straight at it.
#
# For gg2700 (ltzheng/Qwen3.5-9B-General-Game-2700) run ./make_gg2700.sh first and
# set MODEL_PATH=/mnt/e/gg2700.  Never point this at that model's raw HF snapshot:
# its tokenizer is missing ids 248077-248081 and the model silently degrades.
: "${MODEL_PATH:=/mnt/e/genshin-llava019-qwen3.5-9b-128k/checkpoint-2422}"
: "${MAX_LEN:=131072}"
: "${TRAIN_LEN:=131072}"
: "${GAME:=paused}"           # set GAME=running if you deliberately do not pause
# Which harness is driving.  model_evaluation_pause_tasks*.py suspends the game
# during inference; model_evaluation_realtime.py does not, so its turns carry the
# ~1.216x contention and its latency feeds back into what the agent can do.  The
# two are not comparable and nothing else in the log distinguishes them.
: "${HARNESS:=pause-tasks}"
# Appended to the run note.  Use it for anything the log cannot otherwise
# reconstruct — above all the topology, now that the server need not share a
# machine or a GPU with the game:
#   NOTE="server=H20-sm90 client=remote-LAN" ./run_arm.sh streaming135
# Two logs from different hosts are byte-indistinguishable without it, and the
# only visible difference will be latency figures nothing in the file explains.
: "${NOTE:=}"
if [ "$HARNESS" = "realtime" ] && [ "$GAME" = "paused" ]; then
  echo "error: HARNESS=realtime does not pause the game — set GAME=running" >&2
  exit 2
fi
if [ "$HARNESS" = "pause-tasks" ] && [ "$GAME" != "paused" ]; then
  echo "error: HARNESS=pause-tasks suspends the game — GAME=$GAME contradicts it" >&2
  exit 2
fi
export MODEL_PATH MAX_LEN TRAIN_LEN

COMMON=(--host 0.0.0.0 --port 8000 --idle-reset-secs 3600 --force-thinking-steps -1)

case "$ARM" in
  streaming)
    LOG_DEFAULT=eval_stream15.jsonl
    ARGS=(--context-scheme sliding --max-context-images 15)
    ;;
  sawtooth)
    LOG_DEFAULT=eval_sawtooth30.jsonl
    ARGS=(--context-scheme sawtooth --cycle-images 30 --max-context-images 15)
    ;;
  recompute)
    LOG_DEFAULT=eval_recompute15.jsonl
    ARGS=(--stateless --max-context-images 15)
    ;;
  # The 128k pair: a 135-image context is what the model was trained to hold, and
  # ~907 tokens/turn x 135 + a 1290-token system prefix lands near 123.7k, just
  # under MAX_LEN.  These are the deep-end arms -- expect ~270 ms/turn at the top
  # of the ramp against 168 for streaming@15, nearly all of it prefill over KV.
  streaming135)
    LOG_DEFAULT=eval_stream135.jsonl
    ARGS=(--context-scheme sliding --max-context-images 135)
    ;;
  sawtooth135)
    LOG_DEFAULT=eval_sawtooth135.jsonl
    # --max-context-images is inert under sawtooth: _advance_context_window only
    # reads _cycle_images on that path.  Passed anyway so the startup record says
    # what the cycle is worth.
    ARGS=(--context-scheme sawtooth --cycle-images 135 --max-context-images 135)
    ;;
  *)
    echo "usage: $0 {streaming|sawtooth|recompute|streaming135|sawtooth135}" >&2
    exit 2
    ;;
esac

# Re-running an arm on a new build wants a new log, not the old one moved aside:
# the published comparison cites the old file by name.  Set LOG to name it.
#   LOG=eval_stream15_mtpevict.jsonl ./run_arm.sh streaming
LOG="${LOG:-$LOG_DEFAULT}"

if [ -e "$LOG" ]; then
  # Never truncate a completed arm: the comparison needs all three intact.
  echo "error: $LOG already exists — set LOG=<new name> to re-run this arm" >&2
  exit 1
fi

echo "arm=$ARM  log=$LOG  commit=$(git -C "$(dirname "$0")" describe --always --dirty)"
exec python3 "$(dirname "$0")/server.py" "${COMMON[@]}" "${ARGS[@]}" \
     --log-file "$LOG" \
     --run-note "$HARNESS arm=$ARM game=$GAME${NOTE:+ $NOTE}"
