"""
OpenAI-compatible /v1/chat/completions server for Qwen3.5.

Designed for 1:1 game-instance mapping: one server process per game.
State is maintained across requests; each new call only prefills the
delta (new user message) rather than re-prefilling the full history.

When the client's sliding-window evicts the oldest turn, the server
matches by calling evict_oldest_turn() on the GQA KV cache.

Endpoints:
  POST /v1/chat/completions   — OpenAI-compatible inference
  POST /reset                 — clear all state (new game / new episode)
  GET  /health                — liveness check + full state snapshot

Logging:
  Structured JSON-lines written to --log-file (default: server.jsonl).
  Every request, eviction, reset, overflow, and error is a separate record.
  Human-readable summary also printed to stdout.
  Use `python parse_log.py server.jsonl` to inspect a deployment log.

Usage:
  MODEL_PATH=... python server.py [--host 0.0.0.0] [--port 8000] [--log-file server.jsonl]
"""

from runtime_defaults import apply_defaults, settings as runtime_settings
apply_defaults()

import argparse
import base64
import copy
import io
import json
import logging
import os
import sys
import time
import traceback
import uuid

from reasoning_sliding import ReasoningSlidingHistory

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor
from transformers.image_processing_utils_fast import SizeDict
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize as _smart_resize

import infer
from infer import GraphExecutor, Req, MODEL_PATH, DEVICE, DTYPE, _gumbel_argmax

try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse, StreamingResponse
    import uvicorn
except ImportError as exc:
    raise SystemExit("pip install fastapi uvicorn") from exc


# ── structured logger ─────────────────────────────────────────────────────────

class _JsonlHandler(logging.Handler):
    """Appends one JSON object per log record to a file."""
    def __init__(self, path: str):
        super().__init__()
        self._f = open(path, "a", buffering=1)   # line-buffered

    def emit(self, record: logging.LogRecord):
        try:
            payload = record.msg if isinstance(record.msg, dict) else {"msg": record.getMessage()}
            payload.setdefault("ts", record.created)
            payload.setdefault("level", record.levelname)
            self._f.write(json.dumps(payload, default=str) + "\n")
        except Exception:
            self.handleError(record)


_log = logging.getLogger("qwen_server")
_log.setLevel(logging.DEBUG)

# Stdout handler — human-readable one-liner per event
_stdout_h = logging.StreamHandler(sys.stdout)
_stdout_h.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S"))
_log.addHandler(_stdout_h)

# JSONL handler — added after arg-parse when we know the path
_jsonl_handler: _JsonlHandler | None = None

def _git_commit() -> str:
    """The checkout this process is running, for the startup record.

    Every A/B in progress.md has at some point been confounded by not knowing
    which build produced a log; the config fields alone do not pin it down.
    Best-effort — a deployment that is not a git checkout just records "".
    """
    try:
        import subprocess
        out = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)),
                              "describe", "--always", "--dirty"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


def _emit(event: dict):
    """Emit a structured event to both stdout (summary) and the JSONL log."""
    ev   = event.get("event", "?")
    msg  = _event_summary(event)
    _log.info({"event": ev, **event, "_summary": msg})


def _event_summary(e: dict) -> str:
    ev = e.get("event", "?")
    if ev == "request":
        return (
            f"turn={e['turn']}  n_hist={e['n_history']}  n_cached={e['n_cached']}  "
            f"evict={e['n_evicted']}  kv={e['kv_before']}→{e['kv_after']}  "
            f"pos={e['req_pos_before']}→{e['req_pos_after']}  "
            f"prefill={e['n_prefill_tok']}tok  gen={e['n_generated']}tok  "
            f"parse={e['parse_ms']:.0f}+prep={e['prepare_ms']:.0f}+pre={e['preprocess_ms']:.0f}+"
            f"prefill={e['prefill_ms']:.0f}+decode={e['decode_ms']:.0f}+close={e['close_ms']:.0f}ms  "
            f"total={e['total_ms']:.0f}ms  img={'yes' if e['has_image'] else 'no'}"
        )
    if ev == "evict":
        return (
            f"evict_count={e['evict_count']}  "
            f"kv={e['kv_before']}→{e['kv_after']}  "
            f"cached_turns={e['cached_turns_before']}→{e['cached_turns_after']}"
        )
    if ev == "reset":
        return f"source={e['source']}  kv_before={e['kv_before']}  cached_turns={e['cached_turns']}"
    if ev == "overflow":
        return (
            f"kv_fill={e['kv_fill']}  n_new={e['n_new_tokens']}  max_len={e['max_len']}  "
            f"req_pos={e['req_pos']}  kv_fill={e['kv_fill']}"
        )
    if ev == "fallback_reset":
        return f"n_history={e['n_history']}  n_cached={e['n_cached']}  reason={e['reason']}"
    if ev == "error":
        return f"{e['exc_type']}: {e['msg']}"
    if ev == "startup":
        return f"model={e['model_path']}  max_len={e['max_len']}  device={e['device']}"
    return str(e)


# ── model init ────────────────────────────────────────────────────────────────

# Weights load at module scope, so main()'s argument validation does not run until
# ~90 s and 19 GB later.  That is tolerable for a flag a human typed and sees fail;
# it is not for one a harness forwards automatically through PPIO_SERVER_ARGS.
# Checked against sys.argv rather than by hoisting the parser, which would mean
# restructuring module-scope init right before a run.  The full message lives with
# the argument definition in main(), which still re-checks.
if "--force-action-thought-start" in sys.argv:
    raise NotImplementedError(
        "--force-action-thought-start is not implemented; nothing here constrains "
        "the first sampled token. Use --no-force-action-thought-start, or "
        "--force-thinking-steps N for periodic forced reasoning. Refused before "
        "loading weights — see main() for the long form."
    )

print(f"Loading weights from {MODEL_PATH} ...", flush=True)
_weights   = infer.load_weights(MODEL_PATH)
_executor  = GraphExecutor(_weights)
_processor = AutoProcessor.from_pretrained(MODEL_PATH)
from system_prefix_cache import SystemPrefixCache, control_prefix_tokens
from context_protocol import parse_context, PROTOCOL as CONTEXT_PROTOCOL
_system_prefix_cache = SystemPrefixCache()

_ip  = _processor.image_processor
_ps  = _ip.patch_size
_ms  = _ip.merge_size
_tps = _ip.temporal_patch_size

# Pre-allocated CUDA events for GPU-side timing (reused every request).
_ev = [torch.cuda.Event(enable_timing=True) for _ in range(5)]

print("Model ready.", flush=True)


# ── session state ─────────────────────────────────────────────────────────────

class SessionState:
    def __init__(self):
        self.req              = Req()
        self.system_prefix: int       = 0
        self.system_prompt: str | None = None
        self.persistent_user_prefix: str | None = None
        self.turn_kv_counts: list[int] = []
        # Same turns, measured in M-RoPE positions instead of KV slots.  An image turn
        # spans 840 fewer positions than tokens, and eviction's spin-back needs the
        # position span, so the two are tracked side by side.
        self.turn_rope_counts: list[int] = []
        # Same turns again, measured in MTP draft-cache entries — 2 from prefill plus
        # 3 per decode step, less any the speculative rollback took back.  Eviction
        # needs it to drop the evicted turn's draft entries instead of the whole
        # cache; without it the draft head re-warms from empty every turn and
        # acceptance falls 0.57 -> 0.41.  See GraphExecutor.evict_oldest_mtp.
        self.turn_mtp_counts: list[int] = []
        self.history: list[dict]       = []   # flat [user, asst, user, asst, …] message dicts
        self.reasoning_context: ReasoningSlidingHistory | None = None
        self.reasoning_boundary: str | None = None
        # Latest thought pair is in history but must be prefilled again with the
        # next observation, after compacting the older cached thought prefix.
        self.reasoning_replay: bool = False
        self.context_initialized: bool = False
        self.total_turns: int          = 0   # monotonic, never reset
        self.episode_turns: int        = 0   # resets with state — turn within current episode
        self.steps_since_thinking: int = 0   # completed action-only turns since last thought turn
        self.last_request_ts: float   = 0.0  # wall time of last completed request
        # The <|im_end|>\n that terminates the last assistant turn is not written to KV
        # when that turn finishes — it rides along on the next turn's prefill, which is
        # a whole main-model forward pass cheaper.  See GraphExecutor.close_turn_ids.
        self.pending_close: bool      = False
        # The final token of the last reply, when the decode loop left it unbacked by a
        # KV row (GraphExecutor.tail_unbacked).  Rides the next prefill ahead of the
        # close, so the cache ends up holding exactly the text that was returned.
        self.pending_tail: int | None = None
        # Whether that reply's last token was already <|im_end|>, in which case the
        # carried close must not add a second one.
        self.pending_closed_by_reply: bool = False

    def reset(self):
        self.req             = Req()
        self.system_prefix   = 0
        self.system_prompt   = None
        self.persistent_user_prefix = None
        self.turn_kv_counts  = []
        self.turn_rope_counts = []
        self.turn_mtp_counts = []
        self.history         = []
        self.reasoning_context = None
        self.reasoning_boundary = None
        self.reasoning_replay = False
        self.context_initialized = False
        self.episode_turns   = 0
        self.steps_since_thinking = 0
        self.pending_close   = False
        self.pending_tail    = None
        self.pending_closed_by_reply = False
        # total_turns / last_request_ts intentionally NOT reset


_state          = SessionState()
_idle_secs      = 10.0     # overwritten by --idle-reset-secs at startup
_kv_window      = 32768    # overwritten by --kv-window at startup
_stateless      = False    # overwritten by --stateless at startup; reset before every request
_force_thinking_steps = -1 # <= 0 disables periodic forced thinking
_inference_lock = __import__("threading").Lock()  # one request at a time — GPU is not re-entrant


def _check_idle_reset():
    """Reset session state if idle longer than _idle_secs since last request."""
    has_context = _state.turn_kv_counts or (
        _context_scheme in ("reasoning_sliding", "reasoning_reprefill", "reasoning_reprefill_action_sliding") and _state.reasoning_context is not None
    )
    if has_context and _state.last_request_ts > 0:
        if time.time() - _state.last_request_ts > _idle_secs:
            _do_reset(source="idle_timeout")
            return True
    return False


def _do_reset(source: str = "api"):
    _emit({
        "event":        "reset",
        "source":       source,
        "kv_before":    _executor.kv_seq.item(),
        "req_pos":      _state.req.pos,
        "mtp_seq":      _executor.mtp_seq.item(),
        "cached_turns": len(_state.turn_kv_counts),
        "total_turns":  _state.total_turns,
        "steps_since_thinking": _state.steps_since_thinking,
    })
    _executor.reset()
    # Cache-only flush: preserve messages, thought deduplication and episode
    # counters, but rebuild KV, MTP and GDN from the retained prompt next time.
    if source in ("stateless", "reasoning_reprefill"):
        _state.req            = Req()
        _state.system_prefix  = 0
        _state.turn_kv_counts = []
        _state.turn_rope_counts = []
        _state.turn_mtp_counts = []
        _state.pending_close  = False   # KV is gone; nothing left to close
        _state.pending_tail   = None
        _state.pending_closed_by_reply = False
        _state.context_initialized = False
        _state.reasoning_replay = False
    else:
        _state.reset()


# ── helpers ───────────────────────────────────────────────────────────────────

def _decode_image(data_url: str) -> tuple[bytes, bool]:
    """Return (raw_bytes, is_jpeg). Caller passes raw bytes to _image_preprocess."""
    if data_url.startswith("data:"):
        mime, encoded = data_url.split(",", 1)
        is_jpeg = "jpeg" in mime or "jpg" in mime
    else:
        encoded = data_url
        is_jpeg = False
    raw = base64.b64decode(encoded)
    # Detect JPEG by magic bytes if MIME was absent or generic.
    if not is_jpeg:
        is_jpeg = raw[:2] == b'\xff\xd8'
    return raw, is_jpeg


def _measure_system_prefix(system_content: str) -> int:
    with_sys = _processor.apply_chat_template(
        [{"role": "system", "content": system_content}, {"role": "user", "content": "x"}],
        tokenize=False, add_generation_prompt=False,
    )
    without_sys = _processor.apply_chat_template(
        [{"role": "user", "content": "x"}],
        tokenize=False, add_generation_prompt=False,
    )
    return (
        _processor.tokenizer(with_sys,    return_tensors="pt").input_ids.shape[1]
      - _processor.tokenizer(without_sys, return_tensors="pt").input_ids.shape[1]
    )


def _parse_user_content(content) -> tuple[str, tuple[bytes, bool] | None]:
    if isinstance(content, str):
        return content, None
    text  = ""
    image = None
    for part in content:
        if part.get("type") == "text":
            text = part.get("text", "")
        elif part.get("type") in ("image_url", "image"):
            raw = (part.get("image_url", "") if part["type"] == "image_url"
                   else part.get("url", part.get("image", "")))
            url = raw.get("url", "") if isinstance(raw, dict) else raw
            if url:
                image = _decode_image(url)
    return text, image


def _image_preprocess(raw: bytes, is_jpeg: bool) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Preprocess one frame: the checkpoint's processor, split across CPU and GPU.

    Bit-identical to `_ip(images=[pil])` — verified elementwise, not eyeballed — while
    running in ~3.1 ms instead of ~10.

    The split is chosen by where the numerics live.  Interpolation is the only step
    whose result depends on which device runs it (torchvision's CPU and CUDA bicubic
    kernels differ), so the resize stays on CPU and uses the processor's own method.
    Everything after it is elementwise arithmetic and pure data movement, which is
    deterministic across devices, so it goes to the GPU.

    That distinction is not academic.  Running the whole processor with device="cuda"
    is 2.8 ms, but its output differs from the CPU path on 0.040% of elements by at
    most 0.0078 — and that alone moves the first token's distribution by KL 0.087,
    over half the KL of the nvJPEG pipeline this replaced.  The fp8 activation path
    amplifies tiny input perturbations, so "close enough" is not a safe standard here;
    the only acceptable check is bit equality against the CPU processor.

    History: this was a hand-rolled nvJPEG + torchvision pipeline, worth ~126 ms/turn
    when a request carried 15 frames.  The single-frame protocol reduced that to one
    decode, and the shortcut was then costing accuracy for ~8 ms.
    """
    pil = Image.open(io.BytesIO(raw)).convert("RGB")
    t   = torch.from_numpy(np.asarray(pil)).permute(2, 0, 1).unsqueeze(0)   # [1,C,H,W] u8
    h, w   = t.shape[-2:]
    rh, rw = _smart_resize(h, w, factor=_ps * _ms,
                           min_pixels=_ip.size["shortest_edge"],
                           max_pixels=_ip.size["longest_edge"])
    t = _ip.resize(image=t, size=SizeDict(height=rh, width=rw), resample=_ip.resample)

    t = t.to(DEVICE, non_blocking=True)
    t = _ip.rescale_and_normalize(t, _ip.do_rescale, _ip.rescale_factor,
                                  _ip.do_normalize, _ip.image_mean, _ip.image_std)
    bs, ch = t.shape[:2]
    nH, nW = rh // _ps, rw // _ps
    p = (t.reshape(bs, ch, nH // _ms, _ms, _ps, nW // _ms, _ms, _ps)
          .permute(0, 2, 5, 3, 6, 1, 4, 7))
    pv = (p.unsqueeze(6)
           .expand(-1, -1, -1, -1, -1, -1, _tps, -1, -1)
           .reshape(bs, nH * nW, ch * _tps * _ps * _ps)[0]
           .to(dtype=DTYPE))
    thw = torch.tensor([[1, nH, nW]], dtype=torch.long)   # kept on CPU, as before
    return pv, thw, nH, nW


def _tokenise(messages: list[dict], images: list[tuple[bytes, bool]]) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    # No <think> token in KV: use add_generation_prompt=False and append the assistant
    # header manually.  add_generation_prompt=True would append Qwen3.5's generic
    # reasoning prefix `<think>\n`, which the chat template is disabled for on both
    # the training and the inference side -- send it and <|action_start|> drops from
    # p=0.9998 to rank 2159+ and the model answers in prose.  Nothing downstream
    # forces the first token; it does not need to be forced.
    # Transformers normalizes image_url blocks in-place. The same messages are
    # reused after KV overflow, so templating must not mutate our retry input.
    text = _processor.apply_chat_template(copy.deepcopy(messages), tokenize=False, add_generation_prompt=False) \
           + "<|im_start|>assistant\n"
    ids  = _processor.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    if not images:
        gpu_ids = ids.to(DEVICE)
        gpu_ids._cpu_token_ids = ids[0].tolist()
        return gpu_ids, None, None
    # Preprocess all images; apply_chat_template inserts one <|image_pad|> per image.
    # Expand each placeholder to nH*nW//ms² copies in order.
    processed = [_image_preprocess(*img) for img in images]
    n_imgs    = [(nH * nW) // (_ms ** 2) for _, _, nH, nW in processed]
    pad_pos   = (ids[0] == infer.IMAGE_TOKEN_ID).nonzero(as_tuple=True)[0]
    assert pad_pos.numel() == len(images), \
        f"expected {len(images)} image_pad token(s), got {pad_pos.numel()}"
    # Rebuild ids expanding each placeholder in reverse order (avoids index shift).
    for i in reversed(range(len(images))):
        p   = pad_pos[i].item()
        ids = torch.cat([ids[:, :p],
                         ids.new_full((1, n_imgs[i]), infer.IMAGE_TOKEN_ID),
                         ids[:, p + 1:]], dim=1)
    all_pv  = torch.cat([pv for pv, _, _, _ in processed], dim=0)
    cpu_thw = torch.cat([thw for _, thw, _, _ in processed], dim=0)
    all_thw = cpu_thw.to(DEVICE)
    all_thw._cpu_grid = cpu_thw.tolist()
    gpu_ids = ids.to(DEVICE)
    gpu_ids._cpu_token_ids = ids[0].tolist()
    return gpu_ids, all_pv, all_thw


def _prefill_action_sliding(messages, ids, pv, thw):
    """Prefill once, recording the rebuilt thought prefix separately from actions.

    The prefix is one protected bucket, with no draft entries: MTP prefill only
    seeds from the end of the prompt, which belongs to the incoming action frame.
    Image expansion and M-RoPE compression use the same grids as the full prefill.
    """
    prefix_kv = prefix_rope = 0
    context = _state.reasoning_context
    if not _state.context_initialized and context is not None and context.reasoning:
        assert not context.continuous, "cold action sliding must start at a reasoning boundary"
        text = _processor.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=False)
        prefix_ids = _processor.tokenizer(text, add_special_tokens=False).input_ids
        grids = iter(thw._cpu_grid if thw is not None else [])
        expanded = []
        compression = 0
        for token in prefix_ids:
            if token == infer.IMAGE_TOKEN_ID:
                t, h, w = next(grids)
                h, w = h // _ms, w // _ms
                n = t * h * w
                expanded.extend([token] * n)
                compression += n - max(h, w)
            else:
                expanded.append(token)
        assert ids._cpu_token_ids[:len(expanded)] == expanded, "reasoning prefix token mismatch"
        prefix_kv = len(expanded) - _state.system_prefix
        prefix_rope = prefix_kv - compression
    result = _executor.prefill(_state.req, ids, pixel_values=pv, grid_thw=thw)
    if prefix_kv:
        _state.turn_kv_counts.append(prefix_kv)
        _state.turn_rope_counts.append(prefix_rope)
        _state.turn_mtp_counts.append(0)
    return result


def _prefill_reasoning_sliding(messages, ids, pv, thw):
    """Recompute the latest thought pair and observation in one forward pass.

    Only older thought rounds reuse KV. Book the replayed pair separately so
    later eviction still removes whole rounds, using compressed M-RoPE spans.
    MTP prefill seeds from the incoming observation, not the replayed pair.
    """
    replay_kv = replay_rope = 0
    if _state.reasoning_replay:
        assert _state.context_initialized and not _state.pending_close
        assert len(messages) == 3 and messages[1]["role"] == "assistant"
        text = _processor.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=False)
        prefix_ids = _processor.tokenizer(text, add_special_tokens=False).input_ids
        grids = iter(thw._cpu_grid if thw is not None else [])
        expanded = []
        compression = 0
        for token in prefix_ids:
            if token == infer.IMAGE_TOKEN_ID:
                t, h, w = next(grids)
                h, w = h // _ms, w // _ms
                n = t * h * w
                expanded.extend([token] * n)
                compression += n - max(h, w)
            else:
                expanded.append(token)
        assert ids._cpu_token_ids[:len(expanded)] == expanded, "reasoning replay token mismatch"
        replay_kv = len(expanded)
        replay_rope = replay_kv - compression
    result = _executor.prefill(_state.req, ids, pixel_values=pv, grid_thw=thw)
    if _state.reasoning_replay:
        _state.turn_kv_counts.append(replay_kv)
        _state.turn_rope_counts.append(replay_rope)
        _state.turn_mtp_counts.append(0)
        _state.reasoning_replay = False
    return result


def _pending_prefix_len() -> int:
    """Tokens _prepend_pending_close will add to this prefill — 0, 1, 2, or 3."""
    if not _state.pending_close:
        return 0
    return ((0 if _state.pending_tail is None else 1)
            + (0 if _state.pending_closed_by_reply else 1)
            + 1)


def _prepend_pending_close(ids: torch.Tensor) -> torch.Tensor:
    """Prefix the previous turn's unwritten tail onto this prefill.

    Two things can be owed.  The <|im_end|>\\n terminating the assistant turn is never
    written by the decode graph.  And the last token the model actually emitted may
    have no KV row either: decode_step_spec4 samples it from the final slot's logits
    and only writes it when the next step takes it as `confirm`, which at end of turn
    never happens.  Both ride this prefill, in order, so the cache ends up holding
    exactly the text that was returned to the client.

    Kept out of _tokenise so that stays a pure function of (messages, images), and
    deliberately does not clear the flags — the caller clears them only once the
    prefill has actually written the tokens, so an overflow leaves the debt owed
    rather than silently dropping it.
    """
    if not _state.pending_close:
        return ids
    prefix = _executor.turn_tail_ids(_state.pending_tail,
                                     _state.pending_closed_by_reply)
    result = torch.cat([prefix, ids], dim=1)
    if hasattr(ids, "_cpu_token_ids"):
        tail = [] if _state.pending_tail is None else [_state.pending_tail]
        if not _state.pending_closed_by_reply:
            tail.append(_executor._IM_END_ID)
        tail.append(_executor._NEWLINE_ID)
        result._cpu_token_ids = tail + ids._cpu_token_ids
    return result


def _account_pending_close(kv_delta: int, rope_delta: int, carried: int) -> tuple[int, int]:
    """Move the carried close (and tail) tokens onto the turn that produced them.

    They were prefilled with *this* turn but belong to the previous one, so
    turn_kv_counts stays a list of whole turns and _evict_one keeps evicting
    whole turns.  Only the 'sliding' scheme evicts, but the books stay right
    either way.  The carried tokens are text, so they span one M-RoPE position
    each and both books move by the same amount.
    """
    if carried and _state.turn_kv_counts:
        _state.turn_kv_counts[-1]   += carried
        _state.turn_rope_counts[-1] += carried
        return kv_delta - carried, rope_delta - carried
    return kv_delta, rope_delta


class _KVOverflow(Exception):
    """The turn does not fit, but dropping the episode would make room.

    Raised out of _check_capacity so _handle_chat can reset and re-prefill the
    current frame cold.  Never escapes to the client: a request that cannot fit
    even from a cold start raises 507 below instead.
    """


def _check_capacity(n_new_tokens: int, auto_evict: bool = False):
    """Check KV buffer capacity.
    auto_evict=True (streaming): evict oldest turns until room is available.
    auto_evict=False (non-streaming): raise _KVOverflow so the caller can reset."""
    n_cached = len(_state.turn_kv_counts)
    while True:
        kv_fill = _state.req.pos
        if kv_fill + n_new_tokens <= _executor.max_len:
            return
        if not auto_evict or not _state.turn_kv_counts:
            recoverable = kv_fill > 0
            if _context_scheme in ("reasoning_sliding", "reasoning_reprefill", "reasoning_reprefill_action_sliding"):
                recoverable = bool(_state.reasoning_context is not None
                                   and _state.reasoning_context.continuous)
                if _context_scheme == "reasoning_sliding":
                    recoverable = recoverable or bool(
                        _state.reasoning_context is not None
                        and len(_state.reasoning_context.reasoning) > 1)
                elif _context_scheme == "reasoning_reprefill":
                    recoverable = recoverable or bool(
                        _state.reasoning_context is not None
                        and _state.reasoning_context.reasoning)
            _emit({
                "event":        "overflow",
                "req_pos":      _state.req.pos,
                "kv_fill":      kv_fill,
                "n_new_tokens": n_new_tokens,
                "max_len":      _executor.max_len,
                "cached_turns": len(_state.turn_kv_counts),
                "total_turns":  _state.total_turns,
                "recoverable":  (not auto_evict) and recoverable,
            })
            # Anything already in the buffer can be dropped to make room; only a
            # request that overruns max_len on its own is genuinely unservable.
            # Streaming has no reset-and-retry wrapper, so it keeps the 507.
            if not auto_evict and recoverable:
                raise _KVOverflow
            raise HTTPException(
                status_code=507,
                detail=(
                    f"KV buffer full: kv_fill={kv_fill} + {n_new_tokens} tokens "
                    f"exceeds max_len={_executor.max_len}. "
                    f"Trim history and retry, or call POST /reset."
                ),
            )
        n_cached = _evict_one(n_cached)


def _evict_one(n_cached: int) -> int:
    """Evict the oldest cached turn. Returns updated n_cached."""
    ev_count    = _state.turn_kv_counts[0]
    ev_rope     = _state.turn_rope_counts[0]
    ev_mtp      = _state.turn_mtp_counts[0]
    kv_before_e = _state.req.pos
    _executor.evict_oldest_turn(_state.req, ev_count, _state.system_prefix,
                                rope_count=ev_rope, mtp_count=ev_mtp)
    _state.turn_kv_counts.pop(0)
    _state.turn_rope_counts.pop(0)
    _state.turn_mtp_counts.pop(0)
    # Keep explicit history aligned with the surviving complete KV turns; it may
    # already be shorter because of the image limit.
    remaining = len(_state.turn_kv_counts)
    if len(_state.history) // 2 > remaining:
        _state.history = _state.history[-2 * remaining:] if remaining else []
    _emit({
        "event":               "evict",
        "total_turns":         _state.total_turns,
        "evict_count":         ev_count,
        "kv_before":           kv_before_e,
        "kv_after":            _state.req.pos,
        "req_pos":             _state.req.pos,
        "cached_turns_before": n_cached,
        "cached_turns_after":  len(_state.turn_kv_counts),
    })
    return n_cached - 1


def _prefill_and_decode(
    messages: list[dict],
    images: list[tuple[bytes, bool]],
    max_tokens: int,
    image_wh: tuple[int, int] | None,
    force_thinking: bool = False,
) -> tuple[str, int, dict]:
    """
    Tokenise, prefill, decode. Returns (reply, net_kv_tokens, timing_dict).
    timing_dict keys: preprocess_ms, prefill_ms, decode_ms, close_ms, n_prefill_tok, n_image_tok, n_generated.
    """
    e0, e1, e2, e3, e4 = _ev

    e0.record()
    ids, pv, thw = _tokenise(messages, images)
    carried_prev = _pending_prefix_len()
    ids = _prepend_pending_close(ids)
    # +3: the T=4 graph writes four KV rows per step and rolls back the rejected
    # ones afterwards, so the buffer must hold the scratch even on the last step.
    _check_capacity(ids.shape[1] + max_tokens + 3)
    n_prefill_tok = ids.shape[1]
    n_image_tok   = int((ids[0] == infer.IMAGE_TOKEN_ID).sum().item()) if images else 0
    e1.record()

    kv_before   = _executor.kv_seq.item()
    rope_before = _state.req.rope_pos
    mtp_before  = _executor.mtp_seq.item()

    if _context_scheme == "reasoning_reprefill_action_sliding":
        logits, draft = _prefill_action_sliding(messages, ids, pv, thw)
    elif _context_scheme == "reasoning_sliding":
        logits, draft = _prefill_reasoning_sliding(messages, ids, pv, thw)
    else:
        logits, draft = _system_prefix_cache.prefill(
            _executor, _state.req, ids, system_tokens=_state.system_prefix,
            control_tokens=control_prefix_tokens(
                messages, ids, getattr(_state, "persistent_user_prefix", None),
                _processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")),
            pixel_values=pv, grid_thw=thw)
    _state.context_initialized = True
    _state.pending_close = False   # now actually in KV
    _state.pending_tail  = None
    _state.pending_closed_by_reply = False
    e2.record()

    first_tok = _sample_first_token(logits, force_thinking=force_thinking)

    tokens, accept_rate, n_steps = _executor.run(_state.req, first_tok, draft, max_new_tokens=max_tokens)
    e3.record()

    _state.pending_close = True   # <|im_end|>\n rides on the next turn's prefill
    _state.pending_tail  = tokens[-1] if _executor.tail_unbacked else None
    _state.pending_closed_by_reply = tokens[-1] == _IM_END_ID
    e4.record()

    # elapsed_time() syncs just enough to read the two events.
    torch.cuda.synchronize()
    preprocess_ms = e0.elapsed_time(e1)
    prefill_ms    = e1.elapsed_time(e2)
    decode_ms     = e2.elapsed_time(e3)
    close_ms      = e3.elapsed_time(e4)

    reply    = _processor.tokenizer.decode(tokens, skip_special_tokens=False)
    kv_after = _executor.kv_seq.item()
    assert kv_after == _state.req.pos, "Host/device KV cursors differ"
    net_kv   = kv_after - kv_before
    net_rope = _state.req.rope_pos - rope_before
    # Read after the synchronize above, so the speculative rollbacks this turn made
    # are already reflected: the book has to match what the cache actually holds.
    net_mtp  = _executor.mtp_seq.item() - mtp_before

    timing = dict(
        preprocess_ms = round(preprocess_ms, 1),
        prefill_ms    = round(prefill_ms,  1),
        decode_ms     = round(decode_ms,   1),
        close_ms      = round(close_ms,    1),
        n_prefill_tok = n_prefill_tok,
        system_prefix_cache = dict(_system_prefix_cache.last),
        recomputed_prefill_tokens = n_prefill_tok - _system_prefix_cache.last.get("saved_tokens", 0),
        n_image_tok   = n_image_tok,
        n_generated   = len(tokens),
        accept_rate        = round(accept_rate, 3),
        slot_accept_rates  = [round(r, 3) for r in _executor._slot_accept_rates],
        n_steps            = n_steps,
        image_wh      = list(image_wh) if image_wh else None,
        started_thinking = tokens[0] == _THOUGHT_START_ID,
        forced_thinking  = force_thinking,
        carried_prev     = carried_prev,
        tail_unbacked    = _executor.tail_unbacked,
        net_rope         = net_rope,
        net_mtp          = net_mtp,
    )
    return reply, net_kv, timing


_THOUGHT_START_ID = 248080   # <|thought_start|>
_IM_END_ID        = GraphExecutor._IM_END_ID   # one source of truth with the executor


def _sample_first_token(logits: torch.Tensor, force_thinking: bool = False) -> torch.Tensor:
    """Sample the first assistant token, unconstrained.

    There is deliberately no restriction to {action_start, thought_start} here: with
    the prompt built as _tokenise builds it, the model puts p=0.9998 on
    <|action_start|> by itself.  A _FIRST_TOK_IDS list used to sit above this
    function, referenced nowhere, and reading it as live forcing is what made a
    broken oracle look like a model that could not open a turn.

    force_thinking still hard-selects <|thought_start|>; it is off under
    --force-thinking-steps <= 0.
    """
    if force_thinking:
        return torch.tensor([[_THOUGHT_START_ID]], dtype=torch.long, device=DEVICE)
    return _gumbel_argmax(logits[0, -1].float() / _executor.action_temperature).view(1, 1)


def _should_force_thinking() -> bool:
    """Force turn N when the preceding N-1 turns did not start thinking."""
    return (
        _force_thinking_steps > 0
        and _state.steps_since_thinking >= _force_thinking_steps - 1
    )


def _record_thinking_result(started_thinking: bool):
    if started_thinking:
        _state.steps_since_thinking = 0
    else:
        _state.steps_since_thinking += 1


# ── chat completion handler ────────────────────────────────────────────────────

def _prepare_chat(messages: list[dict], streaming: bool = False) -> tuple:
    """Parse messages and align cache.
    Non-streaming: client sends full history; evict to match client's window.
    Streaming: client sends only current turn; skip history alignment (server
               owns eviction via _check_capacity auto_evict=True).
    Returns (prefill_msgs, images, image_wh, n_evicted, cold_start).
    images is a list of (bytes, is_jpeg) — one per image in prefill_msgs, in order."""
    if not messages:
        raise HTTPException(status_code=400, detail="messages must not be empty")

    idx    = 0
    system = None
    if messages[0]["role"] == "system":
        system = messages[0]["content"]
        idx    = 1

    tail = messages[idx:]
    if not tail or tail[-1]["role"] != "user":
        raise HTTPException(status_code=400, detail="last message must be from user")

    new_user_msg  = tail[-1]
    history_pairs = tail[:-1]

    if len(history_pairs) % 2 != 0:
        raise HTTPException(status_code=400, detail="history must be complete user/assistant pairs")
    n_history_turns = len(history_pairs) // 2

    _, cur_image = _parse_user_content(new_user_msg["content"])
    if cur_image is not None:
        raw_bytes, _ = cur_image
        pil_meta = Image.open(io.BytesIO(raw_bytes))
        image_wh = pil_meta.size
    else:
        image_wh = None

    n_evicted = 0

    # The system prompt is part of the cached token prefix.  Adaptive
    # reasoning promotes a newly generated thought to the next instruction,
    # which changes that prefix.  Reusing the old KV in that case would make
    # the server silently keep using the stale instruction, so cold-start from
    # the new system prompt and the request's latest image instead.
    has_context = _state.turn_kv_counts or (
        _context_scheme in ("reasoning_sliding", "reasoning_reprefill", "reasoning_reprefill_action_sliding") and _state.reasoning_context is not None
    )
    if has_context and system != _state.system_prompt:
        _emit({
            "event":    "fallback_reset",
            "n_history": n_history_turns,
            "n_cached": len(_state.turn_kv_counts),
            "reason":   "system prompt changed; dropping history and re-prefilling latest turn",
        })
        # `messages` was assembled before the reset and still contains the old
        # server-owned history.  Do not pass it through after a new reasoning
        # result changes the system prompt: the new prompt and current image
        # define a fresh context.
        fresh_messages = ([{"role": "system", "content": system}]
                          if system is not None else [])
        fresh_messages.append(new_user_msg)
        _do_reset(source="system_prompt_changed")
        return _prepare_chat(fresh_messages, streaming=streaming)

    cold_start = (not _state.context_initialized if _context_scheme in ("reasoning_sliding", "reasoning_reprefill", "reasoning_reprefill_action_sliding")
                  else not _state.turn_kv_counts)
    if cold_start:
        _state.system_prompt = system
        if system:
            _state.system_prefix = _measure_system_prefix(system)
        sys_msgs = [{"role": "system", "content": system}] if system else []
        # Collect images from all history user turns + current turn, in order.
        history_images = []
        for msg in history_pairs:
            if msg["role"] == "user":
                _, img = _parse_user_content(msg["content"])
                if img is not None:
                    history_images.append(img)
        images = history_images + ([cur_image] if cur_image else [])
        rebuilt = sys_msgs + history_pairs + [new_user_msg]
        anchor = getattr(_state, "persistent_user_prefix", None)
        if anchor is not None:
            # Reintroduce only when rebuilding retained history that lost the
            # segment's first pair. Never mutate stored history or append on warm turns.
            present = any(isinstance(m.get("content"), list) and any(
                p.get("type") == "text" and p.get("text") == anchor for p in m["content"])
                for m in rebuilt if m["role"] == "user")
            if not present:
                rebuilt = copy.deepcopy(rebuilt)
                first_user = next(m for m in rebuilt if m["role"] == "user")
                if isinstance(first_user["content"], str):
                    first_user["content"] = [{"type": "text", "text": first_user["content"]}]
                first_user["content"].insert(0, {"type": "text", "text": anchor})
        return rebuilt, images, image_wh, n_evicted, True

    if _context_scheme in ("reasoning_sliding", "reasoning_reprefill", "reasoning_reprefill_action_sliding"):
        # Segment boundaries either compact or flush caches; a warm segment
        # only prefills the new image.
        if _context_scheme == "reasoning_sliding" and _state.reasoning_replay:
            latest = copy.deepcopy(_state.reasoning_context.reasoning[-1])
            _, latest_image = _parse_user_content(latest[0]["content"])
            images = ([latest_image] if latest_image else []) + ([cur_image] if cur_image else [])
            return latest + [new_user_msg], images, image_wh, n_evicted, False
        if _context_scheme == "reasoning_reprefill_action_sliding":
            context = _state.reasoning_context
            while context is not None and len(context.continuous) // 2 >= _action_window_frames:
                _slide_oldest_action()
                n_evicted += 1
        return [new_user_msg], ([cur_image] if cur_image else []), image_wh, n_evicted, False

    # Both endpoints are handed the full server-owned history by the route, so both
    # align the cache against it.  Streaming additionally evicts for capacity.
    n_cached = len(_state.turn_kv_counts)
    if n_history_turns < n_cached:
        for _ in range(n_cached - n_history_turns):
            n_cached  = _evict_one(n_cached)
            n_evicted += 1
    elif n_history_turns > n_cached:
        _emit({
            "event":    "fallback_reset",
            "n_history": n_history_turns,
            "n_cached":  n_cached,
            "reason":   "client history exceeds server cache; re-prefilling from scratch",
        })
        _do_reset(source="fallback")
        return _prepare_chat(messages, streaming=streaming)

    return [new_user_msg], ([cur_image] if cur_image else []), image_wh, n_evicted, False


# Maximum number of image-bearing turns in the explicit model context immediately
# after the current image has been prefetched.  Each evaluation turn contains
# exactly one user image, so only N-1 completed turns are retained in history;
# the current user image occupies the final slot.
_max_context_images = 16

# Context-window schemes shared by streaming and non-streaming paths.
#
# "sliding"  — steady-state window.  History is trimmed to the newest
#   _max_context_images - 1 completed turns and _prepare_chat evicts one KV turn
#   per request to match, so context depth is constant after warm-up.
#
# "sawtooth" — episodic cycle matching the training clip layout.  Context grows
#   1, 2, … _cycle_images images and is then hard-reset, so the next turn
#   cold-starts at a single image.  Nothing carries across the boundary: KV, GDN
#   recurrent state and req.pos all return to 0.  Because KV never outlives one
#   cycle, eviction — and therefore RoPE spin-back — never fires in this mode.
#   The default of 30 frames is 6 seconds of play at 5 fps.
#
# "reasoning_sliding" — a bounded sparse prefix of thought rounds plus a current
#   continuous segment. New thoughts or --force-thinking-steps end current frames;
#   expired history is removed first and surviving keys are spun back behind
#   system. The latest thought pair is discarded from KV/MTP and re-prefilled
#   with the next observation. Older thought KV and GDN stay warm as in sliding.
#
# "reasoning_reprefill" — the same sparse history policy, but each segment boundary
#   flushes KV/MTP/GDN. The next request prefills all retained thought pairs and
#   the current frame from position zero. Within a segment, decoding is incremental.
#   A cold prefill is one aggregate accounting bucket; it is never slid/rotated.
#
# "reasoning_reprefill_action_sliding" — reprefill on new thoughts only; keep the
#   rebuilt history as a protected bucket and slide action pairs within
#   --action-window-frames (including the incoming frame). No timed segment reset.
_context_scheme = "sliding"
_cycle_images   = 30
_reasoning_history_rounds = 15
_action_window_frames = 120


def _advance_context_window() -> bool:
    """Bound history after a completed turn; return whether a boundary flushed KV."""
    if _context_scheme in ("reasoning_sliding", "reasoning_reprefill", "reasoning_reprefill_action_sliding"):
        if _state.reasoning_boundary is not None:
            source = _state.reasoning_boundary
            _state.reasoning_boundary = None
            _emit({"event": "reasoning_segment", "source": source,
                   "reasoning_rounds": len(_state.reasoning_context.reasoning),
                   "continuous_frames": len(_state.reasoning_context.continuous) // 2,
                   "kv_reused": _context_scheme == "reasoning_sliding",
                   "latest_reasoning_reprefill": _state.reasoning_replay})
            if _context_scheme in ("reasoning_reprefill", "reasoning_reprefill_action_sliding"):
                _do_reset(source="reasoning_reprefill")
                return True
            # _record_history compacted older KV/MTP and scheduled the latest
            # thought pair for replay. Its old pending-close debt was discarded.
            return False
        return False
    if _context_scheme == "sawtooth":
        if _state.episode_turns >= _cycle_images:
            # Clears history, turn_kv_counts, req.pos and GDN state together.
            _do_reset(source="sawtooth_cycle")
            return True
        return False
    max_completed_turns = _max_context_images - 1
    if max_completed_turns == 0:
        _state.history = []
    else:
        _state.history = _state.history[-max_completed_turns * 2:]
    return False


def _cold_messages(messages: list[dict]) -> list[dict]:
    """System prompt + current user turn — the message set for a cold re-prefill."""
    fresh = [messages[0]] if messages and messages[0]["role"] == "system" else []
    if messages:
        fresh.append(messages[-1])
    return fresh


def _slide_reasoning_turns(start: int, count: int) -> None:
    """Remove complete KV/MTP turns anywhere in the sparse/current layout."""
    if count == 0:
        return
    n_turns = len(_state.turn_kv_counts)
    if start < 0 or count < 0 or start + count > n_turns:
        raise RuntimeError("Reasoning cache span does not match completed turns")
    end = start + count
    offset = _state.system_prefix + sum(_state.turn_kv_counts[:start])
    ev_count = sum(_state.turn_kv_counts[start:end])
    ev_rope = sum(_state.turn_rope_counts[start:end])
    mtp_offset = sum(_state.turn_mtp_counts[:start])
    ev_mtp = sum(_state.turn_mtp_counts[start:end])
    if not _executor.evict_turn_span(
            _state.req, ev_count, offset, rope_count=ev_rope,
            mtp_count=ev_mtp, mtp_offset=mtp_offset):
        raise RuntimeError("Reasoning cache span could not be compacted")
    del _state.turn_kv_counts[start:end]
    del _state.turn_rope_counts[start:end]
    del _state.turn_mtp_counts[start:end]
    if end == n_turns:
        # The last reply was discarded, including its not-yet-prefilled tail.
        _state.pending_close = False
        _state.pending_tail = None
        _state.pending_closed_by_reply = False
    assert _state.req.pos == _state.system_prefix + sum(_state.turn_kv_counts)
    _emit({"event": "reasoning_slide", "start": start, "turns_removed": count,
           "evict_count": ev_count, "rope_count": ev_rope, "mtp_count": ev_mtp,
           "kv_after": _state.req.pos, "cached_turns": len(_state.turn_kv_counts)})


def _slide_oldest_action() -> None:
    """Keep the rebuilt thought bucket fixed; evict one complete action pair."""
    context = _state.reasoning_context
    if context is None or not context.continuous:
        raise RuntimeError("No action frame available for sliding")
    prefix_buckets = int(bool(context.reasoning))
    assert len(_state.turn_kv_counts) == prefix_buckets + len(context.continuous) // 2
    _slide_reasoning_turns(prefix_buckets, 1)
    del context.continuous[:2]
    _state.history = context.messages


def _record_history(user_message: dict, reply: str) -> None:
    """Publish a completed turn to server-owned history, for both API modes.

    Streaming used to skip this entirely: the turn's KV was written but never
    recorded, so the next non-streaming request saw fewer history turns than
    cached turns and _prepare_chat evicted real context to match.

    <|im_end|> is the chat envelope, not assistant content.  apply_chat_template
    re-adds it whenever history is re-templated (cold start, --stateless), so
    storing it here would double it.
    """
    if _context_scheme in ("reasoning_sliding", "reasoning_reprefill", "reasoning_reprefill_action_sliding"):
        if _state.reasoning_context is None:
            _state.reasoning_context = ReasoningSlidingHistory(
                _reasoning_history_rounds,
                (None if _context_scheme == "reasoning_reprefill_action_sliding" else
                 _force_thinking_steps if _force_thinking_steps > 0 else None),
            )
        context = _state.reasoning_context
        n_reasoning = len(context.reasoning)
        n_continuous = len(context.continuous) // 2
        _state.reasoning_boundary = context.append_turn(user_message, reply)
        if _context_scheme in ("reasoning_reprefill", "reasoning_reprefill_action_sliding"):
            # New thoughts trigger a full rebuild in advance. The action-sliding
            # variant separately protects the rebuilt history prefix.
            _state.history = context.messages
            return
        if _state.reasoning_boundary == "reasoning_new_thought":
            if context.history_rounds:
                # Evict oldest history FIRST, rotating the surviving prefix
                # directly behind system. Never promote the new thought's KV:
                # its full pair will be recomputed with the next observation.
                expired = n_reasoning + 1 - len(context.reasoning)
                _slide_reasoning_turns(0, expired)
                _slide_reasoning_turns(n_reasoning - expired, n_continuous + 1)
                _state.reasoning_replay = True
            else:
                _slide_reasoning_turns(0, n_reasoning + n_continuous + 1)
        elif _state.reasoning_boundary == "reasoning_cycle":
            retained = max(0, n_reasoning - 1)
            _slide_reasoning_turns(retained, n_reasoning - retained + n_continuous + 1)
            _state.reasoning_replay = bool(n_reasoning)
        _state.history = context.messages
        assert len(_state.turn_kv_counts) + int(_state.reasoning_replay) == len(_state.history) // 2
        return
    _state.history.append(copy.deepcopy(user_message))
    _state.history.append({"role": "assistant",
                           "content": reply.removesuffix("<|im_end|>")})


def _reasoning_messages(messages: list[dict]) -> list[dict]:
    """Rebuild from live state after a reset instead of reusing a stale snapshot."""
    system = messages[:1] if messages and messages[0]["role"] == "system" else []
    return system + copy.deepcopy(_state.history) + [copy.deepcopy(messages[-1])]


def _reset_reasoning_segment() -> None:
    """On KV pressure, compact history and prepare the next segment."""
    if _context_scheme == "reasoning_reprefill_action_sliding":
        _slide_oldest_action()
        return
    if _context_scheme == "reasoning_reprefill":
        if _state.reasoning_context is not None:
            # After dropping continuous frames, sparse thought rounds can still
            # exceed capacity. Evict one oldest pair per retry, down to zero.
            if not _state.reasoning_context.continuous and _state.reasoning_context.reasoning:
                del _state.reasoning_context.reasoning[0]
            _state.reasoning_context.clear_continuous()
            _state.history = _state.reasoning_context.messages
        _state.reasoning_boundary = None
        _do_reset(source="reasoning_reprefill")
        return
    if _state.reasoning_context is not None:
        context = _state.reasoning_context
        # Prefer removing the oldest history round; preserve the latest pair
        # for replay. Repeated retries can evict additional old rounds.
        if len(context.reasoning) > 1:
            _slide_reasoning_turns(0, 1)
            del context.reasoning[0]
        retained = max(0, len(context.reasoning) - 1)
        _slide_reasoning_turns(retained, len(_state.turn_kv_counts) - retained)
        _state.reasoning_replay = bool(context.reasoning)
        context.clear_continuous()
        _state.history = context.messages
    _state.reasoning_boundary = None


def _snapshot_reasoning_context() -> dict:
    """The sparse prefix actually used for this inference, before its reply."""
    context = _state.reasoning_context
    return {
        "history": copy.deepcopy(context.reasoning) if context is not None else [],
        "reasoning_history_rounds": _reasoning_history_rounds,
        "continuous_frames_before_current": len(context.continuous) // 2 if context is not None else 0,
        "continuous_frame_limit": (_action_window_frames
                                   if _context_scheme == "reasoning_reprefill_action_sliding" else
                                   _force_thinking_steps if _force_thinking_steps > 0 else None),
    }


def _handle_chat(messages: list[dict], max_tokens: int, parse_ms: float = 0.0,
                 capture_training_context: bool = False) -> tuple[str, dict]:
    """Returns (reply, log_extras) — log_extras is merged into the request event."""
    _check_idle_reset()
    if _stateless:
        _do_reset(source="stateless")
    if _context_scheme in ("reasoning_sliding", "reasoning_reprefill", "reasoning_reprefill_action_sliding"):
        messages = _reasoning_messages(messages)
    while True:
        try:
            reply, extras = _run_turn(messages, max_tokens, parse_ms)
            if capture_training_context and _context_scheme == "reasoning_reprefill":
                from training_context import snapshot
                extras["training_context"] = snapshot(
                    _state.system_prompt, _state.history, messages[-1],
                    _state.persistent_user_prefix)
            return reply, extras
        except _KVOverflow:
            if _context_scheme == "reasoning_reprefill_action_sliding":
                # Make room one action at a time; rebuild pending-close tokens
                # on retry, since evicting the final action cancels that debt.
                _slide_oldest_action()
                messages = _reasoning_messages(messages)
                continue
            if _context_scheme in ("reasoning_sliding", "reasoning_reprefill"):
                _reset_reasoning_segment()
                if _context_scheme == "reasoning_sliding":
                    messages = _reasoning_messages(messages)
                    continue
                messages = _reasoning_messages(messages)
                continue
            _do_reset(source="overflow")
            return _run_turn(_cold_messages(messages), max_tokens, parse_ms)


def _run_turn(messages: list[dict], max_tokens: int, parse_ms: float) -> tuple[str, dict]:
    """One prepare + prefill + decode attempt.  May raise _KVOverflow."""
    # Capture baseline AFTER reset so logged kv_before/pos_before reflect the actual start.
    kv_before  = _executor.kv_seq.item()
    pos_before = _state.req.pos
    n_cached   = len(_state.turn_kv_counts)
    t_prep = time.perf_counter()
    prefill_msgs, images, image_wh, n_evicted, cold_start = _prepare_chat(messages)
    reasoning_snapshot = (_snapshot_reasoning_context()
                          if _context_scheme in ("reasoning_sliding", "reasoning_reprefill", "reasoning_reprefill_action_sliding") else None)
    prepare_ms = (time.perf_counter() - t_prep) * 1000
    force_thinking = _should_force_thinking()
    reply, net_kv, timing = _prefill_and_decode(
        prefill_msgs, images, max_tokens, image_wh,
        force_thinking=force_thinking,
    )
    _record_thinking_result(timing["started_thinking"])
    timing["steps_since_thinking"] = _state.steps_since_thinking
    if reasoning_snapshot is not None:
        timing["reasoning_context"] = reasoning_snapshot
    # The system prefix is text-only, so it spans the same count in both spaces.
    net_rope   = timing.pop("net_rope")
    kv_delta   = _state.req.pos - _state.system_prefix - sum(_state.turn_kv_counts)
    rope_delta = _state.req.rope_pos - _state.system_prefix - sum(_state.turn_rope_counts)
    kv_delta, rope_delta = _account_pending_close(kv_delta, rope_delta,
                                                  timing.pop("carried_prev"))
    _state.turn_kv_counts.append(kv_delta)
    _state.turn_rope_counts.append(rope_delta)
    # No system-prefix subtraction and no carried-close adjustment here: the MTP
    # cache summarises draft steps, not prompt tokens, so a cold start's entries
    # belong to the turn that produced them like any other turn's.
    _state.turn_mtp_counts.append(timing.pop("net_mtp"))
    assert _state.req.pos == _state.system_prefix + sum(_state.turn_kv_counts)
    _state.total_turns  += 1
    _state.episode_turns += 1
    _state.last_request_ts = time.time()
    return reply, {**timing, "cold_start": cold_start, "n_evicted": n_evicted,
                   "kv_before": kv_before, "pos_before": pos_before, "n_cached": n_cached,
                   "parse_ms": round(parse_ms, 1), "prepare_ms": round(prepare_ms, 1)}


def _stream_chat_sync(messages: list[dict], max_tokens: int, cid: str, model_name: str, parse_ms: float = 0.0):
    """Sync generator yielding SSE bytes. FastAPI runs this in a thread pool.

    _inference_lock is held for the entire generator lifetime (including between
    yields) to prevent a second request from racing on shared GPU state.
    """
    def _sse(obj: dict) -> bytes:
        return (f"data: {json.dumps(obj)}\n\n").encode()

    base = {"id": cid, "object": "chat.completion.chunk",
            "created": int(time.time()), "model": model_name}

    with _inference_lock:
        try:
            t0 = time.perf_counter()
            _check_idle_reset()
            if _stateless:
                _do_reset(source="stateless")
            if _context_scheme in ("reasoning_sliding", "reasoning_reprefill", "reasoning_reprefill_action_sliding"):
                messages = _reasoning_messages(messages)
            n_cached   = len(_state.turn_kv_counts)
            pos_before = _state.req.pos
            t_prep = time.perf_counter()
            prefill_msgs, images, image_wh, n_evicted, cold_start = _prepare_chat(messages, streaming=True)
            prepare_ms = (time.perf_counter() - t_prep) * 1000
            force_thinking = _should_force_thinking()

            e0, e1, e2, e3, e4 = _ev

            e0.record()
            ids, pv, thw = _tokenise(prefill_msgs, images)
            carried_prev = _pending_prefix_len()
            ids = _prepend_pending_close(ids)
            while True:
                try:
                    _check_capacity(ids.shape[1] + max_tokens + 3,
                                    auto_evict=_context_scheme not in (
                                        "reasoning_sliding", "reasoning_reprefill", "reasoning_reprefill_action_sliding"))
                    break
                except _KVOverflow:
                    _reset_reasoning_segment()
                    messages = _reasoning_messages(messages)
                    prefill_msgs, images, image_wh, n_evicted, cold_start = _prepare_chat(
                        messages, streaming=True
                    )
                    n_cached = len(_state.turn_kv_counts)
                    pos_before = _state.req.pos
                    ids, pv, thw = _tokenise(prefill_msgs, images)
                    carried_prev = _pending_prefix_len()
                    ids = _prepend_pending_close(ids)
            n_prefill_tok = ids.shape[1]
            n_image_tok   = int((ids[0] == infer.IMAGE_TOKEN_ID).sum().item()) if images else 0
            e1.record()

            kv_before   = _executor.kv_seq.item()
            rope_before = _state.req.rope_pos
            mtp_before  = _executor.mtp_seq.item()
            if _context_scheme == "reasoning_reprefill_action_sliding":
                logits, draft = _prefill_action_sliding(prefill_msgs, ids, pv, thw)
            elif _context_scheme == "reasoning_sliding":
                logits, draft = _prefill_reasoning_sliding(prefill_msgs, ids, pv, thw)
            else:
                logits, draft = _executor.prefill(_state.req, ids, pixel_values=pv, grid_thw=thw)
            _state.context_initialized = True
            _state.pending_close = False   # now actually in KV
            _state.pending_tail  = None
            _state.pending_closed_by_reply = False
            e2.record()

            # Choose/force the mode token and yield it immediately (TTFT chunk).
            first_tok  = _sample_first_token(logits, force_thinking=force_thinking)
            first_id   = first_tok[0, 0].item()
            first_text = _processor.tokenizer.decode([first_id], skip_special_tokens=False)
            yield _sse({**base, "choices": [{"index": 0,
                "delta": {"role": "assistant", "content": first_text}, "finish_reason": None}]})

            tok_ids  = [first_id]
            for tid in _executor.run_streaming(_state.req, first_tok, draft, max_new_tokens=max_tokens):
                tok_ids.append(tid)
                text = _processor.tokenizer.decode([tid], skip_special_tokens=False)
                yield _sse({**base, "choices": [{"index": 0,
                    "delta": {"content": text}, "finish_reason": None}]})
            e3.record()

            yield _sse({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": n_prefill_tok,
                                  "completion_tokens": len(tok_ids),
                                  "total_tokens": n_prefill_tok + len(tok_ids)}})
            yield b"data: [DONE]\n\n"

            _state.pending_close = True   # <|im_end|>\n rides on the next turn's prefill
            _state.pending_tail  = tok_ids[-1] if _executor.tail_unbacked else None
            _state.pending_closed_by_reply = tok_ids[-1] == _IM_END_ID
            e4.record()

            torch.cuda.synchronize()
            preprocess_ms = e0.elapsed_time(e1)
            prefill_ms    = e1.elapsed_time(e2)
            decode_ms     = e2.elapsed_time(e3)
            close_ms      = e3.elapsed_time(e4)

            net_kv     = _executor.kv_seq.item() - kv_before
            net_rope   = _state.req.rope_pos - rope_before
            kv_delta   = _state.req.pos - _state.system_prefix - sum(_state.turn_kv_counts)
            rope_delta = _state.req.rope_pos - _state.system_prefix - sum(_state.turn_rope_counts)
            kv_delta, rope_delta = _account_pending_close(kv_delta, rope_delta, carried_prev)
            _state.turn_kv_counts.append(kv_delta)
            _state.turn_rope_counts.append(rope_delta)
            _state.turn_mtp_counts.append(_executor.mtp_seq.item() - mtp_before)
            n_cached = len(_state.turn_kv_counts)
            while (_context_scheme not in ("reasoning_sliding", "reasoning_reprefill", "reasoning_reprefill_action_sliding") and _state.turn_kv_counts
                   and (_state.req.pos) > _kv_window):
                n_cached = _evict_one(n_cached)
            _state.total_turns   += 1
            _state.episode_turns += 1
            _record_history(messages[-1],
                            _processor.tokenizer.decode(tok_ids, skip_special_tokens=False))
            turn_idx    = _state.episode_turns
            cycle_reset = _advance_context_window()
            started_thinking = first_id == _THOUGHT_START_ID
            _record_thinking_result(started_thinking)
            _state.last_request_ts = time.time()
            total_ms = (time.perf_counter() - t0) * 1000

            _emit({
                "event":          "request",
                "turn":           turn_idx,
                "stream":         True,
                "context_scheme": _context_scheme,
                "cycle_reset":    cycle_reset,
                "n_history":      max(0, sum(m["role"] == "user" for m in messages) - 1),
                "n_cached":       n_cached,
                "n_prefill_tok":  n_prefill_tok,
                "n_image_tok":    n_image_tok,
                "n_generated":    len(tok_ids),
                "n_evicted":      n_evicted,
                "cold_start":     cold_start,
                "has_image":      bool(images),
                "image_wh":       list(image_wh) if image_wh else None,
                "kv_before":      kv_before,
                "kv_after":       _executor.kv_seq.item(),
                "req_pos_before": pos_before,
                "req_pos_after":  _state.req.pos,
                "mtp_seq":        _executor.mtp_seq.item(),
                "system_prefix":  _state.system_prefix,
                "max_tokens":     max_tokens,
                "forced_thinking": force_thinking,
                "started_thinking": started_thinking,
                "steps_since_thinking": _state.steps_since_thinking,
                "accept_rate":    round(_executor._stream_accept_rate, 3),
                "slot_accept_rates": [round(r, 3) for r in _executor._stream_slot_accepts],
                "n_steps":        _executor._stream_n_steps,
                "parse_ms":       round(parse_ms, 1),
                "prepare_ms":     round(prepare_ms, 1),
                "preprocess_ms":  round(preprocess_ms, 1),
                "prefill_ms":     round(prefill_ms, 1),
                "decode_ms":      round(decode_ms, 1),
                "close_ms":       round(close_ms, 1),
                "total_ms":       round(total_ms, 1),
            })

        except HTTPException as exc:
            yield _sse({"error": {"message": exc.detail, "code": exc.status_code}})
            yield b"data: [DONE]\n\n"
        except Exception as exc:
            _emit({"event": "error", "exc_type": type(exc).__name__,
                   "msg": str(exc), "tb": traceback.format_exc(), "stream": True})
            yield _sse({"error": {"message": f"{type(exc).__name__}: {exc}", "code": 500}})
            yield b"data: [DONE]\n\n"


# ── FastAPI app ────────────────────────────────────────────────────────────────

app = FastAPI()


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    t_parse    = time.perf_counter()
    body       = await request.json()
    parse_ms   = (time.perf_counter() - t_parse) * 1000
    client_msgs = body.get("messages", [])
    try:
        prefix = parse_context(body.get("context"), client_msgs, stream=bool(body.get("stream", False)))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if prefix is not None:
        _do_reset(source="client_context")
        _state.persistent_user_prefix = prefix
    sys_end     = 1 if (client_msgs and client_msgs[0]["role"] == "system") else 0
    sys_msgs    = client_msgs[:sys_end]
    cur_user    = client_msgs[-1] if client_msgs else {}
    # Reconstruct full context from server-owned history; deep-copy so _prepare_chat
    # mutations (Qwen2-VL image_url normalisation) never corrupt stored items.
    messages    = sys_msgs + copy.deepcopy(_state.history) + [copy.deepcopy(cur_user)]

    max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 512)
    stream     = bool(body.get("stream", False))
    model_name = os.path.basename(MODEL_PATH)
    cid        = f"chatcmpl-{uuid.uuid4().hex}"

    if stream:
        return StreamingResponse(
            _stream_chat_sync(messages, max_tokens, cid, model_name, parse_ms=parse_ms),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    n_history  = max(0, sum(1 for m in messages if m["role"] == "user") - 1)
    t0         = time.perf_counter()

    try:
        reply, extras = _handle_chat(messages, max_tokens, parse_ms=parse_ms,
                                    capture_training_context=bool(body.get("include_training_context")))
        _record_history(cur_user, reply)
        # Read the turn index before advancing: a sawtooth boundary resets
        # episode_turns to 0, which would otherwise mislabel this turn's log.
        turn_idx    = _state.episode_turns
        cycle_reset = _advance_context_window()
        kv_before  = extras.pop("kv_before")
        pos_before = extras.pop("pos_before")
        n_cached   = extras.pop("n_cached")
    except HTTPException:
        raise
    except Exception as exc:
        _emit({
            "event":        "error",
            "exc_type":     type(exc).__name__,
            "msg":          str(exc),
            "tb":           traceback.format_exc(),
            "kv_seq":       _executor.kv_seq.item(),
            "req_pos":      _state.req.pos,
            "cached_turns": len(_state.turn_kv_counts),
            "total_turns":  _state.total_turns,
        })
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    total_ms = (time.perf_counter() - t0) * 1000

    _emit({
        "event":          "request",
        "turn":           turn_idx,
        "stream":         False,
        "context_scheme": _context_scheme,
        "cycle_reset":    cycle_reset,
        "n_history":      n_history,
        "n_cached":       n_cached,
        "n_prefill_tok":  extras["n_prefill_tok"],
        "system_prefix_cache": extras["system_prefix_cache"],
        "recomputed_prefill_tokens": extras["recomputed_prefill_tokens"],
        "n_image_tok":    extras["n_image_tok"],
        "n_generated":    extras["n_generated"],
        # kv_after - kv_before must equal n_prefill_tok + n_generated - tail_unbacked.
        # Any other value means the cache holds tokens the reply does not, which is
        # what went undetected before: 90% of turns were off by -1 to +2.
        "tail_unbacked":  extras["tail_unbacked"],
        "n_evicted":      extras["n_evicted"],
        "cold_start":     extras["cold_start"],
        "has_image":      extras["image_wh"] is not None,
        "image_wh":       extras["image_wh"],
        "kv_before":      kv_before,
        "kv_after":       _executor.kv_seq.item(),
        "req_pos_before": pos_before,
        "req_pos_after":  _state.req.pos,
        # M-RoPE position, which an image advances by max(grid_h, grid_w) rather than
        # by its token count.  The gap against req_pos is the compression.
        "rope_pos_after": _state.req.rope_pos,
        "mtp_seq":        _executor.mtp_seq.item(),
        "system_prefix":  _state.system_prefix,
        "max_tokens":     max_tokens,
        "forced_thinking": extras["forced_thinking"],
        "started_thinking": extras["started_thinking"],
        "steps_since_thinking": extras["steps_since_thinking"],
        "accept_rate":       extras["accept_rate"],
        "slot_accept_rates": extras["slot_accept_rates"],
        "n_steps":           extras["n_steps"],
        "parse_ms":       extras["parse_ms"],
        "prepare_ms":     extras["prepare_ms"],
        "preprocess_ms":  extras["preprocess_ms"],
        "prefill_ms":     extras["prefill_ms"],
        "decode_ms":      extras["decode_ms"],
        "close_ms":       extras["close_ms"],
        "total_ms":       round(total_ms, 1),
        "reply_chars":    len(reply),
        "reply_preview":  reply[:80],
    })

    response_body = {
        "id":      cid,
        "object":  "chat.completion",
        "created": int(time.time()),
        "model":   model_name,
        "choices": [{
            "index":         0,
            "message":       {"role": "assistant", "content": reply},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens":     extras["n_prefill_tok"],
            "completion_tokens": extras["n_generated"],
            "total_tokens":      extras["n_prefill_tok"] + extras["n_generated"],
        },
        "_latency_ms": round(total_ms, 1),
    }
    if body.get("include_reasoning_context") and _context_scheme in ("reasoning_sliding", "reasoning_reprefill", "reasoning_reprefill_action_sliding"):
        response_body["reasoning_context"] = extras["reasoning_context"]
    if "training_context" in extras:
        response_body["training_context"] = extras["training_context"]
    return JSONResponse(response_body)


@app.post("/reset")
async def reset():
    _do_reset(source="api")
    return {"status": "ok", "kv_seq": 0, "cached_turns": 0}


@app.get("/health")
async def health():
    return {
        "status":        "ok",
        "model_path": os.path.realpath(MODEL_PATH),
        "training_context_export": _context_scheme == "reasoning_reprefill",
        "reasoning_temperature": _executor.reasoning_temperature,
        "reasoning_top_p": _executor.reasoning_top_p,
        "action_top_p": 1.0,
        "action_temperature": _executor.action_temperature,
        "context_protocol": CONTEXT_PROTOCOL,
        "system_prefix_cache": "single_entry",
        "kv_seq":        _executor.kv_seq.item(),
        "req_pos":       _state.req.pos,
        "mtp_seq":       _executor.mtp_seq.item(),
        "cached_turns":  len(_state.turn_kv_counts),
        "turn_kv_counts": _state.turn_kv_counts,
        "turn_rope_counts": _state.turn_rope_counts,
        "turn_mtp_counts": _state.turn_mtp_counts,
        "rope_pos":      _state.req.rope_pos,
        "system_prefix": _state.system_prefix,
        "total_turns":   _state.total_turns,
        "episode_turns": _state.episode_turns,
        "steps_since_thinking": _state.steps_since_thinking,
        "force_thinking_steps": _force_thinking_steps,
        "max_context_images": _max_context_images,
        "context_scheme": _context_scheme,
        "cycle_images":  _cycle_images,
        "reasoning_history_rounds": _reasoning_history_rounds,
        "action_window_frames": (_action_window_frames
                                 if _context_scheme == "reasoning_reprefill_action_sliding" else None),
        "continuous_frame_limit": (_action_window_frames
                                   if _context_scheme == "reasoning_reprefill_action_sliding" else _force_thinking_steps
                                   if _context_scheme in ("reasoning_sliding", "reasoning_reprefill")
                                   and _force_thinking_steps > 0 else None),
        "reasoning_rounds": (len(_state.reasoning_context.reasoning)
                             if _state.reasoning_context is not None else 0),
        "reasoning_replay_pending": _state.reasoning_replay,
        "continuous_frames": (len(_state.reasoning_context.continuous) // 2
                              if _state.reasoning_context is not None else 0),
        "max_len":       _executor.max_len,
        "capacity_left": _executor.max_len - _state.req.pos,
    }


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host",            default="0.0.0.0")
    parser.add_argument("--port",            type=int, default=8000)
    parser.add_argument("--log-file",        default="server.jsonl",
                        help="Path for structured JSONL log (appended, never truncated)")
    parser.add_argument("--idle-reset-secs", type=float, default=10.0,
                        help="Reset GDN/KV state after this many seconds of inactivity (default: 10)")
    parser.add_argument("--stateless",  action="store_true",
                        help="Reset session before every request (baseline eval mode)")
    parser.add_argument("--kv-window", type=int, default=int(os.environ["MAX_LEN"]),
                        help="Max KV tokens to keep in streaming mode; evict oldest turns above this (default: MAX_LEN, otherwise 131072)")
    parser.add_argument(
        "--max-context-images",
        type=int,
        default=int(os.environ["MAX_CONTEXT_IMAGES"]),
        help=(
            "Max image-bearing turns kept in explicit context after prefill, "
            "including the current image (default: MAX_CONTEXT_IMAGES, otherwise 135)"
        ),
    )
    parser.add_argument(
        "--context-scheme",
        choices=["sliding", "sawtooth", "reasoning_sliding", "reasoning_reprefill",
                 "reasoning_reprefill_action_sliding"],
        default="sliding",
        help=(
            "Context policy. 'sliding' keeps a constant window of "
            "--max-context-images turns; 'sawtooth' grows context to "
            "--cycle-images and then hard-resets to zero, matching the training "
            "clip layout; 'reasoning_sliding' retains sparse thought rounds and "
            "re-prefills the latest thought pair with the next observation after "
            "new reasoning or --force-thinking-steps; older history stays cached"
            "; reasoning_reprefill uses the same history but re-prefills all retained "
            "thought rounds after each segment boundary; reasoning_reprefill_action_sliding "
            "slides only action frames until new reasoning triggers a full reprefill (default: sliding)"
        ),
    )
    parser.add_argument(
        "--action-window-frames", type=int,
        default=int(os.environ.get("ACTION_WINDOW_FRAMES", "120")),
        help="Action frame window including the incoming frame, for "
             "reasoning_reprefill_action_sliding only (default: ACTION_WINDOW_FRAMES or 120)",
    )
    parser.add_argument(
        "--cycle-images",
        type=int,
        default=30,
        help=(
            "Images per cycle before a hard reset, for --context-scheme sawtooth "
            "only; ignored by reasoning modes (default: 30)"
        ),
    )
    parser.add_argument(
        "--reasoning-history-rounds", type=int,
        default=int(os.environ.get("REASONING_HISTORY_ROUNDS", "15")),
        help="Thought image/user/assistant rounds retained by reasoning modes "
             "(default: REASONING_HISTORY_ROUNDS, otherwise 15); 0 disables history",
    )
    parser.add_argument(
        "--force-thinking-steps",
        type=int,
        default=-1,
        help=(
            "Force <|thought_start|> on turn N if the preceding N-1 turns did not "
            "start thinking; thinking or a session reset restarts the count. "
            "In reasoning_sliding/reasoning_reprefill this also caps the continuous segment "
            "at N frames. 1 forces every turn; <= 0 disables both forced thinking "
            "and the frame cap (default: -1)"
        ),
    )
    # model_evaluation_pause_tasks_mainstory.py always forwards one of these two
    # through PPIO_SERVER_ARGS.  Accept both so the launch does not die on an
    # unrecognised argument, but implement only the negative: constraining every
    # first token to {<|action_start|>, <|thought_start|>} is not built.  It is also
    # not needed -- prompted as _tokenise builds it, the model puts p=0.9998 on
    # <|action_start|> unaided -- so silently accepting the positive would mean
    # reporting a run as first-token-constrained when nothing constrained it.
    # --force-thinking-steps is the separate, working mechanism for periodic forced
    # reasoning; this flag is the per-turn guardrail and is a different thing.
    parser.add_argument(
        "--force-action-thought-start",
        dest="force_action_thought_start",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--no-force-action-thought-start",
        dest="force_action_thought_start",
        action="store_false",
        help=(
            "Accepted for harness compatibility; this is the only supported value. "
            "The first token is sampled unconstrained"
        ),
    )
    parser.set_defaults(force_action_thought_start=False)
    parser.add_argument(
        "--run-note",
        default="",
        help=(
            "Free-text label recorded in the startup event. Use it for the things "
            "the log cannot otherwise reconstruct — above all whether the game was "
            "running, since comparing a game-paused run against a game-running one "
            "measures the game and not the change (see progress.md)"
        ),
    )
    args = parser.parse_args()
    if args.max_context_images < 1:
        parser.error("--max-context-images must be >= 1")
    if args.action_window_frames < 1:
        parser.error("--action-window-frames must be >= 1")
    if args.cycle_images < 1:
        parser.error("--cycle-images must be >= 1")
    if args.reasoning_history_rounds < 0:
        parser.error("--reasoning-history-rounds must be >= 0")
    if args.context_scheme in ("reasoning_sliding", "reasoning_reprefill", "reasoning_reprefill_action_sliding") and args.stateless:
        parser.error(f"{args.context_scheme} requires incremental caching; omit --stateless")
    if args.force_action_thought_start:
        raise NotImplementedError(
            "--force-action-thought-start is not implemented. Nothing here "
            "constrains the first sampled token, and a run started with this flag "
            "would be indistinguishable in the log from one without it. Refusing "
            "rather than reporting a constraint that was never applied.\n"
            "  For periodic forced reasoning -- force a thought turn after N "
            "action-only turns -- use --force-thinking-steps N, which does work.\n"
            "  For unconstrained first-token sampling, which is what this server "
            "does, pass --no-force-action-thought-start or omit the flag."
        )

    global _idle_secs, _kv_window, _stateless, _max_context_images
    global _force_thinking_steps, _context_scheme, _cycle_images, _reasoning_history_rounds
    global _action_window_frames
    _idle_secs         = args.idle_reset_secs
    _kv_window         = args.kv_window
    _stateless         = args.stateless
    _max_context_images = args.max_context_images
    _context_scheme    = args.context_scheme
    _cycle_images      = args.cycle_images
    _reasoning_history_rounds = args.reasoning_history_rounds
    _force_thinking_steps = args.force_thinking_steps
    _action_window_frames = args.action_window_frames

    # Wire up JSONL handler now that we know the path
    _jsonl_handler = _JsonlHandler(args.log_file)
    _log.addHandler(_jsonl_handler)

    _emit({
        "event":      "startup",
        "attention_backend": infer.ATTENTION_BACKEND,
        "runtime_settings": runtime_settings(),
        "vit_cuda_graph": infer.VIT_CUDA_GRAPH,
        "model_path": MODEL_PATH,
        "max_len":    _executor.max_len,
        "mtp_kv_len": _executor.mtp_max_len,
        "mtp_rollback":    infer.MTP_ROLLBACK,
        "fused_decode_nsplit": infer.FUSED_DECODE_NSPLIT,
        "device":     DEVICE,
        "dtype":      str(DTYPE),
        "host":            args.host,
        "port":            args.port,
        "log_file":        args.log_file,
        "idle_reset_secs": _idle_secs,
        "stateless":       _stateless,
        "max_context_images": _max_context_images,
        "context_scheme":  _context_scheme,
        "cycle_images":    _cycle_images,
        "reasoning_history_rounds": _reasoning_history_rounds,
        "action_window_frames": (_action_window_frames
                                 if _context_scheme == "reasoning_reprefill_action_sliding" else None),
        "continuous_frame_limit": (_action_window_frames
                                   if _context_scheme == "reasoning_reprefill_action_sliding" else _force_thinking_steps
                                   if _context_scheme in ("reasoning_sliding", "reasoning_reprefill")
                                   and _force_thinking_steps > 0 else None),
        "force_thinking_steps": _force_thinking_steps,
        "run_note":        args.run_note,
        "git_commit":      _git_commit(),
        "pid":        os.getpid(),
    })

    from cpu_layout import install as install_cpu_layout
    install_cpu_layout(infer)
    if os.environ.get("LLM_PREFILL_GRAPH") == "1":
        from prefill_graph import install as install_prefill_graph
        install_prefill_graph(infer)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
