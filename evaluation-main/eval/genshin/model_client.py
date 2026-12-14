"""Model client for an already-running OpenAI-compatible server.

  Static mode — set MODEL_API_URL or MODEL_BASE_URL:
    Connects to an already-running server; no lifecycle management.
    OPENAI_API_URL is accepted as a legacy fallback.

Configuration:
  MODEL_NAME / OPENAI_MODEL   model name in requests (default: Genshin_model)
  MODEL_API_KEY               bearer token (optional for local servers)
  MODEL_MAX_TOKENS            default 2048
  MODEL_TEMPERATURE           default 1.0
  MODEL_TOP_P                 default 1.0
  MODEL_TIMEOUT               request timeout seconds (default 60.0)

Usage:
  with make_model_client() as client:
      content = client.complete(messages)
"""

import json
import os
from datetime import datetime, timezone

import orjson
import requests
from pathlib import Path

_DOTENV_LOADED = False

DEFAULT_BASE_URL = "http://localhost:9000"
DEFAULT_MODEL    = "Genshin_model"


def make_model_client():
    """Return a context manager that yields a ready GenshinModelClient."""
    _load_dotenv()
    return _StaticModelClient(
        api_url=_resolve_api_url(),
        model=_getenv("MODEL_NAME", "OPENAI_MODEL", default=DEFAULT_MODEL),
        api_key=_getenv("MODEL_API_KEY"),
        max_tokens=int(_getenv("MODEL_MAX_TOKENS", default="2048")),
        temperature=float(_getenv("MODEL_TEMPERATURE", default="1.0")),
        top_p=float(_getenv("MODEL_TOP_P", default="1.0")),
        timeout=float(_getenv("MODEL_TIMEOUT", default="60.0")),
    )


# ── HTTP client ───────────────────────────────────────────────────────────────

class GenshinModelClient:
    """Thin OpenAI-compatible /v1/chat/completions client."""

    def __init__(self, api_url, model, api_key=None,
                 max_tokens=2048, temperature=1.0, top_p=1.0, timeout=60.0):
        self.api_url = api_url
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.timeout = timeout
        self._session = requests.Session()

    def check_server_config(self, *, reasoning, log_path):
        """Validate server-owned generation policy and save it beside the run log."""
        health_url = self.api_url.replace("/v1/chat/completions", "/health")
        try:
            response = self._session.get(health_url, timeout=self.timeout)
            response.raise_for_status()
            health = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise RuntimeError(f"Cannot read model server configuration at {health_url}: {exc}") from exc

        required = ("force_thinking_steps", "max_context_images", "context_scheme", "cycle_images", "max_len")
        if not isinstance(health, dict) or any(key not in health for key in required):
            raise RuntimeError("Server /health must expose the Qwen context and thinking configuration")
        self.server_health = health
        config = {key: health[key] for key in required}
        print("Model server configuration: " + json.dumps(config, ensure_ascii=False), flush=True)
        if not reasoning and config["force_thinking_steps"] > 0:
            raise ValueError(
                "Instant evaluation conflicts with server --force-thinking-steps > 0. "
                "Restart the server with --force-thinking-steps -1, or enable --reasoning."
            )

        config_path = Path(str(log_path) + ".server.jsonl")
        config_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "api_url": self.api_url,
            "reasoning": reasoning,
            "server_config": config,
        }
        with config_path.open("a", encoding="utf-8") as fout:
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
        return config

    def reset(self) -> None:
        """Call POST /reset on the server to clear KV cache and history."""
        reset_url = self.api_url.replace("/v1/chat/completions", "/reset")
        try:
            self._session.post(reset_url, timeout=10).raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f"Server reset failed: {exc}") from exc

    def complete(self, messages: list, model=None, *, context=None) -> str:
        payload = {
            "model": model or self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "stream": False,
            # Qwen3.5's bundled chat template otherwise appends ``<think>`` to
            # the assistant generation prompt.  This project has its own
            # thought/action protocol, so the native Qwen reasoning channel
            # must stay disabled.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if context is not None:
            if getattr(self, "server_health", {}).get("context_protocol") != "persistent_user_prefix_v1":
                raise RuntimeError("Server does not support persistent_user_prefix_v1")
            payload["context"] = context
        if getattr(self, "capture_training_context", False):
            payload["include_training_context"] = True
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            resp = self._session.post(self.api_url, data=orjson.dumps(payload), headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            body = orjson.loads(resp.content)
            self.last_training_context = body.get("training_context")
        except requests.HTTPError as exc:
            raise RuntimeError(
                f"Model API HTTP {exc.response.status_code}: {exc.response.text[:500]}"
            ) from exc
        except requests.RequestException as exc:
            raise RuntimeError(f"Model API request failed: {exc}") from exc

        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                f"Unexpected API response: {json.dumps(body)[:500]}"
            ) from exc

        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Model API returned an empty message")
        return content


# ── context managers ──────────────────────────────────────────────────────────

class _StaticModelClient(GenshinModelClient):
    """No-op lifecycle; wraps an already-running server."""

    def __enter__(self):
        from eval.stop_control import current_stop, StoppableModel
        stop = current_stop()
        if stop is not None:
            return StoppableModel(self, stop)
        return self

    def __exit__(self, *_):
        pass


def _resolve_api_url():
    url = _getenv("MODEL_API_URL", "OPENAI_API_URL")
    if url:
        if url.endswith("/chat/completions"):
            return url
        return url.rstrip("/") + "/chat/completions"
    base = _getenv("MODEL_BASE_URL", default=DEFAULT_BASE_URL)
    return base.rstrip("/") + "/v1/chat/completions"


def _getenv(*names, default=None):
    for name in names:
        v = os.environ.get(name)
        if v:
            return v
    return default


def _load_dotenv():
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    _DOTENV_LOADED = True
    protected = set(os.environ)
    for path in _dotenv_candidates():
        _load_file(path, protected)


def _dotenv_candidates():
    root = Path(__file__).resolve().parents[2]
    return [root / ".env", Path.cwd() / ".env"]


def _load_file(path, protected):
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, sep, val = line.partition("=")
        if not sep:
            continue
        key = key.strip()
        if not key or key in protected:
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        os.environ[key] = val
