import json
import os
from pathlib import Path
import random
import urllib.error
import urllib.request

MOCK_SPACE_RESPONSE = (
    "<|action_start|>0 0 0"
    + "<|action_sep|> Space" * 6
    + "<|action_end|>"
)


DEFAULT_MODEL_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL_NAME = "gpt-5.5"
MODEL_PROVIDER_CHOICES = ["mock", "mock-forward", "api"]
_DOTENV_LOADED = False


class MockModelClient:
    def __init__(self, response):
        self.response = response
        self.last_request = None
        self.last_response = None

    def complete(
        self,
        processed_frame=None,
        instruction="",
        messages=None,
        user_message=None,
    ):
        self.last_request = {"provider": "mock"}
        self.last_response = {"content": self.response}
        return self.response


class MockForwardModelClient:
    def __init__(self, mouse_x_range=(-120, 120), mouse_y_range=(-20, 20)):
        self.mouse_x_range = mouse_x_range
        self.mouse_y_range = mouse_y_range
        self.last_request = None
        self.last_response = None

    def complete(
        self,
        processed_frame=None,
        instruction="",
        messages=None,
        user_message=None,
    ):
        mouse_x = random.randint(*self.mouse_x_range)
        mouse_y = random.randint(*self.mouse_y_range)
        response = (
            f"<|action_start|>{mouse_x} {mouse_y} 0<|action_sep|> "
            "W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_end|>"
        )
        self.last_request = {
            "provider": "mock-forward",
            "mouse_x_range": self.mouse_x_range,
            "mouse_y_range": self.mouse_y_range,
        }
        self.last_response = {"content": response}
        return response


class OpenAICompatibleModelClient:
    def __init__(
        self,
        provider_name,
        api_url,
        model,
        api_key=None,
        max_completion_tokens=512,
        temperature=0.0,
        timeout=30.0,
    ):
        self.provider_name = provider_name
        self.api_url = api_url
        self.api_key = api_key
        self.model = model
        self.max_completion_tokens = max_completion_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.last_request = None
        self.last_response = None

    def complete(
        self,
        processed_frame=None,
        instruction="",
        messages=None,
        user_message=None,
    ):
        request_messages = list(messages or [])
        request_messages.append(
            user_message or make_user_message(processed_frame, instruction)
        )
        payload = {
            "model": self.model,
            "messages": request_messages,
            "max_completion_tokens": self.max_completion_tokens,
            "temperature": self.temperature,
            "stream": False,
        }
        self.last_request = {
            "provider": self.provider_name,
            "api_url": self.api_url,
            "headers": _sanitized_headers(self.api_key),
            "payload": payload,
        }
        response = self._post_json(payload)
        self.last_response = response
        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                f"{self.provider_name} API response did not contain choices[0].message.content: "
                f"{json.dumps(response, ensure_ascii=False)[:1000]}"
            ) from exc

        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(f"{self.provider_name} API returned an empty message")
        return content

    def _post_json(self, payload):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            self.last_response = {
                "error": {
                    "type": "http_error",
                    "status": exc.code,
                    "body": body[:10000],
                }
            }
            raise RuntimeError(
                f"{self.provider_name} API HTTP {exc.code}: {body[:1000]}"
            ) from exc
        except urllib.error.URLError as exc:
            self.last_response = {
                "error": {
                    "type": "url_error",
                    "reason": str(exc),
                }
            }
            raise RuntimeError(f"{self.provider_name} API request failed: {exc}") from exc

        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            self.last_response = {
                "error": {
                    "type": "json_decode_error",
                    "body": body[:10000],
                }
            }
            raise RuntimeError(
                f"{self.provider_name} API returned non-JSON response: {body[:1000]}"
            ) from exc


def make_model_client(provider):
    load_dotenv()
    if provider == "mock":
        return MockModelClient(MOCK_SPACE_RESPONSE)
    if provider == "mock-forward":
        return MockForwardModelClient()
    if provider == "api":
        return _make_api_client()
    raise ValueError(f"Unsupported model provider: {provider}")


def load_dotenv(path=None):
    global _DOTENV_LOADED
    if path is None and _DOTENV_LOADED:
        return

    protected_keys = set(os.environ)
    paths = [Path(path)] if path else _dotenv_candidates()
    for dotenv_path in paths:
        _load_dotenv_file(dotenv_path, protected_keys)
    if path is None:
        _DOTENV_LOADED = True


def _dotenv_candidates():
    module_path = Path(__file__).resolve()
    workspace_root = module_path.parents[2]
    cyberpunk_eval_root = module_path.parent
    candidates = [
        workspace_root / ".env",
        cyberpunk_eval_root / ".env",
        Path.cwd() / ".env",
    ]
    explicit_path = _getenv_any(["MODEL_DOTENV_PATH", "CP2077_DOTENV_PATH"])
    if explicit_path:
        candidates.append(Path(explicit_path))
    return _unique_paths(candidates)


def _unique_paths(paths):
    seen = set()
    unique = []
    for path in paths:
        resolved = path.expanduser().resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(resolved)
    return unique


def _load_dotenv_file(path, protected_keys):
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        key, value = _parse_dotenv_line(raw_line)
        if key and key not in protected_keys:
            os.environ[key] = value


def _parse_dotenv_line(raw_line):
    line = raw_line.strip()
    if not line or line.startswith("#"):
        return None, None
    if line.startswith("export "):
        line = line[len("export "):].lstrip()
    key, separator, value = line.partition("=")
    if not separator:
        return None, None

    key = key.strip()
    if not key or any(char.isspace() for char in key):
        return None, None

    value = _strip_inline_comment(value.strip())
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    return key, value


def _strip_inline_comment(value):
    quote = None
    for index, char in enumerate(value):
        if char in {"'", '"'}:
            quote = None if quote == char else char if quote is None else quote
        elif char == "#" and quote is None:
            if index == 0 or value[index - 1].isspace():
                return value[:index].rstrip()
    return value


def _sanitized_headers(api_key):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer ***"
    return headers


def _make_api_client():
    api_key = _getenv_any(
        ["MODEL_API_TOKEN", "MODEL_API_KEY", "CP2077_MODEL_API_KEY", "OPENAI_API_KEY"]
    )
    if not api_key:
        raise ValueError(
            "api provider requires MODEL_API_TOKEN in the environment or .env"
        )
    return OpenAICompatibleModelClient(
        provider_name="api",
        api_url=_configured_api_url(
            api_url_envs=["MODEL_API_URL", "CP2077_MODEL_API_URL", "OPENAI_API_URL"],
            base_url_envs=[
                "MODEL_BASE_URL",
                "CP2077_MODEL_BASE_URL",
                "OPENAI_BASE_URL",
            ],
            default_base_url=DEFAULT_MODEL_BASE_URL,
        ),
        api_key=api_key,
        model=_getenv_any(
            ["MODEL_NAME", "CP2077_MODEL_NAME", "OPENAI_MODEL"],
            DEFAULT_MODEL_NAME,
        ),
        max_completion_tokens=_int_env_any(
            [
                "MODEL_MAX_OUTPUT_TOKENS",
                "MODEL_MAX_COMPLETION_TOKENS",
                "MODEL_MAX_TOKENS",
                "CP2077_MODEL_MAX_TOKENS",
            ],
            512,
        ),
        temperature=_float_env_any(
            ["MODEL_TEMPERATURE", "CP2077_MODEL_TEMPERATURE"],
            0.0,
        ),
        timeout=_float_env_any(["MODEL_TIMEOUT", "CP2077_MODEL_TIMEOUT"], 30.0),
    )


def make_user_message(processed_frame, instruction):
    return {
        "role": "user",
        "content": _make_user_content(processed_frame, instruction),
    }


def _make_user_content(processed_frame, instruction):
    text = (
        "Choose the next Cyberpunk 2077 keyboard/mouse action for this step. "
        "Use nonzero mouse X/Y to rotate the camera when steering, searching, "
        "or aligning with the objective. Return only the action string in the "
        "required format."
    )
    if instruction:
        text = f"{text}\nTask: {instruction}"

    if not processed_frame:
        return f"{text}\nNo screen capture was provided."

    return [
        {"type": "text", "text": text},
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{processed_frame}"},
        },
    ]


def _configured_api_url(api_url_envs, base_url_envs, default_base_url=None):
    api_url = _getenv_any(api_url_envs)
    if api_url:
        return api_url

    base_url = _getenv_any(base_url_envs, default_base_url)
    if not base_url:
        raise ValueError(
            "model API URL is not configured. Set MODEL_BASE_URL to an "
            "OpenAI-compatible /v1 base URL or MODEL_API_URL to a full "
            "/chat/completions URL."
        )
    base_url = base_url.rstrip("/")
    if base_url.endswith("/chat/completions"):
        return base_url
    return base_url + "/chat/completions"


def _getenv_any(names, default=None):
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return default


def _int_env_any(names, default):
    value = _getenv_any(names)
    if not value:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{'/'.join(names)} must be an integer") from exc


def _float_env_any(names, default):
    value = _getenv_any(names)
    if not value:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{'/'.join(names)} must be a float") from exc
