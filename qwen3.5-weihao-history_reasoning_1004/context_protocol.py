"""Validated transport metadata for a persistent user text prefix.

No game, guidance, segment ID or application schema is interpreted here.
"""

PROTOCOL = "persistent_user_prefix_v1"


def parse_context(value, messages, *, stream=False):
    if value is None:
        return None
    if stream:
        raise ValueError(
            "context metadata is supported only for non-streaming requests"
        )
    if (
        not isinstance(value, dict)
        or set(value) != {"reset", "persistent_user_prefix"}
        or value["reset"] is not True
    ):
        raise ValueError("context requires reset=true and persistent_user_prefix")
    prefix = value["persistent_user_prefix"]
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("persistent_user_prefix must be nonempty text")
    if not messages or messages[-1].get("role") != "user":
        raise ValueError("context requires a current user message")
    parts = messages[-1].get("content")
    if (
        not isinstance(parts, list)
        or not parts
        or parts[0].get("type") != "text"
        or parts[0].get("text") != prefix
    ):
        raise ValueError(
            "persistent prefix must equal the first current-user text block"
        )
    return prefix
