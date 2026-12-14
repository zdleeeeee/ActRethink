"""Opt-in semantic context export for supervised experience collection."""
import copy


def snapshot(system, history, current, persistent_prefix=None):
    messages = ([{"role": "system", "content": system}] if system else [])
    messages += copy.deepcopy(history) + [copy.deepcopy(current)]
    if persistent_prefix is not None:
        present = any(isinstance(m.get("content"), list) and any(
            p.get("type") == "text" and p.get("text") == persistent_prefix for p in m["content"])
            for m in messages if m["role"] == "user")
        if not present:
            first = next(m for m in messages if m["role"] == "user")
            if isinstance(first["content"], str):
                first["content"] = [{"type": "text", "text": first["content"]}]
            first["content"].insert(0, {"type": "text", "text": persistent_prefix})
    return {"schema": 1, "messages": messages, "chat_template_kwargs": {"enable_thinking": False}}
