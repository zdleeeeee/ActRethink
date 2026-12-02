"""Portable executed input events: never engine/game state."""

import math


def input_event(value):
    if not isinstance(value, dict) or set(value) - {"keys", "mouse", "wheel"}:
        raise ValueError("input event permits only keys, mouse and wheel")
    keys = value.get("keys", [])
    mouse = value.get("mouse", [0.0, 0.0])
    wheel = value.get("wheel", 0)
    if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys):
        raise ValueError("keys must be a string list")
    if len(mouse) != 2 or not all(
        isinstance(v, (int, float)) and math.isfinite(v) for v in mouse
    ):
        raise ValueError("mouse must be finite dx/dy")
    if type(wheel) is not int:
        raise ValueError("wheel must be an integer")
    return {"keys": list(keys), "mouse": list(mouse), "wheel": wheel}
