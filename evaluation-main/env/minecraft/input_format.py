"""Minecraft engine inputs rendered as portable key/mouse notation."""

KEY_NAMES = {
    "attack": "LB",
    "use": "RB",
    "pickItem": "MB",
    "forward": "W",
    "back": "S",
    "left": "A",
    "right": "D",
    "jump": "Space",
    "sneak": "Shift",
    "sprint": "Ctrl",
    "inventory": "E",
}


def review_input(action, degrees_per_pixel=0.15):
    camera = action.get("camera", [0, 0])
    keys = [name for field, name in KEY_NAMES.items() if action.get(field)]
    return {
        "keys": keys,
        "mouse": [
            round(camera[1] / degrees_per_pixel, 3),
            round(camera[0] / degrees_per_pixel, 3),
        ],
    }
