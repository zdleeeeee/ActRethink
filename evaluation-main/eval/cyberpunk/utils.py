"""Image and action helpers used by Cyberpunk model evaluation."""

import base64
import re

import cv2
import numpy as np


ACTION_RE = re.compile(
    r"<\|action_start\|>.*?<\|action_end\|>", re.DOTALL
)
KEY_ALIASES = {
    # Mouse sentinels must match CyberpunkEnv.MOUSE_BUTTON_MAPPING.
    # "left"/"right" are keyboard arrow keys in input_wrapper.
    "LB": "LMB",
    "RB": "RMB",
    "MB": "MMB",
    "LMB": "LMB",
    "RMB": "RMB",
    "MMB": "MMB",
    "Zero": "0",
    "One": "1",
    "Two": "2",
    "Three": "3",
    "Four": "4",
    "Five": "5",
    "Six": "6",
    "Seven": "7",
    "Eight": "8",
    "Nine": "9",
    "Caps": "capslock",
    "LALT": "alt",
    "LCTRL": "ctrl",
    "LSHIFT": "shift",
    "RAlt": "altright",
    "RCtrl": "ctrlright",
    "RShift": "shiftright",
    "Esc": "esc",
    "Escape": "esc",
    "Space": "space",
    "Ctrl": "ctrl",
    "Shift": "shift",
    "Tab": "tab",
    "Enter": "enter",
}


def extract_action_string(raw_response):
    match = ACTION_RE.search(str(raw_response or ""))
    return match.group(0) if match else None


def parse_output(raw_response):
    action_string = extract_action_string(raw_response)
    if not action_string:
        raise ValueError("Model response did not contain a complete action string")

    thought = str(raw_response).split("<|action_start|>", 1)[0]
    thought = (
        thought.replace("<|im_start|>", "")
        .replace("<|thought_start|>", "")
        .replace("<|thought_end|>", "")
        .strip()
    )
    body = action_string[len("<|action_start|>") : -len("<|action_end|>")]
    separator = "<|action_sep|>" if "<|action_sep|>" in body else ";"
    parts = [part.strip() for part in body.split(separator)]
    if len(parts) < 2:
        raise ValueError("Action string must contain mouse data and keyboard chunks")

    mouse_values = parts[0].split()
    if len(mouse_values) != 3:
        raise ValueError("Mouse action must contain X Y Z")
    try:
        mouse_x, mouse_y, mouse_z = (int(value) for value in mouse_values)
    except ValueError as exc:
        raise ValueError("Mouse action values must be integers") from exc

    keyboard_chunks = parts[1:]
    while keyboard_chunks and not keyboard_chunks[-1]:
        keyboard_chunks.pop()
    if not keyboard_chunks:
        keyboard_chunks = [""] * 6
    if len(keyboard_chunks) < 6:
        keyboard_chunks.extend([""] * (6 - len(keyboard_chunks)))
    elif len(keyboard_chunks) > 6:
        keyboard_chunks = keyboard_chunks[:6]

    chunk_count = len(keyboard_chunks)
    mouse = (
        int(mouse_x / chunk_count),
        int(mouse_y / chunk_count),
        int(mouse_z / chunk_count),
    )
    actions = []
    for chunk in keyboard_chunks:
        keys = [KEY_ALIASES.get(key, key.lower()) for key in chunk.split()]
        actions.append((mouse, keys))
    return thought, actions


def process_frame(frame):
    if frame is None:
        return None
    frame = np.asarray(np.clip(frame, 0, 255), dtype=np.uint8)
    resized = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
    ok, encoded = cv2.imencode(".jpg", resized)
    if not ok:
        raise RuntimeError("Failed to JPEG-encode captured frame")
    return base64.b64encode(encoded).decode("utf-8")
