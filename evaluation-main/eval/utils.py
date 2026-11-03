import re
import traceback
import os
import copy
import json

from env.const_var import EMPTY_KEYBOARD_ACTION


FORMAT_MAPPING = {
    'LB': 'LMB',
    'RB': 'RMB',
    'MB': 'MMB',
    'Zero': '0',
    'One': '1',
    'Two': '2',
    'Three': '3',
    'Four': '4',
    'Five': '5',
    'Six': '6',
    'Seven': '7',
    'Eight': '8',
    'Nine': '9',
    'A': 'a',
    'B': 'b',
    'C': 'c',
    'D': 'd',
    'E': 'e',
    'F': 'f',
    'G': 'g',
    'H': 'h',
    'I': 'i',
    'J': 'j',
    'K': 'k',
    'L': 'l',
    'M': 'm',
    'N': 'n',
    'O': 'o',
    'P': 'p',
    'Q': 'q',
    'R': 'r',
    'S': 's',
    'T': 't',
    'U': 'u',
    'V': 'v',
    'W': 'w',
    'X': 'x',
    'Y': 'y',
    'Z': 'z',
    'F1': 'f1',
    'F2': 'f2',
    'F3': 'f3',
    'F4': 'f4',
    'F5': 'f5',
    'F6': 'f6',
    'F7': 'f7',
    'F8': 'f8',
    'F9': 'f9',
    'F10': 'f10',
    'F11': 'f11',
    'F12': 'f12',
    'Caps': 'capslock',
    'Esc': 'esc',
    'Alt': 'alt',
    'Ctrl': 'ctrl',
    'Shift': 'shift',
    'LALT': 'alt',
    'LCTRL': 'ctrl',
    'LSHIFT': 'shift',
    'RAlt': 'altright',
    'RCtrl': 'ctrlright',
    'RShift': 'shiftright',
    'Space': 'space',
    'Tab': 'tab',
    'Backspace': 'backspace',
    'Enter': 'enter',
    'PrintScreen': 'printscreen',
    'Insert': 'insert',
    'Delete': 'delete',
    'PageUp': 'pageup',
    'PageDown': 'pagedown',
    'End': 'end',
    'Home': 'home',
    'Left': 'left',
    'Up': 'up',
    'Right': 'right',
    'Down': 'down',
    ';': ';',
    '=': '=',
    ',': ',',
    '-': '-',
    '.': '.',
    '/': '/',
    '`': '`',
    '[': '[',
    '\\': '\\',
    ']': ']',
    "'": "'",
}

def parse_mouse(mouse_action, split_indice=6):
    mouse = mouse_action.replace("<|action_start|>", "").replace("<|action_sep|>", "")
    try:
        mouse = mouse.strip()
        mousex, mousey, mousez = list(map(int, mouse.split(' ')))
        mousex = int(mousex / split_indice) # 160 = 960 / 6
        mousey = int(mousey / split_indice)
        mouseScroll = int(mousez)
        mouseScroll = (1 if mouseScroll >= 0 else -1) * (abs(mouseScroll) // split_indice)
    except:
        mousex = 0
        mousey = 0
        mouseScroll = 0
    return (mousex, mousey, mouseScroll)

def parse_keyboard(keyboard):
    keyboard = keyboard.replace("<|action_end|>", "").strip()
    if keyboard:
        actions = [FORMAT_MAPPING.get(a, a) for a in keyboard.split(' ')]
    else:
        actions = EMPTY_KEYBOARD_ACTION
    return actions

def string_to_button(action_string):
    try:
        parts = action_string.replace("<|action_start|>", "").replace("<|action_end|>", "").strip().split("<|action_sep|>")

        # 第一个是鼠标位移，后面是按键序列
        mouse = parts[0]  # '0 0 0'
        actions = parts[1:]  # ['E W', 'E W', 'E W', 'E W', 'E W']

        mouse_action = parse_mouse(mouse)
        # print("mouse actions:", mouse_actions)
        generated_actions = []
        for i in range(len(actions)):
            generated_actions.append((mouse_action, parse_keyboard(actions[i])))

    except Exception as e:
        print(e)
        print(traceback.format_exc())
        generated_actions = [((0,0,0), [])] * 6
    return generated_actions

def _strip_qwen_thinking(text):
    """Remove Qwen's native thinking channel from a custom-protocol reply."""
    # A non-thinking Qwen chat template still prefills an empty think block.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

    # Be defensive with replies produced by the old template, which can have
    # an opening tag without a closing tag before our action token.  Everything
    # after that tag is native Qwen reasoning, not a custom thought.
    if "<think>" in text:
        text = text.rsplit("<think>", 1)[0]
    return text.replace("</think>", "")


def parse_output(raw_string):
    thought, separator, action_string = raw_string.partition('<|action_start|>')
    if not separator:
        raise ValueError("Model output is missing <|action_start|>")

    thought = _strip_qwen_thinking(thought)
    thought = (
        thought
        .replace('<|im_start|>', '')
        .replace('<|thought_start|>', '')
        .replace('<|thought_end|>', '')
        .strip()
    )
    return thought, string_to_button(action_string)

def reset_grasscutter_config(quest):
    from env.genshin.onekey_reset import GC_PATH

    grasscutter_config = None
    with open(os.path.join(GC_PATH, "config.json"), "r") as f:
        grasscutter_config = json.load(f)

    grasscutter_config["server"]["game"]["gameOptions"]["questing"]["enabled"] = quest

    with open(os.path.join(GC_PATH, "config.json"), "w") as f:
        json.dump(grasscutter_config, f, indent=4)

def read_last_task(task_result_path):
    if not os.path.exists(task_result_path):
        return None

    with open(task_result_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
        if not lines:
            return None
        
        last_line = lines[-1]
        last_task = json.loads(last_line)
        return last_task["task"]

def str2bool(v: str) -> bool:
    """
    Convert a string to a boolean value.

    Args:
        v (str): The string to convert.

    Returns:
        bool: The boolean value. Defaults to False.
    """
    if v is None:
        return False
    if isinstance(v, bool):
        return v
    s = v.strip().lower()
    if s in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if s in {"0", "false", "f", "no", "n", "off"}:
        return False
    
    return False
