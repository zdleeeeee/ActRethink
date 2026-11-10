"""Versioned Minecraft parsing; the model's six-button-slice protocol stays fixed."""
from eval.utils import parse_keyboard, parse_output


def parse_minecraft_output(output, action_mapping='legacy'):
    if action_mapping not in ('legacy', 'v2'):
        raise ValueError('unknown action_mapping')
    # The shared parser silently zeroes malformed mouse fields. Validate first.
    if output.count('<|action_start|>') != 1 or output.count('<|action_end|>') != 1:
        raise ValueError('expected one complete action block')
    block = output.split('<|action_start|>', 1)[1].split('<|action_end|>', 1)[0]
    parts = block.split('<|action_sep|>')
    if len(parts) != 7 or len(parts[0].strip().split(' ')) != 3:
        raise ValueError('expected dx dy wheel and six key slices')
    dx, dy, wheel = map(int, parts[0].strip().split(' '))
    thought, parsed = parse_output(output)
    if action_mapping == 'v2':
        # Fractions keep the six-slice log interface; the adapter divides their
        # chunk total directly over four ticks. Wheel is one discrete event.
        parsed = [((dx/6, dy/6, wheel if i == 0 else 0), parse_keyboard(keys))
                  for i, keys in enumerate(parts[1:])]
    return thought, parsed
