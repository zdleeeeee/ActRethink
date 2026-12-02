"""Tick-driven MineStudio adapter with chunk and single-tick execution."""
from pathlib import Path
import math
from copy import deepcopy
import numpy as np

KEYS = {
    'w': 'forward', 's': 'back', 'a': 'left', 'd': 'right',
    'space': 'jump', 'shift': 'sneak', 'shiftleft': 'sneak',
    'shiftright': 'sneak', 'ctrl': 'sprint', 'ctrlleft': 'sprint',
    'ctrlright': 'sprint', 'lmb': 'attack', 'rmb': 'use',
    'mmb': 'pickItem', 'e': 'inventory', 'q': 'drop',
    **{str(i): f'hotbar.{i}' for i in range(1, 10)},
}

INPUT_NAMES = {'lmb':'LB','rmb':'RB','mmb':'MB','space':'Space',
    'shift':'Shift','shiftleft':'Shift','shiftright':'RShift',
    'ctrl':'Ctrl','ctrlleft':'Ctrl','ctrlright':'RCtrl',
    **{str(i):name for i,name in enumerate(('One','Two','Three','Four','Five','Six','Seven','Eight','Nine'),1)}}

class PreparedTick(tuple):
    """Engine command plus its source input; unpacking remains (action, slot)."""
    def __new__(cls, action, slot, inputs):
        obj = super().__new__(cls, (action, slot))
        obj.inputs = inputs
        return obj

    def __getnewargs__(self):
        return self[0], self[1], self.inputs

class MinecraftEnvAdapter:
    """Accept six parsed 30-Hz slices, advance four 20-Hz Minecraft ticks.

    legacy: overlap integration and midpoint buttons. v2: chunk mouse total/4
    and midpoint buttons with a one-tick minimum for otherwise missed held runs.
    Wheel events occur at the beginning of their source slice (up selects previous
    slot). Unsupported inputs raise before any tick executes. Only RGB is returned
    as observation; simulator metadata remains in info for evaluation.
    """
    def __init__(self, *, simulator=None, obs_size=(640, 360), seed=0,
                 degrees_per_pixel=0.15, settle_ticks=20, callbacks=None, action_mapping="v2"):
        if not math.isfinite(degrees_per_pixel) or degrees_per_pixel <= 0:
            raise ValueError('degrees_per_pixel must be finite and positive')
        if not isinstance(settle_ticks, int) or settle_ticks < 0:
            raise ValueError('settle_ticks must be a nonnegative integer')
        if action_mapping not in ('legacy', 'v2'):
            raise ValueError('unknown action_mapping')
        self.action_mapping = action_mapping
        self.degrees_per_pixel = degrees_per_pixel
        self.settle_ticks = settle_ticks
        self.hotbar_slot = 1
        self.instruction = ''
        self.ready = False
        self.closed = False
        self._commands = None
        self._voxel_bounds = None
        if simulator is None:
            from minestudio.simulator import MinecraftSim
            from minestudio.simulator.callbacks import CommandsCallback
            self._commands = CommandsCallback([])
            simulator = MinecraftSim(action_type='env', obs_size=obs_size, seed=seed,
                                     callbacks=list(callbacks or []))
        self.sim = simulator

    def reset(self, task_config=None):
        if self.closed:
            raise RuntimeError('adapter is closed')
        self.ready = False
        if isinstance(task_config, (str, Path)):
            import yaml
            task_config = yaml.safe_load(Path(task_config).read_text())
        config = {} if task_config is None else task_config
        if not isinstance(config, dict):
            raise ValueError('task_config must be a YAML mapping or path')
        commands = config.get('custom_init_commands', [])
        instruction = config.get('text', '')
        if (not isinstance(commands, list) or
            any(not isinstance(c, str) or not c.startswith('/') for c in commands) or
            not isinstance(instruction, str)):
            raise ValueError('invalid task commands or text')
        if self._commands is None and commands:
            raise ValueError('injected simulator does not support task commands')
        if self._commands is not None:
            self._commands.commands = list(commands)
        self._voxel_bounds = config.get('evaluation', {}).get('initial', {}).get('marker', {}).get('bounds')
        if self._voxel_bounds is not None:
            if len(self._voxel_bounds) != 6 or any(not isinstance(v, int) for v in self._voxel_bounds):
                raise ValueError('marker bounds must be six integers')
        self.instruction = instruction
        obs, info = self.sim.reset()
        for _ in range(self.settle_ticks):
            obs, _, terminated, truncated, info = self.sim.step(self.sim.noop_action())
            if terminated or truncated:
                raise RuntimeError('episode ended during reset settling')
        if self._commands is not None:
            # Teleports start chunk loading. Allow simulation time between
            # commands so a following /fill can address the destination chunks.
            for command in commands:
                self._commands.commands = [command]
                obs, info = self._commands.after_reset(self.sim, obs, info)
                for _ in range(self.settle_ticks):
                    obs, _, terminated, truncated, info = self.sim.step(self.sim.noop_action())
                    if terminated or truncated:
                        raise RuntimeError('episode ended settling task commands')
        for command in config.get('evaluation', {}).get('initial_check_commands', []):
            if not isinstance(command, str) or not command.startswith('/'):
                raise ValueError('invalid initial check command')
            from minestudio.simulator.callbacks import CommandsCallback
            obs, info = CommandsCallback([command]).after_reset(self.sim, obs, info)
        if config.get('evaluation', {}).get('initial_check_commands'):
            for _ in range(3):
                obs, _, terminated, truncated, info = self.sim.step(self.sim.noop_action())
                if terminated or truncated: raise RuntimeError('episode ended during initial audit')
        for command in config.get('evaluation', {}).get('start_commands', []):
            if not isinstance(command, str) or not command.startswith('/'):
                raise ValueError('invalid evaluation start command')
            from minestudio.simulator.callbacks import CommandsCallback
            obs, info = CommandsCallback([command]).after_reset(self.sim, obs, info)
        # Select slot 1 explicitly rather than guessing simulator state.
        action = self.sim.noop_action(); action['hotbar.1'] = 1
        if self._voxel_bounds is not None: action['voxels'] = self._voxel_bounds
        obs, _, terminated, truncated, info = self.sim.step(action)
        if terminated or truncated:
            raise RuntimeError('episode ended selecting initial hotbar slot')
        self.hotbar_slot = 1
        self.ready = True
        return obs['image'].copy(), info

    def _convert(self, actions):
        if len(actions) != 6:
            raise ValueError('expected exactly six 30-Hz action slices (200 ms)')
        normalized = []
        for mouse, keys in actions:
            if len(mouse) != 3 or not all(math.isfinite(float(v)) for v in mouse):
                raise ValueError('mouse must contain finite dx, dy, wheel')
            if int(mouse[2]) != mouse[2]:
                raise ValueError('wheel must be an integer')
            names = {key.lower() for key in keys}
            if names - KEYS.keys():
                raise ValueError(f'unsupported Minecraft keys: {sorted(names - KEYS.keys())}')
            normalized.append((mouse, names))
        # v2 keeps midpoint duration where representable. A held run missed by all
        # tick midpoints is assigned to its greatest-overlap tick (ties: earlier).
        # This gives a 33ms tap one tick, without expanding it into two ticks.
        tick_keys = [set(normalized[i][1]) for i in (0, 2, 3, 5)]
        if self.action_mapping == 'v2':
            available = self.sim.noop_action()
            for _, names in normalized:
                missing = {KEYS[k] for k in names if KEYS[k] not in available}
                if missing:
                    raise ValueError(f'engine does not expose actions: {sorted(missing)}')
            for key in set().union(*(names for _, names in normalized)):
                if key.isdigit():
                    continue  # Hotbar selections are handled as discrete events below.
                index = 0
                while index < 6:
                    if key not in normalized[index][1]:
                        index += 1
                        continue
                    start_run = index
                    while index < 6 and key in normalized[index][1]:
                        index += 1
                    if not any(start_run <= (t+.5)*1.5 < index for t in range(4)):
                        target = max(range(4), key=lambda t: max(0., min((t+1)*1.5, index)-max(t*1.5, start_run)))
                        tick_keys[target].add(key)
        result = []
        slot = self.hotbar_slot
        previous_slice = 0
        for tick in range(4):
            # Source-slice units: each Minecraft tick covers 1.5 source slices.
            start, end = tick * 1.5, (tick + 1) * 1.5
            action = self.sim.noop_action()
            for key in tick_keys[tick]:
                action[KEYS[key]] = 1
            if self.action_mapping == 'v2':
                # Mouse is a chunk total, independent of the six button time slices.
                camera = np.array([math.fsum(m[1] for m, _ in normalized),
                                   math.fsum(m[0] for m, _ in normalized)]) * self.degrees_per_pixel / 4
            else:
                camera = np.zeros(2, dtype=np.float32)
                for index, (mouse, _) in enumerate(normalized):
                    overlap = max(0., min(end, index + 1) - max(start, index))
                    camera += np.array([mouse[1], mouse[0]], dtype=np.float32) * overlap * self.degrees_per_pixel
            action['camera'] = camera
            input_keys={k for k in tick_keys[tick] if not k.isdigit()}
            input_wheel=0
            # Slot-selection and wheel are discrete events, processed once per slice.
            while previous_slice < 6 and previous_slice < end:
                mouse, names = normalized[previous_slice]
                slots = sorted(int(k) for k in names if k.isdigit())
                if len(slots) > 1:
                    raise ValueError('multiple hotbar keys in one slice')
                if slots:
                    input_keys.update(str(i) for i in slots)
                    slot = slots[0]
                input_wheel += int(mouse[2])
                slot = (slot - 1 - int(mouse[2])) % 9 + 1
                previous_slice += 1
            # Explicitly select tracked slot; wheel never requires GUI automation.
            for i in range(1,10):
                action[f'hotbar.{i}'] = int(i == slot)
            inputs={'keys':sorted({INPUT_NAMES.get(k,k.upper()) for k in input_keys}),
                    'mouse':[float(camera[1]/self.degrees_per_pixel),float(camera[0]/self.degrees_per_pixel)],
                    'wheel':input_wheel}
            result.append(PreparedTick(action, slot, inputs))
        return result

    def validate_actions(self, actions):
        """Validate a whole parsed chunk without advancing simulation or slot state."""
        self._convert(actions)

    def prepare_actions(self, actions):
        """Convert a complete chunk without advancing the simulator or hotbar."""
        return self._convert(actions)

    def step_tick(self, prepared, *, time_mode='realtime'):
        """Execute exactly one prevalidated tick; called only by the env owner."""
        if not self.ready or self.closed:
            raise RuntimeError('reset is required before step')
        action, slot = prepared
        inputs = deepcopy(prepared.inputs)
        obs, reward, terminated, truncated, info = self.sim.step(action)
        self.hotbar_slot = slot
        if terminated or truncated:
            self.ready = False
        info = dict(info)
        info['adapter'] = {'executed_ticks': 1, 'simulated_seconds': .05,
                           'degrees_per_pixel': self.degrees_per_pixel,
                           'time_mode': time_mode, 'action_mapping': self.action_mapping,
                           'tick_inputs': [inputs],
                           'tick_actions': [{k: v.tolist() if isinstance(v, np.ndarray) else v
                                             for k, v in action.items()}]}
        return obs['image'].copy(), float(reward), terminated, truncated, info

    def step(self, actions, thought=None):
        if not self.ready or self.closed:
            raise RuntimeError('reset is required before step')
        ticks = self._convert(actions)  # Validate whole chunk before executing.
        reward_sum = 0.
        executed = 0
        tick_actions = []
        tick_inputs = []
        for prepared in ticks:
            action, slot = prepared
            if self.action_mapping == "v2":
                tick_actions.append({k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in action.items()})
            obs, reward, terminated, truncated, info = self.sim.step(action)
            tick_inputs.append(deepcopy(prepared.inputs))
            self.hotbar_slot = slot
            reward_sum += float(reward)
            executed += 1
            if terminated or truncated:
                self.ready = False
                break
        info = dict(info)
        info['adapter'] = {'executed_ticks': executed, 'simulated_seconds': executed / 20,
                           'degrees_per_pixel': self.degrees_per_pixel,
                           'time_mode': 'synchronous_tick_driven'}
        if self.action_mapping == 'v2':
            info['adapter'].update(action_mapping='v2', tick_actions=tick_actions, tick_inputs=tick_inputs)
        return obs['image'].copy(), reward_sum, terminated, truncated, info

    def close(self):
        if not self.closed:
            self.closed = True
            self.ready = False
            self.sim.close()
