import math
import time

from env.game_suspend import resume_game
from env.cyberpunk.onekey_reset import load_save


class CyberpunkTask:
    def __init__(self, **kwargs):
        self.task_name = kwargs.get("task_name")
        self.save_name = kwargs.get("save_name")
        self.init_pos = kwargs.get("init_pos")
        self.init_yaw = kwargs.get("init_yaw", kwargs.get("rot", 0))
        self.prompt = kwargs.get("prompt", "")
        self.max_step = kwargs.get("max_step", 200)
        self.time_hms = kwargs.get("time_hms")
        self.load_wait = kwargs.get("load_wait", 5.0)
        self.setup_wait = kwargs.get("setup_wait", 0.5)

    def init_task(self, bridge):
        if self.save_name:
            load_save(bridge, self.save_name)
            time.sleep(self.load_wait)

        resume_game(bridge)
        if self.init_pos is not None:
            x, y, z = self.init_pos
            bridge.teleport_with_rotation(x, y, z, self.init_yaw or 0)
            time.sleep(self.setup_wait)

        if self.time_hms:
            bridge.set_time(self.time_hms[0], self.time_hms[1])

        bridge.heal()
        bridge.clear_events()

    def isfinished(self, events, state=None, **kwargs):
        raise NotImplementedError

    def auto_finish(self, events, state=None, **kwargs):
        done, info = self.isfinished(events, state=state, **kwargs)
        info = dict(info or {})
        if state and state.get("is_dead"):
            info["died"] = True
        return done, info

    @staticmethod
    def horizontal_distance(pos_a, pos_b):
        return math.sqrt((pos_a[0] - pos_b[0]) ** 2 + (pos_a[1] - pos_b[1]) ** 2)

    @staticmethod
    def distance_3d(pos_a, pos_b):
        return math.sqrt(
            (pos_a[0] - pos_b[0]) ** 2
            + (pos_a[1] - pos_b[1]) ** 2
            + (pos_a[2] - pos_b[2]) ** 2
        )
