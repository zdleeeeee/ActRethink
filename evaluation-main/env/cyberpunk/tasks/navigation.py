import math

from env.task_registry import TaskRegistry
from env.cyberpunk.tasks.cyberpunk_task import CyberpunkTask

task_registry = TaskRegistry("cyberpunk")

@task_registry.register_task("NavigateTo")
class NavigateTo(CyberpunkTask):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.target_pos = kwargs.get("target_pos")
        self.target_relative_forward = kwargs.get("target_relative_forward")
        self.threshold = kwargs.get("threshold", 4.0)
        self.use_3d_distance = kwargs.get("use_3d_distance", False)
        self.start_pos = None
        self.forward_at_start = None

    def init_task(self, bridge):
        super().init_task(bridge)
        if self.target_relative_forward is not None:
            state = bridge.read_state()
            if not state:
                raise RuntimeError("Cannot build dynamic NavigateTo target without state.json")
            fwd_x = state.get("fwd_x", 0.0)
            fwd_y = state.get("fwd_y", 0.0)
            forward_norm = math.sqrt(fwd_x ** 2 + fwd_y ** 2)
            if forward_norm <= 1e-6:
                raise RuntimeError("Cannot build dynamic NavigateTo target from zero forward vector")
            distance = float(self.target_relative_forward)
            self.start_pos = (state["x"], state["y"], state["z"])
            self.forward_at_start = (fwd_x / forward_norm, fwd_y / forward_norm, state.get("fwd_z", 0.0))
            self.target_pos = [
                state["x"] + (fwd_x / forward_norm) * distance,
                state["y"] + (fwd_y / forward_norm) * distance,
                state["z"],
            ]

    def isfinished(self, events, state=None, **kwargs):
        if not state:
            return False, {"reason": "missing_state"}
        if self.target_pos is None:
            return False, {"reason": "missing_target_pos"}

        current_pos = (state["x"], state["y"], state["z"])
        if self.use_3d_distance:
            distance = self.distance_3d(current_pos, self.target_pos)
        else:
            distance = self.horizontal_distance(current_pos, self.target_pos)

        return distance <= self.threshold, {
            "distance": distance,
            "threshold": self.threshold,
            "current_pos": current_pos,
            "start_pos": self.start_pos,
            "target_pos": self.target_pos,
            "forward_at_start": self.forward_at_start,
        }
