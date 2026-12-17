"""Backend evidence without success or reward semantics. Missing is not zero."""
from dataclasses import asdict, dataclass
from math import isfinite


@dataclass(frozen=True)
class FactFrame:
    episode: str
    tick: int
    wall_seconds: float
    values: dict
    source: str = "minestudio-1.16.5"
    execution: dict | None = None

    def to_dict(self):
        return asdict(self)


def number(value):
    return type(value) in (int, float) and isfinite(value)


def game_id(value):
    return str(value).removeprefix("minecraft:")


def extract(info, *, episode, tick, wall_seconds, execution=None):
    values = {}
    inventory = info.get("inventory")
    if isinstance(inventory, dict):
        totals = {}
        valid = True
        for stack in inventory.values():
            if not isinstance(stack, dict) or "type" not in stack or not number(stack.get("quantity")):
                valid = False
                break
            item = game_id(stack["type"])
            totals[item] = totals.get(item, 0) + stack["quantity"]
        if valid:
            values["inventory"] = totals
    for field in ("use_item", "mine_block", "pickup", "craft_item", "kill_entity"):
        stats = info.get(field)
        if isinstance(stats, dict) and all(number(v) for v in stats.values()):
            values[field] = {game_id(k): v for k, v in stats.items()}
    equipment = info.get("equipped_items")
    if isinstance(equipment, dict):
        values["equipment"] = {slot: game_id(stack["type"]) for slot, stack in equipment.items()
                               if isinstance(stack, dict) and "type" in stack}
    health = info.get("health")
    if isinstance(health, dict):
        health = health.get("life", health.get("health"))
    if number(health):
        values["health"] = health
    # A dedicated counter is required; do not infer deaths from a missed frame.
    if number(info.get("deaths")):
        values["deaths"] = info["deaths"]
    pose = info.get("player_pos")
    if isinstance(pose, dict) and all(number(pose.get(k)) for k in ("x", "y", "z")):
        values["position"] = [pose[k] for k in ("x", "y", "z")]
        if "voxels" in info:
            from .minestudio import observe_voxels
            blocks = observe_voxels(info, values["position"])
            # Only explicitly observed cells. Sparse absence is never air.
            values["blocks"] = {",".join(map(str, pos)): name for pos, name in blocks.items()}
    return FactFrame(episode, tick, wall_seconds, values, execution=execution)
