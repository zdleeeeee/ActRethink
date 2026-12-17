"""Versioned simplified evaluations; original Watcher scenarios stay unchanged."""
from mcu_watcher.task_evaluation import TaskEvaluationSpec


def inv(item, count):
    return {"kind": "inventory", "item": item, "minimum": count}


def delta(field, item, count):
    return {"kind": "delta", "field": field, "item": item, "minimum": count}


def block(pos, item):
    return {"kind": "block", "pos": list(pos), "item": item}


def progress(predicate):
    return {"predicate": predicate, "mode": "ever"}


def builtin(name):
    """Numbers/locations below are the existing stock fixtures' task requirements."""
    if name == "throw_a_snowball":
        goal = delta("use_item", "snowball", 1)
        steps = {"material_ready": progress(inv("snowball", 1)), "throw": progress(goal)}
    elif name == "lay_carpet":
        goal = block((0, 81, 2), "white_carpet")
        steps = {"material_ready": progress(inv("white_carpet", 1)), "cover": progress(goal)}
    elif name == "make_fire_with_flint_and_steel":
        goal = block((0, 81, 2), "fire")
        steps = {"material_ready": progress(inv("flint_and_steel", 1)), "fire": progress(goal)}
    elif name in ("collect_dirt", "mine_iron_ore"):
        item = "dirt" if name == "collect_dirt" else "iron_ore"
        goal = delta("inventory", item, 1)
        steps = {"obtained": progress(goal)}
    elif name == "plant_wheats":
        goal = block((0, 81, 2), "wheat")
        steps = {"material_ready": progress(inv("wheat_seeds", 1)), "plant": progress(goal)}
    elif name == "craft_the_crafting_table":
        goal = delta("inventory", "crafting_table", 1)
        material = {"any": [inv("oak_log", 1), inv("oak_planks", 4)]}
        steps = {"material_ready": progress(material), "crafted": progress(goal)}
    elif name == "combat_zombie":
        # Explicitly category-level, not proof of killing a particular UUID.
        goal = delta("kill_entity", "zombie", 1)
        steps = {"found": progress({"kind": "compare", "field": "target_visible", "op": "eq", "value": True}),
                 "effective_attack": progress({"kind": "compare", "field": "target_damaged", "op": "eq", "value": True}),
                 "killed": progress(goal)}
    else:
        raise ValueError(f"unknown simplified evaluation: {name}")
    return TaskEvaluationSpec(f"{name}-simple-v1", goal, steps,
                              {"remaining_health": {"field": "health"},
                               "deaths": {"field": "deaths", "delta": True}})


def load_spec(value):
    if set(value) == {"builtin"}:
        return builtin(value["builtin"])
    return TaskEvaluationSpec(**value).validate()
