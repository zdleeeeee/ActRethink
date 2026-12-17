"""Small SI fixtures. No claim of exact equivalence to upstream MCU rubrics."""


def additional_fixture(name):
    from mcu_watcher.minestudio import Scenario, Goal
    if name == "craft_the_crafting_table":
        return Scenario(name, 0, "oak_log 1", (), (), (
            Goal("crafted", "Obtain a crafting table", ({"kind": "inventory", "item": "crafting_table", "minimum": 1},)),))
    if name == "combat_zombie":
        return Scenario(name, 0, "diamond_sword 1", (
            "/kill @e[type=minecraft:zombie]", "/summon minecraft:zombie 0.5 81 2.5"), (), (
            Goal("killed", "Kill a zombie (category-level)", ({"kind": "delta", "field": "kill_entity", "item": "zombie", "minimum": 1},)),))
    raise ValueError(f"unknown stock MineStudio scenario: {name}")
