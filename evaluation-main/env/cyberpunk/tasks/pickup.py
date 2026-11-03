import re

from env.task_registry import TaskRegistry
from env.cyberpunk.tasks.cyberpunk_task import CyberpunkTask

task_registry = TaskRegistry("cyberpunk")

@task_registry.register_task("PickupItem")
class PickupItem(CyberpunkTask):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.target_item_id = kwargs.get("target_item_id")
        self.target_item_prefix = kwargs.get("target_item_prefix")
        self.target_quantity = _optional_int(kwargs.get("target_quantity")) or 1
        self.quantity_mode = kwargs.get("quantity_mode", "event")
        self.collected_quantity = 0
        self.latest_item_event = None
        self.bridge = None
        self.start_quantity = 0
        self.current_quantity = 0

    def init_task(self, bridge):
        super().init_task(bridge)
        self.bridge = bridge
        self.collected_quantity = 0
        self.latest_item_event = None
        self.start_quantity = self._inventory_quantity() or 0
        self.current_quantity = self.start_quantity

    def isfinished(self, events, state=None, **kwargs):
        matched_event = False
        for event in events:
            if event.get("eventName") != "ItemAdded":
                continue

            body = event.get("eventBody", {})
            item_id = body.get("itemIdRaw") or body.get("itemId")
            quantity = _optional_int(body.get("quantity")) or 0
            self.latest_item_event = {
                "eventName": event.get("eventName"),
                "item_id": item_id,
                "item_name": body.get("itemName") or body.get("itemId"),
                "quantity": quantity,
            }

            if not self._matches_item(item_id):
                continue
            matched_event = True

            if self.quantity_mode == "inventory_delta":
                delta = self._inventory_delta()
                if delta is not None:
                    self.collected_quantity = max(self.collected_quantity, delta)
                elif self.target_quantity <= 1:
                    self.collected_quantity = 1
                else:
                    self.collected_quantity += max(quantity, 1)
            elif self.target_quantity <= 1:
                self.collected_quantity = 1
            else:
                self.collected_quantity += max(quantity, 1)

        return self.collected_quantity >= self.target_quantity, {
            "target_item_id": self.target_item_id,
            "target_item_prefix": self.target_item_prefix,
            "target_quantity": self.target_quantity,
            "quantity_mode": self.quantity_mode,
            "collected_quantity": self.collected_quantity,
            "start_quantity": self.start_quantity,
            "current_quantity": self.current_quantity,
            "matched_event": matched_event,
            "latest_item_event": self.latest_item_event,
        }

    def _inventory_delta(self):
        if not self.target_item_id:
            return None
        current_quantity = self._inventory_quantity()
        if current_quantity is None:
            return None
        self.current_quantity = current_quantity
        return max(current_quantity - self.start_quantity, 0)

    def _inventory_quantity(self):
        if not self.bridge or not self.target_item_id:
            return None
        return self.bridge.get_item_quantity(self.target_item_id)

    def _matches_item(self, item_id):
        if not item_id:
            return False
        if self.target_item_id and item_id == self.target_item_id:
            return True
        if self.target_item_prefix and item_id.startswith(self.target_item_prefix):
            return True
        return not self.target_item_id and not self.target_item_prefix


def _optional_int(value):
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    match = re.search(r"[-+]?\d+", str(value).strip())
    if not match:
        return None
    return int(match.group(0))
