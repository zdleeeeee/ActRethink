from env.genshin.tasks.genshin_task import GenshinTask
from env.task_registry import TaskRegistry
import time


registry = TaskRegistry("genshin")

@registry.register_task("OpenChest")
class OpenChest(GenshinTask):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def init_task(self):
        super().init_task()

    def isfinished(self, message_list, **kwargs):
        # print("in open_chest message_list", message_list)
        return any(msg['eventName'] == 'PlayerOpenChestEvent' for msg in message_list), dict()

    def get_prompt(self):
        return self.prompt
