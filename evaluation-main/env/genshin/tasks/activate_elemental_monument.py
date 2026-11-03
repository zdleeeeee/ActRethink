from env.genshin.tasks.genshin_task import GenshinTask
from env.task_registry import TaskRegistry
import time

registry = TaskRegistry("genshin")

@registry.register_task("ActivateElementalMonument")
class ActivateElementalMonument(GenshinTask):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.gadget_num = kwargs.get("gadget_num", 0)
        self.activated_monument = 0


    def init_task(self):
        super().init_task()

    def isfinished(self, message_list, **kwargs):
        for msg in message_list:
            if msg['eventName'] == 'GadgetStateNotifyEvent':
                self.activated_monument += 1
        
        return self.activated_monument >= self.gadget_num, dict()

    def get_prompt(self):
        return self.prompt
