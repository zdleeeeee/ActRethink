from env.genshin.tasks.genshin_task import GenshinTask
from env.task_registry import TaskRegistry
import time
import sys

registry = TaskRegistry("genshin")

@registry.register_task("BCQuest")
class BCQuest(GenshinTask):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.uid = 10007
        self.token = "wPtlVMYedZDAvUKKAOYj5m3mlGZOVqrK"
        self.step = 0

    def init_task(self):

        super().init_task()
        self.step = 0

    def isfinished(self, message_list, **kwargs):
        # print("in open_chest message_list", message_list)
        from env import input_wrapper as pydirectinput
        self.step += 1 
        if self.step >= 50:
            self.step = 0
            pydirectinput.press("v")
        return False, dict()

    def get_prompt(self):
        return self.prompt
