from env.genshin.tasks.genshin_task import GenshinTask
from env.task_registry import TaskRegistry
import time

registry = TaskRegistry("genshin")

@registry.register_task("CollectGarbage")
class CollectGarbage(GenshinTask):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.object_id = kwargs['object_id']

    def init_task(self):
        super().init_task()

    def isfinished(self, message_list, **kwargs):
        return any(msg['eventName'] == 'PlayerObtainItemEvent' and msg['eventBody']['itemId']==self.object_id for msg in message_list), dict()
    
    def get_prompt(self):
        return self.prompt
