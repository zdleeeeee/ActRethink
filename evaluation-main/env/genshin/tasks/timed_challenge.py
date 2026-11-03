from env.genshin.tasks.genshin_task import GenshinTask
from env.task_registry import TaskRegistry
import time

registry = TaskRegistry("genshin")

@registry.register_task("TimedChallenge")
class TimedChallenge(GenshinTask):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def init_task(self):
        super().init_task()


    def isfinished(self, message_list, **kwargs):
        for msg in message_list:
            if msg['eventName'] == 'DungeonChallengeFinishNotifyEvent':
                if msg['eventBody']['isSuccess']:
                    return True, dict()
        
        return False, dict()

    def get_prompt(self):
        return self.prompt
