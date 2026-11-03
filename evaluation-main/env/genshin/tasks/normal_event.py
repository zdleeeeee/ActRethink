from env.genshin.tasks.genshin_task import GenshinTask
from env.task_registry import TaskRegistry
import time

registry = TaskRegistry("genshin")


@registry.register_task("NormalEvent")
class NormalEvent(GenshinTask):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.end_events = kwargs['end_events']
        self.triggered_end_events = set()  # 累积收集的已触发结束事件

    def init_task(self):
        super().init_task()
        self.triggered_end_events = set()

    def isfinished(self, message_list, **kwargs):
        print(" - end_events:", self.end_events)
    
        for msg in message_list:
            if 'eventName' in msg and msg['eventName'] in self.end_events:
                self.triggered_end_events.add(msg['eventName'])
        
        print(" - 已触发的结束事件:", list(self.triggered_end_events))
        for required_event in self.end_events:
            if required_event not in self.triggered_end_events:
                return False, dict()
        
        return True, dict()

    def get_prompt(self):
        return self.prompt
