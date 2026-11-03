from env.genshin.tasks.genshin_task import GenshinTask
from env.task_registry import TaskRegistry
import time
import sys

registry = TaskRegistry("genshin")

@registry.register_task("NavigationQuest")
class NavigationQuest(GenshinTask):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.uid = 10007
        self.token = "wPtlVMYedZDAvUKKAOYj5m3mlGZOVqrK"
        self.task_id = kwargs["task_id"]
        self.latest_task = -1
        self.thought_times = 0

    def init_task(self):

        if self.task_name == "NavigationQuest/task6" or self.task_name == "NavigationQuest/task7":
            self.send_request("/prop ns on @10007")

        if self.task_name == "NavigationQuest/task14":
            self.send_request("/challengeExTime 1000 @10007")
            self.send_request("/prop god on @10007")

    def isfinished(self, message_list, **kwargs):
        done = False
        for msg in message_list:
            if msg['eventName'] == 'PlayerCompleteQuestEvent':
                self.latest_task = msg["eventBody"]["subQuestId"]
                done = (msg["eventBody"]["subQuestId"] == self.task_id) or done

        thought = kwargs.get("thought", "")
        if thought:
            self.thought_times += 1

        return done, {"latest_task": self.latest_task, "thought_times": self.thought_times}


    def get_prompt(self):
        return self.prompt

# def init_task(target_tid, cur_tid = 35301):
#     command_list = []
#     after_cur_task = False

#     for tid, task_name in TASK_LIST.items():
#         tid = int(tid)
#         # print(f"任务ID: {tid}, 任务名称: {task_name}")

#         if after_cur_task:
#             command_list.append(f'/quest add {tid}')  
#             if tid == target_tid:
#                 break
#             else:
#                 command_list.append(f'/quest finish {tid}')  

#         if cur_tid == 0:
#             after_cur_task = True

#         if cur_tid == tid:
#             command_list.append(f'/quest finish {cur_tid}')
#             after_cur_task = True
        
#     return command_list 
