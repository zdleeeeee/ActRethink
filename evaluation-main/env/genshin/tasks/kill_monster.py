from env.genshin.tasks.genshin_task import GenshinTask
from env.task_registry import TaskRegistry
import time

registry = TaskRegistry("genshin")


@registry.register_task("KillMonster")
class KillMonster(GenshinTask):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.monster_ids = kwargs['monster_ids']
        self.killed_monster_ids = []  # 累积收集的死亡怪物ID

    def init_task(self):
        super().init_task()
        self.killed_monster_ids = []

    def isfinished(self, message_list, **kwargs):
        print(" - killed_monster_ids:", self.killed_monster_ids)
        death_events = [msg for msg in message_list if msg['eventName'] == 'EntityDeathEvent']
        
        for event in death_events:
            if 'eventBody' in event and 'monsterId' in event['eventBody']:
                monster_id = str(event['eventBody']['monsterId'])
                self.killed_monster_ids.append(monster_id)
        
        from collections import Counter
        target_counter = Counter(str(id).strip() for id in self.monster_ids)
        killed_counter = Counter(self.killed_monster_ids)
        
        print(" - 目标怪物计数:", dict(target_counter))
        print(" - 已击杀怪物计数:", dict(killed_counter))
        
        for monster_id, required_count in target_counter.items():
            killed_count = killed_counter.get(monster_id, 0)
            print(f" - 怪物ID {monster_id}: 需要击杀 {required_count} 个，已击杀 {killed_count} 个")
            if killed_count < required_count:
                return False, dict()
        
        return True, dict()

    def get_prompt(self):
        return self.prompt
