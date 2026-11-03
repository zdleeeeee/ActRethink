from env.task_registry import TaskRegistry

task_registry = TaskRegistry("genshin")
task_registry.load_configs()
'''
task configuration
'''
evaluation_task_set_collect = {
    "tasks": [f"CollectGarbage/task{i}" for i in range(1, 55)],
    "game_save": "test0423_lv20"
}

evaluation_task_set_chest = {
    "tasks": [f"OpenChest/task{i}" for i in range(1,8)] + \
        [f"OpenChest/task{i}" for i in range(10001,10007)] + \
        [f"OpenChest/task{i}" for i in range(20001,20011)],
    "game_save": "test0423_lv20"
}

evaluation_task_set_chest_hard = {
    "tasks": [f"OpenChest/task{i}" for i in range(10007,10011)],
    "game_save": "test0423_lv40"
}

evaluation_task_set_chest_ood = {
    "tasks": [f"OpenChest/task{i}" for i in range(10011,10014)],
    "game_save": "test0423_lv40"
}

evaluation_task_set_npc = {
    "tasks": [f"NPCInteraction/task{i}" for i in range(1, 22)],
    "game_save": "test0423_lv20"
}

evaluation_task_set_activate_EM = {
    "tasks": [f"ActivateElementalMonument/task{i}" for i in range(1, 6)],
    "game_save": "test0423_lv20"
}

evaluation_task_set_challenge = {
    "tasks": [f"TimedChallenge/task{i}" for i in range(1, 8)],
    "game_save": "test0423_lv20"
}

evaluation_task_set_lv20 = {
    "tasks": [f"OpenChest/task{i}" for i in range(1,8)] + \
        [f"OpenChest/task{i}" for i in range(10001,10007)] + \
        [f"OpenChest/task{i}" for i in range(10014,10018)] + \
        [f"OpenChest/task{i}" for i in range(20001,20011)] + \
        [f"ActivateElementalMonument/task{i}" for i in range(1, 6)] + \
        [f"CollectGarbage/task{i}" for i in range(1, 55)] + \
        [f"NPCInteraction/task{i}" for i in range(1, 22)] + \
        [f"TimedChallenge/task{i}" for i in range(1, 8)],
    "game_save": "test0423_lv20"
}

evaluation_task_set_lv40 = {
    "tasks": [f"OpenChest/task{i}" for i in range(10007,10011)] + \
        [f"OpenChest/task{i}" for i in range(10011,10014)] + \
        [f"OpenChest/task{i}" for i in range(10018,10022)],
    "game_save": "test0423_lv40"
}

# Tasks whose five recorded results are neither all 1 nor all 0.
# Preserve the order and game saves of [lv20, lv40]: 54 + 7 tasks.
evaluation_task_set_filtered = [
    {
        "tasks": [
            "OpenChest/task1",
            "OpenChest/task4",
            "OpenChest/task5",
            "OpenChest/task10001",
            "OpenChest/task10005",
            "OpenChest/task10015",
            "OpenChest/task10017",
            "OpenChest/task20001",
            "OpenChest/task20002",
            "OpenChest/task20005",
            "OpenChest/task20006",
            "OpenChest/task20007",
            "OpenChest/task20010",
            "ActivateElementalMonument/task2",
            "CollectGarbage/task3",
            "CollectGarbage/task7",
            "CollectGarbage/task8",
            "CollectGarbage/task11",
            "CollectGarbage/task17",
            "CollectGarbage/task21",
            "CollectGarbage/task23",
            "CollectGarbage/task25",
            "CollectGarbage/task26",
            "CollectGarbage/task29",
            "CollectGarbage/task30",
            "CollectGarbage/task32",
            "CollectGarbage/task33",
            "CollectGarbage/task34",
            "CollectGarbage/task35",
            "CollectGarbage/task39",
            "CollectGarbage/task40",
            "CollectGarbage/task41",
            "CollectGarbage/task44",
            "CollectGarbage/task46",
            "CollectGarbage/task47",
            "CollectGarbage/task50",
            "CollectGarbage/task51",
            "CollectGarbage/task53",
            "CollectGarbage/task54",
            "NPCInteraction/task2",
            "NPCInteraction/task3",
            "NPCInteraction/task7",
            "NPCInteraction/task9",
            "NPCInteraction/task10",
            "NPCInteraction/task12",
            "NPCInteraction/task16",
            "NPCInteraction/task17",
            "NPCInteraction/task19",
            "TimedChallenge/task1",
            "TimedChallenge/task2",
            "TimedChallenge/task3",
            "TimedChallenge/task4",
            "TimedChallenge/task5",
            "TimedChallenge/task6",
        ],
        "game_save": "test0423_lv20",
    },
    {
        "tasks": [
            "OpenChest/task10007",
            "OpenChest/task10008",
            "OpenChest/task10009",
            "OpenChest/task10011",
            "OpenChest/task10013",
            "OpenChest/task10020",
            "OpenChest/task10021",
        ],
        "game_save": "test0423_lv40",
    },
]

evaluation_task_set_combat_new = [
    {
        "tasks": [f"OpenChest/task{i}" for i in range(10014,10018)],
        "game_save": f"test0423_lv20",
    },
    {
        "tasks": [f"OpenChest/task{i}" for i in range(10018,10022)],
        "game_save": f"test0423_lv40",
    }
]

evaluation_task_set_navigation = [{
    "tasks": [f"NavigationQuest/task{i}"],
    "game_save": f"test0603_task{i}",
    "account": "test0603",
    "password": "test0603",
} for i in range(1, 15)]


boss_combat_task = [
    {
        "tasks": [
            "KillMonster/task1", 
            "KillMonster/task2", 
            "KillMonster/task3", 
            "KillMonster/task4"
        ],
        "game_save": "test0423_lv40_strong"
    }
]


bc_tasks = [
    {
        "tasks": ["BCQuest/task1"],
        "game_save": "test0603_task2", # "30700": 骑士的现场教习 - 在庙宇门口跟凯亚见面
        "account": "test0603",
        "password": "test0603",
    },
    {
        "tasks": ["BCQuest/task2"],
        "game_save": "test0603_task4", # "35603": "自由之都 - 前往安柏指示的地点"
        "account": "test0603",
        "password": "test0603",
    },
    {
        "tasks": ["BCQuest/task3"],
        "game_save": "test0603_task1", # "30600": "昔日的风 - 在庙宇门口跟安柏见面"
        "account": "test0603",
        "password": "test0603",
    },
    {
        "tasks": ["BCQuest/task4"],
        "game_save": "test0603_task1", # "30600": "昔日的风 - 在庙宇门口跟安柏见面"
        "account": "test0603",
        "password": "test0603",
    },
    {
        "tasks": ["BCQuest/task5"],
        "game_save": "test0603_task1", # "30600": "昔日的风 - 在庙宇门口跟安柏见面"
        "account": "test0603",
        "password": "test0603",
    },
    {
        "tasks": ["BCQuest/task6"],
        "game_save": "test0603_task10", # "36005": "与轻风同行 - 继续前往蒙德城"
        "account": "test0603",
        "password": "test0603",
    },    
    {
        "tasks": ["BCQuest/task7"],
        "game_save": "test0603_task10", # "36005": "与轻风同行 - 继续前往蒙德城"
        "account": "test0603",
        "password": "test0603",
    },
    {
        "tasks": ["BCQuest/task8"],
        "game_save": "test0603_task2", # "30700": "骑士的现场教习 - 在庙宇门口跟凯亚见面",
        "account": "test0603",
        "password": "test0603",
    },
    {
        "tasks": ["BCQuest/task9"],
        "game_save": "test0603_task3", # "30800": "书页里的电火花 - 在庙宇门口跟丽莎见面"
        "account": "test0603",
        "password": "test0603",
    },
    {
        "tasks": ["BCQuest/task10"],
        "game_save": "test0603_task10", # "36005": "与轻风同行 - 继续前往蒙德城"
        "account": "test0603",
        "password": "test0603",
    },
    {
        "tasks": ["BCQuest/task11"],
        "game_save": "test0603_task3", # "30800": "书页里的电火花 - 在庙宇门口跟丽莎见面"
        "account": "test0603",
        "password": "test0603",
    },
    {
        "tasks": [f"BCQuest/task{i}" for i in [12,13,14]],
        "game_save": "test0603_finish1h",
        "account": "test0603",
        "password": "test0603",
    },
    {
        "tasks": ["BCQuest/task15"],
        "game_save": "test0603_task9", # 36003 # 与轻风同行 - 清理附近的丘丘人营地
        "account": "test0603",
        "password": "test0603",
    },
    {
        "tasks": ["BCQuest/task16"],
        "game_save": "test0603_task10", # "36005": "与轻风同行 - 继续前往蒙德城"
        "account": "test0603",
        "password": "test0603",
    },
]

evaluation_task_set_navigation_new_split = [
    # {
    #     "tasks": [f"NavigationQuest/task101"],
    #     "game_save": f"test0603_task5",
    #     "account": "test0603",
    #     "password": "test0603",
    # },
    # {
    #     "tasks": [f"NavigationQuest/task102"],
    #     "game_save": f"test0603_task4",
    #     "account": "test0603",
    #     "password": "test0603",
    # },
    {
        "tasks": [f"NavigationQuest/task103"],
        "game_save": f"test0603_task1",
        "account": "test0603",
        "password": "test0603",
    },
    # {
    #     "tasks": [f"NavigationQuest/task104"],
    #     "game_save": f"test0603_task2",
    #     "account": "test0603",
    #     "password": "test0603",
    # },
    # {
    #     "tasks": [f"NavigationQuest/task105"],
    #     "game_save": f"test0603_task3",
    #     "account": "test0603",
    #     "password": "test0603",
    # },
]

evaluation_task_set_simplify_prompt = [
    {
        "tasks": [f"CollectGarbage/task{i}" for i in range(10001,10005)] + [f"OpenChest/task{i}" for i in range(30000,30001)],
        "game_save": f"test0423_lv20",
    }
]


TASK_SET_MAP = {
    "lv20": evaluation_task_set_lv20,
    "lv40": evaluation_task_set_lv40,
    "filtered": evaluation_task_set_filtered,
    "combat_new": evaluation_task_set_combat_new,
    "navigation_new_split": evaluation_task_set_navigation_new_split,
    "simplify_prompt": evaluation_task_set_simplify_prompt,
}
