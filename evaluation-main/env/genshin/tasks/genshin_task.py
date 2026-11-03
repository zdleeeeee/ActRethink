import requests
import yaml
import json
import time
import sys
from pathlib import Path

CONFIG_PATH = Path(__file__).with_name("config.yaml")

class GenshinTask():
    def __init__(self, **kwargs):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
            print("config", config)
        self.task_name = kwargs.get("task_name", None)

        self.uid = config["uid"]
        self.token = config["token"]

        self.init_pos = kwargs.get("init_pos", None)
        self.rot = kwargs.get("rot", None)
        self.prompt = kwargs.get("prompt", None)
        self.max_step = kwargs.get("max_step", 200)

        self.finish_rest_task = kwargs.get("finish_rest_task", False)
        self.cur_tid = kwargs.get("cur_tid", None)
        self.target_tid = kwargs.get("target_tid", None)

        self.ood = kwargs.get("ood", 0)
        self.target_pos = kwargs.get("target_pos", None)

    def send_request(self, data=None, action="command", server=""):
        # 构建请求对象
        json_request = {
            "token": self.token,
            "action": action,
            "server": server,
            "data": data
        }
        
        # 发送POST请求
        try:
            response = requests.post(
                "http://127.0.0.1:443/opencommand/api",
                json=json_request,
                verify=False
            )
            # print(json_request)
            # print(response.json())
            return response.json()
        except Exception as e:
            print(f"请求发生错误: {str(e)}")
            return {
                'error': e
            }

    def send_command_list(self, command_list):
        for command in command_list:
            result = self.send_request(
                action="command",
                data=command
            )
            if result:
                print("响应结果：")
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                print("请求失败，未收到响应。")
    
    def isfinished(self):
        raise NotImplementedError
    
    def init_task(self):
        from env import input_wrapper as pydirectinput
        print(self.set_time(self.uid, 800))
        pydirectinput.moveTo(960, 540) # 具体位置根据实际情况调整，只需确保鼠标不在屏幕角落即可
        print(f"[TP] Teleport to {self.init_pos} (rot {self.rot}) as player {self.uid}")
        print(self.tp2_force(self.init_pos, self.rot, self.uid))
        print(self.heal2(self.uid))
        pydirectinput.press("1")
        time.sleep(3)
    
    def init_account(self, uid):
        self.send_request(f'/give 101 x10000 @{uid}')
        self.send_request(f'/team remove 2-4')
        self.send_request(f'/give 1021 lv5 c0 sl1 @{uid}')
        self.send_request(f'/give 1015 lv5 c0 sl1 @{uid}')
        self.send_request(f'/give 1006 lv5 c0 sl1 @{uid}')
        self.send_request(f'/team add 10000021 @{uid}')
        self.send_request(f'/team add 10000015 @{uid}')
        self.send_request(f'/team add 10000006 @{uid}')
        self.send_request(f'/h2 @{uid}')
        self.send_request(f'/prop fly on @{uid}')

    def tp2(self, pos, rot, uid, scene=3):
        '''
        pos: x y z
        rot: y
        scene: 3 for 提瓦特 
        '''
        x,y,z = pos
        result = self.send_request(
            data = f"/tp2 {x} {y} {z} {rot} {scene} @{uid}"
        )
        return result
    
    def tp2_force(self, pos, rot, uid, scene=3):
        '''
        pos: x y z
        rot: y
        scene: 3 for 提瓦特 
        '''
        result = self.send_request(
            data = f"/tp2 0 0 0 0 1060 @{uid}"
        )
        time.sleep(7)
        x,y,z = pos

        # 临时修改：让传送高度更高一些
        y += 5

        result = self.send_request(
            data = f"/tp2 {x} {y} {z} {rot} {scene} @{uid}"
        )
        time.sleep(10)

        return result

    def set_time(self, uid, time = 800):
        result = self.send_request(
            data = f"/ct {time} @{uid}"
        )
        return result


    def heal(self, uid):
        result = self.send_request(
            data = f"/h @{uid}"
        )
        return result
    
    def heal2(self, uid):
        result = self.send_request(
            data = f"/h2 @{uid}"
        )
        return result

    def auto_finish(self, message_list=[], **kwargs):
        finish, info = self.isfinished(message_list, **kwargs)

        # for message in message_list:
        #     if message['eventName'] == 'AvatarDieNotifyEvent':
        #         print("reach here")
        #         info["died"] = True
        #         return False, info
        
        if self.task_name == "NavigationQuest/task4" or self.task_name == "NavigationQuest/task10":
            return finish or self.finish_at_target_pos(25), info
        else:
            return finish and self.finish_at_target_pos(), info

    def finish_at_target_pos(self, threshold=625):
        if self.target_pos is None:
            print("No specified target pos")
            return True
        pos = self.send_request(
            data = f"/pos @{self.uid}"
        )
        if pos:
            pos = [float(p) for p in pos['data'].split('\n')[0].split(':')[1].split(',')]
        else:
            print("pos is None")
            return True
        print("pos", pos)
        return (pos[0]-self.target_pos[0])**2 + (pos[2]-self.target_pos[2])**2 < threshold
