"""Shared Minecraft test doubles and native evaluation fixtures; no test cases."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evaluation-main'))
from env.minecraft.minecraft_env import MinecraftEnvAdapter

RULES={'task_id':'zombie_test','success':{'stat':'kill_entity','key':'zombie','delta':1},
       'limits':{'game_seconds':1.,'wall_seconds':10.},
       'initial':{'location':{'xpos':.5,'ypos':100.,'zpos':.5,'yaw':0.,'pitch':0.},
                  'position_tolerance':.1,'angle_tolerance':1.,'health':20.,
                  'equipment':{'mainhand':'diamond_sword'}}}
INFO={'location_stats':dict(xpos=.5,ypos=100.,zpos=.5,yaw=0.,pitch=0.),
      'health':20.,'equipped_items':{'mainhand':{'type':'diamond_sword','damage':0}},
      'kill_entity':{'zombie':4},'custom':{}}

class FakeSim:
    def __init__(self):
        self.actions = []
        self.callbacks = []
    def noop_action(self):
        return dict.fromkeys(['forward','back','left','right','jump','sneak','sprint','attack','use','inventory','drop','pickItem', *[f'hotbar.{i}' for i in range(1,10)]], 0) | {'camera': np.zeros(2)}
    def reset(self):
        return {'image': np.zeros((4, 8, 3), dtype=np.uint8)}, {}
    def step(self, action):
        self.actions.append(action)
        return {'image': np.zeros((4,8,3), dtype=np.uint8)}, 1., False, False, {}
    def close(self):
        self.closed = True


ACTION = '<|action_start|>0 0 0' + '<|action_sep|>W'*6 + '<|action_end|>'
class Env:
    def __init__(self, events, done=False, fail=False):
        self.events=events; self.done=done; self.fail=fail; self.closed=False
        self.validator=MinecraftEnvAdapter(simulator=SimpleNamespace(noop_action=lambda:{}), action_mapping="legacy")
    def reset(self, task):
        self.events.append('env.reset'); return np.full((8,8,3),[255,0,0],np.uint8),{}
    def validate_actions(self, actions): self.validator.validate_actions(actions)
    def step(self, action, thought=None):
        self.events.append('step')
        if self.fail: raise RuntimeError('step failed')
        return np.zeros((8,8,3),np.uint8),0.,self.done,False,{'adapter':{'executed_ticks':4}}
    def close(self): self.closed=True
class Client:
    def __init__(self, events, replies): self.events=events; self.replies=iter(replies); self.messages=[]
    def reset(self): self.events.append('client.reset')
    def complete(self, messages):
        self.events.append('complete'); self.messages.append(messages)
        value=next(self.replies)
        if isinstance(value,BaseException): raise value
        return value

class ScoredEnv(Env):
    def __init__(self,events,success=True,invalid=False):
        super().__init__(events);self.success=success;self.invalid=invalid
    def reset(self,task):
        image,_=super().reset(task);info=copy.deepcopy(INFO)
        if self.invalid:info['health']=0
        return image,info
    def step(self,action,thought=None):
        image,reward,term,trunc,meta=super().step(action,thought)
        info=copy.deepcopy(INFO);info.update(meta)
        if self.success:info['kill_entity']['zombie']+=1
        return image,reward,term,trunc,info
