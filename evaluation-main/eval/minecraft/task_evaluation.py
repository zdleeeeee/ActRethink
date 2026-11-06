"""Evaluation-only task state. Never add this telemetry to model messages."""
import math
import time


def plain(value):
    if isinstance(value,dict): return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)): return [plain(v) for v in value]
    if hasattr(value,'tolist'): return value.tolist()
    return value


def number(value):
    result=float(value)
    if not math.isfinite(result): raise ValueError('non-finite evaluation telemetry')
    return result


class TaskEvaluator:
    def __init__(self,rules):
        self.rules=rules
        self.success=rules['success']
        self.game_limit=number(rules['limits']['game_seconds'])
        self.wall_limit=number(rules['limits']['wall_seconds'])
        if min(self.game_limit,self.wall_limit)<=0: raise ValueError('task limits must be positive')
        if not math.isclose(self.game_limit*5,round(self.game_limit*5),abs_tol=1e-8):
            raise ValueError('game_seconds must be a multiple of 0.2 (four ticks)')
        if number(self.success['delta'])<=0: raise ValueError('success delta must be positive')
        self.initial_check={'passed':False,'errors':['not initialized']}
        self.ticks=0
        self.progress=0.
        self.started=None
        self.ended=None
        self.result={'status':'running','reason':None}

    def counter(self,info):
        group=self.success['stat'];key=self.success['key']
        if group not in info or not isinstance(info[group],dict):
            raise ValueError(f'missing evaluation stat group: {group}')
        return number(info[group].get(key,info[group].get('minecraft:'+key,0)))

    def snapshot(self,info):
        return plain({k:info[k] for k in ['location_stats','health','food_level','equipped_items',
                                          'inventory','voxels','kill_entity','custom'] if k in info})

    def begin(self,info,now=None):
        expected=self.rules.get('initial',{})
        errors=[]
        for key,value in expected.get('location',{}).items():
            try:
                actual=number(info['location_stats'][key])
                delta=(actual-value+180)%360-180 if key in ('yaw','pitch') else actual-value
                tolerance=expected.get('angle_tolerance',1.) if key in ('yaw','pitch') else expected.get('position_tolerance',.15)
                if abs(delta)>tolerance: errors.append(f'location.{key}: {actual} != {value}')
            except (KeyError,TypeError,ValueError): errors.append(f'missing/invalid location.{key}')
        try:
            health=number(info['health'])
            if health<=0 or ('health' in expected and abs(health-expected['health'])>.01):
                errors.append(f'health: {health}')
            self.baseline=self.counter(info)
        except (KeyError,TypeError,ValueError) as exc: errors.append(str(exc))
        for slot,item in expected.get('equipment',{}).items():
            equipped=info.get('equipped_items',{}).get(slot,{})
            if equipped.get('type','').removeprefix('minecraft:')!=item or number(equipped.get('damage',0))!=0:
                errors.append(f'equipment.{slot}: expected undamaged {item}')
        marker=expected.get('marker')
        if marker:
            blocks=info.get('voxels')
            if not isinstance(blocks,list) or len(blocks)!=1 or blocks[0].get('type','').removeprefix('minecraft:')!=marker['type']:
                errors.append('initial entity audit marker missing or failed')
        self.initial_check={'passed':not errors,'errors':errors,'snapshot':self.snapshot(info)}
        if errors:
            self.result={'status':'invalid_initial_state','reason':'initial_check_failed'}
            raise ValueError('initial conditions failed: '+'; '.join(errors))
        self.started=time.monotonic() if now is None else now
        return self.initial_check

    def state(self,now=None):
        now=self.ended if self.ended is not None else (time.monotonic() if now is None else now)
        return {**self.result,'task_id':self.rules['task_id'],'game_ticks':self.ticks,
                'game_seconds':self.ticks/20.,'wall_seconds':max(0.,now-self.started) if self.started is not None else 0.,
                'progress':self.progress,'required_progress':self.success['delta']}

    def check_wall(self,now=None):
        now=time.monotonic() if now is None else now
        if self.result['status']=='running' and now-self.started>=self.wall_limit:
            self.result={'status':'timeout','reason':'wall_timeout'}
        if self.result['status']!='running' and self.ended is None: self.ended=now
        return self.state(now)

    def update(self,info,executed_ticks,now=None,terminated=False,truncated=False):
        self.ticks+=executed_ticks
        self.progress=self.counter(info)-self.baseline
        if self.progress<0: raise ValueError('evaluation counter decreased during episode')
        health=number(info['health'])
        wall_state=self.check_wall(now)
        if wall_state['status']!='running': return wall_state
        if health<=0: self.result={'status':'failure','reason':'player_dead'}
        elif self.progress>=self.success['delta']: self.result={'status':'success','reason':'required_stat_delta'}
        elif terminated: self.result={'status':'failure','reason':'environment_terminated'}
        elif truncated: self.result={'status':'timeout','reason':'environment_truncated'}
        elif self.ticks/20.>=self.game_limit: self.result={'status':'timeout','reason':'game_timeout'}
        return self.check_wall(now)

    def finish(self,reason,status='timeout'):
        if self.result['status']=='running':
            self.result={'status':status,'reason':reason}
            self.ended=time.monotonic()
        return self.state()
