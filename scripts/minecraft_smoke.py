import json
from pathlib import Path
import numpy as np
from PIL import Image
import minestudio
from minestudio.simulator import MinecraftSim
from minestudio.simulator.callbacks import CommandsCallback, RecordCallback
out=Path(__file__).resolve().parents[1] / 'results' / 'minecraft_smoke'; out.mkdir(parents=True,exist_ok=True)
commands=['/gamemode creative','/time set day','/weather clear','/tp @s 0 100 0 0 0','/fill -12 99 -12 12 99 12 minecraft:stone','/fill -12 100 -12 12 105 12 minecraft:air']
env=MinecraftSim(action_type='env',obs_size=(640,360),callbacks=[CommandsCallback(commands),RecordCallback(str(out),fps=20,frame_type='pov')])
records=[]
def capture(name,obs,info):
    im=obs['image']; assert im.shape==(360,640,3) and im.std()>2, (im.shape,im.std())
    Image.fromarray(im).save(out/f'{name}.png')
    loc={k:float(v) for k,v in info['location_stats'].items() if k in ('xpos','ypos','zpos','yaw','pitch')}
    records.append({'phase':name,'location':loc,'image_std':float(im.std())}); print(records[-1],flush=True)
try:
    obs,info=env.reset()
    for _ in range(20):
        obs,_,_,_,info=env.step(env.noop_action())
    capture('reset',obs,info)
    for _ in range(30):
        action=env.noop_action(); action['forward']=1
        obs,_,term,trunc,info=env.step(action); assert not(term or trunc)
    capture('forward',obs,info)
    for _ in range(10):
        action=env.noop_action(); action['camera']=np.array([0.,6.],dtype=np.float32)
        obs,_,term,trunc,info=env.step(action); assert not(term or trunc)
    capture('turn',obs,info)
    p0,p1,p2=[r['location'] for r in records]
    distance=((p1['xpos']-p0['xpos'])**2+(p1['zpos']-p0['zpos'])**2)**.5
    yaw_delta=(p2['yaw']-p1['yaw']+180)%360-180
    assert distance>1, distance
    assert abs(yaw_delta)>20, yaw_delta
    report={'status':'passed','minestudio':minestudio.__file__,'distance':distance,'yaw_delta':yaw_delta,'records':records}
    (out/'report.json').write_text(json.dumps(report,indent=2)); print('SMOKE_PASS',report,flush=True)
finally:
    env.close()
