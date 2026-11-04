"""Verify parsed stage3-format actions against the real simulator."""
import sys
import json
from pathlib import Path
import numpy as np
from PIL import Image
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'evaluation-main'))
from env.minecraft.minecraft_env import MinecraftEnvAdapter
from eval.utils import parse_output
from minestudio.simulator.callbacks import RecordCallback
import minestudio
out = root / 'results/minecraft_adapter_smoke'
out.mkdir(parents=True, exist_ok=True)
(out/'report.json').unlink(missing_ok=True)
config = {'text':'Move forward and turn right.', 'custom_init_commands':[
    '/gamemode creative', '/time set day', '/weather clear',
    '/tp @s 0 100 0 0 0', '/fill -20 99 -20 20 99 20 minecraft:stone',
    '/fill -20 100 -20 20 105 20 minecraft:air', '/tp @s 0 100 0 0 0']}
env = MinecraftEnvAdapter(callbacks=[RecordCallback(str(out),fps=20,frame_type='pov')])
records = []
def capture(phase, image, info):
    assert image.shape == (360,640,3) and image.std() > 2
    Image.fromarray(image).save(out / f'{phase}.png')
    loc = {k:float(v) for k,v in info['location_stats'].items()
           if k in ('xpos','ypos','zpos','yaw','pitch')}
    records.append({'phase':phase, 'location':loc})
def parsed(mouse, keys):
    return parse_output('<|action_start|>' + mouse + ''.join('<|action_sep|>' + keys for _ in range(6)) + '<|action_end|>')[1]
try:
    image, info = env.reset(config); capture('reset',image,info)
    assert abs(info['location_stats']['ypos']-100) < .1, info['location_stats']
    for _ in range(8):
        image, _, term, trunc, info = env.step(parsed('0 0 0','W'))
        assert not (term or trunc)
    capture('forward',image,info)
    for _ in range(5):
        image, _, term, trunc, info = env.step(parsed('120 0 0',''))
        assert not (term or trunc)
    capture('turn',image,info)
    p0,p1,p2 = [r['location'] for r in records]
    distance = np.hypot(p1['xpos']-p0['xpos'],p1['zpos']-p0['zpos'])
    yaw = (p2['yaw']-p1['yaw']+180)%360-180
    assert distance > 1, distance
    assert abs(yaw-90) < 2, yaw
    image, info = env.reset(config); capture('reset_again',image,info)
    assert abs(info['location_stats']['ypos']-100) < .1, info['location_stats']
    assert env.hotbar_slot == 1
    report = {'status':'passed','minestudio':minestudio.__file__,
              'distance':float(distance),'yaw_delta':yaw,'records':records,
              'scope':'parsed model output -> adapter -> simulator; no model inference'}
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print('ADAPTER_SMOKE_PASS',report,flush=True)
finally:
    env.close()
