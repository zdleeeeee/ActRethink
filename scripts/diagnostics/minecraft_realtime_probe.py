"""Real Minecraft + delayed synthetic replies; never a model capability result."""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / 'evaluation-main'))
from env.minecraft.minecraft_env import MinecraftEnvAdapter
from eval.minecraft.recording import VerifiedRecordCallback
from eval.minecraft.run_eval import run_episode


class DelayedClient:
    def __init__(self, delay):
        self.delay = delay

    def reset(self):
        pass

    def complete(self, messages):
        time.sleep(self.delay)
        return '<|action_start|>0 0 0' + '<|action_sep|>' * 6 + '<|action_end|>'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    task = {'text': 'Remain on the platform.', 'custom_init_commands': [
        '/gamemode creative', '/time set day', '/weather clear',
        '/tp @s 0 100 0 0 0', '/fill -10 99 -10 10 99 10 minecraft:stone',
        '/tp @s 0 100 0 0 0']}
    recorder = VerifiedRecordCallback(str(out / 'video'), fps=20, frame_type='pov')
    env = MinecraftEnvAdapter(callbacks=[recorder])
    config = SimpleNamespace(time_mode='realtime', evaluation_mode='mcu',
                             max_steps=0, reasoning=True, game_timeout=5.,
                             wall_timeout=15., instruction=None, action_mapping='v2')
    (out / 'probe_config.json').write_text(json.dumps({
        'scope': 'real engine; synthetic delayed replies; no model/API or task score',
        'synthetic_latency_seconds': .35, 'game_timeout': 5., 'task': task}, indent=2))
    report = run_episode(env, DelayedClient(.35), config, out,
                         '<thinking_mode>\n<instruction>', task, recorder=recorder)
    print(json.dumps({'scope': 'synthetic client, real Minecraft',
                      'report': str(out / 'report.json'),
                      'realtime': report['realtime'], 'video': report.get('video')}, indent=2))
