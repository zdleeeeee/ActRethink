"""Shared frozen inputs and direct episode outputs, without nested suites."""
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def prepare(config, public):
    directory = public / 'config'
    if directory.exists():
        return directory
    directory.mkdir(parents=True)
    (directory / 'tasks').mkdir()
    (directory / 'selection').mkdir()
    (directory / 'prompts').mkdir()
    profile = json.loads((ROOT / config['profile']).read_text())
    for task in config['tasks']:
        shutil.copy2(ROOT / profile['task_directory'] / (task+'.yaml'), directory / 'tasks' / (task+'.yaml'))
        (directory/'selection'/ (task+'.json')).write_text(json.dumps({'tasks':[{'task':task}]}))
    profile.update(task_directory=str(directory/'tasks'), flat_episode=True, repeats=1)
    for mode, coord_source in config['conditions'].items():
        coord_path = ROOT / coord_source
        coord = json.loads(coord_path.read_text())
        shutil.copy2(coord_path.parent/coord['prompt_file'],directory/f'prompts/guidance.{mode}.txt')
        coord['prompt_file']=f'prompts/guidance.{mode}.txt'
        coord_name=f'coordination.{mode}.json'
        (directory/coord_name).write_text(json.dumps(coord,indent=2))
        mode_profile=dict(profile,coordination_config=str(directory/coord_name))
        profile_name='experiment.json' if len(config['conditions'])==1 else f'experiment.{mode}.json'
        (directory/profile_name).write_text(json.dumps(mode_profile,indent=2))
    for source, target in [('Minecraft.txt','minecraft.txt'),('Minecraft_coordination.txt','coordination.txt')]:
        shutil.copy2(ROOT/'evaluation-main/eval/system_prompts'/source,directory/'prompts'/target)
    if os.environ.get('R2_DNS_CONFIG'):
        shutil.copy2(os.environ['R2_DNS_CONFIG'],directory/'network.json')
    return directory


def run_shared(settings):
    """The matrix owns frozen manifests and recovery; Runner owns one actor/episode."""
    import fcntl
    import signal
    from run_r0_suite import Runner, make_plan, require_local
    if not settings.episode_path:
        raise ValueError('shared configuration requires an episode destination')
    settings.run_dir.mkdir(parents=True,exist_ok=True)
    require_local(settings.run_dir)
    plan = make_plan(settings)
    if plan['planned_episodes'] != 1:
        raise ValueError('shared worker expects one selected episode')
    lease_dir=Path('/tmp') / f'actrethink-gpus-{os.getuid()}'
    lease_dir.mkdir(exist_ok=True)
    with (settings.run_dir/'run.lock').open('a') as run_lock, (lease_dir/f'gpu_{settings.gpu}.lock').open('a') as lease:
        fcntl.flock(run_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def interrupt(*_):
            raise KeyboardInterrupt
        previous = signal.signal(signal.SIGTERM, interrupt)
        try:
            return Runner(settings,plan).run()
        finally:
            signal.signal(signal.SIGTERM,previous)
