"""Real reset/scoring checks with a scripted controller, NOT a model benchmark."""
import argparse
import copy
from datetime import datetime
import json
from pathlib import Path
import sys
import yaml
from PIL import Image
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'evaluation-main'))
from env.minecraft.minecraft_env import MinecraftEnvAdapter
from eval.minecraft.task_evaluation import TaskEvaluator


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--output-dir',type=Path,default=root/'results/minecraft_fixed_task_smoke')
    args=parser.parse_args()
    out=args.output_dir/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    task=yaml.safe_load((root/'tasks/minecraft/combat_zombie_fixed.yaml').read_text())
    cases=[]
    for repeat in range(args.repeats):
        episode=out/f'repeat_{repeat:03d}';episode.mkdir()
        evaluator=TaskEvaluator(copy.deepcopy(task['evaluation']))
        env=MinecraftEnvAdapter()
        try:
            image,info=env.reset(task)
            Image.fromarray(image).save(episode/'initial.png')
            try:evaluator.begin(info)
            finally:(episode/'initial_state.json').write_text(json.dumps(evaluator.initial_check,indent=2))
            print(f'INITIAL_PASS repeat={repeat}',flush=True)
            with (episode/'execution.jsonl').open('w') as log:
                # Static controller: no private telemetry is used for aiming.
                for step in range(300):
                    keys=['LMB'] if step%4==0 else []
                    action=[((0,0,0),keys)]*6
                    image,_,terminated,truncated,info=env.step(action)
                    state=evaluator.update(info,info['adapter']['executed_ticks'],terminated=terminated,truncated=truncated)
                    log.write(json.dumps({'step':step,'action':action,'evaluation':state})+'\n')
                    if state['status']!='running':break
                else:evaluator.finish('max_steps')
            Image.fromarray(image).save(episode/'final.png')
            result=evaluator.state()
            cases.append({'repeat':repeat,'initial_passed':True,'task_outcome':result})
            print(f'OUTCOME repeat={repeat}: {result}',flush=True)
        finally:env.close()
    report={'scope':'scripted harness verification, not stage3 performance',
            'repeats':args.repeats,'initial_valid':sum(c['initial_passed'] for c in cases),
            'successes':sum(c['task_outcome']['status']=='success' for c in cases),'episodes':cases}
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print('RESULT',out,report,flush=True)
    return 0 if report['successes']==args.repeats else 1
if __name__=='__main__':raise SystemExit(main())
