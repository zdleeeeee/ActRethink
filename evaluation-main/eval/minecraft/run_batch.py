"""Sequential, isolated repeated episodes with a process-level wall watchdog."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


def group_alive(pgid):
    # Linux server: ignore zombies, which cannot consume resources or handle signals.
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit(): continue
        try:
            fields=(entry/'stat').read_text().rsplit(')',1)[1].split()
            if fields[0]!='Z' and int(fields[2])==pgid: return True
        except (FileNotFoundError, ProcessLookupError, PermissionError): pass
    return False


def terminate_group(process,grace):
    process.poll()  # Reap the leader even if descendants remain.
    if group_alive(process.pid):
        try: os.killpg(process.pid,signal.SIGINT)
        except ProcessLookupError: pass
        deadline=time.monotonic()+grace
        while group_alive(process.pid) and time.monotonic()<deadline:
            process.poll()
            time.sleep(.02)
        if group_alive(process.pid):
            try: os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            deadline=time.monotonic()+2.
            while group_alive(process.pid) and time.monotonic()<deadline:
                process.poll()
                time.sleep(.02)
            if group_alive(process.pid): raise RuntimeError('worker process group survived SIGKILL')
    process.wait()


def run_worker(command,root,setup_seconds,wall_seconds,video_seconds=300.,*,grace=30.,cwd=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();reason=None
    with (root/'console.log').open('w') as log:
        process=subprocess.Popen(command,cwd=cwd,stdout=log,stderr=subprocess.STDOUT,
                                 start_new_session=True,env={**os.environ,'PYTHONUNBUFFERED':'1'})
        try:
            while process.poll() is None:
                markers=list(root.rglob('episode_started.json'))
                finished=list(root.rglob('episode_finished.json'))
                saved=list(root.rglob('video_saved.json'))
                episode_start=None
                if markers:
                    try: episode_start=json.loads(markers[0].read_text())['monotonic']
                    except (ValueError,KeyError): pass
                now=time.monotonic()
                if finished:
                    try: end=json.loads(finished[0].read_text())['monotonic']
                    except (ValueError,KeyError): end=now
                    if saved:
                        try: video_end=json.loads(saved[0].read_text())['monotonic']
                        except (ValueError,KeyError): video_end=now
                        if now-video_end>=grace: reason='cleanup_timeout'
                    elif now-end>=video_seconds:
                        reason='video_timeout'
                elif episode_start is None and now-started>=setup_seconds: reason='setup_timeout'
                elif episode_start is not None and now-episode_start>=wall_seconds: reason='wall_timeout'
                if reason:
                    terminate_group(process,grace);break
                time.sleep(.05)
        finally:
            terminate_group(process,grace)
    result={'returncode':process.returncode,'watchdog_reason':reason,
            'total_wall_seconds':time.monotonic()-started,'command':command}
    (root/'watchdog.json').write_text(json.dumps(result,indent=2))
    return result


def summarize(rows):
    counts=Counter(r['task_status'] for r in rows)
    scored=sum(counts[s] for s in ['success','failure','timeout'])
    return {'episodes':len(rows),'counts':dict(counts),'scored_episodes':scored,
            'success_rate':counts['success']/scored if scored else None,
            'initial_valid_episodes':sum(bool(r.get('initial_passed')) for r in rows),
            'runtime_error_episodes':sum(r.get('runtime_status','completed')!='completed' for r in rows),
            'note':'errors/invalid initial states excluded from success denominator; inspect their counts'}


def save_rows(root, rows):
    temporary=root/'episodes.jsonl.tmp'
    temporary.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows))
    temporary.replace(root/'episodes.jsonl')


def main(argv=None):
    import yaml
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task-config',type=Path,required=True)
    parser.add_argument('--time-mode',choices=['realtime','synchronous'],default='realtime')
    parser.add_argument('--evaluation-mode',choices=['mcu','native'],default='mcu')
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0])
    parser.add_argument('--max-steps',type=int,default=0)
    parser.add_argument('--reasoning',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--wall-timeout',type=float)
    parser.add_argument('--game-timeout',type=float)
    parser.add_argument('--setup-timeout',type=float)
    parser.add_argument('--video-timeout',type=float,default=300.,help='Separate video encoding and validation budget')
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[3]/'results/minecraft_batch')
    parser.add_argument('--direct-output',action='store_true',help='Write batch metadata at task root, without an extra timestamp')
    parser.add_argument('--resume',action='store_true',help='Skip recorded seed/repeat attempts in an exact task directory')
    args=parser.parse_args(argv)
    task=yaml.safe_load(args.task_config.read_text())
    if args.evaluation_mode=='native' and 'evaluation' not in task:
        parser.error('native evaluation requires a scored task with evaluation rules')
    limits=task['evaluation']['limits'] if args.evaluation_mode=='native' else {
        'game_seconds':60.,'wall_seconds':600.,'setup_seconds':300.}
    wall=args.wall_timeout if args.wall_timeout is not None else limits['wall_seconds']
    setup=args.setup_timeout if args.setup_timeout is not None else limits.get('setup_seconds',300.)
    if (args.repeats<1 or args.max_steps<0 or len(set(args.seeds))!=len(args.seeds)
        or not all(math.isfinite(v) and v>0 for v in (wall,setup,args.video_timeout))): parser.error('invalid repeats or limits')
    if args.game_timeout is not None:
        limits['game_seconds']=args.game_timeout
    if args.evaluation_mode=='native':
        from eval.minecraft.task_evaluation import TaskEvaluator
        TaskEvaluator(task['evaluation'])
    else:
        from eval.minecraft.mcu_evaluation import EpisodeBudget
        EpisodeBudget(limits['game_seconds'],wall)
    if args.resume and not args.direct_output: parser.error('--resume requires --direct-output')
    root=(args.output_dir.resolve() if args.direct_output else
          args.output_dir.resolve()/datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    root.mkdir(parents=True,exist_ok=args.direct_output)
    rows=[]
    meta={'task_config':str(args.task_config.resolve()),'task_sha256':hashlib.sha256(args.task_config.read_bytes()).hexdigest(),
          'repeats':args.repeats,'seeds':args.seeds,'wall_timeout':wall,'setup_timeout':setup,
          'reasoning':args.reasoning,'max_steps':args.max_steps,
          'game_timeout':limits['game_seconds'],'evaluation_mode':args.evaluation_mode}
    meta['action_mapping'] = 'v2'
    meta['time_mode'] = args.time_mode
    meta['video_timeout'] = args.video_timeout
    if (root/'batch_config.json').exists():
        if not args.resume: parser.error(f'output already contains a batch; use --resume: {root}')
        previous_meta = json.loads((root/'batch_config.json').read_text())
        previous_meta.setdefault('time_mode', 'synchronous')
        if previous_meta!=meta:
            parser.error('resume configuration differs from the recorded batch')
        if (root/'episodes.jsonl').exists():
            rows=[json.loads(line) for line in (root/'episodes.jsonl').read_text().splitlines() if line.strip()]
    attempted={(row['seed'],row['repeat']) for row in rows}
    (root/'batch_config.json').write_text(json.dumps(meta,indent=2))
    print(f'Batch: {root}',flush=True)
    aborted=False
    try:
        for seed in args.seeds:
            for repeat in range(args.repeats):
                if (seed,repeat) in attempted: continue
                episode_root=root/f'seed_{seed}'/f'repeat_{repeat:03d}'
                if episode_root.exists():
                    if not args.resume:
                        raise FileExistsError(f'unrecorded partial episode requires --resume: {episode_root}')
                    # Preserve all evidence. No task-quality judgment is inferred
                    # from an episode whose supervisor never committed its row.
                    rows.append({'seed':seed,'repeat':repeat,'task_status':'error',
                        'reason':'unrecorded_interruption','runtime_status':'interrupted',
                        'initial_passed':False,'report':None,'task_outcome':{},
                        'watchdog':{'returncode':None,'watchdog_reason':'unrecorded_interruption'}})
                    save_rows(root,rows)
                    aborted=True
                    print(f'seed={seed} repeat={repeat}: recovered interrupted attempt; reset actor before continuing',flush=True)
                    break
                command=[sys.executable,str(Path(__file__).with_name('run_eval.py')),
                         '--time-mode',args.time_mode,
                         '--task-config',str(args.task_config.resolve()),'--seed',str(seed),
                         '--max-steps',str(args.max_steps),'--wall-timeout',str(wall),
                         '--evaluation-mode',args.evaluation_mode,
                         '--output-dir',str(episode_root),'--reasoning' if args.reasoning else '--no-reasoning']
                command.append('--direct-output')
                if args.game_timeout is not None: command.extend(['--game-timeout',str(args.game_timeout)])
                watchdog=run_worker(command,episode_root,setup,wall,args.video_timeout)
                from eval.minecraft.output_layout import episode_file
                report_path=episode_file(episode_root,'report.json')
                report=json.loads(report_path.read_text()) if report_path else {}
                initial_path=episode_file(episode_root,'initial_state.json')
                initial=json.loads(initial_path.read_text()) if initial_path else {}
                outcome=report.get('task_outcome',{})
                status=outcome.get('status','error')
                if not report:
                    terminal=episode_file(episode_root,'episode_finished.json')
                    if terminal:
                        outcome=json.loads(terminal.read_text()).get('task_outcome',{})
                        status=outcome.get('status','error')
                if watchdog['watchdog_reason']=='wall_timeout': status='timeout'
                elif watchdog['watchdog_reason']=='setup_timeout': status='error'
                entry={'seed':seed,'repeat':repeat,'task_status':status,
                       'reason':watchdog['watchdog_reason'] or outcome.get('reason','missing_report'),
                       'initial_passed':initial.get('passed',False),'report':str(report_path) if report_path else None,
                       'task_outcome':outcome,'watchdog':watchdog,
                       'runtime_status':report.get('status','missing_report')}
                rows.append(entry)
                save_rows(root,rows)
                print(f'seed={seed} repeat={repeat}: {status}, {entry["reason"]}',flush=True)
                if status in ('error','invalid_initial_state') or watchdog['watchdog_reason'] is not None or entry['reason']=='wall_timeout' or report.get('status')!='completed' or not report.get('session_reusable',True):
                    # A timed-out remote request may still compute. Do not launch
                    # another episode into the same server session automatically.
                    aborted=True;break
            if aborted: break
    except BaseException:
        aborted=True
        raise
    finally:
        summary={**summarize(rows),'planned_episodes':len(args.seeds)*args.repeats,
                 'aborted':aborted,'task_sha256':meta['task_sha256']}
        if args.evaluation_mode=='mcu':
            summary.pop('success_rate',None)
            summary.pop('scored_episodes',None)
            summary['reset_completed_episodes']=summary.pop('initial_valid_episodes')
            summary.update(evaluation_mode='mcu_video',note='rollout status only; see MCU video ratings for task quality')
        (root/'report.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    return 1 if aborted else 0

if __name__=='__main__':raise SystemExit(main())
