"""Realtime or synchronous Minecraft loop. Run through scripts/mcu_python.sh."""
import argparse
import base64
from datetime import datetime, timezone
import importlib.metadata
from itertools import count
import json
import queue
import threading
import hashlib
import math
import os
from pathlib import Path
import sys
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from env.const_var import EMPTY_ACTION, NUM_CHUNK
from eval.minecraft.actions import parse_minecraft_output
from eval.genshin.model_evaluation_pause_direct import process_frame


def encode_rgb_frame(frame):
    """Bridge MineStudio RGB to the existing Windows/BGR JPEG encoder."""
    import cv2
    return process_frame(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


class EpisodeWallTimeout(TimeoutError):
    pass


def call_before_deadline(function, seconds, *args):
    """Abandon a waiting HTTP result at the episode deadline; never execute it late."""
    if seconds <= 0:
        raise EpisodeWallTimeout('episode wall deadline reached')
    result = queue.Queue(maxsize=1)
    def call():
        try: result.put((True, function(*args)))
        except BaseException as exc: result.put((False, exc))
    threading.Thread(target=call, daemon=True, name='episode-http').start()
    try: ok, value = result.get(timeout=seconds)
    except queue.Empty: raise EpisodeWallTimeout('episode wall deadline reached') from None
    if not ok: raise value
    return value


def run_episode(env, client, args, output_dir, prompt_template, task, *, recorder=None):
    """Own setup, the selected control loop, verified recording and teardown."""
    from PIL import Image
    output_dir = Path(output_dir)
    frames = output_dir / 'frames'
    frames.mkdir(parents=True, exist_ok=True)
    instruction = args.instruction if getattr(args, 'instruction', None) is not None else task.get('text', '')
    mode = 'Adaptive Thinking' if args.reasoning else 'Instant'
    template = prompt_template.replace('<thinking_mode>', mode)
    summary = {'status': 'running', 'steps': 0, 'valid_actions': 0, 'fallback_actions': 0,
               'stop_reason': 'max_steps', 'time_mode': ('realtime' if getattr(args, 'time_mode', 'synchronous') == 'realtime'
                                                       else 'synchronous_tick_driven'),
               'original_instruction': instruction, 'scope': 'integration test; no task success judgement'}
    from eval.minecraft.task_evaluation import TaskEvaluator
    evaluator = None
    consecutive_invalid = 0
    image = None
    record = None
    realtime_state = None
    try:
        mcu_mode = getattr(args, 'evaluation_mode', 'native') == 'mcu'
        if mcu_mode:
            from eval.minecraft.mcu_evaluation import EpisodeBudget
            evaluator = EpisodeBudget(getattr(args, 'game_timeout', None) or 60.,
                                      getattr(args, 'wall_timeout', None) or 600.)
            summary['scope'] = 'MCU video evaluation; quality scored after rollout'
        else:
            evaluator = TaskEvaluator(task['evaluation']) if 'evaluation' in task else None
            if evaluator: summary['scope'] = 'fixed task evaluation; private telemetry is not model input'
        with (output_dir / 'execution.jsonl').open('w', encoding='utf-8') as log:
            def emit(value):
                log.write(json.dumps(value, ensure_ascii=False) + '\n')
                log.flush()
            try:
                client.reset()
                image, initial_info = env.reset({k: v for k, v in task.items() if k != 'evaluation'} if mcu_mode else task)
                if evaluator:
                    try:
                        initial_check = evaluator.begin(initial_info)
                    finally:
                        write_json(output_dir / 'initial_state.json', evaluator.initial_check)
                    write_json(output_dir / 'episode_started.json', {'monotonic': evaluator.started})
                if getattr(args, 'time_mode', 'synchronous') == 'realtime':
                    from eval.minecraft.realtime import run_realtime_loop
                    realtime_state = {'image': image}
                    run_realtime_loop(env, client, args, output_dir, template, instruction,
                                      evaluator, summary, realtime_state, emit, encode_rgb_frame)
                    image = realtime_state['image']
                    indices = ()
                else:
                    indices = range(args.max_steps) if args.max_steps else count()
                for index in indices:
                    if evaluator and evaluator.check_wall()['status'] != 'running':
                        summary['stop_reason'] = 'wall_timeout'
                        break
                    encoded = encode_rgb_frame(image)
                    frame_path = frames / f'{index:06d}.jpg'
                    frame_path.write_bytes(base64.b64decode(encoded))
                    system = template.replace('<instruction>', instruction)
                    record = {'step': index + 1, 'observation_index': index,
                              'timestamp': datetime.now(timezone.utc).isoformat(),
                              'frame': str(frame_path.relative_to(output_dir)),
                              'instruction': instruction, 'raw_output': None, 'thought': '',
                              'parsed_action': None, 'executed_action': None}
                    phase = 'http'
                    started = time.monotonic()
                    try:
                        messages = [
                            {'role': 'system', 'content': system},
                            {'role': 'user', 'content': [
                                {'type': 'image_url', 'image_url': f'data:image/jpeg;base64,{encoded}'}]},
                        ]
                        output = (call_before_deadline(client.complete, evaluator.wall_limit - (time.monotonic()-evaluator.started), messages)
                                  if evaluator else client.complete(messages))
                        record['inference_seconds'] = time.monotonic() - started
                        record['raw_output'] = output
                        phase = 'parse'
                        thought = ''
                        try:
                            thought, parsed = parse_minecraft_output(output, getattr(args, 'action_mapping', 'v2'))
                            record.update(thought=thought, parsed_action=parsed)
                            env.validate_actions(parsed)
                            action = parsed
                            consecutive_invalid = 0
                            fallback = False
                        except (ValueError, TypeError, IndexError, OverflowError) as exc:
                            record.update(error=str(exc), error_phase='parse_or_validate', fallback='empty_action')
                            thought = ''
                            action = [EMPTY_ACTION] * NUM_CHUNK
                            consecutive_invalid += 1
                            fallback = True
                        if evaluator and evaluator.check_wall()['status'] != 'running':
                            raise EpisodeWallTimeout('episode wall deadline reached before execution')
                        phase = 'environment'
                        started = time.monotonic()
                        image, reward, terminated, truncated, info = env.step(action, thought=thought)
                        record.update(execution_seconds=time.monotonic()-started,
                                      executed_action=action, executed_action_observation_index=index,
                                      reward=float(reward), terminated=bool(terminated), truncated=bool(truncated),
                                      adapter=info.get('adapter', {}))
                        summary['steps'] += 1
                        summary['fallback_actions' if fallback else 'valid_actions'] += 1
                        if evaluator:
                            record['rollout' if mcu_mode else 'evaluation'] = evaluator.update(info, info['adapter']['executed_ticks'],
                                                                    terminated=terminated, truncated=truncated)
                        emit(record)
                        print(f"Step {summary['steps']}: thought={thought!r}, fallback={fallback}", flush=True)
                        record = None
                        if evaluator and evaluator.result['status'] != 'running':
                            summary['stop_reason'] = evaluator.result['reason']
                            break
                        if terminated or truncated:
                            summary['stop_reason'] = 'environment_terminated' if terminated else 'environment_truncated'
                            break
                        if consecutive_invalid >= 3:
                            summary['stop_reason'] = 'consecutive_invalid_outputs'
                            break
                        if args.reasoning and thought:
                            instruction = thought
                    except BaseException as exc:
                        if record is not None:
                            record['inference_seconds' if phase == 'http' else 'execution_seconds' if phase == 'environment' else 'parse_seconds'] = time.monotonic() - started
                            record.update(error=str(exc) or type(exc).__name__, error_phase=phase,
                                          execution_status='not_confirmed' if phase == 'environment' else 'not_executed')
                            emit(record)
                            record = None
                        raise
                summary['status'] = 'failed' if summary['stop_reason'] == 'consecutive_invalid_outputs' else 'completed'
            except EpisodeWallTimeout:
                summary.update(status='completed', stop_reason='wall_timeout')
                evaluator.finish('wall_timeout')
            except BaseException as exc:
                summary.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                               stop_reason='interrupted' if isinstance(exc, KeyboardInterrupt) else 'error',
                               error=str(exc) or type(exc).__name__)
                if image is None:
                    emit({'event': 'setup_error', 'error': summary['error']})
                raise
    finally:
        if realtime_state is not None:
            image = realtime_state['image']
        control_finished = time.monotonic()
        if evaluator:
            if evaluator.result['status'] == 'running':
                reason = summary['stop_reason']
                status = ('failure' if reason == 'consecutive_invalid_outputs' else
                          'error' if summary['status'] in ('failed','interrupted') else
                          'unscored' if getattr(args, 'evaluation_mode', 'native') == 'mcu' else 'timeout')
                evaluator.finish(reason, status)
            summary['task_outcome'] = evaluator.state()
        write_json(output_dir / 'episode_finished.json',
                   {'monotonic': control_finished, 'task_outcome': summary.get('task_outcome', {})})
        phase = 'video_save'
        try:
            if image is not None:
                Image.fromarray(image).save(output_dir / 'final.png')
            if recorder is not None:
                summary['video'] = recorder.save()
            write_json(output_dir / 'video_saved.json',
                       {'monotonic': time.monotonic(), 'video': summary.get('video')})
            phase = 'cleanup'
        except BaseException as exc:
            summary.update(status='failed', stop_reason='video_save_error',
                           video_error=str(exc) or type(exc).__name__)
            raise
        finally:
            try:
                env.close()
            except BaseException as exc:
                summary.update(status='failed', cleanup_error=str(exc) or type(exc).__name__)
                if phase == 'cleanup':
                    summary['stop_reason'] = 'cleanup_error'
                raise
            finally:
                write_json(output_dir / 'report.json', summary)
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task-config', type=Path, required=True)
    parser.add_argument('--time-mode', choices=['realtime', 'synchronous'], default='realtime')
    parser.add_argument('--evaluation-mode', choices=['mcu', 'native'], default='mcu',
                        help='MCU video rollout (default); native is legacy stat-based scoring')
    parser.add_argument('--instruction')
    parser.add_argument('--idle-hold-ticks', type=int, choices=(0, 1), default=0)
    parser.add_argument('--coordination-config', type=Path)
    parser.add_argument('--max-steps', type=int, default=0, help='0 uses game/wall budgets in MCU mode')
    parser.add_argument('--reasoning', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--wall-timeout', type=float)
    parser.add_argument('--game-timeout', type=float)
    parser.add_argument('--degrees-per-pixel', type=float, default=.15)
    parser.add_argument('--settle-ticks', type=int, default=20)
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parents[3] / 'results/minecraft_eval')
    parser.add_argument('--direct-output', action='store_true', help='Use the exact episode directory provided by the batch runner')
    args = parser.parse_args(argv)
    if args.max_steps < 0 or args.settle_ticks < 0:
        parser.error('max-steps and settle-ticks must be >= 0')
    if not math.isfinite(args.degrees_per_pixel) or args.degrees_per_pixel <= 0:
        parser.error('degrees-per-pixel must be finite and positive')
    if any(v is not None and (not math.isfinite(v) or v <= 0) for v in [args.wall_timeout, args.game_timeout]):
        parser.error('timeout overrides must be finite and positive')
    if args.instruction is not None and not args.instruction.strip():
        parser.error('instruction must be nonempty')
    if not args.task_config.is_file():
        parser.error('task-config must be an existing YAML file')
    if args.coordination_config and args.time_mode != 'realtime':
        parser.error('coordination requires realtime')
    return args


def main(argv=None):
    import yaml
    from env.minecraft.minecraft_env import MinecraftEnvAdapter
    from eval.genshin.model_client import make_model_client
    args = parse_args(argv)
    task = yaml.safe_load(args.task_config.read_text(encoding='utf-8'))
    if not isinstance(task, dict):
        raise ValueError('task YAML must contain a mapping')
    if args.evaluation_mode == 'mcu':
        from eval.minecraft.mcu_evaluation import EpisodeBudget
        EpisodeBudget(args.game_timeout or 60., args.wall_timeout or 600.)
        task.pop('evaluation', None)
    elif args.wall_timeout is not None or args.game_timeout is not None:
        if 'evaluation' not in task: raise ValueError('timeout overrides require a scored task')
        for name,value in [('wall_seconds',args.wall_timeout), ('game_seconds',args.game_timeout)]:
            if value is not None: task['evaluation']['limits'][name] = value
    if 'evaluation' in task:
        from eval.minecraft.task_evaluation import TaskEvaluator
        TaskEvaluator(task['evaluation'])  # Validate budgets before creating a simulator.
    instruction = args.instruction if args.instruction is not None else task.get('text', '')
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('provide task text or --instruction')
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output = args.output_dir.resolve() if args.direct_output else args.output_dir.resolve() / stamp
    if args.direct_output and any((output / name).exists() for name in ('config.json', 'execution.jsonl', 'report.json')):
        raise FileExistsError(f'episode already contains results: {output}')
    output.mkdir(parents=True, exist_ok=args.direct_output)
    prompt_path = Path(os.environ.get('MINECRAFT_SYSTEM_PROMPT_FILE') or
                       Path(__file__).resolve().parents[1] / 'system_prompts/Minecraft.txt')
    prompt = prompt_path.read_text(encoding='utf-8')
    config = {'task_config': str(args.task_config.resolve()), 'task_sha256': hashlib.sha256(args.task_config.read_bytes()).hexdigest(), 'task': task,
              'system_prompt_source': str(prompt_path.resolve()),
              'system_prompt_sha256': hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
              'action_mapping': 'v2',
              'time_mode': args.time_mode,
              'original_instruction': instruction,
              'initial_system_prompt': prompt.replace('<thinking_mode>', 'Adaptive Thinking' if args.reasoning else 'Instant').replace('<instruction>', instruction),
              'args': {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
              'runtime_versions': {p: importlib.metadata.version(p) for p in ['minestudio','numpy','Pillow']}}
    if args.coordination_config:
        from eval.minecraft.coordination import load_config, ChatGuidanceClient
        args.coordination_settings = load_config(args.coordination_config)
        if args.coordination_settings.get("mode") != "off":
            ChatGuidanceClient(args.coordination_settings)  # Fail before simulator startup.
        config['coordination'] = ({'config_ref':str(args.coordination_config), 'prompt_sha256':args.coordination_settings['prompt_sha256']}
                                  if os.environ.get('EXPERIMENT_SHARED_CONFIG') else args.coordination_settings)
        config['coordination_model'] = os.environ.get(args.coordination_settings['model_env'])
        dns_file = os.environ.get('R2_DNS_CONFIG')
        config['coordination_dns_config_sha256'] = hashlib.sha256(Path(dns_file).read_bytes()).hexdigest() if dns_file else None
        config['coordination_endpoint_sha256'] = hashlib.sha256(
            os.environ.get(args.coordination_settings['base_url_env'], '').encode()).hexdigest()
        if not os.environ.get('EXPERIMENT_SHARED_CONFIG'):
            write_json(output / 'coordination.config.json', args.coordination_settings)
    write_json(output/'config.json', config)
    print(f'Results: {output}', flush=True)
    try:
        with make_model_client() as client:
            health = client.check_server_config(reasoning=args.reasoning, log_path=output/'execution.jsonl')
            config.update(model_api_url=client.api_url, model_name=client.model,
                          generation={'max_tokens':client.max_tokens,'temperature':client.temperature,'top_p':client.top_p},
                          server_health=getattr(client, 'server_health', health))
            write_json(output/'config.json', config)
            from eval.minecraft.recording import VerifiedRecordCallback
            recorder = VerifiedRecordCallback(str(output/'video'), fps=20, frame_type='pov')
            env = MinecraftEnvAdapter(seed=args.seed, degrees_per_pixel=args.degrees_per_pixel,
                                      settle_ticks=args.settle_ticks,
                                      callbacks=[recorder])
            try:
                summary = run_episode(env,client,args,output,prompt,task,recorder=recorder)
            except KeyboardInterrupt:
                print('Stopped; environment closed.', flush=True)
                return 130
    except BaseException as exc:
        if not (output/'report.json').exists():
            write_json(output/'report.json', {'status':'failed', 'stop_reason':'setup_error',
                                             'error':str(exc) or type(exc).__name__,
                                             'valid_actions':0, 'fallback_actions':0, 'steps':0})
            with (output/'execution.jsonl').open('a', encoding='utf-8') as log:
                log.write(json.dumps({'event':'setup_error', 'error':str(exc) or type(exc).__name__})+'\n')
        raise
    print(json.dumps(summary, ensure_ascii=False),flush=True)
    return 0 if summary['status'] == 'completed' else 1

if __name__ == '__main__':
    raise SystemExit(main())
