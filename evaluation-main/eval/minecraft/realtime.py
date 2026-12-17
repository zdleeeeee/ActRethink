"""Single-owner tick control: realtime pipeline or pause-during-inference execution."""
import base64
import copy
from collections import deque
from datetime import datetime, timezone
import json
import queue
import threading
import time

from env.const_var import EMPTY_ACTION, NUM_CHUNK
from eval.minecraft.actions import parse_minecraft_output


def run_realtime_loop(env, client, args, output_dir, template, instruction,
                      evaluator, summary, state, emit, encode_frame):
    """Execute a realtime pipeline, or serialize observation/inference/action in pause.

    Only this thread touches the environment, evaluator and logs. A completed
    result waits behind the current chunk; there is never an inference backlog.
    """
    period = .05
    mode = getattr(args, 'time_mode', 'realtime')
    if mode not in ('realtime', 'pause'):
        raise ValueError('controller mode must be realtime or pause')
    paused = mode == 'pause'
    origin = deadline = time.monotonic()
    ticks = covered = overlap = overruns = invalid = 0
    pending = None
    last_prepared = None
    last_observation_index = None
    hold_used = held_ticks = 0
    hold_limit = getattr(args, "idle_hold_ticks", 0)
    active = None
    actions = deque()
    latencies, ages = [], []
    mcu = getattr(args, 'evaluation_mode', 'native') == 'mcu'
    summary.update(time_mode=mode, session_reusable=True)
    coordinator = None
    s1_thought = ''
    segment = None
    if getattr(args, 'coordination_config', None):
        from eval.minecraft.coordination import Coordinator
        config = args.coordination_settings
        coordination_log = (output_dir / 'coordination.jsonl').open('w', encoding='utf-8', buffering=1)
        def coordination_emit(row):
            coordination_log.write(json.dumps(row, ensure_ascii=False) + '\n')
        if "mode" in config:
            from eval.minecraft.event_coordination import EventCoordinator
            from eval.minecraft.failure_monitor import HELP_PROTOCOL
            template += HELP_PROTOCOL
            Coordinator = EventCoordinator
            if config.get('coordinator_type') == 'r2':
                from eval.minecraft.r2_coordination import R2Coordinator
                Coordinator = R2Coordinator
        coordinator = Coordinator(config, instruction, coordination_emit, encode_frame,
                                  archive_dir=output_dir / "s2_requests",
                                  **({"client": object()} if config.get("mode") == "off" else {}))
        coordinator.execution_time_mode = mode
        coordinator.current_tick = 0
        coordination_emit({'event': 'execution_clock', 'time_mode': mode,
                           'r2_periodic_check_ticks': 400 if paused and config.get('coordinator_type') == 'r2' else None})
        coordinator.observe(0, state['image'])
        if config.get('s1_context_protocol') == 'segmented_control_v3':
            from eval.minecraft.coordination import SegmentContext
            segment = SegmentContext(template, instruction)

    def submit():
        nonlocal s1_thought
        if coordinator:
            coordinator.poll()
            coordination_emit({'event': 's2_used_by_s1', 'version': coordinator.version,
                               'monotonic': time.monotonic(), 'observation_tick': ticks})
        segment_messages = segment.prepare(coordinator.guidance) if segment else None
        reset_segment = bool(segment_messages and segment_messages[2])
        if reset_segment:
            s1_thought = ''
        current_instruction = coordinator.instruction(s1_thought) if coordinator else instruction
        frame = state['image'].copy()
        index = summary['steps']
        record = {'step': index + 1, 'observation_index': index,
                  'observation_tick': ticks, 'observation_monotonic': time.monotonic(),
                  'timestamp': datetime.now(timezone.utc).isoformat(),
                  'instruction': current_instruction, 'guidance_version': coordinator.version if coordinator else None, 'raw_output': None, 'thought': '',
                  'parsed_action': None, 'executed_action': None,
                  'frame': f'frames/{index:06d}.jpg', 'time_mode': mode}
        user_context = None
        messages_system = template.replace('<instruction>', current_instruction)
        if segment_messages:
            messages_system, user_context, _ = segment_messages
        result = queue.Queue(maxsize=1)

        def infer():
            try:
                encoded = encode_frame(frame)
                (output_dir / record['frame']).write_bytes(base64.b64decode(encoded))
                record['request_started_monotonic'] = time.monotonic()
                messages = [{'role': 'system', 'content': messages_system},
                            {'role': 'user', 'content': [
                                {'type': 'image_url', 'image_url': f'data:image/jpeg;base64,{encoded}'}]}]
                if user_context is not None:
                    messages[1]['content'].insert(0, {'type': 'text', 'text': user_context})
                if segment_messages and user_context is not None:
                    record['raw_output'] = client.complete(messages, context={
                        'reset': True, 'persistent_user_prefix': user_context})
                else:
                    record['raw_output'] = client.complete(messages)
            except BaseException as exc:
                record.update(error=str(exc) or type(exc).__name__, error_phase='http')
            finally:
                record['response_monotonic'] = time.monotonic()
                record['inference_seconds'] = (record['response_monotonic'] -
                                               record['observation_monotonic'])
                result.put(record)

        worker = threading.Thread(target=infer, daemon=True, name='minecraft-inference')
        worker.start()
        emit({'event': 'inference_submitted', 'observation_index': index,
              'observation_tick': ticks, 'observation_monotonic': record['observation_monotonic'],
              'instruction': current_instruction, 'system': messages_system, 'user_context': user_context,
              'segment_reset': reset_segment,
              'guidance_version': coordinator.version if coordinator else None})
        return worker, result, index

    def finish_active():
        nonlocal active
        if active is not None:
            if 'execution_start_monotonic' not in active:
                active['execution_status'] = 'not_executed'
                emit(active)
                active = None
                return
            active['execution_end_tick'] = ticks
            active.setdefault('execution_status', 'executed' if active.get('adapter', {}).get('executed_ticks') == 4
                              else 'partially_executed')
            active['execution_end_monotonic'] = time.monotonic()
            active['execution_seconds'] = (active['execution_end_monotonic'] -
                                            active['execution_start_monotonic'])
            emit(active)
            active = None

    with (output_dir / 'ticks.jsonl').open('w', encoding='utf-8', buffering=1) as tick_log:
        try:
            pending = submit()
            while True:
                if evaluator and evaluator.check_wall()['status'] != 'running':
                    summary['stop_reason'] = 'wall_timeout'
                    break
                if coordinator:
                    coordinator.current_tick = ticks
                    coordinator.advance(ticks, s1_thought)
                if not actions:
                    finish_active()
                    if args.max_steps and summary['steps'] >= args.max_steps:
                        summary['stop_reason'] = 'max_steps'
                        break
                    if invalid >= 3:
                        summary['stop_reason'] = 'consecutive_invalid_outputs'
                        break
                    if paused:
                        if pending is None:
                            pending = submit()
                        # No environment calls while waiting. Respect only an
                        # explicitly configured real-time protection deadline.
                        wall_deadline = getattr(getattr(evaluator, 'env', None), 'deadline', None)
                        wait = max(0., wall_deadline - time.monotonic()) if wall_deadline is not None else None
                        pending[0].join(timeout=wait)
                        if pending[0].is_alive():
                            evaluator.check_wall()
                            summary['stop_reason'] = 'wall_timeout'
                            break
                        if evaluator and evaluator.check_wall()['status'] != 'running':
                            summary['stop_reason'] = 'wall_timeout'
                            break
                        if coordinator:
                            coordinator.poll()
                    if pending is not None and not pending[1].empty():
                        active = pending[1].get_nowait()
                        pending = None
                        if active.get('error_phase') == 'http':
                            summary['session_reusable'] = False
                            active['execution_status'] = 'not_executed'
                            emit(active)
                            active = None
                            raise RuntimeError(f'{mode} model request failed; inspect execution.jsonl')
                        thought = ''
                        try:
                            thought, parsed = parse_minecraft_output(
                                active['raw_output'], getattr(args, 'action_mapping', 'v2'))
                            active.update(thought=thought, parsed_action=parsed)
                            actions.extend(env.prepare_actions(parsed))
                            invalid = 0
                            fallback = False
                        except (ValueError, TypeError, IndexError, OverflowError) as exc:
                            active.update(error=str(exc), error_phase='parse_or_validate', fallback='empty_action')
                            parsed = [EMPTY_ACTION] * NUM_CHUNK
                            actions.extend(env.prepare_actions(parsed))
                            thought = ''
                            invalid += 1
                            fallback = True
                        active.update(executed_action=parsed, executed_action_observation_index=active['observation_index'],
                                      execution_start_tick=ticks + 1, execution_start_monotonic=time.monotonic(),
                                      reward=0., adapter={'executed_ticks': 0, 'time_mode': mode,
                                                          'action_mapping': getattr(env, 'action_mapping', 'v2'),
                                                          'simulated_seconds': 0., 'tick_actions': [], 'tick_inputs': []})
                        summary['steps'] += 1
                        summary['fallback_actions' if fallback else 'valid_actions'] += 1
                        print(f"Step {summary['steps']}: {mode}, thought={thought!r}, fallback={fallback}", flush=True)
                        latencies.append(active['inference_seconds'])
                        ages.append(time.monotonic() - active['observation_monotonic'])
                        if args.reasoning and thought:
                            if coordinator:
                                s1_thought = thought
                            else:
                                instruction = thought
                        # Pipeline the next request BEFORE executing this chunk.
                        if not paused and invalid < 3 and (not args.max_steps or summary['steps'] < args.max_steps):
                            pending = submit()

                model_action = bool(actions)
                # Empty-action conversion preserves the currently selected slot.
                held = False
                if model_action:
                    prepared = actions.popleft()
                    hold_used = 0
                    if active.get('fallback') != 'empty_action':
                        last_prepared = copy.deepcopy(prepared)
                        last_observation_index = active['observation_index']
                    else:
                        last_prepared = None
                else:
                    prepared = env.prepare_actions([EMPTY_ACTION] * NUM_CHUNK)[0]
                    if pending is not None and last_prepared is not None and hold_used < hold_limit:
                        # Start from a fresh noop: never replay camera, wheel,
                        # inventory toggles or other one-shot inputs.
                        action, slot = prepared
                        previous, _ = last_prepared
                        for key in ('attack', 'use', 'forward', 'back', 'left', 'right', 'jump', 'sneak', 'sprint'):
                            if key in previous:
                                action[key] = copy.deepcopy(previous[key])
                        prepared.inputs = {
                            'keys':[k for k in last_prepared.inputs['keys'] if k in
                                    ('LB','RB','W','A','S','D','Space','Shift','RShift','Ctrl','RCtrl')],
                            'mouse':[0.,0.], 'wheel':0}
                        held = True
                        hold_used += 1
                        held_ticks += 1
                tick_started = time.monotonic()
                if hasattr(env, 'begin_execution'):
                    env.begin_execution(ticks, 'model' if model_action else 'hold' if held else 'idle',
                                        active['observation_index'] if model_action else last_observation_index if held else None)
                if coordinator and hasattr(coordinator, 'begin_execution'):
                    coordinator.begin_execution(ticks, 'model' if model_action else 'hold' if held else 'idle',
                                                active['observation_index'] if model_action else None)
                if pending is not None and pending[1].empty() and model_action:
                    overlap += 1
                try:
                    state['image'], reward, terminated, truncated, info = env.step_tick(prepared)
                except BaseException as exc:
                    if active is not None:
                        active.update(execution_status='not_confirmed', error_phase='environment',
                                      error=str(exc) or type(exc).__name__)
                    emit({'event': 'tick_error', 'tick': ticks + 1, 'error': str(exc) or type(exc).__name__})
                    raise
                ticks += 1
                covered += int(model_action)
                evaluation = (evaluator.update(info, 1, terminated=terminated, truncated=truncated)
                              if evaluator else None)
                tick_record = {'tick': ticks, 'monotonic': tick_started,
                               'observation_index': active['observation_index'] if model_action else last_observation_index if held else None,
                               'source': 'model' if model_action else 'hold' if held else 'idle',
                               'action': info['adapter']['tick_actions'][0],
                               'input': info['adapter']['tick_inputs'][0],
                               'reward': float(reward), 'terminated': bool(terminated), 'truncated': bool(truncated)}
                if coordinator:
                    coordinator.current_tick = ticks
                    coordinator.observe(ticks, state['image'], tick_record['input'], **({'source': tick_record['source']} if 'mode' in coordinator.config else {}))
                tick_log.write(json.dumps(tick_record, ensure_ascii=False) + '\n')
                if active is not None:
                    active.update(reward=active['reward'] + float(reward), terminated=bool(terminated), truncated=bool(truncated))
                    active['adapter']['executed_ticks'] += 1
                    active['adapter']['simulated_seconds'] = active['adapter']['executed_ticks'] / 20.
                    active['adapter']['tick_actions'].extend(info['adapter']['tick_actions'])
                    active['adapter']['tick_inputs'].extend(info['adapter']['tick_inputs'])
                    if evaluation:
                        active['rollout' if mcu else 'evaluation'] = evaluation
                # A completed tick occupies its 50ms slot, including the last tick.
                if not paused:
                    deadline += period
                    now = time.monotonic()
                    if now > deadline:
                        overruns += 1
                        deadline = now
                    else:
                        time.sleep(deadline - now)
                if evaluation and evaluation['status'] != 'running':
                    summary['stop_reason'] = evaluation['reason']
                    break
                if terminated or truncated:
                    summary['stop_reason'] = 'environment_terminated' if terminated else 'environment_truncated'
                    break
        finally:
            if coordinator:
                summary['coordination'] = coordinator.close()
                coordination_log.close()
            finish_active()
            if pending is not None:
                # HTTP abandonment is NOT server cancellation. The batch must
                # restart the actor before any subsequent episode if still busy.
                pending[0].join(timeout=0)
                summary['session_reusable'] &= not pending[0].is_alive()
                if not pending[1].empty():
                    discarded = pending[1].get_nowait()
                    discarded['execution_status'] = 'discarded_on_stop'
                    if discarded.get('error_phase') == 'http':
                        summary['session_reusable'] = False
                    emit(discarded)
                else:
                    emit({'event': 'inference_abandoned', 'observation_index': pending[2]})
            elapsed = time.monotonic() - origin
            import numpy as np
            summary['realtime'] = {
                'ticks': ticks, 'game_seconds': ticks / 20., 'control_wall_seconds': elapsed,
                'ticks_per_second': ticks / elapsed if elapsed else 0.,
                'game_wall_ratio': ticks / 20. / elapsed if elapsed else 0.,
                'model_ticks': covered, 'idle_ticks': ticks - covered - held_ticks, 'held_ticks': held_ticks,
                'action_coverage': covered / ticks if ticks else 0.,
                'inference_overlap_ticks': overlap, 'inference_overlap_seconds': overlap / 20.,
                'tick_overruns': overruns, 'idle_policy': 'bounded_hold' if hold_limit else 'release',
                'idle_hold_ticks': hold_limit,
                'effective_action_coverage': (covered + held_ticks) / ticks if ticks else 0.,
                'inference_seconds': {f'p{p}': float(np.percentile(latencies, p)) for p in (50, 95)} if latencies else {},
                'observation_to_execution_seconds': {f'p{p}': float(np.percentile(ages, p)) for p in (50, 95)} if ages else {}}
