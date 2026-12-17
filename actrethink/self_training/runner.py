"""Serial multi-round SFT. Every side effect has a recoverable phase journal."""
from dataclasses import asdict
from contextlib import ExitStack
from pathlib import Path
import hashlib
import time
import os
from ..datasets import assert_disjoint
from ..evaluation import qualify
from ..storage import digest, exclusive, freeze, read_json, rows, within, write_json
from .data import ExperienceStore, SuccessSelector, verify_snapshot
from .planning import FixedOrganizer, validate_plan
from .service import OwnedService, validate_service


class Journal:
    def __init__(self, root):
        self.root = Path(root)

    def step(self, name, inputs, function):
        path = self.root / (name + '.json')
        fingerprint = digest(inputs)
        if path.exists():
            saved = read_json(path)
            if saved['input_digest'] != fingerprint:
                raise ValueError(f'upstream inputs changed: {name}')
            if saved['status'] != 'completed':
                raise RuntimeError(f'{name} incomplete; reconcile concrete artifacts before resume')
            return saved['output']
        write_json(path, {'status': 'running', 'input_digest': fingerprint})
        started = time.monotonic()
        try:
            result = function()
        except BaseException as exc:
            write_json(path, {'status': 'failed', 'input_digest': fingerprint,
                             'error_type': type(exc).__name__})
            raise
        write_json(path, {'status': 'completed', 'input_digest': fingerprint,
                         'output': result, 'wall_seconds': time.monotonic() - started})
        return result


def reconcile(root, phase, result, evidence):
    root = Path(root)
    if Path(phase).name != phase or not evidence:
        raise ValueError('phase basename and artifact evidence required')
    with exclusive(root / '.runtime' / 'run.lock'):
        path = root / 'journal' / (phase + '.json')
        saved = read_json(path)
        if saved['status'] == 'completed':
            raise ValueError('phase already complete')
        for filename, expected in evidence.items():
            if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != expected:
                raise ValueError('reconciliation evidence differs')
        write_json(path, {**saved, 'status': 'completed', 'output': result,
                         'reconciliation_evidence': evidence})


class Runtime:
    """Dependency boundary: tests replace real processes, games and CUDA training."""
    def __init__(self, training_environment):
        self.training_environment = training_environment
    def service(self, config, model, output):
        return OwnedService(config, model, output)

    def preflight(self, config):
        from ..training.lora import inspect_checkpoint
        inspect_checkpoint(config['initial_model'])
        from ..datasets import validate_sample
        path = Path(config['training']['validation_file'])
        for sample in rows(path):
            validate_sample(sample, path.parent)

    def collect(self, config, output):
        from ..rollouts import collect
        return collect(config, output)

    def train(self, config, merged_output):
        previous = {k: os.environ.get(k) for k in self.training_environment}
        os.environ.update(self.training_environment)
        try:
            from ..training.lora import LoRABackend, merge_adapter
            return asdict(merge_adapter(LoRABackend().train(config), merged_output))
        finally:
            import gc
            import sys
            gc.collect()
            torch = sys.modules.get('torch')
            if torch is not None and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def evaluate(self, config, output, *, on_session_unusable=None):
        from ..evaluation import evaluate_suite
        return evaluate_suite(config, output, on_session_unusable=on_session_unusable)


def validate(config):
    if not config.get('revision') or not config.get('initial_model') or not config.get('rounds'):
        raise ValueError('revision, initial_model and explicit rounds required')
    validate_service(config['service'])
    environment = config.get('training_environment')
    if (not isinstance(environment, dict) or not environment.get('CUDA_VISIBLE_DEVICES')
            or not all(isinstance(v, str) for v in environment.values())):
        raise ValueError('explicit training environment with CUDA_VISIBLE_DEVICES required')
    validation = Path(config['training']['validation_file'])
    from ..training.lora import LoRABackend
    LoRABackend().validate_settings({**config['training'], 'base_model': config['initial_model'],
                 'train_file': '<planned>', 'output_dir': '<planned>', 'revision': config['revision']})
    if config['training'].get('resume_from'):
        raise ValueError('rounds start fresh optimizers; reconcile same-round resumes explicitly')
    groups = {s['source']['group'] for s in rows(validation)}
    suite = config['evaluation']
    if not suite.get('episodes') or not suite.get('suite_revision'):
        raise ValueError('frozen validation evaluation suite required')
    for episode in suite['episodes']:
        from ..timing import validate_timing
        validate_timing(episode)
        if not episode.get('group') or not episode['task'].get('evaluation'):
            raise ValueError('evaluation needs scene groups and fixed fact evaluation')
        groups.add(episode['group'])
    if not config.get('acceptance'):
        raise ValueError('explicit model acceptance criteria required')
    qualify({name: 0. for name in config['acceptance']}, config['acceptance'])
    # Validate all predefined plans before starting a service or collecting data.
    versions = {}
    from ..task_specs import load_spec
    for plan in config['rounds']:
        validate_plan(plan, groups)
        for episode in [e['config'] for e in plan['collection']] + suite['episodes']:
            task = episode['task']
            from ..core import TaskSpec
            from ..environments.watcher import scenario_for
            from ..environments.fact_watcher import CAPABILITIES
            from ..fact_rewards import RewardSpec
            spec = TaskSpec(**task)
            spec.validate()
            scenario_for(spec)
            load_spec(task['evaluation']).validate(CAPABILITIES)
            RewardSpec(**episode['reward']).validate(CAPABILITIES)
            key = (task['id'], task['revision'])
            fingerprint = digest(asdict(load_spec(task['evaluation'])))
            if key in versions and versions[key] != fingerprint:
                raise ValueError('task version has conflicting success definitions')
            versions[key] = fingerprint
    return groups


def run(config, output, *, runtime=None, organizer=None, selector=None):
    heldout = validate(config)
    runtime = runtime or Runtime(config['training_environment'])
    runtime.preflight(config)
    organizer = organizer or FixedOrganizer(config['rounds'])
    selector = selector or SuccessSelector()
    root = Path(output)
    freeze(root / 'config.json', config)
    with exclusive(root / '.runtime' / 'run.lock'):
        validation = Path(config['training']['validation_file'])
        validation_samples = list(rows(validation))
        images = {relative: hashlib.sha256(within(validation.parent, relative).read_bytes()).hexdigest()
                  for sample in validation_samples for relative in sample.get('images', [])}
        freeze(root / 'inputs.json', {'validation_digest': digest(validation_samples),
               'validation_images': images, 'organizer': organizer.revision, 'selector': selector.revision})
        try:
            return _run(config, root, heldout, runtime, organizer, selector)
        except BaseException as exc:
            write_json(root / 'status.json', {'status': 'interrupted', 'error_type': type(exc).__name__,
                       'current_model': read_json(root / 'current_model.json')['model']
                       if (root / 'current_model.json').exists() else config['initial_model']})
            raise


def _run(config, root, heldout, runtime, organizer, selector):
    journal = Journal(root / 'journal')
    store = ExperienceStore(root / 'experience')
    model = str(Path(config['initial_model']).resolve())
    history = []

    def stopped():
        if (root / 'STOP').exists():
            write_json(root / 'status.json', {'status': 'stopped', 'completed_rounds': len(history),
                                            'current_model': model})
            return True
        return False

    for round_id in range(len(config['rounds'])):
        prefix = f'round_{round_id:04d}'
        directory = root / prefix
        # Reconstruct accepted history before honoring STOP. Do not report the
        # initial model when resuming an already-partly-completed experiment.
        result_path = directory / 'result.json'
        if result_path.exists():
            previous = read_json(result_path)
            accepted_phase = read_json(root / 'journal' / (prefix + '_accept.json'))
            if accepted_phase['status'] != 'completed' or accepted_phase['output'] != previous['decision']:
                raise ValueError('saved round differs from acceptance journal')
            if previous['input_model'] != model:
                raise ValueError('saved round model lineage changed')
            saved_dataset = list(rows(directory / 'dataset' / 'samples.jsonl'))
            if digest(saved_dataset) != previous['dataset']['dataset_digest']:
                raise ValueError('completed round dataset changed')
            verify_snapshot(saved_dataset, directory / 'dataset')
            history.append(previous)
            if not previous['decision']['accepted']:
                result = {'status': 'rejected', 'rounds': history, 'current_model': model}
                write_json(root / 'status.json', result)
                return result
            model = str(Path(previous['candidate']['merged_model']).resolve())
            write_json(root / 'current_model.json', {'model': model, 'round': round_id,
                                                   'artifact': previous['candidate']})
            continue
        if stopped():
            return {'status': 'stopped', 'rounds': history, 'current_model': model}
        plan = journal.step(prefix + '_plan', {'config': config['rounds'][round_id],
                            'model': model, 'history': history},
                            lambda: organizer.plan(round_id, model, history, store.entries()))
        validate_plan(plan, heldout)
        if plan.get('input_model') != model or plan.get('round') != round_id:
            raise ValueError('organizer plan has wrong round or model identity')
        freeze(directory / 'plan.json', plan)
        # Group each service scope in the journal: completed scopes never restart
        # processes. Interrupted scopes require reconciliation, not blind replay.
        def gather():
            local_reports, local_entries = [], []
            with ExitStack() as stack:
                def start_service(index):
                    service = stack.enter_context(runtime.service(config['service'], model,
                                      directory / f'collection_service_{index:06d}'))
                    stack.enter_context(service.client_environment())
                start_service(0)
                for index, item in enumerate(plan['collection']):
                    episode_dir = directory / 'episodes' / f'episode_{index:06d}'
                    episode_config = {**item['config'], 'expected_model': model}
                    report = journal.step(prefix + f'_collect_{index:06d}', episode_config,
                                 lambda: runtime.collect(episode_config, episode_dir))
                    entry = journal.step(prefix + f'_ingest_{index:06d}',
                                {'episode': str(episode_dir), 'group': item['group'],
                                 'report': report, 'selector': selector.revision},
                                lambda: store.add(episode_dir, item['config']['task']['id'],
                                                  round_id, item['group'], selector))
                    local_reports.append(report)
                    local_entries.append(entry)
                    if not report.get('session_reusable', False) and index + 1 < len(plan['collection']):
                        # Close an in-flight session before the next episode;
                        # this is a service rotation, not a rollout retry.
                        stack.close()
                        start_service(index + 1)
            return {'reports': local_reports, 'entries': local_entries}

        collected = journal.step(prefix + '_collection', {'plan': plan}, gather)
        reports, entries = collected['reports'], collected['entries']
        if stopped():
            return {'status': 'stopped', 'rounds': history, 'current_model': model}
        dataset = journal.step(prefix + '_dataset', {'plan': plan['dataset'], 'entries': entries},
                    lambda: store.materialize(plan['dataset'], round_id, directory / 'dataset', heldout))
        actual = list(rows(dataset['file']))
        if digest(actual) != dataset['dataset_digest']:
            raise ValueError('frozen training dataset changed')
        verify_snapshot(actual, Path(dataset['file']).parent)
        assert_disjoint(dataset['file'], config['training']['validation_file'])
        training = {**config['training'], 'base_model': model, 'train_file': dataset['file'],
                    'output_dir': str((directory / 'training').resolve()),
                    'revision': config['revision'] + '/' + prefix}
        artifact = journal.step(prefix + '_train', training,
                    lambda: runtime.train(training, directory / 'merged_model'))
        if not artifact.get('merged_model') or str(Path(artifact['base_model']).resolve()) != model:
            raise ValueError('training did not produce the expected model lineage')
        candidate = str(Path(artifact['merged_model']).resolve())
        if stopped():
            return {'status': 'stopped', 'rounds': history, 'current_model': model}
        evaluation_config = {**config['evaluation'], 'expected_model': candidate}
        def evaluate():
            with ExitStack() as stack:
                session = 0
                def start_service():
                    nonlocal session
                    service = stack.enter_context(runtime.service(config['service'], candidate,
                                      directory / f'evaluation_service_{session:06d}'))
                    session += 1
                    stack.enter_context(service.client_environment())
                def rotate(has_more):
                    stack.close()
                    if has_more:
                        start_service()
                start_service()
                return runtime.evaluate(evaluation_config, directory / 'evaluation',
                                        on_session_unusable=rotate)
        evaluation = journal.step(prefix + '_evaluate', evaluation_config, evaluate)
        decision = journal.step(prefix + '_accept', {'evaluation': evaluation,
                                'criteria': config['acceptance'], 'artifact': artifact},
                                lambda: {**qualify(evaluation['metrics'], config['acceptance']),
                                         'artifact': artifact})
        counts = {}
        for item, report, entry in zip(plan['collection'], reports, entries):
            task = item['config']['task']['id']
            count = counts.setdefault(task, {'episodes': 0, 'samples': 0, 'ticks': 0,
                                             'control_wall_seconds': 0, 'outcomes': {}})
            count['episodes'] += 1
            count['samples'] += entry['samples']
            realtime = report.get('realtime', {})
            count['ticks'] += realtime.get('ticks', 0)
            count['control_wall_seconds'] += realtime.get('control_wall_seconds', 0)
            status = report.get('task_outcome', {}).get('status', report.get('status', 'unknown'))
            count['outcomes'][status] = count['outcomes'].get(status, 0) + 1
        exposures = {}
        for path in sorted((directory / 'training' / 'exposure').glob('*.json')):
            for task, values in read_json(path)['tasks'].items():
                total = exposures.setdefault(task, {'samples': 0, 'supervised_tokens': 0})
                for key in total:
                    total[key] += values[key]
        metrics_path = directory / 'training' / 'training_metrics.json'
        result = {'round': round_id, 'input_model': model, 'candidate': artifact,
                  'decision': decision, 'collection': counts,
                  'dataset': {'samples': dataset['samples'], 'counts': dataset['counts'],
                              'dataset_digest': dataset['dataset_digest']},
                  'training_exposure': exposures,
                  'training_metrics': read_json(metrics_path) if metrics_path.exists() else None,
                  'evaluation': evaluation, 'organization_cost': plan.get('organization_cost'),
                  'collection_s2_calls': sum(r.get('coordination', {}).get('calls', 0) for r in reports)}
        freeze(directory / 'result.json', result)
        history.append(result)
        if not decision['accepted']:
            status = {'status': 'rejected', 'rounds': history, 'current_model': model}
            write_json(root / 'status.json', status)
            return status
        model = candidate
        write_json(root / 'current_model.json', {'model': model, 'round': round_id,
                                               'artifact': artifact})
    result = {'status': 'completed', 'rounds': history, 'current_model': model}
    write_json(root / 'status.json', result)
    return result
