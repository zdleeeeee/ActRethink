"""Outcome-filtered self imitation and append-only, portable experience storage."""
import copy
import hashlib
import json
import random
from pathlib import Path
from ..datasets import validate_sample
from ..storage import digest, freeze, read_json, rows, within, write_json


def copy_sample(sample, source, destination):
    result = copy.deepcopy(sample)
    images = []
    for relative in result['images']:
        raw = within(source, relative).read_bytes()
        name = 'images/' + hashlib.sha256(raw).hexdigest() + Path(relative).suffix
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_bytes(raw)
        images.append(name)
    result['images'] = images
    validate_sample(result, destination)
    return result


def save_samples(destination, samples):
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / 'samples.jsonl').open('w', encoding='utf-8') as stream:
        for sample in samples:
            stream.write(json.dumps(sample, ensure_ascii=False) + '\n')


def verify_snapshot(samples, root):
    for sample in samples:
        validate_sample(sample, root)
        for relative in sample['images']:
            path = within(root, relative)
            if hashlib.sha256(path.read_bytes()).hexdigest() != path.stem:
                raise ValueError('snapshot image content changed')


class SuccessSelector:
    """Success is an outcome filter, not an assertion that every action is optimal."""
    revision = 'outcome-self-imitation-v1'

    def select(self, episode, group):
        from ..rollouts import legacy_imports
        legacy_imports()
        from eval.minecraft.actions import parse_minecraft_output
        episode = Path(episode)
        report = read_json(episode / 'report.json')
        outcome = report.get('task_outcome', {})
        if (report.get('status') != 'completed' or outcome.get('status') != 'passed'
                or outcome.get('evaluation', {}).get('success') is not True):
            return [], {'reason': 'not_known_success', 'kept': 0}
        if not (episode / 'execution.jsonl').exists():
            return [], {'reason': 'no_executed_actions', 'kept': 0}
        samples, rejected = [], 0
        for record in rows(episode / 'execution.jsonl'):
            if 'event' in record or 'observation_index' not in record:
                continue
            if (record.get('execution_status') != 'executed' or record.get('error_phase')
                    or record.get('fallback') or record.get('adapter', {}).get('executed_ticks') != 4
                    or not record.get('context_verified')):
                rejected += 1
                continue
            target = record.get('raw_output', '')
            try:
                parse_minecraft_output(target, 'v2')
                # Keep the actual thought as causal context; supervise actions only.
                if target.count('<|action_start|>') != 1 or target.count('<|action_end|>') != 1:
                    raise ValueError('ambiguous action span')
                sample = {'messages': copy.deepcopy(record['training_messages']) +
                          [{'role': 'assistant', 'content': target}],
                          'images': list(record['training_images']),
                          'target_message': len(record['training_messages']),
                          'loss_mode': 'action_only', 'game': 'minecraft',
                          'channel': read_json(episode / 'config.json')['task']['id'],
                          'source': {'group': group, 'episode': str(episode.resolve()),
                                     'observation_index': record['observation_index'],
                                     'instruction': record['instruction'],
                                     'selection_revision': self.revision}}
                validate_sample(sample, episode)
            except (ValueError, KeyError, TypeError):
                rejected += 1
                continue
            samples.append(sample)
        return samples, {'kept': len(samples), 'rejected': rejected, 'revision': self.revision}


class ExperienceStore:
    """One immutable object per episode provenance; caller holds the run lock."""
    def __init__(self, root):
        self.root = Path(root)

    def add(self, episode, task, round_id, group, selector):
        episode = Path(episode)
        provenance = {'episode': str(episode.resolve()), 'task': task, 'round': round_id,
                      'group': group, 'selector': selector.revision,
                      'config': digest(read_json(episode / 'config.json')),
                      'report': digest(read_json(episode / 'report.json')),
                      'execution': (hashlib.sha256((episode / 'execution.jsonl').read_bytes()).hexdigest()
                                    if (episode / 'execution.jsonl').exists() else None)}
        key = digest(provenance)
        for existing in self.entries():
            old = existing['provenance']
            if (old['episode'] == provenance['episode'] and old['selector'] == provenance['selector']
                    and old != provenance):
                raise ValueError('previously ingested episode provenance changed')
        target = self.root / key
        if (target / 'entry.json').exists():
            saved = read_json(target / 'entry.json')
            if saved['provenance'] != provenance:
                raise ValueError('experience provenance differs')
            return saved
        if target.exists():
            raise RuntimeError('incomplete experience entry requires reconciliation')
        samples, selection = selector.select(episode, group)
        copied = [copy_sample(s, episode, target) for s in samples]
        save_samples(target, copied)
        entry = {'id': key, 'provenance': provenance, 'selection': selection,
                 'samples': len(copied), 'dataset_digest': digest(copied)}
        freeze(target / 'entry.json', entry)
        return entry

    def entries(self):
        entries = []
        if self.root.exists():
            for directory in sorted(self.root.iterdir()):
                if not (directory / 'entry.json').is_file():
                    raise RuntimeError('incomplete experience entry')
                entry = read_json(directory / 'entry.json')
                samples = list(rows(directory / 'samples.jsonl'))
                if digest(samples) != entry['dataset_digest']:
                    raise ValueError('experience content changed')
                verify_snapshot(samples, directory)
                entries.append(entry)
        return entries

    def materialize(self, plan, round_id, output, forbidden_groups):
        output = Path(output)
        if output.exists():
            raise FileExistsError(output)
        entries = self.entries()
        pools = {}
        for entry in entries:
            p = entry['provenance']
            if p['group'] in forbidden_groups:
                raise ValueError('held-out scene group in experience store')
            if p['round'] > round_id:
                continue
            source = 'current' if p['round'] == round_id else 'history'
            pool = pools.setdefault((p['task'], source), [])
            for index, sample in enumerate(rows(self.root / entry['id'] / 'samples.jsonl')):
                pool.append((entry['id'], index, sample))
        rng = random.Random(plan['seed'])
        chosen, counts, shortages = [], [], []
        for quota in plan['quotas']:
            pool = pools.get((quota['task'], quota['source']), [])
            count = quota['samples']
            if count and (not pool or (not quota['replacement'] and len(pool) < count)):
                shortages.append({**quota, 'available': len(pool)})
                continue
            draws = (rng.choices(pool, k=count) if quota['replacement'] and count else
                     rng.sample(pool, count))
            chosen.extend(draws)
            counts.append({**quota, 'available': len(pool)})
        if shortages:
            write_json(output / 'shortages.json', shortages)
            raise ValueError('insufficient samples; inspect shortages.json; no quota redistribution')
        if not chosen:
            raise ValueError('empty training allocation')
        rng.shuffle(chosen)
        samples = [copy_sample(s, self.root / key, output) for key, _, s in chosen]
        save_samples(output, samples)
        manifest = {'round': round_id, 'plan': plan, 'counts': counts,
                    'draws': [{'entry': k, 'index': i} for k, i, _ in chosen],
                    'samples': len(samples), 'dataset_digest': digest(samples)}
        freeze(output / 'manifest.json', manifest)
        return {'file': str((output / 'samples.jsonl').resolve()), **manifest}
