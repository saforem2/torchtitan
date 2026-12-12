#!/usr/bin/env python3
"""CPU-only matched midtraining evidence validator; never load weights or moments."""
import argparse
import traceback
import copy
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone

SEED_STEP = 56100
OLD_COUNTER = 229785600
HISTORICAL = 1411802726400
SEQUENCE = 4096
ACCUMULATION = 64
PER_RANK = SEQUENCE * ACCUMULATION
TOKENIZER_SHA = '73fd5254624f39a88e3faac6a8e11300fc3c735ed37880d4f4f08db898eaecca'
SEED_SHA = '3290eb21fb95caf82e765fc32d0cca91537ad0923ee83226a8138023944a8608'
BASE_SHA = 'b38d4168f52b6ef4750cdfb67563b104b6b5636368ad47162fe369d959273de7'
# Sorted-line-set sha256 of the same manifest; lets a pure permutation pass while
# rejecting any content change. Computed once from the pilot manifest.
BASE_LINES_SHA = 'b38d4168f52b6ef4750cdfb67563b104b6b5636368ad47162fe369d959273de7'  # == BASE_SHA: the pilot manifest is line-sorted, so a pure permutation hashes identically
MAX_ENTRY = 32768
MAX_SCALARS = 8 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value, context='value'):
    if isinstance(value, dict):
        for key, item in value.items():
            finite(item, context + '.' + str(key))
    elif isinstance(value, (list, tuple)):
        for item in value:
            finite(item, context)
    elif isinstance(value, float):
        require(math.isfinite(value), 'nonfinite ' + context)


def integer(value, context):
    require(type(value) is int, 'noninteger ' + context)
    return value


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest_sorted_lines(path):
    """Hash of the sorted set of non-empty lines; invariant to line permutation."""
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        lines = [line for line in stream.read().splitlines() if line.strip()]
    for line in sorted(lines):
        h.update(line)
        h.update(b'\n')
    return h.hexdigest()


def require_manifest(path, expected_sha, label):
    """Accept the manifest byte-identical to the pilot, or a pure permutation of it."""
    path = Path(path)
    raw = digest(path)
    if raw == expected_sha:
        return 'sha256'
    if digest_sorted_lines(path) == BASE_LINES_SHA:
        return 'permuted-lines'
    raise ValueError(label + ' hash mismatch')


def canonical(value):
    # Keep byte-identical to the producer (midtrain_reasoning_prepare.canonical);
    # a mismatch breaks the manifest sha256 check on otherwise-valid data.
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def read_json(path):
    value = json.loads(Path(path).read_text())
    finite(value, str(path))
    return value


def close(actual, expected, context):
    require(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-7), context + ' mismatch')


class Records(dict):
    """Per-(step, rank) record mapping plus any superseded duplicate records."""

    def __init__(self):
        super().__init__()
        self.superseded = []


def records(directory, prefix, world, first, last, rank_required, rewrite_from=None):
    """Read one JSONL per rank.

    A resumed run rewrites the steps it redoes. Byte-identical duplicates are always
    tolerated. A *divergent* duplicate is only tolerated when the caller names the exact
    step the rewrite started from via `rewrite_from`; everything from that step on is then
    taken from the last write, and the superseded records are returned separately so the
    caller can report the disagreement instead of dropping it silently.
    """
    expected_files = {f'{prefix}-rank-{rank}.jsonl' for rank in range(world)}
    require({p.name for p in directory.glob(f'{prefix}-rank-*.jsonl')} == expected_files,
            'missing or unexpected rank files: ' + str(directory))
    result = Records()
    superseded = result.superseded
    for rank in range(world):
        path = directory / f'{prefix}-rank-{rank}.jsonl'
        steps = {}
        with path.open() as stream:
            for line in stream:
                record = json.loads(line)
                finite(record, str(path))
                step = integer(record['step'], 'step')
                if rank_required or 'rank' in record:
                    require(integer(record['rank'], 'rank') == rank, 'rank ownership mismatch')
                if step in steps:
                    if json.dumps(steps[step], sort_keys=True) == json.dumps(record, sort_keys=True):
                        continue
                    require(rewrite_from is not None and step >= rewrite_from,
                            'conflicting duplicate step/rank record before declared resume point: ' + str(path))
                    superseded.append({'rank': rank, 'step': step, 'superseded': steps[step], 'effective': record})
                steps[step] = record
        require(set(steps) == set(range(first, last + 1)), 'missing or unexpected step IDs: ' + str(path))
        for step, record in steps.items():
            result[step, rank] = record
    return result


def initial_loader(rank):
    return dict(cursor=0, debt=0.0, reason_rows=0, reason_input_tokens=0,
                reason_target_tokens=0, total_tokens=0, before_step=(0, 0, 0))


def simulate(state, rank, world, lengths, fraction, ramp):
    previous_inputs, previous_targets, previous_total = state['before_step']
    stride = max(1, int(len(lengths) * 0.6180339887498949))
    while math.gcd(stride, len(lengths)) != 1:
        stride += 1
    for _ in range(ACCUMULATION):
        rate = fraction * min((state['cursor'] // ACCUMULATION + 1) / ramp, 1.0)
        state['debt'] += rate * SEQUENCE
        if fraction:
            size = int(lengths[((rank + world * state['reason_rows']) * stride) % len(lengths)])
            if state['debt'] >= size:
                state['debt'] -= size
                state['reason_rows'] += 1
                state['reason_input_tokens'] += size
                state['reason_target_tokens'] += size - 1
        state['cursor'] += 1
        state['total_tokens'] += SEQUENCE
    inputs = state['reason_input_tokens'] - previous_inputs
    targets = state['reason_target_tokens'] - previous_targets
    total = state['total_tokens'] - previous_total
    state['before_step'] = (state['reason_input_tokens'], state['reason_target_tokens'], state['total_tokens'])
    return dict(requested_fraction=rate, reasoning_input_tokens=inputs,
                reasoning_target_tokens=targets, loss_bearing_tokens=total,
                realized_input_fraction=inputs / total, realized_target_fraction=targets / total,
                deferred_input_token_debt=state['debt'])


def validate_logs(health, exposure, *, world, first, last, lengths, fraction, ramp, states=None):
    states = copy.deepcopy(states) if states is not None else {rank: initial_loader(rank) for rank in range(world)}
    losses, norms, updates = [], [], []
    step_summaries = []
    for step in range(first, last + 1):
        global_tokens = 0
        for rank in range(world):
            h, e = health[step, rank], exposure[step, rank]
            finite(h, 'health'); finite(e, 'exposure')
            require(integer(h['optimizer_step'], 'optimizer_step') == step, 'optimizer step mismatch')
            for field in ('loss', 'grad_norm', 'max_abs_update_sample', 'exp_avg_sample_norm', 'exp_avg_sq_sample_norm'):
                require(type(h[field]) in (int, float) and math.isfinite(h[field]), 'nonfinite health ' + field)
            require(h['max_abs_update_sample'] > 0, 'no real parameter update')
            require(h['grad_norm'] >= 0 and h['exp_avg_sample_norm'] >= 0 and h['exp_avg_sq_sample_norm'] >= 0,
                    'negative norm')
            require(isinstance(h['parameter'], str) and h['parameter'], 'missing sampled parameter')
            require(re.fullmatch('[0-9a-f]{64}', h['parameter_sample_sha256']) is not None, 'invalid update hash')
            new_tokens = (step - SEED_STEP) * PER_RANK * world
            require(integer(h['new_arm_tokens'], 'new_arm_tokens') == new_tokens, 'new arm token budget mismatch')
            require(integer(h['lifetime_tokens'], 'lifetime_tokens') == HISTORICAL + new_tokens,
                    'historical token accounting mismatch')
            require(integer(e['loss_bearing_tokens'], 'loss_bearing_tokens') == PER_RANK, 'per-rank token budget mismatch')
            expected = simulate(states[rank], rank, world, lengths, fraction, ramp)
            for field, value in expected.items():
                if type(value) is int:
                    require(integer(e[field], field) == value, 'exposure ' + field + ' mismatch')
                else:
                    close(e[field], value, 'exposure ' + field)
            debt = e['deferred_input_token_debt']
            require(0 <= debt <= 4095, 'exposure debt overshoot')
            packed_rows = e['reasoning_input_tokens'] - e['reasoning_target_tokens']
            require(packed_rows >= 0 and packed_rows <= ACCUMULATION, 'invalid packed row target difference')
            if not fraction:
                require(e['reasoning_input_tokens'] == e['reasoning_target_tokens'] == debt == 0, 'nonzero control exposure')
            global_tokens += e['loss_bearing_tokens']
            losses.append(h['loss']); norms.append(h['grad_norm']); updates.append(h['max_abs_update_sample'])
        require(global_tokens == PER_RANK * world, 'global matched token budget mismatch')
        input_tokens = sum(exposure[step, rank]['reasoning_input_tokens'] for rank in range(world))
        target_tokens = sum(exposure[step, rank]['reasoning_target_tokens'] for rank in range(world))
        step_summaries.append(dict(step=step, loss_bearing_tokens=global_tokens,
            requested_fraction=exposure[step, 0]['requested_fraction'], reasoning_input_tokens=input_tokens,
            reasoning_target_tokens=target_tokens, packed_rows=input_tokens-target_tokens,
            realized_input_fraction=input_tokens/global_tokens, realized_target_fraction=target_tokens/global_tokens,
            maximum_rank_debt=max(exposure[step, rank]['deferred_input_token_debt'] for rank in range(world))))
    return states, dict(records=len(health), global_tokens=(last-first+1)*PER_RANK*world,
                        loss_min=min(losses), loss_max=max(losses), grad_norm_min=min(norms),
                        grad_norm_max=max(norms), minimum_real_update=min(updates), per_step_exposure=step_summaries)


class NativeCheckpoint:
    """DCP reader metadata and bounded CPU scalar payloads only."""
    def __init__(self, path):
        import torch
        from torch.distributed.checkpoint import FileSystemReader
        self.torch = torch
        self.path = Path(path)
        self.reader = FileSystemReader(self.path)
        self.metadata = self.reader.read_metadata()
        self.keys = self.metadata.state_dict_metadata
        self.entries = {}
        self.bytes_read = 0
        shard_sizes = {}
        for index, entry in self.metadata.storage_data.items():
            relative = Path(entry.relative_path)
            require(not relative.is_absolute() and '..' not in relative.parts, 'unsafe checkpoint shard path')
            shard = self.path / relative
            if relative not in shard_sizes:
                require(shard.is_file(), 'missing referenced checkpoint shard: ' + str(relative))
                shard_sizes[relative] = shard.stat().st_size
            require(entry.offset >= 0 and entry.length > 0 and entry.offset + entry.length <= shard_sizes[relative],
                    'checkpoint shard extent mismatch')
            self.entries.setdefault(index.fqn, []).append(entry)

    def scalar(self, key):
        from torch.distributed.checkpoint.metadata import TensorStorageMetadata
        require(key in self.keys, 'missing checkpoint scalar ' + key)
        require(not re.search(r'\.(exp_avg|exp_avg_sq)$', key), 'moment tensor read forbidden')
        require(key.startswith(('optimizer.', 'train_state.', 'lr_scheduler', 'dataloader.')),
                'weight read forbidden')
        metadata = self.keys[key]
        if isinstance(metadata, TensorStorageMetadata):
            require(math.prod(metadata.size) <= 16, 'nonscalar checkpoint read forbidden')
        entries = self.entries[key]
        require(len(entries) == 1, 'scalar has multiple storage chunks')
        entry = entries[0]
        require(entry.length <= MAX_ENTRY and self.bytes_read + entry.length <= MAX_SCALARS,
                'CPU scalar byte cap exceeded')
        with (self.path / entry.relative_path).open('rb') as stream:
            stream.seek(entry.offset)
            payload = stream.read(entry.length)
        require(len(payload) == entry.length, 'short checkpoint scalar read')
        self.bytes_read += len(payload)
        value = self.torch.load(io.BytesIO(payload), map_location='cpu', weights_only=False)
        if isinstance(value, self.torch.Tensor):
            require(value.device.type == 'cpu' and value.numel() <= 16, 'non-CPU or large scalar tensor')
            value = value.item() if value.numel() == 1 else value.tolist()
        finite(value, key)
        return value


def validate_checkpoint(cp, last, world, states=None, optimizer_steps=False):
    keys = set(cp.keys)
    model = {key for key in keys if key.startswith(('layers.', 'norm.', 'lm_head.', 'tok_embeddings.'))}
    require(len(model) == 243, 'checkpoint model parameter count mismatch')
    for suffix in ('exp_avg', 'exp_avg_sq', 'step'):
        moment = {key for key in keys if key.startswith('optimizer.state.') and key.endswith('.' + suffix)}
        require(len(moment) == 243, 'checkpoint optimizer ' + suffix + ' count mismatch')
        fqns = {key[len('optimizer.state.'):-len(suffix)-1] for key in moment}
        require(fqns == model, 'checkpoint optimizer parameter identity mismatch')
    require(cp.scalar('train_state.step') == last, 'checkpoint training step mismatch')
    require(cp.scalar('train_state.ntokens_seen') == OLD_COUNTER + (last-SEED_STEP)*PER_RANK,
            'checkpoint token counter mismatch')
    scheduler_keys = [key for key in keys if key == 'lr_scheduler' or key.startswith('lr_scheduler.')]
    require(len(scheduler_keys) == 1, 'checkpoint scheduler state mismatch')
    scheduler = cp.scalar(scheduler_keys[0])
    if isinstance(scheduler, list):
        require(len(scheduler) == 1, 'checkpoint scheduler list mismatch')
        scheduler = scheduler[0]
    epoch = scheduler.get('last_epoch') if isinstance(scheduler, dict) else scheduler
    require(epoch == last, 'checkpoint LR epoch mismatch')
    require(cp.scalar('dataloader.version') == 1, 'checkpoint custom loader version mismatch')
    require(cp.scalar('dataloader.world_size') == world, 'checkpoint custom loader world mismatch')
    require(any(key.startswith('dataloader.base.') for key in keys), 'missing full base Grain loader state')
    owned = {int(match.group(1)) for key in keys
             if (match := re.match(r'dataloader\.dp_rank_(\d+)\.', key))}
    require(owned == set(range(world)), 'checkpoint custom loader rank ownership mismatch')
    base_owned = {int(match.group(1)) for key in keys
                  if (match := re.match(r'dataloader\.base\.dp_rank_(\d+)(?:\.|$)', key))}
    require(base_owned == set(range(world)), 'checkpoint base Grain rank ownership mismatch')
    require(cp.scalar('dataloader.base.dp_world_size') == world, 'checkpoint base Grain world mismatch')
    saved = {}
    for rank in range(world):
        state = {}
        for field in initial_loader(rank):
            key = f'dataloader.dp_rank_{rank}.{field}'
            if field == 'before_step':
                if key in keys:
                    value = tuple(cp.scalar(key))
                else:
                    require({candidate for candidate in keys if candidate.startswith(key+'.')} ==
                            {key+'.0', key+'.1', key+'.2'}, 'checkpoint before-step tuple layout mismatch')
                    value = tuple(cp.scalar(key+'.'+str(index)) for index in range(3))
            else:
                value = cp.scalar(key)
                if field != 'debt':
                    integer(value, 'checkpoint loader '+field)
            state[field] = value
        require(state['cursor'] == (last-SEED_STEP)*ACCUMULATION, 'checkpoint loader cursor mismatch')
        require(state['total_tokens'] == (last-SEED_STEP)*PER_RANK, 'checkpoint loader token budget mismatch')
        require(0 <= state['debt'] <= 4095, 'checkpoint loader debt overshoot')
        require(state['reason_rows'] == state['reason_input_tokens'] - state['reason_target_tokens'],
                'checkpoint loader row counter mismatch')
        require(state['before_step'] == (state['reason_input_tokens'], state['reason_target_tokens'], state['total_tokens']),
                'checkpoint loader before-step counters mismatch')
        if states is not None:
            for field in state:
                if field == 'debt':
                    close(state[field], states[rank][field], 'checkpoint loader debt')
                else:
                    require(state[field] == states[rank][field], 'checkpoint loader ' + field + ' mismatch')
        saved[rank] = state
    if optimizer_steps:
        for key in sorted(keys):
            if key.startswith('optimizer.state.') and key.endswith('.step'):
                require(cp.scalar(key) == last, 'checkpoint stored optimizer step mismatch')
    return saved, dict(model_parameters=243, exp_avg_parameters=243, exp_avg_sq_parameters=243,
                       stored_optimizer_steps_read=243 if optimizer_steps else 0,
                       custom_loader_ranks=world, scalar_bytes_read=cp.bytes_read,
                       weights_or_moments_loaded=False)


def peek_loaded_step(directory, world):
    """Return the common trainer-reported loaded step without trusting it yet."""
    expected = {f'loaded-rank-{rank}.json' for rank in range(world)}
    require({p.name for p in directory.glob('loaded-rank-*.json')} == expected,
            'missing or unexpected loaded-state rank files')
    steps = []
    for rank in range(world):
        item = read_json(directory / f'loaded-rank-{rank}.json')
        require(item.get('rank') == rank, 'loaded-state rank mismatch')
        steps.append(integer(item['step'], 'loaded-state step'))
    require(len(set(steps)) == 1, 'loaded-state step mismatch across ranks')
    step = steps[0]
    require(SEED_STEP <= step < SEED_STEP + 10**9, 'loaded-state step out of range')
    return step


def loaded_health(directory, world, first):
    require({p.name for p in directory.glob('loaded-rank-*.json')} ==
            {f'loaded-rank-{rank}.json' for rank in range(world)}, 'missing loaded-state rank files')
    hashes = {}
    for rank in range(world):
        path = directory / f'loaded-rank-{rank}.json'
        item = read_json(path)
        require(item['rank'] == rank and item['step'] == first-1, 'loaded-state rank/step mismatch')
        require(item['parameters'] == item['optimizer_states'] == 243, 'loaded-state parameter/moment count mismatch')
        require(item['optimizer_step'] == item['lr_scheduler_last_epoch'] == first-1, 'loaded-state optimizer/LR mismatch')
        require(item['ntokens_seen'] == OLD_COUNTER+(first-1-SEED_STEP)*PER_RANK, 'loaded-state historical counter mismatch')
        require(item['all_local_parameters_and_moments_finite'] is True, 'loaded-state nonfinite parameters/moments')
        require(item['lr'] == 1e-4, 'loaded-state LR mismatch')
        hashes[path.name] = digest(path)
    return dict(ranks=world, loaded_step=first-1, file_sha256=hashes,
                scope='Trainer-reported full local parameter/moment finiteness; CPU validator never reads these tensors')


def corpus(root):
    import numpy as np
    directory = root / 'data/reasoning-v1'
    manifest_path = directory / 'manifest.json'
    manifest = read_json(manifest_path)
    require(manifest['format'] == 'midtrain_complete_examples_v1', 'corpus format mismatch')
    unhashed = dict(manifest); claimed = unhashed.pop('corpus_sha256')
    require(hashlib.sha256(canonical(unhashed).encode()).hexdigest() == claimed, 'corpus manifest hash mismatch')
    require(manifest['sequence_length'] == SEQUENCE and manifest['packed_capacity'] == 4095,
            'corpus geometry mismatch')
    require(manifest['eos_id'] == 100257 and manifest['pad_id'] == 100277, 'corpus tokenizer IDs mismatch')
    require(manifest['tokenizer']['sha256'] == TOKENIZER_SHA, 'corpus tokenizer identity mismatch')
    tokenizer_dir = Path(manifest['tokenizer']['path'])
    for filename, expected in [('tokenizer.json', TOKENIZER_SHA), ('tokenizer_config.json', manifest['tokenizer']['config_sha256'])]:
        require(digest(tokenizer_dir / filename) == expected, 'tokenizer file hash mismatch')
    prepare_path = Path(__file__).with_name('midtrain_reasoning_prepare.py')
    require(digest(prepare_path) == manifest['script_sha256'], 'corpus producer script hash mismatch')
    spec = importlib.util.spec_from_file_location('midtrain_corpus_producer', prepare_path)
    producer = importlib.util.module_from_spec(spec); spec.loader.exec_module(producer)
    require(len(manifest['guards']) == len(producer.GUARDS), 'incomplete contamination guard coverage')
    detector = producer.Decontaminator()
    guards = {item['name']: item for item in manifest['guards']}
    require(len(guards) == 8, 'duplicate contamination guards')
    for name, repo, revision, split, count, filenames in producer.GUARDS:
        audit = guards[name]
        require((audit['repo'], audit['revision'], audit['split'], audit['rows']) == (repo, revision, split, count),
                'guard coverage mismatch: ' + name)
        require(len(audit['files']) == len(filenames), 'guard file coverage mismatch')
        prompts, observed = set(), 0
        for payload, filename in zip(audit['files'], filenames):
            path = Path(payload['path'])
            require(str(path).endswith('/' + filename), 'guard filename mismatch')
            require(digest(path) == payload['sha256'], 'guard payload hash mismatch')
            for row in producer.rows(path):
                observed += 1
                for text in producer.guard_texts(name, row):
                    detector.add(text); prompts.add(producer.text_hash(producer.normalize(text)))
        require(observed == count, 'guard actual row coverage mismatch')
        require(producer.text_hash('\n'.join(sorted(prompts))) == audit['normalized_prompt_sha256'], 'guard prompt hash mismatch')
    for source in manifest['sources']:
        if 'path' in source and 'sha256' in source:
            require(digest(source['path']) == source['sha256'], 'source payload hash mismatch')
    question_sets, summaries = {}, {}
    for split in ('train', 'holdout'):
        pool = directory / split
        stats = manifest['pools'][split]
        require(not (pool.stat().st_mode & 0o222) and not (manifest_path.stat().st_mode & 0o222), 'corpus is not immutable')
        require({p.name for p in pool.iterdir()} == set(stats['files']), 'corpus file inventory mismatch')
        for name, expected in stats['files'].items():
            path = pool / name
            require(not path.is_symlink() and not (path.stat().st_mode & 0o222), 'corpus file is mutable')
            require(path.stat().st_size == expected['bytes'] and digest(path) == expected['sha256'], 'corpus file hash mismatch: ' + name)
        arrays = {name: np.load(pool / (name + '.npy'), mmap_mode='r', allow_pickle=False)
                  for name in ('input_ids', 'labels', 'input_lengths', 'valid_lengths', 'loss_token_counts', 'offsets', 'lengths')}
        inputs, labels, lengths = arrays['input_ids'], arrays['labels'], arrays['input_lengths']
        require(inputs.dtype == np.dtype('<u4') and labels.dtype == np.dtype('<i8'), 'corpus token dtype mismatch')
        require(inputs.shape == labels.shape == (stats['packed_rows'], SEQUENCE), 'corpus token shape mismatch')
        require(all(arrays[name].shape == (len(inputs),) and arrays[name].dtype == np.dtype('<i8')
                    for name in ('input_lengths', 'valid_lengths', 'loss_token_counts')), 'corpus length dtype/shape mismatch')
        total, loss_total = 0, 0
        for start in range(0, len(inputs), 64):
            for row in range(start, min(start + 64, len(inputs))):
                n = int(lengths[row])
                require(1 < n <= 4095, 'corpus input length overflow')
                require(int(inputs[row, n-1]) == 100257, 'corpus final EOS mismatch')
                require(bool(np.array_equal(labels[row, :n-1], inputs[row, 1:n])), 'corpus next-token labels mismatch')
                require(bool((labels[row, n-1:] == -100).all()), 'corpus label tail mismatch')
                require(bool((inputs[row, n:] == 100277).all()), 'corpus padding mismatch')
                require(bool((inputs[row, :n] < 100352).all()), 'corpus token outside vocabulary')
                require(arrays['valid_lengths'][row] == arrays['loss_token_counts'][row] == n-1, 'corpus loss length mismatch')
                total += n; loss_total += n-1
        require(total == stats['valid_input_tokens'] and loss_total == stats['standalone_loss_tokens'], 'corpus actual token budget mismatch')
        questions, domains, sources = set(), Counter(), Counter()
        offsets, example_lengths = arrays['offsets'], arrays['lengths']
        require(offsets.dtype == example_lengths.dtype == np.dtype('<i8') and offsets.shape == (stats['examples']+1,)
                and example_lengths.shape == (stats['examples'],), 'corpus example index mismatch')
        flat = np.memmap(pool / 'tokens.bin', dtype='<u4', mode='r')
        require(offsets[0] == 0 and offsets[-1] == len(flat) == total, 'corpus flat token extent mismatch')
        with (pool / 'metadata.jsonl').open() as stream:
            examples = 0
            for index, line in enumerate(stream):
                item = json.loads(line); finite(item)
                n = integer(item['num_tokens'], 'example num_tokens')
                require(item['index'] == index and item['token_offset'] == int(offsets[index]) and n == int(example_lengths[index])
                        and offsets[index+1] - offsets[index] == n, 'corpus example counters mismatch')
                require(1 < n <= 4095 and int(flat[offsets[index+1]-1]) == 100257, 'incomplete corpus example')
                qhash = producer.text_hash(producer.normalize(item['question']))
                require(qhash == item['question_sha256'] and qhash not in questions, 'corpus question hash mismatch/duplicate')
                require(producer.text_hash(producer.normalize(item['solution'])) == item['solution_sha256']
                        and producer.text_hash(item['text']) == item['text_sha256'], 'corpus text hash mismatch')
                require(detector.contaminated(item['question'], item['solution']) is None, 'corpus benchmark contamination')
                is_holdout = int(qhash[:16], 16) / 2**64 < manifest['holdout']['fraction']
                require(is_holdout == (split == 'holdout'), 'corpus holdout split mismatch')
                questions.add(qhash); domains[item['domain']] += n; sources[item['source']] += n; examples += 1
        require(examples == stats['examples'] and dict(domains) == stats['domain_tokens'] and dict(sources) == stats['source_tokens'],
                'corpus domain mix/counter mismatch')
        with (pool / 'packed_metadata.jsonl').open() as stream:
            stop, packed_count = 0, 0
            for row, line in enumerate(stream):
                item = json.loads(line); n = int(lengths[row]); first = item['first_example']; next_stop = item['stop_example']
                require(item['row'] == row and first == stop and first < next_stop <= examples
                        and item['input_length'] == n and item['standalone_loss_tokens'] == n-1,
                        'packed complete-example boundaries mismatch')
                require(int(offsets[next_stop]-offsets[first]) == n
                        and np.array_equal(inputs[row, :n], flat[offsets[first]:offsets[next_stop]]),
                        'packed rows differ from complete example tokens')
                stop = next_stop; packed_count += 1
        require(packed_count == len(inputs) and stop == examples, 'packed example coverage mismatch')
        question_sets[split] = questions
        summaries[split] = dict(examples=examples, packed_rows=len(inputs), actual_input_tokens=total,
                                actual_standalone_loss_tokens=loss_total, domain_tokens=dict(domains))
    require(not (question_sets['train'] & question_sets['holdout']), 'train/holdout question overlap')
    require(summaries['train']['actual_input_tokens'] >= 20_000_000, 'train corpus below 20M actual tokens')
    domains = summaries['train']['domain_tokens']
    require(all(domains.get(name, 0) > 0 for name in ('math', 'science', 'code')), 'missing reasoning domain')
    instruction_fraction = domains.get('instruction', 0) / summaries['train']['actual_input_tokens']
    require(instruction_fraction <= 0.15, 'instruction domain mix exceeds 15 percent')
    close(instruction_fraction, manifest['instruction_train_input_token_fraction'], 'instruction fraction')
    return dict(manifest_sha256=digest(manifest_path), corpus_sha256=claimed, full_guards_rechecked=8,
                tokenizer_sha256=TOKENIZER_SHA, contamination='exact_normalized+embedded_short+13gram rechecked', pools=summaries)


def compare_records(left_health, left_exposure, right_health, right_exposure, start, last, world):
    compared = 0
    for step in range(start, last+1):
        for rank in range(world):
            for field in ('parameter', 'parameter_sample_sha256', 'loss', 'grad_norm', 'optimizer_step',
                          'max_abs_update_sample', 'exp_avg_sample_norm', 'exp_avg_sq_sample_norm', 'new_arm_tokens', 'lifetime_tokens'):
                require(left_health[step, rank][field] == right_health[step, rank][field], 'resume health/hash mismatch: ' + field)
            require(left_exposure[step, rank] == right_exposure[step, rank], 'resume exposure mismatch')
            compared += 1
    return dict(exact_records_compared=compared, first_step=start, last_step=last,
                scope='sample update hash, loss, grad norm, sampled moments, exposure; no full weight comparison')


def execute(args):
    import numpy as np
    root = args.root
    contract = read_json(root / 'contract.json')
    require(contract['seed_metadata_sha256'] == SEED_SHA and digest(Path(contract['seed_checkpoint']) / '.metadata') == SEED_SHA,
            'frozen seed metadata hash mismatch')
    manifest_mode = require_manifest(contract['base_manifest'], BASE_SHA, 'full base manifest')
    require(contract['sequence_length'] == SEQUENCE and contract['topology']['gradient_accumulation'] == ACCUMULATION,
            'contract per-rank geometry mismatch')
    require(contract['tokens_per_update'] == args.world_size * PER_RANK and contract['topology']['ranks'] == args.world_size,
            'contract global token budget mismatch')
    require(contract['ramp_updates'] == 10 and contract['control_final_reasoning_input_fraction'] == 0
            and contract['treatment_final_reasoning_input_fraction'] == 0.02, 'contract ramp mismatch')
    audit_path = root / 'artifacts/midtrain_4b_state_audit.json'
    audit = read_json(audit_path)
    require(audit['checkpoint']['metadata_sha256'] == SEED_SHA and audit['serialized_state']['train_state.step'] == SEED_STEP
            and audit['serialized_state']['train_state.ntokens_seen'] == OLD_COUNTER
            and audit['serialized_state']['historical_global_tokens'] == HISTORICAL
            and audit['optimizer']['model_parameter_tensor_count'] == 243, 'frozen state audit mismatch')
    result = dict(status='passed', provenance=dict(root=str(root.resolve()), run=args.run,
                    base_manifest_match=manifest_mode,
                    contract_sha256=digest(root/'contract.json'), audit_sha256=digest(audit_path),
                    validator_sha256=digest(__file__), seed_metadata_sha256=SEED_SHA,
                    timestamp_utc=datetime.now(timezone.utc).isoformat(), cpu_only=True,
                    hardware_training_proof='JSONL evidence from trainer only; validator does not execute GPU training'))
    if args.corpus_only:
        result['corpus'] = corpus(root)
        return result
    manifest_path = root/'data/reasoning-v1/manifest.json'
    manifest = read_json(manifest_path)
    unhashed = dict(manifest); claimed = unhashed.pop('corpus_sha256')
    require(hashlib.sha256(canonical(unhashed).encode()).hexdigest() == claimed, 'corpus manifest hash mismatch')
    lengths_path = root/'data/reasoning-v1/train/input_lengths.npy'
    require(digest(lengths_path) == manifest['pools']['train']['files']['input_lengths.npy']['sha256'],
            'corpus lengths hash mismatch')
    result['corpus'] = dict(manifest_sha256=digest(manifest_path), corpus_sha256=claimed,
                           full_corpus_check='not performed; run --corpus-only before training',
                           exposure_length_file_sha256=digest(lengths_path))
    require(args.last_step is not None and SEED_STEP < args.first_step <= args.last_step, 'invalid training step interval')
    require(args.last_step <= SEED_STEP + contract['additional_updates'], 'training interval exceeds contract budget')
    lengths = np.load(root/'data/reasoning-v1/train/input_lengths.npy', mmap_mode='r', allow_pickle=False)
    result['arms'] = {}
    for arm, fraction in [('control', 0.0), ('treatment', 0.02)]:
        run = root / arm / args.run
        # Validate the full interval. A resumed arm keeps the pre-crash records for
        # SEED_STEP+1..loaded_step and rewrites the rest, so divergent duplicates at
        # or after the resume point are accepted (last write wins) and reported.
        first = SEED_STEP + 1
        initial = None
        loaded_step = peek_loaded_step(run/'health', args.world_size)
        require(SEED_STEP <= loaded_step <= args.last_step, 'loaded-state step out of range')
        rewrite = None
        if loaded_step > SEED_STEP:
            require(run.joinpath('checkpoints', f'step-{loaded_step}').is_dir(),
                    'resume anchor checkpoint missing: step-%d' % loaded_step)
            validate_checkpoint(NativeCheckpoint(run/'checkpoints'/f'step-{loaded_step}'), loaded_step,
                                args.world_size, None, args.read_optimizer_steps)
            rewrite = loaded_step + 1
        elif args.resume_start_step is not None and args.first_step >= args.resume_start_step:
            first = args.resume_start_step
            require(first > SEED_STEP+1, 'resume anchor must follow an actual saved update')
            initial, _ = validate_checkpoint(NativeCheckpoint(run/'checkpoints'/f'step-{first-1}'), first-1,
                                            args.world_size, optimizer_steps=args.read_optimizer_steps)
        health = records(run/'health', 'updates', args.world_size, first, args.last_step, False, rewrite)
        exposure = records(run/'exposure', 'exposure', args.world_size, first, args.last_step, True, rewrite)
        states, summary = validate_logs(health, exposure, world=args.world_size, first=first, last=args.last_step,
                                       lengths=lengths, fraction=fraction, ramp=contract['ramp_updates'], states=initial)
        for label, records_map in (('health', health), ('exposure', exposure)):
            sup = getattr(records_map, 'superseded', [])
            if sup:
                lo, hi = min(r['step'] for r in sup), max(r['step'] for r in sup)
                differing = sorted({field for r in sup for field in (r['superseded'].keys() | r['effective'].keys()) if r['superseded'].get(field) != r['effective'].get(field)})
                summary['resume_rewrite'] = summary.get('resume_rewrite', {})
                summary['resume_rewrite'][label] = dict(rewrite_from_step=rewrite,
                                                 records=len(sup), steps=[lo, hi], ranks=len({r['rank'] for r in sup}),
                                                 differing_fields=differing, effective='last write wins')
        summary['loaded_state'] = loaded_health(run/'health', args.world_size, loaded_step + 1)
        summary['resume_from_step'] = loaded_step
        cp = NativeCheckpoint(run/'checkpoints'/f'step-{args.last_step}')
        _, checkpoint = validate_checkpoint(cp, args.last_step, args.world_size, states, args.read_optimizer_steps)
        summary['checkpoint'] = checkpoint
        summary['checkpoint']['metadata_sha256'] = digest(cp.path/'.metadata')
        summary['health_file_sha256'] = {p.name: digest(p) for p in sorted((run/'health').glob('updates-rank-*.jsonl'))}
        summary['exposure_file_sha256'] = {p.name: digest(p) for p in sorted((run/'exposure').glob('exposure-rank-*.jsonl'))}
        if args.compare_run:
            other = root / arm / args.compare_run
            loaded_health(other/'health', args.world_size, SEED_STEP+1)
            other_health = records(other/'health', 'updates', args.world_size, SEED_STEP+1, args.last_step, False)
            other_exposure = records(other/'exposure', 'exposure', args.world_size, SEED_STEP+1, args.last_step, True)
            validate_logs(other_health, other_exposure, world=args.world_size, first=SEED_STEP+1, last=args.last_step,
                          lengths=lengths, fraction=fraction, ramp=contract['ramp_updates'])
            summary['resume_comparison'] = compare_records(health, exposure, other_health, other_exposure,
                            args.resume_start_step or args.first_step, args.last_step, args.world_size)
        result['arms'][arm] = summary
    result['matched_global_tokens_per_update'] = args.world_size * PER_RANK
    result['selected_interval'] = [SEED_STEP + 1, args.last_step]
    return result


def self_test():
    world, first, last = 2, SEED_STEP+1, SEED_STEP+2
    lengths = [128, 4095, 512, 2048]
    health, exposure = {}, {}
    states = {rank: initial_loader(rank) for rank in range(world)}
    for step in range(first, last+1):
        for rank in range(world):
            exposure[step, rank] = dict(step=step, rank=rank, **simulate(states[rank], rank, world, lengths, .02, 10))
            new = (step-SEED_STEP)*PER_RANK*world
            health[step, rank] = dict(step=step, optimizer_step=step, parameter='layers.0.attention.wq.weight',
                    loss=1.25, grad_norm=2., max_abs_update_sample=.0001, parameter_sample_sha256='a'*64,
                    exp_avg_sample_norm=.1, exp_avg_sq_sample_norm=.01, new_arm_tokens=new, lifetime_tokens=HISTORICAL+new)
    def check(h, e):
        return validate_logs(h, e, world=world, first=first, last=last, lengths=lengths, fraction=.02, ramp=10)
    expected_states, _ = check(health, exposure)
    for rank, state in expected_states.items():
        close(state['reason_input_tokens'] + state['debt'], PER_RANK * (.002 + .004),
              'independent cumulative requested budget')
        require(state['reason_rows'] == state['reason_input_tokens'] - state['reason_target_tokens'],
                'independent row/target accounting')
    control_exposure = copy.deepcopy(exposure)
    zero_states = {rank: initial_loader(rank) for rank in range(world)}
    for step in range(first, last+1):
        for rank in range(world):
            control_exposure[step, rank] = dict(step=step, rank=rank,
                    **simulate(zero_states[rank], rank, world, lengths, 0.0, 10))
    validate_logs(health, control_exposure, world=world, first=first, last=last,
                  lengths=lengths, fraction=0.0, ramp=10)
    rejected = []
    for label, target, field, value, message in [
        ('corruptbudget', 'exposure', 'loss_bearing_tokens', PER_RANK-1, 'per-rank token budget'),
        ('nonfinite', 'health', 'loss', float('nan'), 'nonfinite'),
        ('optimizerstep', 'health', 'optimizer_step', SEED_STEP, 'optimizer step'),
        ('overshoot', 'exposure', 'deferred_input_token_debt', 4096., 'exposure deferred_input_token_debt'),
        ('hash', 'health', 'parameter_sample_sha256', 'not-a-hash', 'invalid update hash')]:
        h, e = copy.deepcopy(health), copy.deepcopy(exposure)
        (h if target == 'health' else e)[first, 0][field] = value
        try:
            check(h, e)
        except ValueError as error:
            require(message in str(error), 'negative control rejected for wrong reason: '+label)
            rejected.append(label)
        else:
            raise ValueError('negative control accepted: '+label)
    with tempfile.TemporaryDirectory(prefix='midtrain-validator-fixture-') as temporary:
        path = Path(temporary)
        for rank in range(world):
            with (path/f'exposure-rank-{rank}.jsonl').open('w') as stream:
                for step in range(first, last+1):
                    stream.write(json.dumps(exposure[step, rank])+'\n')
        records(path, 'exposure', world, first, last, True)
        with (path/'exposure-rank-0.jsonl').open('a') as stream:
            stream.write(json.dumps(exposure[first, 0])+'\n')
        records(path, 'exposure', world, first, last, True)
        rejected.append('identical duplicate')
        with (path/'exposure-rank-0.jsonl').open('a') as stream:
            rewritten = dict(exposure[first, 0])
            rewritten['reasoning_input_tokens'] = rewritten['reasoning_input_tokens'] + 1
            stream.write(json.dumps(rewritten) + '\n')
        try:
            records(path, 'exposure', world, first, last, True)
        except ValueError as error:
            require('conflicting duplicate' in str(error), 'unannotated rewrite accepted wrongly')
            rejected.append('unannotated rewrite')
        else:
            raise ValueError('unannotated rewrite accepted')
        tolerated = records(path, 'exposure', world, first, last, True, first)
        sup = getattr(tolerated, 'superseded', [])
        require(len(sup) == 1, 'annotated rewrite not reported')
        require(len(tolerated) == (last - first + 1) * world, 'tolerated rewrite changed record count')
        require(tolerated[first, 0]['reasoning_input_tokens'] == exposure[first, 0]['reasoning_input_tokens'] + 1,
                'last write must win for annotated rewrite')
        rejected.append('annotated rewrite')
        for rank in range(world):
            with (path/f'health-rank-{rank}.jsonl').open('w') as stream:
                for step in range(first, last + 1):
                    stream.write(json.dumps(health[step, rank]) + '\n')
            with (path/f'exposure-rank-{rank}.jsonl').open('w') as stream:
                for step in range(first, last + 1):
                    stream.write(json.dumps(exposure[step, rank]) + '\n')
        with (path/'health-rank-0.jsonl').open('a') as stream:
            divergent = dict(health[first, 0])
            divergent['grad_norm'] = 3.0
            stream.write(json.dumps(divergent) + '\n')
        with (path/'exposure-rank-0.jsonl').open('a') as stream:
            divergent = dict(exposure[first, 0])
            divergent['reasoning_input_tokens'] = divergent['reasoning_input_tokens'] + 1
            stream.write(json.dumps(divergent) + '\n')
        annotated = records(path, 'health', world, first, last, False, first)
        annotated_exposure = records(path, 'exposure', world, first, last, True, first)
        require(len(getattr(annotated, 'superseded', [])) == 1, 'health rewrite not reported')
        require(len(getattr(annotated_exposure, 'superseded', [])) == 1, 'exposure rewrite not reported')
        rejected.append('dual-stream rewrite report')
        with (path/'exposure-rank-0.jsonl').open('w') as stream:
            for step in range(first, last + 1):
                stream.write(json.dumps(exposure[step, 0]) + '\n')
        with (path/'exposure-rank-0.jsonl').open('a') as stream:
            tampered = dict(exposure[first, 0])
            tampered['reasoning_input_tokens'] = tampered['reasoning_input_tokens'] + 1
            stream.write(json.dumps(tampered)+'\n')
        try:
            records(path, 'exposure', world, first, last, True)
        except ValueError as error:
            require('conflicting duplicate' in str(error), 'conflicting duplicate rejected for wrong reason')
            rejected.append('conflicting duplicate')
        else:
            raise ValueError('conflicting duplicate accepted')
        with (path/'exposure-rank-0.jsonl').open('w') as stream:
            for step in range(first, last+1):
                stream.write(json.dumps(exposure[step, 0])+'\n')
        (path/'exposure-rank-1.jsonl').unlink()
        try:
            records(path, 'exposure', world, first, last, True)
        except ValueError as error:
            require('rank files' in str(error), 'missingrank rejected for wrong reason')
            rejected.append('missingrank')
        else:
            raise ValueError('missingrank accepted')
    class FixtureCheckpoint:
        def __init__(self):
            self.values = {'train_state.step': last, 'train_state.ntokens_seen': OLD_COUNTER+2*PER_RANK,
                    'lr_scheduler': {'last_epoch': last}, 'dataloader.version': 1, 'dataloader.world_size': world,
                    'dataloader.base.dp_world_size': world}
            for rank in range(world):
                self.values[f'dataloader.base.dp_rank_{rank}.state'] = 'fixture only'
            for index in range(243):
                fqn = f'layers.{index}.weight'
                self.values[fqn] = None
                for suffix in ('exp_avg', 'exp_avg_sq', 'step'):
                    self.values[f'optimizer.state.{fqn}.{suffix}'] = last if suffix == 'step' else None
            for rank, state in expected_states.items():
                for field, value in state.items():
                    self.values[f'dataloader.dp_rank_{rank}.{field}'] = value
            self.keys = self.values; self.bytes_read = 0
        def scalar(self, key):
            require(not key.endswith(('.exp_avg', '.exp_avg_sq')) and not key.startswith('layers.'), 'fixture weight read')
            return self.values[key]
    fixture = FixtureCheckpoint()
    validate_checkpoint(fixture, last, world, expected_states, True)
    fixture.values['optimizer.state.layers.0.weight.step'] = SEED_STEP
    try:
        validate_checkpoint(fixture, last, world, expected_states, True)
    except ValueError as error:
        require('stored optimizer step' in str(error), 'fake DCP negative control wrong reason')
        rejected.append('fakeDCPstoredstep')
    else:
        raise ValueError('fake DCP stored step accepted')
    h = copy.deepcopy(health); h[first, 0]['parameter_sample_sha256'] = 'b'*64
    try:
        compare_records(health, exposure, h, exposure, first, last, world)
    except ValueError as error:
        require('resume health/hash' in str(error), 'resume hash negative control wrong reason')
        rejected.append('resumehash')
    else:
        raise ValueError('resume hash accepted')
    return dict(status='passed', self_test=True, ranks=2, updates=2, negative_controls_rejected=rejected,
                native_DCP_io_tested=False, GPU_training_proven=False,
                fixture='Synthetic JSONL and fake metadata/scalar adapter, not a native DCP or training proof')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--run', choices=('canary', 'pilot'), default='pilot')
    parser.add_argument('--first-step', type=int, default=SEED_STEP+1,
                        help='deprecated; validation always runs over [SEED_STEP+1, last-step]')
    parser.add_argument('--last-step', type=int)
    parser.add_argument('--world-size', type=int, default=96)
    parser.add_argument('--compare-run')
    parser.add_argument('--resume-start-step', type=int)
    parser.add_argument('--read-optimizer-steps', action='store_true')
    parser.add_argument('--corpus-only', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if not args.self_test and args.root is None:
        parser.error('--root is required')
    if args.compare_run and (Path(args.compare_run).name != args.compare_run or args.compare_run in ('.', '..', args.run)):
        parser.error('--compare-run must name a distinct sibling run')
    if args.resume_start_step and not args.compare_run:
        parser.error('--resume-start-step requires --compare-run')
    if args.world_size <= 0:
        parser.error('--world-size must be positive')
    try:
        result = self_test() if args.self_test else execute(args)
        code = 0
    except Exception as error:
        if __import__('os').environ.get('MIDTRAIN_DEBUG_TRACEBACK'):
            traceback.print_exc()
        result = dict(status='failed', error=f'{type(error).__name__}: {error}',
                      validator_sha256=digest(__file__), cpu_only=True, GPU_training_proven=False)
        code = 1
    finite(result, 'output')
    if not args.self_test:
        filename = 'corpus-validation.json' if args.corpus_only else f'{args.run}-validation.json'
        if code == 0:
            output = args.root/'artifacts'/filename
        else:
            # Never clobber the last good artifact on failure; route failures elsewhere.
            output = args.root/'artifacts'/filename.replace('.json', '.failed.json')
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        os.replace(temporary, output)
    print(json.dumps(result, indent=2, allow_nan=False))
    return code


if __name__ == '__main__':
    sys.exit(main())
