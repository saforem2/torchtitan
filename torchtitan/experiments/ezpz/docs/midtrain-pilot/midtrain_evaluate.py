#!/usr/bin/env python3
"""Locked paired-checkpoint evaluation; model work requires a PBS allocation."""
import argparse
import collections
import gzip
import hashlib
import json
import math
from functools import reduce
import operator
import numbers
import os

_SCRIPT_PATH = os.path.realpath(__file__)


def _scalar(v):
    if isinstance(v, bool):
        return True, int(v)
    item = getattr(v, 'item', None)
    if callable(item):
        try:
            return (True, item())
        except Exception:
            return False, None
    return (isinstance(v, numbers.Number), v)


def _is_real(v):
    ok, scalar = _scalar(v)
    return ok and isinstance(scalar, numbers.Real) and not isinstance(scalar, bool) and math.isfinite(scalar)


def _is_bool(v):
    if isinstance(v, bool):
        return True
    item = getattr(v, 'item', None)
    if callable(item):
        try:
            return isinstance(item(), bool)
        except Exception:
            return False
    return False


from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def sandbox_path(value, root, suffix, message):
    """Containment under <root>/<suffix> in the real filesystem.

    Both sides are realpath'd, so a symlinked root (e.g. a home-directory symlink
    to /lus/flare/...) does not false-positive, and '..' escapes are still rejected.
    """
    base = Path(os.path.realpath(os.path.join(os.path.realpath(str(root)), suffix)))
    path = Path(os.path.realpath(str(value)))
    if path != base and base not in path.parents:
        raise ValueError(message + ': ' + str(path))
    return path


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def finalize_staging(staging, c, dcp):
    # OLMo-2 ships no tokenizer.model; production copies only the assets that exist.
    import shutil
    shutil.copy2(c['hf_config'], staging / 'config.json')
    for name in ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'tokenizer.model'):
        source = Path(c['tokenizer']) / name
        if source.is_file():
            shutil.copy2(source, staging / name)
    shutil.rmtree(staging / 'sharded', ignore_errors=True)
    manifest_path = staging / 'ezpz_export.json'
    require(manifest_path.exists(), 'Converter did not write ezpz_export.json; refusing to fabricate export provenance')
    manifest = json.loads(manifest_path.read_text())
    got = str(manifest.get('source_dcp') or '')
    require(os.path.realpath(got) == os.path.realpath(str(dcp)), f'Export manifest is for a different checkpoint: {got}')
    require(manifest.get('complete') is True, 'Export manifest does not declare completion')
    manifest['files'] = {p.name: p.stat().st_size for p in staging.iterdir() if p.is_file() and p.name != 'ezpz_export.json'}
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    from torchtitan.experiments.ezpz.eval import hf_export
    hf_export._validated_files(staging)

def export_hf(args, c, hf):
    export_source = os.environ.get('MIDTRAIN_EXPORT_SOURCE') or c['source']
    os.chdir(export_source)
    orphans = sorted(args.output.glob('.hf.staging-*'))
    if orphans:
        raise ValueError('Found leftover staging directories from an interrupted export; remove them manually after inspection: ' + ', '.join(str(p) for p in orphans))
    sys.path.insert(0, export_source)
    from torchtitan.experiments.ezpz.eval.convert_to_hf import _convert_to_hf
    staging = args.output / ('.hf.staging-' + os.urandom(4).hex())
    staging.mkdir()
    _convert_to_hf(str(args.dcp), str(staging), 'experiments.ezpz.agpt', c['flavor'], c['tokenizer'], 'bfloat16', None)
    finalize_staging(staging, c, args.dcp)
    os.replace(staging, hf)

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic(path, value, jsonl=False):
    path = Path(path)
    require(not path.exists(), f'Output exists: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name)
    try:
        with os.fdopen(fd, 'w') as f:
            if jsonl:
                for row in value:
                    f.write(json.dumps(row, allow_nan=False, default=str) + '\n')
            else:
                json.dump(value, f, allow_nan=False, default=str, indent=2)
                f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)
    finally:
        os.unlink(tmp)


def validate_ids(rows, count, filters):
    groups = collections.defaultdict(list)
    for row in rows:
        require(isinstance(row['doc_id'], numbers.Integral) and not isinstance(row['doc_id'], bool), 'Noninteger document ID')
        row = dict(row)
        row['doc_id'] = int(row['doc_id'])
        groups[row['filter']].append(row)
    require(set(groups) == set(filters), 'Wrong sample filters')
    for name, records in groups.items():
        require(len(records) == count, 'Wrong raw sample count')
        require({r['doc_id'] for r in records} == set(range(count)), 'Duplicate or missing IDs')
    return groups


def validate_likelihood(row):
    require(len(row['resps']) == len(row['filtered_resps']) > 0, 'Wrong response coverage')
    for raw, filtered in zip(row['resps'], row['filtered_resps']):
        require(len(raw) == 1 and len(raw[0]) == 2 and len(filtered) == 2, 'Malformed likelihood')
        require(raw[0] == filtered, 'Filtered likelihood changed')
        require(_is_real(filtered[0]) and _is_bool(filtered[1]), 'Nonfinite likelihood')


def validate_result(result, spec, name, samples):
    leaves = sorted(samples)
    require(len(leaves) == spec.get('subjects', 1), 'Wrong subject coverage')
    require(sum(result['n-samples'][t]['original'] for t in leaves) == spec['count'], 'Wrong full split count')
    for task in leaves:
        count = result['n-samples'][task]['original']
        require(result['n-samples'][task]['effective'] == count, 'Limited evaluation')
        cfg = result['configs'][task]
        require(result['n-shot'][task] == spec['shots'] and cfg['num_fewshot'] == spec['shots'], 'Wrong shots')
        require((cfg.get('test_split') or cfg.get('validation_split')) == spec['split'], 'Wrong split')
        groups = validate_ids(samples[task], count, spec.get('filters', ['none']))
        for filt, rows in groups.items():
            for row in rows:
                if name == 'gsm8k':
                    require(isinstance(row['resps'][0][0], str), 'Missing raw generation')
                    kwargs = row['arguments'][0][1]
                    require(kwargs.get('do_sample') is False and kwargs.get('max_gen_toks') == 256, 'Wrong generation protocol')
                    require(row['arguments'][0][0].count('\nQuestion: ') == 5, 'Wrong GSM fewshot prompt')
                else:
                    validate_likelihood(row)
                    if name == 'mmlu_continuation':
                        require(all(arg[1] == ' ' + row['doc']['choices'][i] for i, arg in enumerate(row['arguments'])), 'Not answer-text scoring')
                        require(row['arguments'][0][0].count('\n\nQuestion: ') == 6, 'Wrong answer-text shots')
                    if name == 'mmlu':
                        require([arg[1] for arg in row['arguments']] == [' A', ' B', ' C', ' D'], 'Not letter scoring')
                    if name in ('mmlu', 'mmlu_continuation'):
                        require(len(row['arguments']) == len(row['filtered_resps']) == 4, 'Wrong MMLU choice count')
                        require(all(arg[0] == row['arguments'][0][0] for arg in row['arguments']), 'MMLU contexts differ across choices')
                        prediction = max(range(4), key=lambda i: row['filtered_resps'][i][0])
                        require(isinstance(row['doc']['answer'], numbers.Integral) and not isinstance(row['doc']['answer'], bool) and 0 <= int(row['doc']['answer']) < 4, 'Wrong MMLU gold answer')
                        require(row['acc'] == int(prediction == row['doc']['answer']), 'MMLU raw accuracy disagrees with likelihoods')
            for metric in ('acc', 'acc_norm', 'exact_match'):
                key = metric + ',' + filt
                if key in result['results'][task]:
                    values = [r[metric] for r in rows]
                    require(all(_is_real(v) and 0 <= v <= 1 for v in values), 'Invalid raw metric')
                    require(math.isclose(sum(values) / count, result['results'][task][key], abs_tol=1e-12), 'Raw aggregate parity failure')
        for key, value in result['results'][task].items():
            if ',' in key and not key.startswith(('acc_stderr,', 'acc_norm_stderr,', 'exact_match_stderr,')):
                require(_is_real(value), 'Nonfinite aggregate')
    if spec.get('subjects'):
        require(all(t.startswith('mmlu_') for t in leaves), 'Wrong MMLU task names')
        weighted = sum(result['results'][t]['acc,none'] * result['n-samples'][t]['original'] for t in leaves) / spec['count']
        require(math.isclose(weighted, result['results'][name]['acc,none'], abs_tol=1e-12), 'MMLU group parity failure')


def hf_check(hf, dcp, contract):
    export = json.loads((hf / 'ezpz_export.json').read_text())
    require(export['complete'] is True and export['source_dcp'] == str(dcp), 'Wrong HF source/completeness')
    require((export['model_flavor'], export['rope'], export['export_dtype']) == (contract['flavor'], 'complex', 'bfloat16'), 'Wrong HF flavor/RoPE/dtype')
    require(json.loads((hf / 'config.json').read_text()) == json.loads(Path(contract['hf_config']).read_text()), 'Wrong HF config')
    require(sha(hf / 'tokenizer.json') == contract['tokenizer_sha256'], 'Wrong exported tokenizer hash')
    expected = {'model.embed_tokens.weight': [100352, 3072], 'lm_head.weight': [100352, 3072], 'model.norm.weight': [3072]}
    shapes = {'self_attn.q_proj.weight': [3072, 3072], 'self_attn.k_proj.weight': [1024, 3072], 'self_attn.v_proj.weight': [1024, 3072], 'self_attn.o_proj.weight': [3072, 3072], 'mlp.gate_proj.weight': [8448, 3072], 'mlp.up_proj.weight': [8448, 3072], 'mlp.down_proj.weight': [3072, 8448], 'input_layernorm.weight': [3072], 'post_attention_layernorm.weight': [3072]}
    for layer in range(40):
        expected.update({f'model.layers.{layer}.{k}': v for k, v in shapes.items()})
    index = json.loads((hf / 'model.safetensors.index.json').read_text())
    require(set(index['weight_map']) == set(expected), 'Incomplete HF tensors')
    total = 0
    for name in set(index['weight_map'].values()):
        path = hf / name
        require(name in export['files'] and path.stat().st_size == export['files'][name], 'Incomplete HF shard')
        with path.open('rb') as f:
            length = struct.unpack('<Q', f.read(8))[0]
            require(0 < length < min(path.stat().st_size - 8, 16 << 20), 'Malformed safetensors header')
            header = json.loads(f.read(length))
        tensors = {k: v for k, v in header.items() if k != '__metadata__'}
        require(set(tensors) == {k for k, v in index['weight_map'].items() if v == name}, 'Shard coverage differs')
        intervals = []
        for key, tensor in tensors.items():
            require(tensor['shape'] == expected[key] and tensor['dtype'] == 'BF16', 'Wrong tensor shape/dtype')
            start, end = tensor['data_offsets']
            require(end - start == reduce(operator.mul, expected[key], 1) * 2, 'Wrong tensor size')
            intervals.append((start, end))
        intervals.sort()
        require(intervals[0][0] == 0 and all(a[1] == b[0] for a, b in zip(intervals, intervals[1:])), 'Payload gaps/overlap')
        require(intervals[-1][1] == path.stat().st_size - length - 8, 'Truncated payload')
        total += intervals[-1][1]
    require(total == index['metadata']['total_size'], 'Wrong HF total size')
    return {'export_sha256': sha(hf / 'ezpz_export.json'), 'index_sha256': sha(hf / 'model.safetensors.index.json'), 'weight_bytes': total}


def base_panel(contract, tokenizer, directory):
    import fcntl
    import numpy as np
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'panel.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        meta_path = directory / 'base.json'
        token_path = directory / 'base.npy'
        require(sha(contract['base_manifest']) == contract['base_manifest_sha256'], 'Base manifest changed')
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            require(meta['manifest_sha256'] == contract['base_manifest_sha256'] and meta['tokenizer_sha256'] == contract['tokenizer_sha256'], 'Panel source changed')
            require(sha(token_path) == meta['tokens_sha256'], 'Panel token hash changed')
            for item in meta['files']:
                require(sha(item['path']) == item['sha256'], 'Panel raw source changed')
        else:
            require(not token_path.exists(), 'Incomplete base panel; refusing regeneration')
            paths = []
            with Path(contract['base_manifest']).open() as f:
                for line in f:
                    p = line.strip()
                    if p and p not in paths:
                        paths.append(p)
                    if len(paths) == 64:
                        break
            selected = sorted(paths, key=lambda p: (Path(p).stat().st_size, p))[:4]
            tokens, ids, files = [], [], []
            needed = 256 * 4096
            for p in selected:
                files.append({'path': p, 'sha256': sha(p)})
                opener = gzip.open if p.endswith('.gz') else open
                with opener(p, 'rt') as f:
                    for line_no, line in enumerate(f):
                        doc = json.loads(line)
                        require(isinstance(doc['text'], str), 'Base document lacks text')
                        encoded = tokenizer.encode(doc['text'], add_special_tokens=False) + [100257]
                        ids.append({'path': p, 'line': line_no, 'start': len(tokens), 'tokens': len(encoded), 'text_sha256': hashlib.sha256(doc['text'].encode()).hexdigest()})
                        tokens.extend(encoded)
                        if len(tokens) >= needed:
                            break
                if len(tokens) >= needed:
                    break
            require(len(tokens) >= needed, 'Locked small-file selection has insufficient tokens')
            with token_path.open('xb') as f:
                np.save(f, np.asarray(tokens[:needed], dtype=np.uint32).reshape(256, 4096), allow_pickle=False)
                f.flush()
                os.fsync(f.fileno())
            meta = {'manifest_sha256': contract['base_manifest_sha256'], 'tokenizer_sha256': contract['tokenizer_sha256'], 'files': files, 'document_ids': ids, 'chunk_ids': list(range(256)), 'tokens_sha256': sha(token_path)}
            atomic(meta_path, meta)
        tokens = np.load(token_path, mmap_mode='r', allow_pickle=False)
        require(tokens.shape == (256, 4096) and tokens.dtype == np.uint32, 'Wrong base panel shape')
        return tokens, meta


def nll(lm, inputs, labels, ids, output, *, next_token_targets=False):
    import numpy as np
    import torch
    rows = []
    with torch.inference_mode():
        for i in ids:
            x = torch.as_tensor(np.array(inputs[i], dtype=np.int64), device=lm.device).unsqueeze(0)
            y = torch.as_tensor(np.array(labels[i], dtype=np.int64), device=lm.device).unsqueeze(0)
            if next_token_targets:
                aligned = torch.full_like(y, -100)
                aligned[:, 1:] = y[:, :-1]
                y = aligned
            require(bool(((x >= 0) & (x < 100352)).all()), 'Invalid input token')
            require(bool(((y == -100) | ((y >= 0) & (y < 100352))).all()), 'Invalid label')
            count = int((y[:, 1:] != -100).sum().item())
            require(count > 0, 'Empty causal targets')
            value = float(lm.model(input_ids=x, attention_mask=torch.ones_like(x), labels=y, use_cache=False).loss.float().item())
            require(math.isfinite(value), 'Nonfinite causal NLL')
            rows.append({'row_id': i, 'loss_tokens': count, 'mean_nll': value, 'sum_nll': value * count})
    require(len(rows) == 256 and len({r['row_id'] for r in rows}) == 256, 'Wrong NLL panel coverage')
    atomic(output, rows, jsonl=True)
    total = sum(r['loss_tokens'] for r in rows)
    return {'mean_nll': sum(r['sum_nll'] for r in rows) / total, 'loss_tokens': total, 'rows': 256, 'raw_sha256': sha(output)}


def self_test():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        real = Path(os.path.realpath(Path(tmp) / 'real-root'))
        (real / 'eval').mkdir(parents=True)
        (real / 'control' / 'pilot').mkdir(parents=True)
        link = Path(tmp) / 'link-root'
        link.symlink_to(real)
        out = sandbox_path(link / 'eval' / 'seed', str(link), 'eval', 'seed output must pass through a symlinked root')
        require(out == real / 'eval' / 'seed', 'symlinked root should resolve inside the real root')
        ckpt = sandbox_path(link / 'control' / 'pilot', str(link), 'control', 'control arm must pass through a symlinked root')
        require(ckpt == real / 'control' / 'pilot', 'symlinked arm path should resolve inside the real root')
        for bad in (Path(tmp) / 'elsewhere', real / 'eval' / '..' / '..' / 'etc', str(real / 'treatment' / 'pilot')):
            try:
                sandbox_path(bad, str(link), 'eval', 'must escape')
            except ValueError:
                pass
            else:
                raise AssertionError('sandbox_path accepted out-of-sandbox path: ' + str(bad))
        try:
            sandbox_path(real / 'control' / 'pilot', str(link), 'treatment', 'wrong arm')
        except ValueError:
            pass
        else:
            raise AssertionError('sandbox_path accepted the wrong arm')
    good = [{'doc_id': i, 'filter': 'none'} for i in range(2)]
    validate_ids(good, 2, ['none'])
    cases = [lambda: validate_ids(good[:1], 2, ['none']), lambda: validate_ids([good[0], good[0]], 2, ['none']), lambda: validate_ids(good, 2, ['bad']), lambda: validate_likelihood({'resps': [[[float('nan'), True]]], 'filtered_resps': [[float('nan'), True]]}), lambda: require(digest({'tokens': [1]}) == digest({'tokens': [2]}), 'Changed hash')]
    for case in cases:
        try:
            case()
        except ValueError:
            pass
        else:
            raise AssertionError('Malformed input accepted')
    print('SELF_TEST_OK: count, duplicate-ID, filter, nonfinite LL, changed hash')


def preflight_outputs(args, names):
    """Fail before doing GPU work if this run would refuse to write at the end."""
    args.output.mkdir(parents=True, exist_ok=True)
    pending = []
    for name in names:
        pending += [args.output / (name + '.samples.jsonl'), args.output / (name + '.json')]
    if args.stage in ('nll', 'all'):
        pending += [args.output / 'base-nll.samples.jsonl', args.output / 'holdout-nll.samples.jsonl', args.output / 'nll.json']
    pending.append(args.output / (args.stage + '.complete.json'))
    blockers = [str(p) for p in pending if p.exists()]
    if blockers:
        raise ValueError('Refusing to overwrite existing outputs; remove them (and stale markers) to re-run: ' + ', '.join(blockers))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--label', choices=['seed', 'control', 'treatment'])
    parser.add_argument('--dcp', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--stage', choices=['export', 'benchmarks', 'nll', 'all'], default='all')
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--api-check', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    contract_path = Path(__file__).with_name('midtrain_evaluation_contract.json')
    c = json.loads(contract_path.read_text())
    if args.api_check:
        import inspect
        from lm_eval import evaluator
        from lm_eval.models.huggingface import HFLM
        require('apply_chat_template' in inspect.signature(evaluator.simple_evaluate).parameters, 'Missing chat-template API')
        require(HFLM.max_gen_toks.fget(None) == 256, 'Wrong default generation cap')
        print('API_CHECK_OK')
        return
    require(all((args.label, args.dcp, args.output)), '--label --dcp --output required')
    require(bool(os.environ.get('PBS_JOBID')), 'Model evaluation requires compute allocation')
    require(subprocess.check_output(['git', '-C', c['source'], 'rev-parse', 'HEAD'], text=True).strip() == c['source_sha'], 'Evaluation source pin changed')
    require(sha(Path(c['tokenizer']) / 'tokenizer.json') == c['tokenizer_sha256'], 'Tokenizer changed')
    metadata_sha = sha(args.dcp / '.metadata')
    if args.label == 'seed':
        require(metadata_sha == c['seed_metadata_sha256'], 'Wrong seed checkpoint')
    else:
        args.dcp = sandbox_path(args.dcp, c['root'], args.label, 'Checkpoint must be under the arm directory')
    args.output = sandbox_path(args.output, c['root'], 'eval', 'Outputs must be under sandbox eval')
    if args.stage != 'export':
        preflight_outputs(args, c['tasks'] if args.stage in ('benchmarks', 'all') else ())
    args.output.mkdir(parents=True, exist_ok=True)
    hf = args.output / 'hf'
    if not hf.exists():
        export_hf(args, c, hf)
    else:
        hf_check(hf, args.dcp, c)  # reuse only after re-verifying the export
    if args.stage == 'export':
        print('HF_EXPORT_COMPLETE', hf)
        atomic(args.output / 'export.complete.json',
               {'status': 'complete', 'label': args.label, 'dcp': str(args.dcp), 'hf': str(hf)})
        return
    provenance = {'label': args.label, 'dcp': str(args.dcp), 'metadata_sha256': metadata_sha,
                  'checkpoint_files': {p.name: {'size': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns}
                                       for p in sorted(args.dcp.iterdir()) if p.is_file()},
                  'checkpoint_integrity': 'Metadata content hash and shard size/mtime inventory; successful full conversion validates decoding, not a full shard content hash',
                  'hf': hf_check(hf, args.dcp, c), 'job_id': os.environ['PBS_JOBID'],
                  'source_sha': c['source_sha'], 'contract_sha256': sha(contract_path),
                  'runner_sha256': sha(_SCRIPT_PATH), 'hf_config_sha256': sha(c['hf_config'])}
    import torch
    require(torch.xpu.is_available() and torch.xpu.device_count() == 1, 'Exactly one visible XPU required')
    import transformers.modeling_utils as mu
    mu.caching_allocator_warmup = lambda *a, **kw: None
    from lm_eval import evaluator
    from lm_eval.models.huggingface import HFLM
    import lm_eval
    provenance['lm_eval_version'] = getattr(lm_eval, '__version__', None)
    provenance['lm_eval_path'] = lm_eval.__file__
    lm = HFLM(pretrained=str(hf), tokenizer=c['tokenizer'], device='xpu:0', dtype='bfloat16', batch_size=1, trust_remote_code=False)
    if args.stage in ('benchmarks', 'all'):
        for name, spec in c['tasks'].items():
            result = evaluator.simple_evaluate(model=lm, tasks=[name], num_fewshot=spec['shots'], limit=None, log_samples=True, bootstrap_iters=0, apply_chat_template=False, random_seed=0, numpy_random_seed=1234, torch_random_seed=1234, fewshot_random_seed=1234, gen_kwargs='do_sample=False,temperature=0.0,max_gen_toks=256' if name == 'gsm8k' else None)
            samples = result.pop('samples')
            raw = args.output / (name + '.samples.jsonl')
            atomic(raw, ({'task': t, 'sample': r} for t in sorted(samples) for r in samples[t]), jsonl=True)
            result['provenance'] = {**provenance, 'raw_sha256': sha(raw), 'task_configs_sha256': digest(json.loads(json.dumps(result['configs'], default=str)))}
            validate_result(result, spec, name, samples)
            atomic(args.output / (name + '.json'), result)
    if args.stage in ('nll', 'all'):
        import numpy as np
        panel_dir = Path(c['root']) / 'eval/panels'
        base, panel = base_panel(c, lm.tokenizer, panel_dir)
        base_result = nll(lm, base, base, range(256), args.output / 'base-nll.samples.jsonl')
        holdout = Path(c['root']) / 'data/reasoning-v1/holdout'
        x_path, y_path = holdout / 'input_ids.npy', holdout / 'labels.npy'
        x, y = np.load(x_path, mmap_mode='r', allow_pickle=False), np.load(y_path, mmap_mode='r', allow_pickle=False)
        require(x.shape == y.shape and x.ndim == 2 and x.shape[0] >= 256 and x.shape[1] == 4096 and x.dtype == np.uint32 and y.dtype == np.int64, 'Wrong holdout arrays')
        stride = max(1, int(len(x) * 0.6180339887498949))
        while math.gcd(stride, len(x)) != 1:
            stride += 1
        row_ids = [(i * stride) % len(x) for i in range(256)]
        hold_meta = {'input_sha256': sha(x_path), 'labels_sha256': sha(y_path), 'row_ids': row_ids,
                     'selection': 'First256indices of fixed coprime permutation of all holdout rows',
                     'panel_input_sha256': hashlib.sha256(x[row_ids].tobytes()).hexdigest(),
                     'panel_labels_sha256': hashlib.sha256(y[row_ids].tobytes()).hexdigest()}
        frozen = panel_dir / 'holdout.json'
        if frozen.exists():
            require(json.loads(frozen.read_text()) == hold_meta, 'Holdout panel changed')
        else:
            atomic(frozen, hold_meta)
        hold_result = nll(lm, x, y, row_ids, args.output / 'holdout-nll.samples.jsonl', next_token_targets=True)
        atomic(args.output / 'nll.json', {'provenance': provenance, 'base_panel': panel, 'holdout_panel': hold_meta, 'base': base_result, 'holdout': hold_result})
    require(sha(args.dcp / '.metadata') == metadata_sha, 'Checkpoint changed during evaluation')
    atomic(args.output / (args.stage + '.complete.json'), {'status': 'complete', 'provenance': provenance, 'stage': args.stage})


if __name__ == '__main__':
    main()
