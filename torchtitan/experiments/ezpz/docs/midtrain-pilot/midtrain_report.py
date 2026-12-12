#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Compare complete matched evaluations without overwriting production results."""
import argparse
import hashlib
import json
import os
import math
import numbers
from pathlib import Path


def _is_real(v):
    if isinstance(v, bool):
        return False
    item = getattr(v, 'item', None)
    if callable(item):
        try:
            v = item()
        except Exception:
            return False
    return isinstance(v, numbers.Real) and math.isfinite(v)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def sample_metrics(directory, name, result):
    path = directory / (name + '.samples.jsonl')
    require(sha(path) == result['provenance']['raw_sha256'], 'Raw samples hash mismatch')
    values, inputs = {}, {}
    counts = {}
    sums = {}
    with path.open() as stream:
        for line in stream:
            payload = json.loads(line)
            task, row = payload['task'], payload['sample']
            key = (task, row['doc_id'], row['filter'])
            require(key not in inputs, 'Duplicate raw document/filter')
            arguments = row['arguments']
            if name == 'gsm8k':
                prompt = arguments[0][0]
                protocol = arguments[0][1]
                require(protocol.get('do_sample') is False and protocol.get('max_gen_toks') == 256, 'Generation protocol changed')
            else:
                prompt = arguments
                protocol = None
            inputs[key] = hashlib.sha256(json.dumps([row['doc'], prompt, protocol], sort_keys=True).encode()).hexdigest()
            counts[task, row['filter']] = counts.get((task, row['filter']), 0) + 1
            for metric in ('acc', 'acc_norm', 'exact_match'):
                if metric in row:
                    value = row[metric]
                    require(_is_real(value) and 0 <= value <= 1, 'Invalid raw metric')
                    values[key + (metric,)] = value
                    target = (task, row['filter'], metric)
                    sums[target] = sums.get(target, 0) + value
    leaves = result['configs']
    expected_keys = set()
    for task in leaves:
        count = result['n-samples'][task]['original']
        require(result['n-samples'][task]['effective'] == count, 'Limited evaluation')
        filters = ('strict-match', 'flexible-extract') if name == 'gsm8k' else ('none',)
        for filter_name in filters:
            require(counts.get((task, filter_name)) == count, 'Incomplete raw samples')
            expected_keys.update((task, index, filter_name) for index in range(count))
            for metric in ('acc', 'acc_norm', 'exact_match'):
                metric_key = metric + ',' + filter_name
                if metric_key in result['results'][task]:
                    require(math.isclose(sums[task, filter_name, metric] / count,
                                         result['results'][task][metric_key], abs_tol=1e-12), 'Raw aggregate mismatch')
    require(set(inputs) == expected_keys, 'Unexpected or missing raw document IDs')
    return values, inputs


def paired(left, right):
    require(left.keys() == right.keys() and left, 'Paired samples differ')
    count = len(left)
    gain = sum(right[key] > left[key] for key in left)
    loss = sum(right[key] < left[key] for key in left)
    delta = (gain - loss) / count
    variance = (gain + loss) / count - delta * delta
    standard_error = math.sqrt(max(0.0, variance) / (count - 1)) if count > 1 else 0.0
    return {'examples': count, 'gained_correct': gain, 'lost_correct': loss,
            'accuracy_delta': delta, 'paired_standard_error': standard_error,
            'normal_95_percent_interval': [delta - 1.96 * standard_error, delta + 1.96 * standard_error]}


def run(root):
    labels = ('seed', 'control', 'treatment')
    contract = json.loads((root / 'artifacts/midtrain_evaluation_contract.json').read_text())
    validation = json.loads((root / 'artifacts/pilot-validation.json').read_text())
    require(validation['status'] == 'passed' and validation['selected_interval'] == [56101, 56140], 'Training validation is incomplete')
    require(all(arm['global_tokens'] == 1006632960 for arm in validation['arms'].values()), 'Unmatched training budget')
    output = {'status': 'complete', 'training': validation, 'metrics': {}, 'retention_nll': {},
              'interpretation': 'One matched pilot, not evidence of convergence. Confidence intervals are paired normal approximations; no multiple-comparison correction.',
              'contract_sha256': sha(root / 'artifacts/midtrain_evaluation_contract.json'), 'runner_sha256': sha(__file__)}
    # Per-arm checkpoint identity from the benchmark completion marker (the same
    # source the NLL check uses). Every per-task result must come from the same
    # checkpoint, or a task JSON left over from a different step of this arm
    # would be mixed into the paired comparison.
    bench_marker = {label: json.loads((root / 'eval' / label / 'benchmarks.complete.json').read_text()) for label in labels}
    bench_provenance = {label: bench_marker[label].get('provenance', {}) for label in labels}
    for label in labels:
        require(bench_marker[label].get('status') == 'complete', f'Benchmark marker for {label} is not complete')
        require(bench_provenance[label].get('label') == label, f'Benchmark marker for {label} has the wrong label provenance')
        require(bench_provenance[label].get('dcp'), f'Benchmark marker for {label} is missing dcp provenance')
        require(bench_provenance[label].get('metadata_sha256'), f'Benchmark marker for {label} is missing metadata_sha256 provenance')
        require(bench_provenance[label].get('contract_sha256') == output['contract_sha256'], f'Benchmark marker for {label} used a different evaluation contract')
    for name, spec in contract['tasks'].items():
        results, samples, fingerprints = {}, {}, {}
        for label in labels:
            directory = root / 'eval' / label
            results[label] = json.loads((directory / (name + '.json')).read_text())
            require(results[label]['provenance']['label'] == label, 'Evaluation arm provenance mismatch')
            require(results[label]['provenance']['contract_sha256'] == output['contract_sha256'], 'Evaluation contract changed')
            require(results[label]['provenance'].get('dcp') == bench_provenance[label]['dcp'],
                    f'{name} for {label} was produced from a different checkpoint than the benchmark marker')
            require(results[label]['provenance'].get('metadata_sha256') == bench_provenance[label]['metadata_sha256'],
                    f'{name} for {label} has a different checkpoint metadata hash than the benchmark marker')
            leaves = results[label]['configs']
            require(len(leaves) == spec.get('subjects', 1), 'Subject coverage mismatch')
            require(sum(results[label]['n-samples'][task]['original'] for task in leaves) == spec['count'], 'Incomplete evaluation split')
            require(all(results[label]['n-shot'][task] == spec['shots'] for task in leaves), 'Wrong shot count')
            samples[label], fingerprints[label] = sample_metrics(directory, name, results[label])
        require(fingerprints['seed'] == fingerprints['control'] == fingerprints['treatment'], 'Evaluation prompts/documents are not paired')
        filters = ('strict-match', 'flexible-extract') if name == 'gsm8k' else ('none',)
        metrics = ('exact_match',) if name == 'gsm8k' else ('acc', 'acc_norm')
        for filter_name in filters:
            for metric in metrics:
                selected = {label: {key: value for key, value in samples[label].items()
                                    if key[2:] == (filter_name, metric)} for label in labels}
                present = [label for label in labels if selected[label]]
                require(len(present) in (0, len(labels)), f'Metric {name}/{filter_name}/{metric} present for {present} but not all arms')
                if not present:
                    continue
                require(all(len(values) == spec['count'] for values in selected.values()), 'Metric raw coverage mismatch')
                key = name + '/' + metric + '/' + filter_name
                output['metrics'][key] = {'shots': spec['shots'], 'split': spec['split'],
                    'accuracy': {label: sum(values.values()) / len(values) for label, values in selected.items()},
                    'treatment_vs_control': paired(selected['control'], selected['treatment']),
                    'control_vs_seed': paired(selected['seed'], selected['control']),
                    'treatment_vs_seed': paired(selected['seed'], selected['treatment']),
                    'raw_sample_sha256': {label: results[label]['provenance']['raw_sha256'] for label in labels}}
    nll_results = {label: json.loads((root / 'eval' / label / 'nll.json').read_text()) for label in labels}
    bench_dcp = {label: bench_provenance[label]['dcp'] for label in labels}
    for label in labels:
        prov = nll_results[label].get('provenance', {})
        require(prov.get('label') == label, f'NLL arm label mismatch for {label}: {prov.get("label")!r}')
        require(prov.get('dcp') == bench_dcp[label], f'NLL checkpoint mismatch for {label}')
    for panel in ('base_panel', 'holdout_panel'):
        require(nll_results['seed'][panel] == nll_results['control'][panel] == nll_results['treatment'][panel], 'NLL panel mismatch')
    for panel in ('base', 'holdout'):
        scores = {}
        for label in labels:
            result = nll_results[label]
            require(result['provenance']['contract_sha256'] == output['contract_sha256'], 'NLL contract mismatch')
            raw = root / 'eval' / label / (panel + '-nll.samples.jsonl')
            require(sha(raw) == result[panel]['raw_sha256'], 'NLL raw hash mismatch')
            rows = [json.loads(line) for line in raw.open()]
            require(len(rows) == len({row['row_id'] for row in rows}) == 256, 'Incomplete NLL rows')
            count = sum(row['loss_tokens'] for row in rows)
            value = sum(row['sum_nll'] for row in rows) / count
            require(math.isfinite(value) and math.isclose(value, result[panel]['mean_nll'], abs_tol=1e-12), 'NLL aggregate mismatch')
            require(count == result[panel]['loss_tokens'], 'NLL token count mismatch')
            scores[label] = value
        output['retention_nll'][panel] = {'mean_nll': scores,
            'treatment_minus_control': scores['treatment'] - scores['control'],
            'control_minus_seed': scores['control'] - scores['seed'],
            'treatment_minus_seed': scores['treatment'] - scores['seed'], 'lower_is_better': True}
    destination = root / 'artifacts/paired-report.json'
    require(not destination.exists(), f'Refusing to overwrite existing {destination}; move it aside first')
    temporary = destination.with_name(f'paired-report.json.tmp.{os.getpid()}')
    temporary.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    temporary.replace(destination)
    print('MIDTRAIN_PAIRED_REPORT_COMPLETE ' + str(destination))
    return output


def self_test():
    result = paired({0: 0, 1: 1, 2: 0, 3: 1}, {0: 1, 1: 0, 2: 1, 3: 1})
    require(result['gained_correct'] == 2 and result['lost_correct'] == 1 and result['accuracy_delta'] == 0.25, 'Paired accounting failed')
    for a, b in (({}, {}), ({0: 1}, {1: 1})):
        try:
            paired(a, b)
        except ValueError:
            pass
        else:
            raise AssertionError('Unpaired inputs accepted')
    print('PASS paired report gain/loss accounting; empty and mismatched panels rejected')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        require(args.root is not None, '--root is required')
        run(args.root)
