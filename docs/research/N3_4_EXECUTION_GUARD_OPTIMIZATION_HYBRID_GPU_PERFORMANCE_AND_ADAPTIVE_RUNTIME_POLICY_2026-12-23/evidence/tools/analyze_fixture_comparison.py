#!/usr/bin/env python3
"""Compare N3.3 and N3.4 dense-fixture PERF_MATRIX logs (3 trials each)."""
import json
import statistics
import sys
from pathlib import Path

FIELDS = [
    'total_request_ns',
    'total_generation_ns',
    'prompt_processing_ns',
    'decode_ns',
    'prompt_decode_ns',
    'continuation_decode_ns',
    'sampling_ns',
    'checkpoint_observation_ns',
    'decode_observation_ns',
    'decode_resource_observation_ns',
    'token_io_observation_ns',
    'observation_overhead_ns',
    'prompt_provider_decode_call_ns',
    'continuation_provider_decode_call_ns',
    'provider_decode_call_ns',
    'provider_synchronize_ns',
    'ramforge_observed_stage_ns',
    'unattributed_request_ns',
    'prompt_tokens_per_second',
    'generation_tokens_per_second',
    'decode_tokens_per_second',
]


def parse_logs(paths):
    by_config = {}
    for path in paths:
        trial_rows = {}
        for line in Path(path).read_text().splitlines():
            if not line.startswith('PERF_MATRIX '):
                continue
            obj = json.loads(line[len('PERF_MATRIX '):])
            config = f"{obj['threads_requested']}-{obj['observation_profile']}"
            trial_rows[config] = obj
        for config, obj in trial_rows.items():
            by_config.setdefault(config, []).append((str(path), obj))
    return by_config


def summarize(by_config):
    out = {}
    for config, trials in sorted(by_config.items()):
        # Warm requests only (skip first warm-up request).
        trial_medians = {}
        for field in FIELDS:
            vals = []
            for _, obj in trials:
                samples = obj['samples'][1:]
                if not all(field in s for s in samples):
                    vals = []
                    break
                vals.append(statistics.median(s[field] for s in samples))
            trial_medians[field] = {
                'trial_medians': vals,
                'median': statistics.median(vals) if vals else None,
                'min': min(vals) if vals else None,
                'max': max(vals) if vals else None,
            }
        token_sets = {tuple(obj['token_ids']) for _, obj in trials}
        text_sets = {obj['text'] for _, obj in trials}
        out[config] = {
            'trials': len(trials),
            'threads_requested': trials[0][1]['threads_requested'],
            'observation_profile': trials[0][1]['observation_profile'],
            'token_ids': trials[0][1]['token_ids'],
            'text': trials[0][1]['text'],
            'token_ids_identical': len(token_sets) == 1,
            'text_identical': len(text_sets) == 1,
            'fields': trial_medians,
            'mapping_reused_samples': [obj['samples'][-1].get('mapping_reused_samples') for _, obj in trials],
            'checkpoint_full_snapshots': [obj['samples'][-1].get('checkpoint_full_snapshots') for _, obj in trials],
            'checkpoint_safety_snapshots': [obj['samples'][-1].get('checkpoint_safety_snapshots') for _, obj in trials],
        }
    return out


def main():
    n33_dir = Path(sys.argv[1])
    n34_dir = Path(sys.argv[2])
    out_path = Path(sys.argv[3])
    n33 = parse_logs(sorted(n33_dir.glob('fixture-official-trial*.log')))
    n34 = parse_logs(sorted(n34_dir.glob('fixture-n34-trial*.log')))
    s33 = summarize(n33)
    s34 = summarize(n34)
    deltas = {}
    for config in sorted(set(s33) & set(s34)):
        d = {}
        for field in FIELDS:
            a = s33[config]['fields'][field]['median']
            b = s34[config]['fields'][field]['median']
            if a is None or b is None:
                continue
            d[field] = {
                'n33': a,
                'n34': b,
                'delta': b - a,
                'ratio': (b / a) if a else None,
                'pct': ((b - a) / a * 100.0) if a else None,
            }
        deltas[config] = d
    result = {
        'n33': s33,
        'n34': s34,
        'deltas': deltas,
        'outputs_equal_across_versions': all(
            s33[c]['token_ids'] == s34[c]['token_ids'] and s33[c]['text'] == s34[c]['text']
            for c in set(s33) & set(s34)
        ),
    }
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    for config in sorted(deltas):
        d = deltas[config]
        print(
            config,
            'req_ms', round(d['total_request_ns']['n33'] / 1e6, 2), '->', round(d['total_request_ns']['n34'] / 1e6, 2),
            'ckpt_ms', round(d['checkpoint_observation_ns']['n33'] / 1e6, 2), '->', round(d['checkpoint_observation_ns']['n34'] / 1e6, 2),
            'obs_ms', round(d['observation_overhead_ns']['n33'] / 1e6, 2), '->', round(d['observation_overhead_ns']['n34'] / 1e6, 2),
            'gen_tps', round(d['generation_tokens_per_second']['n33'], 2), '->', round(d['generation_tokens_per_second']['n34'], 2),
            'safety/full', s34[config]['checkpoint_safety_snapshots'][:1], s34[config]['checkpoint_full_snapshots'][:1],
        )
    print('outputs_equal_across_versions', result['outputs_equal_across_versions'])
    print('written', out_path)


if __name__ == '__main__':
    main()
