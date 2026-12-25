#!/usr/bin/env python3
"""Compare N3.7 official fixture PERF_MATRIX logs with N3.8 final-tree trials."""
import json
import statistics
import sys
from pathlib import Path

FIELDS = [
    'total_request_ns', 'total_generation_ns', 'prompt_processing_ns',
    'decode_ns', 'prompt_decode_ns', 'continuation_decode_ns', 'sampling_ns',
    'checkpoint_observation_ns', 'decode_observation_ns',
    'decode_resource_observation_ns', 'token_io_observation_ns',
    'observation_overhead_ns', 'prompt_provider_decode_call_ns',
    'continuation_provider_decode_call_ns', 'provider_decode_call_ns',
    'provider_synchronize_ns', 'ramforge_observed_stage_ns',
    'unattributed_request_ns', 'prompt_tokens_per_second',
    'generation_tokens_per_second', 'decode_tokens_per_second',
]


def parse_logs(paths):
    by_config = {}
    for path in paths:
        trial_rows = {}
        for line in Path(path).read_text(errors='replace').splitlines():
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
        fields = {}
        for field in FIELDS:
            vals = []
            for _, obj in trials:
                samples = obj['samples'][1:]
                if not all(field in s for s in samples):
                    vals = []
                    break
                vals.append(statistics.median(s[field] for s in samples))
            fields[field] = {
                'trial_medians': vals,
                'median': statistics.median(vals) if vals else None,
                'min': min(vals) if vals else None,
                'max': max(vals) if vals else None,
            }
        tokens = {tuple(obj['token_ids']) for _, obj in trials}
        texts = {obj['text'] for _, obj in trials}
        last = trials[0][1]['samples'][-1]
        out[config] = {
            'trials': len(trials),
            'token_ids': trials[0][1]['token_ids'],
            'text': trials[0][1]['text'],
            'token_ids_identical': len(tokens) == 1,
            'text_identical': len(texts) == 1,
            'fields': fields,
            'semantics': {
                k: [obj['samples'][-1].get(k) for _, obj in trials]
                for k in ['checkpoint_full_snapshots', 'checkpoint_safety_snapshots',
                          'mapping_fresh_samples', 'mapping_reused_samples',
                          'mapping_observations_skipped_without_active_limit',
                          'guard_observation_unavailable_breaches']
            },
            'per_request_total_request_ns': [
                [s['total_request_ns'] for s in obj['samples'][1:]] for _, obj in trials
            ],
        }
    return out


def main():
    base_dir, cur_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    base = summarize(parse_logs(sorted(base_dir.glob('fixture-n3*.log'))))
    cur = summarize(parse_logs(sorted(cur_dir.glob('fixture-n38-trial*.log'))))
    deltas = {}
    for config in sorted(set(base) & set(cur)):
        d = {}
        for field in FIELDS:
            a = base[config]['fields'][field]['median']
            b = cur[config]['fields'][field]['median']
            if a is None or b is None:
                continue
            d[field] = {
                'n37': a, 'n38': b, 'delta': b - a,
                'ratio': (b / a) if a else None,
                'pct': ((b - a) / a * 100.0) if a else None,
            }
        deltas[config] = d
    result = {
        'baseline': 'n3.7 official rebased fixture (3 trials)',
        'current': 'n3.8 official fixture (3 trials)',
        'baseline_configs': base, 'current_configs': cur, 'deltas': deltas,
        'outputs_equal_across_versions': all(
            base[c]['token_ids'] == cur[c]['token_ids'] and base[c]['text'] == cur[c]['text']
            for c in set(base) & set(cur)
        ),
    }
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    for config in sorted(deltas):
        d = deltas[config]
        def ms(f): return round(d[f]['n37'] / 1e6, 2), round(d[f]['n38'] / 1e6, 2), round(d[f]['pct'], 1)
        print(config, 'request_ms', ms('total_request_ns'),
              'unattributed_ms', ms('unattributed_request_ns'),
              'checkpoint_ms', ms('checkpoint_observation_ns'),
              'gen_tps', round(d['generation_tokens_per_second']['n37'], 2),
              round(d['generation_tokens_per_second']['n38'], 2),
              'prev_p50_ms', round(statistics.median(cur[config]['per_request_total_request_ns'][0]) / 1e6, 2))
        print('  n38 semantics', cur[config]['semantics'])
    print('outputs_equal', result['outputs_equal_across_versions'])
    print('written', out_path)


if __name__ == '__main__':
    raise SystemExit(main())
