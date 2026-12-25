#!/usr/bin/env python3
"""Analyze SUSTAINED_MATRIX dense-fixture trial logs (warm-up excluded)."""
import json
import statistics
import sys
from pathlib import Path

FIELDS = [
    'total_request_ns', 'preflight_ns', 'hybrid_pipeline_ns',
    'checkpoint_observation_ns', 'decode_observation_ns',
    'decode_resource_observation_ns', 'token_io_observation_ns',
    'observation_overhead_ns', 'provider_decode_call_ns',
    'provider_synchronize_ns', 'ramforge_observed_stage_ns',
    'unattributed_request_ns', 'time_to_first_token_ns', 'decode_ns',
    'generation_tokens_per_second', 'storage_read_bytes', 'minor_faults',
    'major_faults', 'anonymous_bytes', 'rss_after_bytes',
]


def percentile(sorted_vals, p):
    if not sorted_vals:
        return None
    idx = (len(sorted_vals) * p + 99) // 100 - 1
    return sorted_vals[max(0, min(idx, len(sorted_vals) - 1))]


def dist(values):
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return {'samples': 0, 'min': None, 'p50': None, 'p90': None,
                'p95': None, 'p99': None, 'max': None, 'mean': None}
    return {
        'samples': len(vals), 'min': vals[0], 'p50': percentile(vals, 50),
        'p90': percentile(vals, 90), 'p95': percentile(vals, 95),
        'p99': percentile(vals, 99), 'max': vals[-1],
        'mean': sum(vals) / len(vals),
    }


def parse(paths):
    rows = {}
    for path in paths:
        for line in Path(path).read_text(errors='replace').splitlines():
            if not line.startswith('SUSTAINED_MATRIX '):
                continue
            obj = json.loads(line[len('SUSTAINED_MATRIX '):])
            rows.setdefault(str(obj['profile']), []).append((str(path), obj))
    return rows


def summarize(rows):
    out = {}
    for profile, trials in sorted(rows.items()):
        configs = {}
        for path, obj in trials:
            for sample in obj['samples']:
                configs.setdefault(path, []).append(sample)
        # Per-trial medians and pooled samples.
        field_summary = {}
        for field in FIELDS:
            trial_medians = []
            pooled = []
            for path, samples in sorted(configs.items()):
                vals = [s.get(field) for s in samples if s.get(field) is not None]
                pooled.extend(vals)
                if vals:
                    trial_medians.append(statistics.median(vals))
            field_summary[field] = {
                'trial_medians': trial_medians,
                'median_of_trial_medians': statistics.median(trial_medians) if trial_medians else None,
                'pooled_distribution': dist(pooled),
            }
        token_sets = {tuple(o['token_ids']) for _, o in trials}
        text_sets = {o['text'] for _, o in trials}
        reset = trials[0][1].get('context_reset') if trials else {}
        session_p50 = []
        for _, o in trials:
            sp = (o.get('session_performance') or {}).get('request_total_latency') or {}
            session_p50.append({
                'requests': (o.get('session_performance') or {}).get('requests'),
                'accepted_requests': (o.get('session_performance') or {}).get('accepted_requests'),
                'completed_requests': (o.get('session_performance') or {}).get('completed_requests'),
                'p50_ns': sp.get('p50_ns'), 'p95_ns': sp.get('p95_ns'),
                'generation_tokens_per_second': (o.get('session_performance') or {}).get('generation_tokens_per_second'),
            })
        out[profile] = {
            'trials': len(trials),
            'measured_samples_per_trial': [len(o['samples']) for _, o in trials],
            'warmup_requests_per_trial': [o.get('warmup_requests') for _, o in trials],
            'token_ids': trials[0][1].get('token_ids') if trials else None,
            'text': trials[0][1].get('text') if trials else None,
            'token_ids_identical_across_trials': len(token_sets) == 1,
            'text_identical_across_trials': len(text_sets) == 1,
            'context_reset': reset,
            'fields': field_summary,
            'session_performance_latency_includes_all_accepted_requests': session_p50,
            'unload_states': [o.get('unload_state_after') for _, o in trials],
            'unload_errors': [o.get('unload_errors') for _, o in trials],
            'pipeline_scheduling': trials[0][1].get('pipeline_scheduling') if trials else None,
            'peaks': [o.get('peaks') for _, o in trials],
        }
    return out


def main():
    patterns = sys.argv[1:-1]
    out_path = Path(sys.argv[-1])
    paths = []
    for pat in patterns:
        paths.extend(sorted(Path().glob(pat)) if not Path(pat).is_absolute() else sorted(Path('/').glob(pat.lstrip('/'))))
    if not paths:
        # Fall back to direct glob expansion from shell via path strings.
        for pat in patterns:
            p = Path(pat)
            if p.exists():
                paths.append(p)
    result = {'trials_files': [str(p) for p in paths], 'profiles': summarize(parse(paths))}
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print('files', len(paths), 'profiles', sorted(result['profiles']))
    for profile, d in result['profiles'].items():
        print(profile, 'trials', d['trials'], 'samples/trial', d['measured_samples_per_trial'],
              'identical', d['token_ids_identical_across_trials'], d['text_identical_across_trials'])
        for f in ['total_request_ns', 'preflight_ns', 'hybrid_pipeline_ns',
                  'observation_overhead_ns', 'checkpoint_observation_ns',
                  'unattributed_request_ns', 'generation_tokens_per_second']:
            x = d['fields'][f]
            print(' ', f, 'trial_medians', [round(v / 1e6, 3) if f.endswith('_ns') else round(v, 3) for v in x['trial_medians']],
                  'pooled p50/p90/p95/p99', [round(x['pooled_distribution'][k] / 1e6, 3) if f.endswith('_ns') and x['pooled_distribution'][k] is not None else (round(x['pooled_distribution'][k], 3) if x['pooled_distribution'][k] is not None else None) for k in ['p50', 'p90', 'p95', 'p99']])
    print('written', out_path)


if __name__ == '__main__':
    raise SystemExit(main())
