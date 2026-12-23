#!/usr/bin/env python3
"""Summarize paired N3.5 vs N3.4 target CPU session-campaign evidence."""
import json
import statistics
import sys
from pathlib import Path

FIELDS = [
    'total_request_ns',
    'checkpoint_observation_ns',
    'decode_observation_ns',
    'decode_resource_observation_ns',
    'token_io_observation_ns',
    'observation_overhead_ns',
    'prompt_provider_decode_call_ns',
    'continuation_provider_decode_call_ns',
    'provider_synchronize_ns',
    'prompt_decode_ns',
    'continuation_decode_ns',
    'sampling_ns',
    'tokenizer_decode_ns',
    'ramforge_observed_stage_ns',
    'unattributed_request_ns',
    'storage_read_bytes',
    'major_faults',
    'generation_tokens_per_second',
    'decode_tokens_per_second',
    'time_to_first_token_ns',
    'prompt_processing_ns',
    'decode_ns',
]


def summarize(path: Path):
    r = json.loads(path.read_text())
    wrapper_path = Path(str(path) + '.wrapper.json')
    wrapper = json.loads(wrapper_path.read_text()) if wrapper_path.exists() else {}
    open_snap = r.get('open_snapshot') or {}
    cfg = open_snap.get('execution_configuration') or {}
    pol = open_snap.get('execution_policy') or {}
    close_snap = r.get('session_snapshot') or {}
    out = {
        'tag': 'n35' if path.name.startswith('n35') else 'n34',
        'file': str(path),
        'success': r.get('success'),
        'stop_reason': r.get('stop_reason'),
        'elapsed_ms': r.get('elapsed_ms'),
        'wrapper': {
            k: wrapper.get(k) for k in (
                'exit_code', 'breach', 'elapsed_s', 'peak_process_anon_bytes',
                'peak_process_rss_bytes', 'peak_process_file_bytes', 'peak_process_pss_bytes',
                'min_available_bytes', 'guards', 'baseline_meminfo', 'final_meminfo',
            )
        },
        'open': {
            'state': open_snap.get('state'),
            'threads_effective': cfg.get('threads_effective'),
            'threads_batch_effective': cfg.get('threads_batch_effective'),
            'effective_configuration_verified': cfg.get('effective_configuration_verified'),
            'requested_gpu_layers': cfg.get('requested_gpu_layers'),
            'effective_gpu_layers': cfg.get('effective_gpu_layers'),
            'expert_residency_strategy': cfg.get('expert_residency_strategy'),
            'gpu_within_admission': cfg.get('gpu_within_admission'),
            'requested_strategy': pol.get('requested_strategy'),
            'admitted_strategy': pol.get('admitted_strategy'),
            'native_effective_strategy': pol.get('native_effective_strategy'),
            'effective_strategy': pol.get('effective_strategy'),
            'native_execution': pol.get('native_execution'),
            'provider_safety': pol.get('provider_safety'),
            'fallback_policy': pol.get('fallback_policy'),
            'automatic_strategy_switching': pol.get('automatic_strategy_switching'),
            'model_requirements': pol.get('model_requirements'),
            'provider_capabilities': pol.get('provider_capabilities'),
            'candidates': [
                {
                    'kind': c.get('kind'), 'state': c.get('state'), 'supported': c.get('supported'),
                    'selected': c.get('selected'), 'policy_attached': c.get('policy_attached'),
                    'admitted': (c.get('admission') or {}).get('admitted'),
                    'admission_outcome': (c.get('admission') or {}).get('outcome'),
                }
                for c in pol.get('strategy_candidates', [])
            ],
            'peaks': open_snap.get('peaks'),
        },
        'close': {
            'state': close_snap.get('state'),
            'execution_configuration': close_snap.get('execution_configuration'),
            'execution_policy': close_snap.get('execution_policy'),
            'unload_report': close_snap.get('last_unload_report'),
            'peaks': close_snap.get('peaks'),
        },
        'requests': [],
    }
    for req in r.get('requests', []):
        b = (req.get('outcome') or {}).get('bounded') or {}
        g = b.get('generation') or {}
        st = g.get('stats') or {}
        t = b.get('timing_breakdown') or {}
        cs = b.get('checkpoint_observation_stats') or {}
        pt = (b.get('performance_summary') or {}).get('provider_timing') or {}
        item = {
            'id': (req.get('spec') or {}).get('id'),
            'observation_profile': (req.get('spec') or {}).get('observation_profile'),
            'expectation_met': req.get('expectation_met'),
            'successful': b.get('successful'),
            'stop_reason': b.get('stop_reason'),
            'token_ids': g.get('token_ids'),
            'text': g.get('text'),
            'generated_tokens': st.get('generated_tokens'),
            'observation_errors': b.get('observation_errors'),
            'error': b.get('error'),
            'checkpoint_observation_stats': cs,
            'provider_timing': pt,
            'checkpoint_observation_policy': b.get('checkpoint_observation_policy'),
            'checkpoint_stages': [
                {
                    'stage': o.get('stage'), 'kind': o.get('observation_kind'),
                    'guard_evaluated': o.get('guard_evaluated'),
                    'mapping_reused': o.get('mapping_reused'),
                    'mapping_sample_age_ns': o.get('mapping_sample_age_ns'),
                }
                for o in b.get('resource_observations', []) if o.get('guard_evaluated')
            ],
        }
        prompt_provider_call = t.get('prompt_provider_decode_call_ns')
        if prompt_provider_call is None:
            prompt_provider_call = t.get('prompt_decode_ns', 0)
        continuation_provider_call = t.get('continuation_provider_decode_call_ns')
        if continuation_provider_call is None:
            continuation_provider_call = t.get('continuation_decode_ns', 0)
        prompt_sync = t.get('prompt_provider_synchronize_ns', 0)
        continuation_sync = t.get('continuation_provider_synchronize_ns', 0)
        fields = {
            'total_request_ns': t.get('total_request_ns'),
            'checkpoint_observation_ns': t.get('checkpoint_observation_ns'),
            'decode_observation_ns': t.get('decode_observation_ns'),
            'decode_resource_observation_ns': t.get('decode_resource_observation_ns'),
            'token_io_observation_ns': t.get('token_io_observation_ns'),
            'observation_overhead_ns': (
                (t.get('checkpoint_observation_ns') or 0)
                + (t.get('decode_observation_ns') or 0)
                + (t.get('token_io_observation_ns') or 0)
            ),
            'sampling_ns': t.get('sampling_ns'),
            'tokenizer_decode_ns': t.get('tokenizer_decode_ns'),
            'prompt_decode_ns': t.get('prompt_decode_ns'),
            'continuation_decode_ns': t.get('continuation_decode_ns'),
            'prompt_provider_decode_call_ns': prompt_provider_call,
            'continuation_provider_decode_call_ns': continuation_provider_call,
            'provider_synchronize_ns': (prompt_sync or 0) + (continuation_sync or 0),
            'ramforge_observed_stage_ns': (
                (t.get('prompt_tokenization_ns') or 0)
                + (t.get('sampling_ns') or 0)
                + (t.get('tokenizer_decode_ns') or 0)
                + (t.get('sink_ns') or 0)
                + (t.get('checkpoint_observation_ns') or 0)
                + (t.get('decode_observation_ns') or 0)
                + (t.get('token_io_observation_ns') or 0)
            ),
            'unattributed_request_ns': (
                (t.get('total_request_ns') or 0)
                - ((prompt_provider_call or 0)
                   + (continuation_provider_call or 0)
                   + (prompt_sync or 0)
                   + (continuation_sync or 0)
                   + (t.get('prompt_tokenization_ns') or 0)
                   + (t.get('sampling_ns') or 0)
                   + (t.get('tokenizer_decode_ns') or 0)
                   + (t.get('sink_ns') or 0)
                   + (t.get('checkpoint_observation_ns') or 0)
                   + (t.get('decode_observation_ns') or 0)
                   + (t.get('token_io_observation_ns') or 0))
            ),
            'storage_read_bytes': st.get('storage_read_bytes'),
            'major_faults': st.get('major_faults'),
            'generation_tokens_per_second': st.get('generation_tokens_per_second'),
            'decode_tokens_per_second': st.get('decode_tokens_per_second'),
            'time_to_first_token_ns': st.get('time_to_first_token_ns'),
            'prompt_processing_ns': st.get('prompt_processing_ns'),
            'decode_ns': st.get('decode_ns'),
        }
        item['fields'] = {k: fields[k] for k in FIELDS if fields.get(k) is not None}
        out['requests'].append(item)
    return out


def main():
    evidence_dir = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    runs = []
    for path in sorted(evidence_dir.glob('n3*-trial*.json')):
        if path.name.endswith('.wrapper.json') or path.name.endswith('.conditions.json'):
            continue
        try:
            runs.append(summarize(path))
        except Exception as exc:
            print('skip', path, exc)
    summary = {'runs': runs, 'groups': {}}
    for tag in ('n35', 'n34'):
        tag_runs = [r for r in runs if r['tag'] == tag]
        per_id = {}
        for r in tag_runs:
            for req in r['requests']:
                key = f"{req['id']}::{req['observation_profile']}"
                per_id.setdefault(key, []).append(req)
        group = {
            'runs': len(tag_runs),
            'all_expectations_met': all(all(q['expectation_met'] for q in r['requests']) for r in tag_runs),
            'all_success': all(r['success'] for r in tag_runs),
            'all_no_breach': all(r['wrapper'].get('breach') is None and r['wrapper'].get('exit_code') == 0 for r in tag_runs),
            'elapsed_s': [r['wrapper'].get('elapsed_s') for r in tag_runs],
            'open_snapshots': [r['open'] for r in tag_runs],
            'close_snapshots': [r['close'] for r in tag_runs],
            'requests': {},
        }
        for key, reqs in sorted(per_id.items()):
            fields = {}
            for field in FIELDS:
                vals = [q['fields'].get(field) for q in reqs if q['fields'].get(field) is not None]
                if vals:
                    trial_medians = []
                    by_run = {}
                    for q in reqs:
                        pass
                    fields[field] = {
                        'values': vals,
                        'median': statistics.median(vals),
                        'min': min(vals),
                        'max': max(vals),
                    }
            stats_last = reqs[-1].get('checkpoint_observation_stats') or {}
            group['requests'][key] = {
                'samples': len(reqs),
                'token_ids': reqs[0].get('token_ids'),
                'text': reqs[0].get('text'),
                'all_expectations_met': all(q['expectation_met'] for q in reqs),
                'fields': fields,
                'checkpoint_observation_stats_samples': [q.get('checkpoint_observation_stats') for q in reqs],
                'provider_timing_samples': [q.get('provider_timing') for q in reqs],
                'last_checkpoint_stages': reqs[-1].get('checkpoint_stages'),
            }
        summary['groups'][tag] = group
    # delta between n35 and n34 medians per request/profile
    deltas = {}
    for key in sorted(set(summary['groups']['n35']['requests']) & set(summary['groups']['n34']['requests'])):
        a = summary['groups']['n34']['requests'][key]['fields']
        b = summary['groups']['n35']['requests'][key]['fields']
        d = {}
        for field in FIELDS:
            if field in a and field in b:
                av, bv = a[field]['median'], b[field]['median']
                d[field] = {
                    'n34': av, 'n35': bv,
                    'delta': bv - av,
                    'pct': ((bv - av) / av * 100.0) if av else None,
                }
        deltas[key] = d
    summary['deltas_n35_vs_n34'] = deltas
    # Output equality across runs/profiles for N3.4 and N3.3
    outputs = {}
    for tag in ('n35', 'n34'):
        token_sets = set()
        text_sets = set()
        for r in runs:
            if r['tag'] != tag:
                continue
            for q in r['requests']:
                token_sets.add(tuple(q['token_ids'] or []))
                text_sets.add(q['text'] or '')
        outputs[tag] = {'token_sets': [list(t) for t in token_sets], 'text_sets': sorted(text_sets)}
    outputs['cross_version_equal'] = outputs['n35']['token_sets'] == outputs['n34']['token_sets'] and outputs['n35']['text_sets'] == outputs['n34']['text_sets']
    summary['outputs'] = outputs
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    for tag in ('n35', 'n34'):
        g = summary['groups'][tag]
        print('===', tag, 'runs', g['runs'], 'success', g['all_success'], 'no_breach', g['all_no_breach'], 'expect', g['all_expectations_met'], 'elapsed', [round(x, 1) if x else x for x in g['elapsed_s']])
        for key, req in g['requests'].items():
            f = req['fields']
            def m(name): return f[name]['median'] / 1e6 if name in f else None
            print(
                f"  {key:<34} total={m('total_request_ns'):.1f}ms ckpt={m('checkpoint_observation_ns'):.1f}ms "
                f"dobs={m('decode_observation_ns'):.1f}ms res={m('decode_resource_observation_ns') or 0:.1f}ms "
                f"obs={m('observation_overhead_ns'):.1f}ms provider_call={(m('prompt_provider_decode_call_ns') or 0) + (m('continuation_provider_decode_call_ns') or 0):.1f}ms "
                f"unattr={m('unattributed_request_ns'):.1f}ms gen_tps={f['generation_tokens_per_second']['median']:.3f} "
                f"storageGB={f['storage_read_bytes']['median']/2**30:.2f} tokens={req['token_ids']}"
            )
    print('cross_version_equal', outputs['cross_version_equal'])
    print('written', out_path)


if __name__ == '__main__':
    main()
