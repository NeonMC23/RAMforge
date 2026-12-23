#!/usr/bin/env python3
"""Summarize N3.4 target CPU session-campaign JSON evidence into compact JSON."""
import json
import statistics
import sys
from pathlib import Path

TIMING_FIELDS = [
    'prompt_tokenization_ns',
    'prompt_decode_ns',
    'prompt_provider_decode_call_ns',
    'prompt_provider_synchronize_ns',
    'continuation_decode_ns',
    'continuation_provider_decode_call_ns',
    'continuation_provider_synchronize_ns',
    'sampling_ns',
    'tokenizer_decode_ns',
    'sink_ns',
    'checkpoint_observation_ns',
    'decode_observation_ns',
    'decode_resource_observation_ns',
    'token_io_observation_ns',
    'total_request_ns',
]


def summarize(path: Path):
    r = json.loads(path.read_text())
    wrapper_path = Path(str(path) + '.wrapper.json')
    wrapper = json.loads(wrapper_path.read_text()) if wrapper_path.exists() else {}
    out = {
        'file': str(path),
        'success': r.get('success'),
        'error': r.get('error'),
        'stop_reason': r.get('stop_reason'),
        'elapsed_ms': r.get('elapsed_ms'),
        'total_requests': r.get('total_requests'),
        'completed_requests': r.get('completed_requests'),
        'total_generated_tokens': r.get('total_generated_tokens'),
        'wrapper': {k: wrapper.get(k) for k in (
            'exit_code', 'breach', 'elapsed_s', 'peak_process_anon_bytes',
            'peak_process_rss_bytes', 'peak_process_file_bytes', 'min_available_bytes',
        )},
        'open': {},
        'close': {},
        'requests': [],
    }
    for key, snap_key in (('open', 'open_snapshot'), ('close', 'session_snapshot')):
        snap = r.get(snap_key) or {}
        cfg = snap.get('execution_configuration') or {}
        pol = snap.get('execution_policy') or {}
        out[key] = {
            'state': snap.get('state'),
            'threads_effective': cfg.get('threads_effective'),
            'threads_batch_effective': cfg.get('threads_batch_effective'),
            'effective_configuration_verified': cfg.get('effective_configuration_verified'),
            'requested_gpu_layers': cfg.get('requested_gpu_layers'),
            'effective_gpu_layers': cfg.get('effective_gpu_layers'),
            'expert_residency_strategy': cfg.get('expert_residency_strategy'),
            'gpu_within_admission': cfg.get('gpu_within_admission'),
            'requested_strategy': pol.get('requested_strategy'),
            'admitted_strategy': pol.get('admitted_strategy'),
            'effective_strategy': pol.get('effective_strategy'),
            'fallback_policy': pol.get('fallback_policy'),
            'automatic_strategy_switching': pol.get('automatic_strategy_switching'),
            'peaks': snap.get('peaks'),
            'unload_report': snap.get('last_unload_report') if key == 'close' else None,
        }
    for req in r.get('requests', []):
        b = (req.get('outcome') or {}).get('bounded') or {}
        g = b.get('generation') or {}
        st = g.get('stats') or {}
        t = b.get('timing_breakdown') or {}
        cs = b.get('checkpoint_observation_stats') or {}
        pt = (b.get('performance_summary') or {}).get('provider_timing') or {}
        out['requests'].append({
            'id': (req.get('spec') or {}).get('id'),
            'observation_profile': (req.get('spec') or {}).get('observation_profile'),
            'expectation_met': req.get('expectation_met'),
            'accepted': b.get('accepted'),
            'successful': b.get('successful'),
            'stop_reason': b.get('stop_reason'),
            'token_ids': g.get('token_ids'),
            'text': g.get('text'),
            'generated_tokens': st.get('generated_tokens'),
            'storage_read_bytes': st.get('storage_read_bytes'),
            'major_faults': st.get('major_faults'),
            'minor_faults': st.get('minor_faults'),
            'generation_tokens_per_second': st.get('generation_tokens_per_second'),
            'decode_tokens_per_second': st.get('decode_tokens_per_second'),
            'prompt_tokens_per_second': st.get('prompt_tokens_per_second'),
            'time_to_first_token_ns': st.get('time_to_first_token_ns'),
            'prompt_processing_ns': st.get('prompt_processing_ns'),
            'decode_ns': st.get('decode_ns'),
            'timing': {k: t.get(k) for k in TIMING_FIELDS if k in t},
            'observation_overhead_ns': (
                t.get('checkpoint_observation_ns', 0)
                + t.get('decode_observation_ns', 0)
                + t.get('token_io_observation_ns', 0)
            ),
            'provider_timing': pt,
            'checkpoint_observation_policy': b.get('checkpoint_observation_policy'),
            'checkpoint_observation_stats': cs,
            'checkpoint_stages': [
                {
                    'stage': o.get('stage'),
                    'kind': o.get('observation_kind'),
                    'guard_evaluated': o.get('guard_evaluated'),
                    'mapping_reused': o.get('mapping_reused'),
                    'mapping_sample_age_ns': o.get('mapping_sample_age_ns'),
                }
                for o in b.get('resource_observations', [])
                if o.get('guard_evaluated')
            ],
            'observation_errors': b.get('observation_errors'),
            'error': b.get('error'),
            'streaming_checks': {
                k: b.get(k) for k in (
                    'streaming_matches_report_text', 'non_streaming_matches_report_text',
                    'prompt_tokens_match_generation',
                ) if k in b
            },
        })
    return out


def main():
    files = [Path(x) for x in sys.argv[1:-1]]
    out_path = Path(sys.argv[-1])
    runs = [summarize(p) for p in files if p.exists()]
    out_path.write_text(json.dumps(runs, indent=2, sort_keys=True) + '\n')
    for run in runs:
        print('===', run['file'], 'success', run['success'], 'elapsed_s', round(run['elapsed_ms'] / 1000, 2), 'wrapper', run['wrapper'].get('breach'), run['wrapper'].get('exit_code'))
        print('  open strategy', run['open'].get('requested_strategy'), run['open'].get('admitted_strategy'), run['open'].get('effective_strategy'), 'threads', run['open'].get('threads_effective'), run['open'].get('threads_batch_effective'))
        for q in run['requests']:
            t = q['timing']
            print(
                ' ', q['id'], q['observation_profile'], 'ok', q['expectation_met'],
                'total_ms', round(t.get('total_request_ns', 0) / 1e6, 1),
                'ckpt_ms', round(t.get('checkpoint_observation_ns', 0) / 1e6, 1),
                'dobs_ms', round(t.get('decode_observation_ns', 0) / 1e6, 1),
                'res_ms', round(t.get('decode_resource_observation_ns', 0) / 1e6, 1),
                'gen_tps', round(q['generation_tokens_per_second'] or 0, 3),
                'storage_GB', round((q['storage_read_bytes'] or 0) / 2**30, 2),
                'guard/full/safety', q['checkpoint_observation_stats'].get('guard_checks'),
                q['checkpoint_observation_stats'].get('full_diagnostic_snapshots'),
                q['checkpoint_observation_stats'].get('safety_guard_snapshots'),
                'reuse', q['checkpoint_observation_stats'].get('mapping_reused_samples'),
                'provider_avail', q['provider_timing'].get('provider_timing_available'),
            )
    print('written', out_path)


if __name__ == '__main__':
    main()
