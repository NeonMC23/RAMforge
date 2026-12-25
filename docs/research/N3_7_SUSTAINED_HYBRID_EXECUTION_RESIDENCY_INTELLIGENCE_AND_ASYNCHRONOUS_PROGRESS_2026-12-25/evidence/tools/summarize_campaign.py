#!/usr/bin/env python3
"""Summarize N3.5 GPU/CPU JSON-lines campaign runs into compact JSON."""
import json
import re
import statistics
import sys
from pathlib import Path

REQUEST_COMMAND_FALLBACK = {
    1: 'capabilities', 2: 'status', 3: 'bounded_cpu', 4: 'gpu_execution',
    5: 'execution_policy', 6: 'generate', 7: 'generate', 8: 'generate',
    9: 'generate', 10: 'generate', 11: 'execution_policy',
    12: 'provider_safety', 13: 'status', 14: 'memory', 15: 'unload',
    16: 'provider_safety', 17: 'execution_policy', 18: 'status',
}


def parse_stdout(path: Path):
    events = {}
    tokens = {}
    for line in path.read_text(errors='replace').splitlines():
        line = line.strip()
        if not line.startswith('{'):
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        cid = obj.get('id')
        ev = obj.get('event')
        if ev == 'token':
            tokens.setdefault(cid, []).append(obj.get('text', ''))
        events.setdefault(cid, []).append(obj)
    return events, tokens


def first_with(events, cid, key):
    for obj in events.get(cid, []):
        if key in obj:
            return obj[key]
    return None


def summarize_run(run_dir: Path):
    wrapper_path = run_dir / 'wrapper.json'
    stdout_path = run_dir / 'stdout.jsonl'
    stderr_path = run_dir / 'stderr.log'
    config_path = run_dir / 'config.json'
    wrapper = json.loads(wrapper_path.read_text()) if wrapper_path.exists() else {}
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    events, token_parts = parse_stdout(stdout_path) if stdout_path.exists() else ({}, {})
    commands = dict(REQUEST_COMMAND_FALLBACK)
    request_specs = {}
    requests_file = config.get('requests_file')
    if requests_file and Path(requests_file).exists():
        commands = {}
        for line in Path(requests_file).read_text().splitlines():
            line = line.strip()
            if not line.startswith('{'):
                continue
            try:
                spec = json.loads(line)
            except Exception:
                continue
            if isinstance(spec.get('id'), int) and ('command' in spec or 'action' in spec):
                commands[spec['id']] = spec.get('command') or spec.get('action')
                request_specs[spec['id']] = spec
    ids_by_command = {}
    for cid in sorted(commands):
        ids_by_command.setdefault(commands[cid], []).append(cid)

    def ids(command):
        return ids_by_command.get(command, [])

    def by_id(cid, key):
        return first_with(events, cid, key) if cid is not None else None
    stderr_text = stderr_path.read_text(errors='replace') if stderr_path.exists() else ''

    status_ids = ids('status')
    bounded_ids = ids('bounded_cpu')
    gpu_ids = ids('gpu_execution')
    policy_ids = ids('execution_policy')
    memory_ids = ids('memory')
    unload_ids = ids('unload')
    safety_ids = ids('provider_safety')
    hybrid_ids = ids('hybrid_pipeline')
    capability_ids = ids('capabilities')

    def gpu_event(cid):
        return {
            k: by_id(cid, k)
            for k in ('contract', 'admission', 'residency', 'last_unload_report')
        }

    def bounded_event(cid):
        return {
            k: by_id(cid, k)
            for k in ('contract', 'admission', 'residency', 'last_unload_report')
        }

    out = {
        'run_dir': str(run_dir),
        'strategy': config.get('strategy', run_dir.name),
        'mode': config.get('mode'),
        'trial': config.get('trial'),
        'model_path': config.get('model_path'),
        'config_command': config.get('command'),
        'config_binary_sha256': config.get('binary_sha256'),
        'wrapper': wrapper,
        'capabilities': by_id(capability_ids[0] if capability_ids else None, 'capabilities'),
        'status_open': by_id(status_ids[0] if status_ids else None, 'status'),
        'bounded_cpu_open': bounded_event(bounded_ids[0] if bounded_ids else None),
        'gpu_execution_open': gpu_event(gpu_ids[0] if gpu_ids else None),
        'execution_policy_open': by_id(policy_ids[0] if policy_ids else None, 'execution_policy'),
        'execution_policy_close': by_id(
            policy_ids[-2] if len(policy_ids) >= 4 else (policy_ids[1] if len(policy_ids) > 1 else None),
            'execution_policy',
        ),
        'gpu_execution_close': gpu_event(gpu_ids[1] if len(gpu_ids) > 1 else None),
        'execution_policy_after_unload': by_id(
            policy_ids[-1] if len(policy_ids) >= 4 else (policy_ids[2] if len(policy_ids) > 2 else None),
            'execution_policy',
        ),
        'status_close': by_id(status_ids[1] if len(status_ids) > 1 else None, 'status'),
        'status_after_unload': by_id(status_ids[2] if len(status_ids) > 2 else None, 'status'),
        'memory': by_id(memory_ids[0] if memory_ids else None, 'memory'),
        'provider_safety_open': by_id(safety_ids[0] if safety_ids else None, 'provider_safety'),
        'provider_safety_after_unload': by_id(safety_ids[-1] if len(safety_ids) > 1 else None, 'provider_safety'),
        'cuda_dynamic_expert_residual_state': by_id(safety_ids[-1] if len(safety_ids) > 1 else None, 'cuda_dynamic_expert_residual_state'),
        'hybrid_pipeline_reports': {
            str(cid): by_id(cid, 'hybrid_pipeline') for cid in hybrid_ids
        },
        'unload': by_id(unload_ids[0] if unload_ids else None, 'unload_report')
            or by_id(unload_ids[0] if unload_ids else None, 'unload'),
        'generations': [],
    }

    admission = out['gpu_execution_open'].get('admission')
    admission_source = 'gpu_execution'
    if not isinstance(admission, dict):
        admission = out['bounded_cpu_open'].get('admission')
        admission_source = 'bounded_cpu'
    out['admission_source'] = admission_source
    out['admission_summary'] = None
    if isinstance(admission, dict):
        out['admission_summary'] = {
            k: admission.get(k)
            for k in (
                'admitted', 'outcome', 'rejection', 'device_id', 'device_total_bytes',
                'device_free_bytes', 'host_available_bytes', 'host_required_bytes',
                'host_required_with_headroom_bytes', 'host_anonymous_required_bytes',
                'projected_total_device_bytes', 'device_remaining_after_admission_bytes',
                'host_remaining_after_admission_bytes', 'selected_gpu_layers',
                'transformer_layers', 'cpu_layers', 'host_resident_routed_expert_bytes',
                'native_moe_cache_configured_bytes', 'projected_moe_cache_bytes',
                'host_expert_staging_bytes', 'expert_residency_strategy',
                'routed_layer_count', 'gpu_routed_layer_count',
            )
        }
        if out['admission_summary']['admitted'] is None and 'admitted' not in admission:
            # Admitted decisions may serialize outcome without a boolean.
            outcome = admission.get('outcome', '')
            if isinstance(outcome, str):
                out['admission_summary']['admitted'] = 'admitted' in outcome.lower() and 'rejected' not in outcome.lower()
        # Preserve full admission for evidence details.
        out['admission_full'] = admission
    residency = out['gpu_execution_open'].get('residency')
    if not isinstance(residency, dict):
        residency = out['bounded_cpu_open'].get('residency')
    if isinstance(residency, dict):
        out['residency_summary'] = {
            k: residency.get(k)
            for k in (
                'within_admission', 'sampled_at_unix_ms', 'effective_gpu_layers',
                'gpu_transformer_layers', 'cpu_transformer_layers', 'output_device_type',
                'native_moe_cache_configured_bytes', 'host_resident_routed_expert_bytes',
                'projected_total_device_bytes', 'device_free_bytes',
                'effective_configuration_verified',
            )
        }
        out['residency_full'] = residency
    else:
        out['residency_summary'] = None

    for cid in ids('generate'):
        objs = events.get(cid, [])
        done = next((o for o in objs if o.get('event') == 'done'), None)
        error = next((o for o in objs if 'error' in o and o.get('error')), None)
        item = {
            'id': cid,
            'request': request_specs.get(cid),
            'done': done,
            'error': error,
            'stream_text': ''.join(token_parts.get(cid, [])),
            'sample_event': None,
        }
        if done is None:
            item['sample_event'] = objs[-1] if objs else None
        out['generations'].append(item)

    # Native/provider stderr facts.
    patterns = {
        'offload_layers': r'load_tensors: offloaded (\d+)/(\d+) layers to GPU',
        'cuda_model_buffers': r'load_tensors:\s+CUDA0 model buffer size\s+=\s+([0-9.]+) MiB',
        'gpu_placement': r'GPU auto placement:.*',
        'moe_cache_size': r'impl:\s+CUDA0 MoE cache size\s+=\s+([0-9.]+) MiB for ([0-9.]+) MiB of host experts, ([0-9.]+)% of the misses on the CPU',
        'moe_cache_stats': r'llama_moe_cache: ubatch <= \d+: hits = (\d+), misses = (\d+) \((\d+) on the CPU\), hit rate = ([0-9.]+)%, uploaded = ([0-9.]+) MiB',
        'moe_direct_io': r'llama_moe_cache: direct I/O: ([0-9.]+) MiB read',
        'external_stats': r'(external residency[^\n]*|async H2D[^\n]*|expert residency[^\n]*)',
        'cuda_error': r'(CUDA error[^\n]*|device-side assert[^\n]*|failed to [^\n]*)',
    }
    stderr_facts = {}
    for key, pattern in patterns.items():
        matches = re.findall(pattern, stderr_text, flags=re.IGNORECASE)
        if matches:
            stderr_facts[key] = matches[-8:]
    out['stderr_facts'] = stderr_facts
    out['stderr_tail'] = '\n'.join(stderr_text.splitlines()[-8:])
    return out


def main():
    root = Path(sys.argv[1])
    runs = []
    for run_dir in sorted(p for p in root.glob('**/wrapper.json')):
        d = run_dir.parent
        if not (d / 'stdout.jsonl').exists():
            continue
        try:
            runs.append(summarize_run(d))
        except Exception as exc:
            runs.append({'run_dir': str(d), 'error': str(exc)})
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else root / 'summary.json'
    out_path.write_text(json.dumps(runs, indent=2, sort_keys=True) + '\n')

    for r in runs:
        if 'error' in r:
            print(r['run_dir'], 'ERROR', r['error'])
            continue
        w = r['wrapper']
        adm = r.get('admission_full') or {}
        res = r.get('residency_full') or {}
        gen_desc = []
        for g in r['generations']:
            if g['done']:
                st = g['done'].get('stats', {})
                gen_desc.append(
                    f"id{g['id']}:tokens={st.get('generated_tokens')}:{st.get('generation_tokens_per_second', 0):.3f}tps"
                )
            elif g['error'] or g['sample_event']:
                gen_desc.append(f"id{g['id']}:ERROR")
        print(
            f"{r['strategy']:<46} exit={w.get('exit_code')} breach={w.get('breach')} "
            f"elapsed={w.get('elapsed_seconds')}s adm={adm.get('outcome')} "
            f"layers={res.get('effective_gpu_layers')}/{res.get('gpu_transformer_layers')} "
            f"gpu_peak={round((w.get('gpu_max_used_bytes') or 0)/2**20,1)}MiB "
            f"anon_peak={round((w.get('peaks', {}).get('anon_footprint_bytes') or 0)/2**20,1)}MiB "
            f"gens=[{', '.join(gen_desc)}]"
        )
    print('summary written to', out_path)


if __name__ == '__main__':
    main()
