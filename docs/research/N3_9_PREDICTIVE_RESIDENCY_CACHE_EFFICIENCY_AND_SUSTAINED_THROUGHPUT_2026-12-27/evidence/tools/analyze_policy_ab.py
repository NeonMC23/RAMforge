#!/usr/bin/env python3
"""Analyze N3.9 balanced vs working-set-first NemoChonk profile pairs."""
import json, re, sys, statistics
from pathlib import Path

def read_json(p, default=None):
    try: return json.loads(Path(p).read_text())
    except Exception: return default

def native_info(stderr_path):
    txt = Path(stderr_path).read_text(errors='replace') if Path(stderr_path).exists() else ''
    out = {'raw_cache_lines': [l.strip() for l in txt.splitlines() if 'llama_moe_cache' in l][:12]}
    m = re.search(r'llama_moe_cache: ubatch <= 8: hits = (\d+), misses = (\d+) \((\d+) on the CPU\), hit rate = ([0-9.]+)%, uploaded = ([0-9.]+) MiB', txt)
    if m: out['small'] = {'hits': int(m[1]), 'misses': int(m[2]), 'hit_rate': float(m[4]), 'uploaded_mib': float(m[5])}
    m = re.search(r'llama_moe_cache: ubatch\s+> 8: hits = (\d+), misses = (\d+) \((\d+) on the CPU\), hit rate = ([0-9.]+)%, uploaded = ([0-9.]+) MiB', txt)
    if m: out['large'] = {'hits': int(m[1]), 'misses': int(m[2]), 'hit_rate': float(m[4]), 'uploaded_mib': float(m[5])}
    m = re.search(r'llama_moe_cache: direct I/O: ([0-9.]+) MiB read', txt)
    if m: out['direct_io_mib'] = float(m[1])
    m = re.search(r'impl: ([0-9.]+) GiB of mmap\'d host experts, ([0-9.]+) GiB of memory available, direct I/O (on|off)', txt)
    if m: out['reader'] = {'mapped_gib': float(m[1]), 'mem_avail_gib': float(m[2]), 'direct_io': m[3]}
    m = re.search(r'llama_context: reserve took ([0-9.]+) ms, sched copies = (\d+)', txt)
    if m: out['reserve_ms'] = float(m[1])
    m = re.search(r'MoE cache auto-balanced placement \(priority=([^)]+)\): target one-token routed-expert working-set cache budget (\d+) bytes \(admitted (\d+) bytes; target_completed=(\w+)\); full-GPU non-expert layers start at layer (\d+); MoE-only device layers \[([^\]]*)\]', txt)
    if m: out['placement_note'] = {'priority': m[1], 'target_bytes': int(m[2]), 'admitted_bytes': int(m[3]), 'target_completed': m[4]=='true', 'full_gpu_start': int(m[5]), 'moe_only_layers': [int(x.strip()) for x in m[6].split(',') if x.strip()]}
    return out

def summarize(summary_path, stdout_path, stderr_path):
    s = read_json(summary_path, {}) or {}
    events = []
    if Path(stdout_path).exists():
        for line in Path(stdout_path).read_text(errors='replace').splitlines():
            try: events.append(json.loads(line))
            except Exception: pass
    out = {
        'summary_path': str(summary_path), 'exit_code': s.get('exit_code'), 'timeout': s.get('timeout'), 'breach': s.get('breach'),
        'elapsed_s': s.get('elapsed_seconds'), 'cpu_s': s.get('cpu_seconds_total'), 'load_start': s.get('load_start'), 'load_end': s.get('load_end'),
        'mem_start': s.get('mem_start'), 'mem_end': s.get('mem_end'), 'gpu_start': s.get('gpu_start'), 'peaks': s.get('peaks'),
        'prompt_s': s.get('prompt_s_from_events'), 'decode_s': s.get('decode_s_from_events'),
        'prompt_samples': s.get('prompt_samples'), 'decode_samples': s.get('decode_samples'),
        'token_intervals_s': s.get('token_intervals_s'),
    }
    done = [e for e in events if e.get('event') == 'done']
    out['dones'] = []
    for d in done:
        st = d.get('stats') or {}
        ti = st.get('token_io') or []
        def sm(lst, k): return sum(int(x.get(k) or 0) for x in lst)
        prompt = [x for x in ti if x.get('phase') == 'prompt']; dec = [x for x in ti if x.get('phase') == 'decode']
        out['dones'].append({
            'id': d.get('id'), 'token_ids': d.get('token_ids'), 'text': d.get('text'),
            'prompt_tokens': st.get('prompt_tokens'), 'generated_tokens': st.get('generated_tokens'), 'stop_reason': st.get('stop_reason'),
            'prompt_s': round((st.get('prompt_processing_ns') or 0)/1e9, 3), 'decode_s': round((st.get('decode_ns') or 0)/1e9, 3),
            'total_s': round((st.get('total_generation_ns') or 0)/1e9, 3), 'ttft_s': round((st.get('time_to_first_token_ns') or 0)/1e9, 3),
            'prompt_storage_bytes': sm(prompt, 'storage_read_bytes'), 'decode_storage_bytes': sm(dec, 'storage_read_bytes'),
            'prompt_rchar_bytes': sm(prompt, 'rchar_bytes'), 'decode_rchar_bytes': sm(dec, 'rchar_bytes'),
            'generation_tokens_per_second': (st.get('generated_tokens') or 0) / ((st.get('decode_ns') or 1)/1e9) if st.get('decode_ns') and st.get('generated_tokens') else None,
            'storage_read_bytes': st.get('storage_read_bytes'), 'rchar_bytes': st.get('rchar_bytes'),
        })
    for e in events:
        if e.get('event') == 'result' and e.get('admission'):
            a = e['admission']; r = e.get('residency') or {}
            out['admission'] = {k: a.get(k) for k in ['outcome','rejection','offloaded_transformer_layers','host_resident_routed_layer_count','projected_model_bytes','projected_moe_cache_bytes','moe_cache_required_bytes','moe_cache_bytes_auto','moe_cache_priority','moe_cache_retention_target','moe_cache_retention_target_completed','moe_cache_nonexpert_device_fraction_bps','moe_only_transformer_layers','max_prefill_ubatch_tokens','projected_total_device_bytes','device_free_bytes','device_remaining_after_admission_bytes','host_required_bytes']}
            out['residency'] = {k: r.get(k) for k in ['effective_gpu_layers','gpu_transformer_layers','cpu_transformer_layers','observed_gpu_total_bytes','observed_gpu_model_bytes','observed_gpu_context_bytes','observed_gpu_compute_bytes','observed_gpu_host_context_bytes','observed_gpu_host_compute_bytes','within_admission','moe_only_transformer_layers','moe_only_host_tensor_count','moe_only_host_tensor_bytes','moe_only_host_tensors_verified','native_moe_cache_configured_bytes']}
            out['admission_notes'] = [n for n in (a.get('notes') or []) if any(w in n.lower() for w in ['auto-balanced','auto-sized','ubatch','moe-only'])]
        if e.get('event') == 'result' and e.get('unload_report'):
            u = e['unload_report']; out['unload'] = {'state_after': u.get('state_after'), 'errors': u.get('errors'), 'maps_before': (u.get('mapping_before') or {}).get('mapping_count'), 'maps_after': (u.get('mapping_after') or {}).get('mapping_count')}
    out['native'] = native_info(stderr_path)
    # steady decode intervals (exclude first 4) from profile summary
    ti = s.get('token_intervals_s') or []
    if len(ti) > 4:
        st = ti[4:]
        out['steady_intervals'] = {'n': len(st), 'mean': round(statistics.mean(st),4), 'median': round(statistics.median(st),4), 'p90': round(sorted(st)[max(0,int(0.9*len(st))-1)],4), 'min': min(st), 'max': max(st)}
    return out

def main():
    if len(sys.argv) < 2:
        print('usage: analyze_policy_ab.py <pair-dir> [out.json]', file=sys.stderr); return 2
    d = Path(sys.argv[1]); out = {'runs': {}, 'pairs': []}
    tags = sorted({p.name[:-len('_summary.json')] for p in d.glob('*_summary.json')})
    for tag in tags:
        out['runs'][tag] = summarize(d/f'{tag}_summary.json', d/f'{tag}_stdout.log', d/f'{tag}_stderr.log')
        c = read_json(d/f'{tag}_config.json', {})
        out['runs'][tag]['config'] = c
    # Pair by workload suffix in tag (pX_balanced_32 vs pX_wsf_32)
    by_work = {}
    for tag, r in out['runs'].items():
        strat = 'working-set-first' if '_wsf_' in tag else 'balanced'
        work = tag.rsplit('_',1)[-1]
        by_work.setdefault(work, {}).setdefault(strat, []).append(tag)
    for work, map_ in sorted(by_work.items()):
        b = sorted(map_.get('balanced', [])); w = sorted(map_.get('working-set-first', []))
        out['pairs'].append({'workload': work, 'balanced_tags': b, 'working_set_first_tags': w})
    text = json.dumps(out, indent=1)
    if len(sys.argv) >= 3: Path(sys.argv[2]).write_text(text+'\n')
    else: print(text)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
