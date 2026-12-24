#!/usr/bin/env python3
import json, glob, os
from pathlib import Path
EV = Path('/var/tmp/fc-async09-evidence')

def load_summary(name):
    p = EV / f'{name}_summary.json'
    return json.load(open(p)) if p.exists() else None

def parse_stdout(name):
    p = EV / f'{name}_stdout.log'
    events=[]
    if p.exists():
        for l in p.read_text().splitlines():
            try: events.append(json.loads(l))
            except Exception: pass
    return events

def run_info(name):
    s = load_summary(name) or {}
    ev = parse_stdout(name)
    adm=None; res=None; gens=[]; unload=None; statuses=[]; caps=None
    for o in ev:
        if o.get('event')=='result' and o.get('admission'):
            adm=o['admission']; res=o.get('residency')
        if o.get('event')=='result' and 'unload_report' in o:
            unload=o['unload_report']
        if o.get('event')=='result' and 'status' in o:
            statuses.append(o['status'])
        if o.get('event')=='done':
            st=o.get('stats') or {}
            gens.append({'id':o.get('id'),'tokens':o.get('token_ids'),'text':o.get('text'),
                         'eff_ctx':o.get('effective_context_tokens'),'eff_batch':o.get('effective_batch_tokens'),
                         'eff_ubatch':o.get('effective_ubatch_tokens'),
                         **{k:st.get(k) for k in ['prompt_tokens','generated_tokens','prompt_processing_ns','decode_ns','generation_tokens_per_second','decode_tokens_per_second','stop_reason','storage_read_bytes','major_faults']}})
    return {
        'guard': {k:s.get(k) for k in ['exit_code','breach','elapsed_seconds','gpu_max_used_bytes','gpu_min_free_bytes','min_host_available_bytes']},
        'peaks': s.get('peaks'),
        'admission': adm,
        'residency': res,
        'generated': gens,
        'unload': unload,
        'statuses': statuses,
    }

def short_guard(info):
    g=info['guard']; p=info.get('peaks') or {}
    return {'exit_code':g.get('exit_code'),'breach':g.get('breach'),'elapsed_seconds':g.get('elapsed_seconds'),
            'gpu_max_used_bytes':g.get('gpu_max_used_bytes'),'gpu_min_free_bytes':g.get('gpu_min_free_bytes'),
            'min_host_available_bytes':g.get('min_host_available_bytes'),'peak_anon_bytes':p.get('anon_footprint_bytes')}

def adm_short(a):
    if not a: return None
    keys=['outcome','rejection','requested_gpu_layers','offloaded_transformer_layers','context_state_placement',
          'projected_model_bytes','host_resident_routed_expert_bytes','host_resident_routed_layer_count',
          'projected_context_state_bytes','projected_device_context_state_bytes','projected_host_context_state_bytes',
          'projected_compute_bytes','projected_moe_cache_bytes','moe_cache_required_bytes','moe_cache_bytes_auto','max_prefill_ubatch_tokens',
          'projected_total_device_bytes','device_total_bytes','device_free_bytes','device_remaining_after_admission_bytes',
          'host_available_bytes','host_required_bytes','host_remaining_after_admission_bytes','expert_residency_strategy']
    out={k:a.get(k) for k in keys}
    if isinstance(out.get('rejection'),dict):
        out['rejection']={k:out['rejection'].get(k) for k in ['code','detail']}
    return out

def res_short(r):
    if not r: return None
    keys=['requested_gpu_layers','effective_gpu_layers','gpu_transformer_layers','cpu_transformer_layers',
          'observed_gpu_model_bytes','observed_gpu_context_bytes','observed_gpu_compute_bytes','observed_gpu_total_bytes',
          'observed_gpu_host_context_bytes','observed_gpu_host_compute_bytes','admitted_projected_device_bytes',
          'within_admission','expert_residency_strategy','native_moe_cache_configured_bytes',
          'host_resident_routed_expert_bytes']
    return {k:r.get(k) for k in keys}

out={}
for name in ['final_ab_base1','final_ab_base2','final_ab_auto1','final_ab_auto2','pair_A1','pair_A2','pair_B1','pair_B2','final_auto_prompt61','final_explicit_auto_prompt61','final_auto_long532','final_auto_long132','final_auto_long132_lowfree','final_auto_deepseek','final_external']:
    info=run_info(name)
    out[name]={'guard':short_guard(info),'admission':adm_short(info['admission']),'residency':res_short(info['residency']),
               'generated':info['generated'],'statuses':info['statuses'],'unload':info['unload']}
Path('/var/tmp/fc-async09-evidence/run_summary_final.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2)[:12000])
