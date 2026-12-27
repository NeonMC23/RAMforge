#!/usr/bin/env python3
"""Summarize one FC-ASYNC-13 drive_profile session: admission/residency, tensor placement, per-request stats."""
import json, re, sys, statistics, os

def pct(a, p):
    if not a: return None
    s=sorted(a); return s[min(len(s)-1, int(p*(len(s)-1)))]

def parse(tag):
    out={}
    stdout=tag+'_stdout.log'; stderr=tag+'_stderr.log'; summary=tag+'_summary.json'
    out['tag']=tag
    if os.path.exists(summary):
        s=json.load(open(summary))
        out['exit_code']=s.get('exit_code'); out['timeout']=s.get('timeout'); out['breach']=s.get('breach')
        out['load_start']=s.get('load_start'); out['elapsed_seconds']=s.get('elapsed_seconds')
        out['cpu_seconds_total']=s.get('cpu_seconds_total'); out['peaks']=s.get('peaks')
        out['gpu_start']=s.get('gpu_start'); out['mem_start']=s.get('mem_start')
    adm=None; res=None; mems=[]; dones=[]; errors=[]
    if os.path.exists(stdout):
        for line in open(stdout):
            try: o=json.loads(line)
            except Exception: continue
            ev=o.get('event')
            if ev=='result' and o.get('admission') and adm is None:
                adm=o.get('admission'); res=o.get('residency')
            if ev=='result' and o.get('gpu_observability'):
                mems.append((o.get('id'), o['gpu_observability']))
            if ev=='done': dones.append(o)
            if ev=='error': errors.append(o)
    out['errors']=errors
    if adm:
        keys=['device_free_bytes','projected_total_device_bytes','projected_model_bytes','projected_model_bytes_before_host_residency','host_resident_routed_expert_bytes','host_resident_routed_layer_count','projected_moe_cache_bytes','moe_cache_required_bytes','moe_cache_retention_target','moe_only_transformer_layers','max_prefill_ubatch_tokens','projected_device_context_state_bytes','projected_host_context_state_bytes','projected_compute_bytes','host_required_bytes','within_admission' if False else 'outcome']
        out['admission']={k:adm.get(k) for k in keys}
        out['admission']['notes']=[n for n in adm.get('notes',[]) if 'MoE' in n or 'context/state' in n or 'host-resident' in n or 'hybrid' in n]
    if res:
        keys=['effective_gpu_layers','gpu_transformer_layers','cpu_transformer_layers','expert_residency_strategy','admitted_projected_device_bytes','observed_gpu_model_bytes','observed_gpu_context_bytes','observed_gpu_compute_bytes','observed_gpu_total_bytes','within_admission','moe_only_transformer_layers','moe_only_host_tensor_count','moe_only_host_tensor_bytes','moe_only_host_tensors_verified','host_resident_routed_expert_bytes','native_moe_cache_configured_bytes','layer_devices']
        out['residency']={k:res.get(k) for k in keys}
        out['residency']['host_resident_experts']=res.get('host_resident_experts')
        out['residency']['detail']=res.get('detail')
    # memory tensor classification from last memory event (id after requests) and first memory event
    if mems:
        def parse_mem(go):
            layers={}
            for e in go.get('layers',[]):
                L=e.get('layer')
                layers.setdefault('null' if L is None else str(L), []).append({
                    'buf':e.get('buffer_type'),'bytes':e.get('bytes'),'tensors':e.get('tensor_count'),
                    'host':e.get('host'),'file_backed':e.get('file_backed_bytes')})
            bufs={}
            for b in go.get('buffers',[]):
                bufs[b.get('buffer_type')]={
                    'model_bytes':b.get('model_bytes'),'context_bytes':b.get('context_bytes'),
                    'compute_bytes':b.get('compute_bytes'),'total_bytes':b.get('total_bytes')}
            return {'layers':layers,'buffers':bufs}
        out['memory_first']=parse_mem(mems[0][1])
        out['memory_last']=parse_mem(mems[-1][1])
        # classification checks for full mixed placement
        layers=out['memory_last']['layers']
        checks={}
        checks['layers_3_23_only_cpu_mapped']=all(
            all(x['buf']=='CPU_Mapped' and x['host'] and x['file_backed']==x['bytes'] for x in layers.get(str(i),[]))
            for i in range(3,24)) and all(str(i) in layers for i in range(3,24))
        checks['layers_24_39_have_cuda0']=all(any(x['buf']=='CUDA0' for x in layers.get(str(i),[])) for i in range(24,40))
        checks['all_routed_layers_have_cpu_mapped_experts']=all(any(x['buf']=='CPU_Mapped' for x in layers.get(str(i),[])) for i in [3,4,5,7,8,9,10,12,13,14,15,17,18,19,20,22,23,24,25,27,28,29,30,32,33,34,36,37])
        checks['output_has_cuda0']=any(x['buf']=='CUDA0' for x in layers.get('null',[]))
        out['placement_checks']=checks
    # per-request done summary
    douts=[]
    for d in dones:
        st=d.get('stats',{})
        ti=st.get('token_io',[])
        dec=[e for e in ti if e.get('phase')=='decode']
        times=[e['elapsed_ns']/1e9 for e in dec]
        ws=sorted(times[4:]) if len(times)>4 else sorted(times)
        douts.append({
            'id':d.get('id'),'prompt_tokens':st.get('prompt_tokens'),'generated_tokens':st.get('generated_tokens'),
            'stop_reason':st.get('stop_reason'),
            'prompt_s':round(st.get('prompt_processing_ns',0)/1e9,3),
            'decode_s':round(st.get('decode_ns',0)/1e9,3) if st.get('decode_ns') is not None else None,
            'total_s':round(st.get('total_generation_ns',0)/1e9,3),
            'ttft_s':round(st.get('time_to_first_token_ns',0)/1e9,3),
            'decode_tps':round(st.get('decode_tokens_per_second') or 0,3),
            'gen_tps':round(st.get('generation_tokens_per_second') or 0,3),
            'prompt_tps':round(st.get('prompt_tokens_per_second') or 0,3),
            'prompt_storage_gb':round(sum(e.get('storage_read_bytes',0) for e in ti if e.get('phase')=='prompt')/1e9,3),
            'decode_storage_gb':round(sum(e.get('storage_read_bytes',0) for e in ti if e.get('phase')=='decode')/1e9,3),
            'decode_rchar_gb':round(sum(e.get('rchar_bytes',0) for e in ti if e.get('phase')=='decode')/1e9,3),
            'per_token_n':len(times),'first_token_s':round(times[0],3) if times else None,
            'median_s':round(statistics.median(times),3) if times else None,
            'p90_s':round(pct(times,0.9),3) if times else None,'max_s':round(max(times),3) if times else None,
            'mean_s':round(statistics.mean(times),3) if times else None,
            'steady_median_s':round(statistics.median(ws),3) if ws else None,
            'steady_p90_s':round(pct(ws,0.9),3) if ws else None,'steady_mean_s':round(statistics.mean(ws),3) if ws else None,
            'anonymous_bytes':st.get('anonymous_bytes'),'swap_bytes':st.get('swap_bytes'),
            'rss_after_bytes':st.get('rss_after_bytes'),'major_faults':st.get('major_faults'),'minor_faults':st.get('minor_faults'),
            'token_ids':d.get('token_ids'),'text':d.get('text'),
        })
    out['requests']=douts
    # stderr native metrics
    if os.path.exists(stderr):
        txt=open(stderr).read()
        out['native']={
            'auto_lines':re.findall(r'GPU auto placement:[^\n]*',txt),
            'moe_cache_lines':re.findall(r'(?:impl: \d+ layers[^\n]*|llama_moe_cache:[^\n]*)',txt),
            'direct_io_mib':[float(x) for x in re.findall(r'direct I/O: ([0-9.]+) MiB',txt)],
        }
    return out

if __name__=='__main__':
    res=[parse(t) for t in sys.argv[1:]]
    if len(res)==1:
        print(json.dumps(res[0],indent=2))
    else:
        for r in res:
            print(json.dumps({k:r.get(k) for k in ['tag','exit_code','breach','load_start','elapsed_seconds','cpu_seconds_total','admission','residency','placement_checks','requests','native','peaks'] if k in r},indent=2))
