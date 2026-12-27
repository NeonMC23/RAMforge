#!/usr/bin/env python3
"""Summarize N3.9 exploratory trace-driven MoE cache/prefetch observations."""
import json
from pathlib import Path
base=Path('/home/neon/Documents/CODE LOCAL/forge/n3-9-evidence/observations/moe-bench-exploratory')
ev=base.parent.parent
out={'note':'Deterministic trace-driven GgufDataSource cache/prefetch benchmark on actual NemoChonk GGUF metadata/expert files (CPU/disk only; not model inference, not live routing). Exploratory under shared-host game/CPU load.','runs':{}}
for p in sorted(base.glob('*.json')):
    if p.stat().st_size==0: continue
    try: d=json.loads(p.read_text())
    except Exception: continue
    st=d.get('stats_after_close') or {}; pf=st.get('prefetch') or {}
    key=p.stem
    out['runs'][key]={
      'workload':d.get('workload_kind'),'workload_name':d.get('workload_name'),'policy':d['config']['prefetch']['policy'],
      'tokens':d.get('trace_demand_slots_total'),'windows_total':d.get('windows_total'),'windows_executed':d.get('windows_executed'),
      'wall_s':round(d.get('wall_ns',0)/1e9,3),
      'demand_windows':st.get('demand_windows'),'demand_requests':st.get('demand_requests'),
      'hits':st.get('demand_hits'),'misses':st.get('demand_misses'),
      'hit_rate_bps':round(10000*st['demand_hits']/st['demand_requests']) if st.get('demand_requests') else None,
      'demand_bytes_requested':st.get('demand_bytes_requested'),'demand_bytes_loaded':st.get('demand_bytes_loaded'),
      'demand_physical_bytes_read':st.get('demand_physical_bytes_read'),
      'evictions':st.get('demand_evictions'),'evicted_bytes':st.get('demand_evicted_bytes'),
      'unique_demand_experts':st.get('observed_unique_demand_experts'),'peak_resident_bytes':st.get('peak_resident_bytes'),
      'reuse_events':st.get('observed_reuse_events'),'reused_experts':st.get('observed_reused_experts'),
      'reuse_distance_max':st.get('observed_reuse_distance_windows_max'),
      'reuse_buckets':{k:st.get(k) for k in ['observed_reuse_distance_1_window','observed_reuse_distance_2_4_windows','observed_reuse_distance_5_16_windows','observed_reuse_distance_over_16_windows']},
      'prefetch':{k:pf.get(k) for k in ['runs','candidates','already_resident','skipped_capacity','skipped_byte_limit','skipped_unit_limit','skipped_budget','attempted','loaded_units','loaded_bytes','useful_units','useful_bytes','wasted_units','wasted_bytes','pending_unused_bytes','failed']}
    }
(ev/'observations/moe_prefetch_analysis.json').write_text(json.dumps(out,indent=1)+'\n')
print(json.dumps({k:{kk:v[kk] for kk in ['workload','policy','hits','misses','hit_rate_bps','wall_s','demand_bytes_loaded','prefetch']} for k,v in out['runs'].items()},indent=1)[:6000])
