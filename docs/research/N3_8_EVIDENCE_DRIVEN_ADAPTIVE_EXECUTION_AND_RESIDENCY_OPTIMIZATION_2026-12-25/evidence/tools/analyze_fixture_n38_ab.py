#!/usr/bin/env python3
"""Analyze paired N3.7 baseline vs N3.8 candidate SUSTAINED_MATRIX logs."""
import json, statistics, sys
from pathlib import Path
EV=Path('/home/neon/Documents/CODE LOCAL/forge/n3-8-evidence')
FIELDS=['total_request_ns','preflight_ns','hybrid_pipeline_ns','decode_observation_ns','decode_resource_observation_ns','checkpoint_observation_ns','observation_overhead_ns','provider_decode_call_ns','provider_synchronize_ns','sampling_ns','unattributed_request_ns','ramforge_observed_stage_ns','time_to_first_token_ns','decode_ns','generation_tokens_per_second','storage_read_bytes','minor_faults','major_faults','anonymous_bytes','rss_after_bytes']
def percentile(vals,p):
    if not vals: return None
    idx=(len(vals)*p+99)//100-1
    return vals[max(0,min(idx,len(vals)-1))]
def dist(vals):
    vals=sorted(v for v in vals if v is not None)
    if not vals: return {'samples':0,'min':None,'p50':None,'p90':None,'p95':None,'p99':None,'max':None,'mean':None}
    return {'samples':len(vals),'min':vals[0],'p50':percentile(vals,50),'p90':percentile(vals,90),'p95':percentile(vals,95),'p99':percentile(vals,99),'max':vals[-1],'mean':sum(vals)/len(vals)}
def parse(paths):
    rows={}
    for path in paths:
        for line in Path(path).read_text(errors='replace').splitlines():
            if not line.startswith('SUSTAINED_MATRIX '): continue
            o=json.loads(line[len('SUSTAINED_MATRIX '):])
            label='n37-baseline' if '-n37-baseline-' in path.name else 'n38-candidate'
            rows.setdefault((label,str(o['profile'])),[]).append((path.name,o))
    return rows
def summarize(rows):
    out={}
    for (label,profile),trials in sorted(rows.items()):
        fields={}
        for f in FIELDS:
            per_trial=[]; pooled=[]
            for _,o in trials:
                vals=[s.get(f) for s in o['samples'] if s.get(f) is not None]
                pooled.extend(vals)
                if vals: per_trial.append(statistics.median(vals))
            fields[f]={'trial_medians':per_trial,'median_of_trial_medians':statistics.median(per_trial) if per_trial else None,'pooled':dist(pooled)}
        out.setdefault(profile,{}).setdefault(label,{
            'trials':len(trials),'samples_per_trial':[len(o['samples']) for _,o in trials],
            'token_ids':trials[0][1].get('token_ids'),'text':trials[0][1].get('text'),
            'token_ids_identical':len({tuple(o['token_ids'] or []) for _,o in trials})==1,
            'text_identical':len({o['text'] for _,o in trials})==1,
            'context_reset':[o.get('context_reset') for _,o in trials],
            'unload_states':[o.get('unload_state_after') for _,o in trials],
            'unload_errors':[o.get('unload_errors') for _,o in trials],
            'fields':fields,
            'peaks':[o.get('peaks') for _,o in trials],
        })
    return out
def main():
    rows=parse(sorted((EV/'fixture').glob('sustained-ab-*.log')))
    summary=summarize(rows)
    deltas={}
    for profile,labels in summary.items():
        if 'n37-baseline' not in labels or 'n38-candidate' not in labels: continue
        d={}
        for f in FIELDS:
            a=labels['n37-baseline']['fields'][f]['median_of_trial_medians']
            b=labels['n38-candidate']['fields'][f]['median_of_trial_medians']
            if a is not None and b is not None:
                d[f]={'n37':a,'n38':b,'delta':b-a,'pct':((b-a)/a*100) if a else None}
        deltas[profile]=d
    result={'baseline':'N3.7 published commit 5fb9fdf implementation tree','candidate':'N3.8 final implementation tree','profiles':summary,'deltas':deltas,
            'outputs_equal':all(summary[p]['n37-baseline']['token_ids']==summary[p]['n38-candidate']['token_ids'] and summary[p]['n37-baseline']['text']==summary[p]['n38-candidate']['text'] for p in summary if 'n37-baseline' in summary[p] and 'n38-candidate' in summary[p])}
    out=EV/'fixture'/'sustained-ab-analysis.json'; out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    (EV/'verification'/'sustained-ab-analysis.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    for p,d in sorted(deltas.items()):
        print('===',p)
        for f in ['total_request_ns','preflight_ns','hybrid_pipeline_ns','decode_observation_ns','observation_overhead_ns','sampling_ns','provider_decode_call_ns','unattributed_request_ns','generation_tokens_per_second']:
            if f in d:
                x=d[f]; scale=1e6 if f.endswith('_ns') else 1
                print(f' {f:30s} {x["n37"]/scale:10.3f} -> {x["n38"]/scale:10.3f} {x["pct"]:+7.1f}%')
        print(' tokens/text equal:',result['outputs_equal'])
    print('written',out)
if __name__=='__main__':
    raise SystemExit(main())
