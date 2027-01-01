#!/usr/bin/env python3
import json, os, subprocess, sys, time, signal
EV='/var/tmp/ramforge-moe-residency-evidence'
MODEL='/mnt/ssd-2tb/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf'
env=os.environ.copy()
env['LD_LIBRARY_PATH']='/var/tmp/ramforge-nemochonk-native/build-cuda/bin:/home/neon/.cache/ramforge-toolchain/root/opt/cuda/targets/x86_64-linux/lib:/home/neon/.cache/ramforge-toolchain/root/usr/lib:'+env.get('LD_LIBRARY_PATH','')
binpath=sys.argv[1] if len(sys.argv)>1 else EV+'/fix1_ramforge'
tag=sys.argv[2] if len(sys.argv)>2 else 'fix1_cancel'
stderr=open(f'{EV}/{tag}_stderr.log','wb')
argv=[binpath,'serve',MODEL,'--device','gpu','--gpu-auto-layers','--gpu-expert-residency','--context','8192','--threads','2','--ram','8G','--no-repack','--no-prefetch','--kv-type-k','f16','--kv-type-v','f16','--flash-attn','off']
p=subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stderr,text=True,bufsize=1,start_new_session=True,env=env)
def send(o):
    p.stdin.write(json.dumps(o)+'\n'); p.stdin.flush()
def read_until(pred, timeout=120):
    out=[]; deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        line=p.stdout.readline()
        if not line: return out, None
        o=json.loads(line); out.append(o)
        if pred(o): return out, o
    return out, None
records=[]
t0=time.monotonic()
send({'id':1,'command':'capabilities'})
ev,_=read_until(lambda o:o.get('id')==1 and o.get('event')=='result',120); records.append(('capabilities',ev[-1] if ev else None))
send({'id':2,'command':'gpu_execution'})
ev,_=read_until(lambda o:o.get('id')==2 and o.get('event')=='result',60); records.append(('gpu_execution',ev[-1] if ev else None))
send({'id':3,'command':'generate','prompt':'Memory bandwidth limits inference for large mixture-of-experts models on a laptop because','max_tokens':64,'temperature':0.0})
t_gen=time.monotonic()
tokens=[]
while True:
    line=p.stdout.readline()
    if not line:
        print('EOF while generating'); break
    o=json.loads(line)
    records.append(('gen_event',o))
    if o.get('event')=='token':
        tokens.append((time.monotonic()-t_gen,o.get('text')))
        if len(tokens)>=3:
            t_cancel=time.monotonic()
            p.stdin.write('{"command":"cancel"}\n'); p.stdin.flush()
            break
# read until cancelled or done
terminal=None
deadline=time.monotonic()+120
while time.monotonic()<deadline:
    line=p.stdout.readline()
    if not line: break
    o=json.loads(line); records.append(('post_cancel',o))
    if o.get('event')=='token': tokens.append((time.monotonic()-t_gen,o.get('text')))
    if o.get('id')==3 and o.get('event') in ('cancelled','done','error'):
        terminal=o; break
t_cancel_done=time.monotonic()
# drain queued cancel response maybe id0
# send unload and status
send({'id':4,'command':'unload'})
ev,_=read_until(lambda o:o.get('id')==4 and o.get('event')=='result',60)
unload=ev[-1] if ev else None
send({'id':5,'command':'status'})
ev,_=read_until(lambda o:o.get('id')==5 and o.get('event')=='result',60)
status=ev[-1] if ev else None
p.stdin.close()
try: p.wait(timeout=10)
except Exception: p.kill(); p.wait()
stderr.close()
out={'argv':argv,'exit_code':p.returncode,'tokens_before_terminal':len(tokens),'token_events':tokens,'terminal':terminal,'unload_report':(unload or {}).get('unload_report'),'status_state':(status or {}).get('status',{}).get('state'),'cancel_to_terminal_s':round(t_cancel_done-t_cancel,3),'elapsed_s':round(time.monotonic()-t0,3),'events':records}
json.dump(out,open(f'{EV}/{tag}_summary.json','w'),indent=2)
print(json.dumps({k:out[k] for k in ['exit_code','tokens_before_terminal','cancel_to_terminal_s','elapsed_s','status_state']},indent=2))
print('terminal:',json.dumps(terminal,indent=2)[:1000])
print('unload:',json.dumps({k:out['unload_report'].get(k) for k in ['state_after','errors','model_present_after','session_present_after','mapping_before','mapping_after']} if out['unload_report'] else None,indent=2)[:2000])
