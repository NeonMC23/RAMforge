#!/usr/bin/env python3
import json, os, subprocess, sys, time
from pathlib import Path
EV=Path('/home/neon/Documents/CODE LOCAL/forge/n3-8-evidence')
REPO=Path('/home/neon/Documents/CODE LOCAL/forge/RAMforge')
env=os.environ.copy(); env.update({
 'FORGE_TEST_MODEL':'/home/neon/Documents/CODE LOCAL/forge/target/fixtures/pythia-70m.Q8_0.gguf',
 'FORGE_LLAMA_DIR':'/home/neon/Documents/CODE LOCAL/forge/native',
 'FORGE_LLAMA_BUILD_DIR':'build',
 'LD_LIBRARY_PATH':'/home/neon/Documents/CODE LOCAL/forge/native/build/bin',
})
def conditions():
    mem={}
    for line in Path('/proc/meminfo').read_text().splitlines():
        k=line.split(':')[0]
        if k in ('MemAvailable','Cached','SwapFree'): mem[k]=line.split()[1]
    gpu=subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.total','--format=csv,noheader'],capture_output=True,text=True).stdout.strip()
    return {'loadavg':Path('/proc/loadavg').read_text().strip(),'meminfo_kb':mem,'gpu':gpu}
def main():
    binary=sys.argv[1]; test=sys.argv[2]; prefix=sys.argv[3]; outdir=EV/'fixture'
    conds=[]
    for t in range(1,4):
        before=conditions(); t0=time.time()
        p=subprocess.run([binary,test,'--ignored','--nocapture'],cwd=str(REPO),env=env,capture_output=True,text=True)
        elapsed=time.time()-t0; after=conditions()
        (outdir/f'{prefix}-trial{t}.log').write_text(p.stdout+p.stderr)
        print(prefix,t,'rc',p.returncode,'elapsed',round(elapsed,2),'load',before['loadavg'].split()[0],'->',after['loadavg'].split()[0],'gpu',before['gpu'],flush=True)
        conds.append({'trial':t,'rc':p.returncode,'elapsed_s':round(elapsed,2),'binary':binary,'conditions_before':before,'conditions_after':after})
        if p.returncode!=0:
            print((p.stdout+p.stderr)[-2000:]); return 1
    (EV/'verification'/'fixture-trial-conditions.json').write_text(json.dumps(conds,indent=2)+'\n')
    return 0
if __name__=='__main__': raise SystemExit(main())
