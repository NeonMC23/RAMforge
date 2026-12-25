#!/usr/bin/env python3
"""Run paired N3.7 baseline vs N3.8 candidate dense-fixture sustained A/B tests."""
import json, os, subprocess, sys, time
from pathlib import Path
EV=Path('/home/neon/Documents/CODE LOCAL/forge/n3-8-evidence')
REPO=Path('/home/neon/Documents/CODE LOCAL/forge/RAMforge')
def conditions():
    mem={}
    for line in Path('/proc/meminfo').read_text().splitlines():
        k=line.split(':')[0]
        if k in ('MemAvailable','Cached','SwapFree'):
            mem[k]=line.split()[1]
    gpu=subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.total','--format=csv,noheader'],capture_output=True,text=True).stdout.strip()
    return {'loadavg':Path('/proc/loadavg').read_text().strip(),'meminfo_kb':mem,'gpu':gpu}
def main():
    base_bin=Path(sys.argv[1]); cur_bin=Path(sys.argv[2]); pairs=int(sys.argv[3]) if len(sys.argv)>3 else 3
    env=os.environ.copy(); env.update({
        'FORGE_TEST_MODEL':'/home/neon/Documents/CODE LOCAL/forge/target/fixtures/pythia-70m.Q8_0.gguf',
        'FORGE_LLAMA_DIR':'/home/neon/Documents/CODE LOCAL/forge/native',
        'FORGE_LLAMA_BUILD_DIR':'build',
        'LD_LIBRARY_PATH':'/home/neon/Documents/CODE LOCAL/forge/native/build/bin',
    })
    (EV/'fixture').mkdir(parents=True,exist_ok=True)
    conds=[]
    order=[('n37-baseline',base_bin),('n38-candidate',cur_bin)] if pairs%2 else [('n38-candidate',cur_bin),('n37-baseline',base_bin)]
    for p in range(1,pairs+1):
        # alternate pair order ABBA/BAAB style
        seq = order if p%2==1 else list(reversed(order))
        for label,binary in seq:
            before=conditions(); t0=time.time()
            proc=subprocess.run([str(binary),'execution_session_fixture_sustained_workload_matrix','--ignored','--nocapture'],cwd=str(REPO),env=env,capture_output=True,text=True)
            elapsed=time.time()-t0; after=conditions()
            log=EV/'fixture'/f'sustained-ab-{label}-pair{p}.log'
            log.write_text(proc.stdout+proc.stderr)
            print(f'pair {p} {label} rc={proc.returncode} elapsed={elapsed:.2f}s load={before["loadavg"].split()[0]}->{after["loadavg"].split()[0]} gpu={before["gpu"]}',flush=True)
            conds.append({'pair':p,'label':label,'rc':proc.returncode,'elapsed_s':round(elapsed,2),'binary':str(binary),'conditions_before':before,'conditions_after':after})
            if proc.returncode!=0:
                print((proc.stdout+proc.stderr)[-2000:]); return 1
    (EV/'verification'/'sustained-ab-trial-conditions.json').write_text(json.dumps(conds,indent=2)+'\n')
    print('written conditions', len(conds))
    return 0
if __name__=='__main__':
    raise SystemExit(main())
