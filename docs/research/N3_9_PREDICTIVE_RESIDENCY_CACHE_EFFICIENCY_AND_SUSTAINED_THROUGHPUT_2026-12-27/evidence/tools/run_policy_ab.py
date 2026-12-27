#!/usr/bin/env python3
"""Run paired N3.9 NemoChonk balanced vs working-set-first profile trials.

Uses drive_profile.py (launch fresh serve, record per-token timings, CPU/IO/GPU
samples, peaks) and page_residency.py --evict for cold-page-cache starts.
"""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path

EV = Path('/home/neon/Documents/CODE LOCAL/forge/n3-9-evidence')
BIN = EV / 'bin/ramforge-n3.9'
MODEL = '/home/neon/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf'
SHARD2 = '/home/neon/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf'
LIBDIR = '/home/neon/.cache/ramforge-toolchain/root/opt/cuda/lib64:/home/neon/Documents/CODE LOCAL/forge/native/build-cuda/bin:/home/neon/Documents/CODE LOCAL/forge/native/build/bin:/home/neon/.cache/ramforge-toolchain/root/usr/lib'

def cond():
    mem = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        k = line.split(':')[0]
        if k in ('MemAvailable', 'SwapFree', 'Cached'):
            mem[k] = line.split()[1]
    gpu = subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.total','--format=csv,noheader'],capture_output=True,text=True).stdout.strip()
    apps = subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],capture_output=True,text=True).stdout.strip()
    return {'loadavg': Path('/proc/loadavg').read_text().strip(), 'meminfo_kb': mem, 'gpu': gpu, 'gpu_apps': apps}

def wait_free(min_free_mib, timeout_s):
    if min_free_mib <= 0:
        return True
    limit = time.monotonic() + timeout_s
    while True:
        try:
            free = int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).splitlines()[0].strip())
        except Exception:
            free = -1
        if free >= min_free_mib:
            print(f'GPU free {free} MiB >= {min_free_mib} MiB', flush=True)
            return True
        if time.monotonic() >= limit:
            print(f'GPU free {free} MiB < {min_free_mib} MiB after {timeout_s}s; refusing to run', flush=True)
            return False
        time.sleep(5)

def run_one(tag, strategy, req_path, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    summary = outdir / f'{tag}_summary.json'
    stdout = outdir / f'{tag}_stdout.log'
    stderr = outdir / f'{tag}_stderr.log'
    cache_pre = outdir / f'{tag}_cache_pre.txt'
    cfg_path = outdir / f'{tag}_config.json'
    pre = subprocess.run([sys.executable, str(EV/'tools/page_residency.py'), '--evict', MODEL, SHARD2], capture_output=True, text=True)
    cache_pre.write_text(pre.stdout + pre.stderr)
    cmd = [str(BIN), 'serve', MODEL, '--device', 'gpu', '--gpu-auto-layers', '--gpu-expert-residency']
    if strategy == 'working-set-first':
        cmd += ['--gpu-moe-cache-priority', 'working-set-first']
    cmd += ['--context', '8192', '--threads', '2', '--batch', '8', '--ubatch', '8', '--ram', '8G',
            '--no-repack', '--no-prefetch', '--kv-type-k', 'f16', '--kv-type-v', 'f16', '--flash-attn', 'off']
    env = os.environ.copy()
    env.update({'LD_LIBRARY_PATH': LIBDIR, 'FORGE_LLAMA_DIR': '/home/neon/Documents/CODE LOCAL/forge/native', 'FORGE_LLAMA_BUILD_DIR': 'build-cuda',
                'SERVE_GUARD_TIMEOUT_SECONDS': os.environ.get('SERVE_GUARD_TIMEOUT_SECONDS', '300'),
                'SERVE_GUARD_ADMITTED_ANON': os.environ.get('SERVE_GUARD_ADMITTED_ANON', '1209427968'),
                'SERVE_GUARD_AVAILABLE_STOP_BYTES': os.environ.get('SERVE_GUARD_AVAILABLE_STOP_BYTES', str(1024**3)),
                'PROFILE_INTERVAL': os.environ.get('PROFILE_INTERVAL', '0.25')})
    cfg = {'tag': tag, 'strategy': strategy, 'command': cmd, 'binary_sha256': hashlib.sha256(BIN.read_bytes()).hexdigest(),
           'model_path': MODEL, 'requests_file': str(req_path), 'conditions_before': cond(), 'cache_pre': cache_pre.name}
    cfg_path.write_text(json.dumps(cfg, indent=2) + '\n')
    t0 = time.monotonic()
    proc = subprocess.run([sys.executable, str(EV/'tools/drive_profile.py'), str(summary), str(stdout), str(stderr), str(req_path), '--'] + cmd,
                          env=env, capture_output=True, text=True)
    cfg['conditions_after'] = cond(); cfg['driver_rc'] = proc.returncode; cfg['wall_s'] = round(time.monotonic()-t0, 3)
    cfg_path.write_text(json.dumps(cfg, indent=2) + '\n')
    try:
        s = json.loads(summary.read_text())
        print(tag, strategy, 'rc', s.get('exit_code'), 'breach', s.get('breach'), 'elapsed', s.get('elapsed_seconds'), 'prompt', s.get('prompt_s_from_events'), 'decode', s.get('decode_s_from_events'), flush=True)
    except Exception as e:
        print(tag, strategy, 'summary missing', e, flush=True)
    return proc.returncode

def main():
    if len(sys.argv) < 4:
        print('usage: run_policy_ab.py <requests-name e.g. requests_decode32.jsonl> <trial-or-pair-id> <outdir> [--order balanced-first|wsf-first] [--wait-free-mib N] [--wait-timeout-s N]', file=sys.stderr)
        return 2
    req_name, pair_id, outdir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    order = 'balanced-first'; wait_mib = 0; wait_timeout = 120
    if '--order' in sys.argv: order = sys.argv[sys.argv.index('--order')+1]
    if '--wait-free-mib' in sys.argv: wait_mib = int(sys.argv[sys.argv.index('--wait-free-mib')+1])
    if '--wait-timeout-s' in sys.argv: wait_timeout = int(sys.argv[sys.argv.index('--wait-timeout-s')+1])
    req_path = EV / 'requests' / req_name
    if not wait_free(wait_mib, wait_timeout):
        return 3
    order_list = [('balanced','balanced'), ('working-set-first','wsf')] if order == 'balanced-first' else [('working-set-first','wsf'), ('balanced','balanced')]
    for strategy, short in order_list:
        tag = f'p{pair_id}_{short}_{req_name.replace("requests_","").replace(".jsonl","")}'
        run_one(tag, strategy, req_path, outdir)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
