#!/usr/bin/env python3
"""Run N3.8 lifecycle JSON-lines validation (context reset, unload, reload, safety, adaptive)."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

EV = Path('/home/neon/Documents/CODE LOCAL/forge/n3-8-evidence')
BIN = EV / 'bin/ramforge-n3.8'
GUARD = EV / 'tools/serve_guard_gpu.py'
REQUESTS = EV / 'requests/requests-n38-lifecycle.jsonl'
TARGET = '/home/neon/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf'
CPU_LIBS = '/home/neon/Documents/CODE LOCAL/forge/native/build/bin'
CUDA_LIBS = '/home/neon/.cache/ramforge-toolchain/root/opt/cuda/lib64:/home/neon/Documents/CODE LOCAL/forge/native/build-cuda/bin:/home/neon/.cache/ramforge-toolchain/root/usr/lib:' + CPU_LIBS


def specs():
    base_cuda = [str(BIN), 'serve', TARGET, '--device', 'gpu',
                 '--context', '64', '--threads', '2', '--batch', '1', '--ubatch', '1',
                 '--ram', '8G', '--no-repack', '--no-prefetch',
                 '--kv-type-k', 'f16', '--kv-type-v', 'f16', '--flash-attn', 'off']
    return [
        {
            'name': 'nemochonk-cpu-bounded-lifecycle',
            'mode': 'cpu_bounded_lifecycle',
            'cmd': [str(BIN), 'serve', '--bounded-cpu', '--context', '64', '--threads', '2',
                    '--ram', '8G', '--device', 'cpu', '--gpu-layers', '0', '--batch', '1',
                    '--ubatch', '1', '--kv-type-k', 'f16', '--kv-type-v', 'f16', '--flash-attn',
                    'auto', TARGET],
            'libs': CPU_LIBS,
        },
        {
            'name': 'nemochonk-gpu-host-cache256-lifecycle',
            'mode': 'gpu_host_resident_moe_cache_lifecycle',
            'cmd': base_cuda[:3] + ['--gpu-auto-layers', '--gpu-expert-residency', '--gpu-moe-cache-mib', '256'] + base_cuda[3:],
            'libs': CUDA_LIBS,
        },
        {
            'name': 'nemochonk-gpu-external-lifecycle',
            'mode': 'gpu_external_expert_residency_lifecycle',
            'cmd': base_cuda[:3] + ['--gpu-auto-layers', '--gpu-expert-residency',
                                   '--gpu-expert-strategy', 'device-model-external-residency'] + base_cuda[3:],
            'libs': CUDA_LIBS,
        },
        {
            'name': 'nemochonk-gpu-external-adaptive-lifecycle',
            'mode': 'gpu_external_expert_residency_adaptive_lifecycle',
            'cmd': base_cuda[:3] + ['--gpu-auto-layers', '--gpu-expert-residency',
                                   '--gpu-expert-strategy', 'device-model-external-residency',
                                   '--gpu-adaptive-residency'] + base_cuda[3:],
            'libs': CUDA_LIBS,
        },
    ]


def conditions():
    mem = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        k = line.split(':')[0]
        if k in ('MemAvailable', 'SwapFree', 'Cached'):
            mem[k] = line.split()[1]
    return {
        'loadavg': Path('/proc/loadavg').read_text().strip(),
        'meminfo_kb': mem,
        'gpu': subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader'],
                              capture_output=True, text=True).stdout.strip(),
    }


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    out_root = EV / 'lifecycle'
    out_root.mkdir(parents=True, exist_ok=True)
    for spec in specs():
        if only and spec['name'] != only:
            continue
        run_dir = out_root / spec['name']
        run_dir.mkdir(parents=True, exist_ok=True)
        summary = run_dir / 'wrapper.json'
        stdout = run_dir / 'stdout.jsonl'
        stderr = run_dir / 'stderr.log'
        env = os.environ.copy()
        env['LD_LIBRARY_PATH'] = spec['libs']
        env['FORGE_LLAMA_DIR'] = '/home/neon/Documents/CODE LOCAL/forge/native'
        env['FORGE_LLAMA_BUILD_DIR'] = 'build-cuda' if spec['mode'].startswith('gpu_') else 'build'
        env['N34_GUARD_TIMEOUT_S'] = '600'
        env['N34_GUARD_AVAILABLE_STOP_BYTES'] = str(1024 ** 3)
        env['N34_GUARD_GPU_STOP_FREE_BYTES'] = str(256 * 1024 ** 2)
        env['N34_GUARD_DEFAULT_ANON_BYTES'] = str(2 * 1024 ** 3)
        proc_cmd = [sys.executable, str(GUARD), str(summary), str(stdout), str(stderr), str(REQUESTS), '--'] + spec['cmd']
        config = {
            'strategy': spec['name'],
            'mode': spec['mode'],
            'command': spec['cmd'],
            'libs': spec['libs'],
            'model_path': TARGET,
            'requests_file': str(REQUESTS),
            'binary_sha256': hashlib.sha256(BIN.read_bytes()).hexdigest(),
            'guards_env': {k: env[k] for k in env if k.startswith('N34_GUARD_')},
            'conditions_before': conditions(),
        }
        (run_dir / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
        result = subprocess.run(proc_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        config['conditions_after'] = conditions()
        (run_dir / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
        (run_dir / 'guard.stdout.log').write_text(result.stdout)
        (run_dir / 'guard.stderr.log').write_text(result.stderr)
        try:
            wrapper = json.loads(summary.read_text())
        except Exception:
            wrapper = {'error': 'missing wrapper summary'}
        print(spec['name'], 'guard_rc', result.returncode,
              'exit', wrapper.get('exit_code'), 'breach', wrapper.get('breach'),
              'elapsed_s', wrapper.get('elapsed_seconds'), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
