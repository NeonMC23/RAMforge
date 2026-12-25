#!/usr/bin/env python3
"""Run a controlled N3.5 CPU-only vs hybrid GPU campaign through serve JSON-lines."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

EV = Path('/home/neon/Documents/CODE LOCAL/forge/n3-7-evidence')
BIN = EV / 'bin/ramforge-n3.7'
GUARD = EV / 'tools/serve_guard_gpu.py'
REQUESTS = EV / 'requests/requests-n37-sustained.jsonl'
TARGET = '/home/neon/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf'
DEEPSEEK = '/mnt/ssd-2tb/models/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf'
CPU_LIBS = '/home/neon/Documents/CODE LOCAL/forge/native/build/bin'
CUDA_LIBS = '/home/neon/.cache/ramforge-toolchain/root/opt/cuda/lib64:/home/neon/Documents/CODE LOCAL/forge/native/build-cuda/bin:/home/neon/.cache/ramforge-toolchain/root/usr/lib:' + CPU_LIBS


def strategy_specs(model: str, requests: Path, deepseek: bool = False):
    if deepseek:
        return [
            {
                'name': 'deepseek-cpu-bounded',
                'mode': 'cpu_bounded',
                'cmd': [str(BIN), 'serve', '--bounded-cpu', '--context', '64', '--threads', '2',
                        '--ram', '8G', '--device', 'cpu', '--gpu-layers', '0', '--batch', '1',
                        '--ubatch', '1', '--kv-type-k', 'f16', '--kv-type-v', 'f16', '--flash-attn',
                        'auto', model],
                'libs': CPU_LIBS,
            },
            {
                'name': 'deepseek-gpu-host-auto',
                'mode': 'gpu_host_resident_moe_cache',
                'cmd': [str(BIN), 'serve', model, '--device', 'gpu', '--gpu-auto-layers',
                        '--gpu-expert-residency', '--context', '64', '--threads', '2', '--batch', '1',
                        '--ubatch', '1', '--ram', '8G', '--no-repack', '--no-prefetch',
                        '--kv-type-k', 'f16', '--kv-type-v', 'f16', '--flash-attn', 'off'],
                'libs': CUDA_LIBS,
            },
        ]
    base_gpu = [str(BIN), 'serve', model, '--device', 'gpu',
                '--context', '64', '--threads', '2', '--batch', '1', '--ubatch', '1',
                '--ram', '8G', '--no-repack', '--no-prefetch',
                '--kv-type-k', 'f16', '--kv-type-v', 'f16', '--flash-attn', 'off']
    return [
        {
            'name': 'nemochonk-cpu-bounded',
            'mode': 'cpu_bounded',
            'cmd': [str(BIN), 'serve', '--bounded-cpu', '--context', '64', '--threads', '2',
                    '--ram', '8G', '--device', 'cpu', '--gpu-layers', '0', '--batch', '1',
                    '--ubatch', '1', '--kv-type-k', 'f16', '--kv-type-v', 'f16', '--flash-attn',
                    'auto', model],
            'libs': CPU_LIBS,
        },
        {
            'name': 'nemochonk-gpu-host-auto-default',
            'mode': 'gpu_host_resident_moe_cache_auto_default',
            'cmd': base_gpu[:3] + ['--gpu-auto-layers', '--gpu-expert-residency'] + base_gpu[3:],
            'libs': CUDA_LIBS,
        },
        {
            'name': 'nemochonk-gpu-host-auto-cache256',
            'mode': 'gpu_host_resident_moe_cache_auto_cache256',
            'cmd': base_gpu[:3] + ['--gpu-auto-layers', '--gpu-expert-residency', '--gpu-moe-cache-mib', '256'] + base_gpu[3:],
            'libs': CUDA_LIBS,
        },
        {
            'name': 'nemochonk-gpu-host-auto-cache512',
            'mode': 'gpu_host_resident_moe_cache_auto_cache512',
            'cmd': base_gpu[:3] + ['--gpu-auto-layers', '--gpu-expert-residency', '--gpu-moe-cache-mib', '512'] + base_gpu[3:],
            'libs': CUDA_LIBS,
        },
        {
            'name': 'nemochonk-gpu-host-layers8-cache256',
            'mode': 'gpu_host_resident_moe_cache_explicit_layers8',
            'cmd': base_gpu[:3] + ['--gpu-layers', '8', '--gpu-expert-residency', '--gpu-moe-cache-mib', '256'] + base_gpu[3:],
            'libs': CUDA_LIBS,
        },
        {
            'name': 'nemochonk-gpu-external-auto',
            'mode': 'gpu_external_expert_residency_auto',
            'cmd': base_gpu[:3] + ['--gpu-auto-layers', '--gpu-expert-residency',
                                   '--gpu-expert-strategy', 'device-model-external-residency'] + base_gpu[3:],
            'libs': CUDA_LIBS,
        },
    ]


def run_one(spec, trial, model, requests: Path, out_root: Path):
    run_dir = out_root / f'trial{trial}' / spec['name']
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
    proc_cmd = [sys.executable, str(GUARD), str(summary), str(stdout), str(stderr), str(requests), '--'] + spec['cmd']
    config = {
        'strategy': spec['name'],
        'mode': spec['mode'],
        'trial': trial,
        'command': spec['cmd'],
        'libs': spec['libs'],
        'model_path': model,
        'requests_file': str(requests),
        'binary_sha256': hashlib.sha256(BIN.read_bytes()).hexdigest(),
        'guards_env': {k: env[k] for k in env if k.startswith('N34_GUARD_')},
    }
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
    config['conditions_before'] = conditions()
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
    print(spec['name'], 'trial', trial, 'guard_rc', result.returncode,
          'exit', wrapper.get('exit_code'), 'breach', wrapper.get('breach'),
          'elapsed_s', wrapper.get('elapsed_seconds'), flush=True)
    return {'run_dir': str(run_dir), 'wrapper': wrapper, 'guard_rc': result.returncode}


def main():
    if len(sys.argv) < 4:
        print('usage: run_gpu_campaign.py <target|deepseek> <trial> <out_root> [strategy-name]', file=sys.stderr)
        return 2
    dataset, trial, out_root = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    only = sys.argv[4] if len(sys.argv) >= 5 else None
    deepseek = dataset == 'deepseek'
    model = DEEPSEEK if deepseek else TARGET
    requests = EV / ('requests/requests-n37-deepseek.jsonl' if deepseek else 'requests/requests-n37-sustained.jsonl')
    results = []
    specs = strategy_specs(model, requests, deepseek=deepseek)
    if trial % 2 == 0:
        specs = list(reversed(specs))
    for spec in specs:
        if only and spec['name'] != only:
            continue
        results.append(run_one(spec, trial, model, requests, out_root))
    (out_root / f'trial{trial}-runs.json').write_text(json.dumps(results, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
