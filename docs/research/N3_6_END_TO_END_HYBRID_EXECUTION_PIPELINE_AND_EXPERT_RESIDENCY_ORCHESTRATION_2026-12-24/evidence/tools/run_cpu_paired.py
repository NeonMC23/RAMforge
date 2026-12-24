#!/usr/bin/env python3
"""Run paired N3.6 vs N3.5 target CPU bounded session-campaign trials."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

EV = Path('/home/neon/Documents/CODE LOCAL/forge/n3-6-evidence')
GUARD = EV / 'tools/run_cpu_guarded.py'
MODEL = '/home/neon/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf'
PLAN = EV / 'plans/n36-nemochonk-cpu-threads2.json'
N35_EV = Path('/home/neon/Documents/CODE LOCAL/forge/n3-5-evidence')
BINS = {
    'n36': EV / 'bin/ramforge-n3.6',
    'n35': N35_EV / 'bin/ramforge-n3.5',
}
CPU_LIBS = '/home/neon/Documents/CODE LOCAL/forge/native/build/bin'


def conditions():
    mem = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        k = line.split(':')[0]
        if k in ('MemAvailable', 'SwapFree', 'Cached'):
            mem[k] = line.split()[1]
    return {
        'loadavg': Path('/proc/loadavg').read_text().strip(),
        'meminfo_kb': mem,
    }


def run(tag, trial, out_dir: Path):
    report = out_dir / f'{tag}-trial{trial}.json'
    wrapper = report.with_suffix(report.suffix + '.wrapper.json')
    stdout_log = out_dir / f'{tag}-trial{trial}.out'
    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = CPU_LIBS
    env['FORGE_LLAMA_DIR'] = '/home/neon/Documents/CODE LOCAL/forge/native'
    before = conditions()
    cmd = [
        sys.executable, str(GUARD), '600', str(report),
        str(BINS[tag]), 'session-campaign', MODEL,
        '--plan-file', str(PLAN),
        '--confirm-bounded-session',
        '--report-out', str(report),
    ]
    with stdout_log.open('w') as out:
        result = subprocess.run(cmd, env=env, stdout=out, stderr=subprocess.STDOUT, text=True)
    after = conditions()
    cond = {'tag': tag, 'trial': trial, 'conditions_before': before, 'conditions_after': after,
            'guard_rc': result.returncode}
    (out_dir / f'{tag}-trial{trial}.conditions.json').write_text(json.dumps(cond, indent=2) + '\n')
    w = json.loads(wrapper.read_text()) if wrapper.exists() else {}
    print(tag, 'trial', trial, 'guard_rc', result.returncode, 'exit', w.get('exit_code'),
          'breach', w.get('breach'), 'elapsed_s', w.get('elapsed_s'), flush=True)
    return cond


def main():
    trial = int(sys.argv[1])
    order = sys.argv[2:]
    if not order:
        order = ['n36', 'n35'] if trial % 2 == 1 else ['n35', 'n36']
    out_dir = EV / 'cpu/official'
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for tag in order:
        summary.append(run(tag, trial, out_dir))
    (out_dir / f'pair-trial{trial}.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
