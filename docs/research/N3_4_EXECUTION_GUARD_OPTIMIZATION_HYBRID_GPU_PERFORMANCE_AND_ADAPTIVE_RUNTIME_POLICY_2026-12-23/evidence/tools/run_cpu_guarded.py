import json, os, signal, subprocess, sys, time

NATIVE_BIN = "/home/neon/Documents/CODE LOCAL/forge/native/build/bin"

def meminfo():
    out = {}
    with open('/proc/meminfo') as f:
        for line in f:
            k = line.split(':')[0]
            if k in ('MemTotal','MemAvailable','SwapTotal','SwapFree'):
                out[k] = int(line.split()[1]) * 1024
    return out

def proc_status(pid):
    res = {}
    try:
        with open(f'/proc/{pid}/status') as f:
            for line in f:
                if line.startswith(('VmRSS:','RssAnon:','RssFile:','RssShmem:','VmHWM:','VmSize:')):
                    k, v = line.split(':',1)
                    res[k] = int(v.strip().split()[0]) * 1024
    except Exception:
        pass
    return res

def main():
    timeout_s = float(sys.argv[1])
    report_out = sys.argv[2]
    args = sys.argv[3:]
    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = NATIVE_BIN + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    base = meminfo()
    t0 = time.time()
    allowed_anon = 864_755_712
    anon_guard = int(allowed_anon * 0.90)
    avail_guard = 1024 * 1024 * 1024
    stdout_path = report_out + '.stdout.log'
    stderr_path = report_out + '.stderr.log'
    with open(stdout_path, 'w') as out, open(stderr_path, 'w') as err:
        proc = subprocess.Popen(args, stdout=out, stderr=err, start_new_session=True, env=env)
        peak_rss = 0; peak_anon = 0; peak_file = 0; peak_pss = 0
        min_avail = base.get('MemAvailable', 0)
        breach = None
        samples = 0
        while True:
            status = proc_status(proc.pid)
            if status:
                peak_rss = max(peak_rss, status.get('VmRSS', 0))
                peak_anon = max(peak_anon, status.get('RssAnon', 0))
                peak_file = max(peak_file, status.get('RssFile', 0))
            try:
                with open(f'/proc/{proc.pid}/smaps_rollup') as f:
                    for line in f:
                        if line.startswith('Pss:'):
                            peak_pss = max(peak_pss, int(line.split()[1]) * 1024)
                            break
            except Exception:
                pass
            m = meminfo()
            min_avail = min(min_avail, m.get('MemAvailable', min_avail))
            samples += 1
            elapsed = time.time() - t0
            if elapsed > timeout_s:
                breach = f'timeout {elapsed:.2f}s > {timeout_s}s'
            elif m.get('MemAvailable', 0) < avail_guard:
                breach = f'MemAvailable {m.get("MemAvailable")} < {avail_guard}'
            elif status.get('RssAnon', 0) > anon_guard:
                breach = f'RssAnon {status.get("RssAnon")} > {anon_guard}'
            if breach:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
                break
            if proc.poll() is not None:
                break
            time.sleep(0.1)
        exit_code = proc.wait()
    summary = {
        'args': args,
        'exit_code': exit_code,
        'breach': breach,
        'elapsed_s': round(time.time() - t0, 3),
        'samples': samples,
        'baseline_meminfo': base,
        'final_meminfo': meminfo(),
        'peak_process_rss_bytes': peak_rss,
        'peak_process_anon_bytes': peak_anon,
        'peak_process_file_bytes': peak_file,
        'peak_process_pss_bytes': peak_pss,
        'min_available_bytes': min_avail,
        'guards': {'timeout_s': timeout_s, 'available_stop_bytes': avail_guard, 'anon_stop_bytes': anon_guard, 'rss_note': 'total RSS/file-backed pages observation-only; anonymous RSS, host available memory and timeout stop the process'},
        'stdout_path': stdout_path,
        'stderr_path': stderr_path,
    }
    print(json.dumps(summary, indent=2))
    with open(report_out + '.wrapper.json', 'w') as f:
        json.dump(summary, f, indent=2)

if __name__ == '__main__':
    main()
