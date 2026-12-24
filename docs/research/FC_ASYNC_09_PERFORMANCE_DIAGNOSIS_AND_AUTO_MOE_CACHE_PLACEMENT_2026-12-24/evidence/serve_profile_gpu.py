#!/usr/bin/env python3
"""Guarded runner for bounded CPU serve JSON-lines evidence.

Observes only the launched process. Enforces hard timeout, minimum host
available memory, and anonymous footprint (RssAnon + VmSwap) guard derived
from the service's admitted anonymous requirement. File-backed mapped model
pages are recorded separately as observation only.
"""
import json
import os
import signal
import subprocess
import sys
import time

TIMEOUT_SECONDS = float(__import__("os").environ.get("SERVE_GUARD_TIMEOUT_SECONDS", "180"))
AVAILABLE_STOP_BYTES = int(__import__("os").environ.get("SERVE_GUARD_AVAILABLE_STOP_BYTES", str(512 * 1024 * 1024)))
DEFAULT_ADMITTED_ANONYMOUS = 512*1024*1024 + 64*1024*1024 + 512*1024*1024 + 256*1024*1024  # default GPU policy host requirement


def parse_status(text):
    out = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        vals = rest.split()
        if not vals:
            continue
        try:
            if key.startswith("Vm") or key.startswith("Rss"):
                out[key] = int(vals[0]) * 1024
            elif key == "VmSwap":
                out[key] = int(vals[0]) * 1024
        except ValueError:
            pass
    return out


def gpu_memory():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2,
        ).decode().strip().splitlines()
        if not out:
            return None
        used_mib, total_mib = [int(x.strip()) for x in out[0].split(",")[:2]]
        return used_mib * 1024 * 1024, total_mib * 1024 * 1024
    except Exception:
        return None


def mem_available():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def parse_admitted(stdout_path):
    try:
        with open(stdout_path, "rb") as f:
            data = f.read()
    except OSError:
        return None
    for line in data.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        adm = obj.get("admission")
        if isinstance(adm, dict):
            val = adm.get("host_anonymous_required_bytes")
            if isinstance(val, int):
                return val
            val = adm.get("host_required_bytes")
            if isinstance(val, int):
                return val
    return None


def main():
    if len(sys.argv) < 6:
        print(
            "usage: serve_guard.py <summary.json> <stdout.log> <stderr.log> <stdin.jsonl> -- <cmd...>",
            file=sys.stderr,
        )
        return 2
    summary_path, stdout_path, stderr_path, stdin_path = sys.argv[1:5]
    if sys.argv[5] != "--":
        print("expected -- separator", file=sys.stderr)
        return 2
    cmd = sys.argv[6:]

    with open(stdin_path, "rb") as f:
        stdin_bytes = f.read()

    start = time.monotonic()
    stdout_f = open(stdout_path, "wb")
    stderr_f = open(stderr_path, "wb")
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=stdout_f,
        stderr=stderr_f,
        start_new_session=True,
    )
    proc.stdin.write(stdin_bytes)
    proc.stdin.close()

    peaks = {
        "vm_rss_bytes": 0,
        "vm_hwm_bytes": 0,
        "rss_anon_bytes": 0,
        "rss_file_bytes": 0,
        "rss_shmem_bytes": 0,
        "vm_swap_bytes": 0,
        "anon_footprint_bytes": 0,
    }
    min_available = None
    max_cpu_seconds = 0.0
    max_threads = 0
    max_rss_file = 0
    gpu_max_used = None
    gpu_total = None
    gpu_min_free = None
    gpu_samples = 0
    breach = None
    admitted_anonymous = None
    admitted_from_contract = False
    deadline = start + TIMEOUT_SECONDS

    while proc.poll() is None:
        elapsed = time.monotonic() - start
        if elapsed > TIMEOUT_SECONDS:
            breach = f"timeout {TIMEOUT_SECONDS:.0f}s exceeded"
            break
        if not admitted_from_contract:
            parsed = parse_admitted(stdout_path)
            if parsed is not None:
                admitted_anonymous = parsed
                admitted_from_contract = True
            elif admitted_anonymous is None:
                admitted_anonymous = DEFAULT_ADMITTED_ANONYMOUS
        try:
            with open(f"/proc/{proc.pid}/status") as f:
                st = parse_status(f.read())
        except OSError:
            st = {}
        try:
            with open(f"/proc/{proc.pid}/stat") as f:
                parts = f.read().rsplit(')', 1)[1].split()
            cpu_seconds = (int(parts[11]) + int(parts[12])) / 100.0
            max_cpu_seconds = max(max_cpu_seconds, cpu_seconds)
            max_threads = max(max_threads, int(parts[17]))
            max_rss_file = max(max_rss_file, int(parts[7]) * 4096)
        except (OSError, IndexError, ValueError):
            pass
        avail = mem_available()
        if avail is not None:
            min_available = avail if min_available is None else min(min_available, avail)
            if avail < AVAILABLE_STOP_BYTES:
                breach = f"host available {avail} below {AVAILABLE_STOP_BYTES}"
                break
        if gpu_samples % 5 == 0:
            gpu = gpu_memory()
            if gpu is not None:
                used, total = gpu
                gpu_total = total
                gpu_max_used = used if gpu_max_used is None else max(gpu_max_used, used)
                free = max(total - used, 0)
                gpu_min_free = free if gpu_min_free is None else min(gpu_min_free, free)
                gpu_samples += 1
        gpu_samples += 1
        anon = st.get("RssAnon", 0)
        swap = st.get("VmSwap", 0)
        anon_total = anon + swap
        peaks["vm_rss_bytes"] = max(peaks["vm_rss_bytes"], st.get("VmRSS", 0))
        peaks["vm_hwm_bytes"] = max(peaks["vm_hwm_bytes"], st.get("VmHWM", 0))
        peaks["rss_anon_bytes"] = max(peaks["rss_anon_bytes"], anon)
        peaks["rss_file_bytes"] = max(peaks["rss_file_bytes"], st.get("RssFile", 0))
        peaks["rss_shmem_bytes"] = max(
            peaks["rss_shmem_bytes"], st.get("RssShmem", 0)
        )
        peaks["vm_swap_bytes"] = max(peaks["vm_swap_bytes"], swap)
        peaks["anon_footprint_bytes"] = max(peaks["anon_footprint_bytes"], anon_total)
        guard_limit = int(os.environ.get("SERVE_GUARD_ANON_LIMIT_OVERRIDE_BYTES", str(admitted_anonymous)))
        if anon_total > guard_limit:
            breach = (
                f"anonymous footprint {anon_total} exceeded admitted host requirement {guard_limit} "
                f"(admitted {admitted_anonymous})"
            )
            break
        time.sleep(0.1)

    if breach is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
    try:
        exit_code = proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        exit_code = proc.wait(timeout=10)
    elapsed = time.monotonic() - start
    stdout_f.close()
    stderr_f.close()

    summary = {
        "command": cmd,
        "cpu_seconds": round(max_cpu_seconds, 3),
        "cpu_utilization": round(max_cpu_seconds / max(elapsed, 1e-9), 3),
        "cpu_threads_max": max_threads,
        "rss_current_file_peak_bytes": max_rss_file,
        "exit_code": exit_code,
        "breach": breach,
        "elapsed_seconds": round(elapsed, 3),
        "timeout_seconds": TIMEOUT_SECONDS,
        "available_stop_bytes": AVAILABLE_STOP_BYTES,
        "admitted_anonymous_bytes": admitted_anonymous,
        "admitted_anonymous_from_contract": admitted_from_contract,
        "anonymous_guard_bytes": admitted_anonymous,
        "min_host_available_bytes": min_available,
        "peaks": peaks,
        "gpu_total_bytes": gpu_total,
        "gpu_max_used_bytes": gpu_max_used,
        "gpu_min_free_bytes": gpu_min_free,
        "gpu_samples": gpu_samples // 5,
        "note": "GPU admission guard: anonymous footprint (RssAnon+VmSwap) limited to admitted host_required_bytes; total RSS/file-backed peaks include mapped model pages and are observations only",
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(summary, sort_keys=True))
    return 0 if (breach is None and exit_code == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
