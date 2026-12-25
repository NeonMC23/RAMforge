#!/usr/bin/env python3
"""Drive a JSON-lines `ramforge serve` session while sampling process CPU/IO and GPU utilization."""
import json, os, subprocess, sys, threading, time, signal, resource

def read_file(path):
    try:
        return open(path).read()
    except Exception:
        return ""

def proc_stat(pid):
    s = read_file(f"/proc/{pid}/stat")
    if not s:
        return None
    rest = s.rsplit(")", 1)[1].split()
    # fields after comm: state=0, ppid=1, ... utime=11, stime=12, num_threads=17
    try:
        utime = int(rest[11]); stime = int(rest[12]); threads = int(rest[17]); start = int(rest[19])
        rss = int(rest[21])
        return {"utime": utime, "stime": stime, "threads": threads, "start": start, "rss_pages": rss}
    except Exception:
        return None

def thread_stats(pid):
    out = {}
    for tid in os.listdir(f"/proc/{pid}/task"):
        s = read_file(f"/proc/{pid}/task/{tid}/stat")
        if not s:
            continue
        comm = s[s.find("(")+1:s.rfind(")")]
        rest = s.rsplit(")", 1)[1].split()
        try:
            out[tid] = (comm, int(rest[11]) + int(rest[12]), int(rest[11]), int(rest[12]))
        except Exception:
            pass
    return out

def proc_io(pid):
    out = {}
    for line in read_file(f"/proc/{pid}/io").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            try: out[k.strip()] = int(v.strip())
            except Exception: pass
    return out

def mem_info():
    d = {}
    for line in read_file("/proc/meminfo").splitlines():
        if line.startswith(("MemAvailable:", "MemFree:", "Cached:", "SwapFree:")):
            k, v = line.split(":", 1); d[k] = int(v.split()[0]) * 1024
    return d

def status_mem(pid):
    out = {}
    for line in open(f"/proc/{pid}/status"):
        if line.startswith(("VmRSS:", "RssAnon:", "RssFile:", "VmSwap:", "VmSize:")):
            k, v = line.split(":", 1)
            try: out[k.strip()] = int(v.split()[0]) * 1024
            except Exception: pass
    return out

def gpu_query():
    try:
        out = subprocess.check_output([
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.free,power.draw,clocks.sm,temperature.gpu",
            "--format=csv,noheader,nounits"
        ], text=True, timeout=5).strip().splitlines()
        if not out: return None
        vals = [x.strip() for x in out[0].split(",")]
        return {"gpu_util": vals[0], "mem_util": vals[1], "mem_used": vals[2], "mem_free": vals[3],
                "power_w": vals[4], "sm_mhz": vals[5], "temp_c": vals[6]}
    except Exception as e:
        return {"error": str(e)}

class Guard:
    def __init__(self, admitted_anon, stop_avail):
        self.admitted_anon = admitted_anon
        self.stop_avail = stop_avail
        self.breach = None

def main():
    if len(sys.argv) < 5:
        print("usage: drive_profile.py SUMMARY STDOUT STDERR REQUEST_JSON [--] CMD...", file=sys.stderr); sys.exit(2)
    summary_path, stdout_path, stderr_path, req_path = sys.argv[1:5]
    argv = sys.argv[5:]
    if argv and argv[0] == "--": argv = argv[1:]
    reqs = [json.loads(l) for l in open(req_path) if l.strip()]
    timeout = float(os.environ.get("SERVE_GUARD_TIMEOUT_SECONDS", "300"))
    admitted_anon = int(os.environ.get("SERVE_GUARD_ADMITTED_ANON", "1209427968"))
    stop_avail = int(os.environ.get("SERVE_GUARD_AVAILABLE_STOP_BYTES", str(512*1024*1024)))
    t0 = time.monotonic()
    with open(stderr_path, "wb") as errf:
        proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=errf, text=True, bufsize=1, start_new_session=True)
    lines = []
    token_times = []
    event_times = []
    done_info = None
    lock = threading.Lock()
    cv = threading.Condition(lock)
    stop_read = False

    def reader():
        nonlocal done_info, stop_read
        for line in proc.stdout:
            now = time.monotonic() - t0
            try: o = json.loads(line)
            except Exception: o = {"raw": line.rstrip()}
            with cv:
                lines.append((now, o))
                if o.get("event") == "token":
                    token_times.append((now, o.get("text")))
                if o.get("event") == "done":
                    done_info = (now, o)
                cv.notify_all()
        with cv:
            stop_read = True; cv.notify_all()

    th = threading.Thread(target=reader, daemon=True); th.start()
    samples = []
    t_send = {}
    t_done = {}
    t_stop = threading.Event()
    c0 = proc_stat(proc.pid)
    io0 = proc_io(proc.pid)
    load_start = open("/proc/loadavg").read().split()
    mem_start = mem_info()
    gpu_start = gpu_query()

    def sampler():
        prev_total = 0; prev_threads = {}; prev_t = time.monotonic()
        while not t_stop.is_set():
            now = time.monotonic()
            st = proc_stat(proc.pid)
            io = proc_io(proc.pid)
            ths = thread_stats(proc.pid)
            gpu = gpu_query()
            cur_total = (st["utime"] + st["stime"]) if st else 0
            d_total = cur_total - prev_total
            # per-thread deltas
            tdelta = {}
            for tid, (comm, val, u, s) in ths.items():
                p = prev_threads.get(tid, (comm, 0, 0, 0))
                dv = val - p[1]
                if dv > 0:
                    tdelta[tid] = {"comm": comm, "ticks": dv, "user": u - p[2], "sys": s - p[3]}
            samples.append({"t": round(now - t0, 4), "cpu_ticks": d_total, "cpu_hz": os.sysconf("SC_CLK_TCK"),
                            "threads": st["threads"] if st else None, "rss_pages": st["rss_pages"] if st else None,
                            "status_mem": status_mem(proc.pid),
                            "io": io, "gpu": gpu, "thread_deltas": tdelta, "mem": mem_info(),
                            "load": open("/proc/loadavg").read().split()[:3]})
            prev_total = cur_total; prev_threads = ths; prev_t = now
            time.sleep(float(os.environ.get("PROFILE_INTERVAL", "0.25")))

    sth = threading.Thread(target=sampler, daemon=True); sth.start()

    def send(req):
        line = json.dumps(req) + "\n"
        if isinstance(req, dict) and req.get("command") == "generate":
            t_send["generate"] = time.monotonic() - t0
            token_times.clear()
        proc.stdin.write(line); proc.stdin.flush()

    def wait_id(req_id, want_events=("result", "done", "error", "cancelled"), timeout_s=timeout):
        limit = time.monotonic() + timeout_s
        with cv:
            while True:
                for idx, (ts, o) in enumerate(lines):
                    if o.get("id") == req_id and o.get("event") in want_events:
                        return ts, o
                if stop_read or proc.poll() is not None:
                    return None, None
                rem = limit - time.monotonic()
                if rem <= 0:
                    return None, None
                cv.wait(min(rem, 0.5))

    guard = Guard(admitted_anon, stop_avail)
    timed_out = False
    for req in reqs:
        cmd = req.get("command")
        rid = req.get("id")
        if cmd == "generate":
            send(req)
            ts, o = wait_id(rid)
            if o is None:
                timed_out = True
                guard.breach = "timeout"
                break
            t_done["generate"] = ts
        else:
            send(req)
            ts, o = wait_id(rid)
            if o is None:
                timed_out = True; guard.breach = "timeout"; break
            if cmd == "status":
                t_done[f"status:{rid}"] = ts
        # guard memory check
        if proc.poll() is not None and cmd != "unload":
            # process exited early; keep reading remaining events
            pass
        st = proc_stat(proc.pid)
        avail = mem_info().get("MemAvailable", 0)
        if avail and avail < stop_avail:
            guard.breach = f"host_available_below_stop:{avail}"; break
    # trigger clean serve exit by closing JSON-lines input
    try: proc.stdin.close()
    except Exception: pass
    # allow final output
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and proc.poll() is None and not stop_read:
        time.sleep(0.05)
    if proc.poll() is None:
        timed_out = True
        try: os.killpg(proc.pid, signal.SIGKILL)
        except Exception: proc.kill()
    rc = proc.wait()
    t_stop.set(); sth.join(timeout=2)
    elapsed = time.monotonic() - t0
    with cv:
        all_lines = list(lines)
    # resource usage of child
    # summarize threads aggregates
    cpu_ticks_total = 0; thread_totals = {}
    for s in samples:
        cpu_ticks_total += s["cpu_ticks"]
        for tid, d in s["thread_deltas"].items():
            k = d["comm"]
            rec = thread_totals.setdefault(k, {"user": 0, "sys": 0})
            rec["user"] += d["user"]; rec["sys"] += d["sys"]
    summary = {
        "command": argv, "exit_code": rc, "timeout": timed_out, "breach": guard.breach,
        "elapsed_seconds": round(elapsed, 3),
        "cpu_seconds_total": round(cpu_ticks_total / os.sysconf("SC_CLK_TCK"), 3),
        "thread_cpu_ticks_by_comm": thread_totals,
        "load_start": load_start, "mem_start": mem_start, "gpu_start": gpu_start,
        "generate_sent_t": t_send.get("generate"), "done_t": t_done.get("generate"),
        "token_times": [round(x[0], 3) for x in token_times],
        "token_texts": [x[1] for x in token_times],
        "events": [(round(ts, 3), o.get("id"), o.get("event")) for ts, o in all_lines],
        "samples": samples,
        "proc_io_start": io0, "proc_io_end": proc_io(proc.pid) if proc.poll() is None else None,
        "load_end": open("/proc/loadavg").read().split(),
        "mem_end": mem_info(),
    }
    # compute phase summary from samples/tokens
    peaks = {"rss_anon_bytes": 0, "rss_file_bytes": 0, "rss_bytes": 0, "swap_bytes": 0,
             "anon_plus_swap_bytes": 0, "gpu_mem_used_max": 0, "gpu_util_max": 0}
    for s in samples:
        sm = s.get("status_mem") or {}
        anon = sm.get("RssAnon", 0); swap = sm.get("VmSwap", 0)
        peaks["rss_anon_bytes"] = max(peaks["rss_anon_bytes"], anon)
        peaks["rss_file_bytes"] = max(peaks["rss_file_bytes"], sm.get("RssFile", 0))
        peaks["rss_bytes"] = max(peaks["rss_bytes"], sm.get("VmRSS", 0))
        peaks["swap_bytes"] = max(peaks["swap_bytes"], swap)
        peaks["anon_plus_swap_bytes"] = max(peaks["anon_plus_swap_bytes"], anon + swap)
        try:
            peaks["gpu_mem_used_max"] = max(peaks["gpu_mem_used_max"], float((s.get("gpu") or {}).get("mem_used", 0)) * 1024 * 1024)
            peaks["gpu_util_max"] = max(peaks["gpu_util_max"], float((s.get("gpu") or {}).get("gpu_util", 0)))
        except Exception:
            pass
    summary["peaks"] = peaks
    if token_times and "generate" in t_send:
        g0 = t_send["generate"]; first = token_times[0][0]
        summary["prompt_s_from_events"] = round(first - g0, 3)
        summary["decode_s_from_events"] = round((t_done["generate"] - first), 3) if "generate" in t_done else None
        summary["token_intervals_s"] = [round(token_times[i][0] - token_times[i-1][0], 3) for i in range(1, len(token_times))]
        for name, a, b in [("prompt", g0, first), ("decode", first, t_done.get("generate", first))]:
            ss = [s for s in samples if a <= s["t"] <= b]
            if ss:
                def avg_gpu(key):
                    vals = []
                    for s in ss:
                        g = s.get("gpu") or {}
                        try: vals.append(float(g.get(key)))
                        except Exception: pass
                    return round(sum(vals)/len(vals), 2) if vals else None
                def max_gpu(key):
                    vals = []
                    for s in ss:
                        try: vals.append(float(s["gpu"][key]))
                        except Exception: pass
                    return round(max(vals), 2) if vals else None
                summary[f"{name}_samples"] = {
                    "n": len(ss),
                    "gpu_util_avg": avg_gpu("gpu_util"), "gpu_util_max": max_gpu("gpu_util"),
                    "mem_util_avg": avg_gpu("mem_util"),
                    "gpu_mem_used_max": max_gpu("mem_used"),
                    "power_avg": avg_gpu("power_w"),
                    "cpu_cores_avg": round(sum(s["cpu_ticks"] for s in ss) / os.sysconf("SC_CLK_TCK") / max(0.001, ss[-1]["t"] - ss[0]["t"]), 2),
                    "io_read_bytes": (ss[-1]["io"].get("read_bytes", 0) - ss[0]["io"].get("read_bytes", 0)),
                    "io_rchar": (ss[-1]["io"].get("rchar", 0) - ss[0]["io"].get("rchar", 0)),
                }
    json.dump(summary, open(summary_path, "w"), indent=2)
    with open(stdout_path, "w") as f:
        for ts, o in all_lines:
            f.write(json.dumps({"t": round(ts, 4), **o}) + "\n")

if __name__ == "__main__":
    main()
