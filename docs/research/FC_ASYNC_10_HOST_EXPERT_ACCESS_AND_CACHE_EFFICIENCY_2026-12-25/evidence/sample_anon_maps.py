#!/usr/bin/env python3
"""Sample /proc/<pid>/status and top anonymous mappings; run while pid lives."""
import os, sys, time, re

pid = int(sys.argv[1]); out = sys.argv[2]
pattern = re.compile(r"^([0-9a-f]+)-([0-9a-f]+)\s+(\S+)\s+\S+\s+\S+\s+\S+\s*(.*)$")
best_anon = 0; best_smaps = []; best_time = None
while True:
    try:
        with open(f"/proc/{pid}/status") as f: st = f.read()
    except OSError:
        break
    vals = {}
    for l in st.splitlines():
        if l.startswith(("RssAnon:", "VmSwap:", "RssFile:", "VmRSS:", "Threads:")):
            k, v = l.split(":", 1); vals[k] = int(v.strip().split()[0]) * 1024
    anon = vals.get("RssAnon", 0) + vals.get("VmSwap", 0)
    if anon > best_anon:
        best_anon = anon; best_time = time.time()
        rows = []
        try:
            with open(f"/proc/{pid}/smaps") as f:
                cur = None
                for l in f:
                    m = pattern.match(l)
                    if m:
                        name = m.group(4).strip()
                        if not name:
                            name = "[anon]"
                        if not name.startswith("/"):
                            cur = [m.group(1), m.group(3), name, 0]
                        else:
                            cur = None
                    elif cur is not None and l.startswith("Rss:"):
                        cur[3] = int(l.split()[1]) * 1024
                        if cur[3] >= 1 << 20:
                            rows.append(cur)
                        cur = None
        except OSError:
            pass
        rows.sort(key=lambda r: -r[3])
        best_smaps = rows[:20]
    time.sleep(0.25)
import json
json.dump({"pid": pid, "peak_anon": best_anon, "peak_at": best_time, "top_mappings_kib": best_smaps}, open(out, "w"), indent=1)
