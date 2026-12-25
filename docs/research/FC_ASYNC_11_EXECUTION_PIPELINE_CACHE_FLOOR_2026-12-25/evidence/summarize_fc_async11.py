#!/usr/bin/env python3
"""Summarize FC-ASYNC-11 raw evidence runs from drive_profile/serve_profile logs.

Usage: summarize_fc_async11.py [evidence-dir] [tag-prefix ...]
"""
import glob
import json
import os
import re
import sys


def summarize(ev, tag):
    summary = json.load(open(os.path.join(ev, tag + "_summary.json")))
    stdout_path = os.path.join(ev, tag + "_stdout.log")
    stderr_path = os.path.join(ev, tag + "_stderr.log")
    done = []
    admission = None
    residency = None
    unload = None
    if os.path.exists(stdout_path):
        for line in open(stdout_path):
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("event") == "done":
                done.append(obj)
            if obj.get("event") == "result" and obj.get("admission") and admission is None:
                admission = obj["admission"]
                residency = obj.get("residency") or {}
            if obj.get("event") == "result" and obj.get("unload_report"):
                unload = obj["unload_report"]
    text = open(stderr_path).read() if os.path.exists(stderr_path) else ""
    direct = re.search(r"direct I/O: ([0-9.]+) MiB", text)
    hits = re.search(r"hits = (\d+), misses = (\d+)", text)
    prompt_s = sum(d["stats"]["prompt_processing_ns"] for d in done) / 1e9
    decode_s = sum(d["stats"]["decode_ns"] for d in done) / 1e9
    storage_p = sum(
        e["storage_read_bytes"]
        for d in done
        for e in d["stats"]["token_io"]
        if e["phase"] == "prompt"
    ) / 1e9
    storage_d = sum(
        e["storage_read_bytes"]
        for d in done
        for e in d["stats"]["token_io"]
        if e["phase"] == "decode"
    ) / 1e9
    return {
        "tag": tag,
        "exit": summary.get("exit_code"),
        "load_start": summary.get("load_start"),
        "elapsed": summary.get("elapsed_seconds"),
        "cpu": summary.get("cpu_seconds_total"),
        "anon_peak": (summary.get("peaks") or {}).get("anon_plus_swap_bytes"),
        "prompt_s": prompt_s,
        "decode_s": decode_s,
        "storage_p_gb": storage_p,
        "storage_d_gb": storage_d,
        "direct_mib": direct.group(1) if direct else None,
        "hits_misses": hits.groups() if hits else None,
        "layers": (residency or {}).get("effective_gpu_layers"),
        "cache": (admission or {}).get("projected_moe_cache_bytes"),
        "bound": (admission or {}).get("max_prefill_ubatch_tokens"),
        "within_admission": (residency or {}).get("within_admission"),
        "ids": done[0]["token_ids"] if done else None,
        "unload_state": (unload or {}).get("state_after"),
        "unload_errors": (unload or {}).get("errors"),
    }


def main():
    ev = sys.argv[1] if len(sys.argv) > 1 else "."
    prefixes = sys.argv[2:]
    tags = []
    if prefixes:
        for prefix in prefixes:
            tags += sorted(os.path.basename(p)[: -len("_summary.json")] for p in glob.glob(os.path.join(ev, prefix + "*_summary.json")))
    else:
        tags = sorted(os.path.basename(p)[: -len("_summary.json")] for p in glob.glob(os.path.join(ev, "*_summary.json")))
    for tag in tags:
        print(json.dumps(summarize(ev, tag), sort_keys=True))


if __name__ == "__main__":
    main()
