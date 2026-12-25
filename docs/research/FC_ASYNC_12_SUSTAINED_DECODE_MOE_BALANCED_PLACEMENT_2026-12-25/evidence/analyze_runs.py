#!/usr/bin/env python3
"""Summarize FC-ASYNC-11 profile runs (summary.json + stdout log + stderr log + optional CUDA trace)."""
import json, re, sys, os, collections

EV = "/var/tmp/fc-async11-evidence"

def read_json(path, default=None):
    try: return json.load(open(path))
    except Exception: return default

def native_info(tag):
    p = f"{EV}/{tag}_stderr.log"
    if not os.path.exists(p): return {}
    txt = open(p, errors="replace").read()
    out = {}
    m = re.search(r"llama_moe_cache: ubatch <= 8: hits = (\d+), misses = (\d+) \((\d+) on the CPU\), hit rate = ([0-9.]+)%, uploaded = ([0-9.]+) MiB", txt)
    if m: out["small"] = {"hits": int(m[1]), "misses": int(m[2]), "hit_rate": float(m[4]), "uploaded_mib": float(m[5])}
    m = re.search(r"llama_moe_cache: ubatch  > 8: hits = (\d+), misses = (\d+) \((\d+) on the CPU\), hit rate = ([0-9.]+)%, uploaded = ([0-9.]+) MiB", txt)
    if m: out["large"] = {"hits": int(m[1]), "misses": int(m[2]), "hit_rate": float(m[4]), "uploaded_mib": float(m[5])}
    m = re.search(r"llama_moe_cache: direct I/O: ([0-9.]+) MiB read", txt)
    if m: out["direct_io_mib"] = float(m[1])
    m = re.search(r"impl: ([0-9.]+) GiB of mmap'd host experts, ([0-9.]+) GiB of memory available, direct I/O (on|off)", txt)
    if m: out["reader"] = {"mapped_gib": float(m[1]), "mem_avail_gib": float(m[2]), "direct_io": m[3]}
    m = re.search(r"llama_context: reserve took ([0-9.]+) ms, sched copies = (\d+)", txt)
    if m: out["reserve_ms"] = float(m[1])
    return out

def summarize(tag):
    s = read_json(f"{EV}/{tag}_summary.json", {})
    out = {"tag": tag, "command": s.get("command"), "exit_code": s.get("exit_code"), "timeout": s.get("timeout"),
           "breach": s.get("breach"), "elapsed": s.get("elapsed_seconds"), "cpu_seconds": s.get("cpu_seconds_total"),
           "load_start": s.get("load_start"), "mem_avail_start": (s.get("mem_start") or {}).get("MemAvailable"),
           "gpu_start": s.get("gpu_start"), "peaks": s.get("peaks"),
           "prompt_samples": s.get("prompt_samples"), "decode_samples": s.get("decode_samples")}
    # stdout events
    events = []
    p = f"{EV}/{tag}_stdout.log"
    if os.path.exists(p):
        for l in open(p):
            try: events.append(json.loads(l))
            except Exception: pass
    done = [e for e in events if e.get("event") == "done"]
    out["dones"] = []
    for d in done:
        st = d.get("stats") or {}
        ti = st.get("token_io") or []
        prompt = [x for x in ti if x.get("phase") == "prompt"]
        dec = [x for x in ti if x.get("phase") == "decode"]
        def sm(lst, k): return sum(int(x.get(k) or 0) for x in lst)
        out["dones"].append({
            "id": d.get("id"), "token_ids": d.get("token_ids"), "text": d.get("text"),
            "prompt_tokens": st.get("prompt_tokens"), "generated_tokens": st.get("generated_tokens"),
            "stop_reason": st.get("stop_reason"),
            "prompt_s": round((st.get("prompt_processing_ns") or 0) / 1e9, 3),
            "decode_s": round((st.get("decode_ns") or 0) / 1e9, 3),
            "total_s": round((st.get("total_generation_ns") or 0) / 1e9, 3),
            "ttft_s": round((st.get("time_to_first_token_ns") or 0) / 1e9, 3),
            "rchar_bytes": st.get("rchar_bytes"), "storage_read_bytes": st.get("storage_read_bytes"),
            "read_syscalls": st.get("read_syscalls"), "major_faults": st.get("major_faults"),
            "minor_faults": st.get("minor_faults"),
            "token_io": ti,
            "prompt_rchar": sm(prompt, "rchar_bytes"), "prompt_storage": sm(prompt, "storage_read_bytes"),
            "decode_rchar": sm(dec, "rchar_bytes"), "decode_storage": sm(dec, "storage_read_bytes"),
            "effective_batch_tokens": d.get("effective_batch_tokens"),
            "effective_ubatch_tokens": d.get("effective_ubatch_tokens"),
        })
    # admission/status/unload
    for e in events:
        if e.get("event") == "result" and e.get("admission"):
            a = e["admission"]; r = e.get("residency") or {}
            out["admission"] = {k: a.get(k) for k in ["outcome", "rejection", "offloaded_transformer_layers", "host_resident_routed_layer_count", "projected_moe_cache_bytes", "moe_cache_required_bytes", "moe_cache_bytes_auto", "max_prefill_ubatch_tokens", "projected_total_device_bytes", "device_free_bytes", "device_remaining_after_admission_bytes", "host_required_bytes"]}
            out["residency"] = {k: r.get(k) for k in ["effective_gpu_layers", "gpu_transformer_layers", "cpu_transformer_layers", "observed_gpu_total_bytes", "observed_gpu_model_bytes", "observed_gpu_context_bytes", "observed_gpu_compute_bytes", "within_admission"]}
            out["admission_notes"] = [n for n in (a.get("notes") or []) if any(w in n.lower() for w in ["auto-sized", "micro-batch", "ubatch", "host-resident moe cache", "host-side"])]
        if e.get("event") == "result" and e.get("unload_report"):
            u = e["unload_report"]
            out["unload"] = {"state_after": u.get("state_after"), "errors": u.get("errors"), "maps_before": (u.get("mapping_before") or {}).get("mapping_count"), "maps_after": (u.get("mapping_after") or {}).get("mapping_count")}
        if e.get("event") == "result" and "status" in e:
            st = e["status"] if isinstance(e["status"], dict) else {}
            sl = st.get("staging_lifecycle") or {}
            if sl:
                out.setdefault("status", []).append({"id": e.get("id"), "state": st.get("state"), "graph_rebuild_count": sl.get("graph_rebuild_count"), "graph_build_ns": sl.get("graph_build_ns"), "last_graph_build_ns": sl.get("last_graph_build_ns"), "scheduler_reset_count": sl.get("scheduler_reset_count")})
    out["native"] = native_info(tag)
    # cuda trace
    tr = f"{EV}/{tag}_cuda.jsonl"
    if os.path.exists(tr):
        rows = [json.loads(l) for l in open(tr) if l.strip()]
        ops = collections.defaultdict(lambda: [0, 0, 0])
        phase_ops = {ph: collections.defaultdict(lambda: [0, 0, 0]) for ph in ["prompt", "decode"]}
        g0 = s.get("generate_sent_t") or 0; tt = s.get("token_times") or []
        t1 = tt[0] if tt else None; t2 = s.get("done_t")
        for r in rows:
            op = r.get("op")
            if op in ("start", "end"): continue
            d = r.get("dur", 0); agg = ops[op]; agg[0] += 1; agg[1] += d; agg[2] = max(agg[2], d)
            for ph, a, b in [("prompt", g0, t1), ("decode", t1, t2)]:
                if a is not None and b is not None and a <= r.get("t", 0) <= b:
                    pa = phase_ops[ph][op]; pa[0] += 1; pa[1] += d; pa[2] = max(pa[2], d)
        out["cuda_total"] = {k: {"count": v[0], "total_ms": round(v[1] / 1e6, 3), "max_ms": round(v[2] / 1e6, 3)} for k, v in ops.items()}
        out["cuda_phase"] = {ph: {k: {"count": v[0], "total_ms": round(v[1] / 1e6, 3), "max_ms": round(v[2] / 1e6, 3)} for k, v in dd.items()} for ph, dd in phase_ops.items()}
    return out

if __name__ == "__main__":
    tags = sys.argv[1:]
    for tag in tags:
        x = summarize(tag)
        print("====", tag)
        print(" args:", " ".join(x["command"][x["command"].index("serve")+1:] if x.get("command") else [])[:400])
        print(f" exit={x['exit_code']} breach={x['breach']} elapsed={x['elapsed']} cpu={x['cpu_seconds']} load={x['load_start'][:3] if x['load_start'] else None} avail={x['mem_avail_start']}")
        d = x["dones"][0] if x["dones"] else {}
        print(f" prompt_s={d.get('prompt_s')} decode_s={d.get('decode_s')} total_s={d.get('total_s')} ttft={d.get('ttft_s')} ids={d.get('token_ids')} text={d.get('text')!r} stop={d.get('stop_reason')} eff_batch={d.get('effective_batch_tokens')} eff_ubatch={d.get('effective_ubatch_tokens')}")
        print(f" rchar_p={d.get('prompt_rchar')} rchar_d={d.get('decode_rchar')} storage_p={d.get('prompt_storage')} storage_d={d.get('decode_storage')} syscalls={d.get('read_syscalls')} major={d.get('major_faults')} minor={d.get('minor_faults')}")
        adm = x.get("admission") or {}; res = x.get("residency") or {}
        print(f" adm={adm.get('outcome')} layers={res.get('effective_gpu_layers')} cache={adm.get('projected_moe_cache_bytes')} bound={adm.get('max_prefill_ubatch_tokens')} obs_gpu={res.get('observed_gpu_total_bytes')} within={res.get('within_admission')}")
        print(" notes:", " | ".join(x.get("admission_notes") or [])[:500])
        print(" native:", x.get("native"))
        print(" status:", x.get("status"))
        print(" unload:", x.get("unload"))
        if x.get("prompt_samples"): print(" prompt_samples:", x["prompt_samples"])
        if x.get("decode_samples"): print(" decode_samples:", x["decode_samples"])
        print(" peaks:", {k: v for k, v in (x.get("peaks") or {}).items() if k in ("anon_plus_swap_bytes", "rss_file_bytes", "gpu_util_max")})
        if x.get("cuda_phase"):
            print(" cuda_prompt:", x["cuda_phase"].get("prompt"))
            print(" cuda_decode:", x["cuda_phase"].get("decode"))
        if x.get("cuda_total"):
            print(" cuda_total:", x["cuda_total"])
