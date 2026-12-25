#!/usr/bin/env python3
"""Summarize FC-ASYNC-10 evidence runs from guard summaries, JSONL logs and native stderr."""
import json, re
from pathlib import Path

EV = Path("/var/tmp/fc-async10-evidence")

FINAL_RUNS = [
    "final10_base1", "final10_cand1", "final10_base2", "final10_cand2",
    "final10_warm_base", "final10_warm_cand",
    "long132_base1", "long132_cand1", "long132_cand2", "long132_base2",
    "long532_base1", "long532_cand1",
    "final10_deepseek", "ds16_batch1", "ds16_batch16", "final10_external",
    "reject_ub17", "reject_explicit256",
    "confirm10_base1", "confirm10_cand1", "confirm10_base2", "confirm10_cand2",
    "confirm10_reject_ub17", "confirm10_explicit256", "confirm10_ds16_b1", "confirm10_ds16_b16",
    "confirm10_external",
]
INVESTIGATION_RUNS = [
    "base_b67_auto_prompt61", "base_b67_auto_prompt61_ub1", "base_b67_auto_prompt61_ub2",
    "base_b67_auto_prompt61_ub4", "base_b67_auto_prompt61_ub8",
    "exp_ub14_cold1", "exp_ub15_cold1", "exp_ub16_cold1", "exp_ub17_cold1",
    "base_b67_cache512_prompt61", "base_b67_cache576_prompt61",
    "cold_ctrl1", "cold_pref2", "pair2_ctrl1", "pair2_pref1", "pair2_ctrl2", "pair2_pref2",
    "fadv2_ctrl1", "fadv2_random1", "fadv2_ctrl2", "fadv2_random2",
    "short_ub8", "short_ub14", "short_ub17", "exp_ub17_load", "exp_ub32_load",
]


def load_summary(tag):
    p = EV / f"{tag}_summary.json"
    return json.load(open(p)) if p.exists() else None


def parse_stdout(tag):
    p = EV / f"{tag}_stdout.log"
    events = []
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                events.append(json.loads(line))
            except Exception:
                pass
    return events


def parse_stderr(tag):
    p = EV / f"{tag}_stderr.log"
    if not p.exists():
        return {}
    txt = p.read_text(errors="replace")
    out = {}
    m = re.search(r"llama_moe_cache: ubatch <= 8: hits = (\d+), misses = (\d+) \((\d+) on the CPU\), hit rate = ([0-9.]+)%, uploaded = ([0-9.]+) MiB", txt)
    if m:
        out["small_cache"] = {"hits": int(m.group(1)), "misses": int(m.group(2)), "cpu": int(m.group(3)), "hit_rate_pct": float(m.group(4)), "uploaded_mib": float(m.group(5))}
    m = re.search(r"llama_moe_cache: ubatch  > 8: hits = (\d+), misses = (\d+) \((\d+) on the CPU\), hit rate = ([0-9.]+)%, uploaded = ([0-9.]+) MiB", txt)
    if m:
        out["large_cache"] = {"hits": int(m.group(1)), "misses": int(m.group(2)), "cpu": int(m.group(3)), "hit_rate_pct": float(m.group(4)), "uploaded_mib": float(m.group(5))}
    m = re.search(r"llama_moe_cache: direct I/O: ([0-9.]+) MiB read", txt)
    if m:
        out["native_direct_io_mib"] = float(m.group(1))
    slots = re.findall(r"([0-9]+) layers, (q8_0|q5_0|mxfp4[^:]*):\s+([0-9]+) slots", txt)
    if slots:
        out["native_slots"] = [{"layers": int(a), "type": b, "slots": int(c)} for a, b, c in slots]
    m = re.search(r"GPU auto placement: selected gpu_layers=(\d+).*?moe_cache_bytes=(\d+).*?free_device_bytes=(\d+).*?admitted=(\w+)", txt)
    if m:
        out["native_placement"] = {"gpu_layers": int(m.group(1)), "moe_cache_bytes": int(m.group(2)), "free_device_bytes": int(m.group(3)), "admitted": m.group(4)}
    m = re.search(r"impl:\s+([0-9.]+) GiB of mmap'd host experts, ([0-9.]+) GiB of memory available, direct I/O (on|off)", txt)
    if m:
        out["native_reader"] = {"mapped_host_experts_gib": float(m.group(1)), "mem_available_gib": float(m.group(2)), "direct_io": m.group(3)}
    errs = re.findall(r"^Error: .*$", txt, re.M)
    if errs:
        out["errors"] = errs[-3:]
    return out


def summarize(tag):
    s = load_summary(tag) or {}
    events = parse_stdout(tag)
    admission = None
    residency = None
    unload = None
    generated = []
    for o in events:
        if o.get("event") == "result":
            if o.get("admission"):
                admission = o["admission"]
                residency = o.get("residency")
            if o.get("unload_report"):
                unload = o["unload_report"]
        if o.get("event") == "done":
            st = o.get("stats") or {}
            ti = st.get("token_io") or []
            prompt = [e for e in ti if e.get("phase") == "prompt"]
            decode = [e for e in ti if e.get("phase") == "decode"]

            def sum_bytes(entries, key):
                return sum(int(e.get(key) or 0) for e in entries)
            generated.append({
                "id": o.get("id"),
                "token_ids": o.get("token_ids"),
                "text": o.get("text"),
                "prompt_tokens": st.get("prompt_tokens"),
                "generated_tokens": st.get("generated_tokens"),
                "prompt_processing_ns": st.get("prompt_processing_ns"),
                "decode_ns": st.get("decode_ns"),
                "stop_reason": st.get("stop_reason"),
                "prompt_seconds": round((st.get("prompt_processing_ns") or 0) / 1e9, 3),
                "decode_seconds": round((st.get("decode_ns") or 0) / 1e9, 3),
                "prompt_storage_bytes": sum_bytes(prompt, "storage_read_bytes"),
                "decode_storage_bytes": sum_bytes(decode, "storage_read_bytes"),
                "prompt_rchar_bytes": sum_bytes(prompt, "rchar_bytes"),
                "decode_rchar_bytes": sum_bytes(decode, "rchar_bytes"),
                "prompt_major_faults": sum_bytes(prompt, "major_faults"),
                "decode_major_faults": sum_bytes(decode, "major_faults"),
                "decode_ms": [round((e.get("elapsed_ns") or 0) / 1e6, 1) for e in decode],
            })
    adm = None
    if admission:
        keys = ["outcome", "rejection", "offloaded_transformer_layers", "host_resident_routed_layer_count",
                "projected_model_bytes", "projected_context_state_bytes", "projected_compute_bytes",
                "projected_moe_cache_bytes", "moe_cache_required_bytes", "moe_cache_bytes_auto",
                "max_prefill_ubatch_tokens", "projected_total_device_bytes", "device_free_bytes",
                "device_remaining_after_admission_bytes", "host_required_bytes", "host_available_bytes",
                "expert_residency_strategy"]
        adm = {k: admission.get(k) for k in keys}
    res = None
    if residency:
        keys = ["effective_gpu_layers", "gpu_transformer_layers", "cpu_transformer_layers",
                "observed_gpu_model_bytes", "observed_gpu_context_bytes", "observed_gpu_compute_bytes",
                "observed_gpu_total_bytes", "observed_gpu_host_context_bytes", "within_admission",
                "expert_residency_strategy", "native_moe_cache_configured_bytes",
                "host_resident_routed_expert_bytes"]
        res = {k: residency.get(k) for k in keys}
    un = None
    if unload:
        un = {"state_after": unload.get("state_after"), "errors": unload.get("errors"),
              "mappings_before": (unload.get("mapping_before") or {}).get("mapping_count"),
              "mappings_after": (unload.get("mapping_after") or {}).get("mapping_count"),
              "process_rss_before_bytes": unload.get("process_rss_before_bytes"),
              "process_rss_after_bytes": unload.get("process_rss_after_bytes")}
    return {
        "guard": {k: s.get(k) for k in ["exit_code", "breach", "elapsed_seconds", "cpu_seconds", "cpu_utilization",
                                        "min_host_available_bytes", "gpu_max_used_bytes", "gpu_min_free_bytes"]},
        "peaks": s.get("peaks"),
        "admission": adm,
        "residency": res,
        "generated": generated,
        "unload": un,
        "native": parse_stderr(tag),
    }


out = {"final": {t: summarize(t) for t in FINAL_RUNS}, "investigation": {t: summarize(t) for t in INVESTIGATION_RUNS}}
(EV / "run_summary_final.json").write_text(json.dumps(out, indent=2) + "\n")
for tag in ["final10_base1", "final10_cand1", "final10_base2", "final10_cand2",
            "long132_base1", "long132_cand1", "long132_base2", "long132_cand2",
            "long532_base1", "long532_cand1", "ds16_batch1", "ds16_batch16"]:
    d = out["final"][tag]
    g = d["generated"][0] if d["generated"] else {}
    print(tag, "rc", d["guard"].get("exit_code"), "elapsed", d["guard"].get("elapsed_seconds"),
          "cpu", d["guard"].get("cpu_seconds"), "prompt", g.get("prompt_seconds"), "decode", g.get("decode_seconds"),
          "storage_GB", round(((g.get("prompt_storage_bytes") or 0) + (g.get("decode_storage_bytes") or 0)) / 1e9, 2),
          "rchar_GB", round(((g.get("prompt_rchar_bytes") or 0) + (g.get("decode_rchar_bytes") or 0)) / 1e9, 2),
          "direct_MiB", d["native"].get("native_direct_io_mib"))
