#!/usr/bin/env python3
"""Analyze N3.8 sustained serve JSON-lines campaigns: per-request latency
distributions, resource pressure, pipeline/residency intelligence and safety."""
import json
import statistics
import sys
from pathlib import Path


def percentile(sorted_vals, p):
    if not sorted_vals:
        return None
    idx = (len(sorted_vals) * p + 99) // 100 - 1
    return sorted_vals[max(0, min(idx, len(sorted_vals) - 1))]


def distribution(values):
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return {"samples": 0, "min_ns": None, "p50_ns": None, "p90_ns": None,
                "p95_ns": None, "p99_ns": None, "max_ns": None, "mean_ns": None}
    return {
        "samples": len(vals),
        "min_ns": vals[0],
        "p50_ns": percentile(vals, 50),
        "p90_ns": percentile(vals, 90),
        "p95_ns": percentile(vals, 95),
        "p99_ns": percentile(vals, 99),
        "max_ns": vals[-1],
        "mean_ns": sum(vals) / len(vals),
    }


def parse_stdout(path):
    events = {}
    tokens = {}
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        cid = obj.get("id")
        if obj.get("event") == "token":
            tokens.setdefault(cid, []).append(obj.get("text", ""))
        events.setdefault(cid, []).append(obj)
    return events, tokens


def first_with(events, cid, key):
    for obj in events.get(cid, []):
        if key in obj:
            return obj[key]
    return None


def compact_residency(res):
    if not isinstance(res, dict):
        return res
    return {
        "backend": res.get("backend"),
        "strategy": res.get("strategy"),
        "entries_total": res.get("entries_total"),
        "entries_reported": res.get("entries_reported"),
        "entries_truncated": res.get("entries_truncated"),
        "verified_native_entries": res.get("verified_native_entries"),
        "ramforge_managed_entries": res.get("ramforge_managed_entries"),
        "logical_intent_entries": res.get("logical_intent_entries"),
        "unavailable_entries": res.get("unavailable_entries"),
        "state_counts": res.get("state_counts"),
        "entries": [
            {k: e.get(k) for k in ("unit_id", "scope", "layers", "layer", "expert",
                                   "state", "verification", "bytes", "active_refs",
                                   "source", "detail")}
            for e in (res.get("entries") or [])[:32]
        ],
        "notes": res.get("notes"),
    }


def compact_pipeline(report):
    if not isinstance(report, dict):
        return report
    cache = report.get("cache") or {}
    transfers = report.get("transfers") or {}
    staged = transfers.get("staged_layers") or {}
    lifecycle = staged.get("lifecycle") or {}
    pae = transfers.get("provider_async_experts") or {}
    coord = report.get("coordinator") or {}
    return {
        "stage": report.get("stage"),
        "backend": report.get("backend"),
        "strategy": report.get("strategy"),
        "service_state": report.get("service_state"),
        "context_id": report.get("context_id"),
        "model_instance_id": report.get("model_instance_id"),
        "context_generation": report.get("context_generation"),
        "native_execution_observed": report.get("native_execution_observed"),
        "native_execution_successful_batches": report.get("native_execution_successful_batches"),
        "native_execution_failed_batches": report.get("native_execution_failed_batches"),
        "provider_safety_ok": report.get("provider_safety_ok"),
        "provider_safety_requires_recovery": report.get("provider_safety_requires_recovery"),
        "residency": compact_residency(report.get("residency")),
        "cache": cache,
        "transfers": {
            "provider_async_available": transfers.get("provider_async_available"),
            "provider_async_unavailable_reason": transfers.get("provider_async_unavailable_reason"),
            "provider_async_experts": {
                k: pae.get(k)
                for k in (
                    "bridge_attached", "provider_async_transfers_enabled", "demand_requests",
                    "demand_successes", "demand_failures", "cache_hits", "cache_misses",
                    "cache_bytes_requested", "cache_bytes_loaded", "cache_physical_bytes_read",
                    "provider_async_submitted_jobs", "provider_async_completed_jobs",
                    "provider_async_failed_jobs", "provider_async_submitted_bytes",
                    "provider_async_completed_bytes", "provider_async_staging_bytes_outstanding",
                    "provider_async_staging_bytes_peak", "provider_async_max_pending_observed",
                    "provider_async_publication_groups_completed",
                    "provider_async_publication_failures", "provider_async_max_pending_jobs_limit",
                    "provider_async_max_staging_bytes_limit", "provider_async_progress_polls",
                    "provider_async_reaped_completed_jobs", "provider_async_blocking_drains",
                    "provider_runtime_transfer_stats_available",
                    "provider_runtime_transfer_contract_version",
                    "provider_transfer_submitted_jobs", "provider_transfer_submitted_bytes",
                    "provider_transfer_completed_jobs", "provider_transfer_completed_bytes",
                    "provider_transfer_failed_jobs", "provider_transfer_failed_bytes",
                    "provider_transfer_unknown_bytes", "provider_transfer_inflight_jobs",
                    "provider_transfer_unresolved_jobs", "provider_transfer_retained_failed_jobs",
                    "provider_transfer_history_capacity", "provider_transfer_history_entries",
                    "provider_transfer_history_evictions", "provider_transfer_history_samples",
                    "provider_transfer_history_wait_ns_total",
                    "provider_async_adaptive_residency_enabled",
                    "provider_async_adaptive_min_pending_jobs_limit",
                    "provider_async_adaptive_max_pending_jobs_limit",
                    "provider_async_effective_pending_limit",
                    "provider_async_effective_pending_limit_min",
                    "provider_async_effective_pending_limit_max",
                    "provider_async_adaptive_windows",
                    "provider_async_adaptive_grow_steps",
                    "provider_async_adaptive_shrink_steps",
                    "provider_async_adaptive_last_decision",
                    "provider_transfer_history_duration_ns_total",
                    "provider_transfer_unavailable_reason", "notes",
                )
            } if pae else None,
            "staged_layers": {
                **{k: staged.get(k) for k in (
                    "active_pending_pipeline", "prepare_operations", "prepare_failures",
                    "commit_operations", "commit_failures", "abort_operations",
                    "transfer_bytes_total", "transfer_wait_ns_total",
                    "transfer_in_flight_at_commit_count", "pending_transfer_progress",
                    "provider_transfer_overlap_supported", "last_error", "notes")},
                "lifecycle": lifecycle if lifecycle else None,
            },
            "notes": transfers.get("notes"),
        },
        "scheduling": report.get("scheduling"),
        "lifecycle": report.get("lifecycle"),
        "events_capacity": coord.get("events_capacity"),
        "events_total": coord.get("events_total"),
        "events_evicted": coord.get("events_evicted"),
        "events_tail": (coord.get("events") or [])[-12:],
        "last_error": coord.get("last_error"),
        "notes": report.get("notes"),
    }


def analyze_run(run_dir):
    wrapper = json.loads((run_dir / "wrapper.json").read_text()) if (run_dir / "wrapper.json").exists() else {}
    config = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").exists() else {}
    events, tokens = parse_stdout(run_dir / "stdout.jsonl") if (run_dir / "stdout.jsonl").exists() else ({}, {})
    requests_file = Path(config.get("requests_file", ""))
    specs = {}
    if requests_file.exists():
        for line in requests_file.read_text().splitlines():
            line = line.strip()
            if line.startswith("{"):
                s = json.loads(line)
                if isinstance(s.get("id"), int):
                    specs[s["id"]] = s
    generate_ids = sorted(cid for cid, spec in specs.items() if spec.get("command") == "generate")
    warmup_ids = generate_ids[:2]
    measured_ids = generate_ids[2:]
    policy_ids = sorted(cid for cid, spec in specs.items() if spec.get("command") == "execution_policy")
    pipeline_ids = sorted(cid for cid, spec in specs.items() if spec.get("command") == "hybrid_pipeline")
    unload_ids = sorted(cid for cid, spec in specs.items() if spec.get("command") == "unload")
    unload_id = unload_ids[-1] if unload_ids else None
    before_pipeline_ids = [cid for cid in pipeline_ids if unload_id is None or cid < unload_id]
    after_pipeline_ids = [cid for cid in pipeline_ids if unload_id is not None and cid > unload_id]
    policy_before = policy_ids[0] if policy_ids else None
    policy_after_decode = policy_ids[-2] if len(policy_ids) >= 3 else (policy_ids[-1] if policy_ids else None)
    policy_after_unload = policy_ids[-1] if len(policy_ids) >= 2 else None

    def gen_record(cid):
        objs = events.get(cid, [])
        done = next((o for o in objs if o.get("event") == "done"), None)
        error = next((o for o in objs if o.get("event") == "error" or "error" in o), None)
        if done is None:
            return {"id": cid, "done": False, "error": error or (objs[-1] if objs else None)}
        st = done.get("stats") or {}
        return {
            "id": cid,
            "done": True,
            "token_ids": done.get("token_ids"),
            "text": done.get("text"),
            "request_elapsed_ns": done.get("request_elapsed_ns"),
            "prompt_tokens": st.get("prompt_tokens"),
            "generated_tokens": st.get("generated_tokens"),
            "prompt_processing_ns": st.get("prompt_processing_ns"),
            "time_to_first_token_ns": st.get("time_to_first_token_ns"),
            "decode_ns": st.get("decode_ns"),
            "total_generation_ns": st.get("total_generation_ns"),
            "generation_tokens_per_second": st.get("generation_tokens_per_second"),
            "decode_tokens_per_second": st.get("decode_tokens_per_second"),
            "stop_reason": st.get("stop_reason"),
            "storage_read_bytes": st.get("storage_read_bytes"),
            "major_faults": st.get("major_faults"),
            "minor_faults": st.get("minor_faults"),
            "anonymous_bytes": st.get("anonymous_bytes"),
            "rss_after_bytes": st.get("rss_after_bytes"),
            "rss_before_bytes": st.get("rss_before_bytes"),
        }

    warmup = [gen_record(cid) for cid in warmup_ids]
    measured = [gen_record(cid) for cid in measured_ids]
    measured_done = [m for m in measured if m.get("done")]
    dists = {
        "request_elapsed": distribution([m.get("request_elapsed_ns") for m in measured_done]),
        "total_generation": distribution([m.get("total_generation_ns") for m in measured_done]),
        "time_to_first_token": distribution([m.get("time_to_first_token_ns") for m in measured_done]),
        "decode": distribution([m.get("decode_ns") for m in measured_done]),
        "prompt_processing": distribution([m.get("prompt_processing_ns") for m in measured_done]),
    }
    generated = sum(m.get("generated_tokens") or 0 for m in measured_done)
    wall_ns = sum(m.get("request_elapsed_ns") or 0 for m in measured_done)
    gen_ns = sum(m.get("total_generation_ns") or 0 for m in measured_done)
    policy_open = first_with(events, policy_before, "execution_policy") if policy_before else None
    policy_close = first_with(events, policy_after_decode, "execution_policy") if policy_after_decode else None
    policy_unload = first_with(events, policy_after_unload, "execution_policy") if policy_after_unload else None
    pipeline_before = compact_pipeline(first_with(events, before_pipeline_ids[-1], "hybrid_pipeline")) if before_pipeline_ids else None
    pipeline_after = compact_pipeline(first_with(events, after_pipeline_ids[-1], "hybrid_pipeline")) if after_pipeline_ids else None
    unload = first_with(events, unload_id, "unload_report") if unload_id else None
    status_ids = sorted(cid for cid, spec in specs.items() if spec.get("command") == "status")
    status_after = first_with(events, status_ids[-1], "status") if status_ids else None
    safety_ids = sorted(cid for cid, spec in specs.items() if spec.get("command") == "provider_safety")
    safety_last = first_with(events, safety_ids[-1], "provider_safety") if safety_ids else None
    residual_last = first_with(events, safety_ids[-1], "cuda_dynamic_expert_residual_state") if safety_ids else None

    token_sets = {tuple(m.get("token_ids") or []) for m in measured_done if m.get("token_ids") is not None}
    text_sets = {m.get("text") for m in measured_done if m.get("text") is not None}
    all_done = all(m.get("done") for m in measured)
    effective_close = policy_close.get("effective_strategy") if isinstance(policy_close, dict) else None
    admitted_close = policy_close.get("admitted_strategy") if isinstance(policy_close, dict) else None
    effective_open = policy_open.get("effective_strategy") if isinstance(policy_open, dict) else None
    effective_unload = policy_unload.get("effective_strategy") if isinstance(policy_unload, dict) else None
    return {
        "run_dir": str(run_dir),
        "strategy": config.get("strategy", run_dir.name),
        "mode": config.get("mode"),
        "trial": config.get("trial"),
        "model_path": config.get("model_path"),
        "request_file": str(requests_file),
        "command": config.get("command"),
        "binary_sha256": config.get("binary_sha256"),
        "conditions_before": config.get("conditions_before"),
        "conditions_after": config.get("conditions_after"),
        "wrapper": {
            k: wrapper.get(k) for k in (
                "exit_code", "breach", "elapsed_seconds", "admitted_anonymous_bytes",
                "min_host_available_bytes", "gpu_max_used_bytes", "gpu_min_free_bytes",
                "peaks", "guards", "note",
            )
        },
        "warmup_requests": warmup,
        "measured_requests": measured,
        "latency_distributions": dists,
        "throughput": {
            "measured_requests": len(measured_done),
            "generated_tokens": generated,
            "sum_request_elapsed_ns": wall_ns,
            "sum_total_generation_ns": gen_ns,
            "generated_tokens_per_second_wall": (generated / (wall_ns / 1e9)) if wall_ns else None,
            "generated_tokens_per_second_generation": (generated / (gen_ns / 1e9)) if gen_ns else None,
        },
        "inter_request": {
            "request_elapsed_sequence_ns": [m.get("request_elapsed_ns") for m in measured_done],
            "generation_tps_sequence": [m.get("generation_tokens_per_second") for m in measured_done],
            "storage_read_bytes_sequence": [m.get("storage_read_bytes") for m in measured_done],
            "anonymous_bytes_sequence": [m.get("anonymous_bytes") for m in measured_done],
            "rss_after_bytes_sequence": [m.get("rss_after_bytes") for m in measured_done],
            "first_to_last_request_elapsed_ratio": (
                measured_done[0].get("request_elapsed_ns") / measured_done[-1].get("request_elapsed_ns")
                if len(measured_done) >= 2 and measured_done[-1].get("request_elapsed_ns") else None
            ),
        },
        "determinism": {
            "measured_token_ids_identical": len(token_sets) == 1,
            "measured_text_identical": len(text_sets) == 1,
            "measured_token_ids": next(iter(token_sets)) if len(token_sets) == 1 else None,
            "measured_text": next(iter(text_sets)) if len(text_sets) == 1 else None,
            "all_measured_done": all_done,
        },
        "execution_policy": {
            "open": {k: (policy_open or {}).get(k) for k in (
                "requested_strategy", "admitted_strategy", "native_effective_strategy",
                "effective_strategy", "native_execution", "fallback_policy",
                "automatic_strategy_switching", "provider_safety")},
            "after_decode": {k: (policy_close or {}).get(k) for k in (
                "requested_strategy", "admitted_strategy", "native_effective_strategy",
                "effective_strategy", "native_execution", "fallback_policy",
                "automatic_strategy_switching", "provider_safety")},
            "after_unload": {k: (policy_unload or {}).get(k) for k in (
                "requested_strategy", "admitted_strategy", "native_effective_strategy",
                "effective_strategy", "native_execution")},
        },
        "pipeline_before_unload": pipeline_before,
        "pipeline_after_unload": pipeline_after,
        "unload": unload,
        "provider_safety_last": safety_last,
        "residual_state_last": residual_last,
        "status_after": status_after,
    }


def main():
    root = Path(sys.argv[1])
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "analysis.json"
    runs = [analyze_run(p.parent) for p in sorted(root.glob("**/wrapper.json"))]
    by_strategy = {}
    for run in runs:
        by_strategy.setdefault(run["strategy"], []).append(run)
    strategies = {}
    all_ok = True
    for strategy, items in sorted(by_strategy.items()):
        ok = True
        for item in items:
            w = item["wrapper"]
            if w.get("exit_code") != 0 or w.get("breach") is not None:
                ok = False
            if not item["determinism"]["all_measured_done"]:
                ok = False
            if item["unload"] and item["unload"].get("errors"):
                ok = False
            pol_open = item["execution_policy"].get("open") or {}
            pol_close = item["execution_policy"].get("after_decode") or {}
            if (pol_open.get("effective_strategy") is not None
                    or pol_open.get("native_execution", {}).get("successful_decode_batches") not in (0, None)):
                ok = False
            if pol_close.get("effective_strategy") != pol_close.get("admitted_strategy"):
                ok = False
        all_ok = all_ok and ok
        first = items[0]
        strategies[strategy] = {
            "trials": len(items),
            "all_runs_ok": ok,
            "elapsed_s": [i["wrapper"].get("elapsed_seconds") for i in items],
            "latency_distributions": [i["latency_distributions"] for i in items],
            "throughput": [i["throughput"] for i in items],
            "inter_request": [i["inter_request"] for i in items],
            "determinism": [i["determinism"] for i in items],
            "execution_policy": first["execution_policy"],
            "unload_clean": all(
                i["unload"] and i["unload"].get("state_after") == "terminated"
                and not i["unload"].get("errors") and i["unload"].get("model_present_after") is False
                for i in items
            ),
            "unload_states": [i["unload"].get("state_after") if i["unload"] else None for i in items],
            "pipeline_before_unload": first.get("pipeline_before_unload"),
            "pipeline_after_unload": first.get("pipeline_after_unload"),
            "provider_safety_last": first.get("provider_safety_last"),
            "residual_state_last": first.get("residual_state_last"),
            "status_after": first.get("status_after"),
            "wrapper_peaks": [i["wrapper"].get("peaks") for i in items],
            "gpu_max_used_bytes": [i["wrapper"].get("gpu_max_used_bytes") for i in items],
            "min_host_available_bytes": [i["wrapper"].get("min_host_available_bytes") for i in items],
            "conditions": [
                {"before": i["conditions_before"], "after": i["conditions_after"]} for i in items
            ],
        }
    result = {"all_runs_ok": all_ok, "strategies": strategies, "runs": runs}
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("all_runs_ok", all_ok)
    for s, d in strategies.items():
        print(f"{s:<44} trials={d['trials']} ok={d['all_runs_ok']} elapsed={d['elapsed_s']} "
              f"unload_clean={d['unload_clean']}")
        dist = d["latency_distributions"][0]["request_elapsed"]
        print("  measured request p50/p90/p95 ns:",
              round((dist.get("p50_ns") or 0) / 1e6, 2),
              round((dist.get("p90_ns") or 0) / 1e6, 2),
              round((dist.get("p95_ns") or 0) / 1e6, 2),
              "ms; tokens/s wall",
              round(d["throughput"][0].get("generated_tokens_per_second_wall") or 0, 4))
        print("  deterministic:", d["determinism"][0])
    print("written", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
