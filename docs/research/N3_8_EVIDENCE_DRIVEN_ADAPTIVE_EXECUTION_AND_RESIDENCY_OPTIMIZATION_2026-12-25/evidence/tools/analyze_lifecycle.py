#!/usr/bin/env python3
"""Summarize N3.8 JSON-lines lifecycle runs: context reset, unload, reload, safety and adaptive state."""
import json
import sys
from pathlib import Path


def parse_stdout(path: Path):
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


def compact_policy(pol):
    if not isinstance(pol, dict):
        return None
    return {
        "requested_strategy": pol.get("requested_strategy"),
        "admitted_strategy": pol.get("admitted_strategy"),
        "native_effective_strategy": pol.get("native_effective_strategy"),
        "effective_strategy": pol.get("effective_strategy"),
        "native_execution": pol.get("native_execution"),
        "provider_safety": pol.get("provider_safety"),
        "requested_configuration": {
            k: (pol.get("requested_configuration") or {}).get(k)
            for k in (
                "effective_configuration_verified", "verification_issues",
                "gpu_placement_verified", "gpu_strategy_native_verified",
                "gpu_residency_verified",
            )
        },
    }


def compact_pipeline(report):
    if not isinstance(report, dict):
        return None
    coord = report.get("coordinator") or {}
    residency = report.get("residency") or {}
    cache = report.get("cache") or {}
    transfers = report.get("transfers") or {}
    staged = transfers.get("staged_layers") or {}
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
        "residency": {
            "backend": residency.get("backend"),
            "entries_total": residency.get("entries_total"),
            "entries_reported": residency.get("entries_reported"),
            "verified_native_entries": residency.get("verified_native_entries"),
            "ramforge_managed_entries": residency.get("ramforge_managed_entries"),
            "logical_intent_entries": residency.get("logical_intent_entries"),
            "unavailable_entries": residency.get("unavailable_entries"),
            "state_counts": residency.get("state_counts"),
        },
        "cache": {
            "source": cache.get("source"),
            "telemetry_available": cache.get("telemetry_available"),
            "unavailable_reason": cache.get("unavailable_reason"),
            "capacity_bytes": cache.get("capacity_bytes"),
            "configured_bytes": cache.get("configured_bytes"),
            "observed_entries": cache.get("observed_entries"),
            "observed_bytes": cache.get("observed_bytes"),
            "hits": cache.get("hits"),
            "misses": cache.get("misses"),
            "evictions": cache.get("evictions"),
            "observed_unique_demand_experts": cache.get("observed_unique_demand_experts"),
            "observed_unique_demand_bytes": cache.get("observed_unique_demand_bytes"),
            "observed_peak_resident_bytes": cache.get("observed_peak_resident_bytes"),
            "observed_working_set_capacity_bps": cache.get("observed_working_set_capacity_bps"),
        },
        "transfers": {
            "provider_async_available": transfers.get("provider_async_available"),
            "provider_async_unavailable_reason": transfers.get("provider_async_unavailable_reason"),
            "staged_active": staged.get("active_pending_pipeline"),
            "prepare_operations": staged.get("prepare_operations"),
            "commit_operations": staged.get("commit_operations"),
            "abort_operations": staged.get("abort_operations"),
            "transfer_bytes_total": staged.get("transfer_bytes_total"),
            "transfer_wait_ns_total": staged.get("transfer_wait_ns_total"),
            "provider_async": {
                k: (transfers.get("provider_async_experts") or {}).get(k)
                for k in (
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
                    "provider_async_progress_polls",
                    "provider_async_reaped_completed_jobs",
                    "provider_async_blocking_drains",
                )
            } if transfers.get("provider_async_experts") else None,
        },
        "scheduling": report.get("scheduling"),
        "lifecycle": report.get("lifecycle"),
        "events_capacity": coord.get("events_capacity"),
        "events_total": coord.get("events_total"),
        "events_evicted": coord.get("events_evicted"),
        "last_error": coord.get("last_error"),
    }


def summarize(run_dir: Path, requests_path: Path):
    wrapper_path = run_dir / "wrapper.json"
    stdout_path = run_dir / "stdout.jsonl"
    stderr_path = run_dir / "stderr.log"
    wrapper = json.loads(wrapper_path.read_text()) if wrapper_path.exists() else {}
    config = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").exists() else {}
    events, tokens = parse_stdout(stdout_path) if stdout_path.exists() else ({}, {})
    specs = {}
    if requests_path.exists():
        for line in requests_path.read_text().splitlines():
            line = line.strip()
            if line.startswith("{"):
                spec = json.loads(line)
                if isinstance(spec.get("id"), int):
                    specs[spec["id"]] = spec
    steps = []
    for cid in sorted(specs):
        objs = events.get(cid, [])
        cmd = specs[cid].get("command")
        first_ev = next((o for o in objs if "event" in o), {})
        item = {"id": cid, "command": cmd, "event": first_ev.get("event")}
        if cmd == "status":
            st = next((o.get("status") for o in objs if o.get("status")), {})
            item["status"] = {
                k: st.get(k) for k in (
                    "state", "model_instance_id", "context_id",
                    "effective_context_tokens", "effective_threads",
                    "provider_safety",
                )
            }
        elif cmd in ("execution_policy",):
            pol = next((o.get("execution_policy") for o in objs if o.get("execution_policy")), None)
            item["policy"] = compact_policy(pol)
        elif cmd == "hybrid_pipeline":
            hp = next((o.get("hybrid_pipeline") for o in objs if isinstance(o.get("hybrid_pipeline"), dict)), None)
            item["hybrid_pipeline"] = compact_pipeline(hp)
        elif cmd == "provider_safety":
            item["provider_safety"] = next((o.get("provider_safety") for o in objs if "provider_safety" in o), None)
            item["residual_state"] = next((o.get("cuda_dynamic_expert_residual_state") for o in objs if "cuda_dynamic_expert_residual_state" in o), None)
        elif cmd == "generate":
            done = next((o for o in objs if o.get("event") == "done"), None)
            error = next((o for o in objs if o.get("event") == "error"), None)
            if done:
                item["generation"] = {
                    "token_ids": done.get("token_ids"),
                    "text": done.get("text"),
                    "stats": done.get("stats"),
                }
            else:
                item["generation_error"] = error or (objs[-1] if objs else None)
        elif cmd == "unload":
            unload = next((o.get("unload_report") for o in objs if o.get("unload_report")), None)
            st = next((o.get("status") for o in objs if o.get("status")), {})
            item["unload"] = {
                "state_after": (unload or {}).get("state_after"),
                "errors": (unload or {}).get("errors"),
                "model_present_after": (unload or {}).get("model_present_after"),
                "session_present_after": (unload or {}).get("session_present_after"),
                "mapping_after": (unload or {}).get("mapping_after"),
                "context_id": (unload or {}).get("context_id"),
                "model_instance_id": (unload or {}).get("model_instance_id"),
                "provider_safety_before_unload": (unload or {}).get("provider_safety_before_unload"),
                "provider_safety_after_unload": (unload or {}).get("provider_safety_after_unload"),
                "cuda_dynamic_expert_residual_state": (unload or {}).get("cuda_dynamic_expert_residual_state"),
            }
            item["status_after_command"] = {
                k: st.get(k) for k in ("state", "model_instance_id", "context_id")
            }
        elif cmd == "load":
            item["ok"] = any(o.get("event") == "result" and o.get("status") for o in objs)
            status = next((o.get("status") for o in objs if o.get("status")), None)
            if status:
                item["status"] = {k: status.get(k) for k in ("state", "model_instance_id", "context_id")}
        else:
            item["raw_events"] = len(objs)
        steps.append(item)
    return {
        "run_dir": str(run_dir),
        "strategy": config.get("strategy", run_dir.name),
        "binary_sha256": config.get("binary_sha256"),
        "wrapper": {k: wrapper.get(k) for k in (
            "exit_code", "breach", "elapsed_seconds", "admitted_anonymous_bytes",
            "min_host_available_bytes", "gpu_max_used_bytes", "gpu_min_free_bytes",
            "peaks", "guards",
        )},
        "steps": steps,
        "stderr_tail": "\n".join(stderr_path.read_text(errors="replace").splitlines()[-6:]) if stderr_path.exists() else "",
    }


def main():
    if len(sys.argv) < 4:
        print("usage: analyze_lifecycle.py <run_dir> <requests_jsonl> <out_json>", file=sys.stderr)
        return 2
    run_dir, requests, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    summary = summarize(run_dir, requests)
    out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    w = summary["wrapper"]
    print("run", summary["strategy"], "exit", w.get("exit_code"), "breach", w.get("breach"), "elapsed", w.get("elapsed_seconds"))
    for step in summary["steps"]:
        cmd = step["command"]
        if cmd == "execution_policy":
            p = step.get("policy") or {}
            print(" ", step["id"], cmd, "requested/admitted/native/effective=", p.get("requested_strategy"), p.get("admitted_strategy"), p.get("native_effective_strategy"), p.get("effective_strategy"), "observed=", (p.get("native_execution") or {}).get("successful_decode_batches"), "verified=", (p.get("requested_configuration") or {}).get("effective_configuration_verified"))
        elif cmd == "status":
            s = step.get("status") or {}
            print(" ", step["id"], cmd, "state=", s.get("state"), "context=", s.get("context_id"), "model=", s.get("model_instance_id"), "safety_ctx=", (s.get("provider_safety") or {}).get("context_health"))
        elif cmd == "provider_safety":
            s = step.get("provider_safety") or {}
            print(" ", step["id"], cmd, "ctx=", s.get("context_health"), "model=", s.get("model_health"), "restart=", s.get("process_restart_required"), "unavailable=", s.get("observations_unavailable"))
        elif cmd == "hybrid_pipeline":
            h = step.get("hybrid_pipeline") or {}
            print(" ", step["id"], cmd, "stage=", h.get("stage"), "backend=", h.get("backend"), "ctx=", h.get("context_id"), "model=", h.get("model_instance_id"), "gen=", h.get("context_generation"), "entries=", (h.get("residency") or {}).get("entries_total"), "verified=", (h.get("residency") or {}).get("verified_native_entries"), "cache_avail=", (h.get("cache") or {}).get("telemetry_available"), "events=", h.get("events_total"))
        elif cmd == "generate":
            g = step.get("generation") or {}
            print(" ", step["id"], cmd, "tokens=", g.get("token_ids"), "err=", step.get("generation_error"))
        elif cmd == "unload":
            u = step.get("unload") or {}
            print(" ", step["id"], cmd, "state=", u.get("state_after"), "errors=", u.get("errors"), "ctx_safety=", (u.get("provider_safety_before_unload") or {}).get("context_health"), "residual=", u.get("cuda_dynamic_expert_residual_state"))
        elif cmd == "load":
            print(" ", step["id"], cmd, "status=", step.get("status"), "ok=", step.get("ok"))
        else:
            print(" ", step["id"], cmd, "raw_events=", step.get("raw_events"))
    print("written", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
