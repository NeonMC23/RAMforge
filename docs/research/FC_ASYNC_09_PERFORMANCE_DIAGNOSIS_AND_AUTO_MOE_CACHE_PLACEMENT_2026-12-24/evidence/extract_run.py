#!/usr/bin/env python3
"""Extract compact evidence summaries from ramforge serve JSON-lines logs."""
import json
import sys
from pathlib import Path

ADM_FIELDS = [
    "outcome",
    "rejection",
    "requested_gpu_layers",
    "offloaded_transformer_layers",
    "output_layer_on_gpu",
    "context_state_placement",
    "projected_model_bytes",
    "projected_model_bytes_before_host_residency",
    "host_resident_routed_expert_bytes",
    "host_resident_routed_layer_count",
    "projected_context_state_bytes",
    "projected_device_context_state_bytes",
    "projected_host_context_state_bytes",
    "projected_compute_bytes",
    "projected_moe_cache_bytes",
    "moe_cache_required_bytes",
    "moe_cache_bytes_auto",
    "moe_cache_cpu_share",
    "max_prefill_ubatch_tokens",
    "expert_device_budget_bytes",
    "safety_headroom_bytes",
    "projected_total_device_bytes",
    "device_total_bytes",
    "device_free_bytes",
    "device_remaining_after_admission_bytes",
    "host_available_bytes",
    "host_expert_cache_bytes",
    "host_expert_staging_bytes",
    "host_cache_workspace_bytes",
    "host_runtime_allowance_bytes",
    "host_required_bytes",
    "host_remaining_after_admission_bytes",
    "routed_layer_count",
    "expert_count",
    "expert_used_count",
    "max_layer_per_expert_bytes",
    "expert_residency_strategy",
    "offloaded_layers",
]
RES_FIELDS = [
    "requested_gpu_layers",
    "effective_gpu_layers",
    "gpu_transformer_layers",
    "cpu_transformer_layers",
    "observed_gpu_model_bytes",
    "observed_gpu_context_bytes",
    "observed_gpu_compute_bytes",
    "observed_gpu_total_bytes",
    "observed_gpu_host_context_bytes",
    "observed_gpu_host_compute_bytes",
    "admitted_projected_device_bytes",
    "within_admission",
    "expert_residency_strategy",
    "native_moe_cache_configured_bytes",
    "host_resident_routed_expert_bytes",
    "host_resident_experts",
    "dynamic_expert_stats",
]
STAT_FIELDS = [
    "prompt_tokens",
    "generated_tokens",
    "prompt_processing_ns",
    "decode_ns",
    "generation_tokens_per_second",
    "decode_tokens_per_second",
    "stop_reason",
    "storage_read_bytes",
    "rchar_bytes",
    "read_syscalls",
    "major_faults",
    "minor_faults",
    "anonymous_bytes",
    "rss_bytes",
]


def main():
    if len(sys.argv) != 3:
        print("usage: extract_run.py <stdout.jsonl> <out.json>", file=sys.stderr)
        return 2
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    out = {
        "stdout": str(src),
        "gpu_execution": [],
        "generated": [],
        "statuses": [],
        "unload": None,
        "memory_buffers": None,
    }
    for line in src.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        event = obj.get("event")
        if event == "done":
            stats = obj.get("stats") or {}
            out["generated"].append(
                {
                    "id": obj.get("id"),
                    "token_ids": obj.get("token_ids"),
                    "text": obj.get("text"),
                    "effective_context_tokens": obj.get("effective_context_tokens"),
                    "effective_batch_tokens": obj.get("effective_batch_tokens"),
                    "effective_ubatch_tokens": obj.get("effective_ubatch_tokens"),
                    "effective_sequence_max": obj.get("effective_sequence_max"),
                    "stats": {key: stats.get(key) for key in STAT_FIELDS},
                }
            )
        elif event == "result":
            if "admission" in obj and obj.get("admission"):
                out["gpu_execution"].append(
                    {
                        "id": obj.get("id"),
                        "admission": {k: obj["admission"].get(k) for k in ADM_FIELDS},
                        "contract": {
                            k: (obj.get("contract") or {}).get(k)
                            for k in [
                                "capacity_stage",
                                "inference_execution_supported",
                                "gpu_layers",
                                "execution_mode",
                                "batch_tokens",
                                "ubatch_tokens",
                                "context_tokens",
                                "notes",
                            ]
                        },
                        "residency": {
                            k: (o or {}).get(k)
                            for k in RES_FIELDS
                            for o in [obj.get("residency") or {}]
                        },
                    }
                )
            if "status" in obj:
                status = obj["status"]
                out["statuses"].append(
                    {
                        "id": obj.get("id"),
                        "state": status.get("state"),
                        "effective_context_tokens": status.get("effective_context_tokens"),
                        "effective_batch_tokens": status.get("effective_batch_tokens"),
                        "effective_ubatch_tokens": status.get("effective_ubatch_tokens"),
                        "effective_sequence_max": status.get("effective_sequence_max"),
                        "effective_gpu_layers": status.get("effective_gpu_layers"),
                        "errors": status.get("errors"),
                    }
                )
            if "unload_report" in obj:
                report = obj["unload_report"]
                out["unload"] = {
                    key: report.get(key)
                    for key in [
                        "previous_state",
                        "state_after",
                        "model_present_after",
                        "session_present_after",
                        "tokenizer_present_after",
                        "mapping_paths",
                        "mapping_before",
                        "mapping_after",
                        "process_rss_before_bytes",
                        "process_rss_after_bytes",
                        "process_anonymous_before_bytes",
                        "process_anonymous_after_bytes",
                        "errors",
                        "gpu_execution_residency_before_unload",
                    ]
                }
            if "gpu_observability" in obj:
                out["memory_buffers"] = (obj["gpu_observability"] or {}).get("buffers")
    dst.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"gpu_execution": len(out["gpu_execution"]), "generated": len(out["generated"]), "statuses": out["statuses"]}, sort_keys=True)[:500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
