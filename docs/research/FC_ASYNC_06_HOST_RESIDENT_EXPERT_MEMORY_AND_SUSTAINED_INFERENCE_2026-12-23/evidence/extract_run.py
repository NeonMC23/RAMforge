#!/usr/bin/env python3
"""Extract compact, evidence-oriented summaries from ramforge serve JSON-lines logs."""
import json
import sys
from pathlib import Path

RES_FIELDS = [
    "requested_gpu_layers",
    "effective_gpu_layers",
    "gpu_transformer_layers",
    "cpu_transformer_layers",
    "output_device_type",
    "layer_devices",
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
ADM_FIELDS = [
    "outcome",
    "rejection",
    "requested_gpu_layers",
    "offloaded_transformer_layers",
    "output_layer_on_gpu",
    "projected_model_bytes",
    "projected_model_bytes_before_host_residency",
    "host_resident_routed_expert_bytes",
    "host_resident_routed_layer_count",
    "projected_context_state_bytes",
    "projected_compute_bytes",
    "projected_moe_cache_bytes",
    "moe_cache_required_bytes",
    "moe_cache_cpu_share",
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
CAP_FIELDS = [
    "api_version",
    "backend",
    "device",
    "gpu_execution",
    "gpu_inference_supported",
    "gpu_inference_reason",
    "inference_execution_supported",
    "inference_execution_reason",
    "bounded_cpu_inference_supported",
    "tokenizer_contract",
    "max_context_tokens",
]


def main():
    if len(sys.argv) != 3:
        print("usage: extract_run.py <stdout.jsonl> <out.json>", file=sys.stderr)
        return 2
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    out = {
        "stdout": str(src),
        "capabilities": None,
        "gpu_execution_before": None,
        "gpu_execution_after": None,
        "generated": [],
        "statuses": [],
        "unload": None,
        "memory_buffers": None,
    }
    gpu_count = 0
    for line in src.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("event") == "done":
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
                    "stats": {
                        key: stats.get(key)
                        for key in [
                            "prompt_tokens",
                            "generated_tokens",
                            "prompt_processing_ns",
                            "decode_ns",
                            "generation_tokens_per_second",
                            "decode_tokens_per_second",
                            "anonymous_bytes",
                            "rss_bytes",
                        ]
                    },
                }
            )
        elif obj.get("event") == "result":
            if "capabilities" in obj and out["capabilities"] is None:
                caps = obj["capabilities"]
                out["capabilities"] = {k: caps.get(k) for k in CAP_FIELDS}
            if "status" in obj:
                status = obj["status"]
                out["statuses"].append(
                    {
                        "id": obj.get("id"),
                        "state": status.get("state"),
                        "model_instance_id": status.get("model_instance_id"),
                        "context_id": status.get("context_id"),
                        "effective_gpu_layers": status.get("effective_gpu_layers"),
                        "errors": status.get("errors"),
                    }
                )
            if "admission" in obj and obj.get("admission"):
                gpu_count += 1
                entry = {
                    "admission": {
                        k: obj["admission"].get(k) for k in ADM_FIELDS
                    },
                    "contract": {
                        k: (obj.get("contract") or {}).get(k)
                        for k in [
                            "capacity_stage",
                            "inference_execution_supported",
                            "gpu_layers",
                            "execution_mode",
                            "notes",
                        ]
                    },
                    "residency": {
                        k: (obj.get("residency") or {}).get(k) for k in RES_FIELDS
                    },
                }
                if gpu_count == 1:
                    out["gpu_execution_before"] = entry
                else:
                    out["gpu_execution_after"] = entry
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
                        "model_instance_id",
                        "context_id",
                        "model_lifetime",
                        "context_lifetime",
                        "mapping_paths",
                        "mapping_before",
                        "mapping_after",
                        "process_rss_before_bytes",
                        "process_rss_after_bytes",
                        "process_pss_before_bytes",
                        "process_pss_after_bytes",
                        "process_anonymous_before_bytes",
                        "process_anonymous_after_bytes",
                        "errors",
                        "gpu_execution_residency_before_unload",
                    ]
                }
            if "gpu_observability" in obj:
                buffers = (obj["gpu_observability"] or {}).get("buffers")
                out["memory_buffers"] = buffers
    dst.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k in ("capabilities", "statuses")}, sort_keys=True)[:500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
