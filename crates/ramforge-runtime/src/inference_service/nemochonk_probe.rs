//! Opt-in M3-B real-target bounded CPU / tokenizer probe.
//!
//! This module is compiled only for tests and runs only when
//! `FORGE_NEMOCHONK_GGUF` points to the local read-only target artifact. It
//! exercises the real RAMforge bounded CPU admission/load/context/unload path
//! without decode or generation, and records native memory/tokenizer facts.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use serde_json::{json, Map, Value};

use super::*;
use crate::bounded_cpu::{evaluate_bounded_cpu_admission, BoundedCpuPolicy, BoundedCpuRequest};
use crate::context_config::KvCacheType;
use crate::machine_profile::{collect_machine_profile, CpuRuntimeSettings, MachineProfileConfig};
use crate::model_requirements::{model_requirements, ModelRequirementConfig};
use crate::profiling::model_profile;
use crate::runtime_plan::RuntimePlan;

fn parse_kb_fields(text: &str, keys: &[&str]) -> Value {
    let mut map = Map::new();
    for line in text.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let key = key.trim();
        if !keys.contains(&key) {
            continue;
        }
        let parts: Vec<&str> = rest.split_whitespace().collect();
        let Some(value) = parts.first().and_then(|value| value.parse::<u64>().ok()) else {
            continue;
        };
        let bytes = if parts.get(1) == Some(&"kB") {
            value.saturating_mul(1024)
        } else {
            value
        };
        map.insert(key.to_string(), json!(bytes));
    }
    Value::Object(map)
}

fn proc_status() -> Value {
    let text = fs::read_to_string("/proc/self/status").unwrap_or_default();
    parse_kb_fields(
        &text,
        &[
            "VmPeak", "VmSize", "VmHWM", "VmRSS", "RssAnon", "RssFile", "RssShmem", "VmData",
            "VmStk", "VmSwap",
        ],
    )
}

fn smaps_rollup() -> Value {
    let text = fs::read_to_string("/proc/self/smaps_rollup").unwrap_or_default();
    parse_kb_fields(
        &text,
        &[
            "Rss",
            "Pss",
            "Pss_Anon",
            "Pss_File",
            "Pss_Shmem",
            "Shared_Clean",
            "Shared_Dirty",
            "Private_Clean",
            "Private_Dirty",
            "Anonymous",
            "Swap",
        ],
    )
}

fn mapping_value(residency: &crate::page_residency::MappingResidency) -> Value {
    json!({
        "mapping_count": residency.mapping_count,
        "mapped_bytes": residency.mapped_bytes,
        "rss_bytes": residency.rss_bytes,
        "pss_bytes": residency.pss_bytes,
        "shared_clean_bytes": residency.shared_clean_bytes,
        "private_clean_bytes": residency.private_clean_bytes,
        "private_dirty_bytes": residency.private_dirty_bytes,
        "anonymous_bytes": residency.anonymous_bytes,
    })
}

fn mapping_residency(paths: &[PathBuf]) -> Value {
    let per_path: Vec<Value> = paths
        .iter()
        .map(|path| {
            json!({
                "file": path.to_string_lossy(),
                "mapping": crate::page_residency::model_mapping_residency(path).as_ref().map(mapping_value),
            })
        })
        .collect();
    let combined =
        crate::page_residency::model_mapping_residency_paths(paths.iter().map(PathBuf::as_path))
            .as_ref()
            .map(mapping_value);
    json!({
        "per_file": per_path,
        "combined": combined,
    })
}

fn tensor_summary(tensors: &[crate::memory_intel::TensorStorageRecord]) -> Value {
    let mut host = 0u64;
    let mut non_host = 0u64;
    let mut file_backed = 0u64;
    let mut non_file_backed = 0u64;
    let mut tensor_bytes = 0u64;
    let mut non_file_backed_bytes = 0u64;
    let mut groups: BTreeMap<(String, String, String, bool, bool), (u64, u64, u64)> =
        BTreeMap::new();
    for tensor in tensors {
        if tensor.is_host {
            host += 1;
        } else {
            non_host += 1;
        }
        if tensor.file_backed {
            file_backed += 1;
        } else {
            non_file_backed += 1;
            non_file_backed_bytes = non_file_backed_bytes.saturating_add(tensor.tensor_bytes);
        }
        tensor_bytes = tensor_bytes.saturating_add(tensor.tensor_bytes);
        let entry = groups
            .entry((
                tensor.buffer_type.clone(),
                tensor.device_name.clone(),
                tensor.type_name.clone(),
                tensor.is_host,
                tensor.file_backed,
            ))
            .or_default();
        entry.0 += 1;
        entry.1 = entry.1.saturating_add(tensor.tensor_bytes);
        entry.2 = entry.2.max(tensor.buffer_bytes);
    }
    let group_values: Vec<Value> = groups
        .into_iter()
        .map(
            |(
                (buffer_type, device_name, type_name, is_host, file_backed),
                (count, bytes, max_buf),
            )| {
                json!({
                    "buffer_type": buffer_type,
                    "device_name": device_name,
                    "type_name": type_name,
                    "is_host": is_host,
                    "file_backed": file_backed,
                    "tensor_count": count,
                    "tensor_bytes": bytes,
                    "max_buffer_bytes": max_buf,
                })
            },
        )
        .collect();
    json!({
        "tensor_count": tensors.len(),
        "host_tensor_count": host,
        "non_host_tensor_count": non_host,
        "file_backed_tensor_count": file_backed,
        "non_file_backed_tensor_count": non_file_backed,
        "tensor_bytes": tensor_bytes,
        "non_file_backed_tensor_bytes": non_file_backed_bytes,
        "buffer_groups": group_values,
    })
}

fn summarize_observation(observation: &crate::memory_intel::RuntimeMemoryObservation) -> Value {
    json!({
        "model_breakdown": observation.model_breakdown,
        "context_breakdown": observation.context_breakdown,
        "tensor_summary": tensor_summary(&observation.tensors),
        "mapping_mapped_bytes": observation.mapping_mapped_bytes,
        "mapping_resident_bytes": observation.mapping_resident_bytes,
        "mapping_pss_bytes": observation.mapping_pss_bytes,
        "process_rss_bytes": observation.process_rss_bytes,
        "process_pss_bytes": observation.process_pss_bytes,
        "sampled_at_unix_ms": observation.sampled_at_unix_ms,
    })
}

fn option_u32(value: Option<forge_core::TokenId>) -> Option<u32> {
    value
}

fn provider_ids_value(result: &Result<Vec<u32>, forge_core::Error>) -> Value {
    match result {
        Ok(ids) => json!({"ok": ids}),
        Err(error) => json!({"error": error.to_string()}),
    }
}

fn provider_string_value(result: &Result<String, forge_core::Error>) -> Value {
    match result {
        Ok(text) => json!({"ok": text}),
        Err(error) => json!({"error": error.to_string()}),
    }
}

fn provider_bits_value(result: &Result<forge_core::TokenAttr, forge_core::Error>) -> Value {
    match result {
        Ok(attr) => json!({"ok": attr.bits()}),
        Err(error) => json!({"error": error.to_string()}),
    }
}

fn tokenizer_report(service: &InferenceService, gguf: &ramforge_core::GgufModel) -> Value {
    let pure = match service.tokenizer.as_ref() {
        Some(tokenizer) => Some(tokenizer),
        None => None,
    };
    let pure_owned;
    let pure = match pure {
        Some(tokenizer) => tokenizer,
        None => match ramforge_core::Tokenizer::from_gguf(gguf) {
            Ok(tokenizer) => {
                pure_owned = tokenizer;
                &pure_owned
            }
            Err(error) => {
                return json!({
                    "pure_ramforge_tokenizer": {"construction_error": error},
                });
            }
        },
    };
    let mut report = Map::new();
    report.insert(
        "pure_ramforge_tokenizer".to_string(),
        json!({
            "model": pure.model,
            "pre": pure.pre,
            "vocab_size": pure.vocab_size(),
            "merges": pure.merges.as_ref().map(Vec::len),
            "bos_id": pure.bos_id,
            "eos_id": pure.eos_id,
            "unk_id": pure.unk_id,
            "pad_id": pure.pad_id,
            "add_bos": pure.add_bos,
            "add_eos": pure.add_eos,
        }),
    );
    let provider_result = service
        .model
        .as_ref()
        .map(|model| model.open_tokenizer())
        .transpose();
    let provider = match provider_result {
        Ok(Some(tokenizer)) => tokenizer,
        Ok(None) => {
            report.insert(
                "provider_tokenizer".to_string(),
                json!({"error": "model not loaded"}),
            );
            return Value::Object(report);
        }
        Err(error) => {
            report.insert(
                "provider_tokenizer".to_string(),
                json!({"open_error": error.to_string()}),
            );
            return Value::Object(report);
        }
    };
    let provider_special = provider.special_tokens();
    report.insert(
        "provider_tokenizer".to_string(),
        json!({
            "n_vocab": provider.n_vocab(),
            "vocab_type": format!("{:?}", provider.vocab_type()),
            "adds_bos": provider.adds_bos(),
            "adds_eos": provider.adds_eos(),
            "special_tokens": {
                "bos": option_u32(provider_special.bos),
                "eos": option_u32(provider_special.eos),
                "eot": option_u32(provider_special.eot),
                "sep": option_u32(provider_special.sep),
                "nl": option_u32(provider_special.nl),
                "pad": option_u32(provider_special.pad),
                "mask": option_u32(provider_special.mask),
            },
            "ramforge_service_encode_prompt": service.encode_prompt_text("2+2=4; 1234567 café 😀").map_err(|error| error.to_string()),
        }),
    );
    let probe_texts = [
        "The capital of France is",
        "Hello, world!",
        "hello   world\nnext",
        "2+2=4; 1234567",
        "café naïve — résumé",
        "日本語のテスト",
        "emoji 😀 test",
        "<s>[INST] hi [/INST]",
        " leading space",
        "trailing space ",
        "",
    ];
    let mut add_opts = forge_core::EncodeOptions::default();
    add_opts.add_special = true;
    add_opts.parse_special = false;
    let mut no_opts = add_opts;
    no_opts.add_special = false;
    let mut parse_opts = add_opts;
    parse_opts.parse_special = true;
    let decode_default = forge_core::DecodeOptions::default();
    let mut decode_unparse = decode_default;
    decode_unparse.unparse_special = true;
    let mut decode_remove = decode_default;
    decode_remove.remove_special = true;

    let mut cases = Vec::new();
    for text in probe_texts {
        let pure_add = pure.encode(text, true);
        let pure_no = pure.encode(text, false);
        let provider_add = provider.encode(text, &add_opts);
        let provider_no = provider.encode(text, &no_opts);
        let provider_parse = provider.encode(text, &parse_opts);
        let provider_decode_add = match &provider_add {
            Ok(ids) => provider_string_value(&provider.decode(ids, &decode_default)),
            Err(error) => json!({"provider_encode_error": error.to_string()}),
        };
        let pure_decode_provider_add = match &provider_add {
            Ok(ids) => json!({"ok": pure.decode(ids)}),
            Err(error) => json!({"provider_encode_error": error.to_string()}),
        };
        let pure_decode_pure_add = pure.decode(&pure_add);
        cases.push(json!({
            "text": text,
            "pure_add_special": pure_add,
            "pure_no_special": pure_no,
            "provider_add_special": provider_ids_value(&provider_add),
            "provider_no_special": provider_ids_value(&provider_no),
            "provider_parse_special_add_special": provider_ids_value(&provider_parse),
            "matches_add_special": provider_add.as_ref().map(|ids| ids == &pure_add).unwrap_or(false),
            "matches_no_special": provider_no.as_ref().map(|ids| ids == &pure_no).unwrap_or(false),
            "pure_decode_pure_add": pure_decode_pure_add,
            "provider_decode_provider_add": provider_decode_add,
            "pure_decode_provider_add": pure_decode_provider_add,
        }));
    }
    report.insert("encode_decode_cases".to_string(), Value::Array(cases));

    let mut special_cases = Vec::new();
    for (name, id) in [
        ("bos", pure.bos_id),
        ("eos", pure.eos_id),
        ("unk", pure.unk_id),
        ("pad", pure.pad_id),
    ] {
        let Some(id) = id else {
            continue;
        };
        let provider_decode_default = provider.decode(&[id], &decode_default);
        let provider_decode_unparse = provider.decode(&[id], &decode_unparse);
        let provider_decode_remove = provider.decode(&[id], &decode_remove);
        let provider_text = provider.token_text(id);
        let provider_attr = provider.token_attr(id);
        special_cases.push(json!({
            "name": name,
            "id": id,
            "pure_token_text": pure.tokens.get(id as usize),
            "pure_decode": pure.decode(&[id]),
            "provider_token_text": provider_string_value(&provider_text),
            "provider_token_attr_bits": provider_bits_value(&provider_attr),
            "provider_decode_default": provider_string_value(&provider_decode_default),
            "provider_decode_unparse": provider_string_value(&provider_decode_unparse),
            "provider_decode_remove": provider_string_value(&provider_decode_remove),
        }));
    }
    report.insert(
        "special_token_cases".to_string(),
        Value::Array(special_cases),
    );

    let out_of_range_provider = provider.decode(&[u32::MAX], &decode_default);
    let out_of_range_pure = pure.decode(&[u32::MAX]);
    report.insert(
        "out_of_range_decode".to_string(),
        json!({
            "provider_result": provider_string_value(&out_of_range_provider),
            "pure_result": out_of_range_pure,
        }),
    );
    report.insert(
        "special_tokens_detected_by_pure".to_string(),
        json!({
            "control_and_user_defined_count": pure
                .tokens
                .iter()
                .zip(pure.token_types.iter())
                .filter(|(_, token_type)| matches!(token_type, ramforge_core::tokenizer::TokenType::Control | ramforge_core::tokenizer::TokenType::UserDefined))
                .count(),
        }),
    );
    Value::Object(report)
}

fn model_metadata_json(model: &ForgeCoreModel) -> Value {
    let metadata = model.metadata();
    let lifetime = model.lifetime_state().map(|state| {
        json!({
            "instance_id": state.instance_id,
            "active_contexts": state.active_contexts,
            "inflight_contexts": state.inflight_contexts,
            "quiescent": state.quiescent,
        })
    });
    json!({
        "n_params": metadata.n_params,
        "vocab_size": metadata.vocab_size,
        "size_bytes": metadata.size_bytes,
        "context_length": metadata.context_length,
        "embedding_length": metadata.embedding_length,
        "layer_count": metadata.layer_count,
        "head_count": metadata.head_count,
        "kv_head_count": metadata.kv_head_count,
        "load_mode": metadata.load_mode_label(),
        "weight_repacking": metadata.weight_repacking_label(),
        "effective_gpu_layers": metadata.effective_gpu_layers,
        "gpu_transformer_layers": metadata.gpu_transformer_layers,
        "cpu_transformer_layers": metadata.cpu_transformer_layers,
        "output_device_type": metadata.output_device_type,
        "description": metadata.description,
        "lifetime": lifetime.ok(),
    })
}

fn error_json(error: &ServiceError) -> Value {
    json!({
        "error": error.to_string(),
        "debug": format!("{error:?}"),
    })
}

fn write_report(report: &Value) {
    if let Some(path) = std::env::var_os("M3B_REPORT_PATH") {
        let path = PathBuf::from(path);
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Err(error) = fs::write(
            &path,
            serde_json::to_string_pretty(report).unwrap_or_else(|_| "{}".to_string()),
        ) {
            eprintln!("M3B_PROBE_WRITE_ERROR {}: {error}", path.display());
        } else {
            eprintln!("M3B_PROBE_REPORT_WRITTEN {}", path.display());
        }
    }
    eprintln!(
        "M3B_PROBE_SUMMARY {}",
        serde_json::to_string(&json!({
            "admission_outcome": report.pointer("/admission/outcome"),
            "load_stage": report.pointer("/load/status"),
            "session_stage": report.pointer("/context/status"),
            "context_breakdown": report.pointer("/context/memory_observation/context_breakdown"),
            "effective": report.pointer("/context/status/effective_context_tokens"),
            "tokenizer_cases": report.pointer("/tokenizer/encode_decode_cases").and_then(Value::as_array).map(Vec::len),
        }))
        .unwrap_or_default()
    );
}

#[test]
#[ignore = "requires FORGE_NEMOCHONK_GGUF=<local NemoChonk first shard> and native CPU build; performs bounded CPU load/context without decode"]
fn nemochonk_bounded_cpu_m3b_probe() {
    let Some(path) = std::env::var_os("FORGE_NEMOCHONK_GGUF").map(PathBuf::from) else {
        eprintln!("SKIP: FORGE_NEMOCHONK_GGUF not set");
        return;
    };
    if !path.is_file() {
        eprintln!("SKIP: FORGE_NEMOCHONK_GGUF path is not a file");
        return;
    }
    let mut report = Map::new();
    report.insert(
        "probe".to_string(),
        json!("nemochonk_bounded_cpu_m3b_probe"),
    );
    report.insert(
        "baseline_process".to_string(),
        json!({"status": proc_status(), "smaps_rollup": smaps_rollup()}),
    );

    let model_set = match ramforge_core::discover_model_set(&path) {
        Ok(set) => set,
        Err(error) => {
            report.insert("setup_error".to_string(), json!(error.to_string()));
            write_report(&Value::Object(report));
            return;
        }
    };
    let shard_paths: Vec<PathBuf> = model_set
        .shards
        .iter()
        .map(|shard| shard.path.clone())
        .collect();
    report.insert(
        "shards".to_string(),
        json!(shard_paths
            .iter()
            .map(|path| {
                let metadata = fs::metadata(path).ok();
                json!({
                    "file": path.to_string_lossy(),
                    "size_bytes": metadata.as_ref().map(|value| value.len()),
                })
            })
            .collect::<Vec<_>>()),
    );
    let context_tokens = std::env::var("M3B_CONTEXT")
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .unwrap_or(64);
    let kv_type_k = std::env::var("M3B_KV_K")
        .ok()
        .and_then(|value| KvCacheType::parse(&value).ok())
        .unwrap_or(KvCacheType::F16);
    let kv_type_v = std::env::var("M3B_KV_V")
        .ok()
        .and_then(|value| KvCacheType::parse(&value).ok())
        .unwrap_or(KvCacheType::F16);
    report.insert(
        "requested_overrides".to_string(),
        json!({
            "context_tokens": context_tokens,
            "kv_type_k": kv_type_k.label(),
            "kv_type_v": kv_type_v.label(),
        }),
    );
    let gguf = model_set.merged_model();
    let requirements = {
        let mut requirements = model_requirements(
            &gguf,
            ModelRequirementConfig {
                context_tokens,
                batch_tokens: 1,
                kv_bytes_per_element: 2,
            },
        );
        if let Err(error) = requirements.apply_kv_cache_types(kv_type_k, kv_type_v) {
            report.insert("requirements_error".to_string(), json!(error));
            write_report(&Value::Object(report));
            return;
        }
        requirements
    };
    report.insert(
        "requirements".to_string(),
        serde_json::to_value(&requirements).unwrap_or(Value::Null),
    );
    let machine = collect_machine_profile(&MachineProfileConfig {
        model_path: Some(path.clone()),
        ram_budget_bytes: None,
        cpu: CpuRuntimeSettings {
            selected_threads: Some(2),
            user_thread_limit: None,
        },
        ..MachineProfileConfig::default()
    });
    report.insert(
        "machine".to_string(),
        serde_json::to_value(&machine).unwrap_or(Value::Null),
    );
    let plan = match RuntimePlan::resolve_bounded_cpu(
        &machine,
        &requirements,
        path.to_string_lossy().as_ref(),
        &BoundedCpuRequest {
            context_tokens,
            batch_tokens: 1,
            ubatch_tokens: Some(1),
            threads: 2,
            kv_type_k: Some(kv_type_k),
            kv_type_v: Some(kv_type_v),
        },
    ) {
        Ok(plan) => plan,
        Err(error) => {
            report.insert("plan_error".to_string(), json!(error));
            write_report(&Value::Object(report));
            return;
        }
    };
    report.insert(
        "plan".to_string(),
        serde_json::to_value(&plan).unwrap_or(Value::Null),
    );
    let profile = model_profile(&gguf);
    let admission = evaluate_bounded_cpu_admission(
        &machine,
        &profile,
        &requirements,
        &plan,
        &BoundedCpuPolicy::default(),
    );
    report.insert(
        "admission".to_string(),
        serde_json::to_value(&admission).unwrap_or(Value::Null),
    );
    if !admission.is_admitted() {
        report.insert(
            "stopped".to_string(),
            json!("admission did not authorize load; no load attempted"),
        );
        write_report(&Value::Object(report));
        return;
    }
    let mut service = match InferenceService::new(plan)
        .and_then(|service| service.with_bounded_cpu(BoundedCpuPolicy::default()))
    {
        Ok(service) => service,
        Err(error) => {
            report.insert("service_error".to_string(), error_json(&error));
            write_report(&Value::Object(report));
            return;
        }
    };
    report.insert(
        "post_plan_process".to_string(),
        json!({"status": proc_status(), "smaps_rollup": smaps_rollup(), "mappings": mapping_residency(&shard_paths)}),
    );
    let load_started = Instant::now();
    let load_result = service.load();
    report.insert(
        "load".to_string(),
        match &load_result {
            Ok(()) => json!({
                "status": "ok",
                "elapsed_ms": load_started.elapsed().as_millis() as u64,
                "service_status": service.status(),
                "admission": service.bounded_cpu_admission(),
                "residency": service.bounded_cpu_residency(),
                "model_metadata": service.model.as_ref().map(model_metadata_json),
                "memory_observation": service.memory_observation().ok().as_ref().map(summarize_observation),
                "process": {"status": proc_status(), "smaps_rollup": smaps_rollup(), "mappings": mapping_residency(&shard_paths)},
            }),
            Err(error) => json!({
                "status": "error",
                "elapsed_ms": load_started.elapsed().as_millis() as u64,
                "error": error_json(error),
                "service_state": service.state(),
                "service_status": service.status(),
                "admission": service.bounded_cpu_admission(),
                "residency": service.bounded_cpu_residency(),
                "process": {"status": proc_status(), "smaps_rollup": smaps_rollup(), "mappings": mapping_residency(&shard_paths)},
            }),
        },
    );
    if load_result.is_err() {
        report.insert("tokenizer".to_string(), tokenizer_report(&service, &gguf));
        service.unload();
        report.insert(
            "cleanup".to_string(),
            json!({
                "service_state_after_unload": service.state(),
                "service_status_after_unload": service.status(),
                "process_after_unload": {"status": proc_status(), "smaps_rollup": smaps_rollup(), "mappings": mapping_residency(&shard_paths)},
            }),
        );
        write_report(&Value::Object(report));
        return;
    }

    let session_started = Instant::now();
    let session_result = service.create_session();
    let context_observation = match &session_result {
        Ok(()) => {
            let effective = service.session.as_ref().map(|session| {
                let config = session.effective_context_configuration();
                json!({
                    "requested_context_tokens": config.requested.n_ctx,
                    "requested_batch_tokens": config.requested.n_batch,
                    "requested_ubatch_tokens": config.requested.n_ubatch,
                    "requested_sequence_max": config.requested.n_seq_max,
                    "requested_threads": config.requested.n_threads,
                    "requested_threads_batch": config.requested.n_threads_batch,
                    "requested_kv_type_k": config.requested.kv_type_k.label(),
                    "requested_kv_type_v": config.requested.kv_type_v.label(),
                    "requested_flash_attn": config.requested.flash_attn.label(),
                    "effective_context_tokens": config.effective_context_tokens,
                    "effective_batch_tokens": config.effective_batch_tokens,
                    "effective_ubatch_tokens": config.effective_ubatch_tokens,
                    "effective_sequence_max": config.effective_sequence_max,
                    "effective_threads": config.effective_threads,
                    "effective_threads_batch": config.effective_threads_batch,
                    "context_length_per_sequence": session.context_length_per_sequence(),
                    "kv_types_native_readback": config.kv_types_native_readback,
                })
            });
            let lifetime = service.session.as_ref().and_then(|session| {
                session.lifetime_state().ok().map(|state| {
                    json!({
                        "context_id": state.context_id,
                        "execution_generation": state.execution_generation,
                        "inflight": state.inflight,
                        "synchronized": state.synchronized,
                    })
                })
            });
            let state_size = service
                .session
                .as_mut()
                .and_then(|session| session.state_size().ok());
            let model_lifetime = service.session.as_ref().and_then(|session| {
                session.model_lifetime_state().ok().map(|state| {
                    json!({
                        "instance_id": state.instance_id,
                        "active_contexts": state.active_contexts,
                        "inflight_contexts": state.inflight_contexts,
                        "quiescent": state.quiescent,
                    })
                })
            });
            json!({
                "effective": effective,
                "context_lifetime": lifetime,
                "state_size_serialization_only": state_size,
                "model_lifetime": model_lifetime,
                "memory_observation": service.memory_observation().ok().as_ref().map(summarize_observation),
                "process": {"status": proc_status(), "smaps_rollup": smaps_rollup(), "mappings": mapping_residency(&shard_paths)},
            })
        }
        Err(_) => Value::Null,
    };
    report.insert(
        "context".to_string(),
        match &session_result {
            Ok(()) => json!({
                "status": "ok",
                "elapsed_ms": session_started.elapsed().as_millis() as u64,
                "service_status": service.status(),
                "admission": service.bounded_cpu_admission(),
                "residency": service.bounded_cpu_residency(),
                "effective": context_observation.pointer("/effective"),
                "context_lifetime": context_observation.pointer("/context_lifetime"),
                "state_size_serialization_only": context_observation.pointer("/state_size_serialization_only"),
                "model_lifetime": context_observation.pointer("/model_lifetime"),
                "memory_observation": context_observation.pointer("/memory_observation"),
                "process": context_observation.pointer("/process"),
            }),
            Err(error) => json!({
                "status": "error",
                "elapsed_ms": session_started.elapsed().as_millis() as u64,
                "error": error_json(error),
                "service_state": service.state(),
                "service_status": service.status(),
                "admission": service.bounded_cpu_admission(),
                "residency": service.bounded_cpu_residency(),
                "process": {"status": proc_status(), "smaps_rollup": smaps_rollup(), "mappings": mapping_residency(&shard_paths)},
            }),
        },
    );
    report.insert("tokenizer".to_string(), tokenizer_report(&service, &gguf));
    drop(gguf);

    service.unload();
    report.insert(
        "cleanup".to_string(),
        json!({
            "service_state_after_unload": service.state(),
            "service_status_after_unload": service.status(),
            "process_after_unload": {"status": proc_status(), "smaps_rollup": smaps_rollup(), "mappings": mapping_residency(&shard_paths)},
        }),
    );
    write_report(&Value::Object(report));
}
