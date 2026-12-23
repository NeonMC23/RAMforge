#![recursion_limit = "256"]

//! FC-ASYNC-05 RTX 3050 probe for generic partial-GPU NemoChonk execution.
//! Ignored by default; requires FORGE_NEMOCHONK_GGUF and CUDA native build.

use std::path::PathBuf;
use std::time::Instant;

use ramforge_runtime::{
    DeviceKind, DeviceRegistry, DeviceSelection, ExecutionConfig, FlashAttentionMode,
    ForgeCoreContextOptions, ForgeCoreModel, ForgeCoreModelOptions,
};
use serde_json::json;

fn argmax(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i as u32)
        .expect("non-empty logits")
}

fn logits_checksum(values: &[f32]) -> String {
    let mut hash = 0xcbf29ce484222325u64;
    for value in values {
        for byte in value.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    format!("{hash:016x}")
}

fn logits_summary(values: &[f32]) -> serde_json::Value {
    let finite = values.iter().all(|value| value.is_finite());
    let min = values.iter().copied().fold(f32::INFINITY, f32::min);
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    json!({
        "len": values.len(),
        "finite": finite,
        "argmax": argmax(values),
        "min": min,
        "max": max,
        "checksum": logits_checksum(values),
    })
}

fn memory_json(
    model: &ForgeCoreModel,
    session: Option<&ramforge_runtime::ForgeCoreSession>,
) -> serde_json::Value {
    let mut out = serde_json::Map::new();
    if let Ok(breakdown) = model.memory_breakdown() {
        out.insert(
            "model_buffer_breakdown".to_string(),
            serde_json::to_value(
                breakdown
                    .iter()
                    .map(|b| {
                        json!({
                            "buffer_type": format!("{:?}", b.buffer_type),
                            "device_name": b.device_name,
                            "model_bytes": b.model_bytes,
                            "context_bytes": b.context_bytes,
                            "compute_bytes": b.compute_bytes,
                        })
                    })
                    .collect::<Vec<_>>(),
            )
            .unwrap_or(serde_json::Value::Null),
        );
    }
    if let Some(session) = session {
        if let Ok(breakdown) = session.memory_breakdown() {
            out.insert(
                "context_buffer_breakdown".to_string(),
                serde_json::to_value(
                    breakdown
                        .iter()
                        .map(|b| {
                            json!({
                                "buffer_type": format!("{:?}", b.buffer_type),
                                "device_name": b.device_name,
                                "model_bytes": b.model_bytes,
                                "context_bytes": b.context_bytes,
                                "compute_bytes": b.compute_bytes,
                            })
                        })
                        .collect::<Vec<_>>(),
                )
                .unwrap_or(serde_json::Value::Null),
            );
        }
    }
    serde_json::Value::Object(out)
}

#[test]
#[ignore = "requires FORGE_NEMOCHONK_GGUF=<target shard1>, CUDA native build and RTX 3050"]
fn fc_async05_nemochonk_partial_gpu_probe() {
    let Some(path) = std::env::var_os("FORGE_NEMOCHONK_GGUF").map(PathBuf::from) else {
        eprintln!("SKIP: FORGE_NEMOCHONK_GGUF not set");
        return;
    };
    if !path.is_file() {
        eprintln!("SKIP: FORGE_NEMOCHONK_GGUF missing");
        return;
    }
    let gpu_layers: u32 = std::env::var("FORGE_NEMOCHONK_GPU_LAYERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let context_len: u32 = std::env::var("FORGE_NEMOCHONK_CTX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let threads: usize = std::env::var("FORGE_NEMOCHONK_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    let offload_kqv: Option<bool> = std::env::var("FORGE_NEMOCHONK_OFFLOAD_KQV")
        .ok()
        .map(|v| v != "0");
    let op_offload: Option<bool> = std::env::var("FORGE_NEMOCHONK_OP_OFFLOAD")
        .ok()
        .map(|v| v != "0");
    let prompt_token: u32 = std::env::var("FORGE_NEMOCHONK_PROMPT_TOKEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let max_tokens: u32 = std::env::var("FORGE_NEMOCHONK_MAX_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    forge_core::model::set_log_quiet(false);

    let registry = DeviceRegistry::discover();
    let selected = registry
        .devices()
        .iter()
        .find(|device| device.kind == DeviceKind::Gpu && device.selectable)
        .expect("selectable CUDA device")
        .clone();
    let execution = ExecutionConfig {
        device: DeviceSelection::by_id(selected.id.clone()),
        cpu_thread_count: threads,
        context_length: Some(context_len),
        check_tensors: false,
    };
    let options = ForgeCoreModelOptions {
        use_extra_bufts: false,
        gpu_layers,
        gpu_device_index: selected.registry_index,
        load_mode: forge_core::ModelLoadMode::MmapNoPrefetch,
        ..ForgeCoreModelOptions::default()
    };
    let load_started = Instant::now();
    let model =
        match ForgeCoreModel::load_for_execution_with_options(&path, execution, &registry, options)
        {
            Ok(model) => model,
            Err(error) => {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "probe": "fc_async05_nemochonk_partial_gpu_probe",
                        "load_ok": false,
                        "gpu_layers_requested": gpu_layers,
                        "error": error.to_string(),
                        "elapsed_ms": load_started.elapsed().as_millis() as u64,
                    }))
                    .unwrap()
                );
                return;
            }
        };
    let metadata = model.metadata().clone();
    let mut layer_devices = Vec::new();
    for layer in 0..metadata.layer_count {
        layer_devices.push(
            model
                .layer_device_label(layer)
                .unwrap_or_else(|e| format!("err:{e}")),
        );
    }
    let context_started = Instant::now();
    let context_options = ForgeCoreContextOptions {
        n_ctx: Some(context_len),
        n_threads: threads,
        n_threads_batch: Some(threads),
        n_batch: Some(1),
        n_ubatch: Some(1),
        n_seq_max: Some(1),
        flash_attn: FlashAttentionMode::Disabled,
        offload_kqv,
        op_offload,
        ..ForgeCoreContextOptions::default()
    };
    let mut session = match model.open_context(context_options) {
        Ok(session) => session,
        Err(error) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "probe": "fc_async05_nemochonk_partial_gpu_probe",
                    "load_ok": true,
                    "metadata": {
                        "effective_gpu_layers": metadata.effective_gpu_layers,
                        "gpu_transformer_layers": metadata.gpu_transformer_layers,
                        "cpu_transformer_layers": metadata.cpu_transformer_layers,
                        "output_device_type": metadata.output_device_type,
                        "layer_devices": layer_devices,
                    },
                    "memory_after_load": memory_json(&model, None),
                    "context_ok": false,
                    "error": error.to_string(),
                    "load_elapsed_ms": load_started.elapsed().as_millis() as u64,
                }))
                .unwrap()
            );
            return;
        }
    };
    let context_elapsed_ms = context_started.elapsed().as_millis() as u64;
    let prompt_started = Instant::now();
    let prompt_logits = match session.decode_tokens(&[prompt_token], 0) {
        Ok(logits) => logits.values().to_vec(),
        Err(error) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "probe": "fc_async05_nemochonk_partial_gpu_probe",
                    "load_ok": true,
                    "context_ok": true,
                    "effective_gpu_layers": metadata.effective_gpu_layers,
                    "layer_devices": layer_devices,
                    "memory_after_context": memory_json(&model, Some(&session)),
                    "decode_ok": false,
                    "error": error.to_string(),
                    "load_elapsed_ms": load_started.elapsed().as_millis() as u64,
                    "context_elapsed_ms": context_elapsed_ms,
                    "prompt_elapsed_ms": prompt_started.elapsed().as_millis() as u64,
                }))
                .unwrap()
            );
            return;
        }
    };
    let prompt_elapsed_ms = prompt_started.elapsed().as_millis() as u64;
    let prompt_summary = logits_summary(&prompt_logits);
    let mut token_ids = Vec::new();
    let mut next_token = prompt_summary["argmax"].as_u64().unwrap() as u32;
    let mut continuation_summary = None;
    for position in 1..=max_tokens {
        let started = Instant::now();
        match session.decode_tokens(&[next_token], position as u32) {
            Ok(logits) => {
                token_ids.push(next_token);
                let next_logits = logits.values().to_vec();
                continuation_summary = Some(json!({
                    "position": position,
                    "token_decoded": next_token,
                    "elapsed_ms": started.elapsed().as_millis() as u64,
                    "logits": logits_summary(&next_logits),
                }));
                next_token = argmax(&next_logits);
            }
            Err(error) => {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "probe": "fc_async05_nemochonk_partial_gpu_probe",
                        "load_ok": true,
                        "context_ok": true,
                        "effective_gpu_layers": metadata.effective_gpu_layers,
                        "layer_devices": layer_devices,
                        "decode_ok": false,
                        "error": error.to_string(),
                        "prompt_elapsed_ms": prompt_elapsed_ms,
                        "token_ids": token_ids,
                    }))
                    .unwrap()
                );
                return;
            }
        }
    }
    let report = json!({
        "probe": "fc_async05_nemochonk_partial_gpu_probe",
        "load_ok": true,
        "context_ok": true,
        "decode_ok": true,
        "gpu_layers_requested": gpu_layers,
        "context_len": context_len,
        "threads": threads,
        "offload_kqv": offload_kqv,
        "op_offload": op_offload,
        "metadata": {
            "effective_gpu_layers": metadata.effective_gpu_layers,
            "gpu_transformer_layers": metadata.gpu_transformer_layers,
            "cpu_transformer_layers": metadata.cpu_transformer_layers,
            "output_device_type": metadata.output_device_type,
            "layer_devices": layer_devices,
        },
        "memory_after_load": memory_json(&model, None),
        "memory_after_context": memory_json(&model, Some(&session)),
        "prompt_token": prompt_token,
        "prompt_logits": prompt_summary,
        "prompt_elapsed_ms": prompt_elapsed_ms,
        "generated_token_ids": token_ids,
        "continuation": continuation_summary,
        "load_elapsed_ms": load_started.elapsed().as_millis() as u64,
        "context_elapsed_ms": context_elapsed_ms,
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
}
