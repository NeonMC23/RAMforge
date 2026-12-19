//! Metadata-only real MoE admission audit.
//!
//! This test never opens a model session, decodes tokens, or executes a model.
//! It checks RAMforge's actual parser/catalog plus the actual callback-scoped
//! CUDA dynamic-expert bridge admission against existing local non-fixture MoE
//! metadata:
//! - DeepSeek-Coder-V2-Lite Q4_K_M uses only the validated quantized routed
//!   dtype set (`Q4_K`, `Q5_0`, `Q8_0`) and is admitted at metadata level.
//! - Qwen3.8-177B IQ2_M routes `IQ4_NL`/`IQ2_S`, which are rejected before any
//!   budget/device work; the 177B artifact is never loaded or executed.
//!
//! Real hardware execution for DeepSeek is a separate ignored test
//! (`real_moe_cuda_execution.rs`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use ramforge_core::{DataSourceError, GgufDataSource, MetadataValue};
use ramforge_runtime::{
    CudaDynamicExpertBridge, CudaDynamicExpertError, DeviceMemoryBudget, ExpertCacheConfig,
    PrefetchConfig, R12GpuRuntime, SharedMemoryBudget, WeightStreamingConfig,
};
use serde_json::{json, Value};

struct ExpectedModel {
    label: &'static str,
    architecture: &'static str,
    routed_tensors: usize,
    routed_layers: usize,
    expert_count: u32,
    expert_used_count: u64,
    routed_bytes: u64,
    expect_admitted: bool,
    rejection_must_contain: Option<&'static str>,
    metadata_keys: &'static [&'static str],
}

const DEEPSEEK: ExpectedModel = ExpectedModel {
    label: "DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M",
    architecture: "deepseek2",
    routed_tensors: 78,
    routed_layers: 26,
    expert_count: 64,
    expert_used_count: 6,
    routed_bytes: 9_527_361_536,
    expect_admitted: true,
    rejection_must_contain: None,
    metadata_keys: &[
        "deepseek2.leading_dense_block_count",
        "deepseek2.expert_shared_count",
        "deepseek2.expert_feed_forward_length",
        "deepseek2.expert_weights_scale",
        "deepseek2.attention.kv_lora_rank",
        "deepseek2.attention.key_length",
        "deepseek2.attention.value_length",
        "deepseek2.rope.scaling.type",
        "deepseek2.rope.scaling.factor",
        "deepseek2.rope.scaling.original_context_length",
    ],
};

const QWEN177: ExpectedModel = ExpectedModel {
    label: "Qwen3.8-177B-Flash-Next-Uncensored-IQ2_M",
    architecture: "qwen4exp",
    routed_tensors: 144,
    routed_layers: 48,
    expert_count: 512,
    expert_used_count: 10,
    routed_bytes: 48_444_211_200,
    expect_admitted: false,
    rejection_must_contain: Some(
        "routed tensor 'blk.0.ffn_down_exps.weight' has unsupported GGML dtype IQ4_NL",
    ),
    metadata_keys: &[
        "qwen4exp.expert_shared_feed_forward_length",
        "qwen4exp.expert_feed_forward_length",
        "qwen4exp.attention.key_length",
        "qwen4exp.attention.value_length",
        "qwen4exp.attention.indexer.head_count",
        "qwen4exp.attention.indexer.key_length",
        "qwen4exp.embedding_length_per_layer_input",
    ],
};

fn metadata_value_text(value: &MetadataValue) -> String {
    if let Some(number) = value.as_u64() {
        number.to_string()
    } else if let Some(text) = value.as_string() {
        text.to_string()
    } else {
        value.to_string()
    }
}

fn routed_layer(name: &str) -> Option<u32> {
    name.strip_prefix("blk.")
        .and_then(|rest| rest.split('.').next())
        .and_then(|layer| layer.parse::<u32>().ok())
}

fn routed_suffix(name: &str) -> String {
    name.rsplit_once(".weight")
        .map(|(prefix, _)| prefix.rsplit('.').next().unwrap_or(prefix))
        .unwrap_or(name)
        .to_string()
}

fn audit_model(
    expected: &ExpectedModel,
    path: &Path,
    runtime: &R12GpuRuntime,
) -> Result<Value, DataSourceError> {
    let started = Instant::now();
    let source = GgufDataSource::open(path)?;
    source.set_profiling(true);
    let model = source.model();
    let info = model.info();
    assert_eq!(
        info.architecture.as_deref(),
        Some(expected.architecture),
        "{} architecture",
        expected.label
    );
    assert_eq!(info.expert_count, Some(u64::from(expected.expert_count)));
    assert_eq!(info.expert_used_count, Some(expected.expert_used_count));

    let catalog = ramforge_runtime::ExpertCatalog::inspect(model)
        .expect("real model metadata catalog inspection");
    assert_eq!(catalog.expert_count, expected.expert_count);
    assert_eq!(catalog.layers.len(), expected.routed_layers);
    assert_eq!(
        catalog.total_experts,
        u64::try_from(expected.routed_layers).expect("layer count")
            * u64::from(expected.expert_count)
    );
    assert_eq!(catalog.total_routed_bytes, expected.routed_bytes);

    let routed: Vec<_> = model
        .tensors
        .iter()
        .filter(|tensor| tensor.name.ends_with("_exps.weight"))
        .collect();
    assert_eq!(routed.len(), expected.routed_tensors);

    let mut layers = BTreeSet::new();
    let mut suffixes = BTreeMap::<String, usize>::new();
    let mut dtype_counts = BTreeMap::<String, usize>::new();
    let mut dtype_shapes = BTreeMap::<String, usize>::new();
    let mut routed_bytes = 0u64;
    for tensor in &routed {
        let layer = routed_layer(&tensor.name).expect("routed layer index");
        layers.insert(layer);
        *suffixes.entry(routed_suffix(&tensor.name)).or_default() += 1;
        let dtype = tensor.ggml_type.name().to_string();
        *dtype_counts.entry(dtype.clone()).or_default() += 1;
        let shape = tensor
            .dimensions
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join("x");
        *dtype_shapes
            .entry(format!("{dtype}:[{shape}]"))
            .or_default() += 1;
        routed_bytes = routed_bytes
            .checked_add(tensor.byte_length.expect("routed tensor byte length"))
            .expect("routed byte sum");
    }
    assert_eq!(layers.len(), expected.routed_layers);
    assert_eq!(routed_bytes, expected.routed_bytes);
    assert!(!dtype_counts.contains_key("F32"));

    let profile = source.io_profile();
    assert_eq!(profile.bytes_read, 0, "metadata catalog read payload bytes");
    assert_eq!(profile.read_operations, 0);
    assert_eq!(profile.logical_tensor_reads, 0);

    let metadata = expected
        .metadata_keys
        .iter()
        .filter_map(|key| {
            model
                .get_metadata(key)
                .map(|value| ((*key).to_string(), metadata_value_text(value)))
        })
        .collect::<BTreeMap<_, _>>();

    let host_budget = Arc::new(SharedMemoryBudget::new(64 * 1024 * 1024).expect("host budget"));
    let device_budget = Arc::new(
        DeviceMemoryBudget::new(
            format!(
                "cuda:{} {}",
                runtime.device().ordinal,
                runtime.device().name
            ),
            64 * 1024 * 1024,
            0,
        )
        .expect("device budget"),
    );
    let cache_config = ExpertCacheConfig {
        weight: WeightStreamingConfig {
            resident_capacity_bytes: 16 * 1024 * 1024,
            staging_bytes: 4 * 1024 * 1024,
        },
        prefetch: PrefetchConfig::demand_only(),
    };
    let admission_started = Instant::now();
    let result = CudaDynamicExpertBridge::new_with_budgets(
        path,
        cache_config,
        Arc::clone(&host_budget),
        Arc::clone(&device_budget),
        runtime,
    );
    let admission_elapsed_ms = admission_started.elapsed().as_millis() as u64;
    let (admitted, rejection_kind, rejection) = match result {
        Ok(bridge) => {
            assert!(
                expected.expect_admitted,
                "{} unexpectedly admitted",
                expected.label
            );
            assert!(!bridge.model_id().is_empty());
            bridge.close().expect("close metadata bridge");
            (true, None, None)
        }
        Err(error) => {
            assert!(
                !expected.expect_admitted,
                "{} unexpectedly rejected: {error}",
                expected.label
            );
            let rejection = match &error {
                CudaDynamicExpertError::Unsupported(message) => message.clone(),
                other => panic!(
                    "{} expected metadata Unsupported rejection, got {other:?}",
                    expected.label
                ),
            };
            if let Some(required) = expected.rejection_must_contain {
                assert!(
                    rejection.contains(required),
                    "{} rejection did not match expected blocker: {rejection}",
                    expected.label
                );
            }
            (false, Some("Unsupported"), Some(rejection))
        }
    };

    let host_after = host_budget.snapshot().expect("host snapshot");
    let device_after = device_budget.snapshot().expect("device snapshot");
    assert_eq!(host_after.used_bytes, 0);
    assert_eq!(device_after.used_bytes, 0);
    let runtime_stats = runtime.stats().expect("runtime stats");
    assert_eq!(runtime_stats.current_owned_bytes, 0);
    assert_eq!(runtime_stats.current_registered_bytes, 0);
    assert_eq!(runtime_stats.inflight_operations, 0);

    Ok(json!({
        "model": expected.label,
        "classification": "metadata_only_bridge_admission_audit",
        "real_model_cuda_executed": false,
        "architecture": info.architecture,
        "block_count": info.block_count,
        "embedding_length": info.embedding_length,
        "context_length": info.context_length,
        "expert_count": info.expert_count,
        "expert_used_count": info.expert_used_count,
        "tensor_count": model.tensors.len(),
        "merged_file_size_bytes": model.file_size,
        "routed_tensor_count": routed.len(),
        "routed_layer_count": layers.len(),
        "routed_tensor_suffix_counts": suffixes,
        "routed_dtype_counts": dtype_counts,
        "routed_dtype_shape_counts": dtype_shapes,
        "routed_total_bytes": routed_bytes,
        "catalog_total_experts": catalog.total_experts,
        "metadata": metadata,
        "catalog_payload_bytes_read": profile.bytes_read,
        "admitted_for_validated_dtype_policy": admitted,
        "rejection_kind": rejection_kind,
        "rejection": rejection,
        "host_budget_used_bytes_after": host_after.used_bytes,
        "device_budget_used_bytes_after": device_after.used_bytes,
        "runtime_owned_bytes_after": runtime_stats.current_owned_bytes,
        "runtime_registered_bytes_after": runtime_stats.current_registered_bytes,
        "runtime_inflight_operations_after": runtime_stats.inflight_operations,
        "admission_elapsed_ms": admission_elapsed_ms,
        "total_elapsed_ms": started.elapsed().as_millis() as u64,
    }))
}

#[test]
#[ignore = "requires existing local real MoE GGUF env paths, CUDA runtime and metadata-only admission audit; does not execute a model"]
fn real_moe_metadata_compatibility_admission() {
    let cases = [
        (&DEEPSEEK, "FORGE_REAL_MOE_DEEPSEEK_GGUF"),
        (&QWEN177, "FORGE_REAL_MOE_QWEN177_GGUF"),
    ];
    let available: Vec<_> = cases
        .iter()
        .filter_map(|(expected, env_name)| {
            std::env::var_os(env_name)
                .map(PathBuf::from)
                .map(|path| (*expected, *env_name, path))
        })
        .collect();
    if available.is_empty() {
        eprintln!("SKIP: FORGE_REAL_MOE_*_GGUF not set");
        return;
    }
    for (expected, _, path) in &available {
        assert!(
            path.is_file(),
            "{} path from environment is not a file",
            expected.label
        );
    }

    let runtime = R12GpuRuntime::open(Some("cuda:0")).expect("R12 CUDA runtime");
    let mut results = Vec::new();
    for (expected, env_name, path) in &available {
        let value = audit_model(expected, path, &runtime).expect("real model metadata audit");
        eprintln!("REAL_MOE_METADATA_AUDIT {} {}", env_name, value);
        results.push(value);
    }
    if available.len() == cases.len() {
        assert_eq!(results.len(), 2);
    }
    eprintln!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema_version": 1,
            "classification": "metadata_only_admission_audit__deepseek_quantized_accepted__qwen177_rejected",
            "manual_validation": "NOT TESTED",
            "models": results,
        }))
        .expect("serialize real-model metadata audit")
    );
}
