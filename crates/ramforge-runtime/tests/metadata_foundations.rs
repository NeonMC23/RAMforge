//! Synthetic generic metadata-foundation regressions.
//!
//! These tests write small metadata-only GGUF fixtures and exercise the shared
//! parser, format geometry, expert layout/catalog, KV/non-KV metadata,
//! requirements/KV consistency and capability assessment. They never load a
//! real model or execute inference.

use std::io::Write;
use std::path::PathBuf;

use ramforge_core::model_set::discover_model_set;
use ramforge_core::parse_gguf_file;
use ramforge_core::types::GgmlType;
use ramforge_runtime::capacity::expert_accounting;
use ramforge_runtime::kv_intel::KvArchitecture;
use ramforge_runtime::memory_intel::{analyze_moe, estimate_memory};
use ramforge_runtime::model_architecture::inspect_architecture;
use ramforge_runtime::model_requirements::{
    model_requirements, ModelRequirementConfig, RequirementCertainty,
};
use ramforge_runtime::moe_routing::expert_layout;
use ramforge_runtime::profiling::model_profile;
use ramforge_runtime::support::{
    capability_assessment, ensure_model_execution_supported, model_execution_support,
};
use ramforge_runtime::weight_streaming::{resolve_weight_unit, WeightUnitId};
use ramforge_runtime::{ExpertCatalog, KvCacheType};
use tempfile::NamedTempFile;

fn write_string(buffer: &mut Vec<u8>, value: &str) {
    buffer.extend_from_slice(&(value.len() as u64).to_le_bytes());
    buffer.extend_from_slice(value.as_bytes());
}

fn write_u32(buffer: &mut Vec<u8>, value: u32) {
    buffer.extend_from_slice(&value.to_le_bytes());
}

fn write_u64(buffer: &mut Vec<u8>, value: u64) {
    buffer.extend_from_slice(&value.to_le_bytes());
}

fn write_kv_string(buffer: &mut Vec<u8>, key: &str, value: &str) {
    write_string(buffer, key);
    write_u32(buffer, 8); // string
    write_string(buffer, value);
}

fn write_kv_u64(buffer: &mut Vec<u8>, key: &str, value: u64) {
    write_string(buffer, key);
    write_u32(buffer, 10); // uint64
    write_u64(buffer, value);
}

fn write_kv_u64_array(buffer: &mut Vec<u8>, key: &str, values: &[u64]) {
    write_string(buffer, key);
    write_u32(buffer, 9); // array
    write_u32(buffer, 10); // uint64 elements
    write_u64(buffer, values.len() as u64);
    for value in values {
        write_u64(buffer, *value);
    }
}

struct SyntheticFixture {
    file: NamedTempFile,
}

/// Build a tiny hybrid-MoE metadata fixture shaped like a future per-layer-KV
/// architecture: a 4D MXFP4 routed expert tensor with a trailing singleton
/// dimension, a heterogeneous per-layer KV-head array including zeros, explicit
/// K/V lengths and non-KV state metadata (SSM + indexer).
fn synthetic_hybrid_moe_fixture() -> SyntheticFixture {
    let mut buffer = Vec::new();
    buffer.extend_from_slice(b"GGUF");
    write_u32(&mut buffer, 3);
    write_u64(&mut buffer, 4); // tensors
    write_u64(&mut buffer, 14); // metadata keys

    write_kv_string(&mut buffer, "general.architecture", "nemochonk");
    write_kv_string(
        &mut buffer,
        "general.name",
        "synthetic hybrid moe regression",
    );
    write_kv_u64(&mut buffer, "nemochonk.block_count", 4);
    write_kv_u64(&mut buffer, "nemochonk.context_length", 1024);
    write_kv_u64(&mut buffer, "nemochonk.embedding_length", 64);
    write_kv_u64(&mut buffer, "nemochonk.attention.head_count", 4);
    write_kv_u64_array(
        &mut buffer,
        "nemochonk.attention.head_count_kv",
        &[1, 0, 1, 0],
    );
    write_kv_u64(&mut buffer, "nemochonk.attention.key_length", 16);
    write_kv_u64(&mut buffer, "nemochonk.attention.value_length", 16);
    write_kv_u64(&mut buffer, "nemochonk.expert_count", 4);
    write_kv_u64(&mut buffer, "nemochonk.expert_used_count", 2);
    write_kv_u64(&mut buffer, "nemochonk.ssm.inner_size", 32);
    write_kv_u64(&mut buffer, "nemochonk.ssm.state_size", 8);
    write_kv_u64(&mut buffer, "nemochonk.attention.indexer.top_k", 16);

    // (name, dimensions, ggml type id, data-section offset)
    let tensors: [(&str, &[u64], u32, u64); 4] = [
        ("blk.0.ffn_down_exps.weight", &[32, 8, 4, 1], 39, 0), // MXFP4
        ("blk.0.ffn_up_exps.weight", &[8, 32, 4, 1], 39, 544), // MXFP4
        ("blk.1.attn_q.weight", &[16, 16], 0, 1088),           // F32
        ("token_embd.weight", &[64, 16], 0, 2112),             // F32
    ];
    for (name, dimensions, type_id, offset) in tensors {
        write_string(&mut buffer, name);
        write_u32(&mut buffer, dimensions.len() as u32);
        for dimension in dimensions {
            write_u64(&mut buffer, *dimension);
        }
        write_u32(&mut buffer, type_id);
        write_u64(&mut buffer, offset);
    }
    let position = buffer.len() as u64;
    let aligned = position.div_ceil(32) * 32;
    buffer.extend(vec![0u8; (aligned - position) as usize]);
    // Metadata-only fixture: payload block bytes are zero placeholders; total
    // data section is 6208 bytes (2 * 544 MXFP4 + 1024 + 4096 F32).
    buffer.extend(vec![0u8; 6208]);
    let mut file = NamedTempFile::new().unwrap();
    file.write_all(&buffer).unwrap();
    file.flush().unwrap();
    SyntheticFixture { file }
}

#[test]
fn synthetic_hybrid_moe_metadata_foundations_are_generic_and_nonexecutable() {
    let fixture = synthetic_hybrid_moe_fixture();
    let model = parse_gguf_file(fixture.file.path()).unwrap();

    // 1) Format geometry and physical storage accounting.
    let mxfp4: Vec<_> = model
        .tensors
        .iter()
        .filter(|tensor| tensor.ggml_type == GgmlType::MXFP4)
        .collect();
    assert_eq!(mxfp4.len(), 2);
    assert_eq!(mxfp4[0].dimensions, vec![32, 8, 4, 1]);
    assert_eq!(mxfp4[0].byte_length, Some(544)); // 1024/32*17, not *18
    assert_eq!(model.total_tensor_bytes(), Some(6208));
    let storage = model.tensor_storage_summary();
    assert!(storage.consistent);
    assert_eq!(storage.total_known_tensor_bytes, 6208);
    assert_eq!(storage.tensors_with_unknown_byte_length, 0);
    assert_eq!(storage.overlapping_range_pairs, 0);
    assert!(!storage.exceeds_file_size);
    assert!(model
        .tensors
        .iter()
        .all(|tensor| !(tensor.ggml_type == GgmlType::MXFP4 && tensor.byte_length == Some(576))));

    // 2) Structured architecture metadata: per-layer KV, explicit K/V, non-KV.
    let architecture = inspect_architecture(&model);
    assert_eq!(architecture.architecture.as_deref(), Some("nemochonk"));
    assert_eq!(architecture.head_count_kv, None);
    assert_eq!(architecture.head_count_kv_per_layer, Some(vec![1, 0, 1, 0]));
    assert_eq!(architecture.key_length, Some(16));
    assert_eq!(architecture.value_length, Some(16));
    assert_eq!(architecture.non_kv_state.len(), 2);
    assert_eq!(architecture.non_kv_state[0].kind, "ssm");
    assert_eq!(
        architecture.non_kv_state[0].parameters.get("state_size"),
        Some(&8)
    );
    assert_eq!(architecture.non_kv_state[1].kind, "indexer");
    assert!(architecture
        .limitations
        .iter()
        .any(|note| note.contains("zero entries")));
    assert!(architecture
        .limitations
        .iter()
        .any(|note| note.contains("non-KV state")));

    // 3) Profile and capability stages stay truthful.
    let profile = model_profile(&model);
    assert!(!profile.legacy_execution_supported);
    assert!(!profile.forgecore_execution_supported);
    assert_eq!(profile.unsupported_tensor_formats, vec!["MXFP4"]);
    assert_eq!(profile.tensor_payload_bytes, Some(6208));
    let mxfp4_bucket = profile
        .quantization_mix
        .iter()
        .find(|bucket| bucket.name == "MXFP4")
        .unwrap();
    assert_eq!(mxfp4_bucket.bytes, 1088);
    assert!(profile
        .notes
        .iter()
        .any(|note| note.contains("metadata limitation")));
    let capability = capability_assessment(&model);
    assert!(capability.metadata_recognized);
    assert!(capability.architecture_registered);
    assert!(capability.generic_planning_supported);
    assert!(capability.stages.architecture_recognition);
    assert!(!capability.stages.metadata_validation);
    assert!(!capability.stages.forgecore_model_load_eligible);
    assert!(!capability.stages.forgecore_context_construction_eligible);
    assert!(!capability.stages.tokenizer_available);
    assert!(!capability.stages.legacy_inference_execution_supported);
    assert!(!capability.stages.forgecore_inference_execution_supported);
    assert!(!capability.legacy.implemented);
    assert!(!capability.legacy.validated);
    assert!(!capability.legacy.model_preflight_available);
    assert!(!capability.forgecore.implemented);
    assert!(!capability.forgecore.validated);
    assert!(!capability.forgecore.model_preflight_available);
    assert!(capability
        .limitations
        .iter()
        .any(|note| note.contains("metadata validation failed")));
    let support = model_execution_support(&model);
    assert!(!support.is_legacy_supported());
    assert!(!support.is_forgecore_supported());
    assert!(ensure_model_execution_supported(&model).is_err());

    // 4) KV metadata is not collapsed to scalar MHA; requirements and memory
    // estimates agree that KV bytes are unknown, and non-KV state is explicit.
    assert!(KvArchitecture::from_gguf(&model, &profile)
        .unwrap_err()
        .contains("zero entries"));
    let config = ModelRequirementConfig {
        context_tokens: 256,
        batch_tokens: 1,
        kv_bytes_per_element: 2,
    };
    let mut requirements = model_requirements(&model, config);
    requirements.validate().unwrap();
    assert_eq!(requirements.tensor_payload_bytes.bytes, Some(6208));
    assert_eq!(
        requirements.tensor_payload_bytes.certainty,
        RequirementCertainty::Exact
    );
    assert_eq!(requirements.kv_cache_bytes.bytes, None);
    assert_eq!(
        requirements.kv_cache_bytes.certainty,
        RequirementCertainty::Unknown
    );
    assert!(requirements
        .unknown_requirements
        .iter()
        .any(|note| note.contains("KV accounting unavailable")));
    assert!(requirements
        .unknown_requirements
        .iter()
        .any(|note| note.contains("non-KV state")));
    requirements
        .apply_kv_cache_types(KvCacheType::Q8_0, KvCacheType::Q8_0)
        .unwrap();
    assert_eq!(requirements.kv_cache_bytes.bytes, None);
    let estimate = estimate_memory(&profile, &requirements, 0, false, 1);
    assert_eq!(estimate.weights_bytes, 6208);
    assert_eq!(estimate.kv_cache_bytes, 0);
    assert!(estimate
        .unknowns
        .iter()
        .any(|note| note.contains("KV accounting unavailable")));
    assert!(estimate
        .unknowns
        .iter()
        .any(|note| note.contains("non-KV state")));
    assert!(estimate.confidence_bps < 5_000);

    // 5) Generic expert-axis handling accepts trailing singleton dimension and
    // computes corrected per-expert bytes. NemoChonk-like metadata is cataloged
    // but remains non-executable.
    let layout = expert_layout(&model);
    let layer0 = layout.layers.iter().find(|layer| layer.layer == 0).unwrap();
    assert_eq!(layer0.routed_tensor_bytes, 1088);
    assert_eq!(layer0.per_expert_bytes, Some(272)); // 2 tensors * 136
    assert!(layer0.limitations.is_empty());
    assert_eq!(layout.total_routed_expert_bytes, 1088);
    let catalog = ExpertCatalog::inspect(&model).unwrap();
    assert_eq!(catalog.expert_count, 4);
    assert_eq!(catalog.moe_layer_count, 1);
    assert_eq!(catalog.total_experts, 4);
    assert_eq!(catalog.total_routed_bytes, 1088);
    assert_eq!(catalog.expert_bytes(0), Some(272));
    let moe = analyze_moe(&model, None, 256);
    assert_eq!(moe.total_routed_bytes, 1088);
    assert_eq!(moe.per_expert_max_bytes, Some(272));
    assert!(!moe.executable);

    let expert_unit = resolve_weight_unit(
        &model,
        &WeightUnitId::Expert {
            layer: 0,
            expert: 3,
        },
    )
    .unwrap();
    assert_eq!(expert_unit.segments.len(), 2);
    assert_eq!(expert_unit.total_bytes, 272);
    assert!(expert_unit
        .segments
        .iter()
        .all(|segment| segment.bytes == 136 && segment.tensor_offset == 3 * 136));

    // 6) Generic accounting and planning remain metadata-only and fail closed.
    let accounting = expert_accounting(&model);
    assert_eq!(accounting.routed_expert_bytes, 1088);
    assert_eq!(accounting.estimated_active_expert_bytes, Some(544));
    assert_eq!(
        accounting.estimated_active_weight_bytes,
        Some(6208 - 1088 + 544)
    );
    let plan = ramforge_runtime::plan::plan_model(&model, 64 * 1024 * 1024).unwrap();
    assert!(plan.execution_memory.is_none());
    assert!(plan
        .execution_preflight_error
        .as_deref()
        .is_some_and(|error| error.contains("nemochonk")));

    // 7) Shard/model-set discovery still works for a plain single-file fixture.
    let set = discover_model_set(fixture.file.path()).unwrap();
    assert!(!set.is_sharded());
    assert_eq!(set.total_tensor_bytes(), Some(6208));
    assert_eq!(
        set.merged_model().info().architecture.as_deref(),
        Some("nemochonk")
    );
    // Ensure path type is used in the public contract without touching payload.
    let _: PathBuf = fixture.file.path().to_path_buf();
}
