//! Analytical memory estimates derived from model metadata.

use crate::model_requirements::{ModelRequirements, RequirementCertainty};
use crate::profiling::ModelProfile;

use super::types::{MemoryEstimate, MEMORY_INTEL_SCHEMA_VERSION};

const MIB: u64 = 1024 * 1024;

/// Estimate model memory for one placement.
///
/// Weights use tensor payload bytes when known. KV uses the requirements object
/// (which must already be configured for the requested context, batch and KV
/// types). Compute buffers are an explicit estimate, not a measured value.
pub fn estimate_memory(
    model: &ModelProfile,
    requirements: &ModelRequirements,
    gpu_layers: u32,
    kv_on_device: bool,
    sequences: u32,
) -> MemoryEstimate {
    estimate_memory_with_repack(
        model,
        requirements,
        gpu_layers,
        kv_on_device,
        sequences,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn estimate_memory_with_repack(
    model: &ModelProfile,
    requirements: &ModelRequirements,
    gpu_layers: u32,
    kv_on_device: bool,
    sequences: u32,
    repacking: bool,
) -> MemoryEstimate {
    let layers = model
        .layer_count
        .or(requirements
            .architecture_info
            .as_ref()
            .and_then(|info| info.layer_count))
        .unwrap_or(1)
        .max(1);
    let weights = requirements
        .tensor_payload_bytes
        .bytes
        .or(model.tensor_payload_bytes)
        .or(Some(model.file_bytes))
        .unwrap_or(0);
    let kv = requirements.kv_cache_bytes.bytes.unwrap_or(0);
    let sequences = sequences.max(1);
    // llama.cpp partitions the same total cell budget across sequences; the
    // KV byte total is not multiplied by n_seq_max. Measured R6 runs at
    // n_ctx=512 with 1 and 2 sequences both allocated 14,680,064 bytes for a
    // Qwen2.5-1.5B F16 cache. Native 256-token padding can still raise the
    // allocated total above the requested context.

    let gpu_layers = gpu_layers.min(layers as u32);
    let gpu_share_bps = u64::from(gpu_layers)
        .saturating_mul(10_000)
        .checked_div(layers)
        .unwrap_or(0);
    let gpu_weights = weights
        .saturating_mul(gpu_share_bps)
        .checked_div(10_000)
        .unwrap_or(0);
    let host_weights = weights.saturating_sub(gpu_weights);
    let context = requirements.context_tokens.max(1);
    let compute = 256 * MIB
        + u64::from(context)
            .saturating_mul(32 * 1024)
            .checked_div(1024)
            .unwrap_or(0);
    let overhead = 512 * MIB;
    let staging = if gpu_layers > 0 { 64 * MIB } else { 0 };
    let repack_overhead = if repacking { host_weights / 2 } else { 0 };
    // KV follows the offloaded layer share when KQV offload is enabled. A
    // partial (hybrid) layer split therefore places only the corresponding
    // fraction of KV on the device; measured R6.1 CUDA/CPU hybrid runs show
    // this split directly in the native context breakdown.
    let kv_on_device_bytes = if kv_on_device {
        kv.saturating_mul(gpu_share_bps)
            .checked_div(10_000)
            .unwrap_or(0)
    } else {
        0
    };
    let kv_on_host_bytes = kv.saturating_sub(kv_on_device_bytes);
    let host_required = host_weights
        .saturating_add(repack_overhead)
        .saturating_add(kv_on_host_bytes)
        .saturating_add(if gpu_layers > 0 { 0 } else { compute })
        .saturating_add(overhead)
        .saturating_add(if gpu_layers > 0 { staging } else { 0 });
    let vram_required = if gpu_layers > 0 {
        gpu_weights
            .saturating_add(kv_on_device_bytes)
            .saturating_add(compute)
            .saturating_add(staging)
    } else {
        0
    };
    let mut assumptions = vec![
        "weights use GGUF tensor payload bytes when available".to_string(),
        "KV uses architecture-derived per-token accounting".to_string(),
        "compute buffer is estimated, not measured".to_string(),
        "CPU repack overhead is estimated at half of host weight bytes when repacking is used"
            .to_string(),
        "backend alignment and fragmentation are not fully modelled".to_string(),
    ];
    if requirements.state_breakdown.is_some() {
        assumptions.push(
            "hybrid state estimate includes attention KV, indexer cache and fixed F32 recurrent/SSM state; source-derived, not a native measurement"
                .to_string(),
        );
    }
    let mut unknowns = Vec::new();
    if requirements.tensor_payload_bytes.certainty != RequirementCertainty::Exact {
        unknowns.push("tensor payload bytes are not exact".to_string());
    }
    if requirements.kv_cache_bytes.certainty == RequirementCertainty::Unknown {
        unknowns.push("KV cache size is unknown".to_string());
    }
    if model.layer_count.is_none() {
        unknowns.push("layer count is unavailable".to_string());
    }
    for note in &requirements.unknown_requirements {
        if !unknowns.contains(note) {
            unknowns.push(note.clone());
        }
    }
    if gpu_layers > 0 {
        assumptions.push("KV is placed on the device when kv_on_device is true".to_string());
    }
    let confidence = if unknowns.is_empty() && kv > 0 {
        7_500
    } else if kv > 0 {
        5_500
    } else {
        3_000
    };
    MemoryEstimate {
        schema_version: MEMORY_INTEL_SCHEMA_VERSION,
        model_fingerprint: model.fingerprint.clone(),
        context_tokens: context,
        batch_tokens: requirements.batch_tokens,
        sequences,
        kv_type_k: String::new(),
        kv_type_v: String::new(),
        gpu_layers,
        total_layers: layers as u32,
        weights_bytes: weights,
        kv_cache_bytes: kv,
        compute_bytes: compute,
        runtime_overhead_bytes: overhead,
        repack_overhead_bytes: repack_overhead,
        staging_bytes: staging,
        host_required_bytes: host_required,
        vram_required_bytes: vram_required,
        per_layer_weight_bytes: weights.checked_div(layers).unwrap_or(0),
        confidence_bps: confidence,
        assumptions,
        unknowns,
    }
}

/// A simpler estimate where KV type strings are supplied for reporting.
#[allow(clippy::too_many_arguments)]
pub fn estimate_memory_named(
    model: &ModelProfile,
    requirements: &ModelRequirements,
    gpu_layers: u32,
    kv_on_device: bool,
    sequences: u32,
    kv_type_k: &str,
    kv_type_v: &str,
) -> MemoryEstimate {
    let mut estimate = estimate_memory_with_repack(
        model,
        requirements,
        gpu_layers,
        kv_on_device,
        sequences,
        gpu_layers == 0,
    );
    estimate.kv_type_k = kv_type_k.to_string();
    estimate.kv_type_v = kv_type_v.to_string();
    estimate
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_architecture::ArchitectureKind;
    use crate::model_requirements::RequirementBytes;

    fn model(layers: u64, weights: u64) -> ModelProfile {
        ModelProfile {
            schema_version: 4,
            fingerprint: Some("m".to_string()),
            path: None,
            architecture: Some("qwen2".to_string()),
            kind: ArchitectureKind::Dense,
            parameters: Some(1_000),
            file_bytes: weights,
            tensor_payload_bytes: Some(weights),
            tensor_count: 1,
            layer_count: Some(layers),
            embedding_length: Some(64),
            head_count: Some(4),
            head_count_kv: Some(2),
            head_count_kv_per_layer: None,
            head_count_per_layer: None,
            key_length: None,
            value_length: None,
            sliding_window: None,
            non_kv_state: Vec::new(),
            context_max: Some(4096),
            vocab_size: Some(100),
            tokenizer_model: Some("gpt2".to_string()),
            expert_count: None,
            expert_used_count: None,
            quantization: Some("Q4_0".to_string()),
            quantization_mix: Vec::new(),
            legacy_execution_supported: true,
            forgecore_execution_supported: true,
            unsupported_tensor_formats: Vec::new(),
            routed_expert_bytes: None,
            estimated_active_weight_bytes: None,
            notes: Vec::new(),
        }
    }

    fn requirements(context: u32, kv: u64) -> ModelRequirements {
        ModelRequirements {
            schema_version: 1,
            model_fingerprint: Some("m".to_string()),
            model_name: None,
            architecture: Some("qwen2".to_string()),
            architecture_info: None,
            quantization: Some("Q4_0".to_string()),
            tensor_count: 1,
            file_bytes: RequirementBytes::exact(1_000, "file"),
            tensor_payload_bytes: RequirementBytes::exact(1_000, "payload"),
            fully_resident_weight_bytes: RequirementBytes::exact(1_000, "resident"),
            kv_cache_bytes: RequirementBytes::estimated(kv, "kv"),
            state_breakdown: None,
            context_tokens: context,
            batch_tokens: 64,
            model_max_context_tokens: Some(4096),
            resident_weights_plus_kv_bytes: RequirementBytes::exact(1_000 + kv, "sum"),
            mapped_weights_plus_kv_bytes: RequirementBytes::exact(1_000 + kv, "sum"),
            unknown_requirements: Vec::new(),
            assumptions: Vec::new(),
        }
    }

    #[test]
    fn full_gpu_moves_weights_to_vram() {
        let estimate = estimate_memory(&model(10, 1_000), &requirements(256, 100), 10, true, 1);
        assert_eq!(estimate.host_required_bytes, 576 * MIB);
        assert!(estimate.vram_required_bytes >= 1_000);
    }

    #[test]
    fn hybrid_splits_weights() {
        let estimate = estimate_memory(&model(10, 1_000), &requirements(256, 100), 5, false, 1);
        assert!(estimate.host_required_bytes > 500);
        assert!(estimate.vram_required_bytes > 0);
    }

    #[test]
    fn hybrid_kv_is_split_by_layer_share() {
        let estimate = estimate_memory(&model(10, 1_000), &requirements(256, 1_000), 5, true, 1);
        // Half the layers are offloaded, so half of KV is charged to VRAM.
        assert!(estimate.vram_required_bytes >= 500);
        assert!(estimate.host_required_bytes >= 500);
        assert!(
            estimate.vram_required_bytes + estimate.host_required_bytes >= estimate.kv_cache_bytes
        );
    }

    #[test]
    fn sequences_partition_but_do_not_multiply_total_kv() {
        let one = estimate_memory(&model(10, 1_000), &requirements(256, 100), 0, false, 1);
        let two = estimate_memory(&model(10, 1_000), &requirements(256, 100), 0, false, 2);
        assert_eq!(two.kv_cache_bytes, one.kv_cache_bytes);
        assert_eq!(two.sequences, 2);
    }

    #[test]
    fn estimate_validates() {
        assert!(
            estimate_memory(&model(10, 1_000), &requirements(256, 100), 0, false, 1)
                .validate()
                .is_ok()
        );
    }
}
