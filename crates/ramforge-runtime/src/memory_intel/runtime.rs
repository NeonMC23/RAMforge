//! Runtime memory observation and snapshot construction.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::profiling::{HardwareProfile, ModelProfile, PerformanceIdentity};

use super::types::{
    ComponentKind, MeasurementBasis, MemoryComponent, MemorySnapshot, MemoryTier, TierCapacity,
    MEMORY_INTEL_SCHEMA_VERSION,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferUsage {
    pub buffer_type: String,
    pub device_name: String,
    pub model_bytes: u64,
    pub context_bytes: u64,
    pub compute_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorStorageRecord {
    pub name: String,
    pub layer: Option<u32>,
    pub buffer_type: String,
    pub device_name: String,
    pub type_name: String,
    pub is_host: bool,
    pub file_backed: bool,
    pub tensor_bytes: u64,
    pub buffer_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeMemoryObservation {
    pub model_breakdown: Vec<BufferUsage>,
    pub context_breakdown: Vec<BufferUsage>,
    pub tensors: Vec<TensorStorageRecord>,
    pub mapping_mapped_bytes: Option<u64>,
    pub mapping_resident_bytes: Option<u64>,
    pub mapping_pss_bytes: Option<u64>,
    pub process_rss_bytes: Option<u64>,
    pub process_pss_bytes: Option<u64>,
    pub sampled_at_unix_ms: Option<u64>,
}

fn tier_for(device_name: &str, is_host: bool) -> MemoryTier {
    if is_host
        || device_name.is_empty()
        || device_name.eq_ignore_ascii_case("cpu")
        || device_name.to_ascii_lowercase().contains("host")
    {
        MemoryTier::HostRam
    } else {
        MemoryTier::DeviceVram
    }
}

fn buffer_is_host(buffer: &BufferUsage) -> bool {
    buffer.buffer_type.to_ascii_lowercase().contains("host")
        || buffer.buffer_type.eq_ignore_ascii_case("cpu")
        || buffer.device_name.is_empty()
        || buffer.device_name.eq_ignore_ascii_case("cpu")
}

/// Build a snapshot from a real loaded model/context observation.
pub fn build_snapshot(
    observation: &RuntimeMemoryObservation,
    identity: &PerformanceIdentity,
    model: &ModelProfile,
    hardware: &HardwareProfile,
) -> MemorySnapshot {
    let mut components = Vec::new();
    let mut weights_by_tier: BTreeMap<MemoryTier, u64> = BTreeMap::new();
    let mut weights_by_device: BTreeMap<(MemoryTier, String), u64> = BTreeMap::new();
    for tensor in &observation.tensors {
        let tier = tier_for(&tensor.device_name, tensor.is_host);
        *weights_by_tier.entry(tier).or_default() += tensor.tensor_bytes;
        *weights_by_device
            .entry((tier, tensor.device_name.clone()))
            .or_default() += tensor.tensor_bytes;
    }
    for ((tier, device), bytes) in &weights_by_device {
        components.push(MemoryComponent {
            kind: ComponentKind::Weights,
            tier: *tier,
            device_id: Some(device.clone()),
            bytes: *bytes,
            basis: MeasurementBasis::Measured,
            source: "native tensor storage ownership".to_string(),
            confidence_bps: 9_000,
            overlapping: false,
            detail: Some("sum of tensor storage bytes in this buffer/device".to_string()),
        });
    }
    if observation.tensors.is_empty() {
        components.push(MemoryComponent {
            kind: ComponentKind::Weights,
            tier: MemoryTier::Unknown,
            device_id: None,
            bytes: model
                .tensor_payload_bytes
                .or(Some(model.file_bytes))
                .unwrap_or(0),
            basis: MeasurementBasis::Estimated,
            source: "model metadata fallback; tensor storage unavailable".to_string(),
            confidence_bps: 5_000,
            overlapping: false,
            detail: Some("native tensor storage was not observed".to_string()),
        });
    }

    for buffer in &observation.model_breakdown {
        if buffer.model_bytes > 0 {
            components.push(MemoryComponent {
                kind: ComponentKind::BackendWorkspace,
                tier: tier_for(&buffer.device_name, buffer_is_host(buffer)),
                device_id: Some(buffer.device_name.clone()),
                bytes: buffer.model_bytes,
                basis: MeasurementBasis::Allocated,
                source: format!("native model breakdown ({})", buffer.buffer_type),
                confidence_bps: 8_500,
                overlapping: true,
                detail: Some(
                    "model buffer total overlaps tensor storage; do not add both".to_string(),
                ),
            });
        }
    }
    for buffer in &observation.context_breakdown {
        if buffer.context_bytes > 0 {
            components.push(MemoryComponent {
                kind: ComponentKind::KvCache,
                tier: tier_for(&buffer.device_name, buffer_is_host(buffer)),
                device_id: Some(buffer.device_name.clone()),
                bytes: buffer.context_bytes,
                basis: MeasurementBasis::Allocated,
                source: format!("native context breakdown ({})", buffer.buffer_type),
                confidence_bps: 8_500,
                overlapping: false,
                detail: Some("context allocation; KV and context-owned buffers".to_string()),
            });
        }
        if buffer.compute_bytes > 0 {
            components.push(MemoryComponent {
                kind: ComponentKind::ComputeBuffers,
                tier: tier_for(&buffer.device_name, buffer_is_host(buffer)),
                device_id: Some(buffer.device_name.clone()),
                bytes: buffer.compute_bytes,
                basis: MeasurementBasis::Allocated,
                source: format!("native context breakdown ({})", buffer.buffer_type),
                confidence_bps: 8_500,
                overlapping: false,
                detail: Some("compute graph workspace".to_string()),
            });
        }
    }
    if let Some(bytes) = observation.mapping_resident_bytes {
        components.push(MemoryComponent {
            kind: ComponentKind::MappedFile,
            tier: MemoryTier::MappedFile,
            device_id: None,
            bytes,
            basis: MeasurementBasis::Mapped,
            source: "smaps resident mapping".to_string(),
            confidence_bps: 8_000,
            overlapping: true,
            detail: Some("resident file-backed pages overlap process RSS".to_string()),
        });
    }
    if let Some(bytes) = observation
        .process_pss_bytes
        .or(observation.process_rss_bytes)
    {
        components.push(MemoryComponent {
            kind: ComponentKind::ProcessTotal,
            tier: MemoryTier::HostRam,
            device_id: None,
            bytes,
            basis: MeasurementBasis::Measured,
            source: if observation.process_pss_bytes.is_some() {
                "smaps_rollup Pss".to_string()
            } else {
                "process RSS".to_string()
            },
            confidence_bps: 8_500,
            overlapping: true,
            detail: Some("process total overlaps component measurements".to_string()),
        });
    }
    if let Some(expert_bytes) = model.routed_expert_bytes {
        components.push(MemoryComponent {
            kind: ComponentKind::MoeExperts,
            tier: MemoryTier::HostRam,
            device_id: None,
            bytes: expert_bytes,
            basis: MeasurementBasis::Estimated,
            source: "GGUF routed-expert metadata arithmetic".to_string(),
            confidence_bps: 4_500,
            overlapping: true,
            detail: Some("experts are part of weights; not an independent allocation".to_string()),
        });
    }

    let accounted = components
        .iter()
        .filter(|component| !component.overlapping)
        .fold(0u64, |total, component| {
            total.saturating_add(component.bytes)
        });
    let unaccounted = observation
        .process_pss_bytes
        .or(observation.process_rss_bytes)
        .map(|total| total.saturating_sub(accounted));
    if let Some(bytes) = unaccounted {
        components.push(MemoryComponent {
            kind: ComponentKind::Unaccounted,
            tier: MemoryTier::HostRam,
            device_id: None,
            bytes,
            basis: MeasurementBasis::Inferred,
            source: "process total minus non-overlapping components".to_string(),
            confidence_bps: 3_000,
            overlapping: false,
            detail: Some(
                "includes metadata, allocator overhead, page cache copies and observation gaps"
                    .to_string(),
            ),
        });
    }

    let mut capacities = vec![TierCapacity {
        tier: MemoryTier::HostRam,
        device_id: None,
        total_bytes: hardware.total_ram_bytes,
        available_bytes: hardware.available_ram_bytes,
        source: "hardware profile".to_string(),
    }];
    for gpu in &hardware.gpus {
        capacities.push(TierCapacity {
            tier: MemoryTier::DeviceVram,
            device_id: Some(gpu.id.clone()),
            total_bytes: gpu.total_bytes,
            available_bytes: gpu.free_bytes,
            source: "native device snapshot".to_string(),
        });
    }

    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in format!(
        "{}|{}|{}|{}",
        identity.key(),
        observation.sampled_at_unix_ms.unwrap_or(0),
        accounted,
        unaccounted.unwrap_or(0)
    )
    .as_bytes()
    {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }

    MemorySnapshot {
        schema_version: MEMORY_INTEL_SCHEMA_VERSION,
        snapshot_id: format!("msnap-{hash:016x}"),
        model_fingerprint: identity.model_fingerprint.clone(),
        hardware_fingerprint: identity.hardware_fingerprint.clone(),
        runtime_key: identity.key(),
        backend: identity.backend.clone(),
        device_ids: if identity.multi_device_ids.is_empty() {
            vec![identity.device_id.clone()]
        } else {
            identity.multi_device_ids.clone()
        },
        context_tokens: identity.workload.context_tokens,
        gpu_layers: identity.workload.gpu_layers,
        phase: String::new(),
        captured_at_unix_ms: observation.sampled_at_unix_ms,
        capacities,
        components,
        process_rss_bytes: observation.process_rss_bytes,
        process_pss_bytes: observation.process_pss_bytes,
        unaccounted_bytes: unaccounted,
        notes: vec![
            "native model/context breakdown is not a process-wide measurement".to_string(),
            "overlapping components are marked and excluded from accounted totals".to_string(),
        ],
        limitations: vec![
            "allocator metadata, fragmentation and page-cache duplication are not fully observable"
                .to_string(),
            "device free memory is point-in-time".to_string(),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profiling::{WorkloadProfile, PROFILING_SCHEMA_VERSION};

    fn identity() -> PerformanceIdentity {
        PerformanceIdentity {
            model_fingerprint: Some("m".to_string()),
            architecture: Some("qwen2".to_string()),
            quantization: Some("Q4_0".to_string()),
            hardware_fingerprint: "hw".to_string(),
            backend: "cpu".to_string(),
            device_id: "cpu".to_string(),
            workload: WorkloadProfile {
                context_tokens: 256,
                batch_tokens: 64,
                ubatch_tokens: 64,
                sequence_max: 1,
                threads: 4,
                gpu_layers: 0,
                kv_type_k: "f16".to_string(),
                kv_type_v: "f16".to_string(),
                load_mode: "mmap".to_string(),
                no_repack: false,
                backend: "cpu".to_string(),
                device_id: "cpu".to_string(),
                residency: "off".to_string(),
                draft_model_fingerprint: None,
                draft_tokens: None,
                max_tokens: Some(16),
                ram_budget_bytes: None,
            },
            context_key: String::new(),
            multi_device_ids: Vec::new(),
            runtime_schema: PROFILING_SCHEMA_VERSION,
        }
    }

    fn model() -> ModelProfile {
        crate::profiling::ModelProfile {
            schema_version: 4,
            fingerprint: Some("m".to_string()),
            path: None,
            architecture: Some("qwen2".to_string()),
            kind: crate::model_architecture::ArchitectureKind::Dense,
            parameters: Some(1_000),
            file_bytes: 1_000,
            tensor_payload_bytes: Some(1_000),
            tensor_count: 1,
            layer_count: Some(10),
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

    #[test]
    fn overlapping_process_total_is_excluded_from_accounted() {
        let observation = RuntimeMemoryObservation {
            model_breakdown: Vec::new(),
            context_breakdown: Vec::new(),
            tensors: vec![TensorStorageRecord {
                name: "blk.0".to_string(),
                layer: Some(0),
                buffer_type: "CPU".to_string(),
                device_name: "CPU".to_string(),
                type_name: "q4_0".to_string(),
                is_host: true,
                file_backed: true,
                tensor_bytes: 1_000,
                buffer_bytes: 1_000,
            }],
            mapping_mapped_bytes: Some(2_000),
            mapping_resident_bytes: Some(1_000),
            mapping_pss_bytes: Some(1_000),
            process_rss_bytes: Some(2_000),
            process_pss_bytes: Some(1_500),
            sampled_at_unix_ms: Some(1),
        };
        let hardware = crate::profiling::HardwareProfile {
            schema_version: 4,
            fingerprint: "hw".to_string(),
            cpu_model: Some("cpu".to_string()),
            physical_cores: Some(4),
            logical_cpus: Some(8),
            total_ram_bytes: Some(1024),
            available_ram_bytes: Some(512),
            os: "linux".to_string(),
            kernel: None,
            gpus: Vec::new(),
            backends: vec!["cpu".to_string()],
            storage_kind: None,
            storage_read_bytes_per_second: None,
            cgroup_limit_bytes: None,
            execution_environment: crate::adaptive::environment::ExecutionEnvironment {
                schema_version: 1,
                os: "linux".to_string(),
                kernel: None,
                ramforge_version: "test".to_string(),
                native_contract_version: 1,
                native_revision: None,
                backend_build: "cpu".to_string(),
                gpu_driver_version: None,
                cpu_feature_fingerprint: None,
                fingerprint: "env".to_string(),
            },
            notes: Vec::new(),
        };
        let snapshot = build_snapshot(&observation, &identity(), &model(), &hardware);
        assert_eq!(
            snapshot.total_for(ComponentKind::Weights, MemoryTier::HostRam),
            1_000
        );
        assert!(snapshot.accounted_bytes() >= 1_000);
        assert!(snapshot.unaccounted_bytes.unwrap() < 1_500);
    }
}
