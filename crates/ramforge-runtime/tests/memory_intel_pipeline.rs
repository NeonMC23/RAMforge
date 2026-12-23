//! Integration tests for memory snapshots, plans and persistence.

use ramforge_runtime::memory_intel::{
    analyze_moe, build_snapshot, classify_pressure, estimate_memory, plan_memory, BufferUsage,
    Capability, MemoryConstraints, MemoryObjective, MemoryPressureState, MemoryRegistry,
    PlacementCandidate, ResidencyOperation, RuntimeMemoryObservation, TensorStorageRecord,
};
use ramforge_runtime::model_architecture::ArchitectureKind;
use ramforge_runtime::model_requirements::{ModelRequirements, RequirementBytes};
use ramforge_runtime::profiling::{
    HardwareProfile, ModelProfile, PerformanceIdentity, PerformanceProfileStore, WorkloadProfile,
    PROFILING_SCHEMA_VERSION,
};

fn hardware() -> HardwareProfile {
    use ramforge_runtime::adaptive::environment::ExecutionEnvironment;
    HardwareProfile {
        schema_version: 4,
        fingerprint: "hw".to_string(),
        cpu_model: Some("cpu".to_string()),
        physical_cores: Some(4),
        logical_cpus: Some(8),
        total_ram_bytes: Some(16 * 1024 * 1024 * 1024),
        available_ram_bytes: Some(8 * 1024 * 1024 * 1024),
        os: "linux".to_string(),
        kernel: Some("6.0".to_string()),
        gpus: Vec::new(),
        backends: vec!["cpu".to_string()],
        storage_kind: Some("nvme".to_string()),
        storage_read_bytes_per_second: None,
        cgroup_limit_bytes: None,
        execution_environment: ExecutionEnvironment {
            schema_version: 1,
            os: "linux".to_string(),
            kernel: Some("6.0".to_string()),
            ramforge_version: "test".to_string(),
            native_contract_version: 1,
            native_revision: None,
            backend_build: "cpu".to_string(),
            gpu_driver_version: None,
            cpu_feature_fingerprint: None,
            fingerprint: "env".to_string(),
        },
        notes: Vec::new(),
    }
}

fn model() -> ModelProfile {
    ModelProfile {
        schema_version: 4,
        fingerprint: Some("m".to_string()),
        path: None,
        architecture: Some("qwen2".to_string()),
        kind: ArchitectureKind::Dense,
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

fn observation() -> RuntimeMemoryObservation {
    RuntimeMemoryObservation {
        model_breakdown: vec![BufferUsage {
            buffer_type: "CPU".to_string(),
            device_name: "CPU".to_string(),
            model_bytes: 1_000,
            context_bytes: 0,
            compute_bytes: 0,
        }],
        context_breakdown: vec![BufferUsage {
            buffer_type: "CPU".to_string(),
            device_name: "CPU".to_string(),
            model_bytes: 0,
            context_bytes: 100,
            compute_bytes: 50,
        }],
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
        process_rss_bytes: Some(1_500),
        process_pss_bytes: Some(1_400),
        sampled_at_unix_ms: Some(1_000),
    }
}

fn estimate() -> ramforge_runtime::memory_intel::MemoryEstimate {
    let requirements = ModelRequirements {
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
        kv_cache_bytes: RequirementBytes::estimated(100, "kv"),
        state_breakdown: None,
        context_tokens: 256,
        batch_tokens: 64,
        model_max_context_tokens: Some(4096),
        resident_weights_plus_kv_bytes: RequirementBytes::exact(1_100, "sum"),
        mapped_weights_plus_kv_bytes: RequirementBytes::exact(1_100, "sum"),
        unknown_requirements: Vec::new(),
        assumptions: Vec::new(),
    };
    estimate_memory(&model(), &requirements, 0, false, 1)
}

#[test]
fn snapshot_and_plan_persist_and_load() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("profiles.json");
    let snapshot = build_snapshot(&observation(), &identity(), &model(), &hardware());
    assert!(snapshot.validate().is_ok());
    assert_eq!(
        snapshot.total_for(
            ramforge_runtime::memory_intel::ComponentKind::KvCache,
            ramforge_runtime::memory_intel::MemoryTier::HostRam
        ),
        100
    );
    let candidate = PlacementCandidate {
        id: "cpu".to_string(),
        gpu_layers: 0,
        context_tokens: 256,
        kv_type_k: "f16".to_string(),
        kv_type_v: "f16".to_string(),
        estimate: estimate(),
        feasible: true,
        rejection_reasons: Vec::new(),
        predicted: None,
        residency: ramforge_runtime::memory_intel::ResidencyState::HostResident,
        explanation: Vec::new(),
    };
    let plan = plan_memory(
        Some("m".to_string()),
        "hw",
        vec![candidate],
        &MemoryConstraints::default(),
    );
    let mut store = PerformanceProfileStore::default();
    store.register_model(&model());
    store.register_hardware(&hardware());
    store.memory.record_snapshot(snapshot.clone()).unwrap();
    store.memory.record_plan(plan.clone()).unwrap();
    store.save(&path).unwrap();
    let loaded = PerformanceProfileStore::load(&path).unwrap();
    assert_eq!(loaded.memory.snapshots.len(), 1);
    assert_eq!(loaded.memory.plans.len(), 1);
    assert_eq!(loaded.memory.snapshots[0].snapshot_id, snapshot.snapshot_id);
}

#[test]
fn legacy_store_without_memory_domain_loads() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("legacy.json");
    std::fs::write(
        &path,
        r#"{"schema_version":4,"records":[],"hardware_profiles":[],"model_profiles":[],"calibration_runs":[],"validation":{"schema_version":1,"scenarios":[],"suites":[],"quality_runs":[]}}"#,
    )
    .unwrap();
    let store = PerformanceProfileStore::load(&path).unwrap();
    assert_eq!(store.memory, MemoryRegistry::default());
    assert_eq!(
        store.execution,
        ramforge_runtime::execution_intel::ExecutionRegistry::default()
    );
}

#[test]
fn pressure_classification_is_explicit() {
    let pressure = classify_pressure(
        Some(16 * 1024 * 1024 * 1024),
        Some(15 * 1024 * 1024 * 1024),
        None,
        None,
        None,
    );
    assert_eq!(pressure.state, MemoryPressureState::Normal);
    assert!(pressure.device_used_bps.is_none());
}

#[test]
fn capability_matrix_marks_dynamic_movement_unsupported() {
    let capabilities = ramforge_runtime::memory_intel::residency_capabilities();
    for operation in [
        ResidencyOperation::DynamicWeightMove,
        ResidencyOperation::DynamicKvMove,
        ResidencyOperation::ExpertGranularMove,
    ] {
        let capability = capabilities
            .iter()
            .find(|capability| capability.operation == operation)
            .unwrap();
        assert_eq!(capability.capability, Capability::Unsupported);
    }
}

#[test]
fn objective_selection_respects_memory() {
    let candidate = PlacementCandidate {
        id: "cpu".to_string(),
        gpu_layers: 0,
        context_tokens: 256,
        kv_type_k: "f16".to_string(),
        kv_type_v: "f16".to_string(),
        estimate: estimate(),
        feasible: true,
        rejection_reasons: Vec::new(),
        predicted: None,
        residency: ramforge_runtime::memory_intel::ResidencyState::HostResident,
        explanation: Vec::new(),
    };
    let plan = plan_memory(
        Some("m".to_string()),
        "hw",
        vec![candidate],
        &MemoryConstraints {
            objective: MemoryObjective::MinMemory,
            ..MemoryConstraints::default()
        },
    );
    assert_eq!(plan.selected.as_deref(), Some("cpu"));
}

#[test]
fn moe_analysis_is_advisory() {
    use ramforge_core::{GgmlType, MetadataValue, TensorDescriptor};
    use std::collections::BTreeMap;
    let mut metadata = BTreeMap::new();
    metadata.insert(
        "general.architecture".to_string(),
        MetadataValue::String("deepseek2".to_string()),
    );
    metadata.insert(
        "deepseek2.expert_count".to_string(),
        MetadataValue::UInt32(8),
    );
    metadata.insert(
        "deepseek2.expert_used_count".to_string(),
        MetadataValue::UInt32(2),
    );
    let model = ramforge_core::GgufModel {
        path: std::path::PathBuf::from("/tmp/moe.gguf"),
        file_size: 1_000,
        version: 3,
        metadata,
        tensors: vec![TensorDescriptor {
            name: "blk.0.ffn_gate_exps.weight".to_string(),
            dimensions: vec![8, 8],
            ggml_type: GgmlType::F32,
            offset: 0,
            file_offset: 0,
            byte_length: Some(1_600),
            num_elements: 64,
        }],
        alignment: 32,
        data_start_offset: 0,
    };
    let analysis = analyze_moe(&model, None, 8);
    assert!(!analysis.executable);
    assert!(analysis.blocker.contains("tensor indices"));
}

#[test]
fn memory_calibration_history_is_separate_and_bounded() {
    use ramforge_runtime::memory_intel::MemoryCalibrationRun;
    let mut store = PerformanceProfileStore::default();
    let run = MemoryCalibrationRun {
        schema_version: ramforge_runtime::memory_intel::MEMORY_REGISTRY_SCHEMA_VERSION,
        run_id: "mcal-test".to_string(),
        model_fingerprint: Some("m".to_string()),
        hardware_fingerprint: "hw".to_string(),
        mode: "quick".to_string(),
        contexts: vec![256],
        snapshot_ids: vec!["msnap-test".to_string()],
        status: "completed".to_string(),
        reason: "test".to_string(),
        started_at_unix_ms: Some(1),
        finished_at_unix_ms: Some(2),
        notes: Vec::new(),
    };
    store.memory.record_calibration(run).unwrap();
    assert_eq!(store.memory.calibrations.len(), 1);
    assert!(store.records.is_empty());
    assert_eq!(store.memory.snapshots.len(), 0);
}
