//! End-to-end onboarding lifecycle tests with a deterministic mock executor.
//!
//! The model is a synthetic GGUF descriptor, not a runnable checkpoint. These
//! tests exercise selection, persistence, reuse and failure semantics; they do
//! not claim inference measurements.

use std::collections::BTreeMap;

use ramforge_core::{GgmlType, GgufModel, MetadataValue, TensorDescriptor};
use ramforge_runtime::onboarding::{
    inspect_model, onboard, validate_hardware, CalibrationExecution, CalibrationExecutor,
    CalibrationFailure, CalibrationLevel, OnboardingBudget, OnboardingRequest,
};
use ramforge_runtime::profiling::{
    MeasurementConditions, MeasurementProvenance, PerformanceIdentity, PerformanceProfileStore,
    PerformanceRecord, WorkloadProfile, PROFILING_SCHEMA_VERSION,
};

struct MockExecutor {
    calls: u32,
    fail: bool,
    tps: f64,
}

impl CalibrationExecutor for MockExecutor {
    fn execute(
        &mut self,
        _workload: &ramforge_runtime::onboarding::CalibrationWorkload,
        target: &PerformanceIdentity,
    ) -> Result<CalibrationExecution, CalibrationFailure> {
        self.calls += 1;
        if self.fail {
            return Err(CalibrationFailure {
                status: ramforge_runtime::onboarding::CalibrationStatus::Failed,
                message: "synthetic executor failure".to_string(),
            });
        }
        Ok(CalibrationExecution {
            record: synthetic_record(target.clone(), self.tps),
            quality: None,
            duration_ms: 1,
            notes: vec!["synthetic executor".to_string()],
        })
    }
}

fn synthetic_record(identity: PerformanceIdentity, tps: f64) -> PerformanceRecord {
    PerformanceRecord {
        identity,
        captured_at_unix_ms: ramforge_runtime::profiling::now_unix_ms(),
        generation_tokens_per_second: tps,
        decode_tokens_per_second: Some(tps),
        prompt_tokens_per_second: Some(100.0),
        time_to_first_token_ns: Some(1_000_000),
        total_generation_ns: 1_000_000_000,
        emitted_tokens: 8,
        target_forwards: None,
        accepted_tokens: None,
        draft_tokens_generated: None,
        acceptance_rate_bps: None,
        storage_read_bytes: Some(1_024),
        pss_bytes: Some(2_000_000_000),
        target_forward_ns: None,
        draft_forward_ns: None,
        cpu_busy_bps: Some(5_000),
        staged_vram_bytes: None,
        condition: "synthetic".to_string(),
        limitations: vec!["synthetic fixture".to_string()],
        provenance: MeasurementProvenance::Measured,
        conditions: MeasurementConditions {
            warmup_runs: 1,
            measured_runs: 3,
            generated_tokens: 8,
            peak_ram_bytes: Some(2_000_000_000),
            measurement_method: "synthetic".to_string(),
            aggregation: "median".to_string(),
            raw_generation_tokens_per_second: vec![tps, tps, tps],
            ..MeasurementConditions::default()
        },
        quality: None,
    }
}

fn model(architecture: &str, name: &str, directory: &std::path::Path) -> GgufModel {
    let path = directory.join(format!("{name}.gguf"));
    let mut bytes = vec![0u8; 4096];
    bytes[0] = name.len() as u8;
    bytes[1] = name.bytes().next().unwrap_or(0);
    std::fs::write(&path, bytes).unwrap();
    let mut metadata = BTreeMap::new();
    metadata.insert(
        "general.architecture".to_string(),
        MetadataValue::String(architecture.to_string()),
    );
    metadata.insert(
        "general.name".to_string(),
        MetadataValue::String(name.to_string()),
    );
    metadata.insert("qwen2.block_count".to_string(), MetadataValue::UInt32(2));
    metadata.insert(
        "qwen2.embedding_length".to_string(),
        MetadataValue::UInt32(64),
    );
    metadata.insert(
        "qwen2.attention.head_count".to_string(),
        MetadataValue::UInt32(4),
    );
    metadata.insert(
        "qwen2.attention.head_count_kv".to_string(),
        MetadataValue::UInt32(2),
    );
    metadata.insert(
        "qwen2.context_length".to_string(),
        MetadataValue::UInt32(256),
    );
    metadata.insert(
        "tokenizer.ggml.model".to_string(),
        MetadataValue::String("gpt2".to_string()),
    );
    GgufModel {
        path,
        file_size: 4096,
        version: 3,
        metadata,
        tensors: vec![TensorDescriptor {
            name: "blk.0.attn_q.weight".to_string(),
            dimensions: vec![64, 64],
            ggml_type: GgmlType::F32,
            offset: 0,
            file_offset: 0,
            byte_length: Some(16_384),
            num_elements: 4_096,
        }],
        alignment: 32,
        data_start_offset: 0,
    }
}

fn workload() -> WorkloadProfile {
    WorkloadProfile {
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
    }
}

fn target(fingerprint: &str) -> PerformanceIdentity {
    PerformanceIdentity {
        model_fingerprint: Some(fingerprint.to_string()),
        architecture: Some("qwen2".to_string()),
        quantization: Some("Q4_0".to_string()),
        hardware_fingerprint: "hw".to_string(),
        backend: "cpu".to_string(),
        device_id: "cpu".to_string(),
        workload: workload(),
        context_key: String::new(),
        multi_device_ids: Vec::new(),
        runtime_schema: PROFILING_SCHEMA_VERSION,
    }
}

fn hardware() -> ramforge_runtime::onboarding::HardwareState {
    use ramforge_runtime::adaptive::environment::ExecutionEnvironment;
    use ramforge_runtime::profiling::HardwareProfile;
    validate_hardware(
        &HardwareProfile {
            schema_version: 4,
            fingerprint: "hw".to_string(),
            cpu_model: Some("synthetic-cpu".to_string()),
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
        },
        Some(1_000),
        Some(1_000),
    )
}

fn request(
    model: ramforge_runtime::onboarding::ModelIntelligence,
    target: PerformanceIdentity,
) -> OnboardingRequest {
    OnboardingRequest {
        model,
        hardware: hardware(),
        target,
        budget: OnboardingBudget {
            mode: ramforge_runtime::validation::ValidationMode::CalibrationOnly,
            max_level: CalibrationLevel::Microbenchmark,
            ..OnboardingBudget::default()
        },
    }
}

#[test]
fn first_encounter_calibrates_and_persists() {
    let directory = tempfile::tempdir().unwrap();
    let model = inspect_model(&model("qwen2", "first", directory.path()));
    let fingerprint = model.fingerprint().unwrap().to_string();
    let mut store = PerformanceProfileStore::default();
    let mut executor = MockExecutor {
        calls: 0,
        fail: false,
        tps: 12.0,
    };
    let report = onboard(
        request(model, target(&fingerprint)),
        &mut store,
        Some(&mut executor),
    )
    .unwrap();
    report.validate().unwrap();
    assert_eq!(executor.calls, 1);
    assert_eq!(report.status, "calibrated");
    assert!(report.calibration_completed());
    assert_eq!(store.records.len(), 1);
    assert_eq!(store.calibration_runs.len(), 1);
    assert_eq!(store.calibration_runs[0].status, "completed");
    assert!(store
        .model_profiles
        .iter()
        .any(|model| model.fingerprint.as_deref() == Some(&fingerprint)));
}

#[test]
fn repeated_encounter_reuses_exact_evidence_without_execution() {
    let directory = tempfile::tempdir().unwrap();
    let first_model = inspect_model(&model("qwen2", "reuse", directory.path()));
    let fingerprint = first_model.fingerprint().unwrap().to_string();
    let mut store = PerformanceProfileStore::default();
    let mut executor = MockExecutor {
        calls: 0,
        fail: false,
        tps: 12.0,
    };
    let _ = onboard(
        request(first_model, target(&fingerprint)),
        &mut store,
        Some(&mut executor),
    )
    .unwrap();
    let second_model = inspect_model(&model("qwen2", "reuse", directory.path()));
    let mut never = MockExecutor {
        calls: 0,
        fail: true,
        tps: 0.0,
    };
    let report = onboard(
        request(second_model, target(&fingerprint)),
        &mut store,
        Some(&mut never),
    )
    .unwrap();
    assert_eq!(report.status, "reused-exact");
    assert_eq!(never.calls, 0);
    assert_eq!(store.records.len(), 1);
    assert!(report.reused_measurement_keys.len() >= 1);
}

#[test]
fn different_model_does_not_reuse_exact_evidence() {
    let directory = tempfile::tempdir().unwrap();
    let first = inspect_model(&model("qwen2", "first", directory.path()));
    let second = inspect_model(&model("qwen2", "second", directory.path()));
    assert_ne!(first.fingerprint(), second.fingerprint());
    let mut store = PerformanceProfileStore::default();
    let mut executor = MockExecutor {
        calls: 0,
        fail: false,
        tps: 12.0,
    };
    let _ = onboard(
        request(first.clone(), target(first.fingerprint().unwrap())),
        &mut store,
        Some(&mut executor),
    )
    .unwrap();
    let mut second_executor = MockExecutor {
        calls: 0,
        fail: false,
        tps: 9.0,
    };
    let report = onboard(
        request(second.clone(), target(second.fingerprint().unwrap())),
        &mut store,
        Some(&mut second_executor),
    )
    .unwrap();
    assert_eq!(second_executor.calls, 1);
    assert_eq!(report.status, "calibrated");
    assert_eq!(store.records.len(), 2);
}

#[test]
fn calibration_failure_preserves_existing_records() {
    let directory = tempfile::tempdir().unwrap();
    let first = inspect_model(&model("qwen2", "stable", directory.path()));
    let fingerprint = first.fingerprint().unwrap().to_string();
    let mut store = PerformanceProfileStore::default();
    let mut good = MockExecutor {
        calls: 0,
        fail: false,
        tps: 12.0,
    };
    let _ = onboard(
        request(first.clone(), target(&fingerprint)),
        &mut store,
        Some(&mut good),
    )
    .unwrap();
    let before = store.records.len();
    // Force a different context so exact reuse is not selected, then fail.
    let mut failing_target = target(&fingerprint);
    failing_target.workload.context_tokens = 1_024;
    let mut failing = MockExecutor {
        calls: 0,
        fail: true,
        tps: 0.0,
    };
    let report = onboard(
        request(first, failing_target),
        &mut store,
        Some(&mut failing),
    )
    .unwrap();
    assert_eq!(report.status, "calibration-failed");
    assert_eq!(store.records.len(), before);
    assert!(store
        .calibration_runs
        .iter()
        .any(|run| run.status == "failed"));
}

#[test]
fn unsupported_model_skips_without_a_record() {
    let directory = tempfile::tempdir().unwrap();
    let whisper = inspect_model(&model("whisper", "speech", directory.path()));
    let mut store = PerformanceProfileStore::default();
    let mut executor = MockExecutor {
        calls: 0,
        fail: false,
        tps: 1.0,
    };
    let report = onboard(
        request(whisper.clone(), target(whisper.fingerprint().unwrap())),
        &mut store,
        Some(&mut executor),
    )
    .unwrap();
    assert_eq!(executor.calls, 0);
    assert_eq!(report.status, "skipped");
    assert!(store.records.is_empty());
    assert_eq!(
        report.calibration.as_ref().unwrap().status,
        ramforge_runtime::onboarding::CalibrationStatus::UnsupportedRuntime
    );
}

#[test]
fn structural_budget_never_executes() {
    let directory = tempfile::tempdir().unwrap();
    let model = inspect_model(&model("qwen2", "structural", directory.path()));
    let fingerprint = model.fingerprint().unwrap().to_string();
    let mut store = PerformanceProfileStore::default();
    let mut executor = MockExecutor {
        calls: 0,
        fail: false,
        tps: 1.0,
    };
    let mut request = request(model, target(&fingerprint));
    request.budget.max_level = CalibrationLevel::Structural;
    let report = onboard(request, &mut store, Some(&mut executor)).unwrap();
    assert_eq!(executor.calls, 0);
    assert_eq!(report.status, "skipped");
    assert!(store.records.is_empty());
}
#[test]
fn default_mode_none_never_calibrates() {
    let directory = tempfile::tempdir().unwrap();
    let model = inspect_model(&model("qwen2", "default-none", directory.path()));
    let fingerprint = model.fingerprint().unwrap().to_string();
    let mut store = PerformanceProfileStore::default();
    let mut executor = MockExecutor {
        calls: 0,
        fail: false,
        tps: 1.0,
    };
    let mut request = request(model, target(&fingerprint));
    request.budget.mode = ramforge_runtime::validation::ValidationMode::None;
    let report = onboard(request, &mut store, Some(&mut executor)).unwrap();
    assert_eq!(executor.calls, 0);
    assert_eq!(report.status, "skipped");
    assert!(store.records.is_empty());
    assert_eq!(
        report.validation_mode,
        ramforge_runtime::validation::ValidationMode::None
    );
    assert_eq!(
        report.quality_status,
        ramforge_runtime::validation::QualityEvidenceStatus::NotRequested
    );
}

#[test]
fn quality_only_mode_never_calibrates() {
    let directory = tempfile::tempdir().unwrap();
    let model = inspect_model(&model("qwen2", "quality-only", directory.path()));
    let fingerprint = model.fingerprint().unwrap().to_string();
    let mut store = PerformanceProfileStore::default();
    let mut executor = MockExecutor {
        calls: 0,
        fail: false,
        tps: 1.0,
    };
    let mut request = request(model, target(&fingerprint));
    request.budget.mode = ramforge_runtime::validation::ValidationMode::QualityOnly;
    let report = onboard(request, &mut store, Some(&mut executor)).unwrap();
    assert_eq!(executor.calls, 0);
    assert!(store.records.is_empty());
    assert_eq!(
        report.validation_mode,
        ramforge_runtime::validation::ValidationMode::QualityOnly
    );
}

#[test]
fn calibration_only_mode_executes_calibration() {
    let directory = tempfile::tempdir().unwrap();
    let model = inspect_model(&model("qwen2", "calibration-only", directory.path()));
    let fingerprint = model.fingerprint().unwrap().to_string();
    let mut store = PerformanceProfileStore::default();
    let mut executor = MockExecutor {
        calls: 0,
        fail: false,
        tps: 7.0,
    };
    let mut request = request(model, target(&fingerprint));
    request.budget.mode = ramforge_runtime::validation::ValidationMode::CalibrationOnly;
    let report = onboard(request, &mut store, Some(&mut executor)).unwrap();
    assert_eq!(executor.calls, 1);
    assert_eq!(store.records.len(), 1);
    assert_eq!(
        report.validation_mode,
        ramforge_runtime::validation::ValidationMode::CalibrationOnly
    );
}
