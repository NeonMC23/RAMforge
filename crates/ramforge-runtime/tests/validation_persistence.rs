//! Persistence and migration tests for validation scenarios and quality runs.

use ramforge_runtime::profiling::{
    MeasurementConditions, MeasurementProvenance, PerformanceIdentity, PerformanceProfileStore,
    PerformanceRecord, WorkloadProfile, PROFILING_SCHEMA_VERSION,
};
use ramforge_runtime::validation::{
    manual_scenario, new_quality_run, QualityEvidenceStatus, ScenarioAttempt, ScenarioResult,
    ScenarioSource, ValidationMode, ValidationRegistry,
};

fn identity() -> PerformanceIdentity {
    PerformanceIdentity {
        model_fingerprint: Some("model".to_string()),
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

fn quality_run() -> ramforge_runtime::validation::QualityRunRecord {
    let scenario = manual_scenario(
        "What is 2 + 2?".to_string(),
        Some("4".to_string()),
        8,
        1_000,
        1,
        16,
        1,
    )
    .unwrap();
    let attempt = ScenarioAttempt {
        scenario_id: scenario.id.clone(),
        scenario_version: scenario.version,
        outcome: ramforge_runtime::validation::GenerationOutcome::SuccessfulGeneration,
        generated_tokens: 1,
        stop_reason: "eos".to_string(),
        output_text: "4".to_string(),
        token_ids: vec![4],
        status: QualityEvidenceStatus::Passed,
        evaluation_method: "contains".to_string(),
        checks: vec!["contains 4".to_string()],
        duration_ms: 1,
        error: None,
        limitations: Vec::new(),
    };
    let result = ScenarioResult {
        scenario_id: scenario.id.clone(),
        scenario_version: scenario.version,
        source: ScenarioSource::User,
        prompt: scenario.prompt.clone(),
        expected: scenario.expected.clone(),
        token_budget: scenario.token_budget,
        runs: scenario.runs,
        temperature: scenario.temperature,
        attempts: vec![attempt],
        status: QualityEvidenceStatus::Passed,
        reasons: Vec::new(),
        limitations: Vec::new(),
    };
    new_quality_run(
        ValidationMode::QualityOnly,
        Some("model".to_string()),
        "hw".to_string(),
        identity().key(),
        256,
        "manual.test".to_string(),
        1,
        vec![result],
        Some(1),
    )
}

#[test]
fn validation_registry_round_trips_user_scenarios_and_quality() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("profiles.json");
    let mut store = PerformanceProfileStore::default();
    let scenario = manual_scenario("hello".to_string(), None, 8, 1_000, 0, 100, 1).unwrap();
    store
        .validation
        .upsert_scenario(scenario.clone(), false)
        .unwrap();
    store.validation.record_quality_run(quality_run()).unwrap();
    store.save(&path).unwrap();
    let loaded = PerformanceProfileStore::load(&path).unwrap();
    assert_eq!(loaded.validation.scenarios.len(), 1);
    assert_eq!(loaded.validation.quality_runs.len(), 1);
    assert_eq!(
        loaded.validation.quality_status_for("model"),
        QualityEvidenceStatus::Passed
    );
    assert!(loaded.validation.scenario(&scenario.id).is_some());
}

#[test]
fn legacy_store_without_validation_domain_loads() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("legacy.json");
    std::fs::write(
        &path,
        r#"{"schema_version":4,"records":[],"hardware_profiles":[],"model_profiles":[],"calibration_runs":[]}"#,
    )
    .unwrap();
    let store = PerformanceProfileStore::load(&path).unwrap();
    assert_eq!(store.validation, ValidationRegistry::default());
}

#[test]
fn quality_failure_and_performance_evidence_are_separate() {
    let mut store = PerformanceProfileStore::default();
    store.validation.record_quality_run(quality_run()).unwrap();
    let record = PerformanceRecord {
        identity: identity(),
        captured_at_unix_ms: Some(1),
        generation_tokens_per_second: 10.0,
        decode_tokens_per_second: Some(10.0),
        prompt_tokens_per_second: Some(100.0),
        time_to_first_token_ns: Some(1_000_000),
        total_generation_ns: 1_000_000_000,
        emitted_tokens: 8,
        target_forwards: None,
        accepted_tokens: None,
        draft_tokens_generated: None,
        acceptance_rate_bps: None,
        storage_read_bytes: None,
        pss_bytes: None,
        target_forward_ns: None,
        draft_forward_ns: None,
        cpu_busy_bps: None,
        staged_vram_bytes: None,
        condition: "synthetic".to_string(),
        limitations: Vec::new(),
        provenance: MeasurementProvenance::Measured,
        conditions: MeasurementConditions::default(),
        quality: None,
    };
    store.insert(record);
    assert_eq!(store.records.len(), 1);
    assert_eq!(store.validation.quality_runs.len(), 1);
    // A quality run is not a performance record and vice versa.
    assert!(store.records[0].quality.is_none());
}
