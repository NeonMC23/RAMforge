//! End-to-end tests for the performance intelligence pipeline.
//!
//! The records here are synthetic fixtures, not hardware measurements. They
//! exercise contracts and decision logic; they are never presented as evidence
//! about a real machine.

use ramforge_runtime::intelligence::{
    build_envelopes, evaluate_quality, plan_execution, propose_experiments, CalibrationBudget,
    OutputSample, PlanCandidateRequest, PlanConstraints, PlanObjective, PredictionMetric,
    Predictor, QualityGateConfig, QualityRequirement, QualityStatus,
};
use ramforge_runtime::profiling::{
    MeasurementConditions, MeasurementProvenance, PerformanceIdentity, PerformanceProfileStore,
    PerformanceRecord, WorkloadProfile, PROFILING_SCHEMA_VERSION,
};

fn workload(context: u32, threads: u32, gpu_layers: u32) -> WorkloadProfile {
    WorkloadProfile {
        context_tokens: context,
        batch_tokens: 64,
        ubatch_tokens: 64,
        sequence_max: 1,
        threads,
        gpu_layers,
        kv_type_k: "f16".to_string(),
        kv_type_v: "f16".to_string(),
        load_mode: "mmap".to_string(),
        no_repack: false,
        backend: if gpu_layers > 0 { "cuda" } else { "cpu" }.to_string(),
        device_id: if gpu_layers > 0 { "gpu0" } else { "cpu" }.to_string(),
        residency: "off".to_string(),
        draft_model_fingerprint: None,
        draft_tokens: None,
        max_tokens: Some(16),
        ram_budget_bytes: None,
    }
}

fn identity(context: u32, threads: u32, gpu_layers: u32, variant: u32) -> PerformanceIdentity {
    PerformanceIdentity {
        model_fingerprint: Some("synthetic-model".to_string()),
        architecture: Some("qwen2".to_string()),
        quantization: Some("Q4_0".to_string()),
        hardware_fingerprint: "synthetic-hardware".to_string(),
        backend: if gpu_layers > 0 { "cuda" } else { "cpu" }.to_string(),
        device_id: if gpu_layers > 0 { "gpu0" } else { "cpu" }.to_string(),
        workload: WorkloadProfile {
            batch_tokens: 64 + variant,
            ubatch_tokens: 64 + variant,
            ..workload(context, threads, gpu_layers)
        },
        context_key: String::new(),
        multi_device_ids: Vec::new(),
        runtime_schema: PROFILING_SCHEMA_VERSION,
    }
}

fn record(
    context: u32,
    threads: u32,
    gpu_layers: u32,
    variant: u32,
    tps: f64,
) -> PerformanceRecord {
    PerformanceRecord {
        identity: identity(context, threads, gpu_layers, variant),
        captured_at_unix_ms: Some(1_000),
        generation_tokens_per_second: tps,
        decode_tokens_per_second: Some(tps),
        prompt_tokens_per_second: Some(if gpu_layers > 0 { 500.0 } else { 120.0 }),
        time_to_first_token_ns: Some(if gpu_layers > 0 {
            10_000_000
        } else {
            40_000_000
        }),
        total_generation_ns: 1_000_000_000,
        emitted_tokens: 16,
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
        limitations: vec!["synthetic fixture; not a hardware measurement".to_string()],
        provenance: MeasurementProvenance::Measured,
        conditions: MeasurementConditions {
            warmup_runs: 1,
            measured_runs: 3,
            prompt_tokens: 5,
            generated_tokens: 16,
            peak_ram_bytes: Some(2_000_000_000),
            peak_vram_bytes: (gpu_layers > 0).then_some(1_600_000_000),
            ..MeasurementConditions::default()
        },
        quality: None,
    }
}

fn store() -> PerformanceProfileStore {
    let mut store = PerformanceProfileStore::default();
    for (variant, tps) in [(0, 10.0), (1, 11.0), (2, 12.0)] {
        store.insert(record(256, 4, 0, variant, tps));
    }
    for (variant, tps) in [(0, 40.0), (1, 42.0), (2, 44.0)] {
        store.insert(record(256, 4, 20, variant, tps));
    }
    store
}

#[test]
fn complete_pipeline_produces_envelopes_prediction_and_plan() {
    let store = store();
    let envelopes = build_envelopes(&store, Some(1_100));
    assert_eq!(envelopes.envelopes.len(), 2);
    assert!(envelopes
        .envelopes
        .iter()
        .all(|envelope| envelope.metrics.contains_key("decode.throughput")));

    let mut predictor = Predictor::new(&store);
    predictor.now_unix_ms = Some(1_100);
    let target = identity(256, 4, 20, 0);
    let prediction = predictor.predict(&target, PredictionMetric::DecodeTokensPerSecond);
    assert!(!prediction.abstained);
    assert!(prediction.estimate.unwrap() > 30.0);
    assert!(prediction.lower.unwrap() <= prediction.estimate.unwrap());
    assert!(prediction.upper.unwrap() >= prediction.estimate.unwrap());

    let validation = predictor.validate(PredictionMetric::DecodeTokensPerSecond);
    assert_eq!(validation.observations, 6);
    assert!(validation.evaluated >= 4);
    assert!(validation.coverage_bps > 0);

    let candidates = vec![
        PlanCandidateRequest {
            id: "cpu".to_string(),
            identity: identity(256, 4, 0, 0),
            model_bytes: 1_000_000_000,
            quality: None,
        },
        PlanCandidateRequest {
            id: "gpu".to_string(),
            identity: identity(256, 4, 20, 0),
            model_bytes: 1_000_000_000,
            quality: None,
        },
    ];
    let plan = plan_execution(
        &predictor,
        &candidates,
        PlanObjective::MaxThroughput,
        &PlanConstraints::default(),
    );
    plan.validate().unwrap();
    assert_eq!(plan.selected.as_deref(), Some("gpu"));
    assert!(plan
        .explanations
        .iter()
        .any(|line| line.contains("predicted decode")));
}

#[test]
fn quality_gate_blocks_an_ineligible_candidate() {
    let baseline = vec![OutputSample {
        token_ids: vec![1, 2, 3, 4, 5, 6, 7, 8],
        text: Some("one two three".to_string()),
        stop_reason: "max_tokens".to_string(),
    }];
    let candidate = vec![OutputSample {
        token_ids: vec![9, 9, 9, 9, 9, 9, 9, 9],
        text: Some("unrelated output".to_string()),
        stop_reason: "max_tokens".to_string(),
    }];
    let quality = evaluate_quality(&baseline, &candidate, &QualityGateConfig::default());
    assert_eq!(quality.status, QualityStatus::RegressionDetected);

    let store = store();
    let mut predictor = Predictor::new(&store);
    predictor.now_unix_ms = Some(1_100);
    let plan = plan_execution(
        &predictor,
        &[PlanCandidateRequest {
            id: "gpu".to_string(),
            identity: identity(256, 4, 20, 0),
            model_bytes: 1_000_000_000,
            quality: Some(quality),
        }],
        PlanObjective::QualityConstrained,
        &PlanConstraints {
            quality: QualityRequirement::SimilarAllowed,
            ..PlanConstraints::default()
        },
    );
    assert!(plan.selected.is_none());
    assert!(plan.candidates[0]
        .rejection_reasons
        .iter()
        .any(|reason| reason.contains("regression")));
}

#[test]
fn calibration_proposals_are_bounded() {
    let store = store();
    let mut predictor = Predictor::new(&store);
    predictor.now_unix_ms = Some(1_100);
    let candidates = vec![
        identity(256, 4, 0, 0),
        identity(512, 4, 0, 0),
        identity(1024, 4, 0, 0),
        identity(256, 8, 0, 0),
    ];
    let selection = propose_experiments(
        &predictor,
        &candidates,
        PlanObjective::MaxThroughput,
        &CalibrationBudget {
            max_experiments: 2,
            max_total_minutes: 10,
            ..CalibrationBudget::default()
        },
    );
    assert!(selection.proposals.len() <= 2);
    assert!(selection
        .limitations
        .iter()
        .any(|line| line.contains("not a value-of-information optimum")));
}

#[test]
fn store_rejects_interrupted_measured_records() {
    let mut record = record(256, 4, 0, 0, 10.0);
    record.conditions.interrupted = true;
    assert!(record.validate().is_err());
}

#[test]
fn prediction_and_persistence_overhead_is_small() {
    use std::time::Instant;
    let store = store();
    let predictor = Predictor::new(&store);
    let target = identity(256, 4, 20, 0);
    let started = Instant::now();
    for _ in 0..1_000 {
        let _ = predictor.predict(&target, PredictionMetric::DecodeTokensPerSecond);
    }
    let prediction_elapsed = started.elapsed();
    let started = Instant::now();
    for _ in 0..100 {
        let _ = build_envelopes(&store, Some(1_100));
    }
    let envelope_elapsed = started.elapsed();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("profiles.json");
    let started = Instant::now();
    store.save(&path).unwrap();
    let _ = PerformanceProfileStore::load(&path).unwrap();
    let persistence_elapsed = started.elapsed();
    println!(
        "overhead: 1000 predictions={:?}, 100 envelope builds={:?}, save+load={:?}",
        prediction_elapsed, envelope_elapsed, persistence_elapsed
    );
    assert!(prediction_elapsed.as_millis() < 1_000);
    assert!(envelope_elapsed.as_millis() < 1_000);
    assert!(persistence_elapsed.as_millis() < 1_000);
}

#[test]
fn store_prunes_to_a_bounded_history() {
    let mut store = PerformanceProfileStore::default();
    for variant in 0..10 {
        let mut record = record(256, 4, 0, variant, 10.0);
        record.captured_at_unix_ms = Some(1_000 + u64::from(variant));
        store.records.push(record);
    }
    let removed = store.prune(10_000, 1_100, 4);
    assert_eq!(removed, 6);
    assert_eq!(store.records.len(), 4);
}
