//! R7-R9 persistence and legacy-store compatibility tests.

use ramforge_runtime::runtime_intel::{
    RuntimeRegistry, SchedulerPolicy, IO_SCHEMA_VERSION, RUNTIME_REGISTRY_SCHEMA_VERSION,
};
use ramforge_runtime::PerformanceProfileStore;

#[test]
fn legacy_store_without_runtime_domain_loads_with_empty_registry() {
    let store = PerformanceProfileStore::default();
    let mut value = serde_json::to_value(&store).unwrap();
    value.as_object_mut().unwrap().remove("runtime");
    let parsed: PerformanceProfileStore = serde_json::from_value(value).unwrap();
    assert!(parsed.runtime.scheduler_runs.is_empty());
    assert!(parsed.runtime.residency_runs.is_empty());
    assert!(parsed.runtime.io_runs.is_empty());
    assert!(parsed.validate().is_ok());
}

#[test]
fn runtime_registry_without_shadow_plans_loads() {
    let registry = RuntimeRegistry::default();
    let mut value = serde_json::to_value(&registry).unwrap();
    value.as_object_mut().unwrap().remove("shadow_plans");
    let parsed: RuntimeRegistry = serde_json::from_value(value).unwrap();
    assert!(parsed.shadow_plans.is_empty());
    assert!(parsed.validate().is_ok());
}

#[test]
fn runtime_registry_round_trips_and_validates() {
    let mut registry = RuntimeRegistry::default();
    registry
        .record_io(ramforge_runtime::runtime_intel::IoRunRecord {
            schema_version: RUNTIME_REGISTRY_SCHEMA_VERSION,
            report: ramforge_runtime::runtime_intel::ReadPipelineReport {
                schema_version: IO_SCHEMA_VERSION,
                path: "model.gguf".to_string(),
                offset_bytes: 0,
                requested_bytes: 1024,
                logical_bytes: 1024,
                physical_read_bytes: Some(1024),
                rchar_bytes: Some(1024),
                chunks: 1,
                queue_depth: 1,
                chunk_bytes: 1024,
                iterations: 1,
                duration_ns: 1,
                bytes_per_second: 1_000_000_000.0,
                chunk_ns_median: Some(1),
                chunk_ns_max: Some(1),
                short_reads: 0,
                cache_state: "cold-or-physical".to_string(),
                notes: Vec::new(),
            },
            captured_at_unix_ms: Some(1),
            limitations: Vec::new(),
        })
        .unwrap();
    let text = serde_json::to_string(&registry).unwrap();
    let parsed: RuntimeRegistry = serde_json::from_str(&text).unwrap();
    assert_eq!(parsed.io_runs.len(), 1);
    assert!(parsed.validate().is_ok());
}

#[test]
fn scheduler_policy_parser_is_stable() {
    for (text, expected) in [
        ("fifo", SchedulerPolicy::Fifo),
        ("priority", SchedulerPolicy::Priority),
        ("fair-share", SchedulerPolicy::FairShare),
        ("shortest", SchedulerPolicy::ShortestFirst),
        ("deadline", SchedulerPolicy::Deadline),
        ("throughput", SchedulerPolicy::Throughput),
        ("latency", SchedulerPolicy::Latency),
        ("balanced", SchedulerPolicy::Balanced),
    ] {
        assert_eq!(SchedulerPolicy::parse(text), Some(expected));
    }
    assert_eq!(SchedulerPolicy::parse("unknown"), None);
}


#[test]
fn corrupt_runtime_registry_is_quarantined_on_load_recovering() {
    let path = std::env::temp_dir().join(format!(
        "ramforge-r7-store-{}.json",
        std::process::id()
    ));
    let store = PerformanceProfileStore::default();
    let mut value = serde_json::to_value(&store).unwrap();
    value["runtime"]["schema_version"] = serde_json::json!(999);
    std::fs::write(&path, serde_json::to_vec_pretty(&value).unwrap()).unwrap();
    assert!(PerformanceProfileStore::load(&path).is_err());
    let (recovered, warnings) = PerformanceProfileStore::load_recovering(&path);
    assert!(!warnings.is_empty());
    assert!(recovered.runtime.scheduler_runs.is_empty());
    assert!(!path.exists());
    let _ = std::fs::remove_file(path.with_extension(
        path.extension()
            .and_then(|value| value.to_str())
            .map(|extension| format!("corrupt-{}", extension))
            .unwrap_or_else(|| "corrupt".to_string()),
    ));
    for entry in std::fs::read_dir(std::env::temp_dir()).unwrap().flatten() {
        if entry
            .file_name()
            .to_string_lossy()
            .starts_with(&format!("ramforge-r7-store-{}.corrupt", std::process::id()))
        {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

#[test]
fn residency_plan_record_round_trips() {
    use ramforge_runtime::runtime_intel::{
        ResidencyObjective, ResidencyPlan, ResidencyPlanRecord, RESIDENCY_SCHEMA_VERSION,
    };
    let plan = ResidencyPlan {
        schema_version: RESIDENCY_SCHEMA_VERSION,
        objective: ResidencyObjective::Balanced,
        feasible: true,
        infeasible_reasons: Vec::new(),
        decisions: Vec::new(),
        tiers: Vec::new(),
        explanations: vec!["test".to_string()],
        limitations: Vec::new(),
    };
    assert!(plan.validate().is_ok());
    let record = ResidencyPlanRecord {
        schema_version: RUNTIME_REGISTRY_SCHEMA_VERSION,
        model_fingerprint: Some("m".to_string()),
        hardware_fingerprint: Some("h".to_string()),
        plan,
        captured_at_unix_ms: Some(1),
        limitations: Vec::new(),
    };
    let text = serde_json::to_string(&record).unwrap();
    let parsed: ResidencyPlanRecord = serde_json::from_str(&text).unwrap();
    assert!(parsed.validate().is_ok());
}
