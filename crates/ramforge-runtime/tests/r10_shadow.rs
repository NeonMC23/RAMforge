//! R10.0/R10.1 integration tests: resource contracts and shadow planning.
//!
//! These tests exercise real adapters with synthetic workload facts. They do
//! not load a model or apply any runtime action.

use ramforge_runtime::runtime_intel::{
    aggregate_requirements, check_capacity, default_planners_for, AccountingMode, AutonomyPolicy,
    CanonicalResourceKind as ResourceKind, CapabilityOperation, CapabilityRegistry,
    CapabilityScope, ConflictKind, DomainCapacity, ExecutionMode, Feasibility, MemoryDomain,
    ObservationPhase, OperationCapabilityStatus as CapabilityStatus, PlannerOptions,
    PlanningObjective, PlanningSnapshot, QualityRequirement, QualityStatus, ResourceId,
    ResourceRequirement, ResourceSnapshot, RuntimeRegistry, ShadowPlanRecord, ShadowPlanner,
    ShadowPlannerConfig, WorkloadDescriptor, RESOURCE_MODEL_SCHEMA_VERSION,
    SHADOW_PLANNER_SCHEMA_VERSION,
};

fn workload(host_budget: u64) -> WorkloadDescriptor {
    WorkloadDescriptor {
        schema_version: SHADOW_PLANNER_SCHEMA_VERSION,
        workload_id: "test-workload".to_string(),
        model_fingerprint: Some("model".to_string()),
        architecture: Some("qwen2".to_string()),
        mode: ExecutionMode::LegacyCpu,
        device: None,
        model_bytes: 1_000,
        tensor_payload_bytes: 1_000,
        persistent_bytes: 100,
        average_layer_bytes: 100,
        largest_layer_bytes: 150,
        layer_count: 4,
        host_streaming: true,
        context_tokens: 512,
        prompt_tokens: 16,
        max_output_tokens: 8,
        max_sequences: 2,
        kv_bytes_per_sequence: 100,
        kv_domain: MemoryDomain::Host,
        scratch_bytes: 100,
        activation_bytes_per_sequence: 50,
        host_budget_bytes: host_budget,
        vram_budget_bytes: 0,
        storage_budget_bytes: 0,
        objective: PlanningObjective::Balanced,
        policy: AutonomyPolicy::default(),
    }
}

fn snapshot(host_budget: u64) -> PlanningSnapshot {
    PlanningSnapshot {
        schema_version: SHADOW_PLANNER_SCHEMA_VERSION,
        captured_at_unix_ms: Some(1),
        resources: ResourceSnapshot {
            schema_version: RESOURCE_MODEL_SCHEMA_VERSION,
            captured_at_unix_ms: Some(1),
            resources: Vec::new(),
            capacities: vec![DomainCapacity {
                domain: MemoryDomain::Host,
                physical_bytes: Some(host_budget),
                budget_bytes: Some(host_budget),
                used_bytes: Some(0),
                peak_bytes: Some(0),
                reserved_bytes: 0,
                headroom_bytes: 0,
                provenance: vec!["test".to_string()],
            }],
            provenance: vec!["test".to_string()],
        },
        capabilities: CapabilityRegistry::pinned(),
        quality: QualityRequirement::not_required(),
        prediction: None,
        provenance: vec!["test".to_string()],
    }
}

fn plan(
    workload: &WorkloadDescriptor,
    snapshot: &PlanningSnapshot,
) -> ramforge_runtime::runtime_intel::ShadowPlan {
    let options = PlannerOptions::from_workload(workload, snapshot);
    let planner = ShadowPlanner::new(
        default_planners_for(workload, snapshot, options),
        ShadowPlannerConfig::default(),
    )
    .unwrap();
    planner.plan(workload, snapshot).unwrap()
}

#[test]
fn shared_requirements_are_counted_once_at_the_largest_claim() {
    let resource = ResourceId::new(Some("m".to_string()), ResourceKind::KvSequence, "kv");
    let requirements = vec![
        ResourceRequirement {
            resource: resource.clone(),
            domain: MemoryDomain::Host,
            bytes: Some(100),
            mode: AccountingMode::Shared,
            provenance: "a".to_string(),
        },
        ResourceRequirement {
            resource,
            domain: MemoryDomain::Host,
            bytes: Some(200),
            mode: AccountingMode::Shared,
            provenance: "b".to_string(),
        },
    ];
    let aggregate = aggregate_requirements(&requirements).unwrap();
    assert_eq!(aggregate.domains[&MemoryDomain::Host].total_bytes, 200);
}

#[test]
fn capacity_is_checked_independently_per_domain() {
    let requirements = vec![
        ResourceRequirement {
            resource: ResourceId::new(None, ResourceKind::ModelWeights, "host"),
            domain: MemoryDomain::Host,
            bytes: Some(100),
            mode: AccountingMode::Shared,
            provenance: "host".to_string(),
        },
        ResourceRequirement {
            resource: ResourceId::new(None, ResourceKind::DeviceBuffer, "gpu"),
            domain: MemoryDomain::Device("gpu0".to_string()),
            bytes: Some(900),
            mode: AccountingMode::Exclusive,
            provenance: "gpu".to_string(),
        },
    ];
    let aggregate = aggregate_requirements(&requirements).unwrap();
    let mut snapshot = snapshot(1_000);
    snapshot.resources.capacities.push(DomainCapacity {
        domain: MemoryDomain::Device("gpu0".to_string()),
        physical_bytes: Some(512),
        budget_bytes: Some(512),
        used_bytes: Some(0),
        peak_bytes: Some(0),
        reserved_bytes: 0,
        headroom_bytes: 0,
        provenance: vec!["test".to_string()],
    });
    let check = check_capacity(&aggregate, &snapshot.resources);
    assert!(!check.feasible);
    assert!(check
        .failures
        .iter()
        .any(|failure| failure.contains("gpu0")));
}

#[test]
fn capability_scopes_do_not_upgrade_legacy_movement_to_forgecore() {
    let registry = CapabilityRegistry::pinned();
    let legacy = registry.check(
        CapabilityOperation::DynamicLayerMove,
        &CapabilityScope {
            backend: Some("legacy-cpu".to_string()),
            device: Some("cpu".to_string()),
            ..CapabilityScope::default()
        },
    );
    assert_eq!(legacy.status, CapabilityStatus::SupportedValidated);
    let forgecore = registry.check(
        CapabilityOperation::DynamicLayerMove,
        &CapabilityScope {
            backend: Some("forgecore".to_string()),
            ..CapabilityScope::default()
        },
    );
    assert_eq!(forgecore.status, CapabilityStatus::Unsupported);
}

#[test]
fn shadow_plan_is_explicitly_unexecuted() {
    let workload = workload(1_000);
    let snapshot = snapshot(1_000);
    let plan = plan(&workload, &snapshot);
    assert!(!plan.executed);
    assert_eq!(plan.observation.phase, ObservationPhase::Proposed);
    assert!(!plan.observation.measured);
    for candidate in &plan.candidates {
        for reservation in &candidate.reservations {
            assert!(reservation.id.0.starts_with("shadow-res-"));
        }
    }
}

#[test]
fn scheduler_kv_conflict_rejects_the_large_batch() {
    let mib = 1024 * 1024;
    let mut workload = workload(64 * mib);
    workload.persistent_bytes = mib;
    workload.tensor_payload_bytes = 10 * mib;
    workload.model_bytes = 12 * mib;
    workload.average_layer_bytes = mib;
    workload.largest_layer_bytes = 2 * mib;
    workload.scratch_bytes = mib;
    workload.kv_bytes_per_sequence = 30 * mib;
    workload.activation_bytes_per_sequence = mib;
    let snapshot = snapshot(64 * mib);
    let plan = plan(&workload, &snapshot);
    let one = plan
        .candidates
        .iter()
        .find(|candidate| {
            candidate.metrics.sequences == 1 && candidate.feasibility == Feasibility::Feasible
        })
        .expect("one-sequence candidate should fit");
    let two = plan
        .candidates
        .iter()
        .find(|candidate| candidate.metrics.sequences == 2)
        .expect("two-sequence candidate should exist");
    assert_eq!(two.feasibility, Feasibility::Infeasible);
    assert!(two
        .conflicts
        .iter()
        .any(|conflict| conflict.kind == ConflictKind::BudgetExceeded));
    assert_eq!(
        plan.selected.as_ref().unwrap().candidate_id,
        one.candidate_id
    );
}

#[test]
fn strict_unknown_quality_rejects_q8_but_keeps_f16() {
    let mib = 1024 * 1024;
    let mut workload = workload(64 * mib);
    workload.persistent_bytes = mib;
    workload.tensor_payload_bytes = 10 * mib;
    workload.model_bytes = 12 * mib;
    workload.average_layer_bytes = mib;
    workload.largest_layer_bytes = 2 * mib;
    workload.scratch_bytes = mib;
    workload.kv_bytes_per_sequence = 2 * mib;
    workload.activation_bytes_per_sequence = mib;
    workload.policy.strict_unknowns = true;
    let mut snapshot = snapshot(64 * mib);
    snapshot.quality = QualityRequirement {
        status: QualityStatus::Unknown,
        scope: "kv:q8_0".to_string(),
        evidence: Vec::new(),
        policy: "strict".to_string(),
    };
    let plan = plan(&workload, &snapshot);
    let selected = plan
        .selected
        .as_ref()
        .expect("f16 candidate should remain feasible");
    assert_eq!(selected.quality.status, QualityStatus::NotRequired);
    assert!(plan
        .candidates
        .iter()
        .filter(|candidate| candidate.quality.scope.contains("q8"))
        .all(|candidate| candidate.feasibility != Feasibility::Feasible));
}

#[test]
fn quality_constrained_objective_rejects_unknown_format() {
    let mib = 1024 * 1024;
    let mut workload = workload(64 * mib);
    workload.persistent_bytes = mib;
    workload.tensor_payload_bytes = 10 * mib;
    workload.model_bytes = 12 * mib;
    workload.average_layer_bytes = mib;
    workload.largest_layer_bytes = 2 * mib;
    workload.scratch_bytes = mib;
    workload.kv_bytes_per_sequence = 2 * mib;
    workload.activation_bytes_per_sequence = mib;
    workload.objective = PlanningObjective::QualityConstrained;
    let mut snapshot = snapshot(64 * mib);
    snapshot.quality = QualityRequirement {
        status: QualityStatus::Unknown,
        scope: "kv:q8_0".to_string(),
        evidence: Vec::new(),
        policy: "quality-constrained".to_string(),
    };
    let plan = plan(&workload, &snapshot);
    let selected = plan
        .selected
        .as_ref()
        .expect("f16 candidate should remain feasible");
    assert_eq!(selected.quality.status, QualityStatus::NotRequired);
    assert!(plan
        .candidates
        .iter()
        .filter(|candidate| candidate.quality.scope.contains("q8"))
        .all(|candidate| candidate.feasibility != Feasibility::Feasible));
}

#[test]
fn strict_min_latency_without_prediction_abstains() {
    let mib = 1024 * 1024;
    let mut workload = workload(64 * mib);
    workload.persistent_bytes = mib;
    workload.tensor_payload_bytes = 10 * mib;
    workload.model_bytes = 12 * mib;
    workload.average_layer_bytes = mib;
    workload.largest_layer_bytes = 2 * mib;
    workload.scratch_bytes = mib;
    workload.kv_bytes_per_sequence = 2 * mib;
    workload.activation_bytes_per_sequence = mib;
    workload.objective = PlanningObjective::MinLatency;
    workload.policy.strict_unknowns = true;
    let snapshot = snapshot(64 * mib);
    let plan = plan(&workload, &snapshot);
    assert!(plan.abstained);
}

#[test]
fn resource_accounting_invariants_hold_for_generated_sets() {
    let mut seed = 0x1234_5678_9abc_def0u64;
    for iteration in 0..64u64 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let count = 1 + (seed % 8) as usize;
        let mut requirements = Vec::new();
        for index in 0..count {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let bytes = 1 + (seed % 4096);
            let shared = seed & 1 == 0;
            requirements.push(ResourceRequirement {
                resource: ResourceId::new(
                    None,
                    ResourceKind::Scratch,
                    format!("generated-{iteration}-{index}"),
                ),
                domain: if seed & 2 == 0 {
                    MemoryDomain::Host
                } else {
                    MemoryDomain::Device("gpu0".to_string())
                },
                bytes: Some(bytes),
                mode: if shared {
                    AccountingMode::Shared
                } else {
                    AccountingMode::Exclusive
                },
                provenance: "generated".to_string(),
            });
        }
        let aggregate = aggregate_requirements(&requirements).unwrap();
        let total: u64 = aggregate
            .domains
            .values()
            .map(|usage| usage.total_bytes)
            .sum();
        let expected: u64 = requirements
            .iter()
            .filter_map(|requirement| requirement.bytes)
            .sum();
        assert!(total <= expected);
        assert_eq!(aggregate.resource_bytes.len(), requirements.len());
        assert!(aggregate.unknown_resources.is_empty());
    }
}

#[test]
fn missing_capacity_abstains_instead_of_assuming_fit() {
    let workload = workload(1_000);
    let mut snapshot = snapshot(1_000);
    snapshot.resources.capacities.clear();
    let plan = plan(&workload, &snapshot);
    assert!(plan.abstained);
    assert!(plan.selected.is_none());
}

#[test]
fn bounded_planning_marks_truncation() {
    let workload = workload(10_000);
    let snapshot = snapshot(10_000);
    let options = PlannerOptions::from_workload(&workload, &snapshot);
    let config = ShadowPlannerConfig {
        max_proposals_per_planner: 1,
        max_candidates: 1,
        ..ShadowPlannerConfig::default()
    };
    let planner =
        ShadowPlanner::new(default_planners_for(&workload, &snapshot, options), config).unwrap();
    let plan = planner.plan(&workload, &snapshot).unwrap();
    assert!(plan.bounds.truncated || plan.bounds.candidates_generated <= 8);
    assert!(plan.bounds.candidates_evaluated <= 1);
    plan.validate().unwrap();
}

#[test]
fn objective_changes_selection_deterministically() {
    let mib = 1024 * 1024;
    let mut workload = workload(64 * mib);
    workload.persistent_bytes = mib;
    workload.tensor_payload_bytes = 10 * mib;
    workload.model_bytes = 12 * mib;
    workload.average_layer_bytes = mib;
    workload.largest_layer_bytes = 2 * mib;
    workload.scratch_bytes = mib;
    workload.kv_bytes_per_sequence = 10 * mib;
    workload.activation_bytes_per_sequence = mib;
    let snapshot = snapshot(64 * mib);
    let mut throughput = workload.clone();
    throughput.objective = PlanningObjective::MaxThroughput;
    let mut memory = workload;
    memory.objective = PlanningObjective::MinMemory;
    let throughput_plan = plan(&throughput, &snapshot);
    let memory_plan = plan(&memory, &snapshot);
    assert_eq!(
        throughput_plan.selected.as_ref().unwrap().metrics.sequences,
        2
    );
    assert_eq!(memory_plan.selected.as_ref().unwrap().metrics.sequences, 1);
}

#[test]
fn io_and_residency_compete_for_host_budget() {
    let mib = 1024 * 1024;
    let mut workload = workload(20 * mib);
    workload.persistent_bytes = mib;
    workload.tensor_payload_bytes = 10 * mib;
    workload.model_bytes = 12 * mib;
    workload.average_layer_bytes = mib;
    workload.largest_layer_bytes = 2 * mib;
    workload.scratch_bytes = mib;
    workload.kv_bytes_per_sequence = 2 * mib;
    workload.activation_bytes_per_sequence = mib;
    let snapshot = snapshot(20 * mib);
    let mut options = PlannerOptions::from_workload(&workload, &snapshot);
    options.scheduler_batches = vec![1];
    options.kv_contexts = vec![512];
    options.kv_formats.truncate(1);
    options.residency_gpu_layers = vec![0];
    options.io_chunks = vec![(mib, 1), (4 * mib, 4)];
    let planner = ShadowPlanner::new(
        default_planners_for(&workload, &snapshot, options),
        ShadowPlannerConfig::default(),
    )
    .unwrap();
    let plan = planner.plan(&workload, &snapshot).unwrap();
    let selected = plan
        .selected
        .as_ref()
        .expect("small I/O candidate should fit");
    assert!(selected
        .proposals
        .iter()
        .any(|proposal| proposal == "io-1048576-1"));
    assert!(plan.candidates.iter().any(|candidate| {
        candidate
            .proposals
            .iter()
            .any(|proposal| proposal == "io-4194304-4")
            && candidate.feasibility == Feasibility::Infeasible
            && candidate
                .conflicts
                .iter()
                .any(|conflict| conflict.kind == ConflictKind::BudgetExceeded)
    }));
}

#[test]
fn shadow_plan_persists_without_becoming_execution_evidence() {
    let workload = workload(1_000);
    let snapshot = snapshot(1_000);
    let plan = plan(&workload, &snapshot);
    let mut registry = RuntimeRegistry::default();
    registry
        .record_shadow(ShadowPlanRecord {
            schema_version: SHADOW_PLANNER_SCHEMA_VERSION,
            plan: plan.clone(),
            captured_at_unix_ms: Some(1),
            limitations: vec!["shadow".to_string()],
        })
        .unwrap();
    let text = serde_json::to_string(&registry).unwrap();
    let parsed: RuntimeRegistry = serde_json::from_str(&text).unwrap();
    parsed.validate().unwrap();
    assert_eq!(parsed.shadow_plans.len(), 1);
    assert!(!parsed.shadow_plans[0].plan.executed);
}

#[test]
fn objective_selection_is_deterministic() {
    let workload = workload(2_000);
    let snapshot = snapshot(2_000);
    let first = plan(&workload, &snapshot);
    let second = plan(&workload, &snapshot);
    assert_eq!(
        first.selected.map(|candidate| candidate.candidate_id),
        second.selected.map(|candidate| candidate.candidate_id)
    );
}
