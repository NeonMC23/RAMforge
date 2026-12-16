//! M1 operational lifecycle integration coverage: truthful shutdown,
//! automatic startup reconciliation, child-process repair crash recovery and
//! observable human/JSON status. These tests use synthetic files and do not
//! launch model inference.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use ramforge_runtime::runtime_intel::{
    begin_adaptation_operation, restore_config_version, save_snapshot, AdaptationBundle,
    AdaptationChange, AdaptationConfig, AdaptationOutcomeState, AdaptationSnapshot, ConfigStore,
    DurableJournal, GlobalOperationKind, GlobalOperationRecord, GlobalOperationRegistry,
    GlobalOperationState, JournalKind, SupervisedWorkload, SupervisorPolicy, SupervisorSnapshot,
    SupervisorState, WorkloadExecution, WorkloadState, ADAPTATION_SCHEMA_VERSION,
    DEFAULT_JOURNAL_CAPACITY, SUPERVISOR_SCHEMA_VERSION,
};
use ramforge_runtime::runtime_intel::unified::AdaptationParameter;

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn ramforge() -> Command {
    Command::new(env!("CARGO_BIN_EXE_ramforge"))
}

fn temp_paths(name: &str) -> (PathBuf, PathBuf, PathBuf) {
    let counter = COUNTER.fetch_add(1, Ordering::Relaxed);
    let base = std::env::temp_dir().join(format!(
        "ramforge-m1-{name}-{}-{counter}",
        std::process::id()
    ));
    let state = base.with_extension("state.json");
    let journal = base.with_extension("journal.jsonl");
    let config = base.with_extension("config.json");
    for path in [&state, &journal, &config] {
        let _ = std::fs::remove_file(path);
    }
    (state, journal, config)
}

fn cleanup(state: &Path, journal: &Path, config: &Path) {
    let _ = std::fs::remove_file(state);
    let _ = std::fs::remove_file(format!("{}.manifest", state.to_string_lossy()));
    for generation in ramforge_runtime::runtime_intel::snapshot_generations(state).unwrap_or_default()
    {
        let _ = std::fs::remove_file(format!("{}.gen.{generation}", state.to_string_lossy()));
    }
    let _ = std::fs::remove_file(journal);
    let _ = std::fs::remove_file(journal.with_extension("lock"));
    let _ = std::fs::remove_file(format!("{}.ops.json", journal.to_string_lossy()));
    let _ = std::fs::remove_file(format!("{}.ops.manifest", journal.to_string_lossy()));
    let _ = std::fs::remove_file(config);
}

fn config(max_prefill_tokens: u64) -> AdaptationConfig {
    AdaptationConfig {
        max_active: 4,
        max_batch_tokens: 512,
        max_prefill_tokens,
        policy: "balanced".to_string(),
    }
}

fn snapshot_with_workload(
    state: SupervisorState,
    workload_state: WorkloadState,
    recovery_required: bool,
    pending_recovery: Vec<String>,
    clean_shutdown: bool,
    sequence: u64,
) -> SupervisorSnapshot {
    SupervisorSnapshot {
        schema_version: SUPERVISOR_SCHEMA_VERSION,
        supervisor_id: "m1-test-supervisor".to_string(),
        state,
        clean_shutdown,
        started_at_unix_ms: Some(1),
        last_heartbeat_unix_ms: Some(2),
        sequence,
        generation: 0,
        policy: SupervisorPolicy {
            host_budget_bytes: 512 * 1024 * 1024,
            vram_budget_bytes: 0,
            max_active_workloads: 1,
            max_queue: 8,
            weights: Default::default(),
            ..SupervisorPolicy::default()
        },
        workloads: vec![SupervisedWorkload {
            workload_id: "w1".to_string(),
            workload_key: None,
            state: workload_state,
            priority: 1,
            weight: 1,
            estimated_host_bytes: 8 * 1024 * 1024,
            estimated_vram_bytes: 0,
            execution: Some(WorkloadExecution {
                execution_kind: "continuous".to_string(),
                prompt: None,
                model_path: "/nonexistent/model.gguf".to_string(),
                requests_json: "/nonexistent/requests.json".to_string(),
                context: 128,
                batch: 128,
                ubatch: 128,
                max_tokens: 2,
                headroom_bytes: 1024 * 1024,
            }),
            served_tokens: 0,
            created_at_unix_ms: Some(1),
            admitted_at_unix_ms: Some(2),
            completed_at_unix_ms: None,
            last_reconciled_unix_ms: None,
            outcome: None,
            error: None,
            recovery_required,
            attempts: 0,
            operation_id: Some("w1:attempt-1".to_string()),
            parent_operation_id: None,
            output_exposed: false,
            recovery_decision: None,
            provenance: None,
            parent_result_id: None,
        }],
        pending_recovery,
        journal_path: String::new(),
        last_gep_decision: None,
        admission_paused: false,
        active_session_id: "session-0".to_string(),
        session_generation: 0,
        configuration_version: 1,
        transition_phase: "idle".to_string(),
        config_path: None,
        last_startup_reconciliation: None,
        last_shutdown: None,
        limitations: Vec::new(),
    }
}

fn write_empty_workloads(path: &Path) {
    std::fs::write(path, b"[]").unwrap();
}

fn supervisor_run_config(
    state: &Path,
    journal: &Path,
    workloads: &Path,
    config: &Path,
    expected_success: bool,
) -> (std::process::Output, serde_json::Value) {
    let output = ramforge()
        .args([
            "supervisor",
            "run",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--workloads",
            workloads.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--ticks",
            "0",
            "--json",
        ])
        .output()
        .expect("supervisor run");
    assert_eq!(
        output.status.success(),
        expected_success,
        "stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let value = if output.status.success() {
        serde_json::from_slice(&output.stdout).unwrap_or(serde_json::Value::Null)
    } else {
        serde_json::Value::Null
    };
    (output, value)
}

#[test]
fn supervisor_startup_auto_repairs_config_and_status_reports_shutdown_truthfully() {
    let (state, journal, config_path) = temp_paths("startup-auto-repair");
    let workloads = state.with_extension("workloads.json");
    write_empty_workloads(&workloads);
    restore_config_version(&config_path, 1, config(128)).unwrap();

    let (output, value) = supervisor_run_config(
        &state,
        &journal,
        &workloads,
        &config_path,
        true,
    );
    assert!(output.status.success());
    let report = &value["snapshot"]["last_startup_reconciliation"];
    assert_eq!(report["consistent"], true, "{value}");
    assert_eq!(report["repaired"], true, "{value}");
    assert_eq!(report["recorded_operation_versions"][0], 1);
    assert_eq!(report["missing_operation_versions"].as_array().unwrap().len(), 0);
    assert!(!report["recovery_actions"].as_array().unwrap().is_empty());

    let operations = ramforge()
        .args([
            "supervisor",
            "operations",
            "--journal",
            journal.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("operations");
    assert!(operations.status.success());
    let operations: serde_json::Value = serde_json::from_slice(&operations.stdout).unwrap();
    assert_eq!(operations["operations"].as_array().unwrap().len(), 1);
    assert_eq!(operations["operations"][0]["state"], "completed");
    assert!(operations["problems"].as_array().unwrap().is_empty());

    // Second startup over the repaired state creates no repair operations and
    // reports consistent without new recovery actions.
    let (_, second) = supervisor_run_config(
        &state,
        &journal,
        &workloads,
        &config_path,
        true,
    );
    let second_report = &second["snapshot"]["last_startup_reconciliation"];
    assert_eq!(second_report["consistent"], true);
    assert_eq!(second_report["repaired"], false);
    assert!(second_report["recovery_actions"].as_array().unwrap().is_empty());
    let operations_after = ramforge()
        .args([
            "supervisor",
            "operations",
            "--journal",
            journal.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("operations after second startup");
    let operations_after: serde_json::Value =
        serde_json::from_slice(&operations_after.stdout).unwrap();
    assert_eq!(
        operations_after["operations"].as_array().unwrap().len(),
        1
    );

    // Truthful shutdown report and idempotent repeat.
    let shutdown = ramforge()
        .args([
            "supervisor",
            "shutdown",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--no-drain-workloads",
            "--confirm",
            "--json",
        ])
        .output()
        .expect("shutdown");
    assert!(
        shutdown.status.success(),
        "{}",
        String::from_utf8_lossy(&shutdown.stderr)
    );
    let shutdown: serde_json::Value = serde_json::from_slice(&shutdown.stdout).unwrap();
    assert_eq!(shutdown["state"], "stopped");
    assert_eq!(shutdown["clean_shutdown"], true, "{shutdown}");
    assert_eq!(shutdown["shutdown_report"]["clean_shutdown"], true);
    assert_eq!(shutdown["shutdown_report"]["drain_state"], "no_active_workloads");
    assert_eq!(shutdown["shutdown_report"]["resource_cleanup_ok"], true);
    assert_eq!(
        shutdown["shutdown_report"]["child_processes"]["state"],
        "none-owned"
    );
    let repeated = ramforge()
        .args([
            "supervisor",
            "shutdown",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--confirm",
            "--json",
        ])
        .output()
        .expect("repeated shutdown");
    assert!(repeated.status.success());
    let repeated: serde_json::Value = serde_json::from_slice(&repeated.stdout).unwrap();
    assert_eq!(repeated["clean_shutdown"], true);
    assert_eq!(repeated["shutdown_report"]["already_stopped"], true);
    let journal_opened = DurableJournal::open(&journal, DEFAULT_JOURNAL_CAPACITY).unwrap();
    assert_eq!(
        journal_opened
            .records()
            .iter()
            .filter(|record| record.kind == JournalKind::SupervisorShutdown)
            .count(),
        1
    );

    let runtime_status = ramforge()
        .args([
            "supervisor",
            "runtime-status",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--config",
            config_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("runtime-status");
    assert!(runtime_status.status.success());
    let runtime_status: serde_json::Value =
        serde_json::from_slice(&runtime_status.stdout).unwrap();
    assert_eq!(runtime_status["shutdown"]["clean_shutdown"], true);
    assert_eq!(
        runtime_status["shutdown"]["drain"]["drain_state"],
        "no_active_workloads"
    );
    assert_eq!(
        runtime_status["startup_reconciliation"]["consistent"],
        true
    );
    let human = ramforge()
        .args([
            "supervisor",
            "runtime-status",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--config",
            config_path.to_str().unwrap(),
        ])
        .output()
        .expect("human runtime-status");
    let text = String::from_utf8_lossy(&human.stdout);
    assert!(text.contains("shutdown:"), "{text}");
    assert!(text.contains("drain:"), "{text}");
    assert!(text.contains("startup reconciliation:"), "{text}");
    let _ = std::fs::remove_file(&workloads);
    cleanup(&state, &journal, &config_path);
}

#[test]
fn supervisor_startup_fails_closed_on_incomplete_operation_and_stays_idempotent() {
    let (state, journal, config_path) = temp_paths("startup-fail-closed");
    let workloads = state.with_extension("workloads.json");
    write_empty_workloads(&workloads);
    restore_config_version(&config_path, 0, config(256)).unwrap();
    let mut writable = DurableJournal::open(&journal, DEFAULT_JOURNAL_CAPACITY).unwrap();
    let mut operation = GlobalOperationRecord::proposal(
        "pending-custom",
        "pending-custom:proposal",
        "w-custom",
        GlobalOperationKind::RecoveryRestart,
        "test",
        writable.last_sequence() + 1,
        None,
    );
    operation.authorization = Some("test".to_string());
    writable
        .append(
            "test",
            JournalKind::OperationProposed,
            Some("w-custom".to_string()),
            None,
            Some("pending-custom".to_string()),
            Some("proposed".to_string()),
            Some(serde_json::to_string(&operation).unwrap()),
        )
        .unwrap();
    drop(writable);
    for _ in 0..2 {
        let (output, _) = supervisor_run_config(
            &state,
            &journal,
            &workloads,
            &config_path,
            false,
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("failed closed"), "{stderr}");
        assert!(stderr.contains("incomplete"), "{stderr}");
    }
    let status = ramforge()
        .args([
            "supervisor",
            "runtime-status",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--config",
            config_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("runtime-status");
    assert!(status.status.success());
    let status: serde_json::Value = serde_json::from_slice(&status.stdout).unwrap();
    assert_eq!(status["supervisor"]["state"], "recovery_required");
    assert_eq!(status["startup_reconciliation"]["consistent"], false);
    assert!(status["startup_reconciliation"]["failure_reasons"]
        .as_array()
        .unwrap()
        .iter()
        .any(|reason| reason.as_str().unwrap_or("").contains("incomplete")));
    let registry = GlobalOperationRegistry::from_journal(
        DurableJournal::open(&journal, DEFAULT_JOURNAL_CAPACITY)
            .unwrap()
            .records(),
    );
    assert_eq!(registry.operations.len(), 1);
    assert!(registry.verify().is_empty());
    assert_eq!(
        ConfigStore::new(&config_path).load().unwrap().version,
        0
    );
    let _ = std::fs::remove_file(&workloads);
    cleanup(&state, &journal, &config_path);
}

#[test]
fn supervisor_cli_reconcile_fault_resumes_idempotently_on_startup() {
    let (state, journal, config_path) = temp_paths("reconcile-fault-resume");
    let workloads = state.with_extension("workloads.json");
    write_empty_workloads(&workloads);
    restore_config_version(&config_path, 1, config(128)).unwrap();
    let faulted = ramforge()
        .args([
            "supervisor",
            "reconcile",
            "--config",
            config_path.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--repair",
            "--fault-at",
            "reconcile-after-repair-authorized",
            "--confirm",
            "--json",
        ])
        .output()
        .expect("faulted reconcile");
    assert_eq!(
        faulted.status.code(),
        Some(137),
        "{}",
        String::from_utf8_lossy(&faulted.stderr)
    );
    let journal_after = DurableJournal::open(&journal, DEFAULT_JOURNAL_CAPACITY).unwrap();
    let registry = GlobalOperationRegistry::from_journal(journal_after.records());
    assert!(registry.verify().is_empty());
    assert!(registry.active().iter().any(|operation| {
        operation.source == "reconcile"
            && operation.state == GlobalOperationState::Authorized
    }));

    let (output, value) = supervisor_run_config(
        &state,
        &journal,
        &workloads,
        &config_path,
        true,
    );
    assert!(output.status.success());
    let report = &value["snapshot"]["last_startup_reconciliation"];
    assert_eq!(report["consistent"], true, "{value}");
    assert_eq!(report["repaired"], true);
    assert_eq!(report["missing_operation_versions"].as_array().unwrap().len(), 0);
    let registry = GlobalOperationRegistry::from_journal(
        DurableJournal::open(&journal, DEFAULT_JOURNAL_CAPACITY)
            .unwrap()
            .records(),
    );
    assert!(registry.verify().is_empty());
    assert!(registry.active().is_empty());
    assert_eq!(
        registry
            .operations
            .values()
            .filter(|operation| operation.source == "reconcile")
            .count(),
        1
    );
    let operation_record_count = DurableJournal::open(&journal, DEFAULT_JOURNAL_CAPACITY)
        .unwrap()
        .records()
        .iter()
        .filter(|record| {
            matches!(
                record.kind,
                JournalKind::OperationProposed
                    | JournalKind::OperationArbitrated
                    | JournalKind::OperationAuthorized
                    | JournalKind::OperationCompleted
                    | JournalKind::OperationFailed
                    | JournalKind::OperationCancelled
                    | JournalKind::OperationExpired
            )
        })
        .count();
    let (_, second) = supervisor_run_config(
        &state,
        &journal,
        &workloads,
        &config_path,
        true,
    );
    assert_eq!(
        second["snapshot"]["last_startup_reconciliation"]["consistent"],
        true
    );
    assert_eq!(
        second["snapshot"]["last_startup_reconciliation"]["repaired"],
        false
    );
    assert_eq!(
        DurableJournal::open(&journal, DEFAULT_JOURNAL_CAPACITY)
            .unwrap()
            .records()
            .iter()
            .filter(|record| {
                matches!(
                    record.kind,
                    JournalKind::OperationProposed
                        | JournalKind::OperationArbitrated
                        | JournalKind::OperationAuthorized
                        | JournalKind::OperationCompleted
                        | JournalKind::OperationFailed
                        | JournalKind::OperationCancelled
                        | JournalKind::OperationExpired
                )
            })
            .count(),
        operation_record_count
    );
    let _ = std::fs::remove_file(&workloads);
    cleanup(&state, &journal, &config_path);
}

#[test]
fn supervisor_cli_reconcile_fault_after_restore_resumes_pending_adaptation_repair() {
    let (state, journal, config_path) = temp_paths("adaptation-fault-resume");
    let workloads = state.with_extension("workloads.json");
    write_empty_workloads(&workloads);
    restore_config_version(&config_path, 0, config(256)).unwrap();
    let store = ConfigStore::new(&config_path);
    let baseline = store.load().unwrap();
    let bundle = AdaptationBundle {
        schema_version: ADAPTATION_SCHEMA_VERSION,
        proposal_id: "p1".to_string(),
        operation_id: "op-adapt".to_string(),
        base_version: 0,
        workload_scope: "smollm2".to_string(),
        authorization: "test".to_string(),
        reversible: true,
        expiry_unix_ms: None,
        changes: vec![AdaptationChange {
            parameter: AdaptationParameter::PrefillBudgetTokens,
            from: 256,
            to: 128,
            min_value: 1,
            max_value: 4096,
            confidence_bps: 9_000,
            evidence_count: 6,
            stale: false,
            resource_delta_host_bytes: 0,
            resource_delta_vram_bytes: 0,
        }],
    };
    begin_adaptation_operation(&journal, &bundle, &baseline).unwrap();
    let outcome = ramforge_runtime::runtime_intel::execute_adaptation(
        &bundle,
        &store,
        &AdaptationSnapshot {
            host_budget_bytes: 10_000,
            host_used_bytes: 0,
            vram_budget_bytes: 0,
            vram_used_bytes: 0,
            decode_latency_ok: true,
            recovery_pending: false,
            min_confidence_bps: 6_000,
            min_evidence_count: 3,
        },
        false,
    )
    .unwrap();
    assert_eq!(outcome.state, AdaptationOutcomeState::Applied);
    assert_eq!(store.load().unwrap().version, 1);
    let faulted = ramforge()
        .args([
            "supervisor",
            "reconcile",
            "--config",
            config_path.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--repair",
            "--fault-at",
            "reconcile-after-config-restore",
            "--confirm",
            "--json",
        ])
        .output()
        .expect("faulted adaptation reconcile");
    assert_eq!(
        faulted.status.code(),
        Some(137),
        "{}",
        String::from_utf8_lossy(&faulted.stderr)
    );
    let restored = store.load().unwrap();
    assert_eq!(restored.config.max_prefill_tokens, 256);
    assert!(restored.version >= 2);
    let registry = GlobalOperationRegistry::from_journal(
        DurableJournal::open(&journal, DEFAULT_JOURNAL_CAPACITY)
            .unwrap()
            .records(),
    );
    assert!(registry.verify().is_empty());
    assert!(registry.active().iter().any(|operation| {
        operation.source == "reconcile"
            && operation.state == GlobalOperationState::Authorized
    }));

    let (output, value) = supervisor_run_config(
        &state,
        &journal,
        &workloads,
        &config_path,
        true,
    );
    assert!(output.status.success());
    let report = &value["snapshot"]["last_startup_reconciliation"];
    assert_eq!(report["consistent"], true, "{value}");
    assert_eq!(report["repaired"], true);
    assert_eq!(report["pending_adaptations"].as_array().unwrap().len(), 0);
    assert_eq!(report["missing_operation_versions"].as_array().unwrap().len(), 0);
    let registry = GlobalOperationRegistry::from_journal(
        DurableJournal::open(&journal, DEFAULT_JOURNAL_CAPACITY)
            .unwrap()
            .records(),
    );
    assert!(registry.verify().is_empty());
    assert!(registry.active().is_empty());
    assert_eq!(
        registry.get("op-adapt").unwrap().state,
        GlobalOperationState::Failed
    );
    assert_eq!(
        registry
            .operations
            .values()
            .filter(|operation| operation.source == "reconcile")
            .count(),
        1
    );
    let effective = store.load().unwrap();
    assert_eq!(effective.config.max_prefill_tokens, 256);
    let (_, second) = supervisor_run_config(
        &state,
        &journal,
        &workloads,
        &config_path,
        true,
    );
    assert_eq!(
        second["snapshot"]["last_startup_reconciliation"]["consistent"],
        true
    );
    assert_eq!(
        second["snapshot"]["last_startup_reconciliation"]["repaired"],
        false
    );
    assert_eq!(
        GlobalOperationRegistry::from_journal(
            DurableJournal::open(&journal, DEFAULT_JOURNAL_CAPACITY)
                .unwrap()
                .records()
        )
        .operations
        .values()
        .filter(|operation| operation.source == "reconcile")
        .count(),
        1
    );
    let _ = std::fs::remove_file(&workloads);
    cleanup(&state, &journal, &config_path);
}

#[test]
fn supervisor_cli_shutdown_running_workload_is_truthfully_unclean_and_does_not_lie() {
    let (state, journal, config_path) = temp_paths("shutdown-truthful");
    let mut snapshot = snapshot_with_workload(
        SupervisorState::Active,
        WorkloadState::Running,
        false,
        Vec::new(),
        false,
        2,
    );
    snapshot.journal_path = journal.to_string_lossy().to_string();
    save_snapshot(&state, &snapshot).unwrap();
    let mut writable = DurableJournal::open(&journal, DEFAULT_JOURNAL_CAPACITY).unwrap();
    writable
        .append(
            &snapshot.supervisor_id,
            JournalKind::SupervisorStarted,
            None,
            None,
            None,
            Some("active".to_string()),
            None,
        )
        .unwrap();
    writable
        .append(
            &snapshot.supervisor_id,
            JournalKind::WorkloadAdmitted,
            Some("w1".to_string()),
            None,
            None,
            Some("admitted".to_string()),
            None,
        )
        .unwrap();
    writable
        .append(
            &snapshot.supervisor_id,
            JournalKind::WorkloadIntent,
            Some("w1".to_string()),
            None,
            None,
            Some("started".to_string()),
            Some("durable intent".to_string()),
        )
        .unwrap();
    drop(writable);

    let invalid_timeout = ramforge()
        .args([
            "supervisor",
            "shutdown",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--drain-timeout-seconds",
            "0",
            "--confirm",
        ])
        .output()
        .expect("invalid timeout");
    assert!(!invalid_timeout.status.success());

    let shutdown = ramforge()
        .args([
            "supervisor",
            "shutdown",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--confirm",
            "--json",
        ])
        .output()
        .expect("shutdown running workload");
    assert!(
        shutdown.status.success(),
        "{}",
        String::from_utf8_lossy(&shutdown.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&shutdown.stdout).unwrap();
    assert_eq!(value["state"], "stopped");
    assert_eq!(value["clean_shutdown"], false, "{value}");
    assert_eq!(value["pending_recovery"][0], "w1");
    assert_eq!(value["shutdown_report"]["clean_shutdown"], false);
    assert_eq!(
        value["shutdown_report"]["recovery_required_workloads"][0],
        "w1"
    );
    assert_eq!(value["shutdown_report"]["deadline_exceeded"], false);
    assert_eq!(value["shutdown_report"]["child_processes"]["state"], "unavailable");
    assert_eq!(value["shutdown_report"]["resource_cleanup_ok"], false);
    assert!(value["shutdown_report"]["reasons"]
        .as_array()
        .unwrap()
        .iter()
        .any(|reason| reason.as_str().unwrap_or("").contains("in-flight running")));
    assert_eq!(
        value["workloads"][0]["state"],
        "recovery_required"
    );

    let records_before = DurableJournal::open(&journal, DEFAULT_JOURNAL_CAPACITY)
        .unwrap()
        .records()
        .len();
    let repeated = ramforge()
        .args([
            "supervisor",
            "shutdown",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--confirm",
            "--json",
        ])
        .output()
        .expect("repeated shutdown");
    assert!(repeated.status.success());
    let repeated: serde_json::Value = serde_json::from_slice(&repeated.stdout).unwrap();
    assert_eq!(repeated["clean_shutdown"], false);
    assert_eq!(repeated["shutdown_report"]["already_stopped"], true);
    let records_after = DurableJournal::open(&journal, DEFAULT_JOURNAL_CAPACITY)
        .unwrap()
        .records()
        .len();
    assert_eq!(records_before, records_after);
    let recovery_records = DurableJournal::open(&journal, DEFAULT_JOURNAL_CAPACITY)
        .unwrap()
        .records()
        .iter()
        .filter(|record| record.kind == JournalKind::WorkloadRecoveryRequired)
        .count();
    assert_eq!(recovery_records, 1);
    let shutdown_records = DurableJournal::open(&journal, DEFAULT_JOURNAL_CAPACITY)
        .unwrap()
        .records()
        .iter()
        .filter(|record| record.kind == JournalKind::SupervisorShutdown)
        .count();
    assert_eq!(shutdown_records, 1);

    let runtime_status = ramforge()
        .args([
            "supervisor",
            "runtime-status",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--config",
            config_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("runtime-status");
    assert!(runtime_status.status.success());
    let status: serde_json::Value = serde_json::from_slice(&runtime_status.stdout).unwrap();
    assert_eq!(status["shutdown"]["clean_shutdown"], false);
    assert_eq!(status["supervisor"]["state"], "stopped");
    assert!(status["shutdown"]["unresolved_workloads"]
        .as_array()
        .unwrap()
        .iter()
        .any(|id| id == "w1"));
    assert_eq!(
        status["shutdown"]["pending_recovery"][0],
        "w1"
    );
    assert!(status["startup_reconciliation"].is_null());
    cleanup(&state, &journal, &config_path);
}

#[test]
fn supervisor_cli_shutdown_requeues_admitted_work_with_opt_out_and_validates_timeout() {
    let (state, journal, config_path) = temp_paths("shutdown-requeue");
    let snapshot = snapshot_with_workload(
        SupervisorState::Active,
        WorkloadState::Admitted,
        false,
        Vec::new(),
        false,
        1,
    );
    save_snapshot(&state, &snapshot).unwrap();
    let shutdown = ramforge()
        .args([
            "supervisor",
            "shutdown",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--no-drain-workloads",
            "--confirm",
            "--json",
        ])
        .output()
        .expect("shutdown requeue");
    assert!(
        shutdown.status.success(),
        "{}",
        String::from_utf8_lossy(&shutdown.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&shutdown.stdout).unwrap();
    assert_eq!(value["clean_shutdown"], true, "{value}");
    assert_eq!(value["workloads"][0]["state"], "registered");
    assert_eq!(
        value["shutdown_report"]["drain_state"],
        "requeued_admitted"
    );
    assert_eq!(
        value["shutdown_report"]["requeued_workloads"][0],
        "w1"
    );
    cleanup(&state, &journal, &config_path);
}

#[test]
fn supervisor_shutdown_fault_before_drain_recovers_to_clean_on_retry() {
    let (state, journal, _config_path) = temp_paths("shutdown-fault-retry");
    let snapshot = SupervisorSnapshot {
        schema_version: SUPERVISOR_SCHEMA_VERSION,
        supervisor_id: "m1-shutdown-fault".to_string(),
        state: SupervisorState::Active,
        clean_shutdown: false,
        started_at_unix_ms: Some(1),
        last_heartbeat_unix_ms: Some(2),
        sequence: 1,
        generation: 0,
        policy: SupervisorPolicy::default(),
        workloads: Vec::new(),
        pending_recovery: Vec::new(),
        journal_path: journal.to_string_lossy().to_string(),
        last_gep_decision: None,
        admission_paused: false,
        active_session_id: "session-0".to_string(),
        session_generation: 0,
        configuration_version: 0,
        transition_phase: "idle".to_string(),
        config_path: None,
        last_startup_reconciliation: None,
        last_shutdown: None,
        limitations: Vec::new(),
    };
    save_snapshot(&state, &snapshot).unwrap();
    let faulted = ramforge()
        .args([
            "supervisor",
            "shutdown",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--fault-at",
            "shutdown-before-drain",
            "--confirm",
            "--json",
        ])
        .output()
        .expect("faulted shutdown");
    assert_eq!(faulted.status.code(), Some(137));
    let persisted: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&state).unwrap()).unwrap();
    assert_eq!(persisted["state"], "shutting_down");
    assert_eq!(persisted["clean_shutdown"], false);
    let retry = ramforge()
        .args([
            "supervisor",
            "shutdown",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--no-drain-workloads",
            "--confirm",
            "--json",
        ])
        .output()
        .expect("retry shutdown");
    assert!(
        retry.status.success(),
        "{}",
        String::from_utf8_lossy(&retry.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&retry.stdout).unwrap();
    assert_eq!(value["state"], "stopped");
    assert_eq!(value["clean_shutdown"], true, "{value}");
    assert_eq!(value["shutdown_report"]["clean_shutdown"], true);
    cleanup(&state, &journal, &_config_path);
}
