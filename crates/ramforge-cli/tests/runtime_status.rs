//! Runtime-status visibility across active/transition/recovery and stopped
//! supervisor states. Uses real snapshot/journal/config/feedback files.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use ramforge_runtime::runtime_intel::{
    restore_config_version, save_registry_snapshot, save_snapshot, AdaptationConfig, DurableJournal,
    FeedbackState, GlobalOperationRecord, GlobalOperationRegistry, GlobalOperationState,
    JournalKind, SupervisionVerdict, SupervisedWorkload, SupervisorPolicy, SupervisorSnapshot,
    SupervisorState, WorkloadState, DEFAULT_JOURNAL_CAPACITY, FEEDBACK_SCHEMA_VERSION,
    SUPERVISOR_SCHEMA_VERSION,
};

fn ramforge() -> Command {
    Command::new(env!("CARGO_BIN_EXE_ramforge"))
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ramforge-runtime-status-{name}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn workload(id: &str, state: WorkloadState, recovery_required: bool) -> SupervisedWorkload {
    SupervisedWorkload {
        workload_id: id.to_string(),
        workload_key: None,
        state,
        priority: 1,
        weight: 4,
        estimated_host_bytes: 4 * 1024 * 1024,
        estimated_vram_bytes: 8 * 1024 * 1024,
        execution: None,
        served_tokens: if state == WorkloadState::Completed { 42 } else { 0 },
        created_at_unix_ms: Some(1),
        admitted_at_unix_ms: Some(2),
        completed_at_unix_ms: (state == WorkloadState::Completed).then_some(3),
        last_reconciled_unix_ms: Some(3),
        outcome: None,
        error: None,
        recovery_required,
        attempts: 1,
        operation_id: Some("op-test".to_string()),
        parent_operation_id: None,
        output_exposed: state == WorkloadState::Completed,
        recovery_decision: recovery_required.then(|| "require-intervention".to_string()),
        provenance: None,
        parent_result_id: None,
    }
}

fn snapshot(
    state: SupervisorState,
    workloads: Vec<SupervisedWorkload>,
    pending_recovery: Vec<String>,
    admission_paused: bool,
    transition_phase: &str,
    clean_shutdown: bool,
    sequence: u64,
) -> SupervisorSnapshot {
    SupervisorSnapshot {
        schema_version: SUPERVISOR_SCHEMA_VERSION,
        supervisor_id: "runtime-status-test".to_string(),
        state,
        clean_shutdown,
        started_at_unix_ms: Some(1),
        last_heartbeat_unix_ms: Some(10),
        sequence,
        generation: 0,
        policy: SupervisorPolicy {
            host_budget_bytes: 512 * 1024 * 1024,
            vram_budget_bytes: 0,
            max_active_workloads: 2,
            max_queue: 16,
            weights: BTreeMap::new(),
            ..SupervisorPolicy::default()
        },
        workloads,
        pending_recovery,
        journal_path: "journal.jsonl".to_string(),
        last_gep_decision: None,
        admission_paused,
        active_session_id: "session-test".to_string(),
        session_generation: 2,
        configuration_version: 3,
        transition_phase: transition_phase.to_string(),
        config_path: None,
        last_startup_reconciliation: None,
        last_shutdown: None,
        limitations: vec![],
    }
}

fn assert_unsupported_status(value: &serde_json::Value) {
    for key in [
        "requests",
        "queue",
        "kv",
        "sequences",
        "gpu_vram",
        "residency",
        "estimator_and_prediction",
    ] {
        assert_eq!(value["unsupported_metrics"][key]["status"], "unsupported", "{key}");
        assert!(value["unsupported_metrics"][key]["source"].is_null(), "{key}");
        assert!(
            value["unsupported_metrics"][key]["reason"]
                .as_str()
                .is_some_and(|reason| !reason.is_empty()),
            "{key}"
        );
    }
    for key in [
        "requests",
        "queue",
        "kv",
        "gpu",
        "residency",
        "estimator",
        "sequences",
        "prediction",
    ] {
        assert!(value["live_metrics"][key].is_null(), "{key}");
    }
}

fn write_journal(path: &Path) {
    let mut journal = DurableJournal::open(path, DEFAULT_JOURNAL_CAPACITY).unwrap();
    let mut operation = GlobalOperationRecord::proposal(
        "op-test",
        "proposal-test",
        "runtime-config",
        ramforge_runtime::runtime_intel::unified::GlobalOperationKind::RecoveryIntervene,
        "runtime-status-test",
        journal.last_sequence() + 1,
        None,
    );
    journal
        .append(
            "runtime-status-test",
            JournalKind::OperationProposed,
            Some("runtime-config".to_string()),
            None,
            Some("op-test".to_string()),
            Some("proposed".to_string()),
            Some(serde_json::to_string(&operation).unwrap()),
        )
        .unwrap();
    operation
        .transition(
            GlobalOperationState::Selected,
            journal.last_sequence() + 1,
            Some(SupervisionVerdict::Admit),
            Some("test".to_string()),
            Some("selected".to_string()),
        )
        .unwrap();
    journal
        .append(
            "runtime-status-test",
            JournalKind::OperationArbitrated,
            Some("runtime-config".to_string()),
            None,
            Some("op-test".to_string()),
            Some("selected".to_string()),
            Some(serde_json::to_string(&operation).unwrap()),
        )
        .unwrap();
    let registry = GlobalOperationRegistry::from_journal(journal.records());
    save_registry_snapshot(path, &registry, journal.last_sequence()).unwrap();
}

#[test]
fn runtime_status_validates_active_draining_recovery_and_stopped_states() {
    let dir = temp_dir("states");
    let state = dir.join("state.json");
    let journal = dir.join("journal.jsonl");
    let config = dir.join("config.json");
    let feedback_path = dir.join("feedback.json");
    write_journal(&journal);
    restore_config_version(
        &config,
        3,
        AdaptationConfig {
            max_active: 4,
            max_batch_tokens: 512,
            max_prefill_tokens: 128,
            policy: "balanced".to_string(),
        },
    )
    .unwrap();
    let feedback = FeedbackState {
        schema_version: FEEDBACK_SCHEMA_VERSION,
        last_decision_unix_ms: Some(9),
        last_change_unix_ms: Some(9),
        consecutive_changes: 1,
        rollbacks: 1,
        active_configuration_version: Some(3),
        status: "rollback".to_string(),
    };
    feedback.save(&feedback_path).unwrap();

    save_snapshot(
        &state,
        &snapshot(
            SupervisorState::Active,
            vec![
                workload("w1", WorkloadState::Completed, false),
                workload("w2", WorkloadState::RecoveryRequired, true),
            ],
            vec!["w2".to_string()],
            true,
            "draining",
            false,
            4,
        ),
    )
    .unwrap();
    let output = ramforge()
        .args([
            "supervisor",
            "runtime-status",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--feedback-state",
            feedback_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("runtime-status active");
    assert!(
        output.status.success(),
        "runtime-status failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(value["supervisor"]["state"], "active");
    assert_eq!(value["supervisor"]["clean_shutdown"], false);
    assert_eq!(value["health"]["healthy"], false);
    assert_eq!(value["health"]["recovery_required"], true);
    assert_eq!(value["health"]["journal_degraded"], false);
    assert_eq!(value["journal_health"]["records"], 2);
    assert_eq!(value["session"]["active_session_id"], "session-test");
    assert_eq!(value["session"]["session_generation"], 2);
    assert_eq!(value["session"]["configuration_version"], 3);
    assert_eq!(value["session"]["admission_paused"], true);
    assert_eq!(value["session"]["transition_phase"], "draining");
    assert_eq!(value["session"]["pending_recovery"][0], "w2");
    assert_eq!(value["workload_states"]["completed"], 1);
    assert_eq!(value["workload_states"]["recovery-required"], 1);
    assert_eq!(value["workloads"][0]["semantics"], "persisted");
    assert_eq!(value["workloads"][0]["served_tokens_units"], "tokens");
    assert_eq!(value["workloads"][1]["recovery_required"], true);
    assert_eq!(value["logical_reservations"][0]["semantics"], "logical_estimate");
    assert_eq!(value["logical_reservations"][0]["units"], "bytes");
    assert_eq!(value["active_configuration"]["version"], 3);
    assert_eq!(value["operation_registry"]["snapshot_generation"], 1);
    assert_eq!(value["operation_registry"]["operations"], 1);
    assert_eq!(value["operation_registry"]["active_operations"], 1);
    assert_eq!(value["operation_registry"]["operation_states"]["selected"], 1);
    assert!(value["operation_registry"]["problems"].as_array().unwrap().is_empty());
    assert_eq!(value["feedback"]["status"], "rollback");
    assert_eq!(value["feedback"]["rollbacks"], 1);
    assert_eq!(value["system_memory"]["source"], "procfs:/proc/meminfo");
    assert_eq!(value["system_memory"]["scope"], "host");
    assert_eq!(value["system_memory"]["units"], "bytes");
    assert_eq!(value["system_memory"]["semantics"], "observed");
    assert_eq!(value["metric_provenance"]["host_memory"]["semantics"], "observed");
    assert_eq!(value["metric_provenance"]["feedback"]["semantics"], "persisted");
    assert_eq!(value["metric_provenance"]["workload_resources"]["semantics"], "logical_estimate");
    assert_unsupported_status(&value);

    // Clean shutdown state with no workloads and no feedback file: persisted
    // sections are empty and unsupported sections remain explicitly null.
    save_snapshot(
        &state,
        &snapshot(
            SupervisorState::Stopped,
            vec![],
            vec![],
            false,
            "idle",
            true,
            5,
        ),
    )
    .unwrap();
    let output = ramforge()
        .args([
            "supervisor",
            "runtime-status",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("runtime-status stopped");
    assert!(output.status.success());
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(value["supervisor"]["state"], "stopped");
    assert_eq!(value["supervisor"]["clean_shutdown"], true);
    assert_eq!(value["session"]["transition_phase"], "idle");
    assert_eq!(value["session"]["admission_paused"], false);
    assert!(value["workload_states"].as_object().unwrap().is_empty());
    assert!(value["workloads"].as_array().unwrap().is_empty());
    assert!(value["feedback"].is_null());
    assert_eq!(value["metric_provenance"]["feedback"]["semantics"], "unsupported");
    assert_unsupported_status(&value);

    let human = ramforge()
        .args([
            "supervisor",
            "runtime-status",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
        ])
        .output()
        .expect("runtime-status human");
    assert!(human.status.success());
    let text = String::from_utf8_lossy(&human.stdout);
    assert!(text.contains("runtime:"), "{text}");
    assert!(text.contains("session:"), "{text}");
    assert!(text.contains("config:"), "{text}");
    assert!(text.contains("journal:"), "{text}");
    assert!(text.contains("registry:"), "{text}");
    assert!(text.contains("feedback: unavailable"), "{text}");
    assert!(text.contains("memory: host_total_bytes="), "{text}");
    assert!(text.contains("live metrics: unsupported"), "{text}");
    let _ = std::fs::remove_dir_all(&dir);
}
