//! Soak verifier diagnostics and integrity checks (synthetic manifest/report
//! fixtures; real-model soak commands are covered separately).

use std::path::{Path, PathBuf};
use std::process::Command;

fn ramforge() -> Command {
    Command::new(env!("CARGO_BIN_EXE_ramforge"))
}

fn experiment_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ramforge-soak-verify-{name}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_manifest(dir: &Path, target_seconds: u64, wall_seconds: u64, report: Option<&serde_json::Value>) -> PathBuf {
    let now = 1_800_000_000_000u64;
    let report_path = dir.join("report.json");
    if let Some(report) = report {
        std::fs::write(&report_path, serde_json::to_vec_pretty(report).unwrap()).unwrap();
    } else {
        std::fs::write(&report_path, b"").unwrap();
    }
    let manifest = serde_json::json!({
        "schema_version": 2,
        "experiment_id": dir.file_name().unwrap().to_string_lossy(),
        "status": "exited",
        "model": "/models/qwen2.5-1.5b.gguf",
        "requests_json": "docs/handoff/R10_17C4_SOAK_WORKLOAD.json",
        "runtime_config": null,
        "host_budget": "768MiB",
        "max_active": 4,
        "context": 1024,
        "batch": 512,
        "ubatch": 512,
        "max_tokens": 512,
        "target_seconds": target_seconds,
        "started_unix_ms": now.saturating_sub(wall_seconds.saturating_mul(1000)),
        "stopped_unix_ms": now,
        "pid": 9_999_999u32,
        "monitor_pid": null,
        "monitor_interval_seconds": 60,
        "drain_grace_seconds": 300,
        "last_checkpoint_sequence": 1,
        "command": ["schedule", "continuous"],
        "report_path": report_path.to_string_lossy(),
        "stderr_path": dir.join("stderr.log").to_string_lossy(),
    });
    let manifest_path = dir.join("manifest.json");
    std::fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
    manifest_path
}

#[test]
fn premature_finite_workload_fails_verification_with_diagnostics() {
    let dir = experiment_dir("premature");
    let report = serde_json::json!({
        "state": "completed",
        "drained": false,
        "duration_reached": false,
        "target_duration_ms": null,
        "replenished_requests": 0,
        "session_error": null,
        "totals": {
            "wall_ns": 1_620_000_000_000u64,
            "submitted": 256,
            "completed": 256,
            "failed": 0,
            "rejected": 0,
            "cancelled": 0
        },
        "reconciliation": {
            "ledger_active_bytes": 0,
            "sequences_remaining": 0
        }
    });
    write_manifest(&dir, 5400, 1620, Some(&report));
    let output = ramforge()
        .args(["soak", "verify", dir.to_str().unwrap(), "--json"])
        .output()
        .expect("run soak verify");
    assert!(!output.status.success(), "premature run must not verify");
    let verify: serde_json::Value = serde_json::from_slice(&output.stdout).expect("verify JSON");
    assert_eq!(verify["passed"], false);
    assert_eq!(verify["duration_ok"], false);
    assert_eq!(verify["integrity_ok"], false);
    assert_eq!(verify["report_duration_seconds"], 1620);
    assert_eq!(verify["duration_shortfall_seconds"], 5400 - 1620);
    let reasons = verify["reasons"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|value| value.as_str())
        .collect::<Vec<_>>();
    for reason in [
        "duration_shortfall",
        "duration_not_reached_flag",
        "workload_not_drained",
        "workload_target_not_enforced",
    ] {
        assert!(reasons.contains(&reason), "missing reason {reason}: {reasons:?}");
    }
    let persisted: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("verify.json")).unwrap()).unwrap();
    assert_eq!(persisted["passed"], false);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn missing_report_from_killed_child_fails_verification_explicitly() {
    let dir = experiment_dir("missing-report");
    write_manifest(&dir, 5400, 30, None);
    let output = ramforge()
        .args(["soak", "verify", dir.to_str().unwrap(), "--json"])
        .output()
        .expect("run soak verify");
    assert!(!output.status.success());
    let verify: serde_json::Value = serde_json::from_slice(&output.stdout).expect("verify JSON");
    assert_eq!(verify["passed"], false);
    assert_eq!(verify["report_present"], false);
    assert_eq!(verify["duration_ok"], false);
    assert_eq!(verify["integrity_ok"], false);
    assert!(verify["reasons"]
        .as_array()
        .unwrap()
        .iter()
        .any(|value| value == "report_missing_or_empty"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn genuine_duration_soak_with_clean_drain_passes_verification() {
    let dir = experiment_dir("passing");
    let target_ms = 5400u64 * 1000;
    let wall_ns = 5_401_000_000_000u64;
    let report = serde_json::json!({
        "state": "completed",
        "drained": true,
        "duration_reached": true,
        "target_duration_ms": target_ms,
        "replenished_requests": 644,
        "session_error": null,
        "totals": {
            "wall_ns": wall_ns,
            "submitted": 900,
            "completed": 900,
            "failed": 0,
            "rejected": 0,
            "cancelled": 0
        },
        "reconciliation": {
            "ledger_active_bytes": 0,
            "sequences_remaining": 0
        }
    });
    write_manifest(&dir, 5400, 5401, Some(&report));
    let output = ramforge()
        .args(["soak", "verify", dir.to_str().unwrap(), "--json"])
        .output()
        .expect("run soak verify");
    assert!(
        output.status.success(),
        "valid soak failed: {}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let verify: serde_json::Value = serde_json::from_slice(&output.stdout).expect("verify JSON");
    assert_eq!(verify["passed"], true);
    assert_eq!(verify["duration_ok"], true);
    assert_eq!(verify["integrity_ok"], true);
    assert_eq!(verify["report_duration_seconds"], 5401);
    assert_eq!(verify["replenished_requests"], 644);
    assert!(verify["reasons"].as_array().unwrap().is_empty());
    assert_eq!(verify["duration_shortfall_seconds"], serde_json::Value::Null);
    assert!(dir.join("verify.json").exists());
    let _ = std::fs::remove_dir_all(&dir);
}
