//! Real R7-R9 CLI tests. Require local GGUF/native libraries.
//!
//! `FORGE_TEST_MODEL=/path/model.gguf cargo test -p ramforge-cli --test runtime_real -- --ignored`

use std::process::Command;

fn model() -> String {
    std::env::var("FORGE_TEST_MODEL").expect("FORGE_TEST_MODEL must point to a GGUF")
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn scheduler_runs_independent_requests_in_batches() {
    let path =
        std::env::temp_dir().join(format!("ramforge-r7-requests-{}.json", std::process::id()));
    std::fs::write(
        &path,
        r#"[
          {"prompt":"The capital of France is","max_tokens":2,"temperature":0.0,"seed":1},
          {"prompt":"Name three primary colors:","max_tokens":3,"temperature":0.0,"seed":2},
          {"prompt":"2 + 2 =","max_tokens":2,"temperature":0.0,"seed":3}
        ]"#,
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "schedule",
            "run",
            &model(),
            "--context",
            "512",
            "--batch",
            "512",
            "--ubatch",
            "512",
            "--requests-json",
            path.to_str().unwrap(),
            "--max-batch-requests",
            "3",
            "--json",
        ])
        .output()
        .expect("run scheduler");
    let _ = std::fs::remove_file(path);
    assert!(
        output.status.success(),
        "scheduler failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["run"]["completed"], 3);
    assert_eq!(report["run"]["failed"], 0);
    assert_eq!(report["run"]["batches"], 1);
    assert_eq!(report["batch_request_ids"][0].as_array().unwrap().len(), 3);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn bounded_io_pipeline_reads_requested_bytes() {
    let output = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "io",
            "bench",
            &model(),
            "--bytes",
            "1MiB",
            "--chunk",
            "64KiB",
            "--queue",
            "2",
            "--iterations",
            "1",
            "--json",
        ])
        .output()
        .expect("run io bench");
    assert!(
        output.status.success(),
        "io bench failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["logical_bytes"], 1_048_576u64);
    assert_eq!(report["short_reads"], 0);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn streaming_plan_distinguishes_controlled_and_os_paths() {
    let output = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "io",
            "streaming",
            &model(),
            "--ram",
            "8GiB",
            "--vram",
            "4GiB",
            "--context",
            "512",
            "--chunk",
            "1MiB",
            "--queue",
            "2",
            "--json",
        ])
        .output()
        .expect("run io streaming");
    assert!(
        output.status.success(),
        "io streaming failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        report["plan"]["access_mechanism"],
        "controlled_layer_streaming"
    );
    assert_eq!(report["plan"]["policy"], "sequential-layer");
    let mechanisms = report["access_mechanisms"].as_array().unwrap();
    let mmap = mechanisms
        .iter()
        .find(|mechanism| mechanism["mechanism"] == "memory_mapped_file")
        .unwrap();
    assert_eq!(mmap["controlled"], false);
    let streaming = mechanisms
        .iter()
        .find(|mechanism| mechanism["mechanism"] == "controlled_layer_streaming")
        .unwrap();
    assert_eq!(streaming["controlled"], true);
    let weights = report["movement"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["resource"] == "weights")
        .unwrap();
    assert_eq!(weights["during_execution"], "unsupported");
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn overlap_pipeline_reports_bounded_pipelined_buffers() {
    let output = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "io",
            "overlap",
            &model(),
            "--bytes",
            "1MiB",
            "--chunk",
            "64KiB",
            "--queue",
            "2",
            "--consumer-passes",
            "1",
            "--json",
        ])
        .output()
        .expect("run io overlap");
    assert!(
        output.status.success(),
        "io overlap failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["serial_first"]["logical_bytes"], 1_048_576u64);
    assert_eq!(report["pipelined"]["logical_bytes"], 1_048_576u64);
    assert_eq!(report["pipelined"]["cancelled"], false);
    assert_eq!(report["pipelined"]["short_reads"], 0);
    let peak = report["pipelined"]["peak_inflight_bytes"].as_u64().unwrap();
    assert_eq!(peak, 65_536 * 3);
    assert!(report["pipelined"]["buffers_allocated"].as_u64().unwrap() <= 6);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn legacy_out_of_core_run_writes_streaming_evidence() {
    let evidence_path =
        std::env::temp_dir().join(format!("ramforge-r9-evidence-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&evidence_path);
    let output = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "run",
            &model(),
            "--backend",
            "legacy",
            "--ram",
            "384MiB",
            "--prompt",
            "2 + 2 =",
            "--max-tokens",
            "1",
            "--streaming-evidence",
            evidence_path.to_str().unwrap(),
        ])
        .output()
        .expect("run legacy out-of-core");
    assert!(
        output.status.success(),
        "legacy run failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = std::fs::read_to_string(&evidence_path).expect("streaming evidence file");
    let evidence: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(evidence["schema_version"], 2);
    assert_eq!(evidence["backend"], "legacy-cpu");
    assert_eq!(evidence["evidence_class"], "direct_observed");
    assert_eq!(
        evidence["read_accounting"],
        "generation_logical_and_process_physical"
    );
    assert!(evidence["conditions"].is_object());
    assert!(evidence["hardware_fingerprint"].as_str().unwrap().len() > 0);
    let model_bytes = evidence["model_bytes"].as_u64().unwrap();
    let budget = evidence["ram_budget_bytes"].as_u64().unwrap();
    assert!(model_bytes > budget, "test model must exceed 384 MiB");
    let peak = evidence["managed_peak_bytes"].as_u64().unwrap();
    assert!(
        peak <= budget,
        "managed peak {peak} exceeded budget {budget}"
    );
    assert!(evidence["logical_bytes_read"].as_u64().unwrap() > model_bytes);
    assert!(evidence["output_text"].as_str().unwrap().len() > 0);
    let _ = std::fs::remove_file(evidence_path);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn shadow_plan_is_unexecuted_and_bounded() {
    let output = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "orchestrate",
            "shadow",
            &model(),
            "--ram",
            "512MiB",
            "--vram",
            "4GiB",
            "--context",
            "512",
            "--sequences",
            "2",
            "--max-tokens",
            "8",
            "--backend",
            "legacy",
            "--json",
        ])
        .output()
        .expect("run shadow plan");
    assert!(
        output.status.success(),
        "shadow plan failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let plan: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(plan["executed"], false);
    assert_eq!(plan["observation"]["measured"], false);
    assert!(plan["candidates"].as_array().unwrap().len() <= 64);
    if let Some(selected) = plan["selected"].as_object() {
        for reservation in selected["reservations"].as_array().unwrap() {
            assert!(reservation["id"]
                .as_str()
                .unwrap()
                .starts_with("shadow-res-"));
        }
    }
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn shadow_plan_persists_evidence_without_execution() {
    let store = std::env::temp_dir().join(format!(
        "ramforge-r10-shadow-{}.json",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&store);
    let output = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "orchestrate",
            "shadow",
            &model(),
            "--ram",
            "512MiB",
            "--context",
            "512",
            "--sequences",
            "1",
            "--max-tokens",
            "1",
            "--backend",
            "legacy",
            "--performance-profile",
            store.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run persisted shadow plan");
    assert!(
        output.status.success(),
        "shadow plan failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = std::fs::read_to_string(&store).expect("profile store");
    let parsed: serde_json::Value = serde_json::from_str(&text).unwrap();
    let plans = parsed["runtime"]["shadow_plans"].as_array().unwrap();
    assert_eq!(plans.len(), 1);
    assert_eq!(plans[0]["plan"]["executed"], false);
    let _ = std::fs::remove_file(store);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn overlap_model_proves_real_compute_read_overlap() {
    let output = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "io",
            "overlap-model",
            &model(),
            "--ram",
            "1GiB",
            "--prompt",
            "Hello",
            "--json",
        ])
        .output()
        .expect("run real-model overlap");
    assert!(
        output.status.success(),
        "overlap model failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["outputs_match"], true);
    assert!(report["hidden_max_abs_diff"].as_f64().unwrap() <= 1e-5);
    assert!(report["overlapped"]["prefetched_layers"].as_u64().unwrap() > 0);
    assert!(report["overlapped"]["overlapped_windows"].as_u64().unwrap() > 0);
    assert!(report["overlapped"]["overlap_ns"].as_u64().unwrap() > 0);
    assert_eq!(report["overlap_observed"], true);
    assert!(report["serial_read_bytes"].as_u64().unwrap() > 0);
    assert!(report["overlapped_read_bytes"].as_u64().unwrap() > 0);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn continuous_session_admits_arrival_during_active_decode() {
    let path = std::env::temp_dir().join(format!(
        "ramforge-continuous-{}.json",
        std::process::id()
    ));
    std::fs::write(
        &path,
        r#"[
          {"prompt":"The capital of France is","max_tokens":16,"arrival_iteration":0,"seed":1},
          {"prompt":"Name three primary colors:","max_tokens":8,"arrival_iteration":2,"seed":2}
        ]"#,
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "schedule",
            "continuous",
            &model(),
            "--context",
            "512",
            "--batch",
            "512",
            "--ubatch",
            "512",
            "--max-active",
            "2",
            "--max-tokens",
            "16",
            "--host-budget",
            "512MiB",
            "--headroom",
            "32MiB",
            "--requests-json",
            path.to_str().unwrap(),
            "--confirm",
            "--json",
        ])
        .output()
        .expect("run continuous session");
    let _ = std::fs::remove_file(path);
    assert!(
        output.status.success(),
        "continuous session failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["state"], "completed");
    assert_eq!(report["gep"]["feasible"], true);
    assert_eq!(report["gep"]["abstained"], false);
    assert!(report["gep"]["selected_candidate"].as_str().is_some());
    assert!(!report["gep"]["plan_id"].as_str().unwrap().is_empty());
    assert_eq!(report["reconciliation"]["status"], "reconciled");
    assert_eq!(report["reconciliation"]["ledger_active_bytes"], 0);
    assert_eq!(report["reconciliation"]["sequences_remaining"], 0);
    let outcomes = report["outcomes"].as_array().unwrap();
    assert_eq!(outcomes.len(), 2);
    let first = outcomes
        .iter()
        .find(|outcome| outcome["request_id"] == 1)
        .unwrap();
    let second = outcomes
        .iter()
        .find(|outcome| outcome["request_id"] == 2)
        .unwrap();
    assert_eq!(first["state"], "completed");
    assert_eq!(second["state"], "completed");
    assert_eq!(second["admitted_iteration"], 2);
    assert_eq!(first["generated_tokens"].as_array().unwrap().len(), 16);
    assert_eq!(second["generated_tokens"].as_array().unwrap().len(), 8);
    assert_ne!(first["generated_tokens"], second["generated_tokens"]);
    assert!(first["text"].as_str().is_some_and(|text| !text.is_empty()));
    assert!(second["text"].as_str().is_some_and(|text| !text.is_empty()));
    let boundary = report["iterations"]
        .as_array()
        .unwrap()
        .iter()
        .find(|iteration| iteration["iteration"] == 2)
        .unwrap();
    assert_eq!(boundary["admitted"][0], 2);
    assert!(boundary["decoding"].as_u64().unwrap() >= 1);
    let transitions = report["transitions"].as_array().unwrap();
    assert!(transitions
        .iter()
        .any(|transition| transition["to"] == "executing"));
    assert!(transitions
        .iter()
        .any(|transition| transition["to"] == "completed"));
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn continuous_session_cancellation_does_not_corrupt_siblings() {
    let path = std::env::temp_dir().join(format!(
        "ramforge-continuous-cancel-{}.json",
        std::process::id()
    ));
    std::fs::write(
        &path,
        r#"[
          {"prompt":"The capital of France is","max_tokens":32,"arrival_iteration":0,"cancel_iteration":2,"seed":1},
          {"prompt":"Name three primary colors:","max_tokens":4,"arrival_iteration":0,"seed":2}
        ]"#,
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "schedule",
            "continuous",
            &model(),
            "--context",
            "512",
            "--batch",
            "512",
            "--ubatch",
            "512",
            "--max-active",
            "2",
            "--max-tokens",
            "32",
            "--host-budget",
            "512MiB",
            "--headroom",
            "32MiB",
            "--requests-json",
            path.to_str().unwrap(),
            "--confirm",
            "--json",
        ])
        .output()
        .expect("run continuous cancellation");
    let _ = std::fs::remove_file(path);
    assert!(
        output.status.success(),
        "continuous cancellation failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let outcomes = report["outcomes"].as_array().unwrap();
    let cancelled = outcomes
        .iter()
        .find(|outcome| outcome["request_id"] == 1)
        .unwrap();
    let sibling = outcomes
        .iter()
        .find(|outcome| outcome["request_id"] == 2)
        .unwrap();
    assert_eq!(cancelled["state"], "cancelled");
    assert_eq!(sibling["state"], "completed");
    assert_eq!(sibling["generated_tokens"].as_array().unwrap().len(), 4);
    assert_eq!(report["reconciliation"]["ledger_active_bytes"], 0);
    assert_eq!(report["reconciliation"]["sequences_remaining"], 0);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn optimization_cycle_predicts_compares_and_promotes_or_rejects() {
    let requests = std::env::temp_dir().join(format!(
        "ramforge-r105-requests-{}.json",
        std::process::id()
    ));
    let store = std::env::temp_dir().join(format!(
        "ramforge-r105-store-{}.json",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&store);
    let long_prompt = "In the history of computing, reliable systems require careful attention to memory, scheduling, and failure handling. ".repeat(8);
    let value = serde_json::json!([
        {"prompt": long_prompt, "max_tokens": 4, "arrival_iteration": 0, "seed": 1}
    ]);
    std::fs::write(&requests, serde_json::to_vec(&value).unwrap()).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "optimize-continuous",
            "cycle",
            &model(),
            "--context",
            "512",
            "--batch",
            "512",
            "--ubatch",
            "512",
            "--max-active",
            "1",
            "--max-tokens",
            "4",
            "--trials",
            "2",
            "--baseline-prefill",
            "16",
            "--candidate-prefill",
            "64",
            "--requests-json",
            requests.to_str().unwrap(),
            "--host-budget",
            "512MiB",
            "--headroom",
            "32MiB",
            "--performance-profile",
            store.to_str().unwrap(),
            "--confirm",
            "--json",
        ])
        .output()
        .expect("run optimization cycle");
    assert!(
        output.status.success(),
        "optimization cycle failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let experiment: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(matches!(
        experiment["decision"].as_str(),
        Some("promote" | "reject" | "abstain")
    ));
    assert_eq!(experiment["baseline"]["trials"], 2);
    assert_eq!(experiment["candidate"]["trials"], 2);
    assert!(!experiment["prediction"].as_array().unwrap().is_empty());
    assert!(experiment["quality"]["prompts"].as_u64().unwrap() >= 1);
    let stored: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&store).unwrap()).unwrap();
    assert_eq!(
        stored["optimization"]["experiments"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    if experiment["decision"] == "promote" {
        let promoted = &stored["optimization"]["promoted"];
        assert_eq!(promoted["max_prefill_tokens"], 64);
        let run = Command::new(env!("CARGO_BIN_EXE_ramforge"))
            .args([
                "schedule",
                "continuous",
                &model(),
                "--context",
                "512",
                "--batch",
                "512",
                "--ubatch",
                "512",
                "--max-active",
                "1",
                "--max-tokens",
                "4",
                "--max-prefill-tokens",
                "16",
                "--host-budget",
                "512MiB",
                "--headroom",
                "32MiB",
                "--requests-json",
                requests.to_str().unwrap(),
                "--performance-profile",
                store.to_str().unwrap(),
                "--use-promoted",
                "--confirm",
                "--json",
            ])
            .output()
            .expect("run promoted continuous session");
        assert!(
            run.status.success(),
            "promoted run failed: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&run.stdout).unwrap();
        assert_eq!(
            report["config"]["max_prefill_tokens_per_iteration"],
            64
        );
    }
    let _ = std::fs::remove_file(&requests);
    let _ = std::fs::remove_file(store);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn interaction_experiment_evaluates_multiple_dimensions() {
    let requests = std::env::temp_dir().join(format!(
        "ramforge-r106-interaction-{}.json",
        std::process::id()
    ));
    let store = std::env::temp_dir().join(format!(
        "ramforge-r106-interaction-store-{}.json",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&store);
    std::fs::write(
        &requests,
        r#"[
          {"prompt":"The capital of France is","max_tokens":4,"arrival_iteration":0,"seed":1},
          {"prompt":"Name three primary colors:","max_tokens":4,"arrival_iteration":1,"seed":2}
        ]"#,
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "optimize-continuous",
            "interaction",
            &model(),
            "--context",
            "512",
            "--batch",
            "512",
            "--ubatch",
            "512",
            "--baseline-active",
            "1",
            "--candidate-active",
            "2",
            "--baseline-prefill",
            "8",
            "--candidate-prefill",
            "32",
            "--max-batch-tokens",
            "512",
            "--max-tokens",
            "4",
            "--trials",
            "2",
            "--requests-json",
            requests.to_str().unwrap(),
            "--host-budget",
            "512MiB",
            "--headroom",
            "32MiB",
            "--performance-profile",
            store.to_str().unwrap(),
            "--confirm",
            "--json",
        ])
        .output()
        .expect("run interaction experiment");
    let _ = std::fs::remove_file(requests);
    assert!(
        output.status.success(),
        "interaction experiment failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let experiment: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(matches!(
        experiment["decision"].as_str(),
        Some("promote" | "reject" | "abstain")
    ));
    assert!(experiment["interaction"].is_object());
    assert!(experiment["interaction"]["detected"].is_boolean());
    assert!(experiment["changes"].as_array().unwrap().len() >= 2);
    assert!(experiment["components"].as_array().unwrap().len() >= 2);
    let stored: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&store).unwrap()).unwrap();
    assert_eq!(
        stored["optimization"]["experiments"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let _ = std::fs::remove_file(store);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn promoted_configuration_does_not_leak_to_another_workload() {
    let workload_b = std::env::temp_dir().join(format!(
        "ramforge-r107-scope-b-{}.json",
        std::process::id()
    ));
    let store = std::env::temp_dir().join(format!(
        "ramforge-r107-scope-store-{}.json",
        std::process::id()
    ));
    std::fs::write(
        &workload_b,
        serde_json::to_vec(&serde_json::json!([
            {"prompt": "Name three primary colors:", "max_tokens": 4, "arrival_iteration": 0, "seed": 2}
        ]))
        .unwrap(),
    )
    .unwrap();
    let fixture = serde_json::json!({
        "schema_version": 4,
        "records": [],
        "optimization": {
            "schema_version": 1,
            "experiments": [],
            "promoted": {
                "schema_version": 1,
                "experiment_id": "fixture",
                "workload_key": {
                    "execution_mode": "continuous",
                    "max_active": 1,
                    "max_batch_tokens": 512,
                    "max_prefill_tokens": 128,
                    "policy": "balanced",
                    "arrival_pattern": "scheduled",
                    "max_tokens": 4,
                    "prompt_tokens": 1
                },
                "max_active": 1,
                "max_batch_tokens": 512,
                "max_prefill_tokens": 128,
                "policy": "balanced",
                "promoted_at_unix_ms": 1,
                "quality_status": "exactvalidated"
            }
        }
    });
    std::fs::write(&store, serde_json::to_vec(&fixture).unwrap()).unwrap();
    let reused = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "schedule",
            "continuous",
            &model(),
            "--context",
            "512",
            "--batch",
            "512",
            "--ubatch",
            "512",
            "--max-active",
            "1",
            "--max-tokens",
            "4",
            "--max-prefill-tokens",
            "16",
            "--host-budget",
            "512MiB",
            "--headroom",
            "32MiB",
            "--requests-json",
            workload_b.to_str().unwrap(),
            "--performance-profile",
            store.to_str().unwrap(),
            "--use-promoted",
            "--confirm",
        ])
        .output()
        .expect("attempt incompatible promoted reuse");
    assert!(!reused.status.success());
    assert!(String::from_utf8_lossy(&reused.stderr).contains("different workload"));
    let _ = std::fs::remove_file(workload_b);
    let _ = std::fs::remove_file(store);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn rollback_restores_and_verifies_the_parent_configuration() {
    let requests = std::env::temp_dir().join(format!(
        "ramforge-r107-rollback-{}.json",
        std::process::id()
    ));
    let store = std::env::temp_dir().join(format!(
        "ramforge-r107-rollback-store-{}.json",
        std::process::id()
    ));
    let long_prompt = "In the history of computing, reliable systems require careful attention to memory, scheduling, and failure handling. ".repeat(4);
    let value = serde_json::json!([
        {"prompt": long_prompt, "max_tokens": 4, "arrival_iteration": 0, "seed": 1}
    ]);
    std::fs::write(&requests, serde_json::to_vec(&value).unwrap()).unwrap();
    let fixture = serde_json::json!({
        "schema_version": 4,
        "records": [],
        "optimization": {
            "schema_version": 1,
            "experiments": [],
            "promoted": {
                "schema_version": 1,
                "experiment_id": "fixture",
                "max_active": 1,
                "max_batch_tokens": 512,
                "max_prefill_tokens": 128,
                "policy": "balanced",
                "promoted_at_unix_ms": 1,
                "quality_status": "exactvalidated"
            },
            "versions": [
                {
                    "version_id": "cfg-baseline-fixture",
                    "parent_version": null,
                    "config": {"max_active": 1, "max_batch_tokens": 512, "max_prefill_tokens": 16, "policy": "balanced"},
                    "status": "superseded",
                    "experiment_ids": ["fixture"],
                    "quality_status": "exactvalidated",
                    "throughput_tps": 1.0,
                    "time_to_first_token_ns": 1,
                    "completion_ns_p95": 1,
                    "created_at_unix_ms": 1,
                    "rationale": "fixture baseline"
                },
                {
                    "version_id": "cfg-candidate-fixture",
                    "parent_version": "cfg-baseline-fixture",
                    "config": {"max_active": 1, "max_batch_tokens": 512, "max_prefill_tokens": 128, "policy": "balanced"},
                    "status": "promoted",
                    "experiment_ids": ["fixture"],
                    "quality_status": "exactvalidated",
                    "throughput_tps": 2.0,
                    "time_to_first_token_ns": 1,
                    "completion_ns_p95": 1,
                    "created_at_unix_ms": 2,
                    "rationale": "fixture candidate"
                }
            ],
            "active_version": "cfg-candidate-fixture"
        }
    });
    std::fs::write(&store, serde_json::to_vec(&fixture).unwrap()).unwrap();
    let rollback = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "optimize-continuous",
            "rollback",
            &model(),
            "--context",
            "512",
            "--batch",
            "512",
            "--ubatch",
            "512",
            "--max-tokens",
            "4",
            "--requests-json",
            requests.to_str().unwrap(),
            "--host-budget",
            "512MiB",
            "--headroom",
            "32MiB",
            "--performance-profile",
            store.to_str().unwrap(),
            "--reason",
            "test regression recovery",
            "--confirm",
            "--json",
        ])
        .output()
        .expect("run rollback");
    let _ = std::fs::remove_file(requests);
    assert!(
        rollback.status.success(),
        "rollback failed: {}",
        String::from_utf8_lossy(&rollback.stderr)
    );
    let record: serde_json::Value = serde_json::from_slice(&rollback.stdout).unwrap();
    assert_eq!(record["state"], "verified");
    assert_eq!(record["verified"], true);
    assert_eq!(record["observed_config"]["max_prefill_tokens"], 16);
    let _ = std::fs::remove_file(store);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn supervisor_persists_runs_and_recovers_interrupted_work() {
    let requests = std::env::temp_dir().join(format!(
        "ramforge-r108-requests-{}.json",
        std::process::id()
    ));
    let workloads = std::env::temp_dir().join(format!(
        "ramforge-r108-workloads-{}.json",
        std::process::id()
    ));
    let state = std::env::temp_dir().join(format!(
        "ramforge-r108-state-{}.json",
        std::process::id()
    ));
    let journal = std::env::temp_dir().join(format!(
        "ramforge-r108-journal-{}.jsonl",
        std::process::id()
    ));
    let interrupt_state = std::env::temp_dir().join(format!(
        "ramforge-r108-int-state-{}.json",
        std::process::id()
    ));
    let interrupt_journal = std::env::temp_dir().join(format!(
        "ramforge-r108-int-journal-{}.jsonl",
        std::process::id()
    ));
    for path in [&state, &journal, &interrupt_state, &interrupt_journal] {
        let _ = std::fs::remove_file(path);
    }
    std::fs::write(
        &requests,
        r#"[{"prompt":"Name three primary colors:","max_tokens":2,"arrival_iteration":0,"seed":1}]"#,
    )
    .unwrap();
    let workload = serde_json::json!([
        {
            "workload_id": "w1",
            "model_path": model(),
            "requests_json": requests.to_str().unwrap(),
            "priority": 1,
            "weight": 4,
            "estimated_host_bytes": 8388608,
            "headroom_bytes": 33554432
        }
    ]);
    std::fs::write(&workloads, serde_json::to_vec(&workload).unwrap()).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "run",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--workloads",
            workloads.to_str().unwrap(),
            "--host-budget",
            "512MiB",
            "--max-active",
            "1",
            "--ticks",
            "1",
            "--execute",
            "--confirm",
            "--json",
        ])
        .output()
        .expect("run supervisor");
    assert!(
        run.status.success(),
        "supervisor run failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(report["snapshot"]["workloads"][0]["state"], "completed");
    assert_eq!(report["snapshot"]["workloads"][0]["served_tokens"], 2);
    let shutdown = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "shutdown",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--confirm",
        ])
        .output()
        .expect("shutdown supervisor");
    assert!(shutdown.status.success());
    // Interrupted run: workload is admitted but never executed, then recovery
    // must classify it as unknown-outcome and never replay it.
    let interrupted = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "run",
            "--state",
            interrupt_state.to_str().unwrap(),
            "--journal",
            interrupt_journal.to_str().unwrap(),
            "--workloads",
            workloads.to_str().unwrap(),
            "--host-budget",
            "512MiB",
            "--max-active",
            "1",
            "--ticks",
            "1",
        ])
        .output()
        .expect("interrupted supervisor run");
    assert!(interrupted.status.success());
    let recover = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "recover",
            "--state",
            interrupt_state.to_str().unwrap(),
            "--journal",
            interrupt_journal.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("recover supervisor");
    assert!(
        recover.status.success(),
        "recovery failed: {}",
        String::from_utf8_lossy(&recover.stderr)
    );
    let recovery: serde_json::Value = serde_json::from_slice(&recover.stdout).unwrap();
    assert_eq!(recovery["interrupted"], true);
    assert_eq!(recovery["replayed_operations"], 0);
    assert_eq!(recovery["state"], "recovery_required");
    assert_eq!(recovery["classifications"][0]["classification"], "unknown-outcome");
    for path in [
        requests,
        workloads,
        state,
        journal,
        interrupt_state,
        interrupt_journal,
    ] {
        let _ = std::fs::remove_file(path);
    }
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn supervisor_process_kill_windows_recover_without_duplicate_output() {
    let base = std::env::temp_dir().join(format!("ramforge-r109-kill-{}", std::process::id()));
    let requests = base.with_extension("requests.json");
    let workloads = base.with_extension("workloads.json");
    std::fs::write(
        &requests,
        r#"[{"prompt":"Name three primary colors:","max_tokens":2,"arrival_iteration":0,"seed":1,"weight":4}]"#,
    )
    .unwrap();
    let workload = serde_json::json!([
        {
            "workload_id": "w1",
            "model_path": model(),
            "requests_json": requests.to_str().unwrap(),
            "priority": 1,
            "weight": 4,
            "estimated_host_bytes": 8388608,
            "headroom_bytes": 33554432
        }
    ]);
    std::fs::write(&workloads, serde_json::to_vec(&workload).unwrap()).unwrap();

    // Window 1: killed after the intent record was durably appended but
    // before execution. Recovery must classify unknown-outcome and not replay.
    let state = base.with_extension("intent-state.json");
    let journal = base.with_extension("intent-journal.jsonl");
    let _ = std::fs::remove_file(&state);
    let _ = std::fs::remove_file(&journal);
    let killed = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "fault-inject",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--workloads",
            workloads.to_str().unwrap(),
            "--host-budget",
            "512MiB",
            "--max-active",
            "1",
            "--window",
            "after-intent",
            "--confirm",
        ])
        .output()
        .expect("fault inject after intent");
    assert_eq!(killed.status.code(), Some(137), "child must be killed");
    assert!(
        journal.with_extension("lock").exists(),
        "stale lock persists"
    );
    let recover = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "recover",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("recover after intent kill");
    assert!(
        recover.status.success(),
        "{}",
        String::from_utf8_lossy(&recover.stderr)
    );
    let recovery: serde_json::Value = serde_json::from_slice(&recover.stdout).unwrap();
    assert_eq!(recovery["interrupted"], true);
    assert_eq!(recovery["state"], "recovery_required");
    assert_eq!(recovery["replayed_operations"], 0);
    assert_eq!(
        recovery["classifications"][0]["classification"],
        "unknown-outcome"
    );
    // Authorized restart creates a new logical attempt rather than replaying.
    let authorize = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "recovery-authorize",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--workload",
            "w1",
            "--mode",
            "restart",
            "--authorization",
            "integration-test",
            "--confirm",
            "--json",
        ])
        .output()
        .expect("authorize restart");
    assert!(
        authorize.status.success(),
        "{}",
        String::from_utf8_lossy(&authorize.stderr)
    );
    let authorization: serde_json::Value = serde_json::from_slice(&authorize.stdout).unwrap();
    assert_eq!(authorization["applied"], true);
    assert_eq!(authorization["attempts"], 1);
    // Running the recovered registry completes exactly once.
    let rerun = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "run",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--workloads",
            workloads.to_str().unwrap(),
            "--host-budget",
            "512MiB",
            "--max-active",
            "1",
            "--ticks",
            "1",
            "--skip-register",
            "--execute",
            "--confirm",
            "--json",
        ])
        .output()
        .expect("rerun recovered workload");
    assert!(
        rerun.status.success(),
        "{}",
        String::from_utf8_lossy(&rerun.stderr)
    );
    let rerun_report: serde_json::Value = serde_json::from_slice(&rerun.stdout).unwrap();
    assert_eq!(
        rerun_report["snapshot"]["workloads"][0]["state"],
        "completed"
    );
    assert_eq!(rerun_report["snapshot"]["workloads"][0]["served_tokens"], 2);

    // Window 2: killed after completion journaling but before the snapshot is
    // persisted. Recovery must find the terminal record and not duplicate work.
    let state2 = base.with_extension("completion-state.json");
    let journal2 = base.with_extension("completion-journal.jsonl");
    let _ = std::fs::remove_file(&state2);
    let _ = std::fs::remove_file(&journal2);
    let killed2 = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "fault-inject",
            "--state",
            state2.to_str().unwrap(),
            "--journal",
            journal2.to_str().unwrap(),
            "--workloads",
            workloads.to_str().unwrap(),
            "--host-budget",
            "512MiB",
            "--max-active",
            "1",
            "--window",
            "after-completion",
            "--confirm",
        ])
        .output()
        .expect("fault inject after completion");
    assert_eq!(killed2.status.code(), Some(137));
    let recover2 = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "recover",
            "--state",
            state2.to_str().unwrap(),
            "--journal",
            journal2.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("recover after completion kill");
    assert!(
        recover2.status.success(),
        "{}",
        String::from_utf8_lossy(&recover2.stderr)
    );
    let recovery2: serde_json::Value = serde_json::from_slice(&recover2.stdout).unwrap();
    assert_eq!(recovery2["interrupted"], true);
    assert_eq!(recovery2["replayed_operations"], 0);
    assert_eq!(
        recovery2["classifications"][0]["classification"],
        "terminal-record-found"
    );
    assert_eq!(
        recovery2["classifications"][0]["terminal_state"],
        "completed"
    );
    assert!(recovery2["recovery_required"]
        .as_array()
        .unwrap()
        .is_empty());

    let intent_lock = journal.with_extension("lock");
    let completion_lock = journal2.with_extension("lock");
    for path in [
        requests,
        workloads,
        state,
        journal,
        state2,
        journal2,
        intent_lock,
        completion_lock,
    ] {
        let _ = std::fs::remove_file(path);
    }
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn supervisor_executes_supported_streaming_workload_under_lifecycle() {
    let base = std::env::temp_dir().join(format!("ramforge-r109-stream-{}", std::process::id()));
    let requests = base.with_extension("requests.json");
    let workloads = base.with_extension("workloads.json");
    let state = base.with_extension("state.json");
    let journal = base.with_extension("journal.jsonl");
    std::fs::write(&requests, r#"[{"prompt":"Hello","max_tokens":1,"seed":1}]"#).unwrap();
    let workload = serde_json::json!([
        {
            "workload_id": "stream1",
            "execution_kind": "streaming-overlap",
            "prompt": "Hello",
            "model_path": model(),
            "requests_json": requests.to_str().unwrap(),
            "priority": 1,
            "weight": 4,
            "estimated_host_bytes": 134217728,
            "headroom_bytes": 33554432
        }
    ]);
    std::fs::write(&workloads, serde_json::to_vec(&workload).unwrap()).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "run",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--workloads",
            workloads.to_str().unwrap(),
            "--host-budget",
            "512MiB",
            "--max-active",
            "1",
            "--ticks",
            "1",
            "--execute",
            "--confirm",
            "--json",
        ])
        .output()
        .expect("run supervised streaming workload");
    assert!(
        run.status.success(),
        "supervised streaming failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(report["snapshot"]["workloads"][0]["state"], "completed");
    assert_eq!(report["snapshot"]["workloads"][0]["served_tokens"], 1);
    assert!(report["snapshot"]["workloads"][0]["outcome"]["detail"]
        .as_str()
        .unwrap()
        .contains("streaming overlap"));
    let operations = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "operations",
            "--journal",
            journal.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("streaming operations");
    assert!(operations.status.success());
    let registry: serde_json::Value = serde_json::from_slice(&operations.stdout).unwrap();
    let streaming = registry["operations"]
        .as_array()
        .unwrap()
        .iter()
        .find(|operation| operation["kind"] == "streaming_admit")
        .expect("streaming operation");
    assert_eq!(streaming["state"], "completed");
    assert!(registry["problems"].as_array().unwrap().is_empty());
    let lock = journal.with_extension("lock");
    for path in [requests, workloads, state, journal, lock] {
        let _ = std::fs::remove_file(path);
    }
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn continuous_session_requires_confirmation() {
    let output = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "schedule",
            "continuous",
            &model(),
            "--request",
            "Hello",
            "--host-budget",
            "512MiB",
        ])
        .output()
        .expect("run unconfirmed continuous session");
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("--confirm"));
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn orchestrate_execute_requires_confirmation() {
    let output = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "orchestrate",
            "execute",
            &model(),
            "--ram",
            "512MiB",
            "--context",
            "128",
            "--max-tokens",
            "1",
            "--backend",
            "legacy",
        ])
        .output()
        .expect("run unconfirmed execute");
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("--confirm"));
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn orchestrate_execute_runs_the_controlled_lifecycle() {
    let output = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "orchestrate",
            "execute",
            &model(),
            "--ram",
            "512MiB",
            "--context",
            "128",
            "--max-tokens",
            "2",
            "--backend",
            "legacy",
            "--prompt",
            "Hello",
            "--confirm",
            "--json",
        ])
        .output()
        .expect("run controlled execute");
    assert!(
        output.status.success(),
        "controlled execute failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let run: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(run["state"], "completed");
    assert!(run["output_text"].as_str().is_some_and(|text| !text.is_empty()));
    let transitions = run["transitions"].as_array().unwrap();
    assert_eq!(transitions.first().unwrap()["to"], "validated");
    assert_eq!(transitions.last().unwrap()["to"], "completed");
    assert!(!run["reservations"].as_array().unwrap().is_empty());
    assert!(run["reservations"]
        .as_array()
        .unwrap()
        .iter()
        .all(|reservation| reservation["status"] == "released"));
    let reconciliation = &run["reconciliation"];
    assert!(
        reconciliation["status"] == "partially_reconciled"
            || reconciliation["status"] == "reconciled",
        "unexpected reconciliation: {reconciliation}"
    );
    let observations = run["observations"].as_array().unwrap();
    let peak = observations
        .iter()
        .find(|observation| observation["metric"] == "managed_peak_bytes")
        .expect("managed peak observation");
    assert_eq!(peak["identity"]["measured"], true);
    assert_eq!(peak["evidence_class"], "direct_observed");
    assert!(peak["numeric_value"].as_f64().unwrap() > 0.0);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn early_stop_does_not_truncate_other_sequences() {
    let path = std::env::temp_dir().join(format!(
        "ramforge-r7-stop-{}.json",
        std::process::id()
    ));
    std::fs::write(
        &path,
        r#"[
          {"prompt":"The capital of France is","max_tokens":8,"stop_tokens":[11],"seed":1},
          {"prompt":"Name three primary colors:","max_tokens":8,"seed":2}
        ]"#,
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "schedule",
            "run",
            &model(),
            "--context",
            "512",
            "--batch",
            "512",
            "--ubatch",
            "512",
            "--requests-json",
            path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run mixed stop scheduler");
    let _ = std::fs::remove_file(path);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let outputs = report["batches"][0]["outputs"].as_array().unwrap();
    assert_eq!(outputs[0]["stop_reason"], "stop");
    assert_eq!(outputs[0]["tokens"].as_array().unwrap().len(), 2);
    assert_eq!(outputs[1]["stop_reason"], "length");
    assert_eq!(outputs[1]["tokens"].as_array().unwrap().len(), 8);
}


#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn batched_and_sequential_greedy_outputs_match() {
    let path = std::env::temp_dir().join(format!(
        "ramforge-r7-equiv-{}.json",
        std::process::id()
    ));
    std::fs::write(
        &path,
        r#"[
          {"prompt":"The capital of France is","max_tokens":4,"temperature":0.0,"seed":1},
          {"prompt":"Name three primary colors:","max_tokens":4,"temperature":0.0,"seed":2},
          {"prompt":"2 + 2 =","max_tokens":4,"temperature":0.0,"seed":3}
        ]"#,
    )
    .unwrap();
    let run = |max_batch: &str| {
        let output = Command::new(env!("CARGO_BIN_EXE_ramforge"))
            .args([
                "schedule",
                "run",
                &model(),
                "--context",
                "512",
                "--batch",
                "512",
                "--ubatch",
                "512",
                "--requests-json",
                path.to_str().unwrap(),
                "--max-batch-requests",
                max_batch,
                "--json",
            ])
            .output()
            .expect("run scheduler");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        let mut tokens = std::collections::BTreeMap::new();
        for (ids, batch) in report["batch_request_ids"]
            .as_array()
            .unwrap()
            .iter()
            .zip(report["batches"].as_array().unwrap())
        {
            for (id, output) in ids
                .as_array()
                .unwrap()
                .iter()
                .zip(batch["outputs"].as_array().unwrap())
            {
                tokens.insert(
                    id.as_u64().unwrap(),
                    output["tokens"].clone(),
                );
            }
        }
        tokens
    };
    let batched = run("3");
    let sequential = run("1");
    let _ = std::fs::remove_file(path);
    assert_eq!(batched, sequential);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn supervisor_snapshot_and_random_fault_windows_recover() {
    let base = std::env::temp_dir().join(format!("ramforge-r110-fault-{}", std::process::id()));
    let requests = base.with_extension("requests.json");
    let workloads = base.with_extension("workloads.json");
    std::fs::write(&requests, r#"[{"prompt":"Hello","max_tokens":2,"seed":1}]"#).unwrap();
    let workload = serde_json::json!([
        {
            "workload_id": "w1",
            "model_path": model(),
            "requests_json": requests.to_str().unwrap(),
            "priority": 1,
            "weight": 4,
            "estimated_host_bytes": 8388608,
            "headroom_bytes": 33554432
        }
    ]);
    std::fs::write(&workloads, serde_json::to_vec(&workload).unwrap()).unwrap();

    for (index, window) in [
        "snapshot-after-generation",
        "snapshot-after-manifest",
        "snapshot-after-primary",
    ]
    .iter()
    .enumerate()
    {
        let state = base.with_extension(format!("snap-{index}-state.json"));
        let journal = base.with_extension(format!("snap-{index}-journal.jsonl"));
        let _ = std::fs::remove_file(&state);
        let _ = std::fs::remove_file(&journal);
        let killed = Command::new(env!("CARGO_BIN_EXE_ramforge"))
            .args([
                "supervisor",
                "fault-inject",
                "--state",
                state.to_str().unwrap(),
                "--journal",
                journal.to_str().unwrap(),
                "--workloads",
                workloads.to_str().unwrap(),
                "--host-budget",
                "512MiB",
                "--max-active",
                "1",
                "--window",
                window,
                "--confirm",
            ])
            .output()
            .expect("snapshot fault injection");
        assert_eq!(killed.status.code(), Some(137), "window {window}");
        let snapshot_state = Command::new(env!("CARGO_BIN_EXE_ramforge"))
            .args([
                "supervisor",
                "snapshot",
                "--state",
                state.to_str().unwrap(),
                "--json",
            ])
            .output()
            .expect("snapshot manifest");
        assert!(snapshot_state.status.success());
        let manifest: serde_json::Value = serde_json::from_slice(&snapshot_state.stdout).unwrap();
        let expected_generation = if *window == "snapshot-after-generation" {
            2
        } else {
            3
        };
        assert_eq!(
            manifest["manifest"]["generation"], expected_generation,
            "window {window}"
        );
        let recover = Command::new(env!("CARGO_BIN_EXE_ramforge"))
            .args([
                "supervisor",
                "recover",
                "--state",
                state.to_str().unwrap(),
                "--journal",
                journal.to_str().unwrap(),
                "--json",
            ])
            .output()
            .expect("recover snapshot fault");
        assert!(
            recover.status.success(),
            "window {window}: {}",
            String::from_utf8_lossy(&recover.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&recover.stdout).unwrap();
        assert_eq!(report["replayed_operations"], 0, "window {window}");
    }

    for seed in [1u64, 7, 42] {
        let state = base.with_extension(format!("random-{seed}-state.json"));
        let journal = base.with_extension(format!("random-{seed}-journal.jsonl"));
        let _ = std::fs::remove_file(&state);
        let _ = std::fs::remove_file(&journal);
        let killed = Command::new(env!("CARGO_BIN_EXE_ramforge"))
            .args([
                "supervisor",
                "fault-inject",
                "--state",
                state.to_str().unwrap(),
                "--journal",
                journal.to_str().unwrap(),
                "--workloads",
                workloads.to_str().unwrap(),
                "--host-budget",
                "512MiB",
                "--max-active",
                "1",
                "--window",
                "random",
                "--seed",
                &seed.to_string(),
                "--confirm",
            ])
            .output()
            .expect("random fault injection");
        assert_eq!(killed.status.code(), Some(137), "seed {seed}");
        let metadata: serde_json::Value = serde_json::from_slice(
            &std::fs::read(format!("{}.fault.json", state.to_string_lossy())).unwrap(),
        )
        .unwrap();
        assert_eq!(metadata["seed"], seed);
        assert!(metadata["selected_window"].as_str().is_some());
        let recover = Command::new(env!("CARGO_BIN_EXE_ramforge"))
            .args([
                "supervisor",
                "recover",
                "--state",
                state.to_str().unwrap(),
                "--journal",
                journal.to_str().unwrap(),
                "--json",
            ])
            .output()
            .expect("recover random fault");
        assert!(
            recover.status.success(),
            "seed {seed}: {}",
            String::from_utf8_lossy(&recover.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&recover.stdout).unwrap();
        assert_eq!(report["replayed_operations"], 0, "seed {seed}");
    }

    for path in [requests, workloads] {
        let _ = std::fs::remove_file(path);
    }
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn supervisor_compaction_fault_windows_preserve_snapshot_state() {
    let base = std::env::temp_dir().join(format!("ramforge-r111-compact-{}", std::process::id()));
    let requests = base.with_extension("requests.json");
    let workloads = base.with_extension("workloads.json");
    std::fs::write(&requests, r#"[{"prompt":"Hello","max_tokens":2,"seed":1}]"#).unwrap();
    let workload = serde_json::json!([
        {
            "workload_id": "w1",
            "model_path": model(),
            "requests_json": requests.to_str().unwrap(),
            "priority": 1,
            "weight": 4,
            "estimated_host_bytes": 8388608,
            "headroom_bytes": 33554432
        }
    ]);
    std::fs::write(&workloads, serde_json::to_vec(&workload).unwrap()).unwrap();

    for (index, window) in [
        "compaction-before-temp",
        "compaction-after-temp-sync",
        "compaction-after-rename",
        "compaction-after-directory-sync",
    ]
    .iter()
    .enumerate()
    {
        let state = base.with_extension(format!("compact-{index}-state.json"));
        let journal = base.with_extension(format!("compact-{index}-journal.jsonl"));
        let _ = std::fs::remove_file(&state);
        let _ = std::fs::remove_file(&journal);
        let killed = Command::new(env!("CARGO_BIN_EXE_ramforge"))
            .args([
                "supervisor",
                "fault-inject",
                "--state",
                state.to_str().unwrap(),
                "--journal",
                journal.to_str().unwrap(),
                "--workloads",
                workloads.to_str().unwrap(),
                "--host-budget",
                "512MiB",
                "--max-active",
                "1",
                "--window",
                window,
                "--confirm",
            ])
            .output()
            .expect("compaction fault injection");
        assert_eq!(killed.status.code(), Some(137), "window {window}");
        let verify = Command::new(env!("CARGO_BIN_EXE_ramforge"))
            .args([
                "supervisor",
                "journal-verify",
                "--journal",
                journal.to_str().unwrap(),
                "--json",
            ])
            .output()
            .expect("journal verify");
        assert!(verify.status.success(), "window {window}");
        let health: serde_json::Value = serde_json::from_slice(&verify.stdout).unwrap();
        assert_eq!(health["corrupt_records"], 0, "window {window}");
        assert_eq!(health["duplicate_records"], 0, "window {window}");
        let expected_records =
            if window.contains("rename") || window.contains("directory-sync") {
                0
            } else {
                2
            };
        assert_eq!(health["records"], expected_records, "window {window}");
        let recover = Command::new(env!("CARGO_BIN_EXE_ramforge"))
            .args([
                "supervisor",
                "recover",
                "--state",
                state.to_str().unwrap(),
                "--journal",
                journal.to_str().unwrap(),
                "--json",
            ])
            .output()
            .expect("recover compaction fault");
        assert!(
            recover.status.success(),
            "window {window}: {}",
            String::from_utf8_lossy(&recover.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&recover.stdout).unwrap();
        assert_eq!(report["replayed_operations"], 0, "window {window}");
        let status = Command::new(env!("CARGO_BIN_EXE_ramforge"))
            .args([
                "supervisor",
                "status",
                "--state",
                state.to_str().unwrap(),
                "--journal",
                journal.to_str().unwrap(),
                "--json",
            ])
            .output()
            .expect("status after compaction fault");
        assert!(status.status.success(), "window {window}");
        let status: serde_json::Value = serde_json::from_slice(&status.stdout).unwrap();
        assert_eq!(status["snapshot"]["workloads"][0]["workload_id"], "w1");
        assert_eq!(status["snapshot"]["workloads"][0]["state"], "registered");
        assert!(
            status["snapshot"]["sequence"].as_u64().unwrap() > 0,
            "window {window}"
        );
    }

    for path in [requests, workloads] {
        let _ = std::fs::remove_file(path);
    }
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn supervisor_extended_fault_matrix_and_operation_registry() {
    let base = std::env::temp_dir().join(format!("ramforge-r112-matrix-{}", std::process::id()));
    let requests = base.with_extension("requests.json");
    let workloads = base.with_extension("workloads.json");
    std::fs::write(&requests, r#"[{"prompt":"Hello","max_tokens":2,"seed":1}]"#).unwrap();
    let workload = serde_json::json!([
        {
            "workload_id": "w1",
            "model_path": model(),
            "requests_json": requests.to_str().unwrap(),
            "priority": 1,
            "weight": 4,
            "estimated_host_bytes": 8388608,
            "headroom_bytes": 33554432
        }
    ]);
    std::fs::write(&workloads, serde_json::to_vec(&workload).unwrap()).unwrap();

    let windows = [
        "journal-before-append",
        "journal-after-append",
        "journal-after-sync",
        "generation-before-rename",
        "manifest-before-rename",
        "manifest-after-rename",
        "manifest-after-dir-sync",
        "primary-after-dir-sync",
        "lock-release-before-unlink",
        "lock-release-after-unlink",
        "recovery-before-save",
        "recovery-after-save",
    ];
    for (index, window) in windows.iter().enumerate() {
        let state = base.with_extension(format!("matrix-{index}-state.json"));
        let journal = base.with_extension(format!("matrix-{index}-journal.jsonl"));
        let _ = std::fs::remove_file(&state);
        let _ = std::fs::remove_file(&journal);
        let killed = Command::new(env!("CARGO_BIN_EXE_ramforge"))
            .args([
                "supervisor",
                "fault-inject",
                "--state",
                state.to_str().unwrap(),
                "--journal",
                journal.to_str().unwrap(),
                "--workloads",
                workloads.to_str().unwrap(),
                "--host-budget",
                "512MiB",
                "--max-active",
                "1",
                "--window",
                window,
                "--confirm",
            ])
            .output()
            .expect("matrix fault injection");
        assert_eq!(killed.status.code(), Some(137), "window {window}");
        let verify = Command::new(env!("CARGO_BIN_EXE_ramforge"))
            .args([
                "supervisor",
                "journal-verify",
                "--journal",
                journal.to_str().unwrap(),
                "--json",
            ])
            .output()
            .expect("matrix journal verify");
        assert!(verify.status.success(), "window {window}");
        let health: serde_json::Value = serde_json::from_slice(&verify.stdout).unwrap();
        assert_eq!(health["corrupt_records"], 0, "window {window}");
        assert_eq!(health["duplicate_records"], 0, "window {window}");
        let recover = Command::new(env!("CARGO_BIN_EXE_ramforge"))
            .args([
                "supervisor",
                "recover",
                "--state",
                state.to_str().unwrap(),
                "--journal",
                journal.to_str().unwrap(),
                "--json",
            ])
            .output()
            .expect("matrix recovery");
        assert!(
            recover.status.success(),
            "window {window}: {}",
            String::from_utf8_lossy(&recover.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&recover.stdout).unwrap();
        assert_eq!(report["replayed_operations"], 0, "window {window}");
    }

    // Recovery authorization must produce a durable operation lifecycle.
    let state = base.with_extension("registry-state.json");
    let journal = base.with_extension("registry-journal.jsonl");
    let _ = std::fs::remove_file(&state);
    let _ = std::fs::remove_file(&journal);
    let interrupted = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "fault-inject",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--workloads",
            workloads.to_str().unwrap(),
            "--host-budget",
            "512MiB",
            "--max-active",
            "1",
            "--window",
            "after-intent",
            "--confirm",
        ])
        .output()
        .expect("registry fault injection");
    assert_eq!(interrupted.status.code(), Some(137));
    let recover = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "recover",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
        ])
        .output()
        .expect("registry recovery");
    assert!(recover.status.success());
    let authorize = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "recovery-authorize",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--workload",
            "w1",
            "--mode",
            "restart",
            "--authorization",
            "matrix-test",
            "--confirm",
        ])
        .output()
        .expect("registry authorize");
    assert!(
        authorize.status.success(),
        "{}",
        String::from_utf8_lossy(&authorize.stderr)
    );
    let operations = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "operations",
            "--journal",
            journal.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("operations registry");
    assert!(
        operations.status.success(),
        "{}",
        String::from_utf8_lossy(&operations.stderr)
    );
    let registry: serde_json::Value = serde_json::from_slice(&operations.stdout).unwrap();
    let operation = &registry["operations"][0];
    assert_eq!(operation["state"], "completed");
    assert_eq!(operation["decision"], "admit");
    assert!(registry["problems"].as_array().unwrap().is_empty());
    let inspect = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "operation-inspect",
            "--journal",
            journal.to_str().unwrap(),
            "--operation",
            operation["operation_id"].as_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("operation inspect");
    assert!(inspect.status.success());
    let inspected: serde_json::Value = serde_json::from_slice(&inspect.stdout).unwrap();
    assert_eq!(inspected["operation"]["state"], "completed");

    for path in [requests, workloads] {
        let _ = std::fs::remove_file(path);
    }
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn adaptation_bundle_applies_rejects_rolls_back_and_snapshots_registry() {
    let base = std::env::temp_dir().join(format!("ramforge-r113-adapt-{}", std::process::id()));
    let config = base.with_extension("config.json");
    let journal = base.with_extension("ops.jsonl");
    for path in [&config, &journal] {
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(format!("{}.ops.json", path.to_string_lossy()));
        let _ = std::fs::remove_file(format!("{}.ops.manifest", path.to_string_lossy()));
    }
    let _ = std::fs::remove_file(journal.with_extension("lock"));
    let make_bundle = |name: &str, version: u64, changes: serde_json::Value| {
        let path = base.with_extension(format!("{name}.json"));
        let bundle = serde_json::json!({
            "schema_version": 1,
            "proposal_id": format!("p-{name}"),
            "operation_id": format!("op-{name}"),
            "base_version": version,
            "workload_scope": "smollm2",
            "authorization": "test",
            "reversible": true,
            "expiry_unix_ms": null,
            "changes": changes,
        });
        std::fs::write(&path, serde_json::to_vec(&bundle).unwrap()).unwrap();
        path
    };
    let change = |parameter: &str, from: u64, to: u64, min: u64, max: u64| {
        serde_json::json!({
            "parameter": parameter,
            "from": from,
            "to": to,
            "min_value": min,
            "max_value": max,
            "confidence_bps": 9000,
            "evidence_count": 6,
            "stale": false,
            "resource_delta_host_bytes": 0,
            "resource_delta_vram_bytes": 0,
        })
    };
    let run_bundle = |file: &std::path::Path, fail: bool| {
        let mut args = vec![
            "optimize-continuous".to_string(),
            "bundle".to_string(),
            "--file".to_string(),
            file.to_str().unwrap().to_string(),
            "--config".to_string(),
            config.to_str().unwrap().to_string(),
            "--journal".to_string(),
            journal.to_str().unwrap().to_string(),
            "--host-budget".to_string(),
            "10000000".to_string(),
            "--confirm".to_string(),
            "--json".to_string(),
        ];
        if fail {
            args.push("--fail-after-apply".to_string());
        }
        Command::new(env!("CARGO_BIN_EXE_ramforge"))
            .args(args)
            .output()
            .expect("adaptation bundle")
    };
    let applied = run_bundle(
        &make_bundle(
            "apply",
            0,
            serde_json::json!([change("prefill_budget_tokens", 256, 128, 1, 4096)]),
        ),
        false,
    );
    assert!(applied.status.success(), "{}", String::from_utf8_lossy(&applied.stderr));
    let applied: serde_json::Value = serde_json::from_slice(&applied.stdout).unwrap();
    assert_eq!(applied["state"], "applied");
    assert_eq!(applied["applied_version"], 1);
    assert!(applied["verification"]
        .as_str()
        .unwrap()
        .contains("readback matched"));
    let rejected = run_bundle(
        &make_bundle(
            "reject",
            1,
            serde_json::json!([
                change("prefill_budget_tokens", 128, 192, 1, 4096),
                change("decode_batch_tokens", 512, 640, 1, 8192)
            ]),
        ),
        false,
    );
    assert!(rejected.status.success(), "{}", String::from_utf8_lossy(&rejected.stderr));
    let rejected: serde_json::Value = serde_json::from_slice(&rejected.stdout).unwrap();
    assert_eq!(rejected["state"], "rejected");
    assert!(!rejected["rejected_changes"].as_array().unwrap().is_empty());
    let rollback = run_bundle(
        &make_bundle(
            "rollback",
            1,
            serde_json::json!([change("active_sequences", 4, 2, 1, 64)]),
        ),
        true,
    );
    assert!(rollback.status.success(), "{}", String::from_utf8_lossy(&rollback.stderr));
    let rollback: serde_json::Value = serde_json::from_slice(&rollback.stdout).unwrap();
    assert_eq!(rollback["state"], "rolled_back");
    assert!(rollback["verification"]
        .as_str()
        .unwrap()
        .contains("matched baseline"));

    let snapshot = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "operations-snapshot",
            "--journal",
            journal.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("operations snapshot");
    assert!(snapshot.status.success(), "{}", String::from_utf8_lossy(&snapshot.stderr));
    let snapshot: serde_json::Value = serde_json::from_slice(&snapshot.stdout).unwrap();
    assert_eq!(snapshot["operations"], 3);
    assert_eq!(snapshot["generation"], 1);
    for window in [
        "registry-before-generation",
        "registry-after-generation",
        "registry-before-manifest",
        "registry-after-manifest",
        "registry-before-primary",
        "registry-after-primary",
    ] {
        let killed = Command::new(env!("CARGO_BIN_EXE_ramforge"))
            .args([
                "supervisor",
                "operations-snapshot",
                "--journal",
                journal.to_str().unwrap(),
                "--fault-window",
                window,
                "--json",
            ])
            .output()
            .expect("registry snapshot fault");
        assert_eq!(killed.status.code(), Some(137), "window {window}");
        let recovered = Command::new(env!("CARGO_BIN_EXE_ramforge"))
            .args([
                "supervisor",
                "operations",
                "--journal",
                journal.to_str().unwrap(),
                "--json",
            ])
            .output()
            .expect("operations after registry fault");
        assert!(recovered.status.success(), "window {window}: {}", String::from_utf8_lossy(&recovered.stderr));
        let recovered: serde_json::Value = serde_json::from_slice(&recovered.stdout).unwrap();
        assert!(recovered["snapshot_generation"].as_u64().unwrap() >= 1, "window {window}");
        assert!(recovered["problems"].as_array().unwrap().is_empty(), "window {window}");
    }
    let operations = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "operations",
            "--journal",
            journal.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("operations after snapshot");
    assert!(operations.status.success(), "{}", String::from_utf8_lossy(&operations.stderr));
    let operations: serde_json::Value = serde_json::from_slice(&operations.stdout).unwrap();
    assert_eq!(operations["snapshot_sequence"], snapshot["journal_sequence"]);
    assert_eq!(operations["replayed_records"], 0);
    assert!(operations["problems"].as_array().unwrap().is_empty());
    let ops_path = format!("{}.ops.manifest", journal.to_string_lossy());
    std::fs::write(&ops_path, b"{corrupt").unwrap();
    let fallback = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "operations",
            "--journal",
            journal.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("operations snapshot fallback");
    assert!(fallback.status.success(), "{}", String::from_utf8_lossy(&fallback.stderr));
    let fallback: serde_json::Value = serde_json::from_slice(&fallback.stdout).unwrap();
    assert!(fallback["snapshot_error"].as_str().is_some());
    assert_eq!(fallback["operations"].as_array().unwrap().len(), 3);
    for path in [config, journal] {
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(format!("{}.ops.json", path.to_string_lossy()));
        let _ = std::fs::remove_file(format!("{}.ops.manifest", path.to_string_lossy()));
    }
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn live_runtime_config_is_versioned_attributed_and_immutable_in_flight() {
    let base = std::env::temp_dir().join(format!("ramforge-r114-live-{}", std::process::id()));
    let config = base.with_extension("config.json");
    let journal = base.with_extension("ops.jsonl");
    let requests = base.with_extension("requests.json");
    let _ = std::fs::remove_file(&config);
    let _ = std::fs::remove_file(&journal);
    std::fs::write(
        &requests,
        serde_json::to_vec(&serde_json::json!(
            (0..24).map(|i| serde_json::json!({
                "prompt":"The capital of France is",
                "max_tokens":32,
                "seed":i+1
            })).collect::<Vec<_>>()
        ))
        .unwrap(),
    )
    .unwrap();
    let make_bundle = |name: &str, version: u64, prefill: u64, active: u64| {
        let path = base.with_extension(format!("{name}.json"));
        let bundle = serde_json::json!({
            "schema_version": 1,
            "proposal_id": format!("p-{name}"),
            "operation_id": format!("op-{name}"),
            "base_version": version,
            "workload_scope": "smollm2",
            "authorization": "test",
            "reversible": true,
            "expiry_unix_ms": null,
            "changes": [
                {"parameter":"prefill_budget_tokens","from":if version==0 {256} else {64},"to":prefill,
                 "min_value":1,"max_value":4096,"confidence_bps":9000,"evidence_count":6,
                 "stale":false,"resource_delta_host_bytes":0,"resource_delta_vram_bytes":0},
                {"parameter":"active_sequences","from":if version==0 {4} else {2},"to":active,
                 "min_value":1,"max_value":64,"confidence_bps":9000,"evidence_count":6,
                 "stale":false,"resource_delta_host_bytes":0,"resource_delta_vram_bytes":0}
            ]
        });
        std::fs::write(&path, serde_json::to_vec(&bundle).unwrap()).unwrap();
        path
    };
    let apply = |file: &std::path::Path| {
        let output = Command::new(env!("CARGO_BIN_EXE_ramforge"))
            .args([
                "optimize-continuous",
                "bundle",
                "--file",
                file.to_str().unwrap(),
                "--config",
                config.to_str().unwrap(),
                "--journal",
                journal.to_str().unwrap(),
                "--host-budget",
                "10000000",
                "--confirm",
                "--json",
            ])
            .output()
            .expect("apply live bundle");
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap()
    };
    let first = apply(&make_bundle("v1", 0, 64, 2));
    assert_eq!(first["state"], "applied");
    let child = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "schedule",
            "continuous",
            &model(),
            "--context",
            "512",
            "--batch",
            "512",
            "--ubatch",
            "512",
            "--runtime-config",
            config.to_str().unwrap(),
            "--max-tokens",
            "32",
            "--host-budget",
            "512MiB",
            "--headroom",
            "32MiB",
            "--requests-json",
            requests.to_str().unwrap(),
            "--confirm",
            "--json",
        ])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("start in-flight continuous session");
    std::thread::sleep(std::time::Duration::from_millis(120));
    let second = apply(&make_bundle("v2", 1, 32, 2));
    assert_eq!(second["state"], "applied");
    assert_eq!(second["applied_version"], 2);
    let output = child.wait_with_output().expect("wait continuous session");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let inflight: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(inflight["configuration_version"], 1);
    assert_eq!(inflight["config"]["max_prefill_tokens_per_iteration"], 64);
    assert_eq!(inflight["config"]["max_active"], 2);
    for outcome in inflight["outcomes"].as_array().unwrap() {
        assert_eq!(outcome["configuration_version"], 1);
        assert_eq!(outcome["request_configuration_version"], 1);
        assert_eq!(outcome["configuration_identity"], "runtime-config-v1");
        assert_eq!(outcome["policy_version"], "autonomy-default-v1");
    }
    let after = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "schedule",
            "continuous",
            &model(),
            "--context",
            "512",
            "--batch",
            "512",
            "--ubatch",
            "512",
            "--runtime-config",
            config.to_str().unwrap(),
            "--max-tokens",
            "4",
            "--host-budget",
            "512MiB",
            "--headroom",
            "32MiB",
            "--request",
            "Hello",
            "--confirm",
            "--json",
        ])
        .output()
        .expect("subsequent continuous session");
    assert!(after.status.success(), "{}", String::from_utf8_lossy(&after.stderr));
    let after: serde_json::Value = serde_json::from_slice(&after.stdout).unwrap();
    assert_eq!(after["configuration_version"], 2);
    assert_eq!(after["config"]["max_prefill_tokens_per_iteration"], 32);
    for path in [config, journal, requests] {
        let _ = std::fs::remove_file(&path);
    }
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn configuration_write_without_operation_is_detected_and_repaired() {
    let base = std::env::temp_dir().join(format!("ramforge-r116-rec-{}", std::process::id()));
    let config = base.with_extension("config.json");
    let journal = base.with_extension("journal.jsonl");
    let bundle = base.with_extension("bundle.json");
    for path in [&config, &journal, &bundle] {
        let _ = std::fs::remove_file(path);
    }
    let request = serde_json::json!({
        "schema_version": 1,
        "proposal_id": "rec",
        "operation_id": "rec-op",
        "base_version": 0,
        "workload_scope": "smollm2",
        "authorization": "test",
        "reversible": true,
        "expiry_unix_ms": null,
        "changes": [{
            "parameter":"prefill_budget_tokens","from":256,"to":128,"min_value":1,"max_value":4096,
            "confidence_bps":9000,"evidence_count":6,"stale":false,
            "resource_delta_host_bytes":0,"resource_delta_vram_bytes":0
        }]
    });
    std::fs::write(&bundle, serde_json::to_vec(&request).unwrap()).unwrap();
    let faulted = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "optimize-continuous",
            "bundle",
            "--file",
            bundle.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--fault-after-config",
            "--confirm",
        ])
        .output()
        .expect("faulted configuration write");
    assert_eq!(faulted.status.code(), Some(137));
    let before = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "reconcile",
            "--config",
            config.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("reconcile before repair");
    assert!(before.status.success());
    let before: serde_json::Value = serde_json::from_slice(&before.stdout).unwrap();
    assert_eq!(before["consistent"], false);
    assert_eq!(before["missing_operation_versions"][0], 1);
    let repair = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "reconcile",
            "--config",
            config.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--repair",
            "--confirm",
            "--json",
        ])
        .output()
        .expect("reconcile repair");
    assert!(repair.status.success(), "{}", String::from_utf8_lossy(&repair.stderr));
    let after: serde_json::Value = serde_json::from_slice(&repair.stdout).unwrap();
    assert_eq!(after["consistent"], true);
    assert!(after["missing_operation_versions"].as_array().unwrap().is_empty());
    for path in [config, journal, bundle] {
        let _ = std::fs::remove_file(&path);
    }
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn continuous_drain_boundary_pauses_new_admissions() {
    let requests = std::env::temp_dir().join(format!(
        "ramforge-r117-drain-{}.json",
        std::process::id()
    ));
    std::fs::write(
        &requests,
        r#"[{"prompt":"The capital of France is","max_tokens":4,"arrival_iteration":0,"seed":1},
            {"prompt":"Name colors","max_tokens":4,"arrival_iteration":20,"seed":2}]"#,
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "schedule",
            "continuous",
            &model(),
            "--context",
            "512",
            "--batch",
            "512",
            "--ubatch",
            "512",
            "--max-active",
            "2",
            "--max-prefill-tokens",
            "64",
            "--max-tokens",
            "4",
            "--host-budget",
            "512MiB",
            "--headroom",
            "32MiB",
            "--requests-json",
            requests.to_str().unwrap(),
            "--drain-at-iteration",
            "2",
            "--confirm",
            "--json",
        ])
        .output()
        .expect("drain continuous session");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["drained"], true);
    assert_eq!(report["totals"]["completed"], 1);
    assert_eq!(report["totals"]["rejected"], 1);
    let outcomes = report["outcomes"].as_array().unwrap();
    assert_eq!(outcomes[0]["state"], "completed");
    assert_eq!(outcomes[1]["state"], "rejected");
    assert!(outcomes[1]["error"]
        .as_str()
        .unwrap()
        .contains("drain boundary"));
    assert_eq!(report["reconciliation"]["ledger_active_bytes"], 0);
    assert_eq!(report["reconciliation"]["sequences_remaining"], 0);
    let _ = std::fs::remove_file(requests);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn supervisor_transition_drains_and_recovers_pause_crash() {
    let base = std::env::temp_dir().join(format!("ramforge-r117-trans-{}", std::process::id()));
    let requests = base.with_extension("requests.json");
    let old_w = base.with_extension("old.json");
    let new_w = base.with_extension("new.json");
    let v3 = base.with_extension("v3.json");
    let v4 = base.with_extension("v4.json");
    std::fs::write(&requests, r#"[{"prompt":"Hello","max_tokens":2,"seed":1}]"#).unwrap();
    std::fs::write(
        &v3,
        r#"{"schema_version":1,"version":3,"config":{"max_active":2,"max_batch_tokens":512,"max_prefill_tokens":64,"policy":"balanced"},"updated_at_unix_ms":0}"#,
    )
    .unwrap();
    std::fs::write(
        &v4,
        r#"{"schema_version":1,"version":4,"config":{"max_active":3,"max_batch_tokens":512,"max_prefill_tokens":48,"policy":"balanced"},"updated_at_unix_ms":0}"#,
    )
    .unwrap();
    let workload = |id: &str| {
        serde_json::json!([{
            "workload_id": id,
            "model_path": model(),
            "requests_json": requests.to_str().unwrap(),
            "priority": 1,
            "weight": 4,
            "estimated_host_bytes": 8388608,
            "headroom_bytes": 33554432
        }])
    };
    std::fs::write(&old_w, serde_json::to_vec(&workload("w1")).unwrap()).unwrap();
    std::fs::write(&new_w, serde_json::to_vec(&workload("w2")).unwrap()).unwrap();
    let state = base.with_extension("state.json");
    let journal = base.with_extension("journal.jsonl");
    for path in [&state, &journal] {
        let _ = std::fs::remove_file(path);
    }
    let run = |fault: Option<&str>, recover: bool| {
        let mut args = vec![
            "supervisor".to_string(),
            "transition".to_string(),
            "--state".to_string(), state.to_str().unwrap().to_string(),
            "--journal".to_string(), journal.to_str().unwrap().to_string(),
            "--old-workloads".to_string(), old_w.to_str().unwrap().to_string(),
            "--new-workloads".to_string(), new_w.to_str().unwrap().to_string(),
            "--old-config".to_string(), v3.to_str().unwrap().to_string(),
            "--new-config".to_string(), v4.to_str().unwrap().to_string(),
            "--host-budget".to_string(), "512MiB".to_string(),
            "--max-active".to_string(), "1".to_string(),
            "--drain-ticks".to_string(), "3".to_string(),
            "--new-ticks".to_string(), "1".to_string(),
            "--confirm".to_string(),
            "--json".to_string(),
        ];
        if let Some(fault) = fault {
            args.push("--fault-at".to_string());
            args.push(fault.to_string());
        }
        if recover {
            args.push("--recover-old".to_string());
        }
        Command::new(env!("CARGO_BIN_EXE_ramforge")).args(args).output().expect("transition")
    };
    let success = run(None, false);
    assert!(success.status.success(), "{}", String::from_utf8_lossy(&success.stderr));
    let report: serde_json::Value = serde_json::from_slice(&success.stdout).unwrap();
    assert_eq!(report["old_configuration_version"], 3);
    assert_eq!(report["new_configuration_version"], 4);
    assert_eq!(report["snapshot"]["configuration_version"], 4);
    assert_eq!(report["snapshot"]["admission_paused"], false);
    assert_eq!(report["snapshot"]["session_generation"], 1);
    assert_eq!(report["snapshot"]["workloads"][0]["served_tokens"], 2);
    assert_eq!(report["snapshot"]["workloads"][1]["served_tokens"], 2);

    // Failure after pause, then continuation with authorized restart.
    let empty = base.with_extension("empty.json");
    std::fs::write(&empty, b"[]").unwrap();
    let state2 = base.with_extension("state2.json");
    let journal2 = base.with_extension("journal2.jsonl");
    for path in [&state2, &journal2] {
        let _ = std::fs::remove_file(path);
    }
    let faulted = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor", "transition",
            "--state", state2.to_str().unwrap(),
            "--journal", journal2.to_str().unwrap(),
            "--old-workloads", old_w.to_str().unwrap(),
            "--new-workloads", new_w.to_str().unwrap(),
            "--old-config", v3.to_str().unwrap(),
            "--new-config", v4.to_str().unwrap(),
            "--host-budget", "512MiB",
            "--max-active", "1",
            "--drain-ticks", "3",
            "--new-ticks", "1",
            "--fault-at", "after-pause",
            "--confirm",
        ])
        .output()
        .expect("faulted transition");
    assert_eq!(faulted.status.code(), Some(137));
    let resume = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor", "transition",
            "--state", state2.to_str().unwrap(),
            "--journal", journal2.to_str().unwrap(),
            "--old-workloads", empty.to_str().unwrap(),
            "--new-workloads", new_w.to_str().unwrap(),
            "--old-config", v3.to_str().unwrap(),
            "--new-config", v4.to_str().unwrap(),
            "--host-budget", "512MiB",
            "--max-active", "1",
            "--drain-ticks", "3",
            "--new-ticks", "1",
            "--recover-old",
            "--confirm",
            "--json",
        ])
        .output()
        .expect("resume transition");
    assert!(resume.status.success(), "{}", String::from_utf8_lossy(&resume.stderr));
    let resume: serde_json::Value = serde_json::from_slice(&resume.stdout).unwrap();
    assert_eq!(resume["snapshot"]["configuration_version"], 4);
    assert_eq!(resume["snapshot"]["workloads"][0]["state"], "completed");
    assert_eq!(resume["snapshot"]["workloads"][0]["attempts"], 1);
    for path in [requests, old_w, new_w, v3, v4, state, journal, state2, journal2] {
        let _ = std::fs::remove_file(&path);
    }
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn combined_config_registry_reconciliation_recovers_consistently() {
    let base = std::env::temp_dir().join(format!("ramforge-r117c5-combined-{}", std::process::id()));
    let config = base.with_extension("config.json");
    let journal = base.with_extension("journal.jsonl");
    let bundle = base.with_extension("bundle.json");
    for path in [&config, &journal, &bundle] {
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(format!("{}.ops.json", path.to_string_lossy()));
        let _ = std::fs::remove_file(format!("{}.ops.manifest", path.to_string_lossy()));
    }
    let request = serde_json::json!({
        "schema_version": 1, "proposal_id": "comb", "operation_id": "comb-op",
        "base_version": 0, "workload_scope": "smollm2", "authorization": "test",
        "reversible": true, "expiry_unix_ms": null,
        "changes": [{"parameter":"prefill_budget_tokens","from":256,"to":128,
          "min_value":1,"max_value":4096,"confidence_bps":9000,"evidence_count":6,
          "stale":false,"resource_delta_host_bytes":0,"resource_delta_vram_bytes":0}]
    });
    std::fs::write(&bundle, serde_json::to_vec(&request).unwrap()).unwrap();
    let fault = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "optimize-continuous", "bundle", "--file", bundle.to_str().unwrap(),
            "--config", config.to_str().unwrap(), "--journal", journal.to_str().unwrap(),
            "--fault-after-config", "--confirm",
        ])
        .output()
        .expect("faulted config apply");
    assert_eq!(fault.status.code(), Some(137));
    let snapshot = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args(["supervisor", "operations-snapshot", "--journal", journal.to_str().unwrap(), "--json"])
        .output().expect("registry snapshot");
    assert!(snapshot.status.success());
    let reconcile = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args(["supervisor", "reconcile", "--config", config.to_str().unwrap(),
            "--journal", journal.to_str().unwrap(), "--repair", "--confirm", "--json"])
        .output().expect("reconcile repair");
    assert!(reconcile.status.success(), "{}", String::from_utf8_lossy(&reconcile.stderr));
    let reconcile: serde_json::Value = serde_json::from_slice(&reconcile.stdout).unwrap();
    assert_eq!(reconcile["consistent"], true);
    let operations = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args(["supervisor", "operations", "--journal", journal.to_str().unwrap(), "--json"])
        .output().expect("operations after repair");
    assert!(operations.status.success());
    let operations: serde_json::Value = serde_json::from_slice(&operations.stdout).unwrap();
    assert!(operations["problems"].as_array().unwrap().is_empty());
    assert!(operations["operations"].as_array().unwrap().len() >= 1);
    for path in [config, journal, bundle] {
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(format!("{}.ops.json", path.to_string_lossy()));
        let _ = std::fs::remove_file(format!("{}.ops.manifest", path.to_string_lossy()));
    }
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn registry_tail_replay_and_optimization_interrupted_after_apply() {
    let base = std::env::temp_dir().join(format!("ramforge-r117c6-tail-{}", std::process::id()));
    let requests = base.with_extension("requests.json");
    let config = base.with_extension("config.json");
    let journal = base.with_extension("journal.jsonl");
    let b1 = base.with_extension("b1.json");
    let b2 = base.with_extension("b2.json");
    std::fs::write(&requests, r#"[{"prompt":"Hello","max_tokens":2,"seed":1}]"#).unwrap();
    for path in [&config, &journal] {
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(format!("{}.ops.json", path.to_string_lossy()));
        let _ = std::fs::remove_file(format!("{}.ops.manifest", path.to_string_lossy()));
    }
    let bundle = |id: &str, base_version: u64, from: u64, to: u64| {
        serde_json::json!({
            "schema_version":1,"proposal_id":id,"operation_id":id,"base_version":base_version,
            "workload_scope":"smollm2","authorization":"test","reversible":true,"expiry_unix_ms":null,
            "changes":[{"parameter":"prefill_budget_tokens","from":from,"to":to,"min_value":1,"max_value":4096,
              "confidence_bps":9000,"evidence_count":6,"stale":false,"resource_delta_host_bytes":0,"resource_delta_vram_bytes":0}]
        })
    };
    std::fs::write(&b1, serde_json::to_vec(&bundle("b1", 0, 256, 128)).unwrap()).unwrap();
    std::fs::write(&b2, serde_json::to_vec(&bundle("b2", 1, 128, 64)).unwrap()).unwrap();
    let apply = |file: &std::path::Path| {
        Command::new(env!("CARGO_BIN_EXE_ramforge"))
            .args(["optimize-continuous","bundle","--file",file.to_str().unwrap(),
                "--config",config.to_str().unwrap(),"--journal",journal.to_str().unwrap(),
                "--host-budget","10000000","--confirm","--json"])
            .output().expect("apply bundle")
    };
    assert!(apply(&b1).status.success());
    let snap = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args(["supervisor","operations-snapshot","--journal",journal.to_str().unwrap(),"--json"])
        .output().expect("snapshot");
    assert!(snap.status.success());
    let snap: serde_json::Value = serde_json::from_slice(&snap.stdout).unwrap();
    assert!(apply(&b2).status.success());
    let ops = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args(["supervisor","operations","--journal",journal.to_str().unwrap(),"--json"])
        .output().expect("operations");
    assert!(ops.status.success());
    let ops: serde_json::Value = serde_json::from_slice(&ops.stdout).unwrap();
    assert_eq!(ops["snapshot_sequence"], snap["journal_sequence"]);
    assert!(ops["replayed_records"].as_u64().unwrap() > 0);
    assert_eq!(ops["operations"].as_array().unwrap().len(), 2);
    assert!(ops["problems"].as_array().unwrap().is_empty());

    // Optimization interrupted immediately after candidate application.
    let config2 = base.with_extension("config2.json");
    let journal2 = base.with_extension("journal2.jsonl");
    let state2 = base.with_extension("state2.json");
    let memory2 = base.with_extension("memory2.json");
    let baseline = base.with_extension("baseline.json");
    for path in [&config2, &journal2, &state2, &memory2, &baseline] {
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(format!("{}.ops.json", path.to_string_lossy()));
        let _ = std::fs::remove_file(format!("{}.ops.manifest", path.to_string_lossy()));
    }
    let base_run = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args(["schedule","continuous",&model(),"--context","512","--batch","512","--ubatch","512",
            "--max-tokens","2","--host-budget","512MiB","--headroom","32MiB",
            "--requests-json",requests.to_str().unwrap(),"--confirm","--json"])
        .output().expect("baseline run");
    assert!(base_run.status.success());
    std::fs::write(&baseline, &base_run.stdout).unwrap();
    std::fs::write(&b1, serde_json::to_vec(&bundle("b1", 0, 256, 128)).unwrap()).unwrap();
    let faulted = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args(["optimize-continuous","closed-loop",&model(),
            "--requests-json",requests.to_str().unwrap(),
            "--baseline",baseline.to_str().unwrap(),
            "--config",config2.to_str().unwrap(),
            "--bundle",b1.to_str().unwrap(),
            "--journal",journal2.to_str().unwrap(),
            "--state",state2.to_str().unwrap(),
            "--memory",memory2.to_str().unwrap(),
            "--host-budget","512MiB","--max-tokens","2","--fault-at","after-apply","--confirm"])
        .output().expect("faulted closed loop");
    assert_eq!(faulted.status.code(), Some(137));
    let reconcile = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args(["supervisor","reconcile","--config",config2.to_str().unwrap(),
            "--journal",journal2.to_str().unwrap(),"--json"])
        .output().expect("reconcile after apply fault");
    assert!(reconcile.status.success());
    let reconcile: serde_json::Value = serde_json::from_slice(&reconcile.stdout).unwrap();
    assert_eq!(reconcile["consistent"], false);
    assert_eq!(reconcile["missing_operation_versions"][0], 1);
    let repair = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args(["supervisor","reconcile","--config",config2.to_str().unwrap(),
            "--journal",journal2.to_str().unwrap(),"--repair","--confirm","--json"])
        .output().expect("repair");
    assert!(repair.status.success(), "{}", String::from_utf8_lossy(&repair.stderr));
    let repair: serde_json::Value = serde_json::from_slice(&repair.stdout).unwrap();
    assert_eq!(repair["consistent"], true);
    for path in [requests, config, journal, b1, b2, config2, journal2, state2, memory2, baseline] {
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(format!("{}.ops.json", path.to_string_lossy()));
        let _ = std::fs::remove_file(format!("{}.ops.manifest", path.to_string_lossy()));
    }
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn optimization_fault_phases_recover_without_unverified_promotion() {
    let root = std::env::temp_dir().join(format!(
        "ramforge-r117c6-faults-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let request = root.join("request.json");
    let baseline = root.join("baseline.json");
    let policy = root.join("policy.json");
    std::fs::write(
        &request,
        r#"[{"prompt":"Hello","max_tokens":2,"seed":1}]"#,
    )
    .unwrap();
    std::fs::write(
        &policy,
        serde_json::to_vec(&serde_json::json!({
            "min_samples": 1000,
            "min_improvement_bps": 300,
            "max_quality_regression_bps": 500,
            "max_latency_regression_bps": 1500,
            "cooldown_ms": 60000,
            "max_consecutive_changes": 3,
            "max_rollbacks": 2,
            "autonomy": "operator-authorized"
        }))
        .unwrap(),
    )
    .unwrap();
    let base_run = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "schedule",
            "continuous",
            &model(),
            "--context",
            "512",
            "--batch",
            "512",
            "--ubatch",
            "512",
            "--max-tokens",
            "2",
            "--host-budget",
            "512MiB",
            "--headroom",
            "32MiB",
            "--requests-json",
            request.to_str().unwrap(),
            "--confirm",
            "--json",
        ])
        .output()
        .expect("baseline run");
    assert!(
        base_run.status.success(),
        "baseline failed: {}",
        String::from_utf8_lossy(&base_run.stderr)
    );
    std::fs::write(&baseline, &base_run.stdout).unwrap();
    let bundle_value = serde_json::json!({
        "schema_version": 1,
        "proposal_id": "p1",
        "operation_id": "p1",
        "base_version": 0,
        "workload_scope": "smollm2",
        "authorization": "test",
        "reversible": true,
        "expiry_unix_ms": null,
        "changes": [{
            "parameter": "prefill_budget_tokens",
            "from": 256,
            "to": 128,
            "min_value": 1,
            "max_value": 4096,
            "confidence_bps": 9000,
            "evidence_count": 6,
            "stale": false,
            "resource_delta_host_bytes": 0,
            "resource_delta_vram_bytes": 0
        }]
    });
    let cleanup = |paths: &[&std::path::Path]| {
        for path in paths {
            let _ = std::fs::remove_file(path);
            let _ = std::fs::remove_file(format!("{}.ops.json", path.to_string_lossy()));
            let _ = std::fs::remove_file(format!("{}.ops.manifest", path.to_string_lossy()));
        }
    };
    let phases = [
        ("after-apply", 1u64, 128u64, false),
        ("after-verification", 1, 128, false),
        ("before-rollback", 1, 128, false),
        ("after-rollback", 2, 256, false),
        ("after-outcome", 2, 256, true),
    ];
    for (phase, expected_version, expected_prefill, durable_outcome) in phases {
        let dir = root.join(phase);
        std::fs::create_dir_all(&dir).unwrap();
        let config = dir.join("config.json");
        let journal = dir.join("journal.jsonl");
        let state = dir.join("feedback.json");
        let memory = dir.join("memory.json");
        let bundle = dir.join("bundle.json");
        std::fs::write(&bundle, serde_json::to_vec(&bundle_value).unwrap()).unwrap();
        let faulted = Command::new(env!("CARGO_BIN_EXE_ramforge"))
            .args([
                "optimize-continuous",
                "closed-loop",
                &model(),
                "--requests-json",
                request.to_str().unwrap(),
                "--baseline",
                baseline.to_str().unwrap(),
                "--config",
                config.to_str().unwrap(),
                "--bundle",
                bundle.to_str().unwrap(),
                "--journal",
                journal.to_str().unwrap(),
                "--state",
                state.to_str().unwrap(),
                "--memory",
                memory.to_str().unwrap(),
                "--policy",
                policy.to_str().unwrap(),
                "--host-budget",
                "512MiB",
                "--headroom",
                "32MiB",
                "--max-tokens",
                "2",
                "--fault-at",
                phase,
                "--confirm",
            ])
            .output()
            .expect("faulted closed loop");
        assert_eq!(
            faulted.status.code(),
            Some(137),
            "phase {phase} did not terminate at hook: {}",
            String::from_utf8_lossy(&faulted.stderr)
        );
        let config_value: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&config).unwrap()).unwrap();
        assert_eq!(config_value["version"], expected_version, "phase {phase}");
        assert_eq!(
            config_value["config"]["max_prefill_tokens"], expected_prefill,
            "phase {phase}"
        );
        if state.exists() {
            let state_value: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&state).unwrap()).unwrap();
            assert_ne!(
                state_value["status"], "promoted",
                "phase {phase} must not record unverified promotion"
            );
            if durable_outcome {
                assert_eq!(state_value["status"], "rollback");
                assert_eq!(state_value["rollbacks"], 1);
            }
        }
        let reconcile = Command::new(env!("CARGO_BIN_EXE_ramforge"))
            .args([
                "supervisor",
                "reconcile",
                "--config",
                config.to_str().unwrap(),
                "--journal",
                journal.to_str().unwrap(),
                "--json",
            ])
            .output()
            .expect("reconcile");
        assert!(reconcile.status.success());
        let reconcile: serde_json::Value = serde_json::from_slice(&reconcile.stdout).unwrap();
        if durable_outcome {
            assert_eq!(reconcile["consistent"], true, "phase {phase}");
            assert!(reconcile["pending_adaptations"]
                .as_array()
                .unwrap()
                .is_empty());
            let recorded = reconcile["recorded_operation_versions"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|value| value.as_u64())
                .collect::<Vec<_>>();
            assert!(recorded.contains(&1), "phase {phase}: {recorded:?}");
            assert!(recorded.contains(&2), "phase {phase}: {recorded:?}");
            assert!(!memory.exists(), "phase {phase} should stop before memory write");
        } else {
            assert_eq!(reconcile["consistent"], false, "phase {phase}");
            assert_eq!(reconcile["pending_adaptations"][0], "p1", "phase {phase}");
        }
        let repair = Command::new(env!("CARGO_BIN_EXE_ramforge"))
            .args([
                "supervisor",
                "reconcile",
                "--config",
                config.to_str().unwrap(),
                "--journal",
                journal.to_str().unwrap(),
                "--repair",
                "--confirm",
                "--json",
            ])
            .output()
            .expect("reconcile repair");
        assert!(
            repair.status.success(),
            "phase {phase}: {}",
            String::from_utf8_lossy(&repair.stderr)
        );
        let repair: serde_json::Value = serde_json::from_slice(&repair.stdout).unwrap();
        assert_eq!(repair["consistent"], true, "phase {phase}: {repair}");
        assert_eq!(
            repair["effective_configuration"]["config"]["max_prefill_tokens"], 256,
            "phase {phase} effective configuration must be baseline"
        );
        assert!(repair["pending_adaptations"]
            .as_array()
            .unwrap()
            .is_empty());
        assert!(repair["registry_problems"].as_array().unwrap().is_empty());
        if !durable_outcome {
            assert!(
                !repair["recovery_actions"].as_array().unwrap().is_empty(),
                "phase {phase} must report a recovery action"
            );
            let final_config: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&config).unwrap()).unwrap();
            assert_eq!(final_config["config"]["max_prefill_tokens"], 256);
        }
        let operations = Command::new(env!("CARGO_BIN_EXE_ramforge"))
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
        assert!(operations["problems"].as_array().unwrap().is_empty());
        assert!(!operations["operations"].as_array().unwrap().is_empty());
        cleanup(&[&config, &journal, &state, &memory, &bundle]);
    }
    // Uninterrupted rollback path records both candidate and rollback outcomes
    // and reconciles cleanly without recovery actions.
    let dir = root.join("normal-rollback");
    std::fs::create_dir_all(&dir).unwrap();
    let config = dir.join("config.json");
    let journal = dir.join("journal.jsonl");
    let state = dir.join("feedback.json");
    let memory = dir.join("memory.json");
    let bundle = dir.join("bundle.json");
    std::fs::write(&bundle, serde_json::to_vec(&bundle_value).unwrap()).unwrap();
    let normal = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "optimize-continuous",
            "closed-loop",
            &model(),
            "--requests-json",
            request.to_str().unwrap(),
            "--baseline",
            baseline.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--bundle",
            bundle.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--state",
            state.to_str().unwrap(),
            "--memory",
            memory.to_str().unwrap(),
            "--policy",
            policy.to_str().unwrap(),
            "--host-budget",
            "512MiB",
            "--headroom",
            "32MiB",
            "--max-tokens",
            "2",
            "--confirm",
            "--json",
        ])
        .output()
        .expect("normal rollback");
    assert!(
        normal.status.success(),
        "normal rollback failed: {}",
        String::from_utf8_lossy(&normal.stderr)
    );
    let normal_report: serde_json::Value = serde_json::from_slice(&normal.stdout).unwrap();
    assert_ne!(normal_report["decision"]["verdict"], "promote");
    let config_value: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&config).unwrap()).unwrap();
    assert_eq!(config_value["config"]["max_prefill_tokens"], 256);
    let reconcile = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "reconcile",
            "--config",
            config.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("reconcile normal rollback");
    assert!(reconcile.status.success());
    let reconcile: serde_json::Value = serde_json::from_slice(&reconcile.stdout).unwrap();
    assert_eq!(reconcile["consistent"], true, "{reconcile}");
    assert!(reconcile["pending_adaptations"].as_array().unwrap().is_empty());
    let state_value: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&state).unwrap()).unwrap();
    assert_eq!(state_value["status"], "rollback");
    assert_eq!(state_value["rollbacks"], 1);
    let operations = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "operations",
            "--journal",
            journal.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("operations normal rollback");
    assert!(operations.status.success());
    let operations: serde_json::Value = serde_json::from_slice(&operations.stdout).unwrap();
    assert!(operations["problems"].as_array().unwrap().is_empty());
    assert!(operations["operations"].as_array().unwrap().len() >= 2);
    cleanup(&[&config, &journal, &state, &memory, &bundle]);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn combined_supervisor_session_adaptation_and_registry_recovery() {
    let root = std::env::temp_dir().join(format!(
        "ramforge-r117c6-combined-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let requests = root.join("requests.json");
    let old_workloads = root.join("old-workloads.json");
    let new_workloads = root.join("new-workloads.json");
    let config = root.join("config.json");
    let new_config = root.join("config-v2.json");
    let journal = root.join("journal.jsonl");
    let state_path = root.join("state.json");
    let feedback_state = root.join("feedback.json");
    let memory = root.join("memory.json");
    let baseline = root.join("baseline.json");
    let bundle_a = root.join("bundle-a.json");
    let bundle_tail = root.join("bundle-tail.json");
    let bundle_crash = root.join("bundle-crash.json");
    let policy = root.join("policy.json");
    std::fs::write(
        &requests,
        r#"[{"prompt":"Hello","max_tokens":2,"seed":1}]"#,
    )
    .unwrap();
    let workload = |id: &str| {
        serde_json::json!([{
            "workload_id": id,
            "model_path": model(),
            "requests_json": requests.to_str().unwrap(),
            "priority": 1,
            "weight": 4,
            "estimated_host_bytes": 8388608,
            "headroom_bytes": 33554432
        }])
    };
    std::fs::write(
        &old_workloads,
        serde_json::to_vec(&workload("w1")).unwrap(),
    )
    .unwrap();
    std::fs::write(
        &new_workloads,
        serde_json::to_vec(&workload("w2")).unwrap(),
    )
    .unwrap();
    let bundle = |id: &str, base: u64, from: u64, to: u64| {
        serde_json::json!({
            "schema_version": 1,
            "proposal_id": id,
            "operation_id": id,
            "base_version": base,
            "workload_scope": "smollm2",
            "authorization": "test",
            "reversible": true,
            "expiry_unix_ms": null,
            "changes": [{
                "parameter": "prefill_budget_tokens",
                "from": from,
                "to": to,
                "min_value": 1,
                "max_value": 4096,
                "confidence_bps": 9000,
                "evidence_count": 6,
                "stale": false,
                "resource_delta_host_bytes": 0,
                "resource_delta_vram_bytes": 0
            }]
        })
    };
    std::fs::write(&bundle_a, serde_json::to_vec(&bundle("a", 0, 256, 128)).unwrap()).unwrap();
    std::fs::write(&new_config, serde_json::to_vec(&serde_json::json!({
        "schema_version": 1,
        "version": 2,
        "config": {"max_active": 4, "max_batch_tokens": 512, "max_prefill_tokens": 64, "policy": "balanced"},
        "updated_at_unix_ms": 0
    })).unwrap()).unwrap();
    std::fs::write(&bundle_tail, serde_json::to_vec(&bundle("tail", 2, 64, 32)).unwrap()).unwrap();
    std::fs::write(&bundle_crash, serde_json::to_vec(&bundle("crash", 3, 32, 16)).unwrap()).unwrap();
    std::fs::write(&policy, serde_json::to_vec(&serde_json::json!({
        "min_samples": 1000,
        "min_improvement_bps": 300,
        "max_quality_regression_bps": 500,
        "max_latency_regression_bps": 1500,
        "cooldown_ms": 60000,
        "max_consecutive_changes": 3,
        "max_rollbacks": 2,
        "autonomy": "operator-authorized"
    })).unwrap()).unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_ramforge"))
            .args(args)
            .output()
            .expect("ramforge command")
    };
    let apply = run(&[
        "optimize-continuous",
        "bundle",
        "--file",
        bundle_a.to_str().unwrap(),
        "--config",
        config.to_str().unwrap(),
        "--journal",
        journal.to_str().unwrap(),
        "--host-budget",
        "10000000",
        "--confirm",
        "--json",
    ]);
    assert!(
        apply.status.success(),
        "initial adaptation failed: {}",
        String::from_utf8_lossy(&apply.stderr)
    );
    let executed = run(&[
        "supervisor",
        "run",
        "--state",
        state_path.to_str().unwrap(),
        "--journal",
        journal.to_str().unwrap(),
        "--workloads",
        old_workloads.to_str().unwrap(),
        "--runtime-config",
        config.to_str().unwrap(),
        "--host-budget",
        "512MiB",
        "--max-active",
        "1",
        "--ticks",
        "1",
        "--execute",
        "--confirm",
        "--json",
    ]);
    assert!(
        executed.status.success(),
        "supervisor run failed: {}",
        String::from_utf8_lossy(&executed.stderr)
    );
    let executed: serde_json::Value = serde_json::from_slice(&executed.stdout).unwrap();
    assert_eq!(executed["snapshot"]["workloads"][0]["state"], "completed");
    assert_eq!(executed["snapshot"]["workloads"][0]["served_tokens"], 2);
    let w1_attempts = executed["snapshot"]["workloads"][0]["attempts"].as_u64().unwrap();
    let transition = run(&[
        "supervisor",
        "transition",
        "--state",
        state_path.to_str().unwrap(),
        "--journal",
        journal.to_str().unwrap(),
        "--new-workloads",
        new_workloads.to_str().unwrap(),
        "--old-config",
        config.to_str().unwrap(),
        "--new-config",
        new_config.to_str().unwrap(),
        "--host-budget",
        "512MiB",
        "--max-active",
        "1",
        "--drain-ticks",
        "2",
        "--new-ticks",
        "1",
        "--confirm",
        "--json",
    ]);
    assert!(
        transition.status.success(),
        "transition failed: {}",
        String::from_utf8_lossy(&transition.stderr)
    );
    let transition: serde_json::Value = serde_json::from_slice(&transition.stdout).unwrap();
    assert!(transition["snapshot"]["session_generation"].as_u64().unwrap() >= 1);
    // Align the config store with the transitioned snapshot version.
    let bundle_b = root.join("bundle-b.json");
    std::fs::write(&bundle_b, serde_json::to_vec(&bundle("b", 1, 128, 64)).unwrap()).unwrap();
    let align_b = run(&[
        "optimize-continuous",
        "bundle",
        "--file",
        bundle_b.to_str().unwrap(),
        "--config",
        config.to_str().unwrap(),
        "--journal",
        journal.to_str().unwrap(),
        "--host-budget",
        "10000000",
        "--confirm",
        "--json",
    ]);
    assert!(
        align_b.status.success(),
        "align adaptation failed: {}",
        String::from_utf8_lossy(&align_b.stderr)
    );
    let snapshot = run(&[
        "supervisor",
        "operations-snapshot",
        "--journal",
        journal.to_str().unwrap(),
        "--json",
    ]);
    assert!(snapshot.status.success());
    let snapshot: serde_json::Value = serde_json::from_slice(&snapshot.stdout).unwrap();
    let snapshot_sequence = snapshot["journal_sequence"].as_u64().unwrap();
    let tail = run(&[
        "optimize-continuous",
        "bundle",
        "--file",
        bundle_tail.to_str().unwrap(),
        "--config",
        config.to_str().unwrap(),
        "--journal",
        journal.to_str().unwrap(),
        "--host-budget",
        "10000000",
        "--confirm",
        "--json",
    ]);
    assert!(
        tail.status.success(),
        "tail adaptation failed: {}",
        String::from_utf8_lossy(&tail.stderr)
    );
    let operations = run(&[
        "supervisor",
        "operations",
        "--journal",
        journal.to_str().unwrap(),
        "--json",
    ]);
    assert!(operations.status.success());
    let operations: serde_json::Value = serde_json::from_slice(&operations.stdout).unwrap();
    assert_eq!(operations["snapshot_sequence"], snapshot_sequence);
    let replayed = operations["replayed_records"].as_u64().unwrap();
    assert!(replayed > 0, "registry tail was not replayed: {operations}");
    assert!(operations["problems"].as_array().unwrap().is_empty());
    assert!(operations["operations"].as_array().unwrap().len() >= 3);
    // Baseline report for the interrupted closed-loop optimization.
    let base_run = run(&[
        "schedule",
        "continuous",
        &model(),
        "--context",
        "512",
        "--batch",
        "512",
        "--ubatch",
        "512",
        "--max-tokens",
        "2",
        "--host-budget",
        "512MiB",
        "--headroom",
        "32MiB",
        "--requests-json",
        requests.to_str().unwrap(),
        "--confirm",
        "--json",
    ]);
    assert!(base_run.status.success());
    std::fs::write(&baseline, &base_run.stdout).unwrap();
    let crash = run(&[
        "optimize-continuous",
        "closed-loop",
        &model(),
        "--requests-json",
        requests.to_str().unwrap(),
        "--baseline",
        baseline.to_str().unwrap(),
        "--config",
        config.to_str().unwrap(),
        "--bundle",
        bundle_crash.to_str().unwrap(),
        "--journal",
        journal.to_str().unwrap(),
        "--state",
        feedback_state.to_str().unwrap(),
        "--memory",
        memory.to_str().unwrap(),
        "--policy",
        policy.to_str().unwrap(),
        "--host-budget",
        "512MiB",
        "--headroom",
        "32MiB",
        "--max-tokens",
        "2",
        "--fault-at",
        "before-rollback",
        "--confirm",
    ]);
    assert_eq!(crash.status.code(), Some(137));
    let config_after_crash: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&config).unwrap()).unwrap();
    assert_eq!(config_after_crash["config"]["max_prefill_tokens"], 16);
    let reconcile = run(&[
        "supervisor",
        "reconcile",
        "--config",
        config.to_str().unwrap(),
        "--journal",
        journal.to_str().unwrap(),
        "--json",
    ]);
    assert!(reconcile.status.success());
    let reconcile: serde_json::Value = serde_json::from_slice(&reconcile.stdout).unwrap();
    assert_eq!(reconcile["consistent"], false);
    assert_eq!(reconcile["pending_adaptations"][0], "crash");
    let repair = run(&[
        "supervisor",
        "reconcile",
        "--config",
        config.to_str().unwrap(),
        "--journal",
        journal.to_str().unwrap(),
        "--repair",
        "--confirm",
        "--json",
    ]);
    assert!(
        repair.status.success(),
        "combined reconcile repair failed: {}",
        String::from_utf8_lossy(&repair.stderr)
    );
    let repair: serde_json::Value = serde_json::from_slice(&repair.stdout).unwrap();
    assert_eq!(repair["consistent"], true, "{repair}");
    assert_eq!(
        repair["effective_configuration"]["config"]["max_prefill_tokens"],
        32
    );
    assert!(repair["pending_adaptations"].as_array().unwrap().is_empty());
    assert!(repair["registry_problems"].as_array().unwrap().is_empty());
    assert!(!repair["recovery_actions"].as_array().unwrap().is_empty());
    let operations = run(&[
        "supervisor",
        "operations",
        "--journal",
        journal.to_str().unwrap(),
        "--json",
    ]);
    assert!(operations.status.success());
    let operations: serde_json::Value = serde_json::from_slice(&operations.stdout).unwrap();
    assert!(operations["problems"].as_array().unwrap().is_empty());
    let operation_states = operations["operations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|operation| operation["state"].as_str().unwrap().to_string())
        .collect::<Vec<_>>();
    assert!(operation_states.iter().any(|state| state == "completed"));
    assert!(operation_states.iter().any(|state| state == "failed"));
    // Recovery of the supervisor state preserves completed work provenance and
    // never replays the completed workload.
    let recovered = run(&[
        "supervisor",
        "recover",
        "--state",
        state_path.to_str().unwrap(),
        "--journal",
        journal.to_str().unwrap(),
        "--json",
    ]);
    assert!(
        recovered.status.success(),
        "supervisor recover failed: {}",
        String::from_utf8_lossy(&recovered.stderr)
    );
    let status = run(&[
        "supervisor",
        "status",
        "--state",
        state_path.to_str().unwrap(),
        "--journal",
        journal.to_str().unwrap(),
        "--json",
    ]);
    assert!(status.status.success());
    let status: serde_json::Value = serde_json::from_slice(&status.stdout).unwrap();
    let w1 = status["snapshot"]["workloads"]
        .as_array()
        .unwrap()
        .iter()
        .find(|workload| workload["workload_id"] == "w1")
        .unwrap();
    assert_eq!(w1["state"], "completed");
    assert_eq!(w1["served_tokens"], 2);
    assert_eq!(w1["attempts"], w1_attempts);
    assert_eq!(status["journal_health"]["corrupt_records"], 0);
    assert_eq!(status["journal_health"]["trailing_incomplete"], 0);
    assert_eq!(status["journal_health"]["duplicate_records"], 0);
    assert_eq!(status["journal_health"]["out_of_order_records"], 0);
    let runtime_status = run(&[
        "supervisor",
        "runtime-status",
        "--state",
        state_path.to_str().unwrap(),
        "--journal",
        journal.to_str().unwrap(),
        "--config",
        config.to_str().unwrap(),
        "--feedback-state",
        feedback_state.to_str().unwrap(),
        "--json",
    ]);
    assert!(
        runtime_status.status.success(),
        "runtime status failed: {}",
        String::from_utf8_lossy(&runtime_status.stderr)
    );
    let runtime_status: serde_json::Value =
        serde_json::from_slice(&runtime_status.stdout).unwrap();
    assert_eq!(runtime_status["system_memory"]["source"], "procfs:/proc/meminfo");
    assert_eq!(runtime_status["system_memory"]["units"], "bytes");
    assert_eq!(runtime_status["system_memory"]["semantics"], "observed");
    assert!(runtime_status["live_metrics"]["requests"].is_null());
    assert_eq!(
        runtime_status["unsupported_metrics"]["requests"]["status"],
        "unsupported"
    );
    assert_eq!(
        runtime_status["unsupported_metrics"]["kv"]["status"],
        "unsupported"
    );
    assert!(runtime_status["logical_reservations"]
        .as_array()
        .unwrap()
        .iter()
        .all(|reservation| reservation["semantics"] == "logical_estimate"));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn continuous_duration_mode_replenishes_drains_and_reports_target() {
    let root = std::env::temp_dir().join(format!(
        "ramforge-r117-duration-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let requests = root.join("requests.json");
    std::fs::write(
        &requests,
        serde_json::to_vec(&serde_json::json!([
            {"prompt": "The capital of France is", "max_tokens": 4, "seed": 1, "weight": 4},
            {"prompt": "Name three primary colors:", "max_tokens": 4, "seed": 2, "weight": 2}
        ]))
        .unwrap(),
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "schedule",
            "continuous",
            &model(),
            "--context",
            "512",
            "--batch",
            "512",
            "--ubatch",
            "512",
            "--max-active",
            "2",
            "--max-queue",
            "32",
            "--max-batch-tokens",
            "512",
            "--max-prefill-tokens",
            "128",
            "--max-iterations",
            "50000",
            "--duration-seconds",
            "3",
            "--max-tokens",
            "4",
            "--host-budget",
            "512MiB",
            "--headroom",
            "32MiB",
            "--requests-json",
            requests.to_str().unwrap(),
            "--confirm",
            "--json",
        ])
        .output()
        .expect("run duration continuous session");
    assert!(
        output.status.success(),
        "duration session failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["state"], "completed");
    assert_eq!(report["target_duration_ms"], 3000);
    assert_eq!(report["duration_reached"], true);
    assert_eq!(report["drained"], true);
    assert_eq!(report["reconciliation"]["ledger_active_bytes"], 0);
    assert_eq!(report["reconciliation"]["sequences_remaining"], 0);
    assert_eq!(report["totals"]["failed"], 0);
    assert_eq!(report["totals"]["rejected"], 0);
    assert_eq!(report["totals"]["cancelled"], 0);
    assert!(report["totals"]["wall_ns"].as_u64().unwrap() >= 3_000_000_000);
    assert!(report["replenished_requests"].as_u64().unwrap() > 0);
    assert_eq!(report["totals"]["completed"], report["totals"]["submitted"]);
    assert!(report["outcomes"].as_array().unwrap().len() > 2);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn endurance_scenario_smoke_replenishes_adapts_recovers_and_verifies() {
    let dir = std::env::temp_dir().join(format!(
        "ramforge-r1018-endurance-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("docs/handoff/R10_17C4_SOAK_WORKLOAD.json");
    let run = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "endurance",
            "run",
            &model(),
            "--requests-json",
            root.to_str().unwrap(),
            "--dir",
            dir.to_str().unwrap(),
            "--target-seconds",
            "60",
            "--max-segment-seconds",
            "10",
            "--checkpoint-interval-seconds",
            "2",
            "--template-count",
            "2",
            "--scenario-max-tokens",
            "2",
            "--context",
            "512",
            "--batch",
            "512",
            "--ubatch",
            "512",
            "--max-tokens",
            "2",
            "--host-budget",
            "512MiB",
            "--max-active",
            "4",
            "--confirm",
            "--json",
        ])
        .output()
        .expect("run endurance smoke");
    assert!(
        run.status.success(),
        "endurance smoke failed: {}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let verify = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "endurance",
            "verify",
            dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("verify endurance smoke");
    assert!(
        verify.status.success(),
        "endurance verify failed: {}{}",
        String::from_utf8_lossy(&verify.stdout),
        String::from_utf8_lossy(&verify.stderr)
    );
    let verify: serde_json::Value = serde_json::from_slice(&verify.stdout).unwrap();
    assert_eq!(verify["passed"], true);
    assert_eq!(verify["all_outcomes_attributed"], true);
    assert_eq!(verify["adaptation_events"], 2);
    assert_eq!(verify["transition_events"], 2);
    assert_eq!(verify["fault_recovery_events"], 2);
    assert_eq!(verify["registry_snapshot_fault_events"], 1);
    assert_eq!(verify["cleanup_ok"], true);
    assert_eq!(verify["final_state_ok"], true);
    assert!(verify["completed"].as_u64().unwrap() > 0);
    assert!(verify["replenished_requests"].as_u64().unwrap() > 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn supervisor_shutdown_drains_real_qwen_workload_with_bounded_latency() {
    let base = std::env::temp_dir().join(format!(
        "ramforge-m1-real-drain-{}",
        std::process::id()
    ));
    let requests = base.with_extension("requests.json");
    let workloads = base.with_extension("workloads.json");
    let state = base.with_extension("state.json");
    let journal = base.with_extension("journal.jsonl");
    let config = base.with_extension("config.json");
    for path in [&requests, &workloads, &state, &journal, &config] {
        let _ = std::fs::remove_file(path);
    }
    let _ = std::fs::remove_file(format!("{}.ops.json", journal.to_string_lossy()));
    let _ = std::fs::remove_file(format!("{}.ops.manifest", journal.to_string_lossy()));
    std::fs::write(
        &requests,
        r#"[{"prompt":"Name three primary colors:","max_tokens":2,"arrival_iteration":0,"seed":1}]"#,
    )
    .unwrap();
    let workload = serde_json::json!([
        {
            "workload_id": "w1",
            "model_path": model(),
            "requests_json": requests.to_str().unwrap(),
            "priority": 1,
            "weight": 4,
            "estimated_host_bytes": 8388608,
            "headroom_bytes": 33554432
        }
    ]);
    std::fs::write(&workloads, serde_json::to_vec(&workload).unwrap()).unwrap();
    std::fs::write(
        &config,
        r#"{"schema_version":1,"version":1,"config":{"max_active":4,"max_batch_tokens":512,"max_prefill_tokens":128,"policy":"balanced"},"updated_at_unix_ms":0}"#,
    )
    .unwrap();
    let admit = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "run",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--workloads",
            workloads.to_str().unwrap(),
            "--runtime-config",
            config.to_str().unwrap(),
            "--host-budget",
            "512MiB",
            "--max-active",
            "1",
            "--ticks",
            "1",
            "--json",
        ])
        .output()
        .expect("admit workload");
    assert!(
        admit.status.success(),
        "admit failed: {}",
        String::from_utf8_lossy(&admit.stderr)
    );
    let admit_report: serde_json::Value = serde_json::from_slice(&admit.stdout).unwrap();
    assert_eq!(admit_report["snapshot"]["workloads"][0]["state"], "admitted");
    assert_eq!(
        admit_report["snapshot"]["last_startup_reconciliation"]["consistent"],
        true
    );

    let started = std::time::Instant::now();
    let shutdown = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "shutdown",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--drain-timeout-seconds",
            "30",
            "--runtime-config",
            config.to_str().unwrap(),
            "--confirm",
            "--json",
        ])
        .output()
        .expect("graceful shutdown");
    let elapsed_ms = started.elapsed().as_millis() as u64;
    assert!(
        shutdown.status.success(),
        "shutdown failed: {}",
        String::from_utf8_lossy(&shutdown.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&shutdown.stdout).unwrap();
    println!(
        "M1_REAL_DRAIN_SHUTDOWN_LATENCY_MS={elapsed_ms} CHILD_CLEANUP={}",
        value["shutdown_report"]["child_processes"]
    );
    assert_eq!(value["state"], "stopped", "{value}");
    assert_eq!(value["clean_shutdown"], true, "{value}");
    assert_eq!(value["shutdown_report"]["clean_shutdown"], true, "{value}");
    assert_eq!(value["shutdown_report"]["drain_state"], "drained");
    assert_eq!(value["shutdown_report"]["deadline_exceeded"], false);
    assert_eq!(
        value["shutdown_report"]["drained_workloads"][0],
        "w1"
    );
    assert_eq!(value["workloads"][0]["state"], "completed", "{value}");
    assert!(value["workloads"][0]["served_tokens"].as_u64().unwrap_or(0) > 0);
    assert_eq!(value["shutdown_report"]["ledger_active_bytes"], 0);
    assert_eq!(value["shutdown_report"]["sequences_remaining"], 0);
    assert_eq!(value["shutdown_report"]["resource_cleanup_ok"], true);
    assert_eq!(
        value["shutdown_report"]["child_processes"]["state"],
        "all-owned-reaped",
        "{value}"
    );
    let owned = value["shutdown_report"]["child_processes"]["owned"]
        .as_u64()
        .unwrap_or(0);
    let reaped = value["shutdown_report"]["child_processes"]["reaped"]
        .as_u64()
        .unwrap_or(0);
    assert!(owned >= 1, "{value}");
    assert_eq!(owned, reaped, "{value}");
    assert_eq!(
        value["shutdown_report"]["child_processes"]["outstanding"],
        0
    );
    let journal_text = std::fs::read_to_string(&journal).unwrap();
    assert_eq!(
        journal_text
            .lines()
            .filter(|line| line.contains("\"kind\":\"workload_completed\""))
            .count(),
        1
    );
    assert_eq!(
        journal_text
            .lines()
            .filter(|line| line.contains("\"kind\":\"supervisor_shutdown\""))
            .count(),
        1
    );
    let records_before_repeat = journal_text.lines().count();
    let repeat = Command::new(env!("CARGO_BIN_EXE_ramforge"))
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
        .expect("repeat shutdown");
    assert!(
        repeat.status.success(),
        "{}",
        String::from_utf8_lossy(&repeat.stderr)
    );
    let repeat: serde_json::Value = serde_json::from_slice(&repeat.stdout).unwrap();
    assert_eq!(repeat["clean_shutdown"], true);
    assert_eq!(repeat["shutdown_report"]["already_stopped"], true);
    assert_eq!(
        std::fs::read_to_string(&journal).unwrap().lines().count(),
        records_before_repeat
    );
    // No owned child process remains referencing this workload's requests file.
    let needle = requests.to_string_lossy().to_string();
    let mut lingering = Vec::new();
    if let Ok(entries) = std::fs::read_dir("/proc") {
        for entry in entries.flatten() {
            let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
                continue;
            };
            let Ok(cmdline) = std::fs::read(format!("/proc/{pid}/cmdline")) else {
                continue;
            };
            let cmdline = String::from_utf8_lossy(&cmdline).replace('\0', " ");
            if cmdline.contains(&needle) {
                lingering.push(pid);
            }
        }
    }
    assert!(lingering.is_empty(), "lingering children: {lingering:?}");
    for path in [&requests, &workloads, &config] {
        let _ = std::fs::remove_file(path);
    }
    let _ = std::fs::remove_file(&journal);
    let _ = std::fs::remove_file(journal.with_extension("lock"));
    let _ = std::fs::remove_file(format!("{}.ops.json", journal.to_string_lossy()));
    let _ = std::fs::remove_file(format!("{}.ops.manifest", journal.to_string_lossy()));
    let _ = std::fs::remove_file(&state);
    let _ = std::fs::remove_file(format!("{}.manifest", state.to_string_lossy()));
    for generation in
        ramforge_runtime::runtime_intel::snapshot_generations(&state).unwrap_or_default()
    {
        let _ = std::fs::remove_file(format!("{}.gen.{generation}", state.to_string_lossy()));
    }
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn supervisor_shutdown_timeout_kills_reaps_real_child_and_reports_recovery_required() {
    let base = std::env::temp_dir().join(format!(
        "ramforge-m1-real-timeout-{}",
        std::process::id()
    ));
    let requests = base.with_extension("requests.json");
    let workloads = base.with_extension("workloads.json");
    let state = base.with_extension("state.json");
    let journal = base.with_extension("journal.jsonl");
    let config = base.with_extension("config.json");
    for path in [&requests, &workloads, &state, &journal, &config] {
        let _ = std::fs::remove_file(path);
    }
    std::fs::write(
        &requests,
        r#"[{"prompt":"The capital of France is","max_tokens":2,"arrival_iteration":0,"seed":1}]"#,
    )
    .unwrap();
    let workload = serde_json::json!([
        {
            "workload_id": "w-timeout",
            "model_path": model(),
            "requests_json": requests.to_str().unwrap(),
            "priority": 1,
            "weight": 1,
            "estimated_host_bytes": 8388608,
            "headroom_bytes": 33554432
        }
    ]);
    std::fs::write(&workloads, serde_json::to_vec(&workload).unwrap()).unwrap();
    std::fs::write(
        &config,
        r#"{"schema_version":1,"version":1,"config":{"max_active":4,"max_batch_tokens":512,"max_prefill_tokens":128,"policy":"balanced"},"updated_at_unix_ms":0}"#,
    )
    .unwrap();
    let admit = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "run",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--workloads",
            workloads.to_str().unwrap(),
            "--runtime-config",
            config.to_str().unwrap(),
            "--host-budget",
            "512MiB",
            "--max-active",
            "1",
            "--ticks",
            "1",
            "--json",
        ])
        .output()
        .expect("admit timeout workload");
    assert!(
        admit.status.success(),
        "admit failed: {}",
        String::from_utf8_lossy(&admit.stderr)
    );
    let started = std::time::Instant::now();
    let shutdown = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "supervisor",
            "shutdown",
            "--state",
            state.to_str().unwrap(),
            "--journal",
            journal.to_str().unwrap(),
            "--drain-timeout-ms",
            "50",
            "--runtime-config",
            config.to_str().unwrap(),
            "--confirm",
            "--json",
        ])
        .output()
        .expect("timeout shutdown");
    let elapsed_ms = started.elapsed().as_millis() as u64;
    assert!(
        shutdown.status.success(),
        "shutdown failed: {}",
        String::from_utf8_lossy(&shutdown.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&shutdown.stdout).unwrap();
    println!(
        "M1_REAL_TIMEOUT_SHUTDOWN_LATENCY_MS={elapsed_ms} CHILD_CLEANUP={}",
        value["shutdown_report"]["child_processes"]
    );
    assert_eq!(value["state"], "stopped", "{value}");
    assert_eq!(value["clean_shutdown"], false, "{value}");
    assert_eq!(value["shutdown_report"]["deadline_exceeded"], true, "{value}");
    assert_eq!(
        value["shutdown_report"]["drain_state"],
        "deadline_exceeded"
    );
    assert_eq!(
        value["shutdown_report"]["recovery_required_workloads"][0],
        "w-timeout"
    );
    assert_eq!(
        value["shutdown_report"]["pending_recovery"][0],
        "w-timeout"
    );
    assert_eq!(value["workloads"][0]["state"], "recovery_required");
    assert!(value["shutdown_report"]["reasons"]
        .as_array()
        .unwrap()
        .iter()
        .any(|reason| reason.as_str().unwrap_or("").contains("deadline")));
    let child_state = value["shutdown_report"]["child_processes"]["state"]
        .as_str()
        .unwrap();
    assert!(
        child_state == "all-owned-reaped" || child_state == "none-owned",
        "{value}"
    );
    if child_state == "all-owned-reaped" {
        let owned = value["shutdown_report"]["child_processes"]["owned"]
            .as_u64()
            .unwrap();
        let reaped = value["shutdown_report"]["child_processes"]["reaped"]
            .as_u64()
            .unwrap();
        assert!(owned >= 1, "{value}");
        assert_eq!(owned, reaped, "{value}");
    }
    assert_eq!(value["shutdown_report"]["child_processes"]["outstanding"], 0);
    let needle = requests.to_string_lossy().to_string();
    let mut lingering = Vec::new();
    if let Ok(entries) = std::fs::read_dir("/proc") {
        for entry in entries.flatten() {
            let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
                continue;
            };
            let Ok(cmdline) = std::fs::read(format!("/proc/{pid}/cmdline")) else {
                continue;
            };
            let cmdline = String::from_utf8_lossy(&cmdline).replace('\0', " ");
            if cmdline.contains(&needle) {
                lingering.push(pid);
            }
        }
    }
    assert!(lingering.is_empty(), "lingering children: {lingering:?}");
    for path in [&requests, &workloads, &config] {
        let _ = std::fs::remove_file(path);
    }
    let _ = std::fs::remove_file(&journal);
    let _ = std::fs::remove_file(journal.with_extension("lock"));
    let _ = std::fs::remove_file(format!("{}.ops.json", journal.to_string_lossy()));
    let _ = std::fs::remove_file(format!("{}.ops.manifest", journal.to_string_lossy()));
    let _ = std::fs::remove_file(&state);
    let _ = std::fs::remove_file(format!("{}.manifest", state.to_string_lossy()));
    for generation in
        ramforge_runtime::runtime_intel::snapshot_generations(&state).unwrap_or_default()
    {
        let _ = std::fs::remove_file(format!("{}.gen.{generation}", state.to_string_lossy()));
    }
}
