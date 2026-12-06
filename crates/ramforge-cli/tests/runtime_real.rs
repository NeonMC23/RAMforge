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
