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
