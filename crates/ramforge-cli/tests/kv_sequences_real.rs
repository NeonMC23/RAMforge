//! Real multi-sequence probe. Requires a local model and native libraries.
//!
//! Run explicitly:
//! `FORGE_TEST_MODEL=/path/model.gguf cargo test -p ramforge-cli --test kv_sequences_real -- --ignored`

use std::process::Command;

#[test]
#[ignore = "requires FORGE_TEST_MODEL and native llama.cpp libraries"]
fn batched_multi_sequence_matches_sequential_and_reverse_order() {
    let model = std::env::var("FORGE_TEST_MODEL").expect("FORGE_TEST_MODEL must point to a GGUF");
    let output = Command::new(env!("CARGO_BIN_EXE_ramforge"))
        .args([
            "kv",
            "sequences",
            &model,
            "--context",
            "512",
            "--sequences",
            "3",
            "--prompt",
            "The capital of France is",
            "--prompt",
            "Name three primary colors:",
            "--prompt",
            "2 + 2 =",
            "--generate",
            "2",
            "--batched",
            "--json",
        ])
        .output()
        .expect("run ramforge kv sequences");
    assert!(
        output.status.success(),
        "command failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("parse sequence report");
    assert_eq!(report["forward"]["batched"], true);
    assert_eq!(report["forward"]["effective_sequence_max"], 3);
    assert_eq!(
        report["isolation_and_mode_agreement"], true,
        "unexpected report: {report}"
    );
}
