//! Read-only CUDA paged-KV status CLI validation.
//!
//! The opt-in test needs a local GGUF model and the verified CUDA native
//! build; it never initializes a GPU runtime or downloads assets.

use std::path::PathBuf;
use std::process::Command;

fn ramforge() -> Command {
    Command::new(env!("CARGO_BIN_EXE_ramforge"))
}

#[test]
fn cuda_paged_status_rejects_missing_model_without_runtime_init() {
    let output = ramforge()
        .args([
            "kv",
            "cuda-paged-status",
            "/definitely/not/a/model.gguf",
            "--json",
        ])
        .output()
        .expect("run ramforge");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("model read failed") || stderr.contains("model"),
        "unexpected stderr: {stderr}"
    );
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL=<local GGUF>, CUDA build and no GPU initialization"]
fn cuda_paged_status_json_is_read_only_and_reports_uninitialized() {
    let Some(model) = std::env::var_os("FORGE_TEST_MODEL").map(PathBuf::from) else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    if !model.is_file() {
        eprintln!("SKIP: model not found at {}", model.display());
        return;
    }
    let model_text = model.to_string_lossy().into_owned();
    let output = ramforge()
        .args([
            "kv",
            "cuda-paged-status",
            &model_text,
            "--device",
            "cuda:0",
            "--block-tokens",
            "3",
            "--kv-type",
            "f16",
            "--vram-headroom",
            "128MiB",
            "--max-free-blocks",
            "0",
            "--eviction-policy",
            "evict-free-lru",
            "--json",
        ])
        .output()
        .expect("run ramforge");
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let value: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("status JSON");
    assert_eq!(value["schema_version"], 1);
    assert_eq!(value["operational_state"], "uninitialized");
    assert_eq!(value["runtime_initialized"], false);
    assert_eq!(value["execution_usable"], false);
    assert_eq!(value["model_configuration_capability"], "supported");
    assert_eq!(
        value["model_configuration_diagnostic"]["code"],
        "supported"
    );
    assert_eq!(
        value["model_configuration_diagnostic"]["supported_architectures"],
        serde_json::json!(["llama", "qwen2", "qwen2moe"])
    );
    assert_eq!(value["model_configuration_diagnostic"]["block_tokens"], 3);
    assert!(value["capacity_assessment"].is_object());
    assert!(value["capacity_assessment"]["code"].as_str().is_some());
    assert_eq!(value["capacity_assessment"]["schema_version"], 1);
    assert_eq!(value["capacity_assessment"]["kv_type_k"], "f16");
    assert_eq!(value["capacity_assessment"]["kv_type_v"], "f16");
    assert_eq!(value["capacity_assessment"]["block_tokens"], 3);
    assert!(value["capacity_assessment"]["block_bytes"].as_u64().unwrap_or(0) > 0);
    assert_eq!(value["capacity_assessment"]["context_max_tokens"], 32768);
    assert!(value["capacity_assessment"]["blocks_required_for_context_max"].as_u64().unwrap_or(0) > 0);
    assert!(value["capacity_assessment"]["capacity_information"].as_str().is_some());
    assert!(value["layout"].is_object());
    assert_eq!(value["admission_evaluated"], false);
    assert!(value["admission_preflight"].is_null());
    assert!(
        value["native_paged_kv_capability"] == "requires_probe"
            || value["native_paged_kv_capability"] == "unavailable"
    );
    if let Some(discovery) = value["device_discovery"].as_object() {
        assert_eq!(discovery["runtime_initialized"], false);
        assert_eq!(discovery["execution_usable"], false);
        if let Some(selected) = discovery["selected_device"].as_object() {
            assert_eq!(selected["initialized"], false);
        }
    }

    // Human output is equally explicit that no runtime initialization occurred.
    let human = ramforge()
        .args([
            "kv",
            "cuda-paged-status",
            &model_text,
            "--device",
            "cuda:0",
            "--block-tokens",
            "3",
            "--kv-type",
            "f16",
            "--vram-headroom",
            "128MiB",
            "--max-free-blocks",
            "0",
            "--eviction-policy",
            "evict-free-lru",
        ])
        .output()
        .expect("run ramforge human");
    assert!(
        human.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&human.stderr)
    );
    let stdout = String::from_utf8_lossy(&human.stdout);
    assert!(stdout.contains("read-only status"), "{stdout}");
    assert!(stdout.contains("state=uninitialized"), "{stdout}");
    assert!(stdout.contains("model_diagnostic: code=supported"), "{stdout}");
    assert!(stdout.contains("capacity_assessment: code="), "{stdout}");
    assert!(stdout.contains("information="), "{stdout}");
    assert!(stdout.contains("kv=f16/f16"), "{stdout}");
    assert!(stdout.contains("block_tokens=3"), "{stdout}");
    assert!(stdout.contains("required_context_blocks="), "{stdout}");
    assert!(stdout.contains("runtime_initialized=false"), "{stdout}");
    assert!(stdout.contains("execution_usable=false"), "{stdout}");
    assert!(stdout.contains("evaluated=false"), "{stdout}");
    eprintln!("cuda paged KV read-only status CLI OK: state=uninitialized runtime_initialized=false admission_evaluated=false");
}

#[test]
fn cuda_paged_status_rejects_invalid_kv_and_block_config_without_model_load() {
    for args in [
        vec![
            "kv",
            "cuda-paged-status",
            "/definitely/not/a/model.gguf",
            "--kv-type",
            "q8_0",
            "--json",
        ],
        vec![
            "kv",
            "cuda-paged-status",
            "/definitely/not/a/model.gguf",
            "--block-tokens",
            "0",
            "--json",
        ],
        vec![
            "kv",
            "cuda-paged-status",
            "/definitely/not/a/model.gguf",
            "--vram",
            "1MiB",
            "--vram-headroom",
            "2MiB",
            "--json",
        ],
    ] {
        let output = ramforge().args(args).output().expect("run ramforge");
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("configuration error"),
            "expected typed configuration failure, got: {stderr}"
        );
        assert!(
            stderr.contains("quantized KV dtype")
                || stderr.contains("block_tokens")
                || stderr.contains("vram_headroom_bytes"),
            "expected specific diagnostic, got: {stderr}"
        );
    }
}
