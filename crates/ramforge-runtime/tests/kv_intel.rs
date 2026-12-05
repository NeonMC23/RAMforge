//! R6 KV intelligence integration tests that do not require a native model.

use ramforge_runtime::intelligence::quality::QualityStatus;
use ramforge_runtime::kv_intel::{
    format_matrix, format_supported, KvQualityComparison, KvRegistry, KvSupport,
    KV_REGISTRY_SCHEMA_VERSION,
};

#[test]
fn format_matrix_reports_quantized_and_unquantized_formats() {
    let matrix = format_matrix();
    assert_eq!(matrix.len(), 8);
    let q4 = matrix.iter().find(|entry| entry.format == "q4_0").unwrap();
    assert!(q4.quantized);
    assert!(q4.requires_flash_attention);
    let bf16 = matrix.iter().find(|entry| entry.format == "bf16").unwrap();
    assert!(!bf16.quantized);
    assert!(!bf16.requires_flash_attention);
}

#[test]
fn quantized_formats_require_flash_and_head_alignment() {
    let (status, notes) =
        format_supported(ramforge_runtime::KvCacheType::Q8_0, 128, 128, false, false);
    assert_eq!(status, KvSupport::Unsupported);
    assert!(notes.iter().any(|note| note.contains("flash")));
    let (status, _) = format_supported(ramforge_runtime::KvCacheType::Q8_0, 100, 128, true, false);
    assert_eq!(status, KvSupport::Unsupported);
    let (status, _) = format_supported(ramforge_runtime::KvCacheType::Q8_0, 128, 128, true, false);
    assert_eq!(status, KvSupport::SupportedWithRestrictions);
}

fn evidence(status: QualityStatus, context: u32, backend: &str) -> KvQualityComparison {
    KvQualityComparison {
        schema_version: KV_REGISTRY_SCHEMA_VERSION,
        model_fingerprint: Some("model".to_string()),
        hardware_fingerprint: "hardware".to_string(),
        backend: backend.to_string(),
        reference_format: "f16".to_string(),
        candidate_format: "q8_0".to_string(),
        context_tokens: context,
        sequences: 1,
        prompt: "p".to_string(),
        status,
        exact_matches: 1,
        prompts: 1,
        token_agreement_bps: if status == QualityStatus::ExactValidated {
            10_000
        } else {
            500
        },
        token_edit_similarity_bps: 10_000,
        text_similarity_bps: Some(10_000),
        captured_at_unix_ms: Some(1),
        limitations: Vec::new(),
    }
}

#[test]
fn quality_gate_is_scoped_to_model_hardware_context_and_backend() {
    let mut registry = KvRegistry::default();
    registry
        .record_quality(evidence(QualityStatus::ExactValidated, 256, "cpu"))
        .unwrap();
    assert!(registry
        .format_allowed("model", "hardware", "q8_0", 256, true)
        .is_ok());
    assert!(registry
        .format_allowed("model", "hardware", "q8_0", 512, true)
        .is_err());
    assert!(registry
        .format_allowed("model", "hardware", "q8_0", 256, false)
        .is_err());
    assert!(registry
        .format_allowed("other", "hardware", "q8_0", 256, true)
        .is_err());
    assert!(registry
        .format_allowed("model", "other-hardware", "q8_0", 256, true)
        .is_err());
}

#[test]
fn regression_and_inconclusive_evidence_block_the_gate() {
    for status in [
        QualityStatus::RegressionDetected,
        QualityStatus::InsufficientEvidence,
        QualityStatus::NotEvaluated,
    ] {
        let mut registry = KvRegistry::default();
        registry
            .record_quality(evidence(status, 256, "cpu"))
            .unwrap();
        assert!(
            registry
                .format_allowed("model", "hardware", "q8_0", 256, true)
                .is_err(),
            "status {status:?} must block"
        );
    }
}

#[test]
fn registry_round_trips_and_merges_evidence() {
    let mut registry = KvRegistry::default();
    registry
        .record_quality(evidence(QualityStatus::ExactValidated, 256, "cpu"))
        .unwrap();
    let text = serde_json::to_string(&registry).unwrap();
    let parsed: KvRegistry = serde_json::from_str(&text).unwrap();
    assert_eq!(parsed.quality.len(), 1);
    let mut other = KvRegistry::default();
    other
        .record_quality(evidence(QualityStatus::ExactValidated, 512, "cpu"))
        .unwrap();
    let mut merged = parsed;
    merged.merge(&other).unwrap();
    assert_eq!(merged.quality.len(), 2);
}
