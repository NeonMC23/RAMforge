//! R6.1 KV intelligence integration tests that do not require a native model.

use ramforge_runtime::intelligence::quality::{OutputComparison, QualityGateConfig, QualityStatus};
use ramforge_runtime::kv_intel::{
    format_matrix, format_supported, format_supported_for_side, KvQualityComparison,
    KvQualityQuery, KvRegistry, KvSequenceMode, KvSide, KvSupport, KV_QUALITY_EVIDENCE_VERSION,
    KV_REGISTRY_SCHEMA_VERSION,
};

#[test]
fn format_matrix_reports_side_specific_flash_requirements() {
    let matrix = format_matrix();
    assert_eq!(matrix.len(), 8);
    let q4 = matrix.iter().find(|entry| entry.format == "q4_0").unwrap();
    assert!(q4.quantized);
    assert!(!q4.k_requires_flash_attention);
    assert!(q4.v_requires_flash_attention);
    let bf16 = matrix.iter().find(|entry| entry.format == "bf16").unwrap();
    assert!(!bf16.quantized);
    assert!(!bf16.v_requires_flash_attention);
}

#[test]
fn quantized_v_requires_flash_but_quantized_k_does_not() {
    let (status, notes) = format_supported_for_side(
        ramforge_runtime::KvCacheType::Q8_0,
        KvSide::V,
        128,
        false,
        false,
    );
    assert_eq!(status, KvSupport::Unsupported);
    assert!(notes.iter().any(|note| note.contains("flash")));
    let (status, _) = format_supported_for_side(
        ramforge_runtime::KvCacheType::Q8_0,
        KvSide::K,
        128,
        false,
        false,
    );
    assert_eq!(status, KvSupport::SupportedWithRestrictions);
    let (status, _) = format_supported_for_side(
        ramforge_runtime::KvCacheType::Q8_0,
        KvSide::V,
        100,
        true,
        false,
    );
    assert_eq!(status, KvSupport::Unsupported);
    let (status, _) = format_supported(ramforge_runtime::KvCacheType::Q8_0, 128, 128, true, false);
    assert_eq!(status, KvSupport::SupportedWithRestrictions);
}

fn evidence(status: QualityStatus, context: u32, backend: &str) -> KvQualityComparison {
    KvQualityComparison {
        schema_version: KV_REGISTRY_SCHEMA_VERSION,
        evidence_version: KV_QUALITY_EVIDENCE_VERSION,
        model_fingerprint: Some("model".to_string()),
        hardware_fingerprint: "hardware".to_string(),
        backend: backend.to_string(),
        device_id: Some(backend.to_string()),
        reference_format: "f16/f16".to_string(),
        candidate_format: "q8_0/q8_0".to_string(),
        reference_format_k: Some("f16".to_string()),
        reference_format_v: Some("f16".to_string()),
        candidate_format_k: Some("q8_0".to_string()),
        candidate_format_v: Some("q8_0".to_string()),
        context_tokens: context,
        sequences: 1,
        sequence_mode: KvSequenceMode::PerSequence,
        batch_tokens: Some(64),
        ubatch_tokens: Some(64),
        flash_attn: Some("auto".to_string()),
        max_tokens: Some(32),
        allow_similar: false,
        prompt: "p".to_string(),
        prompt_texts: vec!["p".to_string(), "q".to_string()],
        expected_values: vec![None, None],
        reference_expected_matches: 0,
        candidate_expected_matches: 0,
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
        comparisons: vec![OutputComparison {
            baseline_tokens: 1,
            candidate_tokens: 1,
            exact_match: status == QualityStatus::ExactValidated,
            common_prefix_tokens: 1,
            token_agreement_bps: 10_000,
            token_edit_similarity_bps: 10_000,
            text_similarity_bps: Some(10_000),
            same_stop_reason: true,
            length_delta: 0,
        }],
        gate_config: Some(QualityGateConfig::default()),
        captured_at_unix_ms: Some(1),
        limitations: Vec::new(),
    }
}

fn query<'a>(backend: &'a str) -> KvQualityQuery<'a> {
    KvQualityQuery {
        model_fingerprint: "model",
        hardware_fingerprint: "hardware",
        backend,
        device_id: backend,
        candidate_format_k: "q8_0",
        candidate_format_v: "q8_0",
        context_tokens: 256,
        sequences: 1,
        sequence_mode: KvSequenceMode::PerSequence,
        batch_tokens: 64,
        ubatch_tokens: 64,
        flash_attn: "auto",
        max_tokens: 16,
    }
}

#[test]
fn quality_gate_is_scoped_to_every_execution_dimension() {
    let mut registry = KvRegistry::default();
    registry
        .record_quality(evidence(QualityStatus::ExactValidated, 256, "cpu"))
        .unwrap();
    assert!(registry.format_allowed(&query("cpu")).is_ok());
    assert!(registry.format_allowed(&query("gpu")).is_err());

    let mut context = query("cpu");
    context.context_tokens = 512;
    assert!(registry.format_allowed(&context).is_err());

    let mut batch = query("cpu");
    batch.batch_tokens = 32;
    assert!(registry.format_allowed(&batch).is_err());

    let mut flash = query("cpu");
    flash.flash_attn = "enabled";
    assert!(registry.format_allowed(&flash).is_err());

    let mut mode = query("cpu");
    mode.sequence_mode = KvSequenceMode::Unified;
    assert!(registry.format_allowed(&mode).is_err());

    let mut longer = query("cpu");
    longer.max_tokens = 64;
    assert!(registry.format_allowed(&longer).is_err());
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
            registry.format_allowed(&query("cpu")).is_err(),
            "status {status:?} must block"
        );
    }
}

#[test]
fn legacy_and_incomplete_evidence_never_authorizes() {
    let mut legacy = evidence(QualityStatus::ExactValidated, 256, "cpu");
    legacy.evidence_version = 1;
    legacy.device_id = None;
    legacy.batch_tokens = None;
    legacy.max_tokens = None;
    legacy.prompt_texts.clear();
    legacy.comparisons.clear();
    let mut registry = KvRegistry::default();
    registry.record_quality(legacy).unwrap();
    assert!(registry.format_allowed(&query("cpu")).is_err());

    let mut incomplete = evidence(QualityStatus::ExactValidated, 256, "cpu");
    incomplete.device_id = None;
    assert!(KvRegistry::default().record_quality(incomplete).is_err());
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

#[test]
fn legacy_r6_records_deserialize_but_do_not_authorize() {
    let legacy_allocation = serde_json::json!({
        "schema_version": 1,
        "model_fingerprint": "model",
        "hardware_fingerprint": "hardware",
        "backend": "cpu",
        "format_k": "q8_0",
        "format_v": "q8_0",
        "context_tokens": 256,
        "sequences": 1,
        "estimated_bytes": 3899392,
        "native_context_bytes": 3899392,
        "relative_error_bps": 0,
        "source": "native-context-buffer-observation",
        "captured_at_unix_ms": 1,
        "limitations": []
    });
    let allocation: ramforge_runtime::kv_intel::KvAllocationObservation =
        serde_json::from_value(legacy_allocation).expect("legacy allocation deserializes");
    assert_eq!(allocation.schema_version, 1);
    assert!(allocation.device_id.is_none());
    assert!(allocation.batch_tokens.is_none());

    let legacy_quality = serde_json::json!({
        "schema_version": 1,
        "model_fingerprint": "model",
        "hardware_fingerprint": "hardware",
        "backend": "cpu",
        "reference_format": "f16",
        "candidate_format": "q8_0",
        "context_tokens": 256,
        "sequences": 1,
        "prompt": "The capital of France is",
        "status": "exact_validated",
        "exact_matches": 1,
        "prompts": 1,
        "token_agreement_bps": 10000,
        "token_edit_similarity_bps": 10000,
        "text_similarity_bps": 10000,
        "captured_at_unix_ms": 1,
        "limitations": []
    });
    let quality: KvQualityComparison =
        serde_json::from_value(legacy_quality).expect("legacy quality deserializes");
    assert_eq!(quality.evidence_version, 1);
    assert!(!quality.scope_complete());

    let registry = KvRegistry {
        schema_version: KV_REGISTRY_SCHEMA_VERSION,
        architectures: Vec::new(),
        allocations: vec![allocation],
        quality: vec![quality],
        reuse: Vec::new(),
    };
    assert!(registry.validate().is_ok());
    assert!(registry.format_allowed(&query("cpu")).is_err());
}
