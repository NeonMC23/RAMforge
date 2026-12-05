//! Compatibility and similarity between performance identities.
//!
//! A profile from another machine is not automatically wrong, but it is also
//! not automatically applicable. This module classifies how closely an
//! observation matches a target and exposes the reasons so prediction and
//! planning can reduce confidence instead of silently trusting a stale or
//! partially compatible record.

use serde::{Deserialize, Serialize};

use crate::profiling::{HardwareProfile, PerformanceIdentity};

pub const IDENTITY_SCHEMA_VERSION: u32 = 1;
/// Observations older than this are retained but marked stale. They may still
/// inform a prediction at reduced weight; they never become exact evidence.
pub const DEFAULT_MAX_AGE_MS: u64 = 30 * 24 * 60 * 60 * 1000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdentityTier {
    /// Same model, hardware, backend, device, workload and runtime schema.
    Exact,
    /// Same model/hardware/backend/device; workload differs but the runtime
    /// configuration is otherwise compatible.
    SameConfiguration,
    /// Same model and hardware, different backend or device.
    SameModelHardware,
    /// Same hardware and model architecture, different model file.
    SameArchitectureHardware,
    /// Same hardware, different architecture.
    SameHardware,
    /// Cannot be compared as evidence.
    Incompatible,
}

impl IdentityTier {
    pub fn label(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::SameConfiguration => "same-configuration",
            Self::SameModelHardware => "same-model-hardware",
            Self::SameArchitectureHardware => "same-architecture-hardware",
            Self::SameHardware => "same-hardware",
            Self::Incompatible => "incompatible",
        }
    }

    /// Maximum confidence a prediction may claim from a single observation of
    /// this tier. Sample count and variance can only lower it.
    pub fn confidence_ceiling_bps(self) -> u16 {
        match self {
            Self::Exact => 9_500,
            Self::SameConfiguration => 8_500,
            Self::SameModelHardware => 7_000,
            Self::SameArchitectureHardware => 5_000,
            Self::SameHardware => 3_500,
            Self::Incompatible => 0,
        }
    }

    pub fn is_usable(self) -> bool {
        self != Self::Incompatible
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompatibilityAssessment {
    pub schema_version: u32,
    pub tier: IdentityTier,
    /// Similarity in basis points. This is a ranking signal, not a
    /// probability and not a confidence interval.
    pub similarity_bps: u16,
    pub matched: Vec<String>,
    pub mismatched: Vec<String>,
    pub missing: Vec<String>,
    pub reasons: Vec<String>,
    pub age_ms: Option<u64>,
    pub stale: bool,
}

impl CompatibilityAssessment {
    pub fn is_usable(&self) -> bool {
        self.tier.is_usable() && !self.stale
    }
}

fn eq_bonus(
    matched: &mut Vec<String>,
    mismatched: &mut Vec<String>,
    missing: &mut Vec<String>,
    field: &str,
    observed: Option<&str>,
    target: Option<&str>,
    exact_weight: u16,
    partial_weight: u16,
) -> u32 {
    match (observed, target) {
        (Some(left), Some(right)) if left == right => {
            matched.push(field.to_string());
            u32::from(exact_weight)
        }
        (Some(_), Some(_)) => {
            mismatched.push(field.to_string());
            0
        }
        _ => {
            missing.push(field.to_string());
            u32::from(partial_weight)
        }
    }
}

fn ratio_closeness_u64(observed: u64, target: u64) -> f64 {
    let observed = observed.max(1) as f64;
    let target = target.max(1) as f64;
    let ratio = if observed > target {
        target / observed
    } else {
        observed / target
    };
    ratio.clamp(0.0, 1.0)
}

fn ratio_closeness(observed: u32, target: u32) -> f64 {
    let observed = f64::from(observed.max(1));
    let target = f64::from(target.max(1));
    let ratio = if observed > target {
        target / observed
    } else {
        observed / target
    };
    ratio.clamp(0.0, 1.0)
}

/// Compare an observed identity against the target configuration.
///
/// The weight budget is 10,000 basis points. Exact matches dominate; workload
/// distance reduces the score but does not erase a hardware/model match.
pub fn assess_compatibility(
    observed: &PerformanceIdentity,
    target: &PerformanceIdentity,
    now_unix_ms: Option<u64>,
    max_age_ms: u64,
) -> CompatibilityAssessment {
    assess_compatibility_at(observed, None, target, now_unix_ms, max_age_ms)
}

/// As [`assess_compatibility`], with the observation timestamp supplied by the
/// caller. The identity itself deliberately carries no time: the record does.
pub fn assess_compatibility_at(
    observed: &PerformanceIdentity,
    observed_captured_at_unix_ms: Option<u64>,
    target: &PerformanceIdentity,
    now_unix_ms: Option<u64>,
    max_age_ms: u64,
) -> CompatibilityAssessment {
    let mut matched = Vec::new();
    let mut mismatched = Vec::new();
    let mut missing = Vec::new();
    let mut score: u32 = 0;

    score += eq_bonus(
        &mut matched,
        &mut mismatched,
        &mut missing,
        "model.fingerprint",
        observed.model_fingerprint.as_deref(),
        target.model_fingerprint.as_deref(),
        2_400,
        0,
    );
    score += eq_bonus(
        &mut matched,
        &mut mismatched,
        &mut missing,
        "model.architecture",
        observed.architecture.as_deref(),
        target.architecture.as_deref(),
        600,
        0,
    );
    score += eq_bonus(
        &mut matched,
        &mut mismatched,
        &mut missing,
        "model.quantization",
        observed.quantization.as_deref(),
        target.quantization.as_deref(),
        400,
        0,
    );
    score += eq_bonus(
        &mut matched,
        &mut mismatched,
        &mut missing,
        "hardware.fingerprint",
        Some(observed.hardware_fingerprint.as_str()),
        Some(target.hardware_fingerprint.as_str()),
        2_400,
        0,
    );
    score += eq_bonus(
        &mut matched,
        &mut mismatched,
        &mut missing,
        "backend",
        Some(observed.backend.as_str()),
        Some(target.backend.as_str()),
        600,
        100,
    );
    score += eq_bonus(
        &mut matched,
        &mut mismatched,
        &mut missing,
        "device_id",
        Some(observed.device_id.as_str()),
        Some(target.device_id.as_str()),
        300,
        50,
    );
    score += eq_bonus(
        &mut matched,
        &mut mismatched,
        &mut missing,
        "context_key",
        Some(observed.context_key.as_str()),
        Some(target.context_key.as_str()),
        400,
        0,
    );
    score += eq_bonus(
        &mut matched,
        &mut mismatched,
        &mut missing,
        "load_mode",
        Some(observed.workload.load_mode.as_str()),
        Some(target.workload.load_mode.as_str()),
        250,
        0,
    );
    score += eq_bonus(
        &mut matched,
        &mut mismatched,
        &mut missing,
        "kv_type_k",
        Some(observed.workload.kv_type_k.as_str()),
        Some(target.workload.kv_type_k.as_str()),
        150,
        0,
    );
    score += eq_bonus(
        &mut matched,
        &mut mismatched,
        &mut missing,
        "kv_type_v",
        Some(observed.workload.kv_type_v.as_str()),
        Some(target.workload.kv_type_v.as_str()),
        150,
        0,
    );
    score += eq_bonus(
        &mut matched,
        &mut mismatched,
        &mut missing,
        "residency",
        Some(observed.workload.residency.as_str()),
        Some(target.workload.residency.as_str()),
        250,
        0,
    );
    score += eq_bonus(
        &mut matched,
        &mut mismatched,
        &mut missing,
        "runtime_schema",
        Some(&observed.runtime_schema.to_string()),
        Some(&target.runtime_schema.to_string()),
        300,
        0,
    );

    // Workload distance is continuous. Context and batch dominate because
    // they change KV size and prefill work; thread and layer counts change
    // execution efficiency.
    let context_closeness = ratio_closeness(
        observed.workload.context_tokens,
        target.workload.context_tokens,
    );
    let batch_closeness =
        ratio_closeness(observed.workload.batch_tokens, target.workload.batch_tokens);
    let seq_closeness =
        ratio_closeness(observed.workload.sequence_max, target.workload.sequence_max);
    let thread_closeness = ratio_closeness(observed.workload.threads, target.workload.threads);
    let layer_closeness = ratio_closeness(
        observed.workload.gpu_layers + 1,
        target.workload.gpu_layers + 1,
    );
    score = score.saturating_add((context_closeness * 700.0).round() as u32);
    score = score.saturating_add((batch_closeness * 350.0).round() as u32);
    score = score.saturating_add((seq_closeness * 200.0).round() as u32);
    score = score.saturating_add((thread_closeness * 300.0).round() as u32);
    score = score.saturating_add((layer_closeness * 400.0).round() as u32);

    // Multi-device topology participates explicitly: a single-device record
    // must not silently answer a multi-device request.
    if observed.multi_device_ids == target.multi_device_ids {
        score = score.saturating_add(150);
        matched.push("multi_device_ids".to_string());
    } else {
        mismatched.push("multi_device_ids".to_string());
    }
    if observed.workload.draft_model_fingerprint == target.workload.draft_model_fingerprint
        && observed.workload.draft_tokens == target.workload.draft_tokens
    {
        score = score.saturating_add(150);
        matched.push("speculative".to_string());
    } else {
        mismatched.push("speculative".to_string());
    }

    let similarity_bps = score.min(10_000) as u16;

    let age_ms = match (now_unix_ms, observed_captured_at_unix_ms) {
        (Some(now), Some(captured)) => Some(now.saturating_sub(captured)),
        _ => None,
    };
    let stale = age_ms.is_some_and(|age| age > max_age_ms);

    let tier = classify(
        observed,
        target,
        &matched,
        &mismatched,
        &missing,
        similarity_bps,
    );

    let mut reasons = Vec::new();
    if tier == IdentityTier::Incompatible {
        reasons.push("identity has no usable common basis".to_string());
    }
    if stale {
        reasons.push("observation is older than the freshness window".to_string());
    }
    if observed.runtime_schema != target.runtime_schema {
        reasons.push("runtime schema differs; execution semantics may have changed".to_string());
    }
    if observed.workload.context_tokens != target.workload.context_tokens {
        reasons.push("context length differs".to_string());
    }
    if observed.workload.batch_tokens != target.workload.batch_tokens {
        reasons.push("batch size differs".to_string());
    }

    CompatibilityAssessment {
        schema_version: IDENTITY_SCHEMA_VERSION,
        tier,
        similarity_bps,
        matched,
        mismatched,
        missing,
        reasons,
        age_ms,
        stale,
    }
}

fn classify(
    observed: &PerformanceIdentity,
    target: &PerformanceIdentity,
    matched: &[String],
    mismatched: &[String],
    missing: &[String],
    similarity_bps: u16,
) -> IdentityTier {
    let model_match = observed.model_fingerprint.is_some()
        && observed.model_fingerprint == target.model_fingerprint;
    let hardware_match = !observed.hardware_fingerprint.is_empty()
        && observed.hardware_fingerprint == target.hardware_fingerprint;
    let architecture_match = observed.architecture.is_some()
        && observed.architecture == target.architecture
        && observed.quantization == target.quantization;
    let backend_match = observed.backend == target.backend;
    let device_match = observed.device_id == target.device_id;
    let runtime_match = observed.runtime_schema == target.runtime_schema;
    let workload_match = observed.workload.context_tokens == target.workload.context_tokens
        && observed.workload.batch_tokens == target.workload.batch_tokens
        && observed.workload.ubatch_tokens == target.workload.ubatch_tokens
        && observed.workload.sequence_max == target.workload.sequence_max
        && observed.workload.threads == target.workload.threads
        && observed.workload.gpu_layers == target.workload.gpu_layers
        && observed.workload.max_tokens == target.workload.max_tokens
        && observed.workload.ram_budget_bytes == target.workload.ram_budget_bytes;

    if model_match
        && hardware_match
        && backend_match
        && device_match
        && runtime_match
        && workload_match
        && similarity_bps >= 9_500
        && mismatched.is_empty()
    {
        return IdentityTier::Exact;
    }
    if model_match && hardware_match && backend_match && device_match && runtime_match {
        return IdentityTier::SameConfiguration;
    }
    if model_match && hardware_match {
        return IdentityTier::SameModelHardware;
    }
    if hardware_match && architecture_match {
        return IdentityTier::SameArchitectureHardware;
    }
    if hardware_match {
        return IdentityTier::SameHardware;
    }
    let _ = (matched, mismatched, missing);
    IdentityTier::Incompatible
}

/// Compatibility with partial hardware-profile evidence.
///
/// If the opaque hardware fingerprints differ but both profiles are available
/// and similar enough, the tier is reduced to same-model/same-architecture
/// hardware rather than rejected. The result is never `Exact`.
pub fn assess_compatibility_with_hardware(
    observed: &PerformanceIdentity,
    observed_captured_at_unix_ms: Option<u64>,
    observed_hardware: Option<&HardwareProfile>,
    target: &PerformanceIdentity,
    target_hardware: Option<&HardwareProfile>,
    now_unix_ms: Option<u64>,
    max_age_ms: u64,
) -> CompatibilityAssessment {
    let mut assessment = assess_compatibility_at(
        observed,
        observed_captured_at_unix_ms,
        target,
        now_unix_ms,
        max_age_ms,
    );
    if assessment.tier == IdentityTier::Incompatible
        && observed.backend == target.backend
    {
        if let (Some(observed_hardware), Some(target_hardware)) =
            (observed_hardware, target_hardware)
        {
            let similarity = assess_hardware_compatibility(observed_hardware, target_hardware);
            let same_model = observed.model_fingerprint.is_some()
                && observed.model_fingerprint == target.model_fingerprint;
            if let Some(tier) = hardware_tier(similarity, same_model) {
                assessment.tier = tier;
                assessment.similarity_bps = similarity.min(8_000);
                assessment.reasons.push(
                    "hardware differs but is partially compatible; confidence is reduced"
                        .to_string(),
                );
            }
        }
    }
    assessment
}

/// Similarity between two stored hardware profiles in basis points.
///
/// This is used only when the opaque hardware fingerprints differ. It lets a
/// RAM upgrade or driver change reuse evidence at reduced confidence instead of
/// discarding it entirely. It never upgrades an identity to `Exact`.
pub fn assess_hardware_compatibility(observed: &HardwareProfile, target: &HardwareProfile) -> u16 {
    let mut score: u32 = 0;
    if observed.cpu_model.is_some() && observed.cpu_model == target.cpu_model {
        score += 2_500;
    }
    score += (ratio_closeness(
        observed.physical_cores.unwrap_or(1),
        target.physical_cores.unwrap_or(1),
    ) * 1_000.0) as u32;
    score += (ratio_closeness_u64(
        observed.total_ram_bytes.unwrap_or(1),
        target.total_ram_bytes.unwrap_or(1),
    ) * 1_000.0) as u32;
    let gpu_names: Vec<String> = observed
        .gpus
        .iter()
        .map(|gpu| format!("{}:{}", gpu.backend, gpu.name.to_ascii_lowercase()))
        .collect();
    let target_gpu_names: Vec<String> = target
        .gpus
        .iter()
        .map(|gpu| format!("{}:{}", gpu.backend, gpu.name.to_ascii_lowercase()))
        .collect();
    let gpu_matches = gpu_names
        .iter()
        .filter(|name| target_gpu_names.contains(name))
        .count();
    if !gpu_names.is_empty() || !target_gpu_names.is_empty() {
        let denominator = gpu_names.len().max(target_gpu_names.len()).max(1);
        score += ((gpu_matches as f64 / denominator as f64) * 2_500.0) as u32;
    } else {
        score += 2_500;
    }
    score += (ratio_closeness_u64(
        observed.max_free_vram_bytes().unwrap_or(0),
        target.max_free_vram_bytes().unwrap_or(0),
    ) * 500.0) as u32;
    let backend_matches = observed
        .backends
        .iter()
        .filter(|backend| target.backends.contains(backend))
        .count();
    if !observed.backends.is_empty() || !target.backends.is_empty() {
        let denominator = observed.backends.len().max(target.backends.len()).max(1);
        score += ((backend_matches as f64 / denominator as f64) * 1_000.0) as u32;
    }
    if observed.storage_kind.is_some() && observed.storage_kind == target.storage_kind {
        score += 500;
    }
    if observed.os == target.os {
        score += 500;
    }
    if observed.execution_environment.fingerprint == target.execution_environment.fingerprint {
        score += 1_000;
    }
    score.min(10_000) as u16
}

/// Coarse tier for partial hardware similarity. Returns `None` when the two
/// machines are too different to reuse evidence.
pub fn hardware_tier(similarity_bps: u16, same_model: bool) -> Option<IdentityTier> {
    if similarity_bps >= 8_000 {
        Some(if same_model {
            IdentityTier::SameModelHardware
        } else {
            IdentityTier::SameArchitectureHardware
        })
    } else if similarity_bps >= 6_000 {
        Some(IdentityTier::SameArchitectureHardware)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profiling::{WorkloadProfile, PROFILING_SCHEMA_VERSION};

    fn workload(context: u32, batch: u32, threads: u32, gpu_layers: u32) -> WorkloadProfile {
        WorkloadProfile {
            context_tokens: context,
            batch_tokens: batch,
            ubatch_tokens: batch,
            sequence_max: 1,
            threads,
            gpu_layers,
            kv_type_k: "f16".to_string(),
            kv_type_v: "f16".to_string(),
            load_mode: "mmap".to_string(),
            no_repack: false,
            backend: "cpu".to_string(),
            device_id: "cpu".to_string(),
            residency: "off".to_string(),
            draft_model_fingerprint: None,
            draft_tokens: None,
            max_tokens: Some(8),
            ram_budget_bytes: None,
        }
    }

    fn identity(context: u32, batch: u32, threads: u32, layers: u32) -> PerformanceIdentity {
        PerformanceIdentity {
            model_fingerprint: Some("model".to_string()),
            architecture: Some("qwen2".to_string()),
            quantization: Some("Q4_0".to_string()),
            hardware_fingerprint: "hw".to_string(),
            backend: "cpu".to_string(),
            device_id: "cpu".to_string(),
            workload: workload(context, batch, threads, layers),
            context_key: "flash=false|kqv=true|op=none|ctx=256|batch=64|ubatch=64|seq=1"
                .to_string(),
            multi_device_ids: Vec::new(),
            runtime_schema: PROFILING_SCHEMA_VERSION,
        }
    }

    #[test]
    fn identical_identity_is_exact() {
        let left = identity(256, 64, 4, 0);
        let right = left.clone();
        let assessment = assess_compatibility(&left, &right, None, DEFAULT_MAX_AGE_MS);
        assert_eq!(assessment.tier, IdentityTier::Exact);
        assert_eq!(assessment.similarity_bps, 10_000);
        assert!(assessment.is_usable());
    }

    #[test]
    fn context_change_is_not_exact_but_remains_usable() {
        let observed = identity(256, 64, 4, 0);
        let target = identity(1024, 64, 4, 0);
        let assessment = assess_compatibility(&observed, &target, None, DEFAULT_MAX_AGE_MS);
        assert_eq!(assessment.tier, IdentityTier::SameConfiguration);
        assert!(assessment.similarity_bps < 10_000);
        assert!(assessment.is_usable());
        assert!(assessment
            .reasons
            .iter()
            .any(|reason| reason.contains("context")));
    }

    #[test]
    fn similar_hardware_profile_is_partial_not_exact() {
        use crate::adaptive::environment::ExecutionEnvironment;
        use crate::profiling::HardwareProfile;
        let hardware = |fingerprint: &str, ram: u64| HardwareProfile {
            schema_version: 4,
            fingerprint: fingerprint.to_string(),
            cpu_model: Some("cpu".to_string()),
            physical_cores: Some(6),
            logical_cpus: Some(12),
            total_ram_bytes: Some(ram),
            available_ram_bytes: Some(ram / 2),
            os: "linux".to_string(),
            kernel: Some("6.0".to_string()),
            gpus: Vec::new(),
            backends: vec!["cpu".to_string()],
            storage_kind: Some("nvme".to_string()),
            storage_read_bytes_per_second: None,
            cgroup_limit_bytes: None,
            execution_environment: ExecutionEnvironment {
                schema_version: 1,
                os: "linux".to_string(),
                kernel: Some("6.0".to_string()),
                ramforge_version: "test".to_string(),
                native_contract_version: 1,
                native_revision: None,
                backend_build: "cpu".to_string(),
                gpu_driver_version: None,
                cpu_feature_fingerprint: None,
                fingerprint: "env".to_string(),
            },
            notes: Vec::new(),
        };
        let observed = identity(256, 64, 4, 0);
        let mut target = identity(256, 64, 4, 0);
        target.hardware_fingerprint = "hw-new".to_string();
        let assessment = assess_compatibility_with_hardware(
            &observed,
            Some(1_000),
            Some(&hardware("hw", 16 * 1024 * 1024 * 1024)),
            &target,
            Some(&hardware("hw-new", 32 * 1024 * 1024 * 1024)),
            Some(1_100),
            DEFAULT_MAX_AGE_MS,
        );
        assert_ne!(assessment.tier, IdentityTier::Exact);
        assert!(assessment.tier.is_usable());
        assert!(assessment.similarity_bps <= 8_000);
    }

    #[test]
    fn different_model_and_hardware_is_incompatible() {
        let observed = identity(256, 64, 4, 0);
        let mut target = identity(256, 64, 4, 0);
        target.model_fingerprint = Some("other".to_string());
        target.hardware_fingerprint = "other-hw".to_string();
        let assessment = assess_compatibility(&observed, &target, None, DEFAULT_MAX_AGE_MS);
        assert_eq!(assessment.tier, IdentityTier::Incompatible);
        assert!(!assessment.is_usable());
    }

    #[test]
    fn multi_device_change_is_recorded() {
        let observed = identity(256, 64, 4, 0);
        let mut target = observed.clone();
        target.multi_device_ids = vec!["gpu0".to_string(), "gpu1".to_string()];
        let assessment = assess_compatibility(&observed, &target, None, DEFAULT_MAX_AGE_MS);
        assert!(assessment
            .mismatched
            .iter()
            .any(|field| field == "multi_device_ids"));
        assert_ne!(assessment.tier, IdentityTier::Exact);
    }
}
