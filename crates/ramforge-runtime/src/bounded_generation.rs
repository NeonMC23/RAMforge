//! Generic bounded-generation contract, execution limits, runtime resource
//! observations and provider-observation validation.
//!
//! This module is deliberately model- and provider-neutral. It defines the
//! reusable RAMforge-side policy/limits/observations that concrete execution
//! paths (including the target-scoped N3/N3.1 NemoChonk experiment path) use;
//! native allocation and synchronization facts remain owned by forgeCORE.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::memory_intel::RuntimeMemoryObservation;
use crate::page_residency::MappingResidency;
use crate::performance::{
    summarize_generation_performance, GenerationPerformanceSummary, GenerationTimingBreakdown,
    LatencySummary, ObservationProfile, PERFORMANCE_SCHEMA_VERSION,
};

pub const BOUNDED_GENERATION_SCHEMA_VERSION: u32 = 1;

/// Point-in-time process and host resource snapshot. Process anonymous RSS,
/// swapped anonymous pages and file-backed mapped pages are kept distinct.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerationResourceSnapshot {
    #[serde(default)]
    pub process_vm_rss_bytes: Option<u64>,
    #[serde(default)]
    pub process_vm_hwm_bytes: Option<u64>,
    #[serde(default)]
    pub process_rss_anon_bytes: Option<u64>,
    #[serde(default)]
    pub process_rss_file_bytes: Option<u64>,
    #[serde(default)]
    pub process_rss_shmem_bytes: Option<u64>,
    #[serde(default)]
    pub process_pss_bytes: Option<u64>,
    #[serde(default)]
    pub process_pss_anon_bytes: Option<u64>,
    #[serde(default)]
    pub process_pss_file_bytes: Option<u64>,
    #[serde(default)]
    pub process_anonymous_bytes: Option<u64>,
    #[serde(default)]
    pub process_swap_bytes: Option<u64>,
    #[serde(default)]
    pub host_mem_total_bytes: Option<u64>,
    #[serde(default)]
    pub host_mem_available_bytes: Option<u64>,
    #[serde(default)]
    pub host_swap_total_bytes: Option<u64>,
    #[serde(default)]
    pub host_swap_free_bytes: Option<u64>,
    #[serde(default)]
    pub loadavg: Option<String>,
}

impl GenerationResourceSnapshot {
    /// Anonymous resident plus swapped-out anonymous pages. This avoids
    /// treating pages moved to swap as freed anonymous memory; it is an
    /// observation proxy, not a provider allocation fact.
    pub fn anonymous_footprint_bytes(&self) -> Option<u64> {
        match (self.process_rss_anon_bytes, self.process_swap_bytes) {
            (Some(rss), Some(swap)) => Some(rss.saturating_add(swap)),
            (Some(rss), None) => Some(rss),
            (None, Some(swap)) => Some(swap),
            (None, None) => self.process_anonymous_bytes,
        }
    }
}

fn parse_proc_kb_fields(text: &str, keys: &[&str]) -> std::collections::BTreeMap<String, u64> {
    let mut out = std::collections::BTreeMap::new();
    for line in text.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let key = key.trim();
        if !keys.contains(&key) {
            continue;
        }
        let Some(value) = rest
            .split_whitespace()
            .next()
            .and_then(|value| value.parse::<u64>().ok())
        else {
            continue;
        };
        out.insert(key.to_string(), value.saturating_mul(1024));
    }
    out
}

pub fn capture_generation_resource_snapshot() -> GenerationResourceSnapshot {
    let mut snapshot = GenerationResourceSnapshot::default();
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        let fields = parse_proc_kb_fields(
            &status,
            &["VmRSS", "VmHWM", "RssAnon", "RssFile", "RssShmem", "VmSwap"],
        );
        snapshot.process_vm_rss_bytes = fields.get("VmRSS").copied();
        snapshot.process_vm_hwm_bytes = fields.get("VmHWM").copied();
        snapshot.process_rss_anon_bytes = fields.get("RssAnon").copied();
        snapshot.process_rss_file_bytes = fields.get("RssFile").copied();
        snapshot.process_rss_shmem_bytes = fields.get("RssShmem").copied();
        snapshot.process_swap_bytes = fields.get("VmSwap").copied();
    }
    if let Ok(rollup) = std::fs::read_to_string("/proc/self/smaps_rollup") {
        let fields = parse_proc_kb_fields(&rollup, &["Pss", "Pss_Anon", "Pss_File", "Anonymous"]);
        snapshot.process_pss_bytes = fields.get("Pss").copied();
        snapshot.process_pss_anon_bytes = fields.get("Pss_Anon").copied();
        snapshot.process_pss_file_bytes = fields.get("Pss_File").copied();
        snapshot.process_anonymous_bytes = fields.get("Anonymous").copied();
    }
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        let fields = parse_proc_kb_fields(
            &meminfo,
            &["MemTotal", "MemAvailable", "SwapTotal", "SwapFree"],
        );
        snapshot.host_mem_total_bytes = fields.get("MemTotal").copied();
        snapshot.host_mem_available_bytes = fields.get("MemAvailable").copied();
        snapshot.host_swap_total_bytes = fields.get("SwapTotal").copied();
        snapshot.host_swap_free_bytes = fields.get("SwapFree").copied();
    }
    if let Ok(loadavg) = std::fs::read_to_string("/proc/loadavg") {
        snapshot.loadavg = loadavg.lines().next().map(|line| line.trim().to_string());
    }
    snapshot
}

/// Cheap safety-guard resource snapshot: process counters from
/// `/proc/self/status` plus host memory from `/proc/meminfo`. It intentionally
/// avoids `/proc/self/smaps_rollup` and `/proc/self/loadavg`, which are
/// diagnostic-only for safety limits. Fields not covered remain `None`; a
/// missing required field is rejected by the strict guard checker rather than
/// treated as safe.
pub fn capture_generation_guard_snapshot() -> GenerationResourceSnapshot {
    let mut snapshot = GenerationResourceSnapshot::default();
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        let fields = parse_proc_kb_fields(
            &status,
            &["VmRSS", "VmHWM", "RssAnon", "RssFile", "RssShmem", "VmSwap"],
        );
        snapshot.process_vm_rss_bytes = fields.get("VmRSS").copied();
        snapshot.process_vm_hwm_bytes = fields.get("VmHWM").copied();
        snapshot.process_rss_anon_bytes = fields.get("RssAnon").copied();
        snapshot.process_rss_file_bytes = fields.get("RssFile").copied();
        snapshot.process_rss_shmem_bytes = fields.get("RssShmem").copied();
        snapshot.process_swap_bytes = fields.get("VmSwap").copied();
    }
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        let fields = parse_proc_kb_fields(
            &meminfo,
            &["MemTotal", "MemAvailable", "SwapTotal", "SwapFree"],
        );
        snapshot.host_mem_total_bytes = fields.get("MemTotal").copied();
        snapshot.host_mem_available_bytes = fields.get("MemAvailable").copied();
        snapshot.host_swap_total_bytes = fields.get("SwapTotal").copied();
        snapshot.host_swap_free_bytes = fields.get("SwapFree").copied();
    }
    snapshot
}

/// Per-decode observation. The first fields are the original N3 observation
/// surface; the trailing fields are additive generic observations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationDecodeObservation {
    pub schema_version: u32,
    pub step: u32,
    pub phase: String,
    pub tokens_decoded: u32,
    pub start_position: u32,
    pub elapsed_ns: u64,
    pub logits_len: usize,
    pub logits_copy_bytes: u64,
    pub finite_logits_ok: bool,
    pub finite_logits_check: String,
    pub argmax_token: Option<u32>,
    pub logits_checksum_fnv1a64: String,
    pub logits_min: Option<f32>,
    pub logits_max: Option<f32>,
    pub process_rss_bytes: Option<u64>,
    pub process_pss_bytes: Option<u64>,
    pub process_anonymous_bytes: Option<u64>,
    pub native_model_bytes: Option<u64>,
    pub native_context_bytes: Option<u64>,
    pub native_compute_bytes: Option<u64>,
    #[serde(default)]
    pub process_rss_file_bytes: Option<u64>,
    #[serde(default)]
    pub process_swap_bytes: Option<u64>,
    #[serde(default)]
    pub host_mem_available_bytes: Option<u64>,
    #[serde(default)]
    pub mapping_resident_bytes: Option<u64>,
    #[serde(default)]
    pub mapping_pss_bytes: Option<u64>,
    #[serde(default)]
    pub mapping_mapped_bytes: Option<u64>,
}

pub fn logits_checksum(values: &[f32]) -> String {
    let mut hash = 0xcbf29ce484222325u64;
    for value in values {
        for byte in value.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    format!("{hash:016x}")
}

pub fn finite_logits_summary(values: &[f32]) -> (bool, String) {
    match crate::sampling::validate_finite_logits(values) {
        Ok(()) => (true, "passed".to_string()),
        Err(error) => (false, error),
    }
}

/// Aggregated single-pass logits analysis used by per-decode observations.
#[derive(Debug, Clone, PartialEq)]
pub struct LogitsAnalysis {
    pub finite_ok: bool,
    pub finite_check: String,
    pub argmax_token: Option<u32>,
    pub logits_min: Option<f32>,
    pub logits_max: Option<f32>,
    pub checksum_fnv1a64: String,
}

/// Analyze logits in one traversal: finiteness, min/max, argmax and FNV-1a
/// checksum over the f32 little-endian bytes. The checksum and error text are
/// identical to the original separate passes; non-finite inputs still use the
/// shared validator for its exact typed message.
pub fn analyze_logits(values: &[f32]) -> LogitsAnalysis {
    const FNV_OFFSET_BASIS: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x100000001b3;
    let mut hash = FNV_OFFSET_BASIS;
    let mut finite_ok = true;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut argmax_index = 0usize;
    let mut argmax_value = f32::NEG_INFINITY;
    for (index, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            finite_ok = false;
        }
        if value < min {
            min = value;
        }
        if value > max {
            max = value;
        }
        if value > argmax_value {
            argmax_value = value;
            argmax_index = index;
        }
        // FNV-1a over the f32 little-endian bytes. Unrolling the four byte
        // steps and deriving bytes from the bit pattern removes the per-value
        // temporary array and inner iterator overhead while preserving the
        // exact checksum, including NaN payloads and signed zero.
        let bits = value.to_bits();
        hash = (hash ^ u64::from(bits as u8)).wrapping_mul(FNV_PRIME);
        hash = (hash ^ u64::from((bits >> 8) as u8)).wrapping_mul(FNV_PRIME);
        hash = (hash ^ u64::from((bits >> 16) as u8)).wrapping_mul(FNV_PRIME);
        hash = (hash ^ u64::from((bits >> 24) as u8)).wrapping_mul(FNV_PRIME);
    }
    let (finite_ok, finite_check) = if finite_ok {
        (true, "passed".to_string())
    } else {
        finite_logits_summary(values)
    };
    let (argmax_token, logits_min, logits_max) = if finite_ok && !values.is_empty() {
        (
            Some(u32::try_from(argmax_index).unwrap_or(u32::MAX)),
            Some(min),
            Some(max),
        )
    } else {
        (None, None, None)
    };
    LogitsAnalysis {
        finite_ok,
        finite_check,
        argmax_token,
        logits_min,
        logits_max,
        checksum_fnv1a64: format!("{hash:016x}"),
    }
}

/// How a resource observation was produced. `FullSample` includes all
/// diagnostic fields (including `/proc/self/smaps_rollup`); `SafetyGuardSample`
/// contains only cheap safety-critical fields and is used at in-request guard
/// checkpoints under the `Performance` profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResourceObservationKind {
    #[default]
    FullSample,
    SafetyGuardSample,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerationResourceObservation {
    pub stage: String,
    pub resource: GenerationResourceSnapshot,
    pub mapping_residency: Option<MappingResidency>,
    #[serde(default)]
    pub native_memory: Option<RuntimeMemoryObservation>,
    #[serde(default)]
    pub observation_kind: ResourceObservationKind,
    /// True when this observation was used for a safety/guard decision.
    #[serde(default)]
    pub guard_evaluated: bool,
    /// True when `<mapping_residency>` is a reused valid sample rather than a
    /// fresh `/proc/self/smaps` sample.
    #[serde(default)]
    pub mapping_reused: bool,
    /// Age of a reused mapping sample. `None` for fresh samples.
    #[serde(default)]
    pub mapping_sample_age_ns: Option<u64>,
}

/// Explicit checkpoint observation policy. The `Full` profile uses
/// full/fresh observations at every checkpoint; `Performance` separates cheap
/// safety snapshots from diagnostics and reuses mapping residency only within
/// explicit validity bounds (no native activity, <= max age, <= max reuses).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointObservationPolicy {
    #[serde(default)]
    pub observation_kind: ResourceObservationKind,
    #[serde(default)]
    pub reuse_mapping_within_validity: bool,
    #[serde(default)]
    pub mapping_sample_max_age_ns: u64,
    #[serde(default)]
    pub mapping_max_reuses_without_refresh: u32,
    /// Performance safety-only policy: skip mapping residency sampling when no
    /// active file-backed limit requires it. `Full` keeps mapping diagnostics
    /// even without a file-backed limit.
    #[serde(default)]
    pub skip_mapping_without_active_file_limit: bool,
}

impl Default for CheckpointObservationPolicy {
    fn default() -> Self {
        Self {
            observation_kind: ResourceObservationKind::FullSample,
            reuse_mapping_within_validity: false,
            mapping_sample_max_age_ns: 0,
            mapping_max_reuses_without_refresh: 0,
            skip_mapping_without_active_file_limit: false,
        }
    }
}

pub const PERFORMANCE_MAPPING_SAMPLE_MAX_AGE_NS: u64 = 1_000_000_000;
pub const PERFORMANCE_MAPPING_MAX_REUSES_WITHOUT_REFRESH: u32 = 1;

impl CheckpointObservationPolicy {
    pub fn for_profile(profile: ObservationProfile) -> Self {
        match profile {
            ObservationProfile::Full => Self::default(),
            ObservationProfile::Performance => Self {
                observation_kind: ResourceObservationKind::SafetyGuardSample,
                reuse_mapping_within_validity: true,
                mapping_sample_max_age_ns: PERFORMANCE_MAPPING_SAMPLE_MAX_AGE_NS,
                mapping_max_reuses_without_refresh: PERFORMANCE_MAPPING_MAX_REUSES_WITHOUT_REFRESH,
                skip_mapping_without_active_file_limit: true,
            },
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.reuse_mapping_within_validity {
            if self.mapping_sample_max_age_ns == 0 {
                return Err(
                    "mapping_sample_max_age_ns must be > 0 when mapping reuse is enabled"
                        .to_string(),
                );
            }
            if self.mapping_max_reuses_without_refresh == 0 {
                return Err(
                    "mapping_max_reuses_without_refresh must be > 0 when mapping reuse is enabled"
                        .to_string(),
                );
            }
        }
        Ok(())
    }
}

/// Counters proving how checkpoint observations were produced and reused.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointObservationStats {
    pub guard_checks: u64,
    pub full_diagnostic_snapshots: u64,
    pub safety_guard_snapshots: u64,
    pub mapping_fresh_samples: u64,
    pub mapping_reused_samples: u64,
    pub mapping_reuse_rejected_generation: u64,
    pub mapping_reuse_rejected_age: u64,
    pub mapping_reuse_rejected_max_reuses: u64,
    pub mapping_unavailable: u64,
    #[serde(default)]
    pub mapping_observations_skipped_without_active_limit: u64,
    pub native_activity_invalidations: u64,
    pub guard_observation_unavailable_breaches: u64,
    pub max_mapping_reuse_age_ns: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerationResourceLimits {
    #[serde(default)]
    pub min_host_available_bytes: Option<u64>,
    #[serde(default)]
    pub max_anonymous_bytes: Option<u64>,
    #[serde(default)]
    pub max_anonymous_growth_bytes: Option<u64>,
    #[serde(default)]
    pub max_file_backed_resident_bytes: Option<u64>,
    #[serde(default)]
    pub max_file_backed_growth_bytes: Option<u64>,
}

impl GenerationResourceLimits {
    pub fn validate(&self) -> Result<(), String> {
        for (name, value) in [
            ("min_host_available_bytes", self.min_host_available_bytes),
            ("max_anonymous_bytes", self.max_anonymous_bytes),
            (
                "max_anonymous_growth_bytes",
                self.max_anonymous_growth_bytes,
            ),
            (
                "max_file_backed_resident_bytes",
                self.max_file_backed_resident_bytes,
            ),
            (
                "max_file_backed_growth_bytes",
                self.max_file_backed_growth_bytes,
            ),
        ] {
            if value == Some(0) {
                return Err(format!("{name} must be greater than zero when set"));
            }
        }
        Ok(())
    }
}

/// Request-level context reuse policy. `ServiceDefault` preserves the
/// service's legacy prefix-reuse setting; `FullKvReset` forces KV clear and
/// full prompt re-prefill; `PrefixReuse` explicitly requests prefix reuse and
/// is rejected by sessions when the negotiated capability does not support it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextReusePolicy {
    #[default]
    ServiceDefault,
    FullKvReset,
    PrefixReuse,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoundedGenerationRequest {
    pub prompt: Option<String>,
    pub prompt_tokens: Option<Vec<u32>>,
    pub max_generated_tokens: u32,
    #[serde(default)]
    pub max_prompt_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: f32,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Optional explicit sampling seed. `None` preserves the legacy
    /// thread-local RNG behavior; `Some(seed)` makes non-greedy sampling
    /// reproducible for this request while greedy sampling remains argmax.
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop_tokens: Vec<u32>,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    #[serde(default)]
    pub resource_limits: GenerationResourceLimits,
    #[serde(default)]
    pub context_reuse: ContextReusePolicy,
    #[serde(default)]
    pub observation_profile: ObservationProfile,
}

impl BoundedGenerationRequest {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_generated_tokens == 0 {
            return Err("max_generated_tokens must be greater than zero".to_string());
        }
        if self.max_prompt_tokens == Some(0) {
            return Err("max_prompt_tokens must be greater than zero when set".to_string());
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err("temperature must be finite and >= 0".to_string());
        }
        if self.top_k == Some(0) {
            return Err("top_k must be greater than zero when set".to_string());
        }
        if let Some(top_p) = self.top_p {
            if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
                return Err("top_p must be finite and in (0, 1]".to_string());
            }
        }
        if self.timeout_ms == Some(0) {
            return Err("timeout_ms must be greater than zero when set".to_string());
        }
        if self.stop_tokens.len() > 64 {
            return Err("at most 64 stop_tokens are supported".to_string());
        }
        match (&self.prompt, &self.prompt_tokens) {
            (Some(text), None) => {
                if text.is_empty() {
                    return Err("prompt is empty".to_string());
                }
            }
            (None, Some(tokens)) => {
                if tokens.is_empty() {
                    return Err("prompt_tokens is empty".to_string());
                }
                if let Some(limit) = self.max_prompt_tokens {
                    if tokens.len() > limit as usize {
                        return Err(format!(
                            "prompt has {} tokens, exceeding max_prompt_tokens {limit}",
                            tokens.len()
                        ));
                    }
                }
            }
            _ => {
                return Err(
                    "bounded generation requires exactly one of prompt or prompt_tokens"
                        .to_string(),
                )
            }
        }
        self.resource_limits.validate()
    }

    pub fn is_text_prompt(&self) -> bool {
        self.prompt.is_some()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerationStopReason {
    MaxTokens,
    Eos,
    StopToken,
    ContextLength,
    Cancelled,
    Timeout,
    ResourceLimit,
    SinkError,
    TokenizerError,
    ObservationError,
    NativeDecodeError,
    InvalidRequest,
    IllegalState,
    Unsupported,
    OtherError,
}

impl GenerationStopReason {
    pub fn label(self) -> &'static str {
        match self {
            Self::MaxTokens => "max_tokens",
            Self::Eos => "eos",
            Self::StopToken => "stop_token",
            Self::ContextLength => "context_length",
            Self::Cancelled => "cancelled",
            Self::Timeout => "timeout",
            Self::ResourceLimit => "resource_limit",
            Self::SinkError => "sink_error",
            Self::TokenizerError => "tokenizer_error",
            Self::ObservationError => "observation_error",
            Self::NativeDecodeError => "native_decode_error",
            Self::InvalidRequest => "invalid_request",
            Self::IllegalState => "illegal_state",
            Self::Unsupported => "unsupported",
            Self::OtherError => "other_error",
        }
    }

    pub fn is_completed(self) -> bool {
        matches!(
            self,
            Self::MaxTokens | Self::Eos | Self::StopToken | Self::ContextLength
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerationOutcome {
    Completed,
    Cancelled,
    TimedOut,
    ResourceLimit,
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerationContextDisposition {
    /// No native decode or KV mutation occurred.
    Unchanged,
    /// Generation completed normally; the context remains reusable.
    Reusable,
    /// A native decode or token step began, then stopped by cancellation,
    /// timeout, resource guard, sink or tokenizer error; RAMforge cleared KV.
    ReusableAfterKvClear,
    /// Failed context state requires explicit reconstruction via
    /// `recover_failed_context` (model unload not required while model is valid).
    ResetRequired,
    /// No safe context remains; unload or reconstruction failed.
    ServiceFailed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GenerationResourceLimitBreachKind {
    HostAvailable,
    AnonymousAbsolute,
    AnonymousGrowth,
    FileBackedResidentAbsolute,
    FileBackedResidentGrowth,
    /// A required safety observation was unavailable; fail closed rather than
    /// silently treating the guard as satisfied.
    ObservationUnavailable,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerationResourceLimitBreach {
    pub kind: GenerationResourceLimitBreachKind,
    pub stage: String,
    pub observed_bytes: u64,
    pub limit_bytes: u64,
    pub detail: String,
}

/// Check generic resource limits. File-backed mapped pages are checked only
/// against explicit file-backed limits; they are never folded into anonymous
/// memory limits.
pub fn check_generation_resource_limits(
    baseline: &GenerationResourceSnapshot,
    baseline_mapping_resident_bytes: Option<u64>,
    current: &GenerationResourceSnapshot,
    current_mapping_resident_bytes: Option<u64>,
    limits: &GenerationResourceLimits,
    stage: &str,
) -> Result<(), GenerationResourceLimitBreach> {
    if let (Some(min_available), Some(available)) = (
        limits.min_host_available_bytes,
        current.host_mem_available_bytes,
    ) {
        if available < min_available {
            return Err(GenerationResourceLimitBreach {
                kind: GenerationResourceLimitBreachKind::HostAvailable,
                stage: stage.to_string(),
                observed_bytes: available,
                limit_bytes: min_available,
                detail: format!(
                    "host available memory {available} bytes fell below minimum {min_available} bytes at stage {stage}"
                ),
            });
        }
    }
    if let (Some(limit), Some(observed)) = (
        limits.max_anonymous_bytes,
        current.anonymous_footprint_bytes(),
    ) {
        if observed > limit {
            return Err(GenerationResourceLimitBreach {
                kind: GenerationResourceLimitBreachKind::AnonymousAbsolute,
                stage: stage.to_string(),
                observed_bytes: observed,
                limit_bytes: limit,
                detail: format!(
                    "anonymous resident+swap footprint {observed} bytes exceeded limit {limit} bytes at stage {stage}"
                ),
            });
        }
    }
    if let (Some(limit), Some(baseline_anon), Some(observed)) = (
        limits.max_anonymous_growth_bytes,
        baseline.anonymous_footprint_bytes(),
        current.anonymous_footprint_bytes(),
    ) {
        let growth = observed.saturating_sub(baseline_anon);
        if growth > limit {
            return Err(GenerationResourceLimitBreach {
                kind: GenerationResourceLimitBreachKind::AnonymousGrowth,
                stage: stage.to_string(),
                observed_bytes: growth,
                limit_bytes: limit,
                detail: format!(
                    "anonymous resident+swap growth {growth} bytes exceeded limit {limit} bytes at stage {stage} (baseline {baseline_anon}, current {observed})"
                ),
            });
        }
    }
    if let (Some(limit), Some(observed)) = (
        limits.max_file_backed_resident_bytes,
        current_mapping_resident_bytes,
    ) {
        if observed > limit {
            return Err(GenerationResourceLimitBreach {
                kind: GenerationResourceLimitBreachKind::FileBackedResidentAbsolute,
                stage: stage.to_string(),
                observed_bytes: observed,
                limit_bytes: limit,
                detail: format!(
                    "file-backed resident mapped pages {observed} bytes exceeded limit {limit} bytes at stage {stage}"
                ),
            });
        }
    }
    if let (Some(limit), Some(baseline_file), Some(observed)) = (
        limits.max_file_backed_growth_bytes,
        baseline_mapping_resident_bytes,
        current_mapping_resident_bytes,
    ) {
        let growth = observed.saturating_sub(baseline_file);
        if growth > limit {
            return Err(GenerationResourceLimitBreach {
                kind: GenerationResourceLimitBreachKind::FileBackedResidentGrowth,
                stage: stage.to_string(),
                observed_bytes: growth,
                limit_bytes: limit,
                detail: format!(
                    "file-backed resident mapped page growth {growth} bytes exceeded limit {limit} bytes at stage {stage} (baseline {baseline_file}, current {observed})"
                ),
            });
        }
    }
    Ok(())
}

/// Fail-closed wrapper around `check_generation_resource_limits`: every limit
/// that is configured requires its observation to be present. Missing fields
/// produce `ObservationUnavailable` instead of silently skipping the guard.
pub fn check_generation_resource_limits_strict(
    baseline: &GenerationResourceSnapshot,
    baseline_mapping_resident_bytes: Option<u64>,
    current: &GenerationResourceSnapshot,
    current_mapping_resident_bytes: Option<u64>,
    limits: &GenerationResourceLimits,
    stage: &str,
) -> Result<(), GenerationResourceLimitBreach> {
    let missing = |field: &str, detail: String| GenerationResourceLimitBreach {
        kind: GenerationResourceLimitBreachKind::ObservationUnavailable,
        stage: stage.to_string(),
        observed_bytes: 0,
        limit_bytes: 0,
        detail: format!(
            "required safety observation unavailable at stage {stage}: {field}: {detail}"
        ),
    };
    if limits.min_host_available_bytes.is_some() && current.host_mem_available_bytes.is_none() {
        return Err(missing(
            "host_mem_available_bytes",
            "host memory availability could not be observed".to_string(),
        ));
    }
    if (limits.max_anonymous_bytes.is_some() || limits.max_anonymous_growth_bytes.is_some())
        && current.anonymous_footprint_bytes().is_none()
    {
        return Err(missing(
            "anonymous_footprint_bytes",
            "process anonymous resident/swap counters could not be observed".to_string(),
        ));
    }
    if limits.max_anonymous_growth_bytes.is_some() && baseline.anonymous_footprint_bytes().is_none()
    {
        return Err(missing(
            "baseline_anonymous_footprint_bytes",
            "baseline anonymous footprint is unavailable".to_string(),
        ));
    }
    if limits.max_file_backed_resident_bytes.is_some() && current_mapping_resident_bytes.is_none() {
        return Err(missing(
            "mapping_resident_bytes",
            "model mapping residency could not be observed for an active file-backed limit"
                .to_string(),
        ));
    }
    if limits.max_file_backed_growth_bytes.is_some()
        && (baseline_mapping_resident_bytes.is_none() || current_mapping_resident_bytes.is_none())
    {
        return Err(missing(
            "mapping_resident_bytes",
            "baseline or current model mapping residency is unavailable for an active file-backed growth limit"
                .to_string(),
        ));
    }
    check_generation_resource_limits(
        baseline,
        baseline_mapping_resident_bytes,
        current,
        current_mapping_resident_bytes,
        limits,
        stage,
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GenerationCheckpointAbortKind {
    Cancelled,
    Timeout { elapsed_ms: u64, limit_ms: u64 },
    ResourceLimit(GenerationResourceLimitBreach),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationCheckpointAbort {
    pub kind: GenerationCheckpointAbortKind,
    pub observation: GenerationResourceObservation,
}

impl GenerationCheckpointAbort {
    pub fn stop_reason(&self) -> GenerationStopReason {
        match self.kind {
            GenerationCheckpointAbortKind::Cancelled => GenerationStopReason::Cancelled,
            GenerationCheckpointAbortKind::Timeout { .. } => GenerationStopReason::Timeout,
            GenerationCheckpointAbortKind::ResourceLimit(_) => GenerationStopReason::ResourceLimit,
        }
    }

    pub fn outcome(&self) -> GenerationOutcome {
        match self.kind {
            GenerationCheckpointAbortKind::Cancelled => GenerationOutcome::Cancelled,
            GenerationCheckpointAbortKind::Timeout { .. } => GenerationOutcome::TimedOut,
            GenerationCheckpointAbortKind::ResourceLimit(_) => GenerationOutcome::ResourceLimit,
        }
    }

    pub fn detail(&self) -> String {
        match &self.kind {
            GenerationCheckpointAbortKind::Cancelled => {
                "generation cancelled at bounded checkpoint".to_string()
            }
            GenerationCheckpointAbortKind::Timeout {
                elapsed_ms,
                limit_ms,
            } => {
                format!("generation timeout: elapsed {elapsed_ms} ms exceeded limit {limit_ms} ms")
            }
            GenerationCheckpointAbortKind::ResourceLimit(breach) => breach.detail.clone(),
        }
    }
}

/// Reusable cooperative checkpoint monitor: captures resource/mapping
/// observations and enforces cancellation, timeout and resource limits.
///
/// `Performance` uses cheap safety-guard snapshots at checkpoints plus
/// mapping residency reuse only while the explicit validity policy holds
/// (same native-activity generation, age <= max age, <= max reuses). Any
/// native decode/context activity invalidates the cache. Missing required
/// safety observations fail closed through the strict guard checker.
pub struct GenerationExecutionMonitor {
    limits: GenerationResourceLimits,
    baseline: GenerationResourceSnapshot,
    baseline_mapping_resident_bytes: Option<u64>,
    mapping_targets: std::collections::HashSet<String>,
    started: Instant,
    timeout_ms: Option<u64>,
    policy: CheckpointObservationPolicy,
    native_activity_generation: u64,
    cached_mapping: Option<CachedMappingObservation>,
    stats: CheckpointObservationStats,
}

struct CachedMappingObservation {
    residency: MappingResidency,
    sampled_at: Instant,
    generation: u64,
    reuse_count: u32,
}

impl GenerationExecutionMonitor {
    pub fn new(
        limits: GenerationResourceLimits,
        baseline: GenerationResourceSnapshot,
        baseline_mapping_resident_bytes: Option<u64>,
        mapping_paths: Vec<PathBuf>,
        timeout_ms: Option<u64>,
    ) -> Self {
        Self::new_with_policy(
            limits,
            baseline,
            baseline_mapping_resident_bytes,
            mapping_paths,
            timeout_ms,
            CheckpointObservationPolicy::default(),
        )
    }

    pub fn new_with_policy(
        limits: GenerationResourceLimits,
        baseline: GenerationResourceSnapshot,
        baseline_mapping_resident_bytes: Option<u64>,
        mapping_paths: Vec<PathBuf>,
        timeout_ms: Option<u64>,
        policy: CheckpointObservationPolicy,
    ) -> Self {
        let mapping_targets = crate::page_residency::canonical_mapping_targets(
            mapping_paths.iter().map(|path| path.as_path()),
        );
        Self {
            limits,
            baseline,
            baseline_mapping_resident_bytes,
            mapping_targets,
            started: Instant::now(),
            timeout_ms,
            policy,
            native_activity_generation: 0,
            cached_mapping: None,
            stats: CheckpointObservationStats::default(),
        }
    }

    pub fn mapping_paths(paths: &[PathBuf]) -> Vec<PathBuf> {
        paths.to_vec()
    }

    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    pub fn policy(&self) -> &CheckpointObservationPolicy {
        &self.policy
    }

    pub fn stats(&self) -> CheckpointObservationStats {
        self.stats.clone()
    }

    /// Explicitly invalidate cached mapping residency after native decode or
    /// context/model state activity. Cache reuse is never allowed across this
    /// boundary.
    pub fn invalidate_mapping_cache(&mut self) {
        self.native_activity_generation = self.native_activity_generation.saturating_add(1);
        if self.cached_mapping.take().is_some() {
            self.stats.native_activity_invalidations =
                self.stats.native_activity_invalidations.saturating_add(1);
        }
    }

    fn observe_mapping(&mut self) -> (Option<MappingResidency>, bool, Option<u64>) {
        if let Some(cache) = self.cached_mapping.as_ref() {
            let age = cache.sampled_at.elapsed();
            if self.policy.reuse_mapping_within_validity {
                if cache.generation != self.native_activity_generation {
                    self.stats.mapping_reuse_rejected_generation = self
                        .stats
                        .mapping_reuse_rejected_generation
                        .saturating_add(1);
                } else if age.as_nanos() > u128::from(self.policy.mapping_sample_max_age_ns) {
                    self.stats.mapping_reuse_rejected_age =
                        self.stats.mapping_reuse_rejected_age.saturating_add(1);
                } else if cache.reuse_count >= self.policy.mapping_max_reuses_without_refresh {
                    self.stats.mapping_reuse_rejected_max_reuses = self
                        .stats
                        .mapping_reuse_rejected_max_reuses
                        .saturating_add(1);
                } else {
                    let residency = cache.residency.clone();
                    let age_ns = u64::try_from(age.as_nanos()).unwrap_or(u64::MAX);
                    self.stats.mapping_reused_samples =
                        self.stats.mapping_reused_samples.saturating_add(1);
                    self.stats.max_mapping_reuse_age_ns =
                        self.stats.max_mapping_reuse_age_ns.max(age_ns);
                    if let Some(cache) = self.cached_mapping.as_mut() {
                        cache.reuse_count = cache.reuse_count.saturating_add(1);
                    }
                    return (Some(residency), true, Some(age_ns));
                }
            }
        }
        if self.mapping_targets.is_empty() {
            self.stats.mapping_unavailable = self.stats.mapping_unavailable.saturating_add(1);
            self.cached_mapping = None;
            return (None, false, None);
        }
        let mapping =
            crate::page_residency::model_mapping_residency_canonical_targets(&self.mapping_targets);
        match mapping.as_ref() {
            Some(residency) => {
                self.stats.mapping_fresh_samples =
                    self.stats.mapping_fresh_samples.saturating_add(1);
                self.cached_mapping = Some(CachedMappingObservation {
                    residency: residency.clone(),
                    sampled_at: Instant::now(),
                    generation: self.native_activity_generation,
                    reuse_count: 0,
                });
            }
            None => {
                self.stats.mapping_unavailable = self.stats.mapping_unavailable.saturating_add(1);
                self.cached_mapping = None;
            }
        }
        (mapping, false, None)
    }

    pub fn checkpoint(
        &mut self,
        stage: &str,
        cancel: &AtomicBool,
    ) -> Result<GenerationResourceObservation, Box<GenerationCheckpointAbort>> {
        self.stats.guard_checks = self.stats.guard_checks.saturating_add(1);
        let resource = if self.policy.observation_kind == ResourceObservationKind::FullSample {
            self.stats.full_diagnostic_snapshots =
                self.stats.full_diagnostic_snapshots.saturating_add(1);
            capture_generation_resource_snapshot()
        } else {
            self.stats.safety_guard_snapshots = self.stats.safety_guard_snapshots.saturating_add(1);
            capture_generation_guard_snapshot()
        };
        let mapping_required = self.limits.max_file_backed_resident_bytes.is_some()
            || self.limits.max_file_backed_growth_bytes.is_some()
            || !self.policy.skip_mapping_without_active_file_limit;
        let (mapping, mapping_reused, mapping_sample_age_ns) = if mapping_required {
            self.observe_mapping()
        } else {
            self.stats.mapping_observations_skipped_without_active_limit = self
                .stats
                .mapping_observations_skipped_without_active_limit
                .saturating_add(1);
            self.cached_mapping = None;
            (None, false, None)
        };
        let observation = GenerationResourceObservation {
            stage: stage.to_string(),
            resource: resource.clone(),
            mapping_residency: mapping.clone(),
            native_memory: None,
            observation_kind: self.policy.observation_kind,
            guard_evaluated: true,
            mapping_reused,
            mapping_sample_age_ns,
        };
        if cancel.load(Ordering::Relaxed) {
            return Err(Box::new(GenerationCheckpointAbort {
                kind: GenerationCheckpointAbortKind::Cancelled,
                observation,
            }));
        }
        if let Some(limit_ms) = self.timeout_ms {
            let elapsed_ms = u64::try_from(self.elapsed().as_millis()).unwrap_or(u64::MAX);
            if elapsed_ms >= limit_ms {
                return Err(Box::new(GenerationCheckpointAbort {
                    kind: GenerationCheckpointAbortKind::Timeout {
                        elapsed_ms,
                        limit_ms,
                    },
                    observation,
                }));
            }
        }
        let mapping_resident = mapping.as_ref().map(|mapping| mapping.rss_bytes);
        if let Err(breach) = check_generation_resource_limits_strict(
            &self.baseline,
            self.baseline_mapping_resident_bytes,
            &resource,
            mapping_resident,
            &self.limits,
            stage,
        ) {
            if breach.kind == GenerationResourceLimitBreachKind::ObservationUnavailable {
                self.stats.guard_observation_unavailable_breaches = self
                    .stats
                    .guard_observation_unavailable_breaches
                    .saturating_add(1);
            }
            return Err(Box::new(GenerationCheckpointAbort {
                kind: GenerationCheckpointAbortKind::ResourceLimit(breach),
                observation,
            }));
        }
        Ok(observation)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerationPeakMetrics {
    pub baseline_anonymous_footprint_bytes: Option<u64>,
    pub peak_process_rss_bytes: Option<u64>,
    pub peak_anonymous_rss_bytes: Option<u64>,
    pub peak_anonymous_footprint_bytes: Option<u64>,
    pub peak_file_backed_rss_bytes: Option<u64>,
    pub peak_process_pss_bytes: Option<u64>,
    pub peak_mapping_resident_bytes: Option<u64>,
    pub peak_mapping_pss_bytes: Option<u64>,
    pub min_host_available_bytes: Option<u64>,
    pub anonymous_growth_bytes: Option<u64>,
    pub file_backed_resident_growth_bytes: Option<u64>,
    pub peak_native_model_bytes: Option<u64>,
    pub peak_native_context_bytes: Option<u64>,
    pub peak_native_compute_bytes: Option<u64>,
}

impl GenerationPeakMetrics {
    /// Merge another execution's peak metrics into this session-level set.
    /// Peak fields take maxima, host-available takes the minimum, and growth is
    /// recomputed from this metrics baseline when available.
    pub fn merge(&mut self, other: &Self) {
        if self.baseline_anonymous_footprint_bytes.is_none() {
            self.baseline_anonymous_footprint_bytes = other.baseline_anonymous_footprint_bytes;
        }
        for (target, next) in [
            (
                &mut self.peak_process_rss_bytes,
                other.peak_process_rss_bytes,
            ),
            (
                &mut self.peak_anonymous_rss_bytes,
                other.peak_anonymous_rss_bytes,
            ),
            (
                &mut self.peak_anonymous_footprint_bytes,
                other.peak_anonymous_footprint_bytes,
            ),
            (
                &mut self.peak_file_backed_rss_bytes,
                other.peak_file_backed_rss_bytes,
            ),
            (
                &mut self.peak_process_pss_bytes,
                other.peak_process_pss_bytes,
            ),
            (
                &mut self.peak_mapping_resident_bytes,
                other.peak_mapping_resident_bytes,
            ),
            (
                &mut self.peak_mapping_pss_bytes,
                other.peak_mapping_pss_bytes,
            ),
            (
                &mut self.peak_native_model_bytes,
                other.peak_native_model_bytes,
            ),
            (
                &mut self.peak_native_context_bytes,
                other.peak_native_context_bytes,
            ),
            (
                &mut self.peak_native_compute_bytes,
                other.peak_native_compute_bytes,
            ),
        ] {
            *target = max_opt(*target, next);
        }
        self.min_host_available_bytes = min_opt(
            self.min_host_available_bytes,
            other.min_host_available_bytes,
        );
        if let (Some(base), Some(peak)) = (
            self.baseline_anonymous_footprint_bytes,
            self.peak_anonymous_footprint_bytes,
        ) {
            self.anonymous_growth_bytes = Some(peak.saturating_sub(base));
        }
        if let Some(other_growth) = other.file_backed_resident_growth_bytes {
            self.file_backed_resident_growth_bytes =
                max_opt(self.file_backed_resident_growth_bytes, Some(other_growth));
        }
    }

    pub fn from_execution(
        baseline: &GenerationResourceSnapshot,
        baseline_mapping_resident: Option<u64>,
        resource_observations: &[GenerationResourceObservation],
        decode_observations: &[GenerationDecodeObservation],
    ) -> Self {
        let mut metrics = Self {
            baseline_anonymous_footprint_bytes: baseline.anonymous_footprint_bytes(),
            ..Self::default()
        };
        for observation in resource_observations {
            let resource = &observation.resource;
            metrics.peak_process_rss_bytes = max_opt(
                metrics.peak_process_rss_bytes,
                resource.process_vm_rss_bytes,
            );
            metrics.peak_anonymous_rss_bytes = max_opt(
                metrics.peak_anonymous_rss_bytes,
                resource.process_rss_anon_bytes,
            );
            metrics.peak_anonymous_footprint_bytes = max_opt(
                metrics.peak_anonymous_footprint_bytes,
                resource.anonymous_footprint_bytes(),
            );
            metrics.peak_file_backed_rss_bytes = max_opt(
                metrics.peak_file_backed_rss_bytes,
                resource.process_rss_file_bytes,
            );
            metrics.peak_process_pss_bytes =
                max_opt(metrics.peak_process_pss_bytes, resource.process_pss_bytes);
            metrics.min_host_available_bytes = min_opt(
                metrics.min_host_available_bytes,
                resource.host_mem_available_bytes,
            );
            if let Some(mapping) = observation.mapping_residency.as_ref() {
                metrics.peak_mapping_resident_bytes =
                    max_opt(metrics.peak_mapping_resident_bytes, Some(mapping.rss_bytes));
                metrics.peak_mapping_pss_bytes =
                    max_opt(metrics.peak_mapping_pss_bytes, Some(mapping.pss_bytes));
            }
        }
        for observation in decode_observations {
            metrics.peak_process_rss_bytes = max_opt(
                metrics.peak_process_rss_bytes,
                observation.process_rss_bytes,
            );
            metrics.peak_anonymous_rss_bytes = max_opt(
                metrics.peak_anonymous_rss_bytes,
                observation.process_anonymous_bytes,
            );
            metrics.peak_file_backed_rss_bytes = max_opt(
                metrics.peak_file_backed_rss_bytes,
                observation.process_rss_file_bytes,
            );
            metrics.peak_process_pss_bytes = max_opt(
                metrics.peak_process_pss_bytes,
                observation.process_pss_bytes,
            );
            metrics.peak_mapping_resident_bytes = max_opt(
                metrics.peak_mapping_resident_bytes,
                observation.mapping_resident_bytes,
            );
            metrics.peak_mapping_pss_bytes = max_opt(
                metrics.peak_mapping_pss_bytes,
                observation.mapping_pss_bytes,
            );
            metrics.min_host_available_bytes = min_opt(
                metrics.min_host_available_bytes,
                observation.host_mem_available_bytes,
            );
            metrics.peak_native_model_bytes = max_opt(
                metrics.peak_native_model_bytes,
                observation.native_model_bytes,
            );
            metrics.peak_native_context_bytes = max_opt(
                metrics.peak_native_context_bytes,
                observation.native_context_bytes,
            );
            metrics.peak_native_compute_bytes = max_opt(
                metrics.peak_native_compute_bytes,
                observation.native_compute_bytes,
            );
        }
        if let (Some(base), Some(peak)) = (
            metrics.baseline_anonymous_footprint_bytes,
            metrics.peak_anonymous_footprint_bytes,
        ) {
            metrics.anonymous_growth_bytes = Some(peak.saturating_sub(base));
        }
        if let (Some(base), Some(peak)) = (
            baseline_mapping_resident,
            metrics.peak_mapping_resident_bytes,
        ) {
            metrics.file_backed_resident_growth_bytes = Some(peak.saturating_sub(base));
        }
        metrics
    }
}

fn max_opt(current: Option<u64>, next: Option<u64>) -> Option<u64> {
    match (current, next) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn min_opt(current: Option<u64>, next: Option<u64>) -> Option<u64> {
    match (current, next) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GenerationObservationErrorKind {
    EmptyLogits,
    LogitsLengthMismatch,
    NonFiniteLogits,
    InvalidPhase,
    NonContiguousPosition,
    NonSequentialStep,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationObservationError {
    pub kind: GenerationObservationErrorKind,
    pub detail: String,
}

/// Validate the critical provider observation invariants before a decode
/// result is accepted for sampling or reporting. Native memory breakdown gaps
/// are reported separately as non-fatal limitations.
pub fn validate_decode_observation(
    observation: &GenerationDecodeObservation,
    expected_vocab_len: Option<usize>,
    expected_step: Option<u32>,
) -> Result<(), GenerationObservationError> {
    if observation.logits_len == 0 {
        return Err(GenerationObservationError {
            kind: GenerationObservationErrorKind::EmptyLogits,
            detail: "provider decode returned an empty logits vector".to_string(),
        });
    }
    if let Some(expected) = expected_vocab_len {
        if expected > 0 && observation.logits_len != expected {
            return Err(GenerationObservationError {
                kind: GenerationObservationErrorKind::LogitsLengthMismatch,
                detail: format!(
                    "provider logits length {} does not match model vocabulary size {expected}",
                    observation.logits_len
                ),
            });
        }
    }
    if !observation.finite_logits_ok {
        return Err(GenerationObservationError {
            kind: GenerationObservationErrorKind::NonFiniteLogits,
            detail: observation.finite_logits_check.clone(),
        });
    }
    if observation.phase != "prompt" && observation.phase != "continuation" {
        return Err(GenerationObservationError {
            kind: GenerationObservationErrorKind::InvalidPhase,
            detail: format!("unknown decode observation phase '{}'", observation.phase),
        });
    }
    if let Some(step) = expected_step {
        if observation.step != step {
            return Err(GenerationObservationError {
                kind: GenerationObservationErrorKind::NonSequentialStep,
                detail: format!(
                    "decode observation step {} is not expected step {step}",
                    observation.step
                ),
            });
        }
    }
    Ok(())
}

pub fn validate_observation_progression(
    observations: &[GenerationDecodeObservation],
    expected_step_start: u32,
    expected_vocab_len: Option<usize>,
) -> Result<(), GenerationObservationError> {
    let mut previous_end: Option<u32> = None;
    for (index, observation) in observations.iter().enumerate() {
        let expected_step = expected_step_start.saturating_add(index as u32);
        validate_decode_observation(observation, expected_vocab_len, Some(expected_step))?;
        if let Some(previous_end) = previous_end {
            if observation.start_position != previous_end {
                return Err(GenerationObservationError {
                    kind: GenerationObservationErrorKind::NonContiguousPosition,
                    detail: format!(
                        "decode observation at step {} starts at position {}, expected {previous_end}",
                        observation.step, observation.start_position
                    ),
                });
            }
        }
        previous_end = Some(
            observation
                .start_position
                .checked_add(observation.tokens_decoded)
                .ok_or_else(|| GenerationObservationError {
                    kind: GenerationObservationErrorKind::NonContiguousPosition,
                    detail: "decode observation position overflow".to_string(),
                })?,
        );
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerationEmissionSource {
    Token,
    Finish,
}

/// One attempted text emission derived from sampled tokens or the decoder
/// finish step. Token generation and text emission are distinct: a token may
/// emit an empty piece (for example while UTF-8 is incomplete), and the finish
/// step may emit a trailing replacement piece without a new token.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerationEmissionEvent {
    pub sequence: u32,
    pub source: GenerationEmissionSource,
    pub token_index: Option<u32>,
    pub token_id: Option<u32>,
    pub elapsed_ns: u64,
    pub piece: String,
    pub piece_bytes: usize,
    pub piece_chars: usize,
    pub empty_piece: bool,
    pub sink_called: bool,
    pub sink_accepted: bool,
    pub cumulative_text_bytes: usize,
    pub cumulative_text_chars: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerationEmissionSummary {
    pub sampled_tokens: u32,
    pub emission_events: u32,
    pub nonempty_pieces: u32,
    pub empty_pieces: u32,
    pub sink_called_pieces: u32,
    pub sink_accepted_pieces: u32,
    pub finish_event_present: bool,
    pub finish_piece_nonempty: bool,
    pub sink_accepted_text: String,
    pub sink_accepted_text_bytes: usize,
    pub sink_accepted_text_chars: usize,
}

pub fn summarize_generation_emissions(
    emissions: &[GenerationEmissionEvent],
    sink_accepted_text: &str,
    sampled_tokens: u32,
) -> GenerationEmissionSummary {
    let mut summary = GenerationEmissionSummary {
        sampled_tokens,
        emission_events: emissions.len() as u32,
        sink_accepted_text: sink_accepted_text.to_string(),
        sink_accepted_text_bytes: sink_accepted_text.len(),
        sink_accepted_text_chars: sink_accepted_text.chars().count(),
        ..GenerationEmissionSummary::default()
    };
    for event in emissions {
        if event.empty_piece {
            summary.empty_pieces = summary.empty_pieces.saturating_add(1);
        } else {
            summary.nonempty_pieces = summary.nonempty_pieces.saturating_add(1);
        }
        if event.sink_called {
            summary.sink_called_pieces = summary.sink_called_pieces.saturating_add(1);
        }
        if event.sink_accepted {
            summary.sink_accepted_pieces = summary.sink_accepted_pieces.saturating_add(1);
        }
        if event.source == GenerationEmissionSource::Finish {
            summary.finish_event_present = true;
            summary.finish_piece_nonempty = !event.empty_piece;
        }
    }
    summary
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoundedGenerationReport {
    pub schema_version: u32,
    pub input_mode: String,
    pub max_generated_tokens: u32,
    pub max_prompt_tokens: Option<u32>,
    pub timeout_ms: Option<u64>,
    pub stop_tokens: Vec<u32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub requested_context_reuse: ContextReusePolicy,
    #[serde(default)]
    pub prefix_trim_fallback: bool,
    pub requested_resource_limits: GenerationResourceLimits,
    pub effective_resource_limits: GenerationResourceLimits,
    pub prompt_tokens: Option<Vec<u32>>,
    pub prompt_encoding_error: Option<String>,
    pub outcome: GenerationOutcome,
    pub stop_reason: GenerationStopReason,
    pub stop_detail: Option<String>,
    pub error: Option<String>,
    pub successful: bool,
    pub generation: Option<crate::inference_service::GenerationReport>,
    /// Partial generated token IDs and text for non-completed outcomes.
    #[serde(default)]
    pub partial_token_ids: Vec<u32>,
    #[serde(default)]
    pub partial_text: Option<String>,
    pub observations: Vec<GenerationDecodeObservation>,
    #[serde(default)]
    pub emissions: Vec<GenerationEmissionEvent>,
    #[serde(default)]
    pub emission_summary: GenerationEmissionSummary,
    #[serde(default)]
    pub observation_profile: ObservationProfile,
    #[serde(default)]
    pub timing_breakdown: GenerationTimingBreakdown,
    #[serde(default)]
    pub performance_summary: GenerationPerformanceSummary,
    #[serde(default)]
    pub checkpoint_observation_policy: CheckpointObservationPolicy,
    #[serde(default)]
    pub checkpoint_observation_stats: CheckpointObservationStats,
    pub resource_observations: Vec<GenerationResourceObservation>,
    pub observation_errors: Vec<String>,
    /// Non-fatal execution fallbacks (for example prefix KV trim refusal
    /// followed by clear-KV full re-prefill). Warnings are explicit and do not
    /// hide provider limitations.
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default)]
    pub hybrid_pipeline: Option<crate::hybrid_pipeline::HybridPipelineRequestReport>,
    pub prompt_tokens_decoded: u32,
    pub continuation_tokens_decoded: u32,
    pub prefix_reused_tokens: u64,
    pub peaks: GenerationPeakMetrics,
    pub state_before: crate::inference_service::ServiceState,
    pub state_after: crate::inference_service::ServiceState,
    pub context_disposition: GenerationContextDisposition,
}

impl BoundedGenerationReport {
    pub fn new(
        request: &BoundedGenerationRequest,
        state_before: crate::inference_service::ServiceState,
        effective_resource_limits: GenerationResourceLimits,
    ) -> Self {
        Self {
            schema_version: BOUNDED_GENERATION_SCHEMA_VERSION,
            input_mode: if request.is_text_prompt() {
                "text_prompt_streaming".to_string()
            } else {
                "explicit_tokens".to_string()
            },
            max_generated_tokens: request.max_generated_tokens,
            max_prompt_tokens: request.max_prompt_tokens,
            timeout_ms: request.timeout_ms,
            stop_tokens: request.stop_tokens.clone(),
            seed: request.seed,
            requested_context_reuse: request.context_reuse,
            prefix_trim_fallback: false,
            requested_resource_limits: request.resource_limits.clone(),
            effective_resource_limits,
            prompt_tokens: None,
            prompt_encoding_error: None,
            outcome: GenerationOutcome::Failed,
            stop_reason: GenerationStopReason::OtherError,
            stop_detail: None,
            error: None,
            successful: false,
            generation: None,
            partial_token_ids: Vec::new(),
            partial_text: None,
            observations: Vec::new(),
            emissions: Vec::new(),
            emission_summary: GenerationEmissionSummary::default(),
            observation_profile: request.observation_profile,
            timing_breakdown: GenerationTimingBreakdown::default(),
            performance_summary: GenerationPerformanceSummary {
                schema_version: PERFORMANCE_SCHEMA_VERSION,
                observation_profile: request.observation_profile,
                ..GenerationPerformanceSummary::default()
            },
            checkpoint_observation_policy: CheckpointObservationPolicy::for_profile(
                request.observation_profile,
            ),
            checkpoint_observation_stats: CheckpointObservationStats::default(),
            resource_observations: Vec::new(),
            observation_errors: Vec::new(),
            warnings: Vec::new(),
            hybrid_pipeline: None,
            prompt_tokens_decoded: 0,
            continuation_tokens_decoded: 0,
            prefix_reused_tokens: 0,
            peaks: GenerationPeakMetrics::default(),
            state_before,
            state_after: state_before,
            context_disposition: GenerationContextDisposition::Unchanged,
        }
    }

    pub fn failed_observations_are_accepted(&self) -> bool {
        self.observation_errors.is_empty()
    }

    /// Recompute the derived performance summary from timing, emissions and
    /// generation stats. Safe to call after every terminal path.
    pub fn refresh_performance_summary(&mut self) {
        let inter_token_latency = inter_token_latency_from_emissions(&self.emissions);
        let stats = self.generation.as_ref().map(|generation| &generation.stats);
        self.performance_summary = summarize_generation_performance(
            self.observation_profile,
            self.timing_breakdown.clone(),
            inter_token_latency,
            stats.map_or(0.0, |stats| stats.prompt_tokens_per_second),
            stats.map_or(0.0, |stats| stats.generation_tokens_per_second),
            stats.and_then(|stats| stats.decode_tokens_per_second),
        );
    }
}

/// Inter-token latency distribution from consecutive sampled-token emission
/// timestamps. The first token interval is TTFT and is intentionally excluded.
pub fn inter_token_latency_from_emissions(emissions: &[GenerationEmissionEvent]) -> LatencySummary {
    let mut summary = LatencySummary::default();
    let mut previous: Option<u64> = None;
    for event in emissions {
        if event.source != GenerationEmissionSource::Token {
            continue;
        }
        if let Some(previous_ns) = previous {
            summary.observe(event.elapsed_ns.saturating_sub(previous_ns));
        }
        previous = Some(event.elapsed_ns);
    }
    summary
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obs(step: u32, phase: &str, start: u32, len: usize) -> GenerationDecodeObservation {
        GenerationDecodeObservation {
            schema_version: BOUNDED_GENERATION_SCHEMA_VERSION,
            step,
            phase: phase.to_string(),
            tokens_decoded: 1,
            start_position: start,
            elapsed_ns: 1,
            logits_len: len,
            logits_copy_bytes: (len as u64) * 4,
            finite_logits_ok: true,
            finite_logits_check: "passed".to_string(),
            argmax_token: Some(0),
            logits_checksum_fnv1a64: "0000000000000000".to_string(),
            logits_min: Some(0.0),
            logits_max: Some(1.0),
            process_rss_bytes: None,
            process_pss_bytes: None,
            process_anonymous_bytes: None,
            native_model_bytes: None,
            native_context_bytes: None,
            native_compute_bytes: None,
            process_rss_file_bytes: None,
            process_swap_bytes: None,
            host_mem_available_bytes: None,
            mapping_resident_bytes: None,
            mapping_pss_bytes: None,
            mapping_mapped_bytes: None,
        }
    }

    #[test]
    fn request_and_limit_validation_rejects_invalid_bounds() {
        let valid = BoundedGenerationRequest {
            prompt: Some("hello".to_string()),
            prompt_tokens: None,
            max_generated_tokens: 4,
            max_prompt_tokens: Some(8),
            temperature: 0.0,
            top_k: None,
            top_p: None,
            seed: None,
            stop_tokens: vec![2],
            timeout_ms: Some(1000),
            resource_limits: GenerationResourceLimits {
                min_host_available_bytes: Some(1),
                max_anonymous_bytes: Some(2),
                max_anonymous_growth_bytes: Some(3),
                max_file_backed_resident_bytes: Some(4),
                max_file_backed_growth_bytes: Some(5),
            },
            context_reuse: ContextReusePolicy::ServiceDefault,
            observation_profile: ObservationProfile::Full,
        };
        assert!(valid.validate().is_ok());
        let mut bad = valid.clone();
        bad.max_generated_tokens = 0;
        assert!(bad.validate().is_err());
        let mut bad = valid.clone();
        bad.prompt_tokens = Some(vec![1]);
        assert!(bad.validate().is_err());
        let mut bad = valid.clone();
        bad.temperature = f32::NAN;
        assert!(bad.validate().is_err());
        let mut bad = valid.clone();
        bad.top_p = Some(0.0);
        assert!(bad.validate().is_err());
        let mut bad = valid.clone();
        bad.timeout_ms = Some(0);
        assert!(bad.validate().is_err());
        let mut bad = valid;
        bad.resource_limits.max_anonymous_bytes = Some(0);
        assert!(bad.validate().is_err());
    }

    #[test]
    fn resource_limits_keep_anonymous_and_file_backed_separate() {
        let baseline = GenerationResourceSnapshot {
            host_mem_available_bytes: Some(2_000),
            process_rss_anon_bytes: Some(100),
            process_swap_bytes: Some(50),
            process_rss_file_bytes: Some(20_000),
            ..Default::default()
        };
        let limits = GenerationResourceLimits {
            min_host_available_bytes: Some(1_000),
            max_anonymous_bytes: Some(200),
            max_anonymous_growth_bytes: Some(40),
            max_file_backed_resident_bytes: Some(10_000),
            max_file_backed_growth_bytes: None,
        };
        // Anonymous footprint 150 is within 200; mapping resident can be
        // 5,000 even though it is far larger than the anonymous allowance.
        assert!(check_generation_resource_limits(
            &baseline,
            Some(0),
            &baseline,
            Some(5_000),
            &limits,
            "ok"
        )
        .is_ok());

        let mut low_host = baseline.clone();
        low_host.host_mem_available_bytes = Some(999);
        assert_eq!(
            check_generation_resource_limits(
                &baseline,
                Some(0),
                &low_host,
                Some(0),
                &limits,
                "host"
            )
            .unwrap_err()
            .kind,
            GenerationResourceLimitBreachKind::HostAvailable
        );

        let mut anon_growth = baseline.clone();
        anon_growth.process_rss_anon_bytes = Some(141); // footprint 191, growth 41
        assert_eq!(
            check_generation_resource_limits(
                &baseline,
                Some(0),
                &anon_growth,
                Some(0),
                &limits,
                "anon"
            )
            .unwrap_err()
            .kind,
            GenerationResourceLimitBreachKind::AnonymousGrowth
        );

        assert_eq!(
            check_generation_resource_limits(
                &baseline,
                Some(0),
                &baseline,
                Some(10_001),
                &limits,
                "file"
            )
            .unwrap_err()
            .kind,
            GenerationResourceLimitBreachKind::FileBackedResidentAbsolute
        );

        let file_limits = GenerationResourceLimits {
            max_file_backed_growth_bytes: Some(499),
            ..Default::default()
        };
        assert_eq!(
            check_generation_resource_limits(
                &baseline,
                Some(100),
                &baseline,
                Some(600),
                &file_limits,
                "file-growth"
            )
            .unwrap_err()
            .kind,
            GenerationResourceLimitBreachKind::FileBackedResidentGrowth
        );
    }

    #[test]
    fn guard_snapshot_omits_diagnostic_only_fields() {
        let snapshot = capture_generation_guard_snapshot();
        assert!(snapshot.process_pss_bytes.is_none());
        assert!(snapshot.process_pss_anon_bytes.is_none());
        assert!(snapshot.process_pss_file_bytes.is_none());
        assert!(snapshot.process_anonymous_bytes.is_none());
        assert!(snapshot.loadavg.is_none());
        assert!(snapshot.host_mem_total_bytes.is_some());
        assert!(snapshot.host_mem_available_bytes.is_some());
        assert!(snapshot.process_rss_anon_bytes.is_some());
    }

    #[test]
    fn strict_guard_rejects_missing_required_observations() {
        let missing = GenerationResourceSnapshot::default();
        let host_limits = GenerationResourceLimits {
            min_host_available_bytes: Some(1),
            ..Default::default()
        };
        assert_eq!(
            check_generation_resource_limits_strict(
                &missing,
                None,
                &missing,
                None,
                &host_limits,
                "missing-host"
            )
            .unwrap_err()
            .kind,
            GenerationResourceLimitBreachKind::ObservationUnavailable
        );
        let anon_limits = GenerationResourceLimits {
            max_anonymous_bytes: Some(1),
            ..Default::default()
        };
        assert_eq!(
            check_generation_resource_limits_strict(
                &missing,
                None,
                &missing,
                None,
                &anon_limits,
                "missing-anon"
            )
            .unwrap_err()
            .kind,
            GenerationResourceLimitBreachKind::ObservationUnavailable
        );
        let file_limits = GenerationResourceLimits {
            max_file_backed_resident_bytes: Some(10),
            ..Default::default()
        };
        let observed = GenerationResourceSnapshot {
            host_mem_available_bytes: Some(1000),
            process_rss_anon_bytes: Some(10),
            process_swap_bytes: Some(0),
            ..Default::default()
        };
        assert_eq!(
            check_generation_resource_limits_strict(
                &observed,
                Some(0),
                &observed,
                None,
                &file_limits,
                "missing-mapping"
            )
            .unwrap_err()
            .kind,
            GenerationResourceLimitBreachKind::ObservationUnavailable
        );
        assert!(check_generation_resource_limits_strict(
            &observed,
            Some(0),
            &observed,
            Some(10),
            &file_limits,
            "observed"
        )
        .is_ok());
        let growth_limits = GenerationResourceLimits {
            max_file_backed_growth_bytes: Some(5),
            ..Default::default()
        };
        assert_eq!(
            check_generation_resource_limits_strict(
                &observed,
                None,
                &observed,
                Some(10),
                &growth_limits,
                "missing-baseline-mapping"
            )
            .unwrap_err()
            .kind,
            GenerationResourceLimitBreachKind::ObservationUnavailable
        );
        let anon_growth_limits = GenerationResourceLimits {
            max_anonymous_growth_bytes: Some(5),
            ..Default::default()
        };
        assert_eq!(
            check_generation_resource_limits_strict(
                &missing,
                None,
                &observed,
                Some(10),
                &anon_growth_limits,
                "missing-baseline-anon"
            )
            .unwrap_err()
            .kind,
            GenerationResourceLimitBreachKind::ObservationUnavailable
        );
    }

    #[test]
    fn performance_monitor_reuses_only_valid_mapping_cache_and_fails_closed() {
        let baseline = GenerationResourceSnapshot {
            host_mem_available_bytes: Some(1_000_000),
            process_rss_anon_bytes: Some(100),
            process_swap_bytes: Some(0),
            ..Default::default()
        };
        let mut policy = CheckpointObservationPolicy::for_profile(ObservationProfile::Performance);
        assert_eq!(
            policy.observation_kind,
            ResourceObservationKind::SafetyGuardSample
        );
        // Exercise cache semantics without an active file limit (the default
        // Performance policy skips optional mapping work in that case).
        policy.skip_mapping_without_active_file_limit = false;
        let cached = MappingResidency {
            mapping_count: 1,
            mapped_bytes: 1_000,
            rss_bytes: 500,
            pss_bytes: 500,
            ..Default::default()
        };
        let mut monitor = GenerationExecutionMonitor::new_with_policy(
            GenerationResourceLimits::default(),
            baseline.clone(),
            Some(100),
            vec![PathBuf::from("/nonexistent/n3-4-model.gguf")],
            Some(60_000),
            policy.clone(),
        );
        monitor.cached_mapping = Some(CachedMappingObservation {
            residency: cached.clone(),
            sampled_at: Instant::now(),
            generation: monitor.native_activity_generation,
            reuse_count: 0,
        });
        let cancel = AtomicBool::new(false);
        let first = monitor
            .checkpoint("reused", &cancel)
            .expect("reused checkpoint");
        assert_eq!(
            first.observation_kind,
            ResourceObservationKind::SafetyGuardSample
        );
        assert!(first.guard_evaluated);
        assert!(first.mapping_reused);
        assert!(first.mapping_sample_age_ns.is_some());
        assert_eq!(first.mapping_residency, Some(cached.clone()));
        assert_eq!(monitor.stats().mapping_reused_samples, 1);
        assert_eq!(monitor.stats().safety_guard_snapshots, 1);

        // Exceeding max reuse count forces a fresh attempt, which cannot observe
        // the nonexistent mapping; no file-backed limit is set so the checkpoint
        // still succeeds, but the missing mapping is explicit in stats/observation.
        let second = monitor.checkpoint("no-reuse", &cancel).expect("checkpoint");
        assert!(!second.mapping_reused);
        assert!(second.mapping_residency.is_none());
        assert_eq!(monitor.stats().mapping_reuse_rejected_max_reuses, 1);
        assert_eq!(monitor.stats().mapping_unavailable, 1);

        // Too-old samples are rejected even when generation matches.
        monitor.cached_mapping = Some(CachedMappingObservation {
            residency: cached.clone(),
            sampled_at: Instant::now() - Duration::from_secs(5),
            generation: monitor.native_activity_generation,
            reuse_count: 0,
        });
        let aged = monitor.checkpoint("aged", &cancel).expect("checkpoint");
        assert!(!aged.mapping_reused);
        assert_eq!(monitor.stats().mapping_reuse_rejected_age, 1);

        // Native activity explicitly invalidates the cache.
        monitor.cached_mapping = Some(CachedMappingObservation {
            residency: cached,
            sampled_at: Instant::now(),
            generation: monitor.native_activity_generation,
            reuse_count: 0,
        });
        monitor.invalidate_mapping_cache();
        assert!(monitor.cached_mapping.is_none());
        let invalidated = monitor
            .checkpoint("invalidated", &cancel)
            .expect("checkpoint");
        assert!(!invalidated.mapping_reused);
        assert!(monitor.stats().native_activity_invalidations >= 1);

        // With an active file-backed limit, missing required mapping
        // observation fails closed as a resource-limit stop.
        let strict_policy =
            CheckpointObservationPolicy::for_profile(ObservationProfile::Performance);
        let mut strict = GenerationExecutionMonitor::new_with_policy(
            GenerationResourceLimits {
                max_file_backed_resident_bytes: Some(1_000),
                ..Default::default()
            },
            baseline,
            Some(100),
            vec![PathBuf::from("/nonexistent/n3-4-model.gguf")],
            Some(60_000),
            strict_policy,
        );
        let abort = strict.checkpoint("strict", &cancel).unwrap_err();
        assert_eq!(abort.stop_reason(), GenerationStopReason::ResourceLimit);
        match abort.kind {
            GenerationCheckpointAbortKind::ResourceLimit(breach) => assert_eq!(
                breach.kind,
                GenerationResourceLimitBreachKind::ObservationUnavailable
            ),
            other => panic!("unexpected abort kind: {other:?}"),
        }
        assert_eq!(strict.stats().guard_observation_unavailable_breaches, 1);
    }

    #[test]
    fn performance_monitor_skips_optional_mapping_without_active_file_limit() {
        let baseline = GenerationResourceSnapshot {
            host_mem_available_bytes: Some(1_000_000),
            process_rss_anon_bytes: Some(100),
            process_swap_bytes: Some(0),
            ..Default::default()
        };
        let limits = GenerationResourceLimits {
            min_host_available_bytes: Some(1),
            max_anonymous_bytes: Some(1_000_000_000_000),
            ..Default::default()
        };
        let policy = CheckpointObservationPolicy::for_profile(ObservationProfile::Performance);
        assert!(policy.skip_mapping_without_active_file_limit);
        let mut performance = GenerationExecutionMonitor::new_with_policy(
            limits.clone(),
            baseline.clone(),
            None,
            vec![PathBuf::from("/nonexistent/n3-5-model.gguf")],
            Some(60_000),
            policy,
        );
        let cancel = AtomicBool::new(false);
        let observation = performance
            .checkpoint("safety-without-file-limit", &cancel)
            .expect("safety checkpoint without file-backed limit");
        assert!(observation.guard_evaluated);
        assert!(observation.mapping_residency.is_none());
        assert!(!observation.mapping_reused);
        let stats = performance.stats();
        assert_eq!(stats.mapping_observations_skipped_without_active_limit, 1);
        assert_eq!(stats.mapping_fresh_samples, 0);
        assert_eq!(stats.mapping_unavailable, 0);
        assert_eq!(stats.guard_observation_unavailable_breaches, 0);

        // Full profile preserves diagnostic mapping sampling even when no
        // file-backed limit requires it.
        let full_policy = CheckpointObservationPolicy::for_profile(ObservationProfile::Full);
        assert!(!full_policy.skip_mapping_without_active_file_limit);
        let mut full = GenerationExecutionMonitor::new_with_policy(
            limits,
            baseline,
            None,
            vec![PathBuf::from("/nonexistent/n3-5-model.gguf")],
            Some(60_000),
            full_policy,
        );
        let observation = full
            .checkpoint("full-diagnostic", &cancel)
            .expect("full checkpoint keeps diagnostic behavior");
        assert!(observation.mapping_residency.is_none());
        let stats = full.stats();
        assert_eq!(stats.mapping_observations_skipped_without_active_limit, 0);
        assert_eq!(stats.mapping_unavailable, 1);
    }

    #[test]
    fn monitor_checks_cancel_timeout_and_records_observation() {
        let baseline = GenerationResourceSnapshot {
            host_mem_available_bytes: Some(1_000),
            process_rss_anon_bytes: Some(100),
            ..Default::default()
        };
        let limits = GenerationResourceLimits::default();
        let mut monitor = GenerationExecutionMonitor::new(
            limits.clone(),
            baseline.clone(),
            Some(0),
            Vec::new(),
            Some(60_000),
        );
        let cancel = AtomicBool::new(false);
        let observation = monitor.checkpoint("step", &cancel).expect("checkpoint");
        assert_eq!(observation.stage, "step");

        let cancel = AtomicBool::new(true);
        let abort = monitor.checkpoint("cancelled", &cancel).unwrap_err();
        assert_eq!(abort.stop_reason(), GenerationStopReason::Cancelled);
        assert_eq!(abort.outcome(), GenerationOutcome::Cancelled);

        let mut expired =
            GenerationExecutionMonitor::new(limits, baseline, Some(0), Vec::new(), Some(1));
        std::thread::sleep(Duration::from_millis(2));
        let abort = expired
            .checkpoint("expired", &AtomicBool::new(false))
            .unwrap_err();
        assert_eq!(abort.stop_reason(), GenerationStopReason::Timeout);
    }

    #[test]
    fn observation_validation_rejects_malformed_provider_sequences() {
        let empty = obs(1, "prompt", 0, 0);
        assert_eq!(
            validate_decode_observation(&empty, Some(10), Some(1))
                .unwrap_err()
                .kind,
            GenerationObservationErrorKind::EmptyLogits
        );
        let bad_vocab = obs(1, "prompt", 0, 9);
        assert_eq!(
            validate_decode_observation(&bad_vocab, Some(10), Some(1))
                .unwrap_err()
                .kind,
            GenerationObservationErrorKind::LogitsLengthMismatch
        );
        let mut nonfinite = obs(1, "prompt", 0, 10);
        nonfinite.finite_logits_ok = false;
        nonfinite.finite_logits_check = "logits contain NaN at index 0".to_string();
        assert_eq!(
            validate_decode_observation(&nonfinite, Some(10), Some(1))
                .unwrap_err()
                .kind,
            GenerationObservationErrorKind::NonFiniteLogits
        );
        let bad_sequence = vec![obs(1, "prompt", 0, 10), obs(2, "continuation", 2, 10)];
        assert_eq!(
            validate_observation_progression(&bad_sequence, 1, Some(10))
                .unwrap_err()
                .kind,
            GenerationObservationErrorKind::NonContiguousPosition
        );
        let good_sequence = vec![obs(1, "prompt", 0, 10), obs(2, "continuation", 1, 10)];
        assert!(validate_observation_progression(&good_sequence, 1, Some(10)).is_ok());
    }

    #[test]
    fn emission_summary_distinguishes_empty_and_finish_pieces() {
        let token_empty = GenerationEmissionEvent {
            sequence: 1,
            source: GenerationEmissionSource::Token,
            token_index: Some(0),
            token_id: Some(5),
            elapsed_ns: 10,
            piece: String::new(),
            piece_bytes: 0,
            piece_chars: 0,
            empty_piece: true,
            sink_called: false,
            sink_accepted: true,
            cumulative_text_bytes: 0,
            cumulative_text_chars: 0,
        };
        let token_text = GenerationEmissionEvent {
            sequence: 2,
            source: GenerationEmissionSource::Token,
            token_index: Some(1),
            token_id: Some(6),
            elapsed_ns: 20,
            piece: "ab".to_string(),
            piece_bytes: 2,
            piece_chars: 2,
            empty_piece: false,
            sink_called: true,
            sink_accepted: true,
            cumulative_text_bytes: 2,
            cumulative_text_chars: 2,
        };
        let finish_text = GenerationEmissionEvent {
            sequence: 3,
            source: GenerationEmissionSource::Finish,
            token_index: None,
            token_id: None,
            elapsed_ns: 30,
            piece: "\u{FFFD}".to_string(),
            piece_bytes: 3,
            piece_chars: 1,
            empty_piece: false,
            sink_called: true,
            sink_accepted: true,
            cumulative_text_bytes: 5,
            cumulative_text_chars: 3,
        };
        let summary = summarize_generation_emissions(
            &[token_empty, token_text, finish_text],
            "ab\u{FFFD}",
            2,
        );
        assert_eq!(summary.sampled_tokens, 2);
        assert_eq!(summary.emission_events, 3);
        assert_eq!(summary.empty_pieces, 1);
        assert_eq!(summary.nonempty_pieces, 2);
        assert_eq!(summary.sink_called_pieces, 2);
        assert_eq!(summary.sink_accepted_pieces, 3);
        assert!(summary.finish_event_present);
        assert!(summary.finish_piece_nonempty);
        assert_eq!(summary.sink_accepted_text, "ab\u{FFFD}");
    }

    #[test]
    fn peak_metrics_merge_accumulates_maxima_and_growth() {
        let baseline = GenerationResourceSnapshot {
            process_rss_anon_bytes: Some(100),
            host_mem_available_bytes: Some(1_000),
            ..Default::default()
        };
        let mut session = GenerationPeakMetrics::from_execution(
            &baseline,
            Some(10),
            &[GenerationResourceObservation {
                stage: "a".to_string(),
                resource: baseline.clone(),
                mapping_residency: None,
                native_memory: None,
                observation_kind: crate::bounded_generation::ResourceObservationKind::FullSample,
                guard_evaluated: false,
                mapping_reused: false,
                mapping_sample_age_ns: None,
            }],
            &[],
        );
        let other_baseline = GenerationResourceSnapshot {
            process_rss_anon_bytes: Some(120),
            host_mem_available_bytes: Some(900),
            ..Default::default()
        };
        let other = GenerationPeakMetrics::from_execution(
            &other_baseline,
            Some(20),
            &[GenerationResourceObservation {
                stage: "b".to_string(),
                resource: GenerationResourceSnapshot {
                    process_vm_rss_bytes: Some(5_000),
                    process_rss_anon_bytes: Some(140),
                    host_mem_available_bytes: Some(800),
                    ..Default::default()
                },
                mapping_residency: Some(MappingResidency {
                    mapping_count: 1,
                    mapped_bytes: 100,
                    rss_bytes: 90,
                    pss_bytes: 80,
                    ..Default::default()
                }),
                native_memory: None,
                observation_kind: crate::bounded_generation::ResourceObservationKind::FullSample,
                guard_evaluated: false,
                mapping_reused: false,
                mapping_sample_age_ns: None,
            }],
            &[],
        );
        session.merge(&other);
        assert_eq!(session.peak_process_rss_bytes, Some(5_000));
        assert_eq!(session.peak_anonymous_footprint_bytes, Some(140));
        assert_eq!(session.min_host_available_bytes, Some(800));
        assert_eq!(session.peak_mapping_resident_bytes, Some(90));
        assert_eq!(session.baseline_anonymous_footprint_bytes, Some(100));
        assert_eq!(session.anonymous_growth_bytes, Some(40));
    }

    #[test]
    fn analyze_logits_matches_legacy_passes_and_preserves_checksum() {
        let values = vec![-1.5f32, 3.25, 3.25, 0.0, -4.0];
        let old_checksum = logits_checksum(&values);
        let (old_finite, old_check) = finite_logits_summary(&values);
        let analysis = analyze_logits(&values);
        assert_eq!(analysis.finite_ok, old_finite);
        assert_eq!(analysis.finite_check, old_check);
        assert_eq!(analysis.checksum_fnv1a64, old_checksum);
        assert_eq!(analysis.argmax_token, Some(1));
        assert_eq!(analysis.logits_min, Some(-4.0));
        assert_eq!(analysis.logits_max, Some(3.25));

        let nonfinite = vec![1.0f32, f32::NAN, 2.0];
        let legacy = finite_logits_summary(&nonfinite);
        let bad = analyze_logits(&nonfinite);
        assert!(!bad.finite_ok);
        assert_eq!(bad.finite_check, legacy.1);
        assert_eq!(bad.checksum_fnv1a64, logits_checksum(&nonfinite));
        assert_eq!(bad.argmax_token, None);
        assert_eq!(bad.logits_min, None);
        assert_eq!(bad.logits_max, None);

        // Empty, signed zero, NaN payloads, infinities, ties and a larger
        // deterministic vector all preserve the legacy checksum/argmax/min/max.
        for values in [
            vec![],
            vec![0.0f32, -0.0, 1.0, -1.0, 3.5, 3.5],
            vec![f32::NEG_INFINITY, 0.0, f32::INFINITY],
            vec![f32::from_bits(0x7fc0_0001), 1.0, -2.0],
            (0..1024)
                .map(|index| ((index as f32) * 0.125 - 64.0).sin())
                .collect(),
        ] {
            let legacy = logits_checksum(&values);
            let analysis = analyze_logits(&values);
            assert_eq!(analysis.checksum_fnv1a64, legacy);
            let finite_expected = values.iter().all(|value| value.is_finite());
            assert_eq!(analysis.finite_ok, finite_expected);
            if finite_expected {
                let expected_argmax = values
                    .iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |best, (index, value)| {
                        if *value > best.1 {
                            (index, *value)
                        } else {
                            best
                        }
                    })
                    .0;
                assert_eq!(
                    analysis.argmax_token,
                    (!values.is_empty()).then_some(expected_argmax as u32)
                );
                if !values.is_empty() {
                    assert_eq!(analysis.logits_min, values.iter().cloned().reduce(f32::min));
                    assert_eq!(analysis.logits_max, values.iter().cloned().reduce(f32::max));
                }
            } else {
                assert_eq!(analysis.argmax_token, None);
                assert_eq!(analysis.logits_min, None);
                assert_eq!(analysis.logits_max, None);
            }
        }
    }

    #[test]
    fn inter_token_latency_excludes_ttft_and_finish_events() {
        let emissions = vec![
            GenerationEmissionEvent {
                sequence: 1,
                source: GenerationEmissionSource::Token,
                token_index: Some(0),
                token_id: Some(1),
                elapsed_ns: 500,
                piece: "a".to_string(),
                piece_bytes: 1,
                piece_chars: 1,
                empty_piece: false,
                sink_called: true,
                sink_accepted: true,
                cumulative_text_bytes: 1,
                cumulative_text_chars: 1,
            },
            GenerationEmissionEvent {
                sequence: 2,
                source: GenerationEmissionSource::Token,
                token_index: Some(1),
                token_id: Some(2),
                elapsed_ns: 800,
                piece: "b".to_string(),
                piece_bytes: 1,
                piece_chars: 1,
                empty_piece: false,
                sink_called: true,
                sink_accepted: true,
                cumulative_text_bytes: 2,
                cumulative_text_chars: 2,
            },
            GenerationEmissionEvent {
                sequence: 3,
                source: GenerationEmissionSource::Token,
                token_index: Some(2),
                token_id: Some(3),
                elapsed_ns: 1500,
                piece: String::new(),
                piece_bytes: 0,
                piece_chars: 0,
                empty_piece: true,
                sink_called: false,
                sink_accepted: true,
                cumulative_text_bytes: 2,
                cumulative_text_chars: 2,
            },
            GenerationEmissionEvent {
                sequence: 4,
                source: GenerationEmissionSource::Finish,
                token_index: None,
                token_id: None,
                elapsed_ns: 1600,
                piece: String::new(),
                piece_bytes: 0,
                piece_chars: 0,
                empty_piece: true,
                sink_called: false,
                sink_accepted: true,
                cumulative_text_bytes: 2,
                cumulative_text_chars: 2,
            },
        ];
        let summary = inter_token_latency_from_emissions(&emissions);
        assert_eq!(summary.samples, 2);
        assert_eq!(summary.total_ns, 1_000);
        assert_eq!(summary.min_ns, Some(300));
        assert_eq!(summary.max_ns, Some(700));
        assert_eq!(summary.mean_ns(), Some(500.0));
    }

    #[test]
    fn peak_metrics_preserve_anonymous_and_file_backed_separation() {
        let baseline = GenerationResourceSnapshot {
            process_rss_anon_bytes: Some(100),
            process_swap_bytes: Some(10),
            process_rss_file_bytes: Some(1_000),
            host_mem_available_bytes: Some(5_000),
            ..Default::default()
        };
        let observations = vec![
            GenerationResourceObservation {
                stage: "before".to_string(),
                resource: baseline.clone(),
                mapping_residency: Some(MappingResidency {
                    mapping_count: 1,
                    mapped_bytes: 1_000_000,
                    rss_bytes: 0,
                    pss_bytes: 0,
                    ..Default::default()
                }),
                native_memory: None,
                observation_kind: crate::bounded_generation::ResourceObservationKind::FullSample,
                guard_evaluated: false,
                mapping_reused: false,
                mapping_sample_age_ns: None,
            },
            GenerationResourceObservation {
                stage: "after".to_string(),
                resource: GenerationResourceSnapshot {
                    process_rss_anon_bytes: Some(120),
                    process_swap_bytes: Some(30),
                    process_rss_file_bytes: Some(9_000),
                    host_mem_available_bytes: Some(4_000),
                    ..Default::default()
                },
                mapping_residency: Some(MappingResidency {
                    mapping_count: 1,
                    mapped_bytes: 1_000_000,
                    rss_bytes: 8_000,
                    pss_bytes: 7_000,
                    ..Default::default()
                }),
                native_memory: None,
                observation_kind: crate::bounded_generation::ResourceObservationKind::FullSample,
                guard_evaluated: false,
                mapping_reused: false,
                mapping_sample_age_ns: None,
            },
        ];
        let metrics = GenerationPeakMetrics::from_execution(&baseline, Some(0), &observations, &[]);
        assert_eq!(metrics.peak_anonymous_rss_bytes, Some(120));
        assert_eq!(metrics.peak_anonymous_footprint_bytes, Some(150));
        assert_eq!(metrics.anonymous_growth_bytes, Some(40));
        assert_eq!(metrics.peak_file_backed_rss_bytes, Some(9_000));
        assert_eq!(metrics.peak_mapping_resident_bytes, Some(8_000));
        assert_eq!(metrics.min_host_available_bytes, Some(4_000));
    }
    #[test]
    fn logits_single_pass_microbenchmark() {
        let vocab = 262_144usize;
        let mut values = Vec::with_capacity(vocab);
        let mut state = 0x1234_5678_9abc_def0u64;
        for index in 0..vocab {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let unit = ((state >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0;
            values.push(unit + (index as f32) * 1e-6);
        }
        let legacy_once = || {
            let (finite_ok, finite_check) = finite_logits_summary(&values);
            let (argmax_token, min, max) = if finite_ok && !values.is_empty() {
                let mut min = values[0];
                let mut max = values[0];
                for value in values.iter().skip(1) {
                    if *value < min {
                        min = *value;
                    }
                    if *value > max {
                        max = *value;
                    }
                }
                let mut best = 0usize;
                for (index, value) in values.iter().enumerate() {
                    if *value > values[best] {
                        best = index;
                    }
                }
                (
                    Some(u32::try_from(best).unwrap_or(u32::MAX)),
                    Some(min),
                    Some(max),
                )
            } else {
                (None, None, None)
            };
            (
                finite_ok,
                finite_check,
                argmax_token,
                min,
                max,
                logits_checksum(&values),
            )
        };
        let legacy = legacy_once();
        let single = analyze_logits(&values);
        assert_eq!(legacy.0, single.finite_ok);
        assert_eq!(legacy.1, single.finite_check);
        assert_eq!(legacy.2, single.argmax_token);
        assert_eq!(legacy.3, single.logits_min);
        assert_eq!(legacy.4, single.logits_max);
        assert_eq!(legacy.5, single.checksum_fnv1a64);
        for _ in 0..3 {
            let _ = legacy_once();
            let _ = analyze_logits(&values);
        }
        let iterations = 25usize;
        let duration_ns =
            |duration: Duration| u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX);
        let mut legacy_samples = Vec::with_capacity(iterations);
        let mut single_samples = Vec::with_capacity(iterations);
        for _ in 0..iterations {
            let started = Instant::now();
            let _ = legacy_once();
            legacy_samples.push(duration_ns(started.elapsed()));
            let started = Instant::now();
            let _ = analyze_logits(&values);
            single_samples.push(duration_ns(started.elapsed()));
        }
        legacy_samples.sort_unstable();
        single_samples.sort_unstable();
        let legacy_median = legacy_samples[iterations / 2];
        let single_median = single_samples[iterations / 2];
        if std::env::var_os("FORGE_LOGITS_BENCH_PRINT").is_some() {
            println!(
                "LOGITS_BENCH vocab={vocab} legacy_median_ns={legacy_median} single_pass_median_ns={single_median} speedup={:.3} checksum={}",
                legacy_median as f64 / single_median.max(1) as f64,
                single.checksum_fnv1a64
            );
        }
        assert!(single_median > 0);
    }
}
