//! Generic inference performance observations and execution-configuration facts.
//!
//! These types are provider- and model-neutral. They separate native decode
//! time from RAMforge orchestration/observation overhead, retain inter-token
//! and request latency distributions, and record requested versus effective
//! execution configuration so performance experiments and sessions can be
//! compared under equivalent conditions.

use serde::{Deserialize, Serialize};

pub const PERFORMANCE_SCHEMA_VERSION: u32 = 1;

/// Per-request observation profile.
///
/// `Full` preserves the complete N3.1/N3.2 per-decode memory, mapping and
/// native-memory observation surface. `Performance` keeps all logits
/// correctness observations (length, finiteness check, min/max/argmax and
/// checksum) and resource guards (a guard checkpoint always runs before the
/// first prompt decode and after every prompt/continuation decode), while
/// omitting the redundant per-decode process/mapping/native memory snapshots
/// and structurally duplicate adjacent prompt checkpoints that have no native
/// work between them. It never weakens cancellation, timeout or
/// resource-limit enforcement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationProfile {
    #[default]
    Full,
    Performance,
}

/// Measured time attributed to individual stages of one bounded generation.
///
/// All values are monotonic elapsed nanoseconds. `total_request_ns` is the
/// wrapper boundary around the complete request (including validation and
/// pre-decode setup); the remaining fields are stage accumulations inside the
/// bounded path and are not assumed to sum exactly to the total.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerationTimingBreakdown {
    #[serde(default)]
    pub prompt_tokenization_ns: u64,
    #[serde(default)]
    pub prompt_decode_ns: u64,
    #[serde(default)]
    pub prompt_provider_decode_call_ns: u64,
    #[serde(default)]
    pub prompt_provider_synchronize_ns: u64,
    #[serde(default)]
    pub continuation_decode_ns: u64,
    #[serde(default)]
    pub continuation_provider_decode_call_ns: u64,
    #[serde(default)]
    pub continuation_provider_synchronize_ns: u64,
    #[serde(default)]
    pub sampling_ns: u64,
    #[serde(default)]
    pub tokenizer_decode_ns: u64,
    #[serde(default)]
    pub sink_ns: u64,
    /// Time spent inside bounded checkpoints (resource snapshot, mapping
    /// residency observation, cancellation/timeout/resource guard checks).
    #[serde(default)]
    pub checkpoint_observation_ns: u64,
    /// Time spent building and validating per-decode observations (logits
    /// correctness analysis plus, under `Full`, memory/mapping sampling).
    #[serde(default)]
    pub decode_observation_ns: u64,
    /// Subset of `decode_observation_ns` spent on optional process/mapping/
    /// native-memory sampling rather than logits correctness analysis.
    #[serde(default)]
    pub decode_resource_observation_ns: u64,
    /// Time spent sampling per-token process I/O and fault counters.
    #[serde(default)]
    pub token_io_observation_ns: u64,
    #[serde(default)]
    pub total_request_ns: u64,
    /// Pre-decode request setup/validation/preflight time measured inside the
    /// bounded wrapper (includes the single live provider-safety preflight and
    /// baseline resource capture; subset of `total_request_ns`).
    #[serde(default)]
    pub preflight_ns: u64,
    /// Time spent in RAMforge hybrid-pipeline request begin/finish bookkeeping
    /// and bounded event accounting (subset of `total_request_ns`).
    #[serde(default)]
    pub hybrid_pipeline_ns: u64,
}

impl GenerationTimingBreakdown {
    /// Total observation/guard bookkeeping time (not native decode time).
    pub fn observation_overhead_ns(&self) -> u64 {
        self.checkpoint_observation_ns
            .saturating_add(self.decode_observation_ns)
            .saturating_add(self.token_io_observation_ns)
    }

    pub fn observation_overhead_share(&self) -> Option<f64> {
        (self.total_request_ns > 0).then(|| {
            (self.observation_overhead_ns() as f64 / self.total_request_ns as f64).clamp(0.0, 1.0)
        })
    }

    pub fn decode_resource_observation_share(&self) -> Option<f64> {
        (self.total_request_ns > 0).then(|| {
            (self.decode_resource_observation_ns as f64 / self.total_request_ns as f64)
                .clamp(0.0, 1.0)
        })
    }

    /// Inclusive provider decode call time as measured around
    /// `session.decode_tokens` (native compute + provider logits
    /// materialization/copy; provider internals cannot be split without a
    /// provider timing contract).
    pub fn provider_decode_call_ns(&self) -> u64 {
        self.prompt_provider_decode_call_ns
            .saturating_add(self.continuation_provider_decode_call_ns)
    }

    /// Inclusive provider synchronize-call time measured around the explicit
    /// `session.synchronize()` boundary.
    pub fn provider_synchronize_ns(&self) -> u64 {
        self.prompt_provider_synchronize_ns
            .saturating_add(self.continuation_provider_synchronize_ns)
    }

    pub fn total_native_decode_ns(&self) -> u64 {
        self.prompt_decode_ns
            .saturating_add(self.continuation_decode_ns)
    }

    /// RAMforge-side stages measured separately from provider calls.
    pub fn ramforge_observed_stage_ns(&self) -> u64 {
        self.preflight_ns
            .saturating_add(self.prompt_tokenization_ns)
            .saturating_add(self.sampling_ns)
            .saturating_add(self.tokenizer_decode_ns)
            .saturating_add(self.sink_ns)
            .saturating_add(self.observation_overhead_ns())
            .saturating_add(self.hybrid_pipeline_ns)
    }

    /// Residual inside the request wrapper after provider decode/sync calls
    /// and explicitly instrumented RAMforge stages (loop/emission/accounting
    /// and uninstrumented wrapper work). Never overlaps provider call fields.
    pub fn unattributed_request_ns(&self) -> u64 {
        self.total_request_ns.saturating_sub(
            self.provider_decode_call_ns()
                .saturating_add(self.provider_synchronize_ns())
                .saturating_add(self.ramforge_observed_stage_ns()),
        )
    }

    /// Add timing samples from another request/summary.
    pub fn merge(&mut self, other: &Self) {
        self.prompt_tokenization_ns = self
            .prompt_tokenization_ns
            .saturating_add(other.prompt_tokenization_ns);
        self.prompt_decode_ns = self.prompt_decode_ns.saturating_add(other.prompt_decode_ns);
        self.prompt_provider_decode_call_ns = self
            .prompt_provider_decode_call_ns
            .saturating_add(other.prompt_provider_decode_call_ns);
        self.prompt_provider_synchronize_ns = self
            .prompt_provider_synchronize_ns
            .saturating_add(other.prompt_provider_synchronize_ns);
        self.continuation_decode_ns = self
            .continuation_decode_ns
            .saturating_add(other.continuation_decode_ns);
        self.continuation_provider_decode_call_ns = self
            .continuation_provider_decode_call_ns
            .saturating_add(other.continuation_provider_decode_call_ns);
        self.continuation_provider_synchronize_ns = self
            .continuation_provider_synchronize_ns
            .saturating_add(other.continuation_provider_synchronize_ns);
        self.sampling_ns = self.sampling_ns.saturating_add(other.sampling_ns);
        self.tokenizer_decode_ns = self
            .tokenizer_decode_ns
            .saturating_add(other.tokenizer_decode_ns);
        self.sink_ns = self.sink_ns.saturating_add(other.sink_ns);
        self.checkpoint_observation_ns = self
            .checkpoint_observation_ns
            .saturating_add(other.checkpoint_observation_ns);
        self.decode_observation_ns = self
            .decode_observation_ns
            .saturating_add(other.decode_observation_ns);
        self.decode_resource_observation_ns = self
            .decode_resource_observation_ns
            .saturating_add(other.decode_resource_observation_ns);
        self.token_io_observation_ns = self
            .token_io_observation_ns
            .saturating_add(other.token_io_observation_ns);
        self.total_request_ns = self.total_request_ns.saturating_add(other.total_request_ns);
        self.preflight_ns = self.preflight_ns.saturating_add(other.preflight_ns);
        self.hybrid_pipeline_ns = self
            .hybrid_pipeline_ns
            .saturating_add(other.hybrid_pipeline_ns);
    }
}

/// Deterministic nearest-rank latency distribution over bounded/complete
/// request samples. Missing samples remain `None` rather than zero.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LatencyDistributionSummary {
    pub samples: u64,
    pub min_ns: Option<u64>,
    pub p50_ns: Option<u64>,
    pub p90_ns: Option<u64>,
    pub p95_ns: Option<u64>,
    pub p99_ns: Option<u64>,
    pub max_ns: Option<u64>,
    pub mean_ns: Option<f64>,
}

impl LatencyDistributionSummary {
    pub fn from_samples(mut samples: Vec<u64>) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        samples.sort_unstable();
        let len = samples.len();
        let total: u128 = samples.iter().map(|sample| u128::from(*sample)).sum();
        let rank = |percentile: usize| -> u64 {
            let index = (len.saturating_mul(percentile))
                .div_ceil(100)
                .saturating_sub(1);
            samples[index.min(len - 1)]
        };
        Self {
            samples: len as u64,
            min_ns: samples.first().copied(),
            p50_ns: Some(rank(50)),
            p90_ns: Some(rank(90)),
            p95_ns: Some(rank(95)),
            p99_ns: Some(rank(99)),
            max_ns: samples.last().copied(),
            mean_ns: Some(total as f64 / len as f64),
        }
    }
}

/// Running distribution summary for a duration in nanoseconds.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatencySummary {
    pub samples: u64,
    pub total_ns: u64,
    pub min_ns: Option<u64>,
    pub max_ns: Option<u64>,
    pub last_ns: Option<u64>,
}

impl LatencySummary {
    pub fn observe(&mut self, sample_ns: u64) {
        self.samples = self.samples.saturating_add(1);
        self.total_ns = self.total_ns.saturating_add(sample_ns);
        self.min_ns = Some(self.min_ns.map_or(sample_ns, |min| min.min(sample_ns)));
        self.max_ns = Some(self.max_ns.map_or(sample_ns, |max| max.max(sample_ns)));
        self.last_ns = Some(sample_ns);
    }

    pub fn mean_ns(&self) -> Option<f64> {
        (self.samples > 0).then(|| self.total_ns as f64 / self.samples as f64)
    }

    pub fn merge(&mut self, other: &Self) {
        if other.samples == 0 {
            return;
        }
        self.samples = self.samples.saturating_add(other.samples);
        self.total_ns = self.total_ns.saturating_add(other.total_ns);
        self.min_ns = Some(match (self.min_ns, other.min_ns) {
            (Some(left), Some(right)) => left.min(right),
            (Some(left), None) => left,
            (None, Some(right)) => right,
            (None, None) => 0,
        });
        self.max_ns = Some(match (self.max_ns, other.max_ns) {
            (Some(left), Some(right)) => left.max(right),
            (Some(left), None) => left,
            (None, Some(right)) => right,
            (None, None) => 0,
        });
        if other.last_ns.is_some() {
            self.last_ns = other.last_ns;
        }
    }
}

/// Provider execution timing boundary observation. When a provider does not
/// expose per-phase native timings, only RAMforge wrapper boundaries are
/// populated and `provider_timing_available` remains false; native compute and
/// logits-copy durations are never inferred from unrelated intervals.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderTimingObservation {
    pub schema_version: u32,
    pub provider_timing_available: bool,
    pub provider_native_compute_ns: Option<u64>,
    pub provider_logits_copy_ns: Option<u64>,
    /// Inclusive wrapper around provider `decode_tokens` calls (native compute
    /// plus provider result/logits materialization); synchronize is separate.
    pub provider_decode_call_wrapper_ns: u64,
    pub provider_synchronize_call_wrapper_ns: u64,
    pub provider_timing_source: String,
    pub unavailable_reason: Option<String>,
}

impl Default for ProviderTimingObservation {
    fn default() -> Self {
        Self {
            schema_version: PERFORMANCE_SCHEMA_VERSION,
            provider_timing_available: false,
            provider_native_compute_ns: None,
            provider_logits_copy_ns: None,
            provider_decode_call_wrapper_ns: 0,
            provider_synchronize_call_wrapper_ns: 0,
            provider_timing_source: "ramforge_wrapper_boundaries_only".to_string(),
            unavailable_reason: Some(
                "pinned forgeCORE exposes decode and logits copy through one synchronous call without a per-phase timing API; native compute and logits-copy durations are unavailable".to_string(),
            ),
        }
    }
}

impl ProviderTimingObservation {
    pub fn from_timing(timing: &GenerationTimingBreakdown) -> Self {
        Self {
            provider_decode_call_wrapper_ns: timing.provider_decode_call_ns(),
            provider_synchronize_call_wrapper_ns: timing.provider_synchronize_ns(),
            ..Self::default()
        }
    }
}

/// Correctness-preserving performance summary attached to a bounded report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationPerformanceSummary {
    pub schema_version: u32,
    pub observation_profile: ObservationProfile,
    pub timing: GenerationTimingBreakdown,
    pub inter_token_latency: LatencySummary,
    pub prompt_tokens_per_second: f64,
    pub generation_tokens_per_second: f64,
    pub decode_tokens_per_second: Option<f64>,
    pub observation_overhead_share: Option<f64>,
    pub decode_resource_observation_share: Option<f64>,
    #[serde(default)]
    pub provider_timing: ProviderTimingObservation,
}

impl Default for GenerationPerformanceSummary {
    fn default() -> Self {
        Self {
            schema_version: PERFORMANCE_SCHEMA_VERSION,
            observation_profile: ObservationProfile::Full,
            timing: GenerationTimingBreakdown::default(),
            inter_token_latency: LatencySummary::default(),
            prompt_tokens_per_second: 0.0,
            generation_tokens_per_second: 0.0,
            decode_tokens_per_second: None,
            observation_overhead_share: None,
            decode_resource_observation_share: None,
            provider_timing: ProviderTimingObservation::default(),
        }
    }
}

/// Session-wide performance aggregate computed from request records.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionPerformanceSummary {
    pub schema_version: u32,
    pub requests: u64,
    pub accepted_requests: u64,
    pub completed_requests: u64,
    pub prompt_tokens: u64,
    pub generated_tokens: u64,
    pub prompt_processing: LatencySummary,
    pub time_to_first_token: LatencySummary,
    pub decode_phase: LatencySummary,
    pub total_generation: LatencySummary,
    pub inter_token_latency: LatencySummary,
    pub timing_totals: GenerationTimingBreakdown,
    pub storage_read_bytes: u64,
    pub major_faults: u64,
    pub minor_faults: u64,
    pub full_observation_requests: u64,
    pub performance_observation_requests: u64,
    pub generation_tokens_per_second: Option<f64>,
    #[serde(default)]
    pub provider_timing: ProviderTimingObservation,
    #[serde(default)]
    pub request_total_latency: LatencyDistributionSummary,
    #[serde(default)]
    pub time_to_first_token_latency: LatencyDistributionSummary,
    #[serde(default)]
    pub decode_latency: LatencyDistributionSummary,
    #[serde(default)]
    pub generation_latency: LatencyDistributionSummary,
}

impl Default for SessionPerformanceSummary {
    fn default() -> Self {
        Self {
            schema_version: PERFORMANCE_SCHEMA_VERSION,
            requests: 0,
            accepted_requests: 0,
            completed_requests: 0,
            prompt_tokens: 0,
            generated_tokens: 0,
            prompt_processing: LatencySummary::default(),
            time_to_first_token: LatencySummary::default(),
            decode_phase: LatencySummary::default(),
            total_generation: LatencySummary::default(),
            inter_token_latency: LatencySummary::default(),
            timing_totals: GenerationTimingBreakdown::default(),
            storage_read_bytes: 0,
            major_faults: 0,
            minor_faults: 0,
            full_observation_requests: 0,
            performance_observation_requests: 0,
            generation_tokens_per_second: None,
            provider_timing: ProviderTimingObservation::default(),
            request_total_latency: LatencyDistributionSummary::default(),
            time_to_first_token_latency: LatencyDistributionSummary::default(),
            decode_latency: LatencyDistributionSummary::default(),
            generation_latency: LatencyDistributionSummary::default(),
        }
    }
}

impl SessionPerformanceSummary {
    pub fn finalize_rates(&mut self) {
        let total_ns = self.timing_totals.total_request_ns;
        if total_ns > 0 && self.generated_tokens > 0 {
            self.generation_tokens_per_second =
                Some(self.generated_tokens as f64 / (total_ns as f64 / 1e9));
        }
        self.provider_timing = ProviderTimingObservation::from_timing(&self.timing_totals);
    }
}

/// Requested versus provider-read-back execution configuration for one service
/// and context. Fields mirror the validated runtime plan and native status
/// readback; values are observation only and never mutate scheduling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionConfigurationSummary {
    pub schema_version: u32,
    pub model_path: String,
    pub model_fingerprint: Option<String>,
    pub architecture: Option<String>,
    pub execution_mode: String,
    pub backend: String,
    pub device_id: String,
    pub context_tokens_requested: u32,
    pub context_tokens_effective: Option<u32>,
    pub batch_tokens_requested: u32,
    pub batch_tokens_effective: Option<u32>,
    pub ubatch_tokens_requested: u32,
    pub ubatch_tokens_effective: Option<u32>,
    pub sequence_max_requested: u32,
    pub sequence_max_effective: Option<u32>,
    pub threads_requested: u32,
    pub threads_effective: Option<u32>,
    pub threads_batch_requested: u32,
    pub threads_batch_effective: Option<u32>,
    pub kv_type_k: String,
    pub kv_type_v: String,
    pub flash_attn: String,
    pub kv_types_native_readback: Option<bool>,
    pub load_mode: String,
    pub weight_repacking: bool,
    pub prefix_reuse_enabled: bool,
    pub bounded_cpu_policy_attached: bool,
    pub gpu_execution_policy_attached: bool,
    pub effective_threads_match_requested: Option<bool>,
    pub effective_threads_batch_match_requested: Option<bool>,
    pub effective_configuration_verified: bool,
    #[serde(default)]
    pub requested_gpu_layers: Option<u32>,
    #[serde(default)]
    pub effective_gpu_layers: Option<u32>,
    #[serde(default)]
    pub gpu_transformer_layers: Option<u32>,
    #[serde(default)]
    pub cpu_transformer_layers: Option<u32>,
    #[serde(default)]
    pub output_device_type: Option<String>,
    #[serde(default)]
    pub expert_residency_strategy: Option<String>,
    #[serde(default)]
    pub moe_cache_configured_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_admission_outcome: Option<String>,
    #[serde(default)]
    pub gpu_within_admission: Option<bool>,
    #[serde(default)]
    pub native_moe_cache_configured_bytes: Option<u64>,
    #[serde(default)]
    pub host_resident_routed_expert_bytes: Option<u64>,
    /// Explicit vs automatic layer-count selection policy (configuration only).
    #[serde(default)]
    pub requested_layer_selection_mode: Option<String>,
    #[serde(default)]
    pub gpu_policy_safety_headroom_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_policy_expert_device_budget_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_policy_expert_host_cache_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_policy_expert_host_staging_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_policy_host_runtime_allowance_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_policy_context_compute_allowance_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_policy_max_pending_expert_transfers: Option<u32>,
    #[serde(default)]
    pub gpu_policy_moe_cache_cpu_share: Option<f32>,
    #[serde(default)]
    pub gpu_admitted_model_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_admitted_model_bytes_before_host_residency: Option<u64>,
    #[serde(default)]
    pub gpu_admitted_context_state_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_admitted_device_context_state_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_admitted_host_context_state_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_admitted_compute_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_admitted_total_device_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_admitted_moe_cache_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_admitted_moe_cache_required_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_admitted_max_prefill_ubatch_tokens: Option<u32>,
    #[serde(default)]
    pub gpu_admitted_context_state_placement: Option<String>,
    #[serde(default)]
    pub gpu_admitted_device_free_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_admitted_device_remaining_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_admitted_host_required_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_admitted_host_available_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_admitted_host_remaining_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_admitted_safety_headroom_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_admitted_expert_device_budget_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_admitted_expert_host_cache_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_admitted_expert_host_staging_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_admitted_host_runtime_allowance_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_admitted_host_cache_workspace_bytes: Option<u64>,
    #[serde(default)]
    pub observed_gpu_model_bytes: Option<u64>,
    #[serde(default)]
    pub observed_gpu_context_bytes: Option<u64>,
    #[serde(default)]
    pub observed_gpu_compute_bytes: Option<u64>,
    #[serde(default)]
    pub observed_gpu_total_bytes: Option<u64>,
    #[serde(default)]
    pub observed_gpu_host_context_bytes: Option<u64>,
    #[serde(default)]
    pub observed_gpu_host_compute_bytes: Option<u64>,
    #[serde(default)]
    pub host_resident_routed_layer_count: Option<u32>,
    #[serde(default)]
    pub host_resident_routed_layers: Vec<u32>,
    #[serde(default)]
    pub host_resident_experts_verified: Option<bool>,
    #[serde(default)]
    pub dynamic_expert_stats_present: Option<bool>,
    #[serde(default)]
    pub layer_devices: Vec<String>,
    #[serde(default)]
    pub gpu_placement_verified: Option<bool>,
    #[serde(default)]
    pub gpu_strategy_native_verified: Option<bool>,
    #[serde(default)]
    pub gpu_residency_verified: Option<bool>,
    #[serde(default)]
    pub verification_issues: Vec<String>,
    pub notes: Vec<String>,
}

/// Build a bounded generation performance summary from measured values.
pub fn summarize_generation_performance(
    observation_profile: ObservationProfile,
    timing: GenerationTimingBreakdown,
    inter_token_latency: LatencySummary,
    prompt_tokens_per_second: f64,
    generation_tokens_per_second: f64,
    decode_tokens_per_second: Option<f64>,
) -> GenerationPerformanceSummary {
    let provider_timing = ProviderTimingObservation::from_timing(&timing);
    GenerationPerformanceSummary {
        schema_version: PERFORMANCE_SCHEMA_VERSION,
        observation_profile,
        observation_overhead_share: timing.observation_overhead_share(),
        decode_resource_observation_share: timing.decode_resource_observation_share(),
        timing,
        inter_token_latency,
        prompt_tokens_per_second,
        generation_tokens_per_second,
        decode_tokens_per_second,
        provider_timing,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latency_summary_tracks_mean_extremes_and_merge() {
        let mut summary = LatencySummary::default();
        assert_eq!(summary.mean_ns(), None);
        summary.observe(10);
        summary.observe(30);
        summary.observe(20);
        assert_eq!(summary.samples, 3);
        assert_eq!(summary.total_ns, 60);
        assert_eq!(summary.min_ns, Some(10));
        assert_eq!(summary.max_ns, Some(30));
        assert_eq!(summary.last_ns, Some(20));
        assert_eq!(summary.mean_ns(), Some(20.0));
        let mut other = LatencySummary::default();
        other.observe(5);
        other.observe(40);
        summary.merge(&other);
        assert_eq!(summary.samples, 5);
        assert_eq!(summary.total_ns, 105);
        assert_eq!(summary.min_ns, Some(5));
        assert_eq!(summary.max_ns, Some(40));
        assert_eq!(summary.last_ns, Some(40));
    }

    #[test]
    fn latency_distribution_uses_nearest_rank_and_preserves_absence() {
        let empty = LatencyDistributionSummary::from_samples(Vec::new());
        assert_eq!(empty.samples, 0);
        assert_eq!(empty.p50_ns, None);
        assert_eq!(empty.mean_ns, None);
        let summary =
            LatencyDistributionSummary::from_samples(vec![100, 10, 40, 30, 20, 90, 80, 70, 60, 50]);
        assert_eq!(summary.samples, 10);
        assert_eq!(summary.min_ns, Some(10));
        assert_eq!(summary.p50_ns, Some(50));
        assert_eq!(summary.p90_ns, Some(90));
        assert_eq!(summary.p95_ns, Some(100));
        assert_eq!(summary.p99_ns, Some(100));
        assert_eq!(summary.max_ns, Some(100));
        assert_eq!(summary.mean_ns, Some(55.0));
    }

    #[test]
    fn timing_breakdown_reports_observation_share_and_merges() {
        let mut timing = GenerationTimingBreakdown {
            prompt_tokenization_ns: 100,
            prompt_decode_ns: 10_000,
            prompt_provider_decode_call_ns: 8_000,
            prompt_provider_synchronize_ns: 2_000,
            continuation_decode_ns: 20_000,
            continuation_provider_decode_call_ns: 19_000,
            continuation_provider_synchronize_ns: 1_000,
            sampling_ns: 200,
            tokenizer_decode_ns: 300,
            sink_ns: 400,
            checkpoint_observation_ns: 1_000,
            decode_observation_ns: 2_000,
            decode_resource_observation_ns: 1_500,
            token_io_observation_ns: 500,
            total_request_ns: 35_000,
            preflight_ns: 0,
            hybrid_pipeline_ns: 0,
        };
        assert_eq!(timing.observation_overhead_ns(), 3_500);
        assert_eq!(timing.total_native_decode_ns(), 30_000);
        assert_eq!(timing.provider_decode_call_ns(), 27_000);
        assert_eq!(timing.provider_synchronize_ns(), 3_000);
        assert_eq!(timing.ramforge_observed_stage_ns(), 4_500);
        assert_eq!(timing.unattributed_request_ns(), 500);
        assert_eq!(timing.observation_overhead_share(), Some(0.1));
        assert_eq!(
            timing.decode_resource_observation_share(),
            Some(1_500.0 / 35_000.0)
        );
        let mut merged = timing.clone();
        merged.merge(&timing);
        assert_eq!(merged.total_request_ns, 70_000);
        assert_eq!(merged.observation_overhead_ns(), 7_000);
        timing.sampling_ns = 0;
        assert!(timing.observation_overhead_share().is_some());
        let zero = GenerationTimingBreakdown::default();
        assert_eq!(zero.observation_overhead_share(), None);
    }

    #[test]
    fn observation_profile_and_summaries_round_trip_serde() {
        let summary = summarize_generation_performance(
            ObservationProfile::Performance,
            GenerationTimingBreakdown {
                total_request_ns: 1_000,
                decode_observation_ns: 100,
                ..GenerationTimingBreakdown::default()
            },
            LatencySummary::default(),
            10.0,
            20.0,
            Some(30.0),
        );
        assert_eq!(summary.schema_version, PERFORMANCE_SCHEMA_VERSION);
        assert_eq!(summary.observation_profile, ObservationProfile::Performance);
        assert_eq!(summary.observation_overhead_share, Some(0.1));
        assert!(!summary.provider_timing.provider_timing_available);
        assert_eq!(summary.provider_timing.provider_native_compute_ns, None);
        assert!(summary.provider_timing.unavailable_reason.is_some());
        let json = serde_json::to_string(&summary).expect("serialize");
        let back: GenerationPerformanceSummary = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, summary);
        let mut session = SessionPerformanceSummary {
            generated_tokens: 10,
            ..SessionPerformanceSummary::default()
        };
        session.timing_totals.total_request_ns = 2_000_000_000;
        session.finalize_rates();
        assert_eq!(session.generation_tokens_per_second, Some(5.0));
        let session_json = serde_json::to_string(&session).expect("serialize session");
        let session_back: SessionPerformanceSummary =
            serde_json::from_str(&session_json).expect("deserialize session");
        assert_eq!(session_back, session);
    }
}
