//! Generic execution-strategy policy report.
//!
//! This module describes and validates the strategies RAMforge actually
//! supports (bounded CPU, partial GPU with host-resident native MoE cache,
//! partial GPU with external-device expert residency). It keeps hardware
//! observations, provider capability facts, model requirements and RAMforge
//! policy distinct, records requested vs admitted vs native-effective strategy,
//! and never performs automatic fallback or performance-driven selection.
//! Admission decisions remain owned by the existing bounded-CPU/GPU admission
//! implementations; a syntactically valid strategy is not treated as admitted.

use serde::{Deserialize, Serialize};

use crate::bounded_cpu::validate_bounded_cpu_inference_plan;
use crate::forgecore::ProviderSafetyObservation;
use crate::gpu_execution::{
    validate_gpu_execution_plan, AdaptiveResidencyPolicy, GpuExecutionPolicy,
    GpuExpertResidencyStrategy,
};
use crate::hybrid_pipeline::HybridPipelineReport;
use crate::inference_service::{InferenceService, ServiceState};
use crate::performance::ExecutionConfigurationSummary;

pub const EXECUTION_POLICY_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionStrategyKind {
    CpuBounded,
    GpuPartialHostResidentMoeCache,
    GpuPartialExternalExpertResidency,
}

impl ExecutionStrategyKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::CpuBounded => "cpu_bounded",
            Self::GpuPartialHostResidentMoeCache => "gpu_partial_host_resident_moe_cache",
            Self::GpuPartialExternalExpertResidency => "gpu_partial_external_expert_residency",
        }
    }

    pub fn from_gpu_strategy(strategy: GpuExpertResidencyStrategy) -> Self {
        match strategy {
            GpuExpertResidencyStrategy::HostResidentMoeCache => {
                Self::GpuPartialHostResidentMoeCache
            }
            GpuExpertResidencyStrategy::DeviceModelExternalResidency => {
                Self::GpuPartialExternalExpertResidency
            }
        }
    }

    pub fn gpu_strategy(self) -> Option<GpuExpertResidencyStrategy> {
        match self {
            Self::CpuBounded => None,
            Self::GpuPartialHostResidentMoeCache => {
                Some(GpuExpertResidencyStrategy::HostResidentMoeCache)
            }
            Self::GpuPartialExternalExpertResidency => {
                Some(GpuExpertResidencyStrategy::DeviceModelExternalResidency)
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionStrategyState {
    Selected,
    SupportedNotSelected,
    Unavailable,
    Unsupported,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FallbackPolicy {
    /// Strategy changes are explicit caller decisions only. RAMforge never
    /// silently switches CPU/GPU/residency strategy after admission, load,
    /// context creation, execution or an error.
    #[default]
    ExplicitSelectionOnlyNoSilentSwitch,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StrategyMemoryEnvelope {
    pub host_required_bytes: Option<u64>,
    pub host_available_bytes: Option<u64>,
    pub host_remaining_bytes: Option<u64>,
    pub device_projected_bytes: Option<u64>,
    pub device_free_bytes: Option<u64>,
    pub device_remaining_bytes: Option<u64>,
    pub host_resident_routed_expert_bytes: Option<u64>,
    pub moe_cache_bytes: Option<u64>,
    pub expert_host_staging_bytes: Option<u64>,
    #[serde(default)]
    pub projected_model_bytes: Option<u64>,
    #[serde(default)]
    pub projected_model_bytes_before_host_residency: Option<u64>,
    #[serde(default)]
    pub projected_context_state_bytes: Option<u64>,
    #[serde(default)]
    pub projected_device_context_state_bytes: Option<u64>,
    #[serde(default)]
    pub projected_host_context_state_bytes: Option<u64>,
    #[serde(default)]
    pub projected_compute_bytes: Option<u64>,
    #[serde(default)]
    pub projected_moe_cache_bytes: Option<u64>,
    #[serde(default)]
    pub moe_cache_required_bytes: Option<u64>,
    #[serde(default)]
    pub moe_cache_cpu_share: Option<f32>,
    #[serde(default)]
    pub expert_device_budget_bytes: Option<u64>,
    #[serde(default)]
    pub safety_headroom_bytes: Option<u64>,
    #[serde(default)]
    pub host_expert_cache_bytes: Option<u64>,
    #[serde(default)]
    pub host_cache_workspace_bytes: Option<u64>,
    #[serde(default)]
    pub host_runtime_allowance_bytes: Option<u64>,
    #[serde(default)]
    pub max_prefill_ubatch_tokens: Option<u32>,
    #[serde(default)]
    pub context_state_placement: Option<String>,
    #[serde(default)]
    pub selection_mode: Option<String>,
    #[serde(default)]
    pub offloaded_transformer_layers: Vec<u32>,
    #[serde(default)]
    pub output_layer_on_gpu: Option<bool>,
    #[serde(default)]
    pub host_resident_routed_layer_count: Option<u32>,
    #[serde(default)]
    pub observed_gpu_total_bytes: Option<u64>,
    #[serde(default)]
    pub observed_gpu_host_context_bytes: Option<u64>,
    #[serde(default)]
    pub observed_gpu_host_compute_bytes: Option<u64>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrategyAdmissionSummary {
    pub evaluated: bool,
    pub admitted: Option<bool>,
    pub outcome: String,
    pub rejection_code: Option<String>,
    pub rejection_detail: Option<String>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionStrategyDescriptor {
    pub kind: ExecutionStrategyKind,
    pub label: String,
    pub state: ExecutionStrategyState,
    pub supported: bool,
    pub selected: bool,
    pub policy_attached: bool,
    #[serde(default)]
    pub admitted: bool,
    #[serde(default)]
    pub native_effective: bool,
    #[serde(default)]
    pub effective: bool,
    pub placement_constraints: Vec<String>,
    pub required_provider_capabilities: Vec<String>,
    pub memory_envelope: StrategyMemoryEnvelope,
    pub admission: StrategyAdmissionSummary,
    pub notes: Vec<String>,
}

/// RAMforge adapter-boundary native execution accounting for the current
/// session. Counts provider decode-batch calls, not wrapper/RAMforge stages.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeExecutionSummary {
    pub successful_decode_batches: u64,
    pub failed_decode_batches: u64,
    pub execution_observed: bool,
    pub context_id: Option<u64>,
    pub execution_generation: Option<u64>,
    pub source: String,
}

/// Provider-owned async expert-transfer/cache counters exposed where available.
/// Lifetime aggregate fields come from bridge stats; provider wait time is only
/// aggregated over retained bounded window reports (never presented as a
/// lifetime total).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderAsyncExpertSummary {
    pub bridge_attached: bool,
    pub provider_async_transfers_enabled: bool,
    pub demand_requests: u64,
    pub demand_successes: u64,
    pub demand_failures: u64,
    pub release_completed: u64,
    pub release_cancelled: u64,
    pub release_failures: u64,
    pub active_windows: u64,
    pub pending_releases: u64,
    pub dropped_active_windows: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub cache_bytes_requested: u64,
    pub cache_bytes_loaded: u64,
    pub cache_physical_bytes_read: u64,
    pub callback_uploads: u64,
    pub upload_bytes_total: u64,
    pub upload_host_staging_bytes_total: u64,
    pub upload_stream_wait_ns_total: u64,
    pub provider_async_submitted_jobs: u64,
    pub provider_async_completed_jobs: u64,
    pub provider_async_failed_jobs: u64,
    pub provider_async_submitted_bytes: u64,
    pub provider_async_completed_bytes: u64,
    pub provider_async_staging_bytes_outstanding: u64,
    pub provider_async_staging_bytes_peak: u64,
    pub provider_async_max_pending_observed: u64,
    pub provider_async_publication_groups_completed: u64,
    pub provider_async_publication_failures: u64,
    pub provider_async_max_pending_jobs_limit: u64,
    pub provider_async_max_staging_bytes_limit: u64,
    #[serde(default)]
    pub provider_async_progress_polls: u64,
    #[serde(default)]
    pub provider_async_reaped_completed_jobs: u64,
    #[serde(default)]
    pub provider_async_blocking_drains: u64,
    #[serde(default)]
    pub provider_async_adaptive_residency_enabled: bool,
    #[serde(default)]
    pub provider_async_adaptive_min_pending_jobs_limit: u64,
    #[serde(default)]
    pub provider_async_adaptive_max_pending_jobs_limit: u64,
    #[serde(default)]
    pub provider_async_effective_pending_limit: u64,
    #[serde(default)]
    pub provider_async_effective_pending_limit_min: u64,
    #[serde(default)]
    pub provider_async_effective_pending_limit_max: u64,
    #[serde(default)]
    pub provider_async_adaptive_windows: u64,
    #[serde(default)]
    pub provider_async_adaptive_grow_steps: u64,
    #[serde(default)]
    pub provider_async_adaptive_shrink_steps: u64,
    #[serde(default)]
    pub provider_async_adaptive_last_decision: Option<String>,
    pub device_bytes_outstanding: u64,
    pub device_bytes_peak: u64,
    pub host_staging_bytes_outstanding: u64,
    pub host_staging_bytes_peak: u64,
    pub retained_window_reports: u64,
    pub provider_wait_ns_total_in_retained_windows: u64,
    pub provider_runtime_transfer_stats_available: bool,
    pub provider_runtime_transfer_contract_version: Option<u32>,
    pub provider_transfer_submitted_jobs: u64,
    pub provider_transfer_submitted_bytes: u64,
    pub provider_transfer_completed_jobs: u64,
    pub provider_transfer_completed_bytes: u64,
    pub provider_transfer_failed_jobs: u64,
    pub provider_transfer_failed_bytes: u64,
    pub provider_transfer_unknown_bytes: u64,
    pub provider_transfer_inflight_jobs: u64,
    pub provider_transfer_unresolved_jobs: u64,
    pub provider_transfer_retained_failed_jobs: u64,
    pub provider_transfer_history_capacity: usize,
    pub provider_transfer_history_entries: usize,
    pub provider_transfer_history_evictions: u64,
    pub provider_transfer_history_samples: usize,
    pub provider_transfer_history_wait_ns_total: u64,
    pub provider_transfer_history_duration_ns_total: u64,
    pub provider_transfer_history_earliest_submitted_ns: Option<u64>,
    pub provider_transfer_history_latest_terminal_ns: Option<u64>,
    pub provider_transfer_history_retained_failed_samples: usize,
    pub provider_transfer_unavailable_reason: Option<String>,
    pub notes: Vec<String>,
}

/// Consolidated placement/budget/native-residency summary for the current
/// service. Keeps requested placement selection, admitted projection, native
/// readback and observed provider counters distinct.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExecutionPlacementSummary {
    pub selection_mode: Option<String>,
    #[serde(default)]
    pub moe_cache_priority: Option<String>,
    #[serde(default)]
    pub moe_cache_retention_target: Option<bool>,
    #[serde(default)]
    pub moe_cache_retention_target_completed: Option<bool>,
    #[serde(default)]
    pub moe_cache_nonexpert_device_fraction_bps: Option<u32>,
    pub requested_gpu_layers: Option<u32>,
    pub admitted_gpu_layers: Option<u32>,
    pub admitted_offloaded_transformer_layers: Vec<u32>,
    pub admitted_output_layer_on_gpu: Option<bool>,
    pub native_effective_gpu_layers: Option<u32>,
    pub native_gpu_transformer_layers: Option<u32>,
    pub native_cpu_transformer_layers: Option<u32>,
    pub native_output_device_type: Option<String>,
    pub native_layer_devices: Vec<String>,
    pub native_placement_verified: Option<bool>,
    pub expert_residency_strategy: Option<String>,
    #[serde(default)]
    pub adaptive_residency: Option<AdaptiveResidencyPolicy>,
    pub native_expert_residency_strategy: Option<String>,
    pub native_moe_cache_configured_bytes: Option<u64>,
    pub host_resident_routed_layers: Vec<u32>,
    pub host_resident_routed_layer_count: Option<u32>,
    pub host_resident_routed_expert_bytes: Option<u64>,
    pub host_resident_experts_verified: Option<bool>,
    pub observed_gpu_model_bytes: Option<u64>,
    pub observed_gpu_context_bytes: Option<u64>,
    pub observed_gpu_compute_bytes: Option<u64>,
    pub observed_gpu_total_bytes: Option<u64>,
    pub observed_gpu_host_context_bytes: Option<u64>,
    pub observed_gpu_host_compute_bytes: Option<u64>,
    pub admitted_projected_device_bytes: Option<u64>,
    pub projected_model_bytes: Option<u64>,
    pub projected_model_bytes_before_host_residency: Option<u64>,
    pub projected_context_state_bytes: Option<u64>,
    pub projected_device_context_state_bytes: Option<u64>,
    pub projected_host_context_state_bytes: Option<u64>,
    pub projected_compute_bytes: Option<u64>,
    pub projected_moe_cache_bytes: Option<u64>,
    pub moe_cache_required_bytes: Option<u64>,
    pub moe_cache_cpu_share: Option<f32>,
    pub expert_device_budget_bytes: Option<u64>,
    pub safety_headroom_bytes: Option<u64>,
    pub host_expert_cache_bytes: Option<u64>,
    pub host_expert_staging_bytes: Option<u64>,
    pub host_cache_workspace_bytes: Option<u64>,
    pub host_runtime_allowance_bytes: Option<u64>,
    pub max_prefill_ubatch_tokens: Option<u32>,
    pub context_state_placement: Option<String>,
    pub device_id: Option<String>,
    pub device_total_bytes: Option<u64>,
    pub device_free_bytes: Option<u64>,
    pub device_remaining_after_admission_bytes: Option<u64>,
    pub host_available_bytes: Option<u64>,
    pub host_required_bytes: Option<u64>,
    pub host_remaining_after_admission_bytes: Option<u64>,
    pub within_admission: Option<bool>,
    pub residency_sampled_at_unix_ms: Option<u64>,
    pub provider_async_experts: Option<ProviderAsyncExpertSummary>,
    pub notes: Vec<String>,
}

/// Model requirements derived from GGUF architecture metadata and, when
/// available, the GPU geometry/admission context. Kept separate from hardware
/// observations, provider capabilities and RAMforge execution policy.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelRequirementsSummary {
    pub architecture: Option<String>,
    pub architecture_kind: Option<String>,
    pub layer_count: Option<u64>,
    pub expert_count: Option<u64>,
    pub expert_used_count: Option<u64>,
    pub routed_expert_fraction_bps: Option<u32>,
    pub context_max: Option<u64>,
    pub embedding_length: Option<u64>,
    pub non_kv_state_components: Vec<String>,
    pub has_non_kv_state: bool,
    pub metadata_limitations: Vec<String>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareObservationSummary {
    pub device_id: Option<String>,
    pub device_total_bytes: Option<u64>,
    pub device_free_bytes: Option<u64>,
    pub host_available_bytes: Option<u64>,
    pub observed_at_unix_ms: Option<u64>,
    pub source: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderCapabilitySummary {
    pub architecture: Option<String>,
    pub architecture_registered: bool,
    pub metadata_validation: bool,
    pub general_inference_supported: bool,
    pub bounded_cpu_supported: bool,
    pub gpu_inference_supported: bool,
    pub tokenizer_contract: Option<String>,
    pub gpu_contract_capacity_stage: Option<String>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PerformancePolicyFoundation {
    pub automatic_strategy_selection_enabled: bool,
    pub automatic_thread_selection_enabled: bool,
    pub evidence_requirements: Vec<String>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionPolicyReport {
    pub schema_version: u32,
    pub model_path: String,
    pub model_fingerprint: Option<String>,
    pub architecture: Option<String>,
    pub requested_strategy: Option<ExecutionStrategyKind>,
    pub admitted_strategy: Option<ExecutionStrategyKind>,
    /// Native placement/configuration strategy verified after admission and
    /// context creation. May be present before any decode has executed.
    #[serde(default)]
    pub native_effective_strategy: Option<ExecutionStrategyKind>,
    /// Only present after the admitted strategy has a verified native-effective
    /// configuration and the provider has successfully executed at least one
    /// decode batch on the current context.
    pub effective_strategy: Option<ExecutionStrategyKind>,
    pub native_execution: NativeExecutionSummary,
    pub placement: ExecutionPlacementSummary,
    pub strategy_candidates: Vec<ExecutionStrategyDescriptor>,
    pub fallback_policy: FallbackPolicy,
    pub automatic_strategy_switching: bool,
    pub cpu_bounded_fallback_available: bool,
    pub cpu_bounded_fallback_note: String,
    pub requested_configuration: ExecutionConfigurationSummary,
    pub model_requirements: ModelRequirementsSummary,
    pub hardware_observations: HardwareObservationSummary,
    pub provider_capabilities: ProviderCapabilitySummary,
    #[serde(default)]
    pub provider_safety: ProviderSafetyObservation,
    #[serde(default)]
    pub hybrid_pipeline: HybridPipelineReport,
    pub performance_policy: PerformancePolicyFoundation,
    pub notes: Vec<String>,
}

fn admission_from_code(
    outcome: String,
    admitted: bool,
    rejection_code: Option<String>,
    rejection_detail: Option<String>,
) -> StrategyAdmissionSummary {
    StrategyAdmissionSummary {
        evaluated: true,
        admitted: Some(admitted),
        outcome,
        rejection_code,
        rejection_detail,
        notes: Vec::new(),
    }
}

/// Basic requested-vs-native field verification independent of GPU/CPU policy
/// admission. Returns explicit issues; the caller combines them with policy and
/// native placement/strategy verification.
pub fn verify_basic_execution_fields(summary: &mut ExecutionConfigurationSummary) -> Vec<String> {
    let mut issues = Vec::new();
    let context_fields_present = summary.context_tokens_effective.is_some()
        && summary.batch_tokens_effective.is_some()
        && summary.ubatch_tokens_effective.is_some()
        && summary.sequence_max_effective.is_some()
        && summary.threads_effective.is_some()
        && summary.threads_batch_effective.is_some();
    if !context_fields_present {
        issues.push(
            "native effective context fields are unavailable (context not created or already unloaded)"
                .to_string(),
        );
    }
    let threads_match = summary
        .threads_effective
        .map(|value| value == summary.threads_requested);
    let threads_batch_match = summary
        .threads_batch_effective
        .map(|value| value == summary.threads_batch_requested);
    summary.effective_threads_match_requested = threads_match;
    summary.effective_threads_batch_match_requested = threads_batch_match;
    if threads_match == Some(false) {
        issues.push(format!(
            "native effective threads {} differ from requested {}",
            summary.threads_effective.unwrap_or_default(),
            summary.threads_requested
        ));
    }
    if threads_batch_match == Some(false) {
        issues.push(format!(
            "native effective threads_batch {} differ from requested {}",
            summary.threads_batch_effective.unwrap_or_default(),
            summary.threads_batch_requested
        ));
    }
    if let Some(effective) = summary.batch_tokens_effective {
        if effective != summary.batch_tokens_requested {
            issues.push(format!(
                "native effective batch_tokens {effective} differs from requested {}",
                summary.batch_tokens_requested
            ));
        }
    }
    if let Some(effective) = summary.ubatch_tokens_effective {
        if effective != summary.ubatch_tokens_requested {
            issues.push(format!(
                "native effective ubatch_tokens {effective} differs from requested {}",
                summary.ubatch_tokens_requested
            ));
        }
    }
    if let Some(effective) = summary.sequence_max_effective {
        if effective != summary.sequence_max_requested {
            issues.push(format!(
                "native effective sequence_max {effective} differs from requested {}",
                summary.sequence_max_requested
            ));
        }
    }
    if let Some(effective) = summary.context_tokens_effective {
        if effective < summary.context_tokens_requested {
            issues.push(format!(
                "native effective context_tokens {effective} is below requested {}",
                summary.context_tokens_requested
            ));
        }
    }
    issues
}

/// Resolve native-effective and executed-effective strategies from admitted
/// policy, verified native configuration/placement and adapter-boundary decode
/// observations. `effective_strategy` never appears without at least one
/// successful provider decode batch on the current context.
pub fn resolve_strategy_states(
    state: ServiceState,
    requested_configuration_verified: bool,
    admitted_strategy: Option<ExecutionStrategyKind>,
    gpu_placement_verified: Option<bool>,
    gpu_strategy_native_verified: Option<bool>,
    gpu_residency_verified: Option<bool>,
    native_execution_observed: bool,
) -> (Option<ExecutionStrategyKind>, Option<ExecutionStrategyKind>) {
    let native_effective_strategy =
        if matches!(state, ServiceState::Ready | ServiceState::Generating)
            && requested_configuration_verified
        {
            match admitted_strategy {
                Some(ExecutionStrategyKind::CpuBounded) => Some(ExecutionStrategyKind::CpuBounded),
                Some(kind) => {
                    let placement_ok = gpu_placement_verified == Some(true);
                    let strategy_ok = gpu_strategy_native_verified == Some(true);
                    let residency_ok = gpu_residency_verified == Some(true);
                    (placement_ok && strategy_ok && residency_ok).then_some(kind)
                }
                None => None,
            }
        } else {
            None
        };
    let effective_strategy = if native_execution_observed {
        native_effective_strategy
    } else {
        None
    };
    (native_effective_strategy, effective_strategy)
}

/// Populate and verify requested vs native-effective execution fields. Any
/// missing or mismatched required field becomes an explicit issue and makes
/// `effective_configuration_verified` false; provider native placement and
/// strategy readback are required when a GPU policy is attached.
pub fn apply_execution_configuration_verification(
    service: &InferenceService,
    summary: &mut ExecutionConfigurationSummary,
) {
    let mut issues = verify_basic_execution_fields(summary);
    let context_fields_present = summary.context_tokens_effective.is_some()
        && summary.batch_tokens_effective.is_some()
        && summary.ubatch_tokens_effective.is_some()
        && summary.sequence_max_effective.is_some()
        && summary.threads_effective.is_some()
        && summary.threads_batch_effective.is_some();
    if summary.bounded_cpu_policy_attached {
        match service.bounded_cpu_admission() {
            Some(decision) if decision.is_admitted() => {}
            Some(decision) => issues.push(format!(
                "bounded CPU admission outcome is {:?} with rejection {:?}",
                decision.outcome, decision.rejection
            )),
            None => issues.push("bounded CPU admission record is unavailable".to_string()),
        }
        match service.bounded_cpu_residency() {
            Some(residency) => {
                if !residency.is_verified() {
                    issues.push(
                        "bounded CPU post-load tensor residency verification failed".to_string(),
                    );
                }
                if residency.observed_context_within_admission == Some(false) {
                    issues.push(
                        "bounded CPU observed host context+compute exceeds admitted anonymous requirement"
                            .to_string(),
                    );
                } else if context_fields_present
                    && residency.observed_context_within_admission.is_none()
                {
                    issues.push(
                        "bounded CPU post-context host memory verification is unavailable"
                            .to_string(),
                    );
                }
            }
            None => {
                if context_fields_present || summary.bounded_cpu_policy_attached {
                    issues.push(
                        "bounded CPU post-load residency verification is unavailable".to_string(),
                    );
                }
            }
        }
    }
    if let Some(policy) = service.gpu_execution_policy() {
        let mut strategy_ok = false;
        let mut residency_ok = false;
        if let Some(decision) = service.gpu_execution_admission() {
            if !decision.is_admitted() {
                issues.push(format!(
                    "GPU admission outcome is {} (rejection {:?})",
                    decision.outcome, decision.rejection
                ));
            }
            let mut placement_issues = Vec::new();
            if let Some(requested) = summary.requested_gpu_layers {
                if requested != decision.requested_gpu_layers {
                    placement_issues.push(format!(
                        "requested GPU layers {requested} differ from admitted {}",
                        decision.requested_gpu_layers
                    ));
                }
            }
            if summary.effective_gpu_layers != Some(decision.requested_gpu_layers) {
                placement_issues.push(format!(
                    "native effective_gpu_layers {:?} differs from admitted requested {}",
                    summary.effective_gpu_layers, decision.requested_gpu_layers
                ));
            }
            let expected_transformer =
                u32::try_from(decision.offloaded_transformer_layers.len()).unwrap_or(u32::MAX);
            if summary.gpu_transformer_layers != Some(expected_transformer) {
                placement_issues.push(format!(
                    "native gpu_transformer_layers {:?} differs from admitted offloaded transformer count {}",
                    summary.gpu_transformer_layers, expected_transformer
                ));
            }
            let layer_count = u32::try_from(summary.layer_devices.len()).unwrap_or(u32::MAX);
            if summary.layer_devices.is_empty() {
                if context_fields_present {
                    placement_issues
                        .push("native per-layer device readback is unavailable".to_string());
                }
            } else {
                let expected_cpu = layer_count.saturating_sub(expected_transformer);
                if summary.cpu_transformer_layers != Some(expected_cpu) {
                    placement_issues.push(format!(
                        "native cpu_transformer_layers {:?} differs from expected {}",
                        summary.cpu_transformer_layers, expected_cpu
                    ));
                }
                for (index, label) in summary.layer_devices.iter().enumerate() {
                    let layer = index as u32;
                    let expected_gpu = decision.offloaded_transformer_layers.contains(&layer);
                    let actual_gpu = label.to_ascii_lowercase().starts_with("gpu");
                    if expected_gpu != actual_gpu {
                        placement_issues.push(format!(
                            "layer {layer} native device '{label}' disagrees with admitted placement (expected {})",
                            if expected_gpu { "gpu" } else { "cpu" }
                        ));
                    }
                }
            }
            match summary.output_device_type.as_deref() {
                Some(device) if device.eq_ignore_ascii_case("cpu") => placement_issues
                    .push("native output layer is on CPU despite admitted GPU offload".to_string()),
                None if context_fields_present => placement_issues
                    .push("native output device readback is unavailable".to_string()),
                _ => {}
            }
            let placement_ok =
                context_fields_present && decision.is_admitted() && placement_issues.is_empty();

            let mut residency_issues = Vec::new();
            if let Some(residency) = service.gpu_execution_residency() {
                if residency.within_admission != Some(true) {
                    residency_issues.push(format!(
                        "native residency within_admission is {:?}",
                        residency.within_admission
                    ));
                }
                if residency.effective_gpu_layers != decision.requested_gpu_layers {
                    residency_issues.push(format!(
                        "residency effective_gpu_layers {} differs from admitted {}",
                        residency.effective_gpu_layers, decision.requested_gpu_layers
                    ));
                }
                if residency.gpu_transformer_layers != Some(expected_transformer) {
                    residency_issues.push(format!(
                        "residency gpu_transformer_layers {:?} differs from expected {}",
                        residency.gpu_transformer_layers, expected_transformer
                    ));
                }
                let admitted_operational = decision
                    .projected_model_bytes
                    .saturating_add(decision.projected_context_state_bytes)
                    .saturating_add(decision.projected_compute_bytes)
                    .saturating_add(decision.projected_moe_cache_bytes);
                if residency.observed_gpu_total_bytes > admitted_operational {
                    residency_issues.push(format!(
                        "observed native GPU total {} exceeds admitted operational {}",
                        residency.observed_gpu_total_bytes, admitted_operational
                    ));
                }
                if residency.observed_gpu_host_context_bytes > decision.host_expert_staging_bytes {
                    residency_issues.push(format!(
                        "observed native host context {} exceeds admitted host staging allowance {}",
                        residency.observed_gpu_host_context_bytes, decision.host_expert_staging_bytes
                    ));
                }
                if residency.observed_gpu_host_compute_bytes > decision.host_runtime_allowance_bytes
                {
                    residency_issues.push(format!(
                        "observed native host compute {} exceeds admitted host runtime allowance {}",
                        residency.observed_gpu_host_compute_bytes, decision.host_runtime_allowance_bytes
                    ));
                }
                residency_ok =
                    context_fields_present && decision.is_admitted() && residency_issues.is_empty();
            } else {
                residency_issues
                    .push("GPU post-load/post-context residency report is unavailable".to_string());
            }

            let mut strategy_issues = Vec::new();
            if let Some(residency) = service.gpu_execution_residency() {
                if residency.expert_residency_strategy != Some(policy.expert_residency_strategy) {
                    strategy_issues.push(format!(
                        "native expert residency strategy {:?} differs from requested {}",
                        residency.expert_residency_strategy,
                        policy.expert_residency_strategy.label()
                    ));
                }
                if residency.native_moe_cache_configured_bytes != decision.projected_moe_cache_bytes
                {
                    strategy_issues.push(format!(
                        "native MoE cache configured {} differs from admitted {}",
                        residency.native_moe_cache_configured_bytes,
                        decision.projected_moe_cache_bytes
                    ));
                }
                if residency.host_resident_routed_expert_bytes
                    != decision.host_resident_routed_expert_bytes
                {
                    strategy_issues.push(format!(
                        "native host-resident routed expert bytes {} differ from admitted {}",
                        residency.host_resident_routed_expert_bytes,
                        decision.host_resident_routed_expert_bytes
                    ));
                }
                match policy.expert_residency_strategy {
                    GpuExpertResidencyStrategy::HostResidentMoeCache
                        if decision.host_resident_routed_layer_count > 0 =>
                    {
                        if residency
                            .host_resident_experts
                            .as_ref()
                            .map(|report| report.verified)
                            != Some(true)
                        {
                            strategy_issues.push(
                                "host-resident routed expert residency is not verified by native tensor storage readback"
                                    .to_string(),
                            );
                        }
                    }
                    GpuExpertResidencyStrategy::DeviceModelExternalResidency
                        if decision.routed_layer_count > 0
                            && residency.dynamic_expert_stats.is_none() =>
                    {
                        strategy_issues.push(
                            "external-device expert residency is not reported by the attached dynamic-expert bridge"
                                .to_string(),
                        );
                    }
                    _ => {}
                }
                strategy_ok =
                    context_fields_present && decision.is_admitted() && strategy_issues.is_empty();
            } else {
                strategy_issues.push("GPU residency strategy readback is unavailable".to_string());
            }
            issues.extend(placement_issues);
            issues.extend(residency_issues);
            issues.extend(strategy_issues);
            summary.gpu_placement_verified = Some(placement_ok);
            summary.gpu_residency_verified = Some(residency_ok);
            summary.gpu_strategy_native_verified = Some(strategy_ok);
        } else {
            issues.push("GPU admission record is unavailable (service not loaded)".to_string());
            summary.gpu_placement_verified = Some(false);
            summary.gpu_residency_verified = Some(false);
            summary.gpu_strategy_native_verified = Some(false);
        }
    } else {
        summary.gpu_placement_verified = None;
        summary.gpu_residency_verified = None;
        summary.gpu_strategy_native_verified = None;
    }
    // Provider R15 safety observations are live facts, not cached config. A
    // missing or quarantined observation fails closed for verification: a
    // session must not claim a verified effective configuration while the
    // provider requires recovery or refuses clean context destruction.
    let safety = service.provider_safety_observation();
    if safety.requires_process_restart() {
        issues.push(format!(
            "provider safety requires process restart: {}",
            safety.summary()
        ));
    }
    if safety.context_id.is_some() {
        if !safety.context_observation_available() {
            issues.push(
                "provider context safety observation is incomplete; failing closed".to_string(),
            );
        } else if safety.requires_recovery() {
            issues.push(format!(
                "provider safety requires context recovery/unload: {}",
                safety.summary()
            ));
        }
        if context_fields_present && safety.context_can_destroy_cleanly != Some(true) {
            issues.push(format!(
                "provider reports context cannot be destroyed cleanly: {}",
                safety.summary()
            ));
        }
    } else if context_fields_present {
        issues.push(
            "provider context safety observation is unavailable for an active native context"
                .to_string(),
        );
    }
    if !safety.model_observation_available() && service.state() != ServiceState::Empty {
        issues.push("provider model safety observation is unavailable; failing closed".to_string());
    } else if safety.blocks_new_context() && !context_fields_present {
        issues.push(format!(
            "provider safety blocks new context: {}",
            safety.summary()
        ));
    }
    summary.verification_issues = issues;
    summary.effective_configuration_verified =
        context_fields_present && summary.verification_issues.is_empty();
}

fn build_native_execution_summary(service: &InferenceService) -> NativeExecutionSummary {
    let (successful_decode_batches, failed_decode_batches) =
        service.native_decode_statistics().unwrap_or((0, 0));
    let (context_id, execution_generation) = service
        .session_lifetime_observation()
        .map(|(context_id, generation)| (Some(context_id), Some(generation)))
        .unwrap_or((None, None));
    NativeExecutionSummary {
        successful_decode_batches,
        failed_decode_batches,
        execution_observed: successful_decode_batches > 0,
        context_id,
        execution_generation,
        source: "ramforge_adapter_decode_call_counter".to_string(),
    }
}

pub(crate) fn build_provider_async_expert_summary(
    service: &InferenceService,
) -> Option<ProviderAsyncExpertSummary> {
    let bridge = service.cuda_dynamic_expert_boundary()?;
    let snapshot = bridge.snapshot().ok();
    let stats = snapshot.as_ref().map(|snapshot| &snapshot.stats);
    let windows = snapshot
        .as_ref()
        .map(|snapshot| snapshot.windows.as_slice())
        .unwrap_or(&[]);
    let provider_wait_ns_total_in_retained_windows = windows.iter().fold(0u64, |total, window| {
        total.saturating_add(window.provider_wait_ns_total)
    });
    let mut notes = vec![
        "provider_async_* counters are RAMforge bridge observations of provider-owned jobs; provider wait time is summed only over bounded retained window reports and is not a lifetime total"
            .to_string(),
    ];
    if snapshot.is_none() {
        notes.push("bridge snapshot unavailable (state lock poisoned)".to_string());
    }
    let runtime = bridge.runtime();
    let transfer_stats = match runtime.expert_transfer_stats() {
        Ok(stats) => Some(stats),
        Err(error) => {
            notes.push(format!(
                "provider expert_transfer_stats unavailable: {error}"
            ));
            None
        }
    };
    let transfer_history = match runtime.expert_transfer_history() {
        Ok(history) => history,
        Err(error) => {
            notes.push(format!(
                "provider expert_transfer_history unavailable: {error}"
            ));
            Vec::new()
        }
    };
    let provider_transfer_history_wait_ns_total = transfer_history
        .iter()
        .fold(0u64, |total, job| total.saturating_add(job.wait_ns));
    let provider_transfer_history_duration_ns_total = transfer_history
        .iter()
        .fold(0u64, |total, job| total.saturating_add(job.duration_ns));
    let provider_transfer_history_earliest_submitted_ns =
        transfer_history.iter().map(|job| job.submitted_ns).min();
    let provider_transfer_history_latest_terminal_ns = transfer_history
        .iter()
        .filter_map(|job| job.terminal_ns)
        .max();
    let provider_transfer_history_retained_failed_samples = transfer_history
        .iter()
        .filter(|job| {
            matches!(
                job.state,
                forge_core::GpuExpertTransferState::FailedRetained
            )
        })
        .count();
    notes.push(
        "provider expert_transfer_history is a bounded terminal history; summed wait/duration fields are observations over retained jobs, not lifetime totals; timestamps are provider wall-clock nanoseconds"
            .to_string(),
    );
    if transfer_stats.is_none() {
        notes.push(
            "provider transfer counters unavailable; fields remain zero/null rather than inferred"
                .to_string(),
        );
    }
    if stats.is_some_and(|s| s.provider_async_adaptive_residency_enabled) {
        notes.push(
            "provider_async_effective_pending_limit is the runtime-selected bounded adaptive pending depth (static admitted limit remains provider_async_max_pending_jobs_limit); adaptive decisions use observed completion reaping and blocking/failure counters only within admitted bounds and staging bytes"
                .to_string(),
        );
    }
    Some(ProviderAsyncExpertSummary {
        bridge_attached: true,
        provider_async_transfers_enabled: bridge.provider_async_transfers_enabled(),
        demand_requests: stats.map(|s| s.demand_requests).unwrap_or(0),
        demand_successes: stats.map(|s| s.demand_successes).unwrap_or(0),
        demand_failures: stats.map(|s| s.demand_failures).unwrap_or(0),
        release_completed: stats.map(|s| s.release_completed).unwrap_or(0),
        release_cancelled: stats.map(|s| s.release_cancelled).unwrap_or(0),
        release_failures: stats.map(|s| s.release_failures).unwrap_or(0),
        active_windows: stats.map(|s| s.active_windows).unwrap_or(0),
        pending_releases: stats.map(|s| s.pending_releases).unwrap_or(0),
        dropped_active_windows: stats.map(|s| s.dropped_active_windows).unwrap_or(0),
        cache_hits: stats.map(|s| s.cache_hits).unwrap_or(0),
        cache_misses: stats.map(|s| s.cache_misses).unwrap_or(0),
        cache_bytes_requested: stats.map(|s| s.cache_bytes_requested).unwrap_or(0),
        cache_bytes_loaded: stats.map(|s| s.cache_bytes_loaded).unwrap_or(0),
        cache_physical_bytes_read: stats.map(|s| s.cache_physical_bytes_read).unwrap_or(0),
        callback_uploads: stats.map(|s| s.callback_uploads).unwrap_or(0),
        upload_bytes_total: stats.map(|s| s.upload_bytes_total).unwrap_or(0),
        upload_host_staging_bytes_total: stats
            .map(|s| s.upload_host_staging_bytes_total)
            .unwrap_or(0),
        upload_stream_wait_ns_total: stats.map(|s| s.upload_stream_wait_ns_total).unwrap_or(0),
        provider_async_submitted_jobs: stats.map(|s| s.provider_async_submitted_jobs).unwrap_or(0),
        provider_async_completed_jobs: stats.map(|s| s.provider_async_completed_jobs).unwrap_or(0),
        provider_async_failed_jobs: stats.map(|s| s.provider_async_failed_jobs).unwrap_or(0),
        provider_async_submitted_bytes: stats
            .map(|s| s.provider_async_submitted_bytes)
            .unwrap_or(0),
        provider_async_completed_bytes: stats
            .map(|s| s.provider_async_completed_bytes)
            .unwrap_or(0),
        provider_async_staging_bytes_outstanding: stats
            .map(|s| s.provider_async_staging_bytes_outstanding)
            .unwrap_or(0),
        provider_async_staging_bytes_peak: stats
            .map(|s| s.provider_async_staging_bytes_peak)
            .unwrap_or(0),
        provider_async_max_pending_observed: stats
            .map(|s| s.provider_async_max_pending_observed)
            .unwrap_or(0),
        provider_async_publication_groups_completed: stats
            .map(|s| s.provider_async_publication_groups_completed)
            .unwrap_or(0),
        provider_async_publication_failures: stats
            .map(|s| s.provider_async_publication_failures)
            .unwrap_or(0),
        provider_async_max_pending_jobs_limit: stats
            .map(|s| s.provider_async_max_pending_jobs_limit)
            .unwrap_or(0),
        provider_async_max_staging_bytes_limit: stats
            .map(|s| s.provider_async_max_staging_bytes_limit)
            .unwrap_or(0),
        provider_async_progress_polls: stats.map(|s| s.provider_async_progress_polls).unwrap_or(0),
        provider_async_reaped_completed_jobs: stats
            .map(|s| s.provider_async_reaped_completed_jobs)
            .unwrap_or(0),
        provider_async_blocking_drains: stats
            .map(|s| s.provider_async_blocking_drains)
            .unwrap_or(0),
        provider_async_adaptive_residency_enabled: stats
            .map(|s| s.provider_async_adaptive_residency_enabled)
            .unwrap_or(false),
        provider_async_adaptive_min_pending_jobs_limit: stats
            .map(|s| s.provider_async_adaptive_min_pending_jobs_limit)
            .unwrap_or(0),
        provider_async_adaptive_max_pending_jobs_limit: stats
            .map(|s| s.provider_async_adaptive_max_pending_jobs_limit)
            .unwrap_or(0),
        provider_async_effective_pending_limit: stats
            .map(|s| s.provider_async_effective_pending_limit)
            .unwrap_or(0),
        provider_async_effective_pending_limit_min: stats
            .map(|s| s.provider_async_effective_pending_limit_min)
            .unwrap_or(0),
        provider_async_effective_pending_limit_max: stats
            .map(|s| s.provider_async_effective_pending_limit_max)
            .unwrap_or(0),
        provider_async_adaptive_windows: stats
            .map(|s| s.provider_async_adaptive_windows)
            .unwrap_or(0),
        provider_async_adaptive_grow_steps: stats
            .map(|s| s.provider_async_adaptive_grow_steps)
            .unwrap_or(0),
        provider_async_adaptive_shrink_steps: stats
            .map(|s| s.provider_async_adaptive_shrink_steps)
            .unwrap_or(0),
        provider_async_adaptive_last_decision: stats
            .and_then(|s| s.provider_async_adaptive_last_decision.clone()),
        device_bytes_outstanding: stats.map(|s| s.device_bytes_outstanding).unwrap_or(0),
        device_bytes_peak: stats.map(|s| s.device_bytes_peak).unwrap_or(0),
        host_staging_bytes_outstanding: stats
            .map(|s| s.host_staging_bytes_outstanding)
            .unwrap_or(0),
        host_staging_bytes_peak: stats.map(|s| s.host_staging_bytes_peak).unwrap_or(0),
        retained_window_reports: windows.len() as u64,
        provider_wait_ns_total_in_retained_windows,
        provider_runtime_transfer_stats_available: transfer_stats.is_some(),
        provider_runtime_transfer_contract_version: transfer_stats
            .as_ref()
            .map(|stats| stats.contract_version),
        provider_transfer_submitted_jobs: transfer_stats
            .as_ref()
            .map(|stats| stats.submitted_jobs)
            .unwrap_or(0),
        provider_transfer_submitted_bytes: transfer_stats
            .as_ref()
            .map(|stats| stats.submitted_bytes)
            .unwrap_or(0),
        provider_transfer_completed_jobs: transfer_stats
            .as_ref()
            .map(|stats| stats.completed_jobs)
            .unwrap_or(0),
        provider_transfer_completed_bytes: transfer_stats
            .as_ref()
            .map(|stats| stats.completed_bytes)
            .unwrap_or(0),
        provider_transfer_failed_jobs: transfer_stats
            .as_ref()
            .map(|stats| stats.failed_jobs)
            .unwrap_or(0),
        provider_transfer_failed_bytes: transfer_stats
            .as_ref()
            .map(|stats| stats.failed_bytes)
            .unwrap_or(0),
        provider_transfer_unknown_bytes: transfer_stats
            .as_ref()
            .map(|stats| stats.unknown_bytes)
            .unwrap_or(0),
        provider_transfer_inflight_jobs: transfer_stats
            .as_ref()
            .map(|stats| stats.inflight_jobs)
            .unwrap_or(0),
        provider_transfer_unresolved_jobs: transfer_stats
            .as_ref()
            .map(|stats| stats.unresolved_jobs)
            .unwrap_or(0),
        provider_transfer_retained_failed_jobs: transfer_stats
            .as_ref()
            .map(|stats| stats.retained_failed_jobs)
            .unwrap_or(0),
        provider_transfer_history_capacity: transfer_stats
            .as_ref()
            .map(|stats| stats.history_capacity)
            .unwrap_or(0),
        provider_transfer_history_entries: transfer_stats
            .as_ref()
            .map(|stats| stats.history_entries)
            .unwrap_or(transfer_history.len()),
        provider_transfer_history_evictions: transfer_stats
            .as_ref()
            .map(|stats| stats.history_evictions)
            .unwrap_or(0),
        provider_transfer_history_samples: transfer_history.len(),
        provider_transfer_history_wait_ns_total,
        provider_transfer_history_duration_ns_total,
        provider_transfer_history_earliest_submitted_ns,
        provider_transfer_history_latest_terminal_ns,
        provider_transfer_history_retained_failed_samples,
        provider_transfer_unavailable_reason: transfer_stats
            .is_none()
            .then_some("provider expert_transfer_stats unavailable".to_string()),
        notes,
    })
}

fn build_placement_summary(
    service: &InferenceService,
    configuration: &ExecutionConfigurationSummary,
) -> ExecutionPlacementSummary {
    let plan = service.plan();
    let policy = service.gpu_execution_policy();
    let admission = service.gpu_execution_admission();
    let residency = service.gpu_execution_residency();
    let mut notes = Vec::new();
    let (host_resident_layers, host_resident_verified) = residency
        .and_then(|residency| residency.host_resident_experts.as_ref())
        .map(|report| {
            (
                report.offloaded_routed_layers.clone(),
                Some(report.verified),
            )
        })
        .unwrap_or((Vec::new(), None));
    if residency.is_none() {
        notes.push(
            "native placement/residency readback unavailable (service not loaded or no context yet)"
                .to_string(),
        );
    }
    if policy.is_none() {
        notes.push(
            "no GPU execution policy attached; placement fields describe the configured plan/CPU-only path"
                .to_string(),
        );
    }
    if let Some(residency) = residency {
        if !residency.moe_only_transformer_layers.is_empty() {
            notes.push(format!(
                "MoE-balanced placement: native device layers {:?} keep non-expert tensors on host while routed experts use the shared GPU MoE cache; host non-expert verification count={} bytes={} verified={:?}",
                residency.moe_only_transformer_layers,
                residency.moe_only_host_tensor_count,
                residency.moe_only_host_tensor_bytes,
                residency.moe_only_host_tensors_verified
            ));
        }
    }
    let provider_async_experts = build_provider_async_expert_summary(service);
    ExecutionPlacementSummary {
        selection_mode: policy.map(|policy| policy.layer_selection_mode.label().to_string()),
        moe_cache_priority: policy.map(|policy| policy.moe_cache_priority.label().to_string()),
        moe_cache_retention_target: admission.map(|decision| decision.moe_cache_retention_target),
        moe_cache_retention_target_completed: admission
            .map(|decision| decision.moe_cache_retention_target_completed),
        moe_cache_nonexpert_device_fraction_bps: admission
            .map(|decision| decision.moe_cache_nonexpert_device_fraction_bps),
        requested_gpu_layers: plan
            .requested_gpu_layers
            .or(configuration.requested_gpu_layers),
        admitted_gpu_layers: admission.map(|decision| decision.requested_gpu_layers),
        admitted_offloaded_transformer_layers: admission
            .map(|decision| decision.offloaded_transformer_layers.clone())
            .unwrap_or_default(),
        admitted_output_layer_on_gpu: admission.map(|decision| decision.output_layer_on_gpu),
        native_effective_gpu_layers: configuration.effective_gpu_layers,
        native_gpu_transformer_layers: configuration.gpu_transformer_layers,
        native_cpu_transformer_layers: configuration.cpu_transformer_layers,
        native_output_device_type: configuration.output_device_type.clone(),
        native_layer_devices: configuration.layer_devices.clone(),
        native_placement_verified: configuration.gpu_placement_verified,
        expert_residency_strategy: policy
            .map(|policy| policy.expert_residency_strategy.label().to_string()),
        adaptive_residency: policy.map(|policy| policy.adaptive_residency),
        native_expert_residency_strategy: residency
            .and_then(|residency| residency.expert_residency_strategy)
            .map(|strategy| strategy.label().to_string()),
        native_moe_cache_configured_bytes: residency
            .map(|residency| residency.native_moe_cache_configured_bytes),
        host_resident_routed_layers: host_resident_layers,
        host_resident_routed_layer_count: admission
            .map(|decision| decision.host_resident_routed_layer_count),
        host_resident_routed_expert_bytes: residency
            .map(|residency| residency.host_resident_routed_expert_bytes)
            .or_else(|| admission.map(|decision| decision.host_resident_routed_expert_bytes)),
        host_resident_experts_verified: host_resident_verified
            .or(configuration.host_resident_experts_verified),
        observed_gpu_model_bytes: residency.map(|residency| residency.observed_gpu_model_bytes),
        observed_gpu_context_bytes: residency.map(|residency| residency.observed_gpu_context_bytes),
        observed_gpu_compute_bytes: residency.map(|residency| residency.observed_gpu_compute_bytes),
        observed_gpu_total_bytes: residency.map(|residency| residency.observed_gpu_total_bytes),
        observed_gpu_host_context_bytes: residency
            .map(|residency| residency.observed_gpu_host_context_bytes),
        observed_gpu_host_compute_bytes: residency
            .map(|residency| residency.observed_gpu_host_compute_bytes),
        admitted_projected_device_bytes: residency
            .map(|residency| residency.admitted_projected_device_bytes)
            .or_else(|| admission.map(|decision| decision.projected_total_device_bytes)),
        projected_model_bytes: admission.map(|decision| decision.projected_model_bytes),
        projected_model_bytes_before_host_residency: admission
            .map(|decision| decision.projected_model_bytes_before_host_residency),
        projected_context_state_bytes: admission
            .map(|decision| decision.projected_context_state_bytes),
        projected_device_context_state_bytes: admission
            .map(|decision| decision.projected_device_context_state_bytes),
        projected_host_context_state_bytes: admission
            .map(|decision| decision.projected_host_context_state_bytes),
        projected_compute_bytes: admission.map(|decision| decision.projected_compute_bytes),
        projected_moe_cache_bytes: admission.map(|decision| decision.projected_moe_cache_bytes),
        moe_cache_required_bytes: admission.map(|decision| decision.moe_cache_required_bytes),
        moe_cache_cpu_share: policy.map(|policy| policy.moe_cache_cpu_share),
        expert_device_budget_bytes: admission.map(|decision| decision.expert_device_budget_bytes),
        safety_headroom_bytes: admission.map(|decision| decision.safety_headroom_bytes),
        host_expert_cache_bytes: admission.map(|decision| decision.host_expert_cache_bytes),
        host_expert_staging_bytes: admission.map(|decision| decision.host_expert_staging_bytes),
        host_cache_workspace_bytes: admission.map(|decision| decision.host_cache_workspace_bytes),
        host_runtime_allowance_bytes: admission
            .map(|decision| decision.host_runtime_allowance_bytes),
        max_prefill_ubatch_tokens: admission
            .and_then(|decision| decision.max_prefill_ubatch_tokens),
        context_state_placement: admission
            .map(|decision| decision.context_state_placement.label().to_string()),
        device_id: admission.map(|decision| decision.device_id.clone()),
        device_total_bytes: admission.and_then(|decision| decision.device_total_bytes),
        device_free_bytes: admission.and_then(|decision| decision.device_free_bytes),
        device_remaining_after_admission_bytes: admission
            .and_then(|decision| decision.device_remaining_after_admission_bytes),
        host_available_bytes: admission.and_then(|decision| decision.host_available_bytes),
        host_required_bytes: admission.map(|decision| decision.host_required_bytes),
        host_remaining_after_admission_bytes: admission
            .and_then(|decision| decision.host_remaining_after_admission_bytes),
        within_admission: residency.and_then(|residency| residency.within_admission),
        residency_sampled_at_unix_ms: residency.and_then(|residency| residency.sampled_at_unix_ms),
        provider_async_experts,
        notes,
    }
}

/// Build a generic execution-strategy policy report for the current service.
/// Hardware observations are copied from real admission/residency records;
/// supported alternatives that were not configured/admitted are never shown as
/// admitted or selected.
pub fn build_execution_policy_report(service: &InferenceService) -> ExecutionPolicyReport {
    let plan = service.plan();
    let capabilities = service.capabilities();
    let requested_configuration = service.execution_configuration();
    let gpu_contract = service.gpu_execution_service_contract();
    let architecture = plan
        .architecture
        .as_ref()
        .and_then(|metadata| metadata.architecture.clone());
    let capability = architecture
        .as_deref()
        .and_then(crate::support::architecture_capability);
    let architecture_registered = capability.is_some();
    let metadata_validation = gpu_contract.metadata_validation;
    let architecture_metadata = plan.architecture.as_ref();
    let model_requirements = {
        let mut notes = vec![
            "model requirements are metadata facts; they do not assert native residency, capacity or admission".to_string(),
        ];
        let non_kv_state_components: Vec<String> = architecture_metadata
            .map(|metadata| {
                metadata
                    .non_kv_state
                    .iter()
                    .map(|state| state.kind.clone())
                    .collect()
            })
            .unwrap_or_default();
        let has_non_kv_state = !non_kv_state_components.is_empty();
        if has_non_kv_state {
            notes.push(
                "non-KV hybrid state is declared; full KV reset is the validated safe default and partial prefix reuse is not assumed".to_string(),
            );
        }
        if architecture_metadata.is_none() {
            notes.push(
                "plan architecture metadata is unavailable; model requirements are unestablished"
                    .to_string(),
            );
        }
        let expert_count = architecture_metadata.and_then(|metadata| metadata.expert_count);
        let expert_used_count =
            architecture_metadata.and_then(|metadata| metadata.expert_used_count);
        if expert_count.is_some() || expert_used_count.is_some() {
            notes.push("routed-expert metadata present; partial GPU MoE strategies are eligible for evaluation".to_string());
        } else if architecture_registered {
            notes.push("no routed-expert metadata declared; MoE expert-residency strategies are not applicable".to_string());
        }
        ModelRequirementsSummary {
            architecture: architecture.clone(),
            architecture_kind: architecture_metadata
                .map(|metadata| format!("{:?}", metadata.kind).to_ascii_lowercase()),
            layer_count: architecture_metadata.and_then(|metadata| metadata.layer_count),
            expert_count,
            expert_used_count,
            routed_expert_fraction_bps: architecture_metadata
                .and_then(|metadata| metadata.routed_expert_fraction_bps),
            context_max: architecture_metadata.and_then(|metadata| metadata.context_max),
            embedding_length: architecture_metadata.and_then(|metadata| metadata.embedding_length),
            non_kv_state_components,
            has_non_kv_state,
            metadata_limitations: architecture_metadata
                .map(|metadata| metadata.limitations.clone())
                .unwrap_or_default(),
            notes,
        }
    };
    let provider_general_supported =
        capability.is_some_and(|entry| entry.forgecore_run.is_supported());
    let provider_bounded_supported =
        capability.is_some_and(|entry| entry.forgecore_bounded_cpu_run.is_supported());
    let provider_gpu_supported =
        capability.is_some_and(|entry| entry.forgecore_gpu_run.is_supported());
    let model_has_routed_experts = model_requirements.expert_count.unwrap_or(0) > 0;

    let requested_strategy = if service.bounded_cpu_policy().is_some() {
        Some(ExecutionStrategyKind::CpuBounded)
    } else {
        service.gpu_execution_policy().map(|policy| {
            ExecutionStrategyKind::from_gpu_strategy(policy.expert_residency_strategy)
        })
    };

    let bounded_admission = service.bounded_cpu_admission();
    let gpu_admission = service.gpu_execution_admission();
    let gpu_residency = service.current_gpu_execution_residency();
    let gpu_policy = service.gpu_execution_policy();
    let bounded_policy = service.bounded_cpu_policy();

    let admitted_strategy = match requested_strategy {
        Some(ExecutionStrategyKind::CpuBounded) => bounded_admission
            .filter(|decision| decision.is_admitted())
            .map(|_| ExecutionStrategyKind::CpuBounded),
        Some(
            kind @ (ExecutionStrategyKind::GpuPartialHostResidentMoeCache
            | ExecutionStrategyKind::GpuPartialExternalExpertResidency),
        ) => gpu_admission
            .filter(|decision| decision.is_admitted())
            .map(|_| kind),
        None => None,
    };

    let native_execution = build_native_execution_summary(service);
    let (native_effective_strategy, effective_strategy) = resolve_strategy_states(
        service.state(),
        requested_configuration.effective_configuration_verified,
        admitted_strategy,
        requested_configuration.gpu_placement_verified,
        requested_configuration.gpu_strategy_native_verified,
        requested_configuration.gpu_residency_verified,
        native_execution.execution_observed,
    );

    let cpu_structural = if bounded_policy.is_some() {
        validate_bounded_cpu_inference_plan(plan, bounded_policy).err()
    } else {
        None
    };
    let cpu_supported = provider_bounded_supported
        && architecture_registered
        && metadata_validation
        && cpu_structural.is_none();
    let cpu_selected = requested_strategy == Some(ExecutionStrategyKind::CpuBounded);
    let cpu_policy_attached = bounded_policy.is_some();
    let mut cpu_notes = vec![
        "CPU-only bounded contract: single sequence, batch=ubatch=1, mmap-no-prefetch, no repacking, greedy requests; resource guards remain authoritative".to_string(),
    ];
    if !cpu_policy_attached {
        cpu_notes.push(
            "BoundedCpuPolicy is not attached to this service; the provider/model capability is reported separately from the current service configuration, and CPU bounded execution requires an explicit separate CPU plan/policy configuration and admission".to_string(),
        );
    }
    if !provider_bounded_supported {
        cpu_notes.push(
            "architecture registry does not mark forgecore_bounded_cpu_run supported for this architecture".to_string(),
        );
    }
    if let Some(error) = cpu_structural.as_ref() {
        cpu_notes.push(format!("structural validation rejected: {error}"));
    }
    let cpu_admission = bounded_admission
        .map(|decision| {
            admission_from_code(
                format!("{:?}", decision.outcome),
                decision.is_admitted(),
                decision
                    .rejection
                    .as_ref()
                    .map(|rejection| format!("{:?}", rejection.code)),
                decision
                    .rejection
                    .as_ref()
                    .map(|rejection| rejection.detail.clone()),
            )
        })
        .unwrap_or_else(|| StrategyAdmissionSummary {
            evaluated: false,
            admitted: None,
            outcome: "not_evaluated".to_string(),
            rejection_code: None,
            rejection_detail: None,
            notes: vec!["no bounded-CPU admission record for this service".to_string()],
        });
    let cpu_memory = bounded_admission
        .map(|decision| StrategyMemoryEnvelope {
            host_required_bytes: decision.host_required_with_headroom_bytes,
            host_available_bytes: decision.host_available_bytes,
            host_remaining_bytes: decision.host_remaining_after_admission_bytes,
            ..StrategyMemoryEnvelope::default()
        })
        .unwrap_or_default();
    let cpu_state = if cpu_selected && cpu_supported {
        ExecutionStrategyState::Selected
    } else if cpu_supported && cpu_policy_attached {
        ExecutionStrategyState::SupportedNotSelected
    } else if cpu_supported && !cpu_policy_attached {
        ExecutionStrategyState::Unavailable
    } else {
        ExecutionStrategyState::Unsupported
    };

    let gpu_policy_for = |strategy: GpuExpertResidencyStrategy| -> Option<GpuExecutionPolicy> {
        if let Some(policy) = gpu_policy {
            let mut candidate = policy.clone();
            candidate.expert_residency_strategy = strategy;
            if strategy != GpuExpertResidencyStrategy::HostResidentMoeCache {
                candidate.moe_cache_bytes_auto = false;
            }
            candidate.validate().ok()?;
            Some(candidate)
        } else {
            None
        }
    };
    let gpu_candidate = |kind: ExecutionStrategyKind| -> ExecutionStrategyDescriptor {
        let strategy = kind
            .gpu_strategy()
            .expect("GPU strategy kind has a provider residency strategy");
        let selected = requested_strategy == Some(kind);
        let policy_attached = gpu_policy.is_some();
        let candidate_policy = gpu_policy_for(strategy);
        let structural = candidate_policy
            .as_ref()
            .map(|policy| validate_gpu_execution_plan(plan, Some(policy)))
            .transpose()
            .err();
        let gpu_model_supported = provider_gpu_supported
            && architecture_registered
            && metadata_validation
            && model_has_routed_experts;
        let supported = gpu_model_supported
            && if policy_attached {
                candidate_policy.is_some() && structural.is_none()
            } else {
                true
            };
        let state = if selected && supported {
            ExecutionStrategyState::Selected
        } else if supported && policy_attached {
            ExecutionStrategyState::SupportedNotSelected
        } else if supported && !policy_attached {
            ExecutionStrategyState::Unavailable
        } else {
            ExecutionStrategyState::Unsupported
        };
        let (admission, envelope, notes) = if selected && policy_attached {
            let admission = gpu_admission
                .map(|decision| {
                    admission_from_code(
                        decision.outcome.clone(),
                        decision.is_admitted(),
                        decision
                            .rejection
                            .as_ref()
                            .map(|rejection| format!("{:?}", rejection.code)),
                        decision
                            .rejection
                            .as_ref()
                            .map(|rejection| rejection.detail.clone()),
                    )
                })
                .unwrap_or_else(|| StrategyAdmissionSummary {
                    evaluated: false,
                    admitted: None,
                    outcome: "not_evaluated".to_string(),
                    rejection_code: None,
                    rejection_detail: None,
                    notes: vec![
                        "GPU admission has not been evaluated (service not loaded)".to_string()
                    ],
                });
            let envelope = gpu_admission
                .map(|decision| StrategyMemoryEnvelope {
                    host_required_bytes: Some(decision.host_required_bytes),
                    host_available_bytes: decision.host_available_bytes,
                    host_remaining_bytes: decision.host_remaining_after_admission_bytes,
                    device_projected_bytes: Some(decision.projected_total_device_bytes),
                    device_free_bytes: decision.device_free_bytes,
                    device_remaining_bytes: decision.device_remaining_after_admission_bytes,
                    host_resident_routed_expert_bytes: Some(
                        decision.host_resident_routed_expert_bytes,
                    ),
                    moe_cache_bytes: Some(decision.projected_moe_cache_bytes),
                    expert_host_staging_bytes: Some(decision.host_expert_staging_bytes),
                    projected_model_bytes: Some(decision.projected_model_bytes),
                    projected_model_bytes_before_host_residency: Some(
                        decision.projected_model_bytes_before_host_residency,
                    ),
                    projected_context_state_bytes: Some(decision.projected_context_state_bytes),
                    projected_device_context_state_bytes: Some(
                        decision.projected_device_context_state_bytes,
                    ),
                    projected_host_context_state_bytes: Some(
                        decision.projected_host_context_state_bytes,
                    ),
                    projected_compute_bytes: Some(decision.projected_compute_bytes),
                    projected_moe_cache_bytes: Some(decision.projected_moe_cache_bytes),
                    moe_cache_required_bytes: Some(decision.moe_cache_required_bytes),
                    moe_cache_cpu_share: Some(decision.moe_cache_cpu_share),
                    expert_device_budget_bytes: Some(decision.expert_device_budget_bytes),
                    safety_headroom_bytes: Some(decision.safety_headroom_bytes),
                    host_expert_cache_bytes: Some(decision.host_expert_cache_bytes),
                    host_cache_workspace_bytes: Some(decision.host_cache_workspace_bytes),
                    host_runtime_allowance_bytes: Some(decision.host_runtime_allowance_bytes),
                    max_prefill_ubatch_tokens: decision.max_prefill_ubatch_tokens,
                    context_state_placement: Some(
                        decision.context_state_placement.label().to_string(),
                    ),
                    selection_mode: gpu_policy
                        .map(|policy| policy.layer_selection_mode.label().to_string()),
                    offloaded_transformer_layers: decision.offloaded_transformer_layers.clone(),
                    output_layer_on_gpu: Some(decision.output_layer_on_gpu),
                    host_resident_routed_layer_count: Some(
                        decision.host_resident_routed_layer_count,
                    ),
                    observed_gpu_total_bytes: gpu_residency
                        .as_ref()
                        .map(|residency| residency.observed_gpu_total_bytes),
                    observed_gpu_host_context_bytes: gpu_residency
                        .as_ref()
                        .map(|residency| residency.observed_gpu_host_context_bytes),
                    observed_gpu_host_compute_bytes: gpu_residency
                        .as_ref()
                        .map(|residency| residency.observed_gpu_host_compute_bytes),
                })
                .unwrap_or_default();
            let mut notes = vec![
                "actual device/host admission and native placement readback are recorded for the selected strategy".to_string(),
            ];
            if gpu_policy.is_some_and(|policy| policy.moe_cache_bytes_auto) {
                notes.push(
                    "host-resident MoE cache budget is auto-sized from routed-layer geometry and batch slot floors; the admitted effective budget is recorded in the memory envelope"
                        .to_string(),
                );
            }
            (admission, envelope, notes)
        } else {
            let notes = vec![
                "not selected by this service; structural validation does not constitute admission and no automatic switching is performed".to_string(),
                "requires a separate explicit plan/policy service and real device/host admission".to_string(),
            ];
            (
                StrategyAdmissionSummary {
                    evaluated: false,
                    admitted: None,
                    outcome: "not_evaluated_not_selected".to_string(),
                    rejection_code: None,
                    rejection_detail: None,
                    notes: vec![
                        "alternative strategy was not configured or admitted for this service"
                            .to_string(),
                    ],
                },
                StrategyMemoryEnvelope::default(),
                notes,
            )
        };
        let mut notes = notes;
        if !provider_gpu_supported {
            notes.push(
                "architecture registry does not mark forgecore_gpu_run supported for this architecture"
                    .to_string(),
            );
        }
        if !metadata_validation {
            notes.push(
                "architecture metadata validation is not established for this model/plan"
                    .to_string(),
            );
        }
        if !model_has_routed_experts {
            notes.push(
                "model declares no routed experts; MoE expert-residency strategies are not applicable"
                    .to_string(),
            );
        }
        if supported && !policy_attached {
            notes.push(
                "provider/model capability is reported separately from the current service configuration; this strategy is unavailable without an explicit GPU plan/policy and real device/host admission"
                    .to_string(),
            );
        }
        if let Some(error) = structural.as_ref() {
            notes.push(format!("structural validation rejected: {error}"));
        }
        let admitted = selected && gpu_admission.is_some_and(|decision| decision.is_admitted());
        ExecutionStrategyDescriptor {
            kind,
            label: kind.label().to_string(),
            state,
            supported,
            selected,
            policy_attached,
            admitted,
            native_effective: native_effective_strategy == Some(kind),
            effective: effective_strategy == Some(kind),
            placement_constraints: match kind {
                ExecutionStrategyKind::GpuPartialHostResidentMoeCache => vec![
                    "partial CUDA layer offload; no full-GPU placement assumed".to_string(),
                    "routed experts of GPU layers stay host file-backed; native bounded MoE cache on device".to_string(),
                    "single sequence, batch/ubatch bounded by host-resident MoE cache geometry, greedy or temperature/top-k/top-p sampled generation; explicit device/host admission required".to_string(),
                ],
                ExecutionStrategyKind::GpuPartialExternalExpertResidency => vec![
                    "partial CUDA layer offload; no full-GPU placement assumed".to_string(),
                    "callback-scoped external-device expert residency via provider async H2D jobs; no transfer/compute overlap".to_string(),
                    "single sequence, batch=ubatch=1, greedy or temperature/top-k/top-p sampled generation; explicit device/host admission required".to_string(),
                ],
                ExecutionStrategyKind::CpuBounded => Vec::new(),
            },
            required_provider_capabilities: vec![
                "forgecore_gpu_run".to_string(),
                "architecture metadata validation and geometry".to_string(),
                "actual GPU device-memory observation".to_string(),
                "provider-native tokenizer".to_string(),
            ],
            memory_envelope: envelope,
            admission,
            notes,
        }
    };

    let mut strategy_candidates = vec![
        ExecutionStrategyDescriptor {
            kind: ExecutionStrategyKind::CpuBounded,
            label: ExecutionStrategyKind::CpuBounded.label().to_string(),
            state: cpu_state,
            supported: cpu_supported,
            selected: cpu_selected,
            policy_attached: cpu_policy_attached,
            admitted: cpu_selected
                && bounded_admission.is_some_and(|decision| decision.is_admitted()),
            native_effective: native_effective_strategy == Some(ExecutionStrategyKind::CpuBounded),
            effective: effective_strategy == Some(ExecutionStrategyKind::CpuBounded),
            placement_constraints: vec![
                "CPU-only, zero GPU layers; CPU/kv cache state in host memory".to_string(),
                "mmap-no-prefetch, no repacking, single sequence, batch=ubatch=1, greedy"
                    .to_string(),
                "measured host anonymous-memory admission and runtime resource guards".to_string(),
            ],
            required_provider_capabilities: vec![
                "forgecore_bounded_cpu_run".to_string(),
                "architecture metadata validation".to_string(),
                "provider-native tokenizer".to_string(),
            ],
            memory_envelope: cpu_memory,
            admission: cpu_admission,
            notes: cpu_notes,
        },
        gpu_candidate(ExecutionStrategyKind::GpuPartialHostResidentMoeCache),
        gpu_candidate(ExecutionStrategyKind::GpuPartialExternalExpertResidency),
    ];
    strategy_candidates.sort_by(|left, right| left.label.cmp(&right.label));

    let hardware_observations = gpu_admission
        .map(|decision| HardwareObservationSummary {
            device_id: Some(decision.device_id.clone()),
            device_total_bytes: decision.device_total_bytes,
            device_free_bytes: decision.device_free_bytes,
            host_available_bytes: decision
                .host_available_bytes
                .or_else(|| bounded_admission.and_then(|isa| isa.host_available_bytes)),
            observed_at_unix_ms: gpu_residency.as_ref().and_then(|r| r.sampled_at_unix_ms),
            source: "gpu admission/residency observation".to_string(),
        })
        .or_else(|| {
            bounded_admission.map(|decision| HardwareObservationSummary {
                device_id: None,
                device_total_bytes: None,
                device_free_bytes: None,
                host_available_bytes: decision.host_available_bytes,
                observed_at_unix_ms: decision.observed_at_unix_ms,
                source: "bounded cpu admission observation".to_string(),
            })
        })
        .unwrap_or_else(|| HardwareObservationSummary {
            source: "no admission/hardware observation recorded".to_string(),
            ..HardwareObservationSummary::default()
        });

    let provider_capabilities = ProviderCapabilitySummary {
        architecture: architecture.clone(),
        architecture_registered,
        metadata_validation,
        general_inference_supported: provider_general_supported,
        bounded_cpu_supported: provider_bounded_supported,
        gpu_inference_supported: provider_gpu_supported,
        tokenizer_contract: capabilities.tokenizer_contract.clone(),
        gpu_contract_capacity_stage: Some(gpu_contract.capacity_stage.clone()),
        notes: vec![
            "provider capability facts come from the architecture registry and model metadata validation; current service/plan eligibility and admission are reported separately in requested_configuration and strategy_candidates".to_string(),
        ],
    };

    let cpu_bounded_fallback_available = provider_bounded_supported;
    let cpu_bounded_fallback_note = if cpu_bounded_fallback_available {
        "CPU bounded execution is a separately selectable strategy with an explicit CPU plan/policy and fresh admission; RAMforge never switches to it silently after admission, load, context creation, execution or an error".to_string()
    } else {
        "bounded CPU execution is not marked supported for this architecture; no fallback is assumed".to_string()
    };

    let performance_policy = PerformancePolicyFoundation {
        automatic_strategy_selection_enabled: false,
        automatic_thread_selection_enabled: false,
        evidence_requirements: vec![
            "controlled repeated trials under equivalent prompts, generation limits, session behavior, resource budgets and host/storage-cache conditions".to_string(),
            "separate cold and warm measurements with reported variability and storage/page-fault accounting".to_string(),
            "explicit provider/native timing contract for native compute vs result-copy attribution".to_string(),
            "hardware facts, provider capabilities, model requirements and RAMforge policy kept distinct".to_string(),
        ],
        notes: vec![
            "automatic strategy/thread selection remains disabled: N3.3/N3.4 evidence is not sufficient for a trustworthy automated optimizer".to_string(),
            "requested, admitted and native-effective configurations are reported separately for explicit policy decisions".to_string(),
        ],
    };

    let mut notes = vec![
        "strategy capabilities are evaluated from the current plan/attached policy; supported alternatives are not admitted or selectable without a separate explicit plan/policy and admission".to_string(),
        "fallback is explicit only; RAMforge does not silently switch strategy after admission/load/context/execution errors".to_string(),
    ];
    if requested_strategy.is_none() {
        notes.push(
            "no bounded/hybrid execution strategy policy is attached; this service uses the legacy/general service path and is not represented as a bounded or hybrid strategy".to_string(),
        );
    }

    let placement = build_placement_summary(service, &requested_configuration);
    let provider_safety = service.provider_safety_observation();
    ExecutionPolicyReport {
        schema_version: EXECUTION_POLICY_SCHEMA_VERSION,
        model_path: plan.model_path.clone(),
        model_fingerprint: plan.model_fingerprint.clone(),
        architecture,
        requested_strategy,
        admitted_strategy,
        native_effective_strategy,
        effective_strategy,
        native_execution,
        placement,
        strategy_candidates,
        fallback_policy: FallbackPolicy::default(),
        automatic_strategy_switching: false,
        cpu_bounded_fallback_available,
        cpu_bounded_fallback_note,
        requested_configuration,
        model_requirements,
        hardware_observations,
        provider_capabilities,
        provider_safety,
        hybrid_pipeline: service.hybrid_pipeline_report(),
        performance_policy,
        notes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::performance::PERFORMANCE_SCHEMA_VERSION;

    #[test]
    fn execution_policy_schema_constants_and_serde_are_stable() {
        assert_eq!(EXECUTION_POLICY_SCHEMA_VERSION, 1);
        assert_eq!(PERFORMANCE_SCHEMA_VERSION, 1);
        let report = ExecutionPolicyReport {
            schema_version: EXECUTION_POLICY_SCHEMA_VERSION,
            model_path: "/models/m.gguf".to_string(),
            model_fingerprint: None,
            architecture: Some("llama".to_string()),
            requested_strategy: Some(ExecutionStrategyKind::CpuBounded),
            admitted_strategy: None,
            native_effective_strategy: None,
            effective_strategy: None,
            native_execution: NativeExecutionSummary::default(),
            placement: ExecutionPlacementSummary::default(),
            strategy_candidates: vec![ExecutionStrategyDescriptor {
                kind: ExecutionStrategyKind::CpuBounded,
                label: ExecutionStrategyKind::CpuBounded.label().to_string(),
                state: ExecutionStrategyState::Unavailable,
                supported: false,
                selected: true,
                policy_attached: false,
                admitted: false,
                native_effective: false,
                effective: false,
                placement_constraints: Vec::new(),
                required_provider_capabilities: Vec::new(),
                memory_envelope: StrategyMemoryEnvelope::default(),
                admission: StrategyAdmissionSummary::default(),
                notes: Vec::new(),
            }],
            fallback_policy: FallbackPolicy::default(),
            automatic_strategy_switching: false,
            cpu_bounded_fallback_available: true,
            cpu_bounded_fallback_note: "explicit only".to_string(),
            requested_configuration: serde_json::from_value(serde_json::json!({
                "schema_version": 1,
                "model_path": "/models/m.gguf",
                "model_fingerprint": null,
                "architecture": "llama",
                "execution_mode": "cpu",
                "backend": "cpu",
                "device_id": "cpu",
                "context_tokens_requested": 64,
                "context_tokens_effective": null,
                "batch_tokens_requested": 1,
                "batch_tokens_effective": null,
                "ubatch_tokens_requested": 1,
                "ubatch_tokens_effective": null,
                "sequence_max_requested": 1,
                "sequence_max_effective": null,
                "threads_requested": 2,
                "threads_effective": null,
                "threads_batch_requested": 2,
                "threads_batch_effective": null,
                "kv_type_k": "f16",
                "kv_type_v": "f16",
                "flash_attn": "auto",
                "kv_types_native_readback": null,
                "load_mode": "mmap-no-prefetch",
                "weight_repacking": false,
                "prefix_reuse_enabled": false,
                "bounded_cpu_policy_attached": false,
                "gpu_execution_policy_attached": false,
                "effective_threads_match_requested": null,
                "effective_threads_batch_match_requested": null,
                "effective_configuration_verified": false,
                "notes": []
            }))
            .expect("configuration"),
            model_requirements: ModelRequirementsSummary::default(),
            hardware_observations: HardwareObservationSummary::default(),
            provider_capabilities: ProviderCapabilitySummary::default(),
            provider_safety: ProviderSafetyObservation::default(),
            hybrid_pipeline: HybridPipelineReport::default(),
            performance_policy: PerformancePolicyFoundation::default(),
            notes: Vec::new(),
        };
        let json = serde_json::to_string(&report).expect("serialize");
        let back: ExecutionPolicyReport = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, report);
        assert_eq!(
            FallbackPolicy::default(),
            FallbackPolicy::ExplicitSelectionOnlyNoSilentSwitch
        );
        assert!(!report.automatic_strategy_switching);
        assert!(
            !report
                .performance_policy
                .automatic_strategy_selection_enabled
        );
        assert!(!report.performance_policy.automatic_thread_selection_enabled);
    }

    #[test]
    fn effective_strategy_requires_verified_native_configuration_and_execution() {
        let (native, effective) = resolve_strategy_states(
            ServiceState::Ready,
            true,
            Some(ExecutionStrategyKind::CpuBounded),
            None,
            None,
            None,
            false,
        );
        assert_eq!(native, Some(ExecutionStrategyKind::CpuBounded));
        assert_eq!(effective, None);
        let (native, effective) = resolve_strategy_states(
            ServiceState::Ready,
            true,
            Some(ExecutionStrategyKind::CpuBounded),
            None,
            None,
            None,
            true,
        );
        assert_eq!(native, Some(ExecutionStrategyKind::CpuBounded));
        assert_eq!(effective, Some(ExecutionStrategyKind::CpuBounded));
        let (native, effective) = resolve_strategy_states(
            ServiceState::Ready,
            true,
            Some(ExecutionStrategyKind::GpuPartialHostResidentMoeCache),
            Some(true),
            Some(false),
            Some(true),
            true,
        );
        assert_eq!(native, None);
        assert_eq!(effective, None);
        let (native, effective) = resolve_strategy_states(
            ServiceState::Failed,
            true,
            Some(ExecutionStrategyKind::GpuPartialHostResidentMoeCache),
            Some(true),
            Some(true),
            Some(true),
            true,
        );
        assert_eq!(native, None);
        assert_eq!(effective, None);
        let (native, effective) = resolve_strategy_states(
            ServiceState::Ready,
            true,
            Some(ExecutionStrategyKind::GpuPartialExternalExpertResidency),
            Some(true),
            Some(true),
            Some(true),
            true,
        );
        assert_eq!(
            native,
            Some(ExecutionStrategyKind::GpuPartialExternalExpertResidency)
        );
        assert_eq!(
            effective,
            Some(ExecutionStrategyKind::GpuPartialExternalExpertResidency)
        );
    }

    #[test]
    fn basic_verification_reports_thread_batch_and_context_mismatches() {
        let mut summary: ExecutionConfigurationSummary =
            serde_json::from_value(serde_json::json!({
                "schema_version": 1,
                "model_path": "/models/m.gguf",
                "model_fingerprint": null,
                "architecture": "llama",
                "execution_mode": "cpu",
                "backend": "cpu",
                "device_id": "cpu",
                "context_tokens_requested": 64,
                "context_tokens_effective": 32,
                "batch_tokens_requested": 1,
                "batch_tokens_effective": 2,
                "ubatch_tokens_requested": 1,
                "ubatch_tokens_effective": 2,
                "sequence_max_requested": 1,
                "sequence_max_effective": 2,
                "threads_requested": 2,
                "threads_effective": 4,
                "threads_batch_requested": 2,
                "threads_batch_effective": 4,
                "kv_type_k": "f16",
                "kv_type_v": "f16",
                "flash_attn": "auto",
                "kv_types_native_readback": null,
                "load_mode": "mmap-no-prefetch",
                "weight_repacking": false,
                "prefix_reuse_enabled": false,
                "bounded_cpu_policy_attached": false,
                "gpu_execution_policy_attached": false,
                "effective_threads_match_requested": null,
                "effective_threads_batch_match_requested": null,
                "effective_configuration_verified": false,
                "notes": []
            }))
            .expect("configuration");
        let issues = verify_basic_execution_fields(&mut summary);
        assert_eq!(summary.effective_threads_match_requested, Some(false));
        assert_eq!(summary.effective_threads_batch_match_requested, Some(false));
        assert!(issues.iter().any(|issue| issue.contains("threads")));
        assert!(issues.iter().any(|issue| issue.contains("batch_tokens")));
        assert!(issues.iter().any(|issue| issue.contains("ubatch_tokens")));
        assert!(issues.iter().any(|issue| issue.contains("sequence_max")));
        assert!(issues.iter().any(|issue| issue.contains("below requested")));
        assert_eq!(issues.len(), 6);
    }

    #[test]
    fn provider_safety_recovery_and_new_context_gates_are_explicit() {
        let healthy = ProviderSafetyObservation {
            context_id: Some(1),
            context_health: Some("healthy".to_string()),
            model_health: Some("healthy".to_string()),
            context_can_decode: Some(true),
            context_can_destroy_cleanly: Some(true),
            model_can_open_context: Some(true),
            model_can_destroy_cleanly: Some(true),
            ..ProviderSafetyObservation::default()
        };
        assert!(healthy.context_observation_available());
        assert!(healthy.model_observation_available());
        assert!(!healthy.requires_recovery());
        assert!(!healthy.blocks_new_context());
        // Missing model observations fail closed for new contexts; a process-
        // only observation has no live context to recover.
        let unknown = ProviderSafetyObservation::default();
        assert!(!unknown.requires_recovery());
        assert!(unknown.blocks_new_context());
        let incomplete_context = ProviderSafetyObservation {
            context_id: Some(1),
            context_health: Some("healthy".to_string()),
            context_can_decode: Some(true),
            model_health: Some("healthy".to_string()),
            model_can_open_context: Some(true),
            model_can_destroy_cleanly: Some(true),
            ..ProviderSafetyObservation::default()
        };
        assert!(!incomplete_context.context_observation_available());
        assert!(incomplete_context.requires_recovery());
        let quarantined = ProviderSafetyObservation {
            context_id: Some(2),
            context_health: Some("quarantined".to_string()),
            context_can_decode: Some(false),
            context_can_destroy_cleanly: Some(false),
            context_recovery: Some("process_restart".to_string()),
            process_restart_required: true,
            model_health: Some("quarantined".to_string()),
            model_can_open_context: Some(false),
            model_can_destroy_cleanly: Some(false),
            ..ProviderSafetyObservation::default()
        };
        assert!(quarantined.requires_recovery());
        assert!(quarantined.requires_process_restart());
        assert!(quarantined.blocks_new_context());
        assert!(quarantined.summary().contains("context_health=quarantined"));
    }
}
