//! Generic execution-session lifecycle over one loaded RAMforge service.
//!
//! A session separates model lifetime (owned by `InferenceService`), context
//! lifetime (created/reset/reconstructed within the session), and bounded
//! request lifetime (individual `generate_bounded` calls). It adds session
//! admission/budgets, explicit context-reuse capability negotiation, health /
//! exhaustion states, accumulated resource trends and request history without
//! introducing a parallel inference stack.

use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::bounded_generation::{
    check_generation_resource_limits, BoundedGenerationReport, BoundedGenerationRequest,
    ContextReusePolicy, GenerationContextDisposition, GenerationEmissionSummary, GenerationOutcome,
    GenerationPeakMetrics, GenerationResourceLimits, GenerationResourceObservation,
    GenerationResourceSnapshot, GenerationStopReason,
};
use crate::forgecore::ForgeCoreTokenizerInfo;
use crate::inference_service::{InferenceService, ServiceError, ServiceState, ServiceUnloadReport};
use crate::native_kv_state::{
    NativeKvContextKey, NativeKvStateAccountingCheck, NativeKvStateCache, NativeKvStateConfig,
    NativeKvStateError, NativeKvStateId, NativeKvStateSnapshot, NativeKvStateStats,
};
use crate::page_residency::MappingResidency;
use crate::performance::{
    ExecutionConfigurationSummary, GenerationPerformanceSummary, GenerationTimingBreakdown,
    ObservationProfile, SessionPerformanceSummary,
};
use crate::shared_budget::{SharedBudgetSnapshot, SharedMemoryBudget};

pub const EXECUTION_SESSION_SCHEMA_VERSION: u32 = 1;
pub const SESSION_CHECKPOINT_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionContextReusePolicy {
    /// Safest default: every request clears KV and re-prefills its prompt.
    #[default]
    FullKvResetPerRequest,
    /// Allow service prefix reuse only when session capability negotiation
    /// reports `PrefixKvReuseSupported`; otherwise session opening fails.
    AllowPrefixReuse,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionSessionPolicy {
    pub max_requests: u32,
    #[serde(default)]
    pub max_total_generated_tokens: Option<u64>,
    #[serde(default)]
    pub max_session_duration_ms: Option<u64>,
    #[serde(default)]
    pub resource_limits: GenerationResourceLimits,
    #[serde(default)]
    pub context_reuse: SessionContextReusePolicy,
    /// Optional bounded host-resident checkpoint cache for this session.
    ///
    /// Disabled by default. Requires `context_reuse = allow_prefix_reuse` and
    /// a service that supports prefix reuse for this model/context.
    #[serde(default)]
    pub checkpoint_cache: Option<NativeKvStateConfig>,
}

impl Default for ExecutionSessionPolicy {
    fn default() -> Self {
        Self {
            max_requests: 64,
            max_total_generated_tokens: None,
            max_session_duration_ms: None,
            resource_limits: GenerationResourceLimits::default(),
            context_reuse: SessionContextReusePolicy::FullKvResetPerRequest,
            checkpoint_cache: None,
        }
    }
}

impl ExecutionSessionPolicy {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_requests == 0 {
            return Err("session max_requests must be greater than zero".to_string());
        }
        if self.max_total_generated_tokens == Some(0) {
            return Err("session max_total_generated_tokens must be greater than zero".to_string());
        }
        if self.max_session_duration_ms == Some(0) {
            return Err("session max_session_duration_ms must be greater than zero".to_string());
        }
        self.resource_limits.validate()?;
        if let Some(config) = &self.checkpoint_cache {
            config
                .validate()
                .map_err(|error| format!("session checkpoint_cache invalid: {error}"))?;
            if self.context_reuse != SessionContextReusePolicy::AllowPrefixReuse {
                return Err(
                    "session checkpoint_cache requires context_reuse allow_prefix_reuse"
                        .to_string(),
                );
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionSessionState {
    Unloaded,
    Ready,
    Busy,
    NeedsContextReset,
    Failed,
    Exhausted,
    Terminated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionSessionHealth {
    Unloaded,
    Healthy,
    NeedsContextReset,
    Failed,
    Exhausted,
    Terminated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionRecoveryAction {
    None,
    ResetContext,
    UnloadModel,
    NotRecoverable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionContextReuseMode {
    FullKvResetOnly,
    PrefixKvReuseSupported,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionContextReuseCapability {
    pub mode: SessionContextReuseMode,
    pub full_kv_reset_supported: bool,
    pub prefix_kv_reuse_supported: bool,
    pub prefix_reuse_configured: bool,
    pub reason: String,
    pub evidence_source: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionSessionCapabilities {
    pub architecture: Option<String>,
    pub model_fingerprint: Option<String>,
    pub model_path: String,
    pub bounded_cpu_inference_supported: bool,
    pub general_inference_supported: bool,
    pub streaming_supported: bool,
    pub cooperative_cancellation_supported: bool,
    pub tokenizer_contract: Option<String>,
    pub provider_tokenizer: Option<ForgeCoreTokenizerInfo>,
    pub context_reuse: SessionContextReuseCapability,
    pub supports_fresh_context_reconstruction: bool,
    pub supports_context_reset_after_failure: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionRequestRejectionCode {
    NotReady,
    NeedsContextReset,
    Failed,
    Terminated,
    Exhausted,
    UnsupportedContextReuse,
    ResourceLimit,
    TokenBudget,
    StaleServiceBinding,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionRequestRejection {
    pub code: SessionRequestRejectionCode,
    pub detail: String,
    pub state: ExecutionSessionState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionExhaustionReason {
    RequestLimit,
    TokenBudget,
    TimeLimit,
    ResourceLimit,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionExhaustion {
    pub reason: SessionExhaustionReason,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionResourceSample {
    pub sequence: u32,
    pub successful: bool,
    pub host_mem_available_bytes: Option<u64>,
    pub process_rss_bytes: Option<u64>,
    pub process_anonymous_rss_bytes: Option<u64>,
    pub process_anonymous_footprint_bytes: Option<u64>,
    pub process_swap_bytes: Option<u64>,
    pub process_file_backed_rss_bytes: Option<u64>,
    pub process_pss_bytes: Option<u64>,
    pub mapping_resident_bytes: Option<u64>,
    pub mapping_pss_bytes: Option<u64>,
    pub native_model_bytes: Option<u64>,
    pub native_context_bytes: Option<u64>,
    pub native_compute_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionRequestRecord {
    pub sequence: u32,
    pub input_mode: String,
    pub requested_context_reuse: ContextReusePolicy,
    pub effective_context_reuse: Option<ContextReusePolicy>,
    /// Optional explicit sampling seed requested for this attempt.
    #[serde(default)]
    pub requested_seed: Option<u64>,
    pub context_instance: u32,
    pub accepted: bool,
    pub rejection: Option<SessionRequestRejection>,
    pub outcome: Option<GenerationOutcome>,
    pub stop_reason: Option<GenerationStopReason>,
    pub successful: bool,
    pub sampled_tokens: u64,
    pub emission_summary: Option<GenerationEmissionSummary>,
    pub token_ids: Vec<u32>,
    pub text: String,
    pub prompt_tokens: Option<Vec<u32>>,
    pub prompt_tokens_decoded: u32,
    pub continuation_tokens_decoded: u32,
    pub prefix_reused_tokens: u64,
    pub prefix_trim_fallback: bool,
    pub prompt_processing_ns: u64,
    pub time_to_first_token_ns: Option<u64>,
    pub decode_ns: Option<u64>,
    pub total_generation_ns: u64,
    pub elapsed_ms: u64,
    pub peaks: GenerationPeakMetrics,
    pub warnings: Vec<String>,
    pub observation_errors: Vec<String>,
    pub error: Option<String>,
    pub context_disposition: Option<GenerationContextDisposition>,
    pub state_after: ExecutionSessionState,
    pub health_after: ExecutionSessionHealth,
    #[serde(default)]
    pub observation_profile: ObservationProfile,
    #[serde(default)]
    pub timing_breakdown: GenerationTimingBreakdown,
    #[serde(default)]
    pub performance_summary: Option<GenerationPerformanceSummary>,
    #[serde(default)]
    pub storage_read_bytes: Option<u64>,
    #[serde(default)]
    pub major_faults: Option<u64>,
    #[serde(default)]
    pub minor_faults: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionRequestOutcome {
    pub sequence: u32,
    pub accepted: bool,
    pub rejection: Option<SessionRequestRejection>,
    pub bounded: Option<BoundedGenerationReport>,
    pub record: SessionRequestRecord,
    pub state_after: ExecutionSessionState,
    pub health_after: ExecutionSessionHealth,
    pub session_elapsed_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionContextResetReport {
    pub schema_version: u32,
    pub success: bool,
    pub previous_state: ExecutionSessionState,
    pub state_after: ExecutionSessionState,
    pub health_after: ExecutionSessionHealth,
    pub used_failed_context_recovery: bool,
    pub context_id_before: Option<u64>,
    pub context_id_after: Option<u64>,
    pub elapsed_ms: u64,
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionMappingReleaseReport {
    pub schema_version: u32,
    pub success: bool,
    pub state_after: ExecutionSessionState,
    pub health_after: ExecutionSessionHealth,
    pub mapping_before: Option<MappingResidency>,
    pub mapping_after: Option<MappingResidency>,
    pub host_available_before_bytes: Option<u64>,
    pub host_available_after_bytes: Option<u64>,
    pub elapsed_ms: u64,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionCheckpointErrorCode {
    Unsupported,
    NotReady,
    InvalidTransition,
    NoActiveKvState,
    InvalidRequest,
    UnknownCheckpoint,
    IncompatibleContext,
    PrefixTooShort,
    EmptySnapshot,
    SnapshotTooLarge,
    CapacityExceeded,
    BudgetExceeded,
    PinnedCheckpoint,
    NativeStateError,
}

impl SessionCheckpointErrorCode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Unsupported => "checkpoint_unsupported",
            Self::NotReady => "checkpoint_not_ready",
            Self::InvalidTransition => "invalid_session_transition",
            Self::NoActiveKvState => "checkpoint_no_active_kv_state",
            Self::InvalidRequest => "invalid_request",
            Self::UnknownCheckpoint => "checkpoint_not_found",
            Self::IncompatibleContext => "checkpoint_incompatible",
            Self::PrefixTooShort => "checkpoint_prefix_too_short",
            Self::EmptySnapshot => "checkpoint_empty_snapshot",
            Self::SnapshotTooLarge => "checkpoint_snapshot_too_large",
            Self::CapacityExceeded => "checkpoint_capacity_exceeded",
            Self::BudgetExceeded => "checkpoint_budget_exceeded",
            Self::PinnedCheckpoint => "checkpoint_pinned",
            Self::NativeStateError => "checkpoint_native_state_error",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionCheckpointError {
    pub code: SessionCheckpointErrorCode,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionCheckpointCreateReport {
    pub schema_version: u32,
    pub success: bool,
    pub checkpoint_id: Option<u64>,
    pub tokens: Vec<u32>,
    pub token_count: u32,
    pub bytes: u64,
    pub context_key: Option<NativeKvContextKey>,
    pub state_after: ExecutionSessionState,
    pub health_after: ExecutionSessionHealth,
    pub cache_stats: Option<NativeKvStateStats>,
    pub budget: Option<SharedBudgetSnapshot>,
    pub error: Option<SessionCheckpointError>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionCheckpointListReport {
    pub schema_version: u32,
    pub success: bool,
    pub state_after: ExecutionSessionState,
    pub health_after: ExecutionSessionHealth,
    pub active_kv_tokens: Option<u32>,
    pub snapshot: Option<NativeKvStateSnapshot>,
    pub accounting: Option<NativeKvStateAccountingCheck>,
    pub error: Option<SessionCheckpointError>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionCheckpointRestoreReport {
    pub schema_version: u32,
    pub success: bool,
    pub checkpoint_id: u64,
    pub restored_tokens: u32,
    pub imported_bytes: u64,
    pub context_key: Option<NativeKvContextKey>,
    pub context_reset_performed: bool,
    pub state_after: ExecutionSessionState,
    pub health_after: ExecutionSessionHealth,
    pub active_kv_tokens: Option<u32>,
    pub cache_stats: Option<NativeKvStateStats>,
    pub budget: Option<SharedBudgetSnapshot>,
    pub error: Option<SessionCheckpointError>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionCheckpointReleaseReport {
    pub schema_version: u32,
    pub success: bool,
    pub checkpoint_id: u64,
    pub bytes_released: u64,
    pub state_after: ExecutionSessionState,
    pub health_after: ExecutionSessionHealth,
    pub cache_stats: Option<NativeKvStateStats>,
    pub budget: Option<SharedBudgetSnapshot>,
    pub error: Option<SessionCheckpointError>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionCheckpointCleanupReport {
    pub schema_version: u32,
    pub success: bool,
    pub entries_released: u64,
    pub pending_exports_released: u64,
    pub bytes_released: u64,
    pub budget_used_after: u64,
    pub shutdown_complete: bool,
    pub error: Option<String>,
}

/// Remaining and configured budget state for one execution session.
///
/// Request/token/duration budgets are derived from the immutable session
/// policy and the existing counters; resource limits are guard thresholds
/// enforced at request/load/context boundaries and reported as configured.
/// Exhaustion is never cleared or reset by this report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionSessionBudgetStatus {
    pub max_requests: u32,
    pub accepted_requests: u32,
    pub remaining_requests: u32,
    pub attempts: u32,
    pub rejected_requests: u32,
    pub max_total_generated_tokens: Option<u64>,
    pub total_generated_tokens: u64,
    pub remaining_generated_tokens: Option<u64>,
    pub max_session_duration_ms: Option<u64>,
    pub session_elapsed_ms: u64,
    pub remaining_session_duration_ms: Option<u64>,
    pub resource_limits: GenerationResourceLimits,
    pub state: ExecutionSessionState,
    pub exhausted: bool,
    pub exhaustion: Option<SessionExhaustion>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionSessionSnapshot {
    pub schema_version: u32,
    pub state: ExecutionSessionState,
    pub health: ExecutionSessionHealth,
    pub recovery_action: SessionRecoveryAction,
    pub capabilities: ExecutionSessionCapabilities,
    pub policy: ExecutionSessionPolicy,
    pub model_instance_id: Option<u64>,
    pub context_id: Option<u64>,
    pub context_create_count: u32,
    pub context_reset_count: u32,
    pub attempts: u32,
    pub accepted_requests: u32,
    pub completed_requests: u32,
    pub cancelled_requests: u32,
    pub timed_out_requests: u32,
    pub resource_limit_requests: u32,
    pub failed_requests: u32,
    pub rejected_requests: u32,
    pub total_prompt_tokens: u64,
    pub total_generated_tokens: u64,
    pub total_emission_events: u64,
    pub total_nonempty_pieces: u64,
    pub total_empty_pieces: u64,
    pub session_elapsed_ms: u64,
    pub open_elapsed_ms: u64,
    pub load_elapsed_ms: Option<u64>,
    pub context_elapsed_ms: Option<u64>,
    pub unload_elapsed_ms: Option<u64>,
    pub exhaustion: Option<SessionExhaustion>,
    pub last_error: Option<String>,
    pub peaks: GenerationPeakMetrics,
    pub resource_trend: Vec<SessionResourceSample>,
    pub resource_observations: Vec<GenerationResourceObservation>,
    pub requests: Vec<SessionRequestRecord>,
    pub last_context_reset: Option<SessionContextResetReport>,
    pub last_mapping_release: Option<SessionMappingReleaseReport>,
    pub last_unload_report: Option<ServiceUnloadReport>,
    #[serde(default)]
    pub last_checkpoint_cleanup: Option<SessionCheckpointCleanupReport>,
    #[serde(default)]
    pub execution_configuration: Option<ExecutionConfigurationSummary>,
    #[serde(default)]
    pub execution_policy: Option<crate::execution_policy::ExecutionPolicyReport>,
    #[serde(default)]
    pub hybrid_pipeline: Option<crate::hybrid_pipeline::HybridPipelineReport>,
    #[serde(default)]
    pub performance_summary: SessionPerformanceSummary,
}

pub struct ExecutionSession {
    service: InferenceService,
    policy: ExecutionSessionPolicy,
    capabilities: ExecutionSessionCapabilities,
    state: ExecutionSessionState,
    health: ExecutionSessionHealth,
    exhaustion: Option<SessionExhaustion>,
    last_error: Option<String>,
    session_started: Instant,
    open_elapsed_ms: u64,
    load_elapsed_ms: Option<u64>,
    context_elapsed_ms: Option<u64>,
    unload_elapsed_ms: Option<u64>,
    model_instance_id: Option<u64>,
    context_id: Option<u64>,
    context_create_count: u32,
    context_reset_count: u32,
    attempts: u32,
    accepted_requests: u32,
    completed_requests: u32,
    cancelled_requests: u32,
    timed_out_requests: u32,
    resource_limit_requests: u32,
    failed_requests: u32,
    rejected_requests: u32,
    total_prompt_tokens: u64,
    total_generated_tokens: u64,
    total_emission_events: u64,
    total_nonempty_pieces: u64,
    total_empty_pieces: u64,
    baseline_resource: Option<GenerationResourceSnapshot>,
    baseline_mapping_resident_bytes: Option<u64>,
    peaks: GenerationPeakMetrics,
    resource_trend: Vec<SessionResourceSample>,
    resource_observations: Vec<GenerationResourceObservation>,
    requests: Vec<SessionRequestRecord>,
    last_context_reset: Option<SessionContextResetReport>,
    last_mapping_release: Option<SessionMappingReleaseReport>,
    last_unload_report: Option<ServiceUnloadReport>,
    checkpoint_cache: Option<Arc<NativeKvStateCache>>,
    active_kv_tokens: Option<Vec<u32>>,
    last_checkpoint_cleanup: Option<SessionCheckpointCleanupReport>,
}

fn session_health_for_state(state: ExecutionSessionState) -> ExecutionSessionHealth {
    match state {
        ExecutionSessionState::Unloaded => ExecutionSessionHealth::Unloaded,
        ExecutionSessionState::Ready | ExecutionSessionState::Busy => {
            ExecutionSessionHealth::Healthy
        }
        ExecutionSessionState::NeedsContextReset => ExecutionSessionHealth::NeedsContextReset,
        ExecutionSessionState::Failed => ExecutionSessionHealth::Failed,
        ExecutionSessionState::Exhausted => ExecutionSessionHealth::Exhausted,
        ExecutionSessionState::Terminated => ExecutionSessionHealth::Terminated,
    }
}

fn session_recovery_action(state: ExecutionSessionState) -> SessionRecoveryAction {
    match state {
        ExecutionSessionState::NeedsContextReset => SessionRecoveryAction::ResetContext,
        ExecutionSessionState::Failed | ExecutionSessionState::Terminated => {
            SessionRecoveryAction::UnloadModel
        }
        ExecutionSessionState::Unloaded => SessionRecoveryAction::UnloadModel,
        ExecutionSessionState::Exhausted => SessionRecoveryAction::UnloadModel,
        ExecutionSessionState::Ready | ExecutionSessionState::Busy => SessionRecoveryAction::None,
    }
}

fn session_checkpoint_error(
    code: SessionCheckpointErrorCode,
    detail: impl Into<String>,
) -> SessionCheckpointError {
    SessionCheckpointError {
        code,
        detail: detail.into(),
    }
}

fn map_native_kv_checkpoint_error(error: NativeKvStateError) -> SessionCheckpointError {
    let code = match &error {
        NativeKvStateError::InvalidConfig(_) | NativeKvStateError::Shutdown => {
            SessionCheckpointErrorCode::Unsupported
        }
        NativeKvStateError::UnknownEntry(_) | NativeKvStateError::SizeMismatch { .. } => {
            SessionCheckpointErrorCode::UnknownCheckpoint
        }
        NativeKvStateError::PinnedEntry { .. } | NativeKvStateError::ActiveOperations { .. } => {
            SessionCheckpointErrorCode::PinnedCheckpoint
        }
        NativeKvStateError::CapacityExceeded { .. } => SessionCheckpointErrorCode::CapacityExceeded,
        NativeKvStateError::SnapshotTooLarge { .. } => SessionCheckpointErrorCode::SnapshotTooLarge,
        NativeKvStateError::PrefixTooShort { .. } => SessionCheckpointErrorCode::PrefixTooShort,
        NativeKvStateError::EmptySnapshot => SessionCheckpointErrorCode::EmptySnapshot,
        NativeKvStateError::InsufficientMemory { .. } | NativeKvStateError::Budget(_) => {
            SessionCheckpointErrorCode::BudgetExceeded
        }
        NativeKvStateError::ForgeCore(crate::forgecore::ForgeCoreAdapterError::State(message))
            if message.contains("provider-owned CUDA paged-KV") =>
        {
            SessionCheckpointErrorCode::Unsupported
        }
        NativeKvStateError::ForgeCore(_)
        | NativeKvStateError::LockPoisoned
        | NativeKvStateError::AccountingDrift(_)
        | NativeKvStateError::InjectedFailure(_) => SessionCheckpointErrorCode::NativeStateError,
    };
    session_checkpoint_error(code, error.to_string())
}

fn checkpointable_kv_tokens(report: &BoundedGenerationReport) -> Option<Vec<u32>> {
    if report.outcome != GenerationOutcome::Completed
        || !report.successful
        || report.context_disposition != GenerationContextDisposition::Reusable
    {
        return None;
    }
    let generation = report.generation.as_ref()?;
    let mut tokens = report.prompt_tokens.clone()?;
    if tokens.is_empty() {
        return None;
    }
    let decoded = usize::try_from(report.continuation_tokens_decoded).ok()?;
    let count = decoded.min(generation.token_ids.len());
    tokens.extend_from_slice(&generation.token_ids[..count]);
    Some(tokens)
}

fn checkpoint_context_mismatch(
    checkpoint_id: u64,
    entry_key: &NativeKvContextKey,
    current_key: &NativeKvContextKey,
) -> Option<SessionCheckpointError> {
    if entry_key == current_key {
        None
    } else {
        Some(session_checkpoint_error(
            SessionCheckpointErrorCode::IncompatibleContext,
            format!(
                "checkpoint {} was captured for {} but current context is {}",
                checkpoint_id,
                entry_key.compatibility_summary(),
                current_key.compatibility_summary()
            ),
        ))
    }
}

fn checkpoint_restore_failure_lifecycle(
    service_state: ServiceState,
) -> (ExecutionSessionState, ExecutionSessionHealth) {
    if service_state == ServiceState::Failed {
        (
            ExecutionSessionState::Failed,
            ExecutionSessionHealth::Failed,
        )
    } else {
        (
            ExecutionSessionState::NeedsContextReset,
            ExecutionSessionHealth::NeedsContextReset,
        )
    }
}

/// Aggregate accepted-request timing, throughput, observation-profile and
/// storage/fault counters into a reusable session performance summary.
pub fn summarize_session_performance(
    records: &[SessionRequestRecord],
) -> SessionPerformanceSummary {
    let mut summary = SessionPerformanceSummary::default();
    let mut request_total_samples: Vec<u64> = Vec::new();
    let mut ttft_samples: Vec<u64> = Vec::new();
    let mut decode_samples: Vec<u64> = Vec::new();
    let mut generation_samples: Vec<u64> = Vec::new();
    for record in records {
        summary.requests = summary.requests.saturating_add(1);
        if !record.accepted {
            continue;
        }
        summary.accepted_requests = summary.accepted_requests.saturating_add(1);
        if record.outcome == Some(GenerationOutcome::Completed) {
            summary.completed_requests = summary.completed_requests.saturating_add(1);
        }
        summary.prompt_tokens = summary.prompt_tokens.saturating_add(
            record
                .prompt_tokens
                .as_ref()
                .map_or(0, |tokens| tokens.len() as u64),
        );
        summary.generated_tokens = summary
            .generated_tokens
            .saturating_add(record.sampled_tokens);
        summary.timing_totals.merge(&record.timing_breakdown);
        if record.timing_breakdown.total_request_ns > 0 {
            request_total_samples.push(record.timing_breakdown.total_request_ns);
        }
        if record.prompt_tokens_decoded > 0 || record.prompt_processing_ns > 0 {
            summary
                .prompt_processing
                .observe(record.prompt_processing_ns);
        }
        if let Some(ttft_ns) = record.time_to_first_token_ns {
            summary.time_to_first_token.observe(ttft_ns);
            ttft_samples.push(ttft_ns);
        }
        if let Some(decode_ns) = record.decode_ns {
            summary.decode_phase.observe(decode_ns);
            decode_samples.push(decode_ns);
        }
        if record.total_generation_ns > 0 {
            summary.total_generation.observe(record.total_generation_ns);
            generation_samples.push(record.total_generation_ns);
        }
        if let Some(performance) = record.performance_summary.as_ref() {
            summary
                .inter_token_latency
                .merge(&performance.inter_token_latency);
        }
        summary.storage_read_bytes = summary
            .storage_read_bytes
            .saturating_add(record.storage_read_bytes.unwrap_or(0));
        summary.major_faults = summary
            .major_faults
            .saturating_add(record.major_faults.unwrap_or(0));
        summary.minor_faults = summary
            .minor_faults
            .saturating_add(record.minor_faults.unwrap_or(0));
        match record.observation_profile {
            ObservationProfile::Full => {
                summary.full_observation_requests =
                    summary.full_observation_requests.saturating_add(1);
            }
            ObservationProfile::Performance => {
                summary.performance_observation_requests =
                    summary.performance_observation_requests.saturating_add(1);
            }
        }
    }
    summary.request_total_latency =
        crate::performance::LatencyDistributionSummary::from_samples(request_total_samples);
    summary.time_to_first_token_latency =
        crate::performance::LatencyDistributionSummary::from_samples(ttft_samples);
    summary.decode_latency =
        crate::performance::LatencyDistributionSummary::from_samples(decode_samples);
    summary.generation_latency =
        crate::performance::LatencyDistributionSummary::from_samples(generation_samples);
    summary.finalize_rates();
    summary
}

fn build_session_capabilities(service: &InferenceService) -> ExecutionSessionCapabilities {
    let service_capabilities = service.capabilities();
    let plan = service.plan();
    let architecture = plan
        .architecture
        .as_ref()
        .and_then(|metadata| metadata.architecture.clone());
    let general_inference_supported = architecture
        .as_deref()
        .map(crate::support::ensure_forgecore_inference_supported)
        .transpose()
        .is_ok();
    let hybrid_state = plan
        .architecture
        .as_ref()
        .and_then(|metadata| {
            crate::kv_intel::architecture::HybridStateLayout::from_architecture(metadata)
                .ok()
                .flatten()
        })
        .is_some();
    let prefix_reuse_configured = service.prefix_reuse_enabled();
    let (prefix_supported, reason, evidence_source) = if hybrid_state {
        (
            false,
            "architecture declares non-KV recurrent/indexer state; native partial KV trim is not guaranteed by the provider contract (observed refused on NemoChonk target)".to_string(),
            "architecture HybridStateLayout + target/provider observation".to_string(),
        )
    } else if !prefix_reuse_configured {
        (
            false,
            "service prefix reuse is disabled; full KV reset per request is used".to_string(),
            "service configuration".to_string(),
        )
    } else {
        (
            true,
            "service prefix reuse is enabled for an architecture without declared non-KV state; dense CPU fixture validates prefix reuse".to_string(),
            "service configuration + fixture validation".to_string(),
        )
    };
    let context_reuse = SessionContextReuseCapability {
        mode: if prefix_supported {
            SessionContextReuseMode::PrefixKvReuseSupported
        } else {
            SessionContextReuseMode::FullKvResetOnly
        },
        full_kv_reset_supported: true,
        prefix_kv_reuse_supported: prefix_supported,
        prefix_reuse_configured,
        reason,
        evidence_source,
    };
    ExecutionSessionCapabilities {
        architecture,
        model_fingerprint: plan.model_fingerprint.clone(),
        model_path: plan.model_path.clone(),
        bounded_cpu_inference_supported: service_capabilities.bounded_cpu_inference_supported,
        general_inference_supported,
        streaming_supported: service_capabilities.streaming,
        cooperative_cancellation_supported: service_capabilities.cooperative_cancellation,
        tokenizer_contract: service_capabilities.tokenizer_contract.clone(),
        provider_tokenizer: service.provider_tokenizer_info().cloned(),
        context_reuse,
        supports_fresh_context_reconstruction: true,
        supports_context_reset_after_failure: true,
    }
}

fn observation_mapping_rss(observation: &GenerationResourceObservation) -> Option<u64> {
    observation
        .mapping_residency
        .as_ref()
        .map(|mapping| mapping.rss_bytes)
}

fn absolute_resource_limits(limits: &GenerationResourceLimits) -> GenerationResourceLimits {
    GenerationResourceLimits {
        min_host_available_bytes: limits.min_host_available_bytes,
        max_anonymous_bytes: limits.max_anonymous_bytes,
        max_anonymous_growth_bytes: None,
        max_file_backed_resident_bytes: limits.max_file_backed_resident_bytes,
        max_file_backed_growth_bytes: None,
    }
}

fn resource_sample_from_observation(
    sequence: u32,
    successful: bool,
    observation: &GenerationResourceObservation,
    native: Option<(Option<u64>, Option<u64>, Option<u64>)>,
) -> SessionResourceSample {
    let resource = &observation.resource;
    let mapping = observation.mapping_residency.as_ref();
    SessionResourceSample {
        sequence,
        successful,
        host_mem_available_bytes: resource.host_mem_available_bytes,
        process_rss_bytes: resource.process_vm_rss_bytes,
        process_anonymous_rss_bytes: resource.process_rss_anon_bytes,
        process_anonymous_footprint_bytes: resource.anonymous_footprint_bytes(),
        process_swap_bytes: resource.process_swap_bytes,
        process_file_backed_rss_bytes: resource.process_rss_file_bytes,
        process_pss_bytes: resource.process_pss_bytes,
        mapping_resident_bytes: mapping.map(|mapping| mapping.rss_bytes),
        mapping_pss_bytes: mapping.map(|mapping| mapping.pss_bytes),
        native_model_bytes: native.and_then(|value| value.0),
        native_context_bytes: native.and_then(|value| value.1),
        native_compute_bytes: native.and_then(|value| value.2),
    }
}

impl ExecutionSession {
    /// Open a loaded model and ready context inside a new execution session.
    ///
    /// Policy/capability validation happens before model loading where
    /// possible. A failure is retained in session state/error and observed
    /// through `snapshot()`; the caller should still call `unload()` to capture
    /// cleanup. `state() == Ready` indicates successful opening.
    pub fn open(service: InferenceService, policy: ExecutionSessionPolicy) -> Self {
        let session_started = Instant::now();
        let capabilities = build_session_capabilities(&service);
        let mut resource_observations = Vec::new();
        let initial_observation = service.generation_resource_observation("before_load", false);
        resource_observations.push(initial_observation.clone());
        let mut session = Self {
            service,
            policy,
            capabilities,
            state: ExecutionSessionState::Unloaded,
            health: ExecutionSessionHealth::Unloaded,
            exhaustion: None,
            last_error: None,
            session_started,
            open_elapsed_ms: 0,
            load_elapsed_ms: None,
            context_elapsed_ms: None,
            unload_elapsed_ms: None,
            model_instance_id: None,
            context_id: None,
            context_create_count: 0,
            context_reset_count: 0,
            attempts: 0,
            accepted_requests: 0,
            completed_requests: 0,
            cancelled_requests: 0,
            timed_out_requests: 0,
            resource_limit_requests: 0,
            failed_requests: 0,
            rejected_requests: 0,
            total_prompt_tokens: 0,
            total_generated_tokens: 0,
            total_emission_events: 0,
            total_nonempty_pieces: 0,
            total_empty_pieces: 0,
            baseline_resource: None,
            baseline_mapping_resident_bytes: None,
            peaks: GenerationPeakMetrics::default(),
            resource_trend: Vec::new(),
            resource_observations,
            requests: Vec::new(),
            last_context_reset: None,
            last_mapping_release: None,
            last_unload_report: None,
            checkpoint_cache: None,
            active_kv_tokens: None,
            last_checkpoint_cleanup: None,
        };
        if let Err(error) = session.policy.validate() {
            session.fail_open(format!("invalid session policy: {error}"));
            return session;
        }
        if session.policy.context_reuse == SessionContextReusePolicy::AllowPrefixReuse
            && !session.capabilities.context_reuse.prefix_kv_reuse_supported
        {
            session.fail_open(format!(
                "session policy allow_prefix_reuse is unsupported: {}",
                session.capabilities.context_reuse.reason
            ));
            return session;
        }
        let absolute_limits = absolute_resource_limits(&session.policy.resource_limits);
        if let Err(breach) = check_generation_resource_limits(
            &GenerationResourceSnapshot::default(),
            None,
            &initial_observation.resource,
            observation_mapping_rss(&initial_observation),
            &absolute_limits,
            "session_before_load",
        ) {
            session.fail_open(format!(
                "session resource policy rejected open: {}",
                breach.detail
            ));
            return session;
        }
        let checkpoint_config = session.policy.checkpoint_cache.clone();
        if let Some(config) = checkpoint_config {
            let initialized = SharedMemoryBudget::new(config.max_bytes)
                .map_err(|error| format!("session checkpoint cache budget failed: {error}"))
                .and_then(|budget| {
                    NativeKvStateCache::new(config, Arc::new(budget))
                        .map_err(|error| format!("session checkpoint cache failed: {error}"))
                });
            match initialized {
                Ok(cache) => session.checkpoint_cache = Some(Arc::new(cache)),
                Err(error) => {
                    session.fail_open(error);
                    return session;
                }
            }
        }
        if session.service.state() == ServiceState::Ready {
            let existing_context = session
                .service
                .generation_resource_observation("after_context_existing", true);
            session.resource_observations.push(existing_context.clone());
            session.baseline_mapping_resident_bytes = observation_mapping_rss(&existing_context);
            session.baseline_resource = Some(existing_context.resource.clone());
            if let Err(breach) = check_generation_resource_limits(
                &GenerationResourceSnapshot::default(),
                None,
                &existing_context.resource,
                observation_mapping_rss(&existing_context),
                &absolute_limits,
                "session_existing_context",
            ) {
                session.fail_open(format!(
                    "session resource policy breached on existing context: {}",
                    breach.detail
                ));
                return session;
            }
            let status = session.service.status();
            session.model_instance_id = status.model_instance_id;
            session.context_id = status.context_id;
            session.context_create_count = 1;
            session.capabilities.provider_tokenizer =
                session.service.provider_tokenizer_info().cloned();
            session.state = ExecutionSessionState::Ready;
            session.health = ExecutionSessionHealth::Healthy;
            session.open_elapsed_ms = u64::try_from(
                Instant::now()
                    .duration_since(session.session_started)
                    .as_millis(),
            )
            .unwrap_or(u64::MAX);
            return session;
        }
        let load_started = Instant::now();
        if let Err(error) = session.service.load() {
            session.load_elapsed_ms =
                Some(u64::try_from(load_started.elapsed().as_millis()).unwrap_or(u64::MAX));
            session.resource_observations.push(
                session
                    .service
                    .generation_resource_observation("after_load_error", false),
            );
            session.fail_open(format!("model load failed: {error}"));
            return session;
        }
        session.load_elapsed_ms =
            Some(u64::try_from(load_started.elapsed().as_millis()).unwrap_or(u64::MAX));
        let after_load = session
            .service
            .generation_resource_observation("after_load", true);
        session.resource_observations.push(after_load.clone());
        if let Err(breach) = check_generation_resource_limits(
            &GenerationResourceSnapshot::default(),
            None,
            &after_load.resource,
            observation_mapping_rss(&after_load),
            &absolute_limits,
            "session_after_load",
        ) {
            session.fail_open(format!(
                "session resource policy breached after load: {}",
                breach.detail
            ));
            return session;
        }
        let context_started = Instant::now();
        if let Err(error) = session.service.create_session() {
            session.context_elapsed_ms =
                Some(u64::try_from(context_started.elapsed().as_millis()).unwrap_or(u64::MAX));
            session.resource_observations.push(
                session
                    .service
                    .generation_resource_observation("after_context_error", false),
            );
            let service_state = session.service.state();
            session.state = match service_state {
                ServiceState::Terminated => ExecutionSessionState::Terminated,
                ServiceState::Failed => ExecutionSessionState::Failed,
                _ => ExecutionSessionState::Failed,
            };
            session.health = session_health_for_state(session.state);
            session.last_error = Some(format!("context construction failed: {error}"));
            session.open_elapsed_ms = u64::try_from(
                Instant::now()
                    .duration_since(session.session_started)
                    .as_millis(),
            )
            .unwrap_or(u64::MAX);
            return session;
        }
        session.context_elapsed_ms =
            Some(u64::try_from(context_started.elapsed().as_millis()).unwrap_or(u64::MAX));
        let after_context = session
            .service
            .generation_resource_observation("after_context", true);
        session.resource_observations.push(after_context.clone());
        session.baseline_mapping_resident_bytes = observation_mapping_rss(&after_context);
        session.baseline_resource = Some(after_context.resource.clone());
        if let Err(breach) = check_generation_resource_limits(
            &GenerationResourceSnapshot::default(),
            None,
            &after_context.resource,
            observation_mapping_rss(&after_context),
            &absolute_limits,
            "session_after_context",
        ) {
            session.fail_open(format!(
                "session resource policy breached after context creation: {}",
                breach.detail
            ));
            return session;
        }
        let status = session.service.status();
        session.model_instance_id = status.model_instance_id;
        session.context_id = status.context_id;
        session.context_create_count = 1;
        session.capabilities.provider_tokenizer =
            session.service.provider_tokenizer_info().cloned();
        session.state = ExecutionSessionState::Ready;
        session.health = ExecutionSessionHealth::Healthy;
        session.open_elapsed_ms = u64::try_from(
            Instant::now()
                .duration_since(session.session_started)
                .as_millis(),
        )
        .unwrap_or(u64::MAX);
        session
    }

    fn fail_open(&mut self, error: String) {
        self.state = ExecutionSessionState::Failed;
        self.health = ExecutionSessionHealth::Failed;
        self.last_error = Some(error);
        self.open_elapsed_ms = u64::try_from(
            Instant::now()
                .duration_since(self.session_started)
                .as_millis(),
        )
        .unwrap_or(u64::MAX);
    }

    pub fn state(&self) -> ExecutionSessionState {
        self.state
    }

    pub fn health(&self) -> ExecutionSessionHealth {
        self.health
    }

    pub fn capabilities(&self) -> &ExecutionSessionCapabilities {
        &self.capabilities
    }

    pub fn policy(&self) -> &ExecutionSessionPolicy {
        &self.policy
    }

    pub fn service(&self) -> &InferenceService {
        &self.service
    }

    /// Consume the session and return ownership of its inference service.
    ///
    /// This performs no implicit unload or cleanup; callers that end a session
    /// must invoke [`Self::unload`] first when they require explicit provider
    /// cleanup and an unload report. Used by transports that return the service
    /// to direct mode after an explicit session completion/cancellation.
    pub fn into_service(self) -> InferenceService {
        self.service
    }

    /// Current configured/remaining session budget status. Read-only: it never
    /// clears exhaustion or mutates counters.
    pub fn budget_status(&self) -> ExecutionSessionBudgetStatus {
        let session_elapsed_ms =
            u64::try_from(self.session_started.elapsed().as_millis()).unwrap_or(u64::MAX);
        ExecutionSessionBudgetStatus {
            max_requests: self.policy.max_requests,
            accepted_requests: self.accepted_requests,
            remaining_requests: self
                .policy
                .max_requests
                .saturating_sub(self.accepted_requests),
            attempts: self.attempts,
            rejected_requests: self.rejected_requests,
            max_total_generated_tokens: self.policy.max_total_generated_tokens,
            total_generated_tokens: self.total_generated_tokens,
            remaining_generated_tokens: self
                .policy
                .max_total_generated_tokens
                .map(|limit| limit.saturating_sub(self.total_generated_tokens)),
            max_session_duration_ms: self.policy.max_session_duration_ms,
            session_elapsed_ms,
            remaining_session_duration_ms: self
                .policy
                .max_session_duration_ms
                .map(|limit| limit.saturating_sub(session_elapsed_ms)),
            resource_limits: self.policy.resource_limits.clone(),
            state: self.state,
            exhausted: self.exhaustion.is_some() || self.state == ExecutionSessionState::Exhausted,
            exhaustion: self.exhaustion.clone(),
        }
    }

    /// Current requested-versus-effective execution configuration summary.
    pub fn execution_configuration(&self) -> ExecutionConfigurationSummary {
        self.service.execution_configuration()
    }

    /// Aggregated performance summary over recorded requests.
    pub fn performance_summary(&self) -> SessionPerformanceSummary {
        summarize_session_performance(&self.requests)
    }

    #[allow(clippy::result_large_err)]
    pub fn encode_prompt_ids(&self, prompt: &str) -> Result<Vec<u32>, ServiceError> {
        self.service.encode_prompt_ids(prompt)
    }

    #[allow(clippy::result_large_err)]
    pub fn decode_token_ids_with_provider_tokenizer(
        &self,
        tokens: &[u32],
    ) -> Result<String, ServiceError> {
        self.service
            .decode_token_ids_with_provider_tokenizer(tokens)
    }

    fn sync_service_binding(&mut self) -> Result<(), SessionRequestRejection> {
        let service_state = self.service.state();
        let status = self.service.status();
        if service_state != ServiceState::Ready {
            let previous = self.state;
            let mapped = match service_state {
                ServiceState::Empty => ExecutionSessionState::Unloaded,
                ServiceState::ModelLoaded => ExecutionSessionState::NeedsContextReset,
                ServiceState::Ready => ExecutionSessionState::Ready,
                ServiceState::Generating => ExecutionSessionState::Busy,
                ServiceState::Failed => ExecutionSessionState::NeedsContextReset,
                ServiceState::Terminated => ExecutionSessionState::Terminated,
            };
            self.state = mapped;
            self.health = session_health_for_state(mapped);
            let detail = format!(
                "stale service binding: session expected Ready but service state is {:?} (session state was {:?})",
                service_state, previous
            );
            self.last_error = Some(detail.clone());
            let code = match mapped {
                ExecutionSessionState::NeedsContextReset => {
                    SessionRequestRejectionCode::NeedsContextReset
                }
                ExecutionSessionState::Terminated => SessionRequestRejectionCode::Terminated,
                ExecutionSessionState::Failed => SessionRequestRejectionCode::Failed,
                _ => SessionRequestRejectionCode::StaleServiceBinding,
            };
            return Err(SessionRequestRejection {
                code,
                detail,
                state: self.state,
            });
        }
        let model_mismatch = self
            .model_instance_id
            .zip(status.model_instance_id)
            .is_some_and(|(expected, actual)| expected != actual)
            || (self.model_instance_id.is_some() && status.model_instance_id.is_none());
        let context_mismatch = self
            .context_id
            .zip(status.context_id)
            .is_some_and(|(expected, actual)| expected != actual)
            || (self.context_id.is_some() && status.context_id.is_none());
        if model_mismatch || context_mismatch {
            let detail = format!(
                "stale service binding: expected model/context {}/{:?}, observed {}/{:?}",
                self.model_instance_id
                    .map_or("none".to_string(), |id| id.to_string()),
                self.context_id,
                status
                    .model_instance_id
                    .map_or("none".to_string(), |id| id.to_string()),
                status.context_id
            );
            self.state = ExecutionSessionState::NeedsContextReset;
            self.health = ExecutionSessionHealth::NeedsContextReset;
            self.last_error = Some(detail.clone());
            return Err(SessionRequestRejection {
                code: SessionRequestRejectionCode::StaleServiceBinding,
                detail,
                state: self.state,
            });
        }
        Ok(())
    }

    fn explode_exhausted(&mut self, reason: SessionExhaustionReason, detail: String) {
        self.state = ExecutionSessionState::Exhausted;
        self.health = ExecutionSessionHealth::Exhausted;
        self.exhaustion = Some(SessionExhaustion { reason, detail });
    }

    fn record_rejection(
        &mut self,
        sequence: u32,
        request: &BoundedGenerationRequest,
        rejection: SessionRequestRejection,
        elapsed_ms: u64,
    ) -> SessionRequestOutcome {
        self.rejected_requests = self.rejected_requests.saturating_add(1);
        let record = SessionRequestRecord {
            sequence,
            input_mode: if request.is_text_prompt() {
                "text_prompt_streaming".to_string()
            } else {
                "explicit_tokens".to_string()
            },
            requested_context_reuse: request.context_reuse,
            effective_context_reuse: None,
            requested_seed: request.seed,
            context_instance: self.context_create_count,
            accepted: false,
            rejection: Some(rejection.clone()),
            outcome: None,
            stop_reason: None,
            successful: false,
            sampled_tokens: 0,
            emission_summary: None,
            token_ids: Vec::new(),
            text: String::new(),
            prompt_tokens: None,
            prompt_tokens_decoded: 0,
            continuation_tokens_decoded: 0,
            prefix_reused_tokens: 0,
            prefix_trim_fallback: false,
            prompt_processing_ns: 0,
            time_to_first_token_ns: None,
            decode_ns: None,
            total_generation_ns: 0,
            elapsed_ms,
            peaks: GenerationPeakMetrics::default(),
            warnings: Vec::new(),
            observation_errors: Vec::new(),
            error: Some(rejection.detail.clone()),
            context_disposition: Some(GenerationContextDisposition::Unchanged),
            state_after: self.state,
            health_after: self.health,
            observation_profile: request.observation_profile,
            timing_breakdown: GenerationTimingBreakdown::default(),
            performance_summary: None,
            storage_read_bytes: None,
            major_faults: None,
            minor_faults: None,
        };
        self.requests.push(record.clone());
        SessionRequestOutcome {
            sequence,
            accepted: false,
            rejection: Some(rejection),
            bounded: None,
            record,
            state_after: self.state,
            health_after: self.health,
            session_elapsed_ms: u64::try_from(self.session_started.elapsed().as_millis())
                .unwrap_or(u64::MAX),
        }
    }

    /// Execute one bounded request under session admission, budgets, context
    /// reuse policy and health rules. Every attempt (accepted or rejected) is
    /// represented in the returned outcome and session history.
    pub fn execute_bounded<F>(
        &mut self,
        request: BoundedGenerationRequest,
        cancel: &AtomicBool,
        sink: F,
    ) -> SessionRequestOutcome
    where
        F: FnMut(&str) -> Result<(), String>,
    {
        let started = Instant::now();
        self.attempts = self.attempts.saturating_add(1);
        let sequence = self.attempts;
        let elapsed = || u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        if self.state != ExecutionSessionState::Ready {
            let code = match self.state {
                ExecutionSessionState::NeedsContextReset => {
                    SessionRequestRejectionCode::NeedsContextReset
                }
                ExecutionSessionState::Failed => SessionRequestRejectionCode::Failed,
                ExecutionSessionState::Terminated => SessionRequestRejectionCode::Terminated,
                ExecutionSessionState::Exhausted => SessionRequestRejectionCode::Exhausted,
                _ => SessionRequestRejectionCode::NotReady,
            };
            let detail = match self.state {
                ExecutionSessionState::Exhausted => self
                    .exhaustion
                    .as_ref()
                    .map(|exhaustion| exhaustion.detail.clone())
                    .unwrap_or_else(|| "session is exhausted".to_string()),
                state => format!("session state {state:?} does not admit new requests"),
            };
            let rejection = SessionRequestRejection {
                code,
                detail,
                state: self.state,
            };
            return self.record_rejection(sequence, &request, rejection, elapsed());
        }
        if let Err(rejection) = self.sync_service_binding() {
            return self.record_rejection(sequence, &request, rejection, elapsed());
        }
        if self.accepted_requests >= self.policy.max_requests {
            let detail = format!("session request limit {} reached", self.policy.max_requests);
            self.explode_exhausted(SessionExhaustionReason::RequestLimit, detail.clone());
            let rejection = SessionRequestRejection {
                code: SessionRequestRejectionCode::Exhausted,
                detail,
                state: self.state,
            };
            return self.record_rejection(sequence, &request, rejection, elapsed());
        }
        if let Some(limit) = self.policy.max_total_generated_tokens {
            if self.total_generated_tokens >= limit {
                let detail = format!(
                    "session token budget {limit} exhausted (already generated {})",
                    self.total_generated_tokens
                );
                self.explode_exhausted(SessionExhaustionReason::TokenBudget, detail.clone());
                let rejection = SessionRequestRejection {
                    code: SessionRequestRejectionCode::Exhausted,
                    detail,
                    state: self.state,
                };
                return self.record_rejection(sequence, &request, rejection, elapsed());
            }
            if self
                .total_generated_tokens
                .saturating_add(u64::from(request.max_generated_tokens))
                > limit
            {
                let remaining = limit.saturating_sub(self.total_generated_tokens);
                let detail = format!(
                    "request max_generated_tokens {} exceeds remaining session token budget {remaining}",
                    request.max_generated_tokens
                );
                let rejection = SessionRequestRejection {
                    code: SessionRequestRejectionCode::TokenBudget,
                    detail,
                    state: self.state,
                };
                return self.record_rejection(sequence, &request, rejection, elapsed());
            }
        }
        if let Some(limit_ms) = self.policy.max_session_duration_ms {
            let elapsed_ms =
                u64::try_from(self.session_started.elapsed().as_millis()).unwrap_or(u64::MAX);
            if elapsed_ms >= limit_ms {
                let detail = format!(
                    "session duration limit {limit_ms} ms reached (elapsed {elapsed_ms} ms)"
                );
                self.explode_exhausted(SessionExhaustionReason::TimeLimit, detail.clone());
                let rejection = SessionRequestRejection {
                    code: SessionRequestRejectionCode::Exhausted,
                    detail,
                    state: self.state,
                };
                return self.record_rejection(sequence, &request, rejection, elapsed());
            }
        }
        let requested_reuse = request.context_reuse;
        if requested_reuse == ContextReusePolicy::PrefixReuse {
            if !self.capabilities.context_reuse.prefix_kv_reuse_supported {
                let detail = format!(
                    "prefix KV reuse is unsupported: {}",
                    self.capabilities.context_reuse.reason
                );
                let rejection = SessionRequestRejection {
                    code: SessionRequestRejectionCode::UnsupportedContextReuse,
                    detail,
                    state: self.state,
                };
                return self.record_rejection(sequence, &request, rejection, elapsed());
            }
            if self.policy.context_reuse == SessionContextReusePolicy::FullKvResetPerRequest {
                let detail = "session policy requires full KV reset per request; prefix reuse request rejected"
                    .to_string();
                let rejection = SessionRequestRejection {
                    code: SessionRequestRejectionCode::UnsupportedContextReuse,
                    detail,
                    state: self.state,
                };
                return self.record_rejection(sequence, &request, rejection, elapsed());
            }
        }
        if requested_reuse != ContextReusePolicy::FullKvReset
            && !self.capabilities.context_reuse.prefix_kv_reuse_supported
            && requested_reuse == ContextReusePolicy::ServiceDefault
        {
            // ServiceDefault on a context-reuse-limited model resolves to the
            // safe full reset instead of attempting an unsupported trim.
        }
        let mut effective_request = request.clone();
        effective_request.context_reuse = match (self.policy.context_reuse, requested_reuse) {
            (SessionContextReusePolicy::FullKvResetPerRequest, _) => {
                ContextReusePolicy::FullKvReset
            }
            (SessionContextReusePolicy::AllowPrefixReuse, ContextReusePolicy::ServiceDefault) => {
                if self.capabilities.context_reuse.prefix_kv_reuse_supported {
                    ContextReusePolicy::ServiceDefault
                } else {
                    ContextReusePolicy::FullKvReset
                }
            }
            (SessionContextReusePolicy::AllowPrefixReuse, other) => other,
        };
        let before_stage = format!("before_request_{sequence}");
        let before_observation = self
            .service
            .generation_resource_observation(&before_stage, false);
        let before_mapping_rss = observation_mapping_rss(&before_observation);
        let baseline_resource = self.baseline_resource.clone().unwrap_or_default();
        if let Err(breach) = check_generation_resource_limits(
            &baseline_resource,
            self.baseline_mapping_resident_bytes,
            &before_observation.resource,
            before_mapping_rss,
            &self.policy.resource_limits,
            &before_stage,
        ) {
            self.resource_observations.push(before_observation);
            let detail = breach.detail.clone();
            self.last_error = Some(detail.clone());
            self.explode_exhausted(SessionExhaustionReason::ResourceLimit, detail.clone());
            let rejection = SessionRequestRejection {
                code: SessionRequestRejectionCode::ResourceLimit,
                detail,
                state: self.state,
            };
            return self.record_rejection(sequence, &request, rejection, elapsed());
        }
        self.resource_observations.push(before_observation);
        self.state = ExecutionSessionState::Busy;
        self.health = ExecutionSessionHealth::Healthy;
        let bounded = self
            .service
            .generate_bounded(&effective_request, cancel, sink);
        self.active_kv_tokens = checkpointable_kv_tokens(&bounded);
        let after_stage = format!("after_request_{sequence}");
        let after_observation = self
            .service
            .generation_resource_observation(&after_stage, false);
        let after_mapping_rss = observation_mapping_rss(&after_observation);
        self.resource_observations.push(after_observation.clone());

        let mut state_after = match self.service.state() {
            ServiceState::Terminated => ExecutionSessionState::Terminated,
            ServiceState::Failed => ExecutionSessionState::NeedsContextReset,
            ServiceState::Ready => ExecutionSessionState::Ready,
            ServiceState::Generating => ExecutionSessionState::Busy,
            ServiceState::ModelLoaded => ExecutionSessionState::NeedsContextReset,
            ServiceState::Empty => ExecutionSessionState::Unloaded,
        };
        if matches!(
            bounded.context_disposition,
            GenerationContextDisposition::ServiceFailed
                | GenerationContextDisposition::ResetRequired
        ) && !matches!(
            state_after,
            ExecutionSessionState::Terminated | ExecutionSessionState::Unloaded
        ) {
            state_after = ExecutionSessionState::NeedsContextReset;
        }
        self.state = state_after;
        self.health = session_health_for_state(state_after);

        let (sampled_tokens, token_ids, text) =
            if let Some(generation) = bounded.generation.as_ref() {
                (
                    generation.stats.generated_tokens,
                    generation.token_ids.clone(),
                    generation.text.clone(),
                )
            } else {
                (
                    bounded.partial_token_ids.len() as u64,
                    bounded.partial_token_ids.clone(),
                    bounded.partial_text.clone().unwrap_or_default(),
                )
            };
        self.accepted_requests = self.accepted_requests.saturating_add(1);
        self.total_generated_tokens = self.total_generated_tokens.saturating_add(sampled_tokens);
        let prompt_tokens = bounded.prompt_tokens.clone().unwrap_or_default();
        self.total_prompt_tokens = self
            .total_prompt_tokens
            .saturating_add(prompt_tokens.len() as u64);
        self.total_emission_events = self
            .total_emission_events
            .saturating_add(u64::from(bounded.emission_summary.emission_events));
        self.total_nonempty_pieces = self
            .total_nonempty_pieces
            .saturating_add(u64::from(bounded.emission_summary.nonempty_pieces));
        self.total_empty_pieces = self
            .total_empty_pieces
            .saturating_add(u64::from(bounded.emission_summary.empty_pieces));
        match bounded.outcome {
            GenerationOutcome::Completed => {
                self.completed_requests = self.completed_requests.saturating_add(1)
            }
            GenerationOutcome::Cancelled => {
                self.cancelled_requests = self.cancelled_requests.saturating_add(1)
            }
            GenerationOutcome::TimedOut => {
                self.timed_out_requests = self.timed_out_requests.saturating_add(1)
            }
            GenerationOutcome::ResourceLimit => {
                self.resource_limit_requests = self.resource_limit_requests.saturating_add(1)
            }
            GenerationOutcome::Failed => {
                self.failed_requests = self.failed_requests.saturating_add(1)
            }
        }
        self.peaks.merge(&bounded.peaks);
        if let Some(base) = self
            .baseline_resource
            .as_ref()
            .and_then(GenerationResourceSnapshot::anonymous_footprint_bytes)
        {
            self.peaks.baseline_anonymous_footprint_bytes = Some(base);
            if let Some(peak) = self.peaks.peak_anonymous_footprint_bytes {
                self.peaks.anonymous_growth_bytes = Some(peak.saturating_sub(base));
            }
        }
        if let (Some(base), Some(peak)) = (
            self.baseline_mapping_resident_bytes,
            self.peaks.peak_mapping_resident_bytes,
        ) {
            self.peaks.file_backed_resident_growth_bytes = Some(peak.saturating_sub(base));
        }
        let native = Some((
            bounded.peaks.peak_native_model_bytes,
            bounded.peaks.peak_native_context_bytes,
            bounded.peaks.peak_native_compute_bytes,
        ));
        self.resource_trend.push(resource_sample_from_observation(
            sequence,
            bounded.successful,
            &after_observation,
            native,
        ));

        if self.state == ExecutionSessionState::Ready {
            if self.accepted_requests >= self.policy.max_requests {
                self.explode_exhausted(
                    SessionExhaustionReason::RequestLimit,
                    format!("session request limit {} reached", self.policy.max_requests),
                );
            } else if let Some(limit) = self.policy.max_total_generated_tokens {
                if self.total_generated_tokens >= limit {
                    self.explode_exhausted(
                        SessionExhaustionReason::TokenBudget,
                        format!(
                            "session token budget {limit} reached (generated {})",
                            self.total_generated_tokens
                        ),
                    );
                }
            }
            if self.state == ExecutionSessionState::Ready {
                if let Some(limit_ms) = self.policy.max_session_duration_ms {
                    let elapsed_ms = u64::try_from(self.session_started.elapsed().as_millis())
                        .unwrap_or(u64::MAX);
                    if elapsed_ms >= limit_ms {
                        self.explode_exhausted(
                            SessionExhaustionReason::TimeLimit,
                            format!(
                                "session duration limit {limit_ms} ms reached (elapsed {elapsed_ms} ms)"
                            ),
                        );
                    }
                }
            }
            if self.state == ExecutionSessionState::Ready {
                if let Err(breach) = check_generation_resource_limits(
                    &baseline_resource,
                    self.baseline_mapping_resident_bytes,
                    &after_observation.resource,
                    after_mapping_rss,
                    &self.policy.resource_limits,
                    &after_stage,
                ) {
                    self.last_error = Some(breach.detail.clone());
                    self.explode_exhausted(SessionExhaustionReason::ResourceLimit, breach.detail);
                }
            }
        }

        let stop_reason = Some(bounded.stop_reason);
        let generation = bounded.generation.as_ref();
        let generation_stats = generation.map(|generation| &generation.stats);
        let record = SessionRequestRecord {
            sequence,
            input_mode: bounded.input_mode.clone(),
            requested_context_reuse: requested_reuse,
            effective_context_reuse: Some(effective_request.context_reuse),
            requested_seed: request.seed,
            context_instance: self.context_create_count,
            accepted: true,
            rejection: None,
            outcome: Some(bounded.outcome),
            stop_reason,
            successful: bounded.successful,
            sampled_tokens,
            emission_summary: Some(bounded.emission_summary.clone()),
            token_ids,
            text,
            prompt_tokens: Some(prompt_tokens),
            prompt_tokens_decoded: bounded.prompt_tokens_decoded,
            continuation_tokens_decoded: bounded.continuation_tokens_decoded,
            prefix_reused_tokens: bounded.prefix_reused_tokens,
            prefix_trim_fallback: bounded.prefix_trim_fallback,
            prompt_processing_ns: generation
                .map_or(0, |generation| generation.stats.prompt_processing_ns),
            time_to_first_token_ns: generation
                .and_then(|generation| generation.stats.time_to_first_token_ns),
            decode_ns: generation.and_then(|generation| generation.stats.decode_ns),
            total_generation_ns: generation
                .map_or(0, |generation| generation.stats.total_generation_ns),
            elapsed_ms: elapsed(),
            peaks: bounded.peaks.clone(),
            warnings: bounded.warnings.clone(),
            observation_errors: bounded.observation_errors.clone(),
            error: bounded.error.clone(),
            context_disposition: Some(bounded.context_disposition),
            state_after: self.state,
            health_after: self.health,
            observation_profile: bounded.observation_profile,
            timing_breakdown: bounded.timing_breakdown.clone(),
            performance_summary: Some(bounded.performance_summary.clone()),
            storage_read_bytes: generation_stats.and_then(|stats| stats.storage_read_bytes),
            major_faults: generation_stats.and_then(|stats| stats.major_faults),
            minor_faults: generation_stats.and_then(|stats| stats.minor_faults),
        };
        self.requests.push(record.clone());
        SessionRequestOutcome {
            sequence,
            accepted: true,
            rejection: None,
            bounded: Some(bounded),
            record,
            state_after: self.state,
            health_after: self.health,
            session_elapsed_ms: u64::try_from(self.session_started.elapsed().as_millis())
                .unwrap_or(u64::MAX),
        }
    }

    /// Reconstruct a fresh context (or recover a failed context when needed).
    /// Allowed from `Ready` or `NeedsContextReset`; refused in terminal,
    /// exhausted or unloaded states so exhaustion/unload remain explicit.
    pub fn reset_context(&mut self) -> SessionContextResetReport {
        let previous_state = self.state;
        let started = Instant::now();
        let status_before = self.service.status();
        let context_id_before = status_before.context_id;
        let mut report = SessionContextResetReport {
            schema_version: EXECUTION_SESSION_SCHEMA_VERSION,
            success: false,
            previous_state,
            state_after: self.state,
            health_after: self.health,
            used_failed_context_recovery: false,
            context_id_before,
            context_id_after: context_id_before,
            elapsed_ms: 0,
            error: None,
        };
        if !matches!(
            self.state,
            ExecutionSessionState::Ready | ExecutionSessionState::NeedsContextReset
        ) {
            report.error = Some(format!(
                "context reset is not allowed in session state {:?}",
                self.state
            ));
            report.elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            self.last_context_reset = Some(report.clone());
            return report;
        }
        let service_state = self.service.state();
        self.active_kv_tokens = None;
        let result = if self.state == ExecutionSessionState::NeedsContextReset
            || service_state == ServiceState::Failed
        {
            report.used_failed_context_recovery = true;
            self.service.recover_failed_context()
        } else {
            self.service.create_session()
        };
        match result {
            Ok(()) => {
                let status = self.service.status();
                self.model_instance_id = status.model_instance_id;
                self.context_id = status.context_id;
                self.context_create_count = self.context_create_count.saturating_add(1);
                if report.used_failed_context_recovery {
                    self.context_reset_count = self.context_reset_count.saturating_add(1);
                }
                let observation = self
                    .service
                    .generation_resource_observation("after_reset_context", false);
                self.resource_observations.push(observation);
                self.state = ExecutionSessionState::Ready;
                self.health = ExecutionSessionHealth::Healthy;
                self.last_error = None;
                report.success = true;
                report.context_id_after = status.context_id;
                report.state_after = self.state;
                report.health_after = self.health;
            }
            Err(error) => {
                let service_state = self.service.state();
                self.state = match service_state {
                    ServiceState::Terminated => ExecutionSessionState::Terminated,
                    ServiceState::Failed => ExecutionSessionState::Failed,
                    _ => ExecutionSessionState::NeedsContextReset,
                };
                self.health = session_health_for_state(self.state);
                let message = format!("context reset failed: {error}");
                self.last_error = Some(message.clone());
                report.error = Some(message);
                report.state_after = self.state;
                report.health_after = self.health;
            }
        }
        report.elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.last_context_reset = Some(report.clone());
        report
    }

    /// Release resident clean file-backed mapping pages through the provider
    /// safe operation. Only allowed while Ready; provider failure transitions
    /// the session to `NeedsContextReset` rather than reusing uncertain state.
    pub fn release_resident_mapping_pages(&mut self) -> SessionMappingReleaseReport {
        let started = Instant::now();
        let state_before = self.state;
        let mapping_before = self.service.mapping_residency_observation();
        let resource_before = self
            .service
            .generation_resource_observation("before_mapping_release", false);
        let mut report = SessionMappingReleaseReport {
            schema_version: EXECUTION_SESSION_SCHEMA_VERSION,
            success: false,
            state_after: self.state,
            health_after: self.health,
            mapping_before: mapping_before.clone(),
            mapping_after: mapping_before,
            host_available_before_bytes: resource_before.resource.host_mem_available_bytes,
            host_available_after_bytes: resource_before.resource.host_mem_available_bytes,
            elapsed_ms: 0,
            error: None,
        };
        if state_before != ExecutionSessionState::Ready {
            report.error = Some(format!(
                "mapping page release is not allowed in session state {:?}",
                state_before
            ));
            report.elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            self.last_mapping_release = Some(report.clone());
            return report;
        }
        self.resource_observations.push(resource_before);
        match self.service.release_resident_mapping_pages() {
            Ok(()) => {
                let after = self
                    .service
                    .generation_resource_observation("after_mapping_release", false);
                report.mapping_after = after.mapping_residency.clone();
                report.host_available_after_bytes = after.resource.host_mem_available_bytes;
                self.resource_observations.push(after);
                report.success = true;
                report.state_after = self.state;
                report.health_after = self.health;
            }
            Err(error) => {
                let message = format!("mapping page release failed: {error}");
                self.last_error = Some(message.clone());
                self.state = ExecutionSessionState::NeedsContextReset;
                self.health = ExecutionSessionHealth::NeedsContextReset;
                self.active_kv_tokens = None;
                report.error = Some(message);
                report.state_after = self.state;
                report.health_after = self.health;
            }
        }
        report.elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.last_mapping_release = Some(report.clone());
        report
    }

    fn checkpoint_cache_support_error(&self) -> Option<SessionCheckpointError> {
        let Some(_) = self.checkpoint_cache.as_ref() else {
            return Some(session_checkpoint_error(
                SessionCheckpointErrorCode::Unsupported,
                "session checkpoint_cache is not configured in ExecutionSessionPolicy",
            ));
        };
        self.service
            .native_kv_checkpoint_unsupported_reason()
            .map(|reason| session_checkpoint_error(SessionCheckpointErrorCode::Unsupported, reason))
    }

    /// Capture the current contiguous native KV state as one bounded host-RAM
    /// checkpoint. Requires a configured checkpoint cache, prefix-reuse session
    /// policy and a completed reusable request on the current context.
    pub fn create_checkpoint(&mut self) -> SessionCheckpointCreateReport {
        let mut report = SessionCheckpointCreateReport {
            schema_version: SESSION_CHECKPOINT_SCHEMA_VERSION,
            success: false,
            checkpoint_id: None,
            tokens: Vec::new(),
            token_count: 0,
            bytes: 0,
            context_key: None,
            state_after: self.state,
            health_after: self.health,
            cache_stats: None,
            budget: None,
            error: None,
        };
        if let Some(error) = self.checkpoint_cache_support_error() {
            report.error = Some(error);
            return report;
        }
        let Some(cache) = self.checkpoint_cache.clone() else {
            report.error = Some(session_checkpoint_error(
                SessionCheckpointErrorCode::Unsupported,
                "session checkpoint_cache is not configured",
            ));
            return report;
        };
        if self.state != ExecutionSessionState::Ready || self.service.state() != ServiceState::Ready
        {
            report.error = Some(session_checkpoint_error(
                SessionCheckpointErrorCode::NotReady,
                format!(
                    "checkpoint creation requires ready session/service state (session={:?}, service={:?})",
                    self.state,
                    self.service.state()
                ),
            ));
            return report;
        }
        let Some(tokens) = self.active_kv_tokens.clone() else {
            report.error = Some(session_checkpoint_error(
                SessionCheckpointErrorCode::NoActiveKvState,
                "no completed reusable KV state is available; complete a bounded/session request with reusable context disposition first",
            ));
            return report;
        };
        match self
            .service
            .store_native_kv_checkpoint(cache.as_ref(), &tokens)
        {
            Ok(store) => {
                report.success = true;
                report.checkpoint_id = Some(store.entry_id.get());
                report.tokens = tokens;
                report.token_count = store.prefix_tokens;
                report.bytes = store.bytes;
                report.context_key = Some(store.context_key);
                report.cache_stats = cache.stats().ok();
                report.budget = cache.budget_snapshot().ok();
            }
            Err(error) => {
                report.error = Some(map_native_kv_checkpoint_error(error));
                report.cache_stats = cache.stats().ok();
                report.budget = cache.budget_snapshot().ok();
            }
        }
        report.state_after = self.state;
        report.health_after = self.health;
        report
    }

    /// List retained checkpoints and bounded cache accounting. Read-only;
    /// allowed in any active session state.
    pub fn list_checkpoints(&self) -> SessionCheckpointListReport {
        let mut report = SessionCheckpointListReport {
            schema_version: SESSION_CHECKPOINT_SCHEMA_VERSION,
            success: false,
            state_after: self.state,
            health_after: self.health,
            active_kv_tokens: self
                .active_kv_tokens
                .as_ref()
                .and_then(|tokens| u32::try_from(tokens.len()).ok()),
            snapshot: None,
            accounting: None,
            error: None,
        };
        if let Some(error) = self.checkpoint_cache_support_error() {
            report.error = Some(error);
            return report;
        }
        let Some(cache) = self.checkpoint_cache.as_ref() else {
            report.error = Some(session_checkpoint_error(
                SessionCheckpointErrorCode::Unsupported,
                "session checkpoint_cache is not configured",
            ));
            return report;
        };
        match cache.snapshot() {
            Ok(snapshot) => {
                report.snapshot = Some(snapshot);
                match cache.verify_accounting() {
                    Ok(accounting) => {
                        report.success = true;
                        report.accounting = Some(accounting);
                    }
                    Err(error) => {
                        report.accounting = cache.verify_accounting().ok();
                        report.error = Some(map_native_kv_checkpoint_error(error));
                    }
                }
            }
            Err(error) => {
                report.error = Some(map_native_kv_checkpoint_error(error));
            }
        }
        report
    }

    /// Restore one checkpoint into the active session context. In a ready
    /// session the current KV is replaced transactionally; in a
    /// `needs_context_reset` session a fresh context is reconstructed first.
    /// Success installs the checkpoint token sequence as the active reusable
    /// prefix so subsequent `session_request` calls can branch from it.
    pub fn restore_checkpoint(&mut self, checkpoint_id: u64) -> SessionCheckpointRestoreReport {
        let mut report = SessionCheckpointRestoreReport {
            schema_version: SESSION_CHECKPOINT_SCHEMA_VERSION,
            success: false,
            checkpoint_id,
            restored_tokens: 0,
            imported_bytes: 0,
            context_key: None,
            context_reset_performed: false,
            state_after: self.state,
            health_after: self.health,
            active_kv_tokens: self
                .active_kv_tokens
                .as_ref()
                .and_then(|tokens| u32::try_from(tokens.len()).ok()),
            cache_stats: None,
            budget: None,
            error: None,
        };
        if let Some(error) = self.checkpoint_cache_support_error() {
            report.error = Some(error);
            return report;
        }
        let Some(cache) = self.checkpoint_cache.clone() else {
            report.error = Some(session_checkpoint_error(
                SessionCheckpointErrorCode::Unsupported,
                "session checkpoint_cache is not configured",
            ));
            return report;
        };
        if !matches!(
            self.state,
            ExecutionSessionState::Ready | ExecutionSessionState::NeedsContextReset
        ) {
            report.error = Some(session_checkpoint_error(
                SessionCheckpointErrorCode::InvalidTransition,
                format!(
                    "checkpoint restore is not allowed in session state {:?}",
                    self.state
                ),
            ));
            return report;
        }
        let entry_id = NativeKvStateId::new(checkpoint_id);
        let entry = match cache.entry_info(entry_id) {
            Ok(entry) => entry,
            Err(error) => {
                report.error = Some(map_native_kv_checkpoint_error(error));
                report.cache_stats = cache.stats().ok();
                report.budget = cache.budget_snapshot().ok();
                return report;
            }
        };
        report.context_key = Some(entry.context_key.clone());
        if let Some(current_key) = self.service.native_kv_context_key() {
            if let Some(error) =
                checkpoint_context_mismatch(checkpoint_id, &entry.context_key, &current_key)
            {
                report.error = Some(error);
                return report;
            }
        }
        let needs_reset = self.state == ExecutionSessionState::NeedsContextReset
            || self.service.state() != ServiceState::Ready;
        if needs_reset {
            let reset = self.reset_context();
            report.context_reset_performed = true;
            if !reset.success {
                report.error = Some(session_checkpoint_error(
                    SessionCheckpointErrorCode::NotReady,
                    format!(
                        "context reset before checkpoint restore failed: {}",
                        reset
                            .error
                            .unwrap_or_else(|| "unknown reset failure".to_string())
                    ),
                ));
                report.state_after = self.state;
                report.health_after = self.health;
                return report;
            }
            let Some(current_key) = self.service.native_kv_context_key() else {
                report.error = Some(session_checkpoint_error(
                    SessionCheckpointErrorCode::NotReady,
                    "context is unavailable after reset before checkpoint restore",
                ));
                report.state_after = self.state;
                report.health_after = self.health;
                return report;
            };
            if let Some(error) =
                checkpoint_context_mismatch(checkpoint_id, &entry.context_key, &current_key)
            {
                report.error = Some(error);
                report.state_after = self.state;
                report.health_after = self.health;
                return report;
            }
        }
        if self.state != ExecutionSessionState::Ready || self.service.state() != ServiceState::Ready
        {
            report.error = Some(session_checkpoint_error(
                SessionCheckpointErrorCode::NotReady,
                format!(
                    "checkpoint restore requires ready context (session={:?}, service={:?})",
                    self.state,
                    self.service.state()
                ),
            ));
            report.state_after = self.state;
            report.health_after = self.health;
            return report;
        }
        match self
            .service
            .restore_native_kv_checkpoint(cache.as_ref(), entry_id, &entry.tokens)
        {
            Ok(restored) => {
                self.active_kv_tokens = Some(entry.tokens.clone());
                self.last_error = None;
                self.resource_observations.push(
                    self.service
                        .generation_resource_observation("after_checkpoint_restore", false),
                );
                report.success = true;
                report.restored_tokens = restored.restored_tokens;
                report.imported_bytes = restored.imported_bytes;
                report.context_key = Some(restored.context_key);
                report.active_kv_tokens = u32::try_from(entry.tokens.len()).ok();
                report.state_after = self.state;
                report.health_after = self.health;
                report.cache_stats = cache.stats().ok();
                report.budget = cache.budget_snapshot().ok();
            }
            Err(error) => {
                let pre_mutation_error = matches!(
                    &error,
                    NativeKvStateError::UnknownEntry(_)
                        | NativeKvStateError::InvalidConfig(_)
                        | NativeKvStateError::Shutdown
                );
                report.error = Some(map_native_kv_checkpoint_error(error));
                if pre_mutation_error {
                    report.active_kv_tokens = self
                        .active_kv_tokens
                        .as_ref()
                        .and_then(|tokens| u32::try_from(tokens.len()).ok());
                } else {
                    self.active_kv_tokens = None;
                    let (state, health) =
                        checkpoint_restore_failure_lifecycle(self.service.state());
                    self.state = state;
                    self.health = health;
                    let message = format!(
                        "checkpoint restore failed: {}",
                        report
                            .error
                            .as_ref()
                            .map(|error| error.detail.clone())
                            .unwrap_or_else(|| "unknown native error".to_string())
                    );
                    self.last_error = Some(message);
                    report.active_kv_tokens = None;
                }
                report.state_after = self.state;
                report.health_after = self.health;
                report.cache_stats = cache.stats().ok();
                report.budget = cache.budget_snapshot().ok();
            }
        }
        report
    }

    /// Release one retained checkpoint from the session cache. The live
    /// context KV (if any) is unaffected; only the host snapshot is freed.
    pub fn release_checkpoint(&mut self, checkpoint_id: u64) -> SessionCheckpointReleaseReport {
        let mut report = SessionCheckpointReleaseReport {
            schema_version: SESSION_CHECKPOINT_SCHEMA_VERSION,
            success: false,
            checkpoint_id,
            bytes_released: 0,
            state_after: self.state,
            health_after: self.health,
            cache_stats: None,
            budget: None,
            error: None,
        };
        if let Some(error) = self.checkpoint_cache_support_error() {
            report.error = Some(error);
            return report;
        }
        let Some(cache) = self.checkpoint_cache.clone() else {
            report.error = Some(session_checkpoint_error(
                SessionCheckpointErrorCode::Unsupported,
                "session checkpoint_cache is not configured",
            ));
            return report;
        };
        match cache.release_entry(NativeKvStateId::new(checkpoint_id)) {
            Ok(released) => {
                report.success = true;
                report.bytes_released = released.bytes_released;
            }
            Err(error) => {
                report.error = Some(map_native_kv_checkpoint_error(error));
            }
        }
        report.state_after = self.state;
        report.health_after = self.health;
        report.cache_stats = cache.stats().ok();
        report.budget = cache.budget_snapshot().ok();
        report
    }

    /// Unload the service/model, capture the final observation and retain the
    /// structured unload report. Idempotent after the first unload.
    pub fn unload(&mut self) -> ServiceUnloadReport {
        if self.state == ExecutionSessionState::Terminated {
            if let Some(report) = self.last_unload_report.clone() {
                return report;
            }
        }
        let started = Instant::now();
        self.active_kv_tokens = None;
        let service_report = self.service.unload_with_report();
        self.last_checkpoint_cleanup =
            self.checkpoint_cache
                .take()
                .map(|cache| match cache.shutdown() {
                    Ok(report) => SessionCheckpointCleanupReport {
                        schema_version: SESSION_CHECKPOINT_SCHEMA_VERSION,
                        success: report.shutdown_complete,
                        entries_released: report.entries_released,
                        pending_exports_released: report.pending_exports_released,
                        bytes_released: report.bytes_released,
                        budget_used_after: report.budget_used_after,
                        shutdown_complete: report.shutdown_complete,
                        error: None,
                    },
                    Err(error) => SessionCheckpointCleanupReport {
                        schema_version: SESSION_CHECKPOINT_SCHEMA_VERSION,
                        success: false,
                        entries_released: 0,
                        pending_exports_released: 0,
                        bytes_released: 0,
                        budget_used_after: cache
                            .budget_snapshot()
                            .map(|budget| budget.used_bytes)
                            .unwrap_or(0),
                        shutdown_complete: false,
                        error: Some(error.to_string()),
                    },
                });
        self.unload_elapsed_ms =
            Some(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX));
        self.state = ExecutionSessionState::Terminated;
        self.health = ExecutionSessionHealth::Terminated;
        self.resource_observations.push(
            self.service
                .generation_resource_observation("after_unload", false),
        );
        self.last_unload_report = Some(service_report.clone());
        service_report
    }

    pub fn snapshot(&self) -> ExecutionSessionSnapshot {
        let mut peaks = self.peaks.clone();
        if let Some(base) = self
            .baseline_resource
            .as_ref()
            .and_then(GenerationResourceSnapshot::anonymous_footprint_bytes)
        {
            peaks.baseline_anonymous_footprint_bytes = Some(base);
            if let Some(peak) = peaks.peak_anonymous_footprint_bytes {
                peaks.anonymous_growth_bytes = Some(peak.saturating_sub(base));
            }
        }
        if let (Some(base), Some(peak)) = (
            self.baseline_mapping_resident_bytes,
            peaks.peak_mapping_resident_bytes,
        ) {
            peaks.file_backed_resident_growth_bytes = Some(peak.saturating_sub(base));
        }
        ExecutionSessionSnapshot {
            schema_version: EXECUTION_SESSION_SCHEMA_VERSION,
            state: self.state,
            health: self.health,
            recovery_action: session_recovery_action(self.state),
            capabilities: self.capabilities.clone(),
            policy: self.policy.clone(),
            model_instance_id: self.model_instance_id,
            context_id: self.context_id,
            context_create_count: self.context_create_count,
            context_reset_count: self.context_reset_count,
            attempts: self.attempts,
            accepted_requests: self.accepted_requests,
            completed_requests: self.completed_requests,
            cancelled_requests: self.cancelled_requests,
            timed_out_requests: self.timed_out_requests,
            resource_limit_requests: self.resource_limit_requests,
            failed_requests: self.failed_requests,
            rejected_requests: self.rejected_requests,
            total_prompt_tokens: self.total_prompt_tokens,
            total_generated_tokens: self.total_generated_tokens,
            total_emission_events: self.total_emission_events,
            total_nonempty_pieces: self.total_nonempty_pieces,
            total_empty_pieces: self.total_empty_pieces,
            session_elapsed_ms: u64::try_from(self.session_started.elapsed().as_millis())
                .unwrap_or(u64::MAX),
            open_elapsed_ms: self.open_elapsed_ms,
            load_elapsed_ms: self.load_elapsed_ms,
            context_elapsed_ms: self.context_elapsed_ms,
            unload_elapsed_ms: self.unload_elapsed_ms,
            exhaustion: self.exhaustion.clone(),
            last_error: self.last_error.clone(),
            peaks,
            resource_trend: self.resource_trend.clone(),
            resource_observations: self.resource_observations.clone(),
            requests: self.requests.clone(),
            last_context_reset: self.last_context_reset.clone(),
            last_mapping_release: self.last_mapping_release.clone(),
            last_unload_report: self.last_unload_report.clone(),
            last_checkpoint_cleanup: self.last_checkpoint_cleanup.clone(),
            execution_configuration: Some(self.service.execution_configuration()),
            execution_policy: Some(self.service.execution_policy_report()),
            hybrid_pipeline: Some(self.service.hybrid_pipeline_report()),
            performance_summary: summarize_session_performance(&self.requests),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_policy_validation_rejects_invalid_bounds() {
        let policy = ExecutionSessionPolicy {
            max_requests: 4,
            max_total_generated_tokens: Some(16),
            max_session_duration_ms: Some(1000),
            resource_limits: GenerationResourceLimits {
                min_host_available_bytes: Some(1),
                max_anonymous_bytes: Some(2),
                max_anonymous_growth_bytes: Some(3),
                max_file_backed_resident_bytes: Some(4),
                max_file_backed_growth_bytes: Some(5),
            },
            context_reuse: SessionContextReusePolicy::FullKvResetPerRequest,
            checkpoint_cache: None,
        };
        assert!(policy.validate().is_ok());
        let mut bad = policy.clone();
        bad.max_requests = 0;
        assert!(bad.validate().is_err());
        let mut bad = policy.clone();
        bad.max_total_generated_tokens = Some(0);
        assert!(bad.validate().is_err());
        let mut bad = policy.clone();
        bad.max_session_duration_ms = Some(0);
        assert!(bad.validate().is_err());
        let mut bad = policy;
        bad.resource_limits.max_anonymous_bytes = Some(0);
        assert!(bad.validate().is_err());
    }

    #[test]
    fn session_checkpoint_policy_requires_prefix_reuse_and_valid_cache_config() {
        let mut policy = ExecutionSessionPolicy {
            context_reuse: SessionContextReusePolicy::AllowPrefixReuse,
            checkpoint_cache: Some(NativeKvStateConfig {
                max_bytes: 1024,
                max_entries: 4,
                max_snapshot_bytes: 512,
                min_prefix_tokens: 1,
                eviction_policy: crate::paged_kv::KvEvictionPolicy::Reject,
            }),
            ..ExecutionSessionPolicy::default()
        };
        assert!(policy.validate().is_ok());
        policy.context_reuse = SessionContextReusePolicy::FullKvResetPerRequest;
        assert!(policy.validate().is_err());
        policy.context_reuse = SessionContextReusePolicy::AllowPrefixReuse;
        policy.checkpoint_cache.as_mut().expect("cache").max_entries = 0;
        assert!(policy.validate().is_err());
        assert_eq!(
            SessionCheckpointErrorCode::UnknownCheckpoint.label(),
            "checkpoint_not_found"
        );
        assert_eq!(
            SessionCheckpointErrorCode::IncompatibleContext.label(),
            "checkpoint_incompatible"
        );
    }

    fn checkpoint_test_key(context_length: u32) -> NativeKvContextKey {
        NativeKvContextKey {
            model_id: "/models/test.gguf".to_string(),
            model_size_bytes: 1024,
            n_params: 128,
            vocab_size: 64,
            layer_count: 2,
            embedding_length: 32,
            head_count: 4,
            kv_head_count: 2,
            context_length,
            n_seq_max: 1,
            kv_type_k: "f16".to_string(),
            kv_type_v: "f16".to_string(),
            kv_unified: false,
            flash_attn: "auto".to_string(),
        }
    }

    #[test]
    fn checkpoint_context_mismatch_and_restore_failure_lifecycle_are_fail_closed() {
        let key = checkpoint_test_key(256);
        assert!(checkpoint_context_mismatch(7, &key, &key.clone()).is_none());
        let other = checkpoint_test_key(512);
        let error = checkpoint_context_mismatch(7, &key, &other).expect("mismatch");
        assert_eq!(error.code, SessionCheckpointErrorCode::IncompatibleContext);
        assert!(error.detail.contains("checkpoint 7"));
        assert!(error.detail.contains("ctx=256"));
        assert!(error.detail.contains("ctx=512"));

        assert_eq!(
            checkpoint_restore_failure_lifecycle(ServiceState::Ready),
            (
                ExecutionSessionState::NeedsContextReset,
                ExecutionSessionHealth::NeedsContextReset
            )
        );
        assert_eq!(
            checkpoint_restore_failure_lifecycle(ServiceState::Failed),
            (
                ExecutionSessionState::Failed,
                ExecutionSessionHealth::Failed
            )
        );
    }

    #[test]
    #[ignore = "requires FORGE_TEST_MODEL and a CUDA native build with CUDA paged-KV"]
    fn gpu_provider_paged_kv_checkpoints_fail_closed_without_corruption() {
        let Some(path) = std::env::var_os("FORGE_TEST_MODEL").map(std::path::PathBuf::from) else {
            eprintln!("SKIP: FORGE_TEST_MODEL not set");
            return;
        };
        if !path.is_file() {
            eprintln!("SKIP: FORGE_TEST_MODEL does not exist");
            return;
        }
        let model_set = ramforge_core::discover_model_set(&path).expect("model set");
        let gguf = model_set.merged_model();
        let requirements = crate::model_requirements::model_requirements(
            &gguf,
            crate::model_requirements::ModelRequirementConfig {
                context_tokens: 64,
                batch_tokens: 1,
                kv_bytes_per_element: 2,
            },
        );
        let machine = crate::machine_profile::collect_machine_profile(
            &crate::machine_profile::MachineProfileConfig::default(),
        );
        if !machine
            .devices
            .iter()
            .any(|device| device.kind != "cpu" && device.selectable)
        {
            eprintln!("SKIP: no selectable CUDA device");
            return;
        }
        let plan = crate::runtime_plan::RuntimePlan::resolve(
            &machine,
            &requirements,
            path.to_string_lossy().as_ref(),
            crate::runtime_plan::RuntimeProfileKind::Custom,
            &crate::runtime_plan::CustomRuntimeRequest {
                context_tokens: Some(64),
                batch_tokens: Some(1),
                threads: Some(2),
                load_mode: Some("mmap-no-prefetch".to_string()),
                no_repack: Some(true),
                device: Some("auto".to_string()),
                gpu_layers: Some(8),
            },
        )
        .expect("GPU plan");
        let mut service = InferenceService::new(plan)
            .expect("service")
            .with_prefix_reuse(true)
            .with_cuda_paged_kv(crate::cuda_paged_kv::CudaPagedKvConfig {
                block_tokens: 2,
                kv_type_k: crate::context_config::KvCacheType::F16,
                kv_type_v: crate::context_config::KvCacheType::F16,
                vram_budget_bytes: Some(256 * 1024 * 1024),
                vram_headroom_bytes: 64 * 1024 * 1024,
                device_selector: Some("cuda:0".to_string()),
                max_free_blocks: 0,
                eviction_policy: crate::cuda_paged_kv::CudaPagedKvEvictionPolicy::EvictFreeLru,
            })
            .expect("CUDA paged-KV config");
        service.load().expect("load model");
        service.create_session().expect("create context");
        let begin = service
            .cuda_paged_kv_begin_sequence(&[1, 2, 3, 4, 5, 6], Some(0), Some(8))
            .expect("begin provider paged-KV sequence");
        assert_eq!(begin.committed_tokens, 6);
        let decode = service
            .cuda_paged_kv_decode_sequence(0, &[7])
            .expect("decode provider paged-KV sequence");
        assert_eq!(decode.committed_tokens, 7);
        assert!(!decode.last_logits.is_empty());
        assert!(decode.last_logits.iter().all(|value| value.is_finite()));

        let before = service
            .cuda_paged_kv_snapshot()
            .expect("paged snapshot")
            .expect("attachment");
        assert_eq!(before.sequences.len(), 1);
        assert_eq!(before.sequences[0].managed_committed_tokens, 7);
        assert!(before.budget.used_bytes > 0);
        let budget_before = before.budget.clone();
        let sequence_before = before.sequences[0].clone();

        let policy = ExecutionSessionPolicy {
            max_requests: 4,
            max_total_generated_tokens: None,
            max_session_duration_ms: None,
            resource_limits: GenerationResourceLimits {
                min_host_available_bytes: Some(128 * 1024 * 1024),
                max_anonymous_bytes: Some(4 * 1024 * 1024 * 1024),
                max_anonymous_growth_bytes: None,
                max_file_backed_resident_bytes: None,
                max_file_backed_growth_bytes: None,
            },
            context_reuse: SessionContextReusePolicy::AllowPrefixReuse,
            checkpoint_cache: Some(NativeKvStateConfig {
                max_bytes: 4 * 1024 * 1024,
                max_entries: 4,
                max_snapshot_bytes: 2 * 1024 * 1024,
                min_prefix_tokens: 1,
                eviction_policy: crate::paged_kv::KvEvictionPolicy::Reject,
            }),
        };
        let mut session = ExecutionSession::open(service, policy);
        assert_eq!(
            session.state(),
            ExecutionSessionState::Ready,
            "{:?}",
            session.snapshot().last_error
        );
        assert_eq!(session.health(), ExecutionSessionHealth::Healthy);
        assert!(session.service.cuda_paged_kv_attached());

        let assert_unsupported = |label: &str, error: &Option<SessionCheckpointError>| {
            let error = error
                .as_ref()
                .unwrap_or_else(|| panic!("{label} must return a typed checkpoint error"));
            assert_eq!(
                error.code,
                SessionCheckpointErrorCode::Unsupported,
                "{label}: {error:?}"
            );
            assert!(
                error.detail.contains("provider-owned CUDA paged-KV"),
                "{label}: {}",
                error.detail
            );
        };

        let create = session.create_checkpoint();
        assert!(!create.success);
        assert_eq!(create.checkpoint_id, None);
        assert_eq!(create.token_count, 0);
        assert_eq!(create.bytes, 0);
        assert_eq!(create.state_after, ExecutionSessionState::Ready);
        assert_unsupported("create", &create.error);

        let list = session.list_checkpoints();
        assert!(!list.success);
        assert!(list.snapshot.is_none());
        assert!(list.accounting.is_none());
        assert_eq!(list.active_kv_tokens, None);
        assert_eq!(list.state_after, ExecutionSessionState::Ready);
        assert_unsupported("list", &list.error);

        let restore = session.restore_checkpoint(1);
        assert!(!restore.success);
        assert_eq!(restore.restored_tokens, 0);
        assert_eq!(restore.imported_bytes, 0);
        assert!(!restore.context_reset_performed);
        assert!(restore.context_key.is_none());
        assert_eq!(restore.active_kv_tokens, None);
        assert_eq!(restore.state_after, ExecutionSessionState::Ready);
        assert_unsupported("restore", &restore.error);

        let release = session.release_checkpoint(1);
        assert!(!release.success);
        assert_eq!(release.bytes_released, 0);
        assert_eq!(release.state_after, ExecutionSessionState::Ready);
        assert_unsupported("release", &release.error);

        assert_eq!(session.state(), ExecutionSessionState::Ready);
        assert_eq!(session.health(), ExecutionSessionHealth::Healthy);
        let snapshot = session.snapshot();
        assert_eq!(snapshot.state, ExecutionSessionState::Ready);
        assert!(snapshot.last_error.is_none());
        let cache = session.checkpoint_cache.as_ref().expect("checkpoint cache");
        let stats = cache.stats().expect("checkpoint cache stats");
        assert_eq!(stats.entries, 0);
        assert_eq!(stats.resident_bytes, 0);
        assert_eq!(stats.bytes_charged, 0);
        assert_eq!(stats.active_leases, 0);
        assert_eq!(stats.pending_exports, 0);
        assert_eq!(stats.stores_attempted, 0);
        assert_eq!(stats.restores_attempted, 0);
        assert_eq!(stats.explicit_releases, 0);
        assert_eq!(stats.shutdowns, 0);
        let accounting = cache.verify_accounting().expect("checkpoint accounting");
        assert!(accounting.ok);
        assert!(accounting.issues.is_empty());
        assert_eq!(accounting.expected_entries, 0);
        assert_eq!(accounting.expected_bytes, 0);
        assert_eq!(accounting.budget_bytes, 0);
        let cache_budget = cache.budget_snapshot().expect("checkpoint budget");
        assert_eq!(cache_budget.used_bytes, 0);
        assert_eq!(cache_budget.available_bytes, cache_budget.total_bytes);
        assert_eq!(cache_budget.allocation_count, 0);

        let after = session
            .service
            .cuda_paged_kv_snapshot()
            .expect("paged snapshot after rejections")
            .expect("attachment remains");
        assert_eq!(after.sequences.len(), 1);
        assert_eq!(after.sequences[0].sequence, 0);
        assert_eq!(
            after.sequences[0].managed_committed_tokens,
            sequence_before.managed_committed_tokens
        );
        assert_eq!(
            after.sequences[0].managed_block_ids,
            sequence_before.managed_block_ids
        );
        assert_eq!(after.budget.used_bytes, budget_before.used_bytes);
        assert_eq!(after.budget.committed_bytes, budget_before.committed_bytes);
        assert_eq!(after.budget.rejection_count, budget_before.rejection_count);
        assert_eq!(session.service.state(), ServiceState::Ready);
        assert_eq!(
            session.service.cuda_paged_kv_operational_snapshot().state,
            crate::gpu_operational::GpuOperationalState::Ready
        );

        let continued = session
            .service
            .cuda_paged_kv_decode_sequence(0, &[8])
            .expect("provider paged-KV decode remains usable after checkpoint rejection");
        assert_eq!(continued.committed_tokens, 8);
        assert!(continued.last_logits.iter().all(|value| value.is_finite()));
        let finish = session
            .service
            .cuda_paged_kv_finish_sequence(0)
            .expect("finish provider paged-KV sequence");
        assert!(finish.blocks_released >= 1);
        let cleanup = session
            .service
            .cuda_paged_kv_cleanup()
            .expect("cleanup provider paged-KV")
            .expect("cleanup report");
        assert!(cleanup.complete);
        assert!(cleanup.errors.is_empty());
        assert!(cleanup.budget_accounting_ok);
        assert_eq!(cleanup.blocks_remaining, 0);
        assert_eq!(cleanup.sequences_remaining, 0);
        assert_eq!(cleanup.budget_after.used_bytes, 0);

        let unload = session.unload();
        assert_eq!(unload.state_after, ServiceState::Terminated);
        assert!(unload.errors.is_empty());
        assert!(!unload.model_present_after);
        assert!(!unload.session_present_after);
        assert!(!unload.tokenizer_present_after);
        assert_eq!(session.state(), ExecutionSessionState::Terminated);
        let checkpoint_cleanup = session
            .last_checkpoint_cleanup
            .as_ref()
            .expect("checkpoint cleanup report");
        assert!(checkpoint_cleanup.success);
        assert!(checkpoint_cleanup.shutdown_complete);
        assert_eq!(checkpoint_cleanup.entries_released, 0);
        assert_eq!(checkpoint_cleanup.bytes_released, 0);
        assert_eq!(checkpoint_cleanup.budget_used_after, 0);
        assert!(checkpoint_cleanup.error.is_none());
        assert_eq!(
            session.service.status().cuda_paged_kv_last_cleanup_complete,
            Some(true)
        );
    }

    #[test]
    fn session_resource_sample_and_release_report_types_are_serializable() {
        let event = crate::bounded_generation::GenerationEmissionEvent {
            sequence: 1,
            source: crate::bounded_generation::GenerationEmissionSource::Token,
            token_index: Some(0),
            token_id: Some(1),
            elapsed_ns: 5,
            piece: "x".to_string(),
            piece_bytes: 1,
            piece_chars: 1,
            empty_piece: false,
            sink_called: true,
            sink_accepted: true,
            cumulative_text_bytes: 1,
            cumulative_text_chars: 1,
        };
        let summary = crate::bounded_generation::summarize_generation_emissions(&[event], "x", 1);
        assert_eq!(summary.sampled_tokens, 1);
        assert_eq!(summary.nonempty_pieces, 1);
        assert_eq!(summary.sink_accepted_text, "x");
    }
}
