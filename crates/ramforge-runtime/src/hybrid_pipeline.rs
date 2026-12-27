//! End-to-end hybrid execution pipeline state, residency model, scheduling
//! decisions and operational diagnostics.
//!
//! This module is RAMforge-owned coordination/observability. Provider-owned
//! native allocations, leases, completion, safety/quarantine and device work
//! remain authoritative in forgeCORE; RAMforge never invents provider facts.
//! Every logical residency or scheduling intention is distinguished from
//! verified native readback and from bounded historical observations.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::execution_policy::ProviderAsyncExpertSummary;
use crate::forgecore::ProviderSafetyObservation;

pub const HYBRID_PIPELINE_SCHEMA_VERSION: u32 = 1;
pub const HYBRID_PIPELINE_EVENT_CAPACITY: usize = 128;
pub const HYBRID_PIPELINE_RESIDENCY_REPORT_LIMIT: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum HybridPipelineStage {
    #[default]
    Unloaded,
    Planning,
    Admitted,
    Ready,
    Staging,
    Transferring,
    Executing,
    Draining,
    Released,
    Failed,
}

impl HybridPipelineStage {
    pub fn label(self) -> &'static str {
        match self {
            Self::Unloaded => "unloaded",
            Self::Planning => "planning",
            Self::Admitted => "admitted",
            Self::Ready => "ready",
            Self::Staging => "staging",
            Self::Transferring => "transferring",
            Self::Executing => "executing",
            Self::Draining => "draining",
            Self::Released => "released",
            Self::Failed => "failed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PipelineResidencyBackend {
    #[default]
    Unmanaged,
    CpuBounded,
    ProviderNativeMoeCache,
    RamforgeManagedExternalBridge,
}

impl PipelineResidencyBackend {
    pub fn label(self) -> &'static str {
        match self {
            Self::Unmanaged => "unmanaged",
            Self::CpuBounded => "cpu_bounded",
            Self::ProviderNativeMoeCache => "provider_native_moe_cache",
            Self::RamforgeManagedExternalBridge => "ramforge_managed_external_bridge",
        }
    }

    pub fn owner_label(self) -> &'static str {
        match self {
            Self::Unmanaged => "ramforge_legacy_path",
            Self::CpuBounded => "ramforge_policy_provider_cpu_execution",
            Self::ProviderNativeMoeCache => {
                "provider_native_cache_ramforge_configures_and_verifies"
            }
            Self::RamforgeManagedExternalBridge => {
                "ramforge_cache_and_transfer_orchestration_over_provider_jobs"
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineSchedulingDecision {
    Admit,
    ReuseResident,
    EvictAndAdmit,
    Wait,
    Reject,
    Fail,
    Cancel,
    Stop,
    Release,
    SkipCpuFallback,
}

impl PipelineSchedulingDecision {
    pub fn label(self) -> &'static str {
        match self {
            Self::Admit => "admit",
            Self::ReuseResident => "reuse_resident",
            Self::EvictAndAdmit => "evict_and_admit",
            Self::Wait => "wait",
            Self::Reject => "reject",
            Self::Fail => "fail",
            Self::Cancel => "cancel",
            Self::Stop => "stop",
            Self::Release => "release",
            Self::SkipCpuFallback => "skip_cpu_fallback",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineBackpressureReason {
    ProviderAsyncPendingLimit,
    HostStagingBytesLimit,
    HostStagingBudget,
    DeviceBudget,
    HostBudget,
    CacheCapacity,
    PendingStagingTransfer,
    ResidualOperation,
    ProviderQuarantine,
    ProviderUnavailable,
    Unknown,
}

impl PipelineBackpressureReason {
    pub fn label(self) -> &'static str {
        match self {
            Self::ProviderAsyncPendingLimit => "provider_async_pending_limit",
            Self::HostStagingBytesLimit => "host_staging_bytes_limit",
            Self::HostStagingBudget => "host_staging_budget",
            Self::DeviceBudget => "device_budget",
            Self::HostBudget => "host_budget",
            Self::CacheCapacity => "cache_capacity",
            Self::PendingStagingTransfer => "pending_staging_transfer",
            Self::ResidualOperation => "residual_operation",
            Self::ProviderQuarantine => "provider_quarantine",
            Self::ProviderUnavailable => "provider_unavailable",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineFailureKind {
    RequestRejected,
    PredecodeRejected,
    DecodeFailed,
    ProviderQuarantine,
    StagePlanRejected,
    StagePrepareFailed,
    StageCommitFailed,
    TransferSubmitFailed,
    TransferCompletionFailed,
    DemandRejected,
    DemandFailed,
    CleanupResidual,
    UnloadError,
    RecoveryRefused,
    LoadFailed,
}

impl PipelineFailureKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::RequestRejected => "request_rejected",
            Self::PredecodeRejected => "predecode_rejected",
            Self::DecodeFailed => "decode_failed",
            Self::ProviderQuarantine => "provider_quarantine",
            Self::StagePlanRejected => "stage_plan_rejected",
            Self::StagePrepareFailed => "stage_prepare_failed",
            Self::StageCommitFailed => "stage_commit_failed",
            Self::TransferSubmitFailed => "transfer_submit_failed",
            Self::TransferCompletionFailed => "transfer_completion_failed",
            Self::DemandRejected => "demand_rejected",
            Self::DemandFailed => "demand_failed",
            Self::CleanupResidual => "cleanup_residual",
            Self::UnloadError => "unload_error",
            Self::RecoveryRefused => "recovery_refused",
            Self::LoadFailed => "load_failed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineResidencyState {
    Requested,
    ResidentHost,
    ResidentDevice,
    InUseHost,
    InUseDevice,
    StagingHost,
    Transferring,
    PendingCommit,
    Available,
    Evicted,
    Released,
    Unavailable,
    Unknown,
}

impl PipelineResidencyState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Requested => "requested",
            Self::ResidentHost => "resident_host",
            Self::ResidentDevice => "resident_device",
            Self::InUseHost => "in_use_host",
            Self::InUseDevice => "in_use_device",
            Self::StagingHost => "staging_host",
            Self::Transferring => "transferring",
            Self::PendingCommit => "pending_commit",
            Self::Available => "available",
            Self::Evicted => "evicted",
            Self::Released => "released",
            Self::Unavailable => "unavailable",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineResidencyVerification {
    VerifiedNativeReadback,
    VerifiedNativePlacement,
    RamforgeManagedCache,
    ProviderReported,
    LogicalIntentOnly,
    Unavailable,
}

impl PipelineResidencyVerification {
    pub fn label(self) -> &'static str {
        match self {
            Self::VerifiedNativeReadback => "verified_native_readback",
            Self::VerifiedNativePlacement => "verified_native_placement",
            Self::RamforgeManagedCache => "ramforge_managed_cache",
            Self::ProviderReported => "provider_reported",
            Self::LogicalIntentOnly => "logical_intent_only",
            Self::Unavailable => "unavailable",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PipelineResidencyEntry {
    pub unit_id: String,
    pub scope: String,
    #[serde(default)]
    pub layers: Vec<u32>,
    #[serde(default)]
    pub layer: Option<u32>,
    #[serde(default)]
    pub expert: Option<u32>,
    pub state: PipelineResidencyState,
    pub verification: PipelineResidencyVerification,
    #[serde(default)]
    pub bytes: Option<u64>,
    #[serde(default)]
    pub active_refs: Option<u32>,
    pub source: String,
    #[serde(default)]
    pub detail: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct PipelineResidencySummary {
    pub backend: PipelineResidencyBackend,
    pub strategy: Option<String>,
    pub entries_total: usize,
    pub entries_reported: usize,
    pub entries_truncated: bool,
    pub verified_native_entries: usize,
    pub ramforge_managed_entries: usize,
    pub logical_intent_entries: usize,
    pub unavailable_entries: usize,
    #[serde(default)]
    pub state_counts: BTreeMap<String, u64>,
    #[serde(default)]
    pub entries: Vec<PipelineResidencyEntry>,
    #[serde(default)]
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct PipelineCacheSummary {
    pub source: String,
    pub telemetry_available: bool,
    pub unavailable_reason: Option<String>,
    pub capacity_bytes: Option<u64>,
    pub observed_entries: Option<u64>,
    pub observed_bytes: Option<u64>,
    pub active_refs: Option<u64>,
    pub hits: Option<u64>,
    pub misses: Option<u64>,
    pub evictions: Option<u64>,
    pub evicted_bytes: Option<u64>,
    pub hit_rate_bps: Option<u32>,
    pub configured_bytes: Option<u64>,
    pub staging_capacity_bytes: Option<u64>,
    pub staging_charge_bytes: Option<u64>,
    #[serde(default)]
    pub active_windows: Option<u64>,
    #[serde(default)]
    pub demand_windows: Option<u64>,
    #[serde(default)]
    pub demand_requests: Option<u64>,
    #[serde(default)]
    pub demand_load_ns: Option<u64>,
    #[serde(default)]
    pub mean_demand_load_ns: Option<u64>,
    #[serde(default)]
    pub demand_bytes_requested: Option<u64>,
    #[serde(default)]
    pub demand_bytes_loaded: Option<u64>,
    #[serde(default)]
    pub demand_physical_bytes_read: Option<u64>,
    #[serde(default)]
    pub window_rollbacks: Option<u64>,
    #[serde(default)]
    pub prefetch_runs: Option<u64>,
    #[serde(default)]
    pub prefetch_attempted: Option<u64>,
    #[serde(default)]
    pub prefetch_loaded_units: Option<u64>,
    #[serde(default)]
    pub prefetch_loaded_bytes: Option<u64>,
    #[serde(default)]
    pub prefetch_useful_bytes: Option<u64>,
    #[serde(default)]
    pub prefetch_wasted_bytes: Option<u64>,
    #[serde(default)]
    pub prefetch_pending_units: Option<u64>,
    #[serde(default)]
    pub prefetch_pending_bytes: Option<u64>,
    #[serde(default)]
    pub prefetch_skipped_backpressure: Option<u64>,
    #[serde(default)]
    pub observed_capacity_utilization_bps: Option<u32>,
    /// Observed distinct experts and bytes requested across RAMforge-managed
    /// demand windows since cache creation. These are observed working-set
    /// facts, not native cache occupancy or a prediction.
    #[serde(default)]
    pub observed_unique_demand_experts: Option<u64>,
    #[serde(default)]
    pub observed_unique_demand_bytes: Option<u64>,
    /// Peak host-cache resident bytes observed during an active demand window.
    #[serde(default)]
    pub observed_peak_resident_bytes: Option<u64>,
    /// Observed unique-demand working-set bytes relative to configured cache
    /// capacity in basis points. Values above 10,000 mean the observed working
    /// set exceeds the cache capacity (not clamped).
    #[serde(default)]
    pub observed_working_set_capacity_bps: Option<u32>,
    /// Observed demand reuse characterization for RAMforge-managed cache
    /// (repeat accesses, distinct reused experts, reuse distance in demand
    /// windows). Not native cache telemetry.
    #[serde(default)]
    pub observed_reuse_events: Option<u64>,
    #[serde(default)]
    pub observed_reused_experts: Option<u64>,
    #[serde(default)]
    pub observed_reuse_distance_windows_sum: Option<u64>,
    #[serde(default)]
    pub observed_reuse_distance_windows_max: Option<u64>,
    #[serde(default)]
    pub observed_mean_reuse_distance_windows: Option<u64>,
    #[serde(default)]
    pub observed_reuse_distance_1_window: Option<u64>,
    #[serde(default)]
    pub observed_reuse_distance_2_4_windows: Option<u64>,
    #[serde(default)]
    pub observed_reuse_distance_5_16_windows: Option<u64>,
    #[serde(default)]
    pub observed_reuse_distance_over_16_windows: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct StagedLayerTransferSummary {
    pub active_pending_pipeline: bool,
    pub lifecycle: Option<crate::inference_service::StagingLifecycleStatus>,
    pub prepare_operations: u64,
    pub prepare_failures: u64,
    pub commit_operations: u64,
    pub commit_failures: u64,
    pub abort_operations: u64,
    pub transfer_bytes_total: u64,
    pub transfer_wait_ns_total: u64,
    pub transfer_in_flight_at_commit_count: u64,
    /// Non-blocking staging-engine query observation for the current pending
    /// pipeline. `device_transfer_in_flight_unproven_overlap` is intentionally
    /// not an overlap claim: the pinned provider does not expose or guarantee
    /// transfer/compute overlap/completion ordering.
    #[serde(default)]
    pub pending_transfer_progress: Option<String>,
    /// Provider-reported overlap capability (from native staging_state), not
    /// inferred from submission or timing.
    #[serde(default)]
    pub provider_transfer_overlap_supported: Option<bool>,
    pub last_error: Option<String>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct PipelineTransferSummary {
    pub backend: PipelineResidencyBackend,
    pub backend_owner: String,
    pub provider_async_available: bool,
    pub provider_async_unavailable_reason: Option<String>,
    pub provider_async_experts: Option<ProviderAsyncExpertSummary>,
    pub staged_layers: StagedLayerTransferSummary,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct PipelineSchedulingSummary {
    pub decisions_started: u64,
    pub request_kind: Option<String>,
    #[serde(default)]
    pub decisions: BTreeMap<String, u64>,
    #[serde(default)]
    pub backpressure: BTreeMap<String, u64>,
    pub requests_started: u64,
    pub requests_admitted: u64,
    pub requests_completed: u64,
    pub requests_cancelled: u64,
    pub requests_timeout: u64,
    pub requests_resource_limit: u64,
    pub requests_rejected: u64,
    pub requests_failed: u64,
    pub pending_pipeline_overlap_requests: u64,
    pub stage_prepare_operations: u64,
    pub stage_prepare_failures: u64,
    pub stage_commit_operations: u64,
    pub stage_commit_failures: u64,
    pub stage_abort_operations: u64,
    pub transfer_bytes_total: u64,
    pub transfer_wait_ns_total: u64,
    pub transfer_in_flight_at_commit_count: u64,
    pub last_decision: Option<String>,
    pub last_reason: Option<String>,
    pub last_failure_kind: Option<String>,
    pub last_detail: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct PipelineLifecycleSummary {
    pub load_operations: u64,
    pub load_failures: u64,
    pub context_ready_operations: u64,
    pub context_reset_operations: u64,
    pub unload_operations: u64,
    pub reload_operations: u64,
    pub recovery_attempts: u64,
    pub recovery_successes: u64,
    pub recovery_failures: u64,
    pub context_generation: u64,
    pub last_cleanup_ok: Option<bool>,
    pub residual_clean: Option<bool>,
    #[serde(default)]
    pub last_unload_errors: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HybridPipelineEvent {
    pub sequence: u64,
    #[serde(default)]
    pub context_id: Option<u64>,
    #[serde(default)]
    pub model_instance_id: Option<u64>,
    pub stage: HybridPipelineStage,
    pub decision: PipelineSchedulingDecision,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub failure_kind: Option<String>,
    #[serde(default)]
    pub layer: Option<u32>,
    #[serde(default)]
    pub window_id: Option<u64>,
    #[serde(default)]
    pub bytes: Option<u64>,
    #[serde(default)]
    pub detail: Option<String>,
    pub sampled_at_unix_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct HybridPipelineCoordinatorSnapshot {
    pub stage: HybridPipelineStage,
    pub backend: PipelineResidencyBackend,
    pub strategy: Option<String>,
    pub context_id: Option<u64>,
    pub model_instance_id: Option<u64>,
    pub scheduling: PipelineSchedulingSummary,
    pub lifecycle: PipelineLifecycleSummary,
    pub events_capacity: usize,
    pub events_total: u64,
    pub events_evicted: u64,
    pub events: Vec<HybridPipelineEvent>,
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HybridPipelineRequestReport {
    pub request_kind: String,
    pub outcome: String,
    pub decision: PipelineSchedulingDecision,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub failure_kind: Option<String>,
    pub pending_pipeline_overlap: bool,
    pub backpressure_waits: u64,
    #[serde(default)]
    pub detail: Option<String>,
    pub context_id: Option<u64>,
    pub stage_before: HybridPipelineStage,
    pub stage_after: HybridPipelineStage,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct HybridPipelineReport {
    pub schema_version: u32,
    pub stage: HybridPipelineStage,
    pub backend: PipelineResidencyBackend,
    pub backend_owner: String,
    pub strategy: Option<String>,
    pub model_path: String,
    pub service_state: Option<String>,
    pub context_id: Option<u64>,
    pub model_instance_id: Option<u64>,
    pub context_generation: u64,
    /// Adapter-boundary decode observation for the current context. This is
    /// the same counter used by ExecutionPolicyReport.native_execution; the
    /// authoritative requested/admitted/effective strategy fields remain in
    /// ExecutionPolicyReport (one source of truth).
    pub native_execution_observed: bool,
    pub native_execution_successful_batches: u64,
    pub native_execution_failed_batches: u64,
    pub provider_safety_ok: bool,
    pub provider_safety_requires_recovery: bool,
    pub residency: PipelineResidencySummary,
    pub cache: PipelineCacheSummary,
    pub transfers: PipelineTransferSummary,
    pub scheduling: PipelineSchedulingSummary,
    pub lifecycle: PipelineLifecycleSummary,
    pub coordinator: HybridPipelineCoordinatorSnapshot,
    #[serde(default)]
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertDemandSchedulingInput {
    pub required_bytes: u64,
    pub cache_capacity_bytes: u64,
    pub resident_bytes: u64,
    pub requested_experts: u32,
    pub resident_experts: u32,
    pub pending_jobs: u64,
    pub max_pending_jobs: u64,
    pub staging_bytes: u64,
    pub max_staging_bytes: u64,
    pub device_remaining_bytes: Option<u64>,
    pub provider_safe: bool,
}

/// Deterministic scheduling decision for one expert demand window.
///
/// The rules are ordered so safety and hard capacity/rejection outcomes are
/// explicit; waiting is only chosen for bounded async/staging backpressure
/// where the pipeline can drain existing work before continuing.
pub fn plan_expert_demand(
    input: &ExpertDemandSchedulingInput,
) -> (
    PipelineSchedulingDecision,
    Option<PipelineBackpressureReason>,
    Option<PipelineFailureKind>,
) {
    if !input.provider_safe {
        return (
            PipelineSchedulingDecision::Fail,
            Some(PipelineBackpressureReason::ProviderQuarantine),
            Some(PipelineFailureKind::ProviderQuarantine),
        );
    }
    if input.required_bytes > input.cache_capacity_bytes {
        return (
            PipelineSchedulingDecision::Reject,
            Some(PipelineBackpressureReason::CacheCapacity),
            Some(PipelineFailureKind::DemandRejected),
        );
    }
    if let Some(remaining) = input.device_remaining_bytes {
        if input.required_bytes > remaining {
            return (
                PipelineSchedulingDecision::Reject,
                Some(PipelineBackpressureReason::DeviceBudget),
                Some(PipelineFailureKind::DemandRejected),
            );
        }
    }
    if input.max_pending_jobs > 0 && input.pending_jobs >= input.max_pending_jobs {
        return (
            PipelineSchedulingDecision::Wait,
            Some(PipelineBackpressureReason::ProviderAsyncPendingLimit),
            None,
        );
    }
    if input.max_staging_bytes > 0
        && input.staging_bytes.saturating_add(input.required_bytes) > input.max_staging_bytes
    {
        return (
            PipelineSchedulingDecision::Wait,
            Some(PipelineBackpressureReason::HostStagingBytesLimit),
            None,
        );
    }
    if input.requested_experts > 0 && input.resident_experts >= input.requested_experts {
        return (PipelineSchedulingDecision::ReuseResident, None, None);
    }
    if input.resident_bytes.saturating_add(input.required_bytes) > input.cache_capacity_bytes {
        return (PipelineSchedulingDecision::EvictAndAdmit, None, None);
    }
    (PipelineSchedulingDecision::Admit, None, None)
}

/// Classify an error string from the callback-scoped external bridge into an
/// explicit scheduling/rejection/failure outcome. This is diagnostic and
/// fail-closed classification; native/provider ownership and completion
/// semantics are unchanged.
pub fn classify_bridge_error(
    error: &str,
) -> (
    PipelineSchedulingDecision,
    Option<PipelineBackpressureReason>,
    PipelineFailureKind,
) {
    let lower = error.to_ascii_lowercase();
    if lower.contains("capacity") || lower.contains("in use by") || lower.contains("evict") {
        return (
            PipelineSchedulingDecision::Reject,
            Some(PipelineBackpressureReason::CacheCapacity),
            PipelineFailureKind::DemandRejected,
        );
    }
    if lower.contains("staging") || lower.contains("staging_bytes") {
        return (
            PipelineSchedulingDecision::Reject,
            Some(PipelineBackpressureReason::HostStagingBytesLimit),
            PipelineFailureKind::DemandRejected,
        );
    }
    if lower.contains("device budget")
        || lower.contains("device reservation")
        || lower.contains("device buffer")
    {
        return (
            PipelineSchedulingDecision::Reject,
            Some(PipelineBackpressureReason::DeviceBudget),
            PipelineFailureKind::DemandRejected,
        );
    }
    if lower.contains("host budget") || lower.contains("host staging") {
        return (
            PipelineSchedulingDecision::Reject,
            Some(PipelineBackpressureReason::HostStagingBudget),
            PipelineFailureKind::DemandRejected,
        );
    }
    if lower.contains("quarantine") || lower.contains("safety latch") {
        return (
            PipelineSchedulingDecision::Fail,
            Some(PipelineBackpressureReason::ProviderQuarantine),
            PipelineFailureKind::ProviderQuarantine,
        );
    }
    if lower.contains("pending") || lower.contains("in-flight") || lower.contains("in flight") {
        return (
            PipelineSchedulingDecision::Reject,
            Some(PipelineBackpressureReason::PendingStagingTransfer),
            PipelineFailureKind::TransferCompletionFailed,
        );
    }
    (
        PipelineSchedulingDecision::Fail,
        None,
        PipelineFailureKind::DemandFailed,
    )
}

/// Classify a staged-layer plan/commit error into an explicit rejection or
/// failure for diagnostics.
pub fn classify_staging_error(
    error: &str,
) -> (
    PipelineSchedulingDecision,
    Option<PipelineBackpressureReason>,
    PipelineFailureKind,
) {
    let lower = error.to_ascii_lowercase();
    if lower.contains("rejected")
        || lower.contains("fits")
        || lower.contains("budget")
        || lower.contains("required")
        || lower.contains("cannot fit")
    {
        return (
            PipelineSchedulingDecision::Reject,
            Some(PipelineBackpressureReason::HostStagingBudget),
            PipelineFailureKind::StagePlanRejected,
        );
    }
    if lower.contains("pending") || lower.contains("timeout") || lower.contains("in flight") {
        return (
            PipelineSchedulingDecision::Reject,
            Some(PipelineBackpressureReason::PendingStagingTransfer),
            PipelineFailureKind::StageCommitFailed,
        );
    }
    if lower.contains("residual") || lower.contains("cleanup") {
        return (
            PipelineSchedulingDecision::Fail,
            Some(PipelineBackpressureReason::ResidualOperation),
            PipelineFailureKind::CleanupResidual,
        );
    }
    (
        PipelineSchedulingDecision::Fail,
        None,
        PipelineFailureKind::StagePrepareFailed,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineRequestOutcome {
    Completed,
    Cancelled,
    Timeout,
    ResourceLimit,
    Rejected,
    Failed,
}

struct ActiveRequest {
    pending_pipeline_overlap: bool,
    backpressure_waits: u64,
    context_id: Option<u64>,
    stage_before: HybridPipelineStage,
}

struct CoordinatorState {
    stage: HybridPipelineStage,
    backend: PipelineResidencyBackend,
    strategy: Option<String>,
    context_id: Option<u64>,
    model_instance_id: Option<u64>,
    had_context: bool,
    active_request: Option<ActiveRequest>,
    scheduling: PipelineSchedulingSummary,
    lifecycle: PipelineLifecycleSummary,
    events: VecDeque<HybridPipelineEvent>,
    events_total: u64,
    events_evicted: u64,
    last_error: Option<String>,
}

impl Default for CoordinatorState {
    fn default() -> Self {
        Self {
            stage: HybridPipelineStage::Unloaded,
            backend: PipelineResidencyBackend::Unmanaged,
            strategy: None,
            context_id: None,
            model_instance_id: None,
            had_context: false,
            active_request: None,
            scheduling: PipelineSchedulingSummary::default(),
            lifecycle: PipelineLifecycleSummary::default(),
            events: VecDeque::with_capacity(HYBRID_PIPELINE_EVENT_CAPACITY),
            events_total: 0,
            events_evicted: 0,
            last_error: None,
        }
    }
}

pub struct HybridPipelineCoordinator {
    inner: Mutex<CoordinatorState>,
}

impl Default for HybridPipelineCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl HybridPipelineCoordinator {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(CoordinatorState::default()),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, CoordinatorState> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn push_event_locked(
        state: &mut CoordinatorState,
        decision: PipelineSchedulingDecision,
        reason: Option<&str>,
        failure_kind: Option<PipelineFailureKind>,
        layer: Option<u32>,
        window_id: Option<u64>,
        bytes: Option<u64>,
        detail: Option<String>,
    ) {
        if state.events.len() >= HYBRID_PIPELINE_EVENT_CAPACITY {
            state.events.pop_front();
            state.events_evicted = state.events_evicted.saturating_add(1);
        }
        state.scheduling.decisions_started = state.scheduling.decisions_started.saturating_add(1);
        *state
            .scheduling
            .decisions
            .entry(decision.label().to_string())
            .or_insert(0) += 1;
        if decision == PipelineSchedulingDecision::Wait {
            if let Some(reason) = reason {
                *state
                    .scheduling
                    .backpressure
                    .entry(reason.to_string())
                    .or_insert(0) += 1;
            }
        }
        state.scheduling.last_decision = Some(decision.label().to_string());
        state.scheduling.last_reason = reason.map(ToString::to_string);
        state.scheduling.last_failure_kind = failure_kind.map(|kind| kind.label().to_string());
        if detail.is_some() {
            state.scheduling.last_detail = detail.clone();
        }
        state.events_total = state.events_total.saturating_add(1);
        state.events.push_back(HybridPipelineEvent {
            sequence: state.events_total,
            context_id: state.context_id,
            model_instance_id: state.model_instance_id,
            stage: state.stage,
            decision,
            reason: reason.map(ToString::to_string),
            failure_kind: failure_kind.map(|kind| kind.label().to_string()),
            layer,
            window_id,
            bytes,
            detail,
            sampled_at_unix_ms: crate::profiling::now_unix_ms().unwrap_or(0),
        });
    }

    pub fn record_load_begin(&self) {
        let mut state = self.lock();
        state.stage = HybridPipelineStage::Planning;
        state.lifecycle.load_operations = state.lifecycle.load_operations.saturating_add(1);
        Self::push_event_locked(
            &mut state,
            PipelineSchedulingDecision::Admit,
            None,
            None,
            None,
            None,
            None,
            Some("load begin".to_string()),
        );
    }

    pub fn record_load_result(&self, ok: bool, reload: bool, detail: Option<&str>) {
        let mut state = self.lock();
        if ok {
            state.stage = HybridPipelineStage::Admitted;
            if reload {
                state.lifecycle.reload_operations =
                    state.lifecycle.reload_operations.saturating_add(1);
            }
            state.last_error = None;
            Self::push_event_locked(
                &mut state,
                PipelineSchedulingDecision::Admit,
                None,
                None,
                None,
                None,
                None,
                Some(if reload {
                    "reload complete".to_string()
                } else {
                    "load complete".to_string()
                }),
            );
        } else {
            state.stage = HybridPipelineStage::Failed;
            state.lifecycle.load_failures = state.lifecycle.load_failures.saturating_add(1);
            state.last_error = detail.map(ToString::to_string);
            Self::push_event_locked(
                &mut state,
                PipelineSchedulingDecision::Fail,
                None,
                Some(PipelineFailureKind::LoadFailed),
                None,
                None,
                None,
                detail.map(ToString::to_string),
            );
        }
    }

    pub fn record_context_ready(
        &self,
        context_id: Option<u64>,
        model_instance_id: Option<u64>,
        strategy: Option<&str>,
        backend: PipelineResidencyBackend,
    ) {
        let mut state = self.lock();
        let reset = state.had_context;
        state.context_id = context_id;
        state.model_instance_id = model_instance_id;
        state.backend = backend;
        state.strategy = strategy.map(ToString::to_string);
        state.lifecycle.context_generation = state.lifecycle.context_generation.saturating_add(1);
        state.had_context = true;
        state.stage = HybridPipelineStage::Ready;
        state.active_request = None;
        state.lifecycle.context_ready_operations =
            state.lifecycle.context_ready_operations.saturating_add(1);
        if reset {
            state.lifecycle.context_reset_operations =
                state.lifecycle.context_reset_operations.saturating_add(1);
        }
        state.lifecycle.residual_clean = None;
        state.last_error = None;
        Self::push_event_locked(
            &mut state,
            PipelineSchedulingDecision::Admit,
            None,
            None,
            None,
            None,
            None,
            Some(if reset {
                "context ready (reset/replacement; residency reconciled from live readback)"
                    .to_string()
            } else {
                "context ready (residency reconciled from live readback)".to_string()
            }),
        );
    }

    pub fn record_context_failure(&self, detail: &str) {
        let mut state = self.lock();
        state.stage = HybridPipelineStage::Failed;
        state.last_error = Some(detail.to_string());
        Self::push_event_locked(
            &mut state,
            PipelineSchedulingDecision::Fail,
            None,
            Some(PipelineFailureKind::LoadFailed),
            None,
            None,
            None,
            Some(detail.to_string()),
        );
    }

    pub fn record_recovery_attempt(&self) {
        let mut state = self.lock();
        state.lifecycle.recovery_attempts = state.lifecycle.recovery_attempts.saturating_add(1);
        state.stage = HybridPipelineStage::Planning;
        Self::push_event_locked(
            &mut state,
            PipelineSchedulingDecision::Admit,
            None,
            None,
            None,
            None,
            None,
            Some("context recovery begin".to_string()),
        );
    }

    pub fn record_recovery_result(&self, ok: bool, detail: Option<&str>) {
        let mut state = self.lock();
        if ok {
            state.lifecycle.recovery_successes =
                state.lifecycle.recovery_successes.saturating_add(1);
            state.last_error = None;
        } else {
            state.lifecycle.recovery_failures = state.lifecycle.recovery_failures.saturating_add(1);
            state.stage = HybridPipelineStage::Failed;
            state.last_error = detail.map(ToString::to_string);
            Self::push_event_locked(
                &mut state,
                PipelineSchedulingDecision::Fail,
                Some(PipelineBackpressureReason::ProviderQuarantine.label()),
                Some(PipelineFailureKind::RecoveryRefused),
                None,
                None,
                None,
                detail.map(ToString::to_string),
            );
        }
    }

    pub fn record_unload_begin(&self) {
        let mut state = self.lock();
        state.stage = HybridPipelineStage::Draining;
        Self::push_event_locked(
            &mut state,
            PipelineSchedulingDecision::Release,
            None,
            None,
            None,
            None,
            None,
            Some("unload begin".to_string()),
        );
    }

    pub fn record_unload_result(
        &self,
        cleanup_ok: bool,
        residual_clean: Option<bool>,
        errors: &[String],
    ) {
        let mut state = self.lock();
        state.lifecycle.unload_operations = state.lifecycle.unload_operations.saturating_add(1);
        state.lifecycle.last_cleanup_ok = Some(cleanup_ok);
        state.lifecycle.residual_clean = residual_clean;
        state.lifecycle.last_unload_errors = errors.to_vec();
        state.context_id = None;
        state.model_instance_id = None;
        state.active_request = None;
        state.stage = if cleanup_ok && residual_clean != Some(false) {
            HybridPipelineStage::Released
        } else {
            HybridPipelineStage::Failed
        };
        if state.stage == HybridPipelineStage::Failed {
            let error_detail = if errors.is_empty() {
                "residual state after unload".to_string()
            } else {
                errors.join("; ")
            };
            state.last_error = Some(error_detail.clone());
            Self::push_event_locked(
                &mut state,
                PipelineSchedulingDecision::Fail,
                Some(PipelineBackpressureReason::ResidualOperation.label()),
                Some(PipelineFailureKind::CleanupResidual),
                None,
                None,
                None,
                Some(error_detail),
            );
        } else {
            state.last_error = None;
            Self::push_event_locked(
                &mut state,
                PipelineSchedulingDecision::Release,
                None,
                None,
                None,
                None,
                None,
                Some("unload complete; no residual".to_string()),
            );
        }
    }

    pub fn record_failure(
        &self,
        decision: PipelineSchedulingDecision,
        reason: Option<PipelineBackpressureReason>,
        kind: PipelineFailureKind,
        detail: &str,
    ) {
        let mut state = self.lock();
        state.last_error = Some(detail.to_string());
        if decision == PipelineSchedulingDecision::Fail {
            state.stage = HybridPipelineStage::Failed;
        }
        Self::push_event_locked(
            &mut state,
            decision,
            reason.map(|r| r.label()),
            Some(kind),
            None,
            None,
            None,
            Some(detail.to_string()),
        );
    }

    pub fn record_scheduling(
        &self,
        decision: PipelineSchedulingDecision,
        reason: Option<PipelineBackpressureReason>,
        layer: Option<u32>,
        window_id: Option<u64>,
        bytes: Option<u64>,
        detail: Option<&str>,
    ) {
        let mut state = self.lock();
        Self::push_event_locked(
            &mut state,
            decision,
            reason.map(|r| r.label()),
            None,
            layer,
            window_id,
            bytes,
            detail.map(ToString::to_string),
        );
    }

    pub fn record_backpressure(
        &self,
        reason: PipelineBackpressureReason,
        layer: Option<u32>,
        bytes: Option<u64>,
        detail: Option<&str>,
    ) {
        let mut state = self.lock();
        if let Some(active) = state.active_request.as_mut() {
            active.backpressure_waits = active.backpressure_waits.saturating_add(1);
        }
        Self::push_event_locked(
            &mut state,
            PipelineSchedulingDecision::Wait,
            Some(reason.label()),
            None,
            layer,
            None,
            bytes,
            detail.map(ToString::to_string),
        );
    }

    pub fn record_request_begin(&self, kind: &str, pending_pipeline_overlap: bool) {
        let mut state = self.lock();
        state.scheduling.requests_started = state.scheduling.requests_started.saturating_add(1);
        state.scheduling.request_kind = Some(kind.to_string());
        if pending_pipeline_overlap {
            state.scheduling.pending_pipeline_overlap_requests = state
                .scheduling
                .pending_pipeline_overlap_requests
                .saturating_add(1);
        }
        state.active_request = Some(ActiveRequest {
            pending_pipeline_overlap,
            backpressure_waits: 0,
            context_id: state.context_id,
            stage_before: state.stage,
        });
        state.stage = HybridPipelineStage::Executing;
        Self::push_event_locked(
            &mut state,
            PipelineSchedulingDecision::Admit,
            if pending_pipeline_overlap {
                Some(PipelineBackpressureReason::PendingStagingTransfer.label())
            } else {
                None
            },
            None,
            None,
            None,
            None,
            Some(format!(
                "request begin ({kind}){}",
                if pending_pipeline_overlap {
                    "; active selection while staged pending pipeline is in flight"
                } else {
                    ""
                }
            )),
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_request_finish(
        &self,
        kind: &str,
        outcome: PipelineRequestOutcome,
        decision: PipelineSchedulingDecision,
        reason: Option<PipelineBackpressureReason>,
        failure_kind: Option<PipelineFailureKind>,
        detail: Option<&str>,
        service_failed: bool,
        pending_pipeline: bool,
    ) -> HybridPipelineRequestReport {
        let mut state = self.lock();
        let active = state.active_request.take();
        let pending_overlap = active
            .as_ref()
            .map(|a| a.pending_pipeline_overlap)
            .unwrap_or(false);
        let waits = active.as_ref().map(|a| a.backpressure_waits).unwrap_or(0);
        let context_id = active
            .as_ref()
            .and_then(|a| a.context_id)
            .or(state.context_id);
        let stage_before = active
            .as_ref()
            .map(|a| a.stage_before)
            .unwrap_or(HybridPipelineStage::Ready);
        match outcome {
            PipelineRequestOutcome::Completed => {
                state.scheduling.requests_admitted =
                    state.scheduling.requests_admitted.saturating_add(1);
                state.scheduling.requests_completed =
                    state.scheduling.requests_completed.saturating_add(1);
            }
            PipelineRequestOutcome::Cancelled => {
                state.scheduling.requests_admitted =
                    state.scheduling.requests_admitted.saturating_add(1);
                state.scheduling.requests_cancelled =
                    state.scheduling.requests_cancelled.saturating_add(1);
            }
            PipelineRequestOutcome::Timeout => {
                state.scheduling.requests_admitted =
                    state.scheduling.requests_admitted.saturating_add(1);
                state.scheduling.requests_timeout =
                    state.scheduling.requests_timeout.saturating_add(1);
            }
            PipelineRequestOutcome::ResourceLimit => {
                state.scheduling.requests_admitted =
                    state.scheduling.requests_admitted.saturating_add(1);
                state.scheduling.requests_resource_limit =
                    state.scheduling.requests_resource_limit.saturating_add(1);
            }
            PipelineRequestOutcome::Rejected => {
                state.scheduling.requests_rejected =
                    state.scheduling.requests_rejected.saturating_add(1);
            }
            PipelineRequestOutcome::Failed => {
                state.scheduling.requests_failed =
                    state.scheduling.requests_failed.saturating_add(1);
            }
        }
        if let Some(kind) = failure_kind {
            state.scheduling.last_failure_kind = Some(kind.label().to_string());
        }
        if let Some(detail) = detail {
            state.scheduling.last_detail = Some(detail.to_string());
            if matches!(
                outcome,
                PipelineRequestOutcome::Failed | PipelineRequestOutcome::Rejected
            ) {
                state.last_error = Some(detail.to_string());
            }
        }
        state.stage = if service_failed {
            HybridPipelineStage::Failed
        } else if pending_pipeline {
            HybridPipelineStage::Transferring
        } else {
            HybridPipelineStage::Ready
        };
        let outcome_label = match outcome {
            PipelineRequestOutcome::Completed => "completed",
            PipelineRequestOutcome::Cancelled => "cancelled",
            PipelineRequestOutcome::Timeout => "timeout",
            PipelineRequestOutcome::ResourceLimit => "resource_limit",
            PipelineRequestOutcome::Rejected => "rejected",
            PipelineRequestOutcome::Failed => "failed",
        };
        Self::push_event_locked(
            &mut state,
            decision,
            reason.map(|r| r.label()),
            failure_kind,
            None,
            None,
            None,
            Some(format!(
                "request finish ({kind}) outcome={outcome_label}{}",
                detail
                    .map(|value| format!(" detail={value}"))
                    .unwrap_or_default()
            )),
        );
        HybridPipelineRequestReport {
            request_kind: kind.to_string(),
            outcome: outcome_label.to_string(),
            decision,
            reason: reason.map(|r| r.label().to_string()),
            failure_kind: failure_kind.map(|k| k.label().to_string()),
            pending_pipeline_overlap: pending_overlap,
            backpressure_waits: waits,
            detail: detail.map(ToString::to_string),
            context_id,
            stage_before,
            stage_after: state.stage,
        }
    }

    pub fn record_stage_prepare_begin(&self) {
        let mut state = self.lock();
        state.stage = HybridPipelineStage::Staging;
    }

    pub fn record_stage_prepare_result(
        &self,
        ok: bool,
        bytes: u64,
        pending: bool,
        error: Option<&str>,
    ) {
        let mut state = self.lock();
        state.scheduling.stage_prepare_operations =
            state.scheduling.stage_prepare_operations.saturating_add(1);
        if ok {
            state.stage = if pending {
                HybridPipelineStage::Transferring
            } else {
                HybridPipelineStage::Ready
            };
            state.last_error = None;
            Self::push_event_locked(
                &mut state,
                PipelineSchedulingDecision::Admit,
                None,
                None,
                None,
                None,
                Some(bytes),
                Some(format!(
                    "staged pipeline prepared bytes={bytes} pending={pending}"
                )),
            );
        } else {
            let detail = error.unwrap_or("staged pipeline prepare failed");
            state.scheduling.stage_prepare_failures =
                state.scheduling.stage_prepare_failures.saturating_add(1);
            let (decision, reason, kind) = classify_staging_error(detail);
            state.stage = HybridPipelineStage::Ready;
            state.last_error = Some(detail.to_string());
            Self::push_event_locked(
                &mut state,
                decision,
                reason.map(|r| r.label()),
                Some(kind),
                None,
                None,
                Some(bytes),
                Some(detail.to_string()),
            );
        }
    }

    pub fn record_stage_commit_begin(&self) {
        let mut state = self.lock();
        state.stage = HybridPipelineStage::Transferring;
        let _ = &mut state;
    }

    pub fn record_stage_commit_result(
        &self,
        ok: bool,
        bytes: u64,
        wait_ns: u64,
        in_flight_at_commit: bool,
        error: Option<&str>,
    ) {
        let mut state = self.lock();
        state.scheduling.stage_commit_operations =
            state.scheduling.stage_commit_operations.saturating_add(1);
        if in_flight_at_commit {
            state.scheduling.transfer_in_flight_at_commit_count = state
                .scheduling
                .transfer_in_flight_at_commit_count
                .saturating_add(1);
        }
        if in_flight_at_commit {
            Self::push_event_locked(
                &mut state,
                PipelineSchedulingDecision::Wait,
                Some(PipelineBackpressureReason::PendingStagingTransfer.label()),
                None,
                None,
                None,
                Some(bytes),
                Some("commit waited for staged transfer completion".to_string()),
            );
        }
        if ok {
            state.stage = HybridPipelineStage::Ready;
            state.scheduling.transfer_bytes_total =
                state.scheduling.transfer_bytes_total.saturating_add(bytes);
            state.scheduling.transfer_wait_ns_total = state
                .scheduling
                .transfer_wait_ns_total
                .saturating_add(wait_ns);
            state.last_error = None;
            Self::push_event_locked(
                &mut state,
                PipelineSchedulingDecision::Admit,
                None,
                None,
                None,
                None,
                Some(bytes),
                Some(format!(
                    "staged pipeline committed bytes={bytes} wait_ns={wait_ns}"
                )),
            );
        } else {
            let detail = error.unwrap_or("staged pipeline commit failed");
            state.scheduling.stage_commit_failures =
                state.scheduling.stage_commit_failures.saturating_add(1);
            let (decision, reason, kind) = classify_staging_error(detail);
            state.stage = HybridPipelineStage::Ready;
            state.last_error = Some(detail.to_string());
            Self::push_event_locked(
                &mut state,
                decision,
                reason.map(|r| r.label()),
                Some(kind),
                None,
                None,
                Some(bytes),
                Some(detail.to_string()),
            );
        }
    }

    pub fn record_stage_abort(&self, detail: Option<&str>) {
        let mut state = self.lock();
        state.scheduling.stage_abort_operations =
            state.scheduling.stage_abort_operations.saturating_add(1);
        state.stage = HybridPipelineStage::Ready;
        Self::push_event_locked(
            &mut state,
            PipelineSchedulingDecision::Cancel,
            None,
            None,
            None,
            None,
            None,
            Some(
                detail
                    .unwrap_or("staged pipeline aborted; active selection preserved")
                    .to_string(),
            ),
        );
    }

    pub fn record_expert_window_admitted(
        &self,
        layer: u32,
        window_id: u64,
        hits: u64,
        misses: u64,
        evicted_units: u64,
        experts: u64,
        bytes_loaded: u64,
        staging_bytes: u64,
        provider_jobs: u64,
    ) {
        let mut state = self.lock();
        let (decision, detail) = if hits > 0 && misses == 0 {
            (
                PipelineSchedulingDecision::ReuseResident,
                format!("layer {layer} window {window_id} reused {hits} resident expert(s)"),
            )
        } else if misses > 0 && evicted_units > 0 {
            (
                PipelineSchedulingDecision::EvictAndAdmit,
                format!(
                    "layer {layer} window {window_id} loaded {misses} expert(s), evicted {evicted_units}, read {bytes_loaded} B, provider_jobs={provider_jobs}, staging={staging_bytes} B"
                ),
            )
        } else {
            (
                PipelineSchedulingDecision::Admit,
                format!(
                    "layer {layer} window {window_id} admitted {experts} expert(s): hits={hits} misses={misses} loaded={bytes_loaded} B provider_jobs={provider_jobs} staging={staging_bytes} B"
                ),
            )
        };
        Self::push_event_locked(
            &mut state,
            decision,
            None,
            None,
            Some(layer),
            Some(window_id),
            Some(bytes_loaded),
            Some(detail),
        );
    }

    pub fn record_expert_window_released(
        &self,
        layer: u32,
        window_id: u64,
        cancelled: bool,
        cleanup_ok: bool,
        detail: Option<&str>,
    ) {
        let mut state = self.lock();
        let (decision, reason, kind) = if cleanup_ok {
            (
                if cancelled {
                    PipelineSchedulingDecision::Cancel
                } else {
                    PipelineSchedulingDecision::Release
                },
                None,
                None,
            )
        } else {
            (
                PipelineSchedulingDecision::Fail,
                Some(PipelineBackpressureReason::ResidualOperation),
                Some(PipelineFailureKind::CleanupResidual),
            )
        };
        if !cleanup_ok {
            state.last_error = detail.map(ToString::to_string);
        }
        Self::push_event_locked(
            &mut state,
            decision,
            reason.map(|r| r.label()),
            kind,
            Some(layer),
            Some(window_id),
            None,
            Some(
                detail
                    .map(ToString::to_string)
                    .unwrap_or_else(|| {
                        format!(
                            "layer {layer} window {window_id} released cancelled={cancelled} cleanup_ok={cleanup_ok}"
                        )
                    }),
            ),
        );
    }

    pub fn record_expert_window_rejected(&self, layer: u32, error: &str) {
        let mut state = self.lock();
        let (decision, reason, kind) = classify_bridge_error(error);
        state.last_error = Some(error.to_string());
        Self::push_event_locked(
            &mut state,
            decision,
            reason.map(|r| r.label()),
            Some(kind),
            Some(layer),
            None,
            None,
            Some(error.to_string()),
        );
    }

    pub fn record_staging_failure_decision(
        &self,
        decision: PipelineSchedulingDecision,
        reason: Option<PipelineBackpressureReason>,
        detail: &str,
    ) {
        let mut state = self.lock();
        state.last_error = Some(detail.to_string());
        Self::push_event_locked(
            &mut state,
            decision,
            reason.map(|r| r.label()),
            None,
            None,
            None,
            None,
            Some(detail.to_string()),
        );
    }

    pub fn snapshot(&self) -> HybridPipelineCoordinatorSnapshot {
        let state = self.lock();
        HybridPipelineCoordinatorSnapshot {
            stage: state.stage,
            backend: state.backend,
            strategy: state.strategy.clone(),
            context_id: state.context_id,
            model_instance_id: state.model_instance_id,
            scheduling: state.scheduling.clone(),
            lifecycle: state.lifecycle.clone(),
            events_capacity: HYBRID_PIPELINE_EVENT_CAPACITY,
            events_total: state.events_total,
            events_evicted: state.events_evicted,
            events: state.events.iter().cloned().collect(),
            last_error: state.last_error.clone(),
        }
    }

    pub fn current_stage(&self) -> HybridPipelineStage {
        self.lock().stage
    }
}

/// Build a compact reference to a provider safety observation for pipeline
/// diagnostics without altering provider facts.
pub fn safety_summary_flags(safety: &ProviderSafetyObservation) -> (bool, bool) {
    let requires_recovery = safety.requires_recovery();
    (
        !requires_recovery && !safety.requires_process_restart(),
        requires_recovery,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_safety(healthy: bool) -> ProviderSafetyObservation {
        if healthy {
            ProviderSafetyObservation {
                context_id: Some(1),
                context_health: Some("healthy".to_string()),
                model_health: Some("healthy".to_string()),
                context_can_decode: Some(true),
                context_can_destroy_cleanly: Some(true),
                model_can_open_context: Some(true),
                model_can_destroy_cleanly: Some(true),
                ..ProviderSafetyObservation::default()
            }
        } else {
            ProviderSafetyObservation {
                context_id: Some(1),
                context_health: Some("quarantined".to_string()),
                context_can_decode: Some(false),
                context_can_destroy_cleanly: Some(false),
                context_recovery: Some("process_restart".to_string()),
                process_restart_required: true,
                ..ProviderSafetyObservation::default()
            }
        }
    }

    #[test]
    fn safety_flags_reflect_provider_recovery_state() {
        let (ok, recovery) = safety_summary_flags(&sample_safety(true));
        assert!(ok);
        assert!(!recovery);
        let (ok, recovery) = safety_summary_flags(&sample_safety(false));
        assert!(!ok);
        assert!(recovery);
    }

    #[test]
    fn scheduling_rules_are_ordered_and_explicit() {
        let base = ExpertDemandSchedulingInput {
            required_bytes: 1024,
            cache_capacity_bytes: 4096,
            resident_bytes: 1024,
            requested_experts: 2,
            resident_experts: 0,
            pending_jobs: 0,
            max_pending_jobs: 2,
            staging_bytes: 0,
            max_staging_bytes: 4096,
            device_remaining_bytes: Some(4096),
            provider_safe: true,
        };
        assert_eq!(
            plan_expert_demand(&base).0,
            PipelineSchedulingDecision::Admit
        );
        let mut reuse = base.clone();
        reuse.resident_experts = 2;
        assert_eq!(
            plan_expert_demand(&reuse).0,
            PipelineSchedulingDecision::ReuseResident
        );
        let mut evict = base.clone();
        evict.resident_bytes = 3800;
        assert_eq!(
            plan_expert_demand(&evict).0,
            PipelineSchedulingDecision::EvictAndAdmit
        );
        let mut wait_pending = base.clone();
        wait_pending.pending_jobs = 2;
        let (decision, reason, _) = plan_expert_demand(&wait_pending);
        assert_eq!(decision, PipelineSchedulingDecision::Wait);
        assert_eq!(
            reason,
            Some(PipelineBackpressureReason::ProviderAsyncPendingLimit)
        );
        let mut wait_staging = base.clone();
        wait_staging.staging_bytes = 3500;
        let (decision, reason, _) = plan_expert_demand(&wait_staging);
        assert_eq!(decision, PipelineSchedulingDecision::Wait);
        assert_eq!(
            reason,
            Some(PipelineBackpressureReason::HostStagingBytesLimit)
        );
        let mut reject_capacity = base.clone();
        reject_capacity.required_bytes = 5000;
        let (decision, reason, kind) = plan_expert_demand(&reject_capacity);
        assert_eq!(decision, PipelineSchedulingDecision::Reject);
        assert_eq!(reason, Some(PipelineBackpressureReason::CacheCapacity));
        assert_eq!(kind, Some(PipelineFailureKind::DemandRejected));
        let mut reject_device = base.clone();
        reject_device.device_remaining_bytes = Some(512);
        let (decision, reason, _) = plan_expert_demand(&reject_device);
        assert_eq!(decision, PipelineSchedulingDecision::Reject);
        assert_eq!(reason, Some(PipelineBackpressureReason::DeviceBudget));
        let mut unsafe_provider = base;
        unsafe_provider.provider_safe = false;
        let (decision, reason, kind) = plan_expert_demand(&unsafe_provider);
        assert_eq!(decision, PipelineSchedulingDecision::Fail);
        assert_eq!(reason, Some(PipelineBackpressureReason::ProviderQuarantine));
        assert_eq!(kind, Some(PipelineFailureKind::ProviderQuarantine));
    }

    #[test]
    fn error_classification_is_fail_closed() {
        let (decision, reason, kind) =
            classify_bridge_error("expert window requires 2048 bytes but capacity is 1024");
        assert_eq!(decision, PipelineSchedulingDecision::Reject);
        assert_eq!(reason, Some(PipelineBackpressureReason::CacheCapacity));
        assert_eq!(kind, PipelineFailureKind::DemandRejected);
        let (decision, reason, _) = classify_bridge_error("device budget reservation rejected");
        assert_eq!(decision, PipelineSchedulingDecision::Reject);
        assert_eq!(reason, Some(PipelineBackpressureReason::DeviceBudget));
        let (decision, reason, _) =
            classify_bridge_error("host staging reservation exceeds budget");
        assert_eq!(decision, PipelineSchedulingDecision::Reject);
        assert_eq!(
            reason,
            Some(PipelineBackpressureReason::HostStagingBytesLimit)
        );
        let (decision, reason, kind) = classify_bridge_error("provider safety latch quarantined");
        assert_eq!(decision, PipelineSchedulingDecision::Fail);
        assert_eq!(reason, Some(PipelineBackpressureReason::ProviderQuarantine));
        assert_eq!(kind, PipelineFailureKind::ProviderQuarantine);

        let (decision, reason, kind) =
            classify_staging_error("staged pipeline plan rejected: required exceeds budget");
        assert_eq!(decision, PipelineSchedulingDecision::Reject);
        assert_eq!(reason, Some(PipelineBackpressureReason::HostStagingBudget));
        assert_eq!(kind, PipelineFailureKind::StagePlanRejected);
    }

    #[test]
    fn coordinator_tracks_lifecycle_requests_events_and_bounded_ring() {
        let coordinator = HybridPipelineCoordinator::new();
        coordinator.record_load_begin();
        coordinator.record_load_result(true, false, None);
        coordinator.record_context_ready(
            Some(1),
            Some(1),
            Some("cpu_bounded"),
            PipelineResidencyBackend::CpuBounded,
        );
        coordinator.record_request_begin("bounded", false);
        coordinator.record_backpressure(
            PipelineBackpressureReason::ProviderAsyncPendingLimit,
            Some(2),
            Some(1024),
            Some("drain oldest pending upload"),
        );
        let report = coordinator.record_request_finish(
            "bounded",
            PipelineRequestOutcome::Completed,
            PipelineSchedulingDecision::Admit,
            None,
            None,
            None,
            false,
            false,
        );
        assert_eq!(report.backpressure_waits, 1);
        assert_eq!(report.stage_before, HybridPipelineStage::Ready);
        assert_eq!(report.stage_after, HybridPipelineStage::Ready);
        coordinator.record_context_ready(
            Some(2),
            Some(1),
            Some("cpu_bounded"),
            PipelineResidencyBackend::CpuBounded,
        );
        let snapshot = coordinator.snapshot();
        assert_eq!(snapshot.lifecycle.context_ready_operations, 2);
        assert_eq!(snapshot.lifecycle.context_reset_operations, 1);
        assert_eq!(snapshot.lifecycle.context_generation, 2);
        assert_eq!(snapshot.context_id, Some(2));
        assert_eq!(snapshot.scheduling.requests_started, 1);
        assert_eq!(snapshot.scheduling.requests_completed, 1);
        assert_eq!(
            snapshot
                .scheduling
                .backpressure
                .get("provider_async_pending_limit"),
            Some(&1)
        );
        assert_eq!(snapshot.events_capacity, HYBRID_PIPELINE_EVENT_CAPACITY);
        coordinator.record_unload_begin();
        coordinator.record_unload_result(true, Some(true), &[]);
        let snapshot = coordinator.snapshot();
        assert_eq!(snapshot.stage, HybridPipelineStage::Released);
        assert_eq!(snapshot.context_id, None);
        assert_eq!(snapshot.lifecycle.unload_operations, 1);
        assert_eq!(snapshot.lifecycle.last_cleanup_ok, Some(true));
        assert_eq!(snapshot.lifecycle.residual_clean, Some(true));

        // Event ring is explicitly bounded and tracks evictions.
        let before_ring = coordinator.snapshot();
        let evicted_before = before_ring.events_evicted;
        let total_before = before_ring.events_total;
        for index in 0..(HYBRID_PIPELINE_EVENT_CAPACITY + 10) {
            coordinator.record_scheduling(
                PipelineSchedulingDecision::Admit,
                None,
                Some(index as u32),
                Some(index as u64),
                Some(1),
                Some("ring test"),
            );
        }
        let snapshot = coordinator.snapshot();
        assert_eq!(snapshot.events.len(), HYBRID_PIPELINE_EVENT_CAPACITY);
        assert_eq!(
            snapshot.events_evicted,
            evicted_before
                + (total_before + HYBRID_PIPELINE_EVENT_CAPACITY as u64 + 10)
                    .saturating_sub(HYBRID_PIPELINE_EVENT_CAPACITY as u64)
        );
        assert_eq!(
            snapshot.events_total,
            snapshot.events_capacity as u64 + snapshot.events_evicted
        );
    }

    #[test]
    fn unload_with_residual_marks_pipeline_failed() {
        let coordinator = HybridPipelineCoordinator::new();
        coordinator.record_load_begin();
        coordinator.record_load_result(true, false, None);
        coordinator.record_unload_begin();
        coordinator.record_unload_result(
            false,
            Some(false),
            &["residual active window".to_string()],
        );
        let snapshot = coordinator.snapshot();
        assert_eq!(snapshot.stage, HybridPipelineStage::Failed);
        assert_eq!(snapshot.lifecycle.residual_clean, Some(false));
        assert_eq!(snapshot.lifecycle.last_unload_errors.len(), 1);
        assert_eq!(
            snapshot.scheduling.last_failure_kind.as_deref(),
            Some("cleanup_residual")
        );
    }
}
