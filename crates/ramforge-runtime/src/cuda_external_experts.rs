//! RAMforge ownership/accounting layer for forgeCORE R12.3 CUDA external
//! routed-expert buffers.
//!
//! RAMforge owns device-buffer admission, the separate per-device
//! `DeviceMemoryBudget` ledger, resource-to-expert mapping, explicit binding
//! policy, unbind/release orchestration, deferred-release polling and bounded
//! diagnostics. forgeCORE owns native device allocation/view identity,
//! external expert resource registration, group binding/replacement,
//! native CUDA `MUL_MAT_ID` consumption observations and release completion.
//!
//! Binding in this module occurs at explicit quiescent execution boundaries;
//! it is not callback-scoped CUDA demand-time loading. The established
//! hardware proof for R12.3 is F32 routed experts on the tiny-qwen2moe
//! fixture, so this bounded manager rejects non-F32 expert slices rather than
//! claiming untested quantized/F16/BF16 CUDA expert support.
//!
//! FC-ASYNC-02 adds a narrow asynchronous H2D upload consumer on top of the
//! pinned forgeCORE `GpuExpertTransferJob` contract (version 1). RAMforge owns
//! bounded pending/staging admission, device-budget charging, policy job ids,
//! pinned-staging ownership, completion polling/registration orchestration and
//! fail-closed retention; forgeCORE owns provider job identity, explicit native
//! retention, stream/fence completion proof, shutdown gating and completion-time
//! transfer accounting. Only already-registered resources can be bound; the
//! upload is not automatically published, and this module makes no scheduler,
//! prefetch, overlap, in-flight cancellation or performance claim.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use forge_core::{
    DType, GpuBuffer, GpuCancellableSubmission, GpuCancellationOutcome, GpuCancellationRequest,
    GpuDeviceId, GpuError, GpuExpertBufferDescriptor, GpuExpertTransferJob,
    GpuExpertTransferJobId, GpuExpertTransferSnapshot, GpuExpertTransferState, GpuMemoryAccess,
    GpuRuntime, GpuStreamKind, GpuTransferAccounting, GpuTransferRequest,
    NativeStreamingObservation, NativeStreamingPlacement, NativeStreamingReleaseCompletion,
    NativeStreamingReleaseState, NativeStreamingResourceRef, NativeStreamingState,
    GPU_CANCELLATION_CONTRACT_VERSION, GPU_EXPERT_TRANSFER_CONTRACT_VERSION,
    GPU_OWNER_RETIREMENT_CONTRACT_VERSION, GPU_SESSION_RETIREMENT_CONTRACT_VERSION,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::device_budget::{DeviceBudgetError, DeviceBudgetSnapshot, DeviceMemoryBudget};
use crate::forgecore::{ForgeCoreAdapterError, ForgeCoreSession, ProviderSafetyObservation};
use crate::gpu_runtime::{GpuDeviceSnapshot, R12GpuRuntime};

pub const CUDA_EXTERNAL_EXPERT_SCHEMA_VERSION: u32 = 1;

/// Version of the RAMforge async expert-transfer consumer contract.
pub const CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION: u32 = 1;
/// Default bounded number of unresolved async expert-upload jobs per manager.
pub const DEFAULT_MAX_ASYNC_EXPERT_TRANSFERS: usize = 16;
/// Default bounded host staging bytes owned by async expert-upload jobs.
pub const DEFAULT_MAX_ASYNC_EXPERT_STAGING_BYTES: u64 = 64 * 1024 * 1024;
/// Bounded RAMforge terminal async upload metadata history.
pub const MAX_ASYNC_EXPERT_TRANSFER_HISTORY: usize = 64;
/// Default bounded number of active async expert-transfer publication groups.
pub const DEFAULT_MAX_ASYNC_EXPERT_GROUPS: usize = 16;
/// Bounded RAMforge terminal async group metadata history.
pub const MAX_ASYNC_EXPERT_GROUP_HISTORY: usize = 64;

/// Serializable mirror of forgeCORE's additive cancellation/abandonment
/// outcome contract (`GPU_CANCELLATION_CONTRACT_VERSION = 1`). No variant
/// claims that an already-enqueued CUDA operation was interrupted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaCancellationOutcome {
    CancelledBeforeSubmission,
    CancelledResourcesReleased,
    CancellationRequestedNotInterruptible,
    CompletedBeforeCancellation,
    AbandonedPendingCompletion,
    FailedRolledBack,
    FailedRetained,
}

impl CudaCancellationOutcome {
    pub fn label(self) -> &'static str {
        match self {
            Self::CancelledBeforeSubmission => "cancelled_before_submission",
            Self::CancelledResourcesReleased => "cancelled_resources_released",
            Self::CancellationRequestedNotInterruptible => {
                "cancellation_requested_not_interruptible"
            }
            Self::CompletedBeforeCancellation => "completed_before_cancellation",
            Self::AbandonedPendingCompletion => "abandoned_pending_completion",
            Self::FailedRolledBack => "failed_rolled_back",
            Self::FailedRetained => "failed_retained",
        }
    }
}

impl From<GpuCancellationOutcome> for CudaCancellationOutcome {
    fn from(outcome: GpuCancellationOutcome) -> Self {
        match outcome {
            GpuCancellationOutcome::CancelledBeforeSubmission => Self::CancelledBeforeSubmission,
            GpuCancellationOutcome::CancelledResourcesReleased => Self::CancelledResourcesReleased,
            GpuCancellationOutcome::CancellationRequestedNotInterruptible => {
                Self::CancellationRequestedNotInterruptible
            }
            GpuCancellationOutcome::CompletedBeforeCancellation => Self::CompletedBeforeCancellation,
            GpuCancellationOutcome::AbandonedPendingCompletion => Self::AbandonedPendingCompletion,
            GpuCancellationOutcome::FailedRolledBack => Self::FailedRolledBack,
            GpuCancellationOutcome::FailedRetained => Self::FailedRetained,
            _ => Self::FailedRetained,
        }
    }
}

#[derive(Debug, Error)]
pub enum CudaExternalExpertError {
    #[error(transparent)]
    Budget(#[from] DeviceBudgetError),
    #[error(transparent)]
    ForgeCore(#[from] ForgeCoreAdapterError),
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error("invalid CUDA external expert configuration: {0}")]
    InvalidConfiguration(String),
    #[error("unsupported CUDA external expert request: {0}")]
    Unsupported(String),
    #[error("duplicate CUDA external expert resource: {0}")]
    Duplicate(String),
    #[error("CUDA external expert resource not found: {0}")]
    NotFound(String),
    #[error("invalid CUDA external expert state: {0}")]
    InvalidState(String),
    #[error("stale CUDA external expert binding generation: {0}")]
    StaleGeneration(String),
    #[error("CUDA external expert cleanup incomplete: {0}")]
    CleanupIncomplete(String),
    #[error("CUDA external expert pending release timeout: {0}")]
    PendingReleaseTimeout(String),
    #[error("CUDA external expert admission rejected: {0}")]
    Busy(String),
    #[error("CUDA external expert provider requires context recovery/process restart (quarantine/retained state): {0}")]
    ProviderQuarantined(String),
}

fn external_expert_provider_error(
    session: &ForgeCoreSession,
    operation: &str,
    error: ForgeCoreAdapterError,
) -> CudaExternalExpertError {
    let safety = session.provider_safety_observation();
    if safety.requires_recovery()
        || safety.requires_process_restart()
        || error.to_string().contains("FailedRetained")
    {
        CudaExternalExpertError::ProviderQuarantined(format!(
            "{operation}: {error}; provider safety requires context recovery/process restart: {}",
            safety.summary()
        ))
    } else {
        CudaExternalExpertError::ForgeCore(error)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaExternalExpertResourceState {
    Registered,
    PendingRelease,
}

impl CudaExternalExpertResourceState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Registered => "registered",
            Self::PendingRelease => "pending-release",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaExternalExpertStats {
    pub resources_registered_total: u64,
    pub resources_live: u32,
    pub resources_bound: u32,
    pub bound_tensors: u32,
    pub pending_releases: u32,
    pub bind_operations: u64,
    pub replace_operations: u64,
    pub unbind_operations: u64,
    pub release_requests: u64,
    pub releases_deferred: u64,
    pub releases_finalized: u64,
    pub bytes_reserved_total: u64,
    pub bytes_released_total: u64,
    pub overwrite_operations: u64,
    pub overwrite_bytes_total: u64,
    pub budget_rejections: u64,
    pub last_error: Option<String>,
}

/// Request to register one external CUDA routed-expert slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaExternalExpertSlice<'a> {
    pub tensor_name: &'a str,
    pub layer: u32,
    pub expert: u32,
    pub n_expert: u32,
    pub dtype: DType,
    pub shape: [usize; 2],
    pub bytes: &'a [u8],
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaExternalExpertRegistrationReport {
    pub schema_version: u32,
    pub resource_id: u64,
    pub resource_generation: u64,
    pub tensor_name: String,
    pub layer: u32,
    pub expert: u32,
    pub n_expert: u32,
    pub dtype: String,
    pub shape: [usize; 2],
    pub byte_size: u64,
    pub placement: String,
    pub direct_pointer_binding_verified: bool,
    pub copied_bytes: u64,
    pub budget_used_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaExternalExpertBindReport {
    pub schema_version: u32,
    pub tensor_name: String,
    pub requested_experts: Vec<u32>,
    pub bound_experts: Vec<u32>,
    pub binding_generation: u64,
    pub bound_count: u64,
    pub replaced_count: u64,
    pub removed_count: u64,
    pub copied_bytes: u64,
    pub replaced_previous_group: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaExternalExpertUnbindReport {
    pub schema_version: u32,
    pub tensor_name: String,
    pub unbound_experts: Vec<u32>,
    pub binding_generation: u64,
    pub removed_count: u64,
    pub released_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaExternalExpertReleaseReport {
    pub schema_version: u32,
    pub resource_id: u64,
    pub resource_generation: u64,
    pub tensor_name: String,
    pub expert: u32,
    pub was_bound: bool,
    pub deferred: bool,
    pub state: String,
    pub pending_releases: u32,
    pub budget_used_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaExternalExpertDrainReport {
    pub schema_version: u32,
    pub finalized: u32,
    pub pending: u32,
    pub timed_out: bool,
    pub budget_used_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaExternalExpertCleanupReport {
    pub schema_version: u32,
    pub complete: bool,
    pub resources_remaining: u32,
    pub bound_tensors_remaining: u32,
    pub pending_releases_remaining: u32,
    pub errors: Vec<String>,
    pub budget_after: DeviceBudgetSnapshot,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaExternalExpertTensorBindingSnapshot {
    pub tensor_name: String,
    pub bound_experts: Vec<u32>,
    pub binding_generation: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaExternalExpertResourceSnapshot {
    pub resource_id: u64,
    pub resource_generation: u64,
    pub tensor_name: String,
    pub layer: u32,
    pub expert: u32,
    pub n_expert: u32,
    pub dtype: String,
    pub shape: [usize; 2],
    pub byte_size: u64,
    pub state: String,
    pub bound: bool,
    pub binding_generation: u64,
    pub consume_count: u64,
    pub copied_bytes: u64,
    pub placement: Option<String>,
    pub ownership: Option<String>,
    pub direct_pointer_binding_verified: bool,
    pub owner_view_count: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaExternalExpertNativeStateSnapshot {
    pub contract_version: u32,
    pub live_resources: u32,
    pub bound_resources: u32,
    pub active_readers: u32,
    pub active_writers: u32,
    pub inflight_operations: u32,
    pub total_consumptions: u64,
    pub copied_bytes: u64,
    pub deferred_releases: u64,
    pub immediate_releases: u64,
    pub destroyed_resources: u64,
    pub binding_generation: u64,
    pub shutdown: bool,
}

impl From<NativeStreamingState> for CudaExternalExpertNativeStateSnapshot {
    fn from(value: NativeStreamingState) -> Self {
        Self {
            contract_version: value.contract_version,
            live_resources: value.live_resources,
            bound_resources: value.bound_resources,
            active_readers: value.active_readers,
            active_writers: value.active_writers,
            inflight_operations: value.inflight_operations,
            total_consumptions: value.total_consumptions,
            copied_bytes: value.copied_bytes,
            deferred_releases: value.deferred_releases,
            immediate_releases: value.immediate_releases,
            destroyed_resources: value.destroyed_resources,
            binding_generation: value.binding_generation,
            shutdown: value.shutdown,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaExternalExpertSnapshot {
    pub schema_version: u32,
    pub stats: CudaExternalExpertStats,
    pub resources: Vec<CudaExternalExpertResourceSnapshot>,
    pub tensor_bindings: Vec<CudaExternalExpertTensorBindingSnapshot>,
    pub budget: DeviceBudgetSnapshot,
    pub native_state: Option<CudaExternalExpertNativeStateSnapshot>,
    #[serde(default)]
    pub provider_safety: Option<ProviderSafetyObservation>,
}

/// Provider/caller-visible state of one RAMforge async expert-upload job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaAsyncExpertTransferState {
    Pending,
    Completed,
    FailedRetained,
}

impl CudaAsyncExpertTransferState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Completed => "completed",
            Self::FailedRetained => "failed_retained",
        }
    }
}

/// Stable RAMforge snapshot of one async expert-upload job, including exact
/// provider identity and provider completion-time accounting facts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaAsyncExpertTransferReport {
    pub schema_version: u32,
    pub policy_job_id: u64,
    pub provider_runtime_epoch: u64,
    pub provider_job_id: u64,
    pub provider_job_generation: u64,
    pub provider_contract_version: u32,
    pub state: CudaAsyncExpertTransferState,
    pub resource_id: u64,
    pub resource_generation: u64,
    pub tensor_name: String,
    pub layer: u32,
    pub expert: u32,
    pub byte_size: u64,
    pub provider_stream_id: u64,
    pub provider_completion_event_id: u64,
    pub submitted_ns: u64,
    pub terminal_ns: Option<u64>,
    pub submitted_bytes: u64,
    pub completed_bytes: u64,
    pub failed_bytes: u64,
    pub unknown_bytes: u64,
    pub inflight_bytes: u64,
    pub provider_source_retained: bool,
    pub provider_destination_retained: bool,
    pub provider_retentions_released: bool,
    pub staging_released: bool,
    pub device_budget_committed: bool,
    pub failure: Option<String>,
    #[serde(default)]
    pub cancellation_requested: bool,
    #[serde(default)]
    pub last_cancellation_outcome: Option<CudaCancellationOutcome>,
    #[serde(default)]
    pub abandoned: bool,
}

/// Result of one additive cancellable async expert submission. A cancelled
/// submission has no provider job, no pending manager job, and no charged
/// staging/device budget; a submitted variant contains the normal pending
/// report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
#[allow(clippy::large_enum_variant)]
pub enum CudaAsyncExpertTransferSubmissionResult {
    Submitted { submission: CudaAsyncExpertTransferSubmission },
    Cancelled {
        schema_version: u32,
        policy_job_id: u64,
        cancellation_contract_version: u32,
        provider_contract_version: u32,
        cancellation_outcome: CudaCancellationOutcome,
        provider_submission_committed: bool,
        resources_released: bool,
        pending_jobs: u32,
        staging_bytes_outstanding: u64,
        device_budget_used_bytes: u64,
    },
}

/// Submission result returned after RAMforge admission and provider job
/// creation. The returned state is always `Pending`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaAsyncExpertTransferSubmission {
    pub schema_version: u32,
    pub policy_job_id: u64,
    pub report: CudaAsyncExpertTransferReport,
    pub pending_jobs: u32,
    pub staging_bytes_outstanding: u64,
    pub device_budget_used_bytes: u64,
}

/// Bounded RAMforge async expert-transfer policy/admission counters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaAsyncExpertTransferStats {
    pub schema_version: u32,
    pub submitted_jobs: u64,
    pub completed_jobs: u64,
    pub failed_jobs: u64,
    pub pending_jobs: u32,
    pub retained_failed_jobs: u64,
    pub submitted_bytes: u64,
    pub completed_bytes: u64,
    pub failed_bytes: u64,
    pub unknown_bytes: u64,
    pub staging_bytes_outstanding: u64,
    pub staging_bytes_peak: u64,
    pub max_staging_bytes: u64,
    pub max_pending_jobs: usize,
    pub cancellation_requests: u64,
    pub cancellation_unsupported: u64,
    pub admission_rejections: u64,
    pub staging_admission_rejections: u64,
    pub device_budget_rejections: u64,
    pub completed_resource_registrations: u64,
    pub history_entries: usize,
    pub history_capacity: usize,
    pub history_evictions: u64,
    pub last_error: Option<String>,
    #[serde(default)]
    pub cancelled_before_submission: u64,
    #[serde(default)]
    pub cancellation_requested_not_interruptible: u64,
    #[serde(default)]
    pub completed_before_cancellation: u64,
    #[serde(default)]
    pub abandoned_jobs: u32,
    #[serde(default)]
    pub abandoned_bytes_outstanding: u64,
    #[serde(default)]
    pub abandoned_completed_and_released: u64,
    #[serde(default)]
    pub abandoned_failed_retained: u64,
    #[serde(default)]
    pub process_restart_required: bool,
}

/// Non-blocking drain/poll result for RAMforge async expert uploads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaAsyncExpertTransferDrainReport {
    pub schema_version: u32,
    pub pending_jobs: u32,
    pub completed_now: u32,
    pub failed_now: u32,
    pub timed_out: bool,
    pub failed_closed: bool,
    pub staging_bytes_outstanding: u64,
    pub device_budget_used_bytes: u64,
    pub history_entries: usize,
    pub history_evictions: u64,
    pub last_error: Option<String>,
    #[serde(default)]
    pub abandoned_pending_jobs: u32,
    #[serde(default)]
    pub abandoned_released_now: u32,
    #[serde(default)]
    pub abandoned_failed_now: u32,
}

/// RAMforge cancellation request result. Current provider CUDA copies have no
/// in-flight cancellation: pending jobs stay pending/retained and unchanged.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaAsyncExpertCancellationReport {
    pub schema_version: u32,
    pub policy_job_id: u64,
    pub provider_runtime_epoch: u64,
    pub provider_job_id: u64,
    pub provider_job_generation: u64,
    pub state: CudaAsyncExpertTransferState,
    pub in_flight_cancellation_supported: bool,
    pub state_unchanged: bool,
    pub staging_bytes_outstanding: u64,
    pub device_budget_used_bytes: u64,
    #[serde(default)]
    pub cancellation_contract_version: u32,
    #[serde(default)]
    pub cancellation_outcome: Option<CudaCancellationOutcome>,
    #[serde(default)]
    pub provider_submission_committed: bool,
}

/// Explicit caller-abandonment result for one provider-scheduled async expert
/// upload. Pending abandonment retains provider reservations, pinned staging,
/// device owner and device-budget charge until the provider terminal record is
/// observed by an owner-thread drain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaAsyncExpertAbandonmentReport {
    pub schema_version: u32,
    pub policy_job_id: u64,
    pub provider_runtime_epoch: u64,
    pub provider_job_id: u64,
    pub provider_job_generation: u64,
    pub cancellation_contract_version: u32,
    pub cancellation_outcome: CudaCancellationOutcome,
    pub abandoned_pending_jobs: u32,
    pub abandoned_bytes_outstanding: u64,
    pub staging_bytes_outstanding: u64,
    pub device_budget_used_bytes: u64,
    pub terminal_released: bool,
    pub failed_retained: bool,
    pub process_restart_required: bool,
}

/// Truthful lifecycle summary distinguishing active provider work,
/// non-interruptible cancellation requests, abandoned-but-retained work,
/// failed-retained/restart state and released terminal work.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaAsyncExpertLifecycleDiagnostics {
    pub schema_version: u32,
    pub cancellation_contract_version: u32,
    pub provider_contract_version: u32,
    pub owner_retirement_contract_version: u32,
    pub session_retirement_contract_version: u32,
    pub running_jobs: u32,
    pub cancellation_requested_not_interruptible: u64,
    pub completed_before_cancellation: u64,
    pub cancelled_before_submission: u64,
    pub abandoned_retained_jobs: u32,
    pub abandoned_bytes_outstanding: u64,
    pub failed_retained_jobs: u64,
    pub process_restart_required: bool,
    pub session_shutdown_blocked: bool,
    pub fully_released_terminal_jobs: u64,
}

/// Serializable mirror of provider completion-time transfer accounting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaAsyncProviderAccountingSnapshot {
    pub submitted_operations: u64,
    pub submitted_bytes: u64,
    pub completed_operations: u64,
    pub completed_bytes: u64,
    pub failed_operations: u64,
    pub failed_bytes: u64,
    pub unknown_bytes: u64,
    pub inflight_operations: u64,
    pub quarantined_operations: u64,
}

impl From<GpuTransferAccounting> for CudaAsyncProviderAccountingSnapshot {
    fn from(value: GpuTransferAccounting) -> Self {
        Self {
            submitted_operations: value.submitted_operations,
            submitted_bytes: value.submitted_bytes,
            completed_operations: value.completed_operations,
            completed_bytes: value.completed_bytes,
            failed_operations: value.failed_operations,
            failed_bytes: value.failed_bytes,
            unknown_bytes: value.unknown_bytes,
            inflight_operations: value.inflight_operations,
            quarantined_operations: value.quarantined_operations,
        }
    }
}

/// Bounded snapshot of RAMforge async expert-transfer policy state plus the
/// provider accounting facts consumed from the pinned forgeCORE runtime.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaAsyncExpertTransferSnapshot {
    pub schema_version: u32,
    pub stats: CudaAsyncExpertTransferStats,
    pub pending: Vec<CudaAsyncExpertTransferReport>,
    pub history: Vec<CudaAsyncExpertTransferReport>,
    pub failed_closed_reason: Option<String>,
    pub provider_accounting: CudaAsyncProviderAccountingSnapshot,
    pub device_budget: DeviceBudgetSnapshot,
    #[serde(default)]
    pub abandoned: Vec<CudaAsyncExpertTransferReport>,
    #[serde(default)]
    pub lifecycle: Option<CudaAsyncExpertLifecycleDiagnostics>,
}

/// Specification for one all-or-nothing async expert-tensor publication group.
/// The group fixes the tensor/expert set that must be provider-completed,
/// registered and explicitly published together; partial groups stay
/// unpublished and cannot be bound through the generic tensor-group API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaAsyncExpertTransferGroupSpec<'a> {
    pub tensor_name: &'a str,
    pub layer: u32,
    pub n_expert: u32,
    pub dtype: DType,
    pub shape: [usize; 2],
    pub expected_experts: &'a [u32],
}

/// State of one member expert inside an async publication group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaAsyncExpertTransferGroupMemberState {
    NotSubmitted,
    Pending,
    RegisteredUnpublished,
    Published,
    FailedRetained,
    Discarded,
}

impl CudaAsyncExpertTransferGroupMemberState {
    pub fn label(self) -> &'static str {
        match self {
            Self::NotSubmitted => "not_submitted",
            Self::Pending => "pending",
            Self::RegisteredUnpublished => "registered_unpublished",
            Self::Published => "published",
            Self::FailedRetained => "failed_retained",
            Self::Discarded => "discarded",
        }
    }
}

/// Lifecycle state of one bounded async publication group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaAsyncExpertTransferGroupState {
    /// Not all expected experts are submitted/registered yet.
    Pending,
    /// All expected experts are provider-completed and registered unpublished;
    /// explicit publication is required before inference visibility.
    ReadyForPublication,
    /// The complete expected expert set was explicitly published/bound.
    Published,
    /// A member failed or its registration failed; no publication is allowed.
    FailedRetained,
    /// The group was explicitly discarded before publication (or all safe
    /// unpublished members of a failed group were discarded; failed-retained
    /// members remain reported separately).
    Discarded,
}

impl CudaAsyncExpertTransferGroupState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::ReadyForPublication => "ready_for_publication",
            Self::Published => "published",
            Self::FailedRetained => "failed_retained",
            Self::Discarded => "discarded",
        }
    }
}

/// Per-expert progress within one async publication group.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaAsyncExpertTransferGroupMemberReport {
    pub expert: u32,
    pub policy_job_id: Option<u64>,
    pub resource_id: Option<u64>,
    pub resource_generation: Option<u64>,
    pub state: CudaAsyncExpertTransferGroupMemberState,
    pub failure: Option<String>,
}

/// Stable RAMforge snapshot of one async publication group and its members.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaAsyncExpertTransferGroupReport {
    pub schema_version: u32,
    pub group_id: u64,
    pub tensor_name: String,
    pub layer: u32,
    pub n_expert: u32,
    pub dtype: String,
    pub shape: [usize; 2],
    pub byte_size: u64,
    pub state: CudaAsyncExpertTransferGroupState,
    pub expected_experts: Vec<u32>,
    pub members: Vec<CudaAsyncExpertTransferGroupMemberReport>,
    pub submitted_jobs: u32,
    pub pending_jobs: u32,
    pub registered_unpublished_jobs: u32,
    pub published_jobs: u32,
    pub failed_jobs: u32,
    pub discarded_jobs: u32,
    pub binding_generation: Option<u64>,
    pub failure: Option<String>,
}

/// Bounded RAMforge async group policy/accounting counters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaAsyncExpertTransferGroupStats {
    pub schema_version: u32,
    pub groups_created: u64,
    pub active_groups: usize,
    pub published_groups: u64,
    pub discarded_groups: u64,
    pub failed_groups: u64,
    pub max_active_groups: usize,
    pub group_admission_rejections: u64,
    pub history_entries: usize,
    pub history_capacity: usize,
    pub history_evictions: u64,
    pub last_error: Option<String>,
}

/// Snapshot of active and bounded terminal async publication groups.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaAsyncExpertTransferGroupsSnapshot {
    pub schema_version: u32,
    pub stats: CudaAsyncExpertTransferGroupStats,
    pub active: Vec<CudaAsyncExpertTransferGroupReport>,
    pub history: Vec<CudaAsyncExpertTransferGroupReport>,
}

/// Explicit publication result for one async expert publication group.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaAsyncExpertTransferGroupPublishReport {
    pub schema_version: u32,
    pub group_id: u64,
    pub tensor_name: String,
    pub bound_experts: Vec<u32>,
    pub binding_generation: u64,
    pub bound_count: u64,
    pub replaced_count: u64,
    pub removed_count: u64,
    pub copied_bytes: u64,
    pub already_published: bool,
    pub group: CudaAsyncExpertTransferGroupReport,
}

/// Coarse lifecycle stage of one RAMforge async policy job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaAsyncExpertTransferLifecycleStage {
    /// Provider work is pending; cancellation is unsupported and changes nothing
    /// (or was requested as non-interruptible and remains pending/retained).
    PendingProvider,
    /// Caller abandoned waiting; provider-owned completion/retirement is still
    /// pending and retains resources/budget until an owner-thread drain sees
    /// the provider terminal record.
    AbandonedPendingCompletion,
    /// Provider completion proof observed and native resource registered, but
    /// not visible/bound for inference.
    RegisteredUnpublished,
    /// Explicitly bound/published and visible to inference.
    PublishedBound,
    /// Provider or consumer failure retained ownership; restart required or
    /// manager fail-closed.
    FailedRetained,
    /// Unpublished resource discarded/released or bound resource unbound and released.
    ReleasedOrDiscarded,
}

impl CudaAsyncExpertTransferLifecycleStage {
    pub fn label(self) -> &'static str {
        match self {
            Self::PendingProvider => "pending_provider",
            Self::AbandonedPendingCompletion => "abandoned_pending_completion",
            Self::RegisteredUnpublished => "registered_unpublished",
            Self::PublishedBound => "published_bound",
            Self::FailedRetained => "failed_retained",
            Self::ReleasedOrDiscarded => "released_or_discarded",
        }
    }
}

/// Honest cancellation disposition for the observed lifecycle stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaAsyncExpertTransferCancellationDisposition {
    /// No provider job exists yet (validation/admission failure or group member
    /// never submitted); no side effect to cancel.
    NotSubmittedNoSideEffects,
    /// Provider cannot cancel an in-flight CUDA copy; the job remains pending
    /// and retained until completion/failure proof.
    UnsupportedPendingProviderWork,
    /// Caller abandoned waiting; provider-owned completion remains retained
    /// until the provider terminal record is observed and drained.
    AwaitAbandonedProviderCompletion,
    /// Provider completion is already proven; discard the unpublished
    /// registration (group discard or release) instead of cancelling provider work.
    DiscardUnpublishedOnly,
    /// Published/bound resource must be unbound and released through explicit
    /// cleanup; no cancellation state exists.
    UnbindThenRelease,
    /// Failed-retained ownership cannot be reclaimed in-process; restart required.
    RestartRequired,
    /// Resource already released/discarded; no action remains.
    NoActionAlreadyReleased,
}

/// Queryable lifecycle/cancellation-stage report for one policy job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaAsyncExpertTransferLifecycleReport {
    pub schema_version: u32,
    pub policy_job_id: u64,
    pub stage: CudaAsyncExpertTransferLifecycleStage,
    pub state: CudaAsyncExpertTransferState,
    pub publication_visible: bool,
    pub group_id: Option<u64>,
    pub resource_id: Option<u64>,
    pub provider_runtime_epoch: Option<u64>,
    pub provider_job_id: Option<u64>,
    pub provider_job_generation: Option<u64>,
    pub in_flight_cancellation_supported: bool,
    pub cancellation_supported: bool,
    pub cancellation_disposition: CudaAsyncExpertTransferCancellationDisposition,
    pub failure: Option<String>,
    #[serde(default)]
    pub provider_submitted: bool,
    #[serde(default)]
    pub cancellation_requested: bool,
    #[serde(default)]
    pub last_cancellation_outcome: Option<CudaCancellationOutcome>,
    #[serde(default)]
    pub abandoned: bool,
    #[serde(default)]
    pub owner_thread_drain_pending: bool,
    #[serde(default)]
    pub session_shutdown_blocked: bool,
    #[serde(default)]
    pub process_restart_required: bool,
    #[serde(default)]
    pub fully_released_terminal: bool,
}

struct PendingAsyncExpertUpload {
    policy_job_id: u64,
    provider_job: GpuExpertTransferJob,
    source: Option<GpuBuffer>,
    owner: Option<GpuBuffer>,
    reservation_id: u64,
    resource_id: u64,
    resource_generation: u64,
    tensor_name: String,
    layer: u32,
    expert: u32,
    n_expert: u32,
    dtype: DType,
    shape: [usize; 2],
    byte_size: u64,
    group_id: Option<u64>,
    cancellation_requested: bool,
    last_cancellation_outcome: Option<CudaCancellationOutcome>,
}

struct AbandonedAsyncExpertUpload {
    policy_job_id: u64,
    provider_identity: GpuExpertTransferJobId,
    source: Option<GpuBuffer>,
    owner: Option<GpuBuffer>,
    reservation_id: u64,
    byte_size: u64,
    group_id: Option<u64>,
    snapshot: CudaAsyncExpertTransferReport,
}

struct AbandonedDrainOutcome {
    released: u32,
    failed: u32,
    error: Option<String>,
}

struct AsyncExpertGroupMember {
    expert: u32,
    policy_job_id: Option<u64>,
    resource_id: Option<u64>,
    resource_generation: Option<u64>,
    state: CudaAsyncExpertTransferGroupMemberState,
    failure: Option<String>,
}

struct AsyncExpertGroup {
    group_id: u64,
    tensor_name: String,
    layer: u32,
    n_expert: u32,
    dtype: DType,
    shape: [usize; 2],
    byte_size: u64,
    expected_experts: Vec<u32>,
    members: BTreeMap<u32, AsyncExpertGroupMember>,
    state: CudaAsyncExpertTransferGroupState,
    binding_generation: Option<u64>,
    failure: Option<String>,
}

struct AsyncReportFields<'a> {
    policy_job_id: u64,
    resource_id: u64,
    resource_generation: u64,
    tensor_name: &'a str,
    layer: u32,
    expert: u32,
    staging_released: bool,
    device_budget_committed: bool,
}

fn async_report_from_provider(
    fields: AsyncReportFields<'_>,
    snapshot: &GpuExpertTransferSnapshot,
) -> CudaAsyncExpertTransferReport {
    let state = match snapshot.state {
        GpuExpertTransferState::Pending => CudaAsyncExpertTransferState::Pending,
        GpuExpertTransferState::Completed => CudaAsyncExpertTransferState::Completed,
        GpuExpertTransferState::FailedRetained => CudaAsyncExpertTransferState::FailedRetained,
    };
    CudaAsyncExpertTransferReport {
        schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
        policy_job_id: fields.policy_job_id,
        provider_runtime_epoch: snapshot.job_id.runtime_epoch,
        provider_job_id: snapshot.job_id.job_id,
        provider_job_generation: snapshot.job_id.job_generation,
        provider_contract_version: snapshot.contract_version,
        state,
        resource_id: fields.resource_id,
        resource_generation: fields.resource_generation,
        tensor_name: fields.tensor_name.to_string(),
        layer: fields.layer,
        expert: fields.expert,
        byte_size: snapshot.byte_length,
        provider_stream_id: snapshot.stream_id,
        provider_completion_event_id: snapshot.completion_event_id,
        submitted_ns: snapshot.submitted_ns,
        terminal_ns: snapshot.terminal_ns,
        submitted_bytes: snapshot.submitted_bytes,
        completed_bytes: snapshot.completed_bytes,
        failed_bytes: snapshot.failed_bytes,
        unknown_bytes: snapshot.unknown_bytes,
        inflight_bytes: snapshot.inflight_bytes,
        provider_source_retained: snapshot.source_retained,
        provider_destination_retained: snapshot.destination_retained,
        provider_retentions_released: snapshot.retentions_released,
        staging_released: fields.staging_released,
        device_budget_committed: fields.device_budget_committed,
        failure: snapshot
            .failure
            .as_ref()
            .map(|failure| failure.message.clone()),
        cancellation_requested: false,
        last_cancellation_outcome: None,
        abandoned: false,
    }
}

fn apply_pending_job_lifecycle(
    report: &mut CudaAsyncExpertTransferReport,
    job: &PendingAsyncExpertUpload,
) {
    report.cancellation_requested = job.cancellation_requested;
    report.last_cancellation_outcome = job.last_cancellation_outcome;
    report.abandoned = false;
}

struct RegisteredCudaExpert {
    resource_id: u64,
    resource_generation: u64,
    tensor_name: String,
    layer: u32,
    expert: u32,
    n_expert: u32,
    dtype: DType,
    shape: [usize; 2],
    byte_size: u64,
    reservation_id: u64,
    state: CudaExternalExpertResourceState,
    bound: bool,
    binding_generation: u64,
    owner: Option<GpuBuffer>,
    completion: Option<NativeStreamingReleaseCompletion>,
    async_policy_job_id: Option<u64>,
    async_group_id: Option<u64>,
    publication_barrier_passed: bool,
}

struct TensorBinding {
    bound_experts: Vec<u32>,
    refs: Vec<NativeStreamingResourceRef>,
    binding_generation: u64,
}

/// RAMforge manager for explicit quiescent-boundary CUDA external routed
/// expert buffers. It owns admission policy, device-budget reservations,
/// buffer ownership metadata, binding state and release orchestration.
pub struct CudaExternalExpertManager {
    runtime: Arc<GpuRuntime>,
    device: GpuDeviceId,
    device_snapshot: GpuDeviceSnapshot,
    budget: Arc<DeviceMemoryBudget>,
    resources: BTreeMap<u64, RegisteredCudaExpert>,
    tensor_bindings: BTreeMap<String, TensorBinding>,
    binding_generation: u64,
    next_resource_id: u64,
    opened: bool,
    stats: CudaExternalExpertStats,
    async_jobs: Vec<PendingAsyncExpertUpload>,
    async_history: VecDeque<CudaAsyncExpertTransferReport>,
    async_history_evicted: u64,
    next_async_job_id: u64,
    max_async_jobs: usize,
    max_async_staging_bytes: u64,
    async_failed_closed: Option<String>,
    async_stats: CudaAsyncExpertTransferStats,
    abandoned_jobs: Vec<AbandonedAsyncExpertUpload>,
    async_groups: BTreeMap<u64, AsyncExpertGroup>,
    async_group_history: VecDeque<CudaAsyncExpertTransferGroupReport>,
    async_group_history_evicted: u64,
    next_async_group_id: u64,
    max_async_groups: usize,
    async_group_stats: CudaAsyncExpertTransferGroupStats,
}

fn expected_f32_slice_bytes(shape: [usize; 2]) -> Option<u64> {
    let elements = shape[0].checked_mul(shape[1])?;
    let elements = u64::try_from(elements).ok()?;
    elements.checked_mul(4)
}

fn validate_async_expert_group_spec(
    spec: CudaAsyncExpertTransferGroupSpec<'_>,
) -> Result<(u64, Vec<u32>), CudaExternalExpertError> {
    if spec.dtype != DType::F32 {
        return Err(CudaExternalExpertError::Unsupported(format!(
            "async expert transfer groups currently support only F32 routed experts; got {}",
            spec.dtype.name()
        )));
    }
    if spec.tensor_name.is_empty() || !spec.tensor_name.ends_with("_exps.weight") {
        return Err(CudaExternalExpertError::InvalidConfiguration(format!(
            "async expert transfer group tensor name must be a *_exps.weight tensor, got '{}'",
            spec.tensor_name
        )));
    }
    let expected_prefix = format!("blk.{}.", spec.layer);
    if !spec.tensor_name.starts_with(&expected_prefix) {
        return Err(CudaExternalExpertError::InvalidConfiguration(format!(
            "async expert transfer group tensor '{}' does not match routed layer {} prefix '{}'",
            spec.tensor_name, spec.layer, expected_prefix
        )));
    }
    if spec.n_expert <= 1 {
        return Err(CudaExternalExpertError::InvalidConfiguration(format!(
            "async expert transfer group requires n_expert > 1, got {}",
            spec.n_expert
        )));
    }
    if spec.shape[0] == 0 || spec.shape[1] == 0 {
        return Err(CudaExternalExpertError::InvalidConfiguration(format!(
            "async expert transfer group shape must have non-zero F32 dimensions, got {:?}",
            spec.shape
        )));
    }
    let Some(byte_size) = expected_f32_slice_bytes(spec.shape) else {
        return Err(CudaExternalExpertError::InvalidConfiguration(
            "async expert transfer group shape element count overflow".to_string(),
        ));
    };
    if spec.expected_experts.is_empty() {
        return Err(CudaExternalExpertError::InvalidConfiguration(
            "async expert transfer group requires at least one expected expert".to_string(),
        ));
    }
    let mut seen = BTreeSet::new();
    let mut experts = Vec::with_capacity(spec.expected_experts.len());
    for &expert in spec.expected_experts {
        if expert >= spec.n_expert {
            return Err(CudaExternalExpertError::InvalidConfiguration(format!(
                "async expert transfer group expert {} is outside 0..{} for {}",
                expert, spec.n_expert, spec.tensor_name
            )));
        }
        if !seen.insert(expert) {
            return Err(CudaExternalExpertError::Duplicate(format!(
                "async expert transfer group lists expert {expert} more than once"
            )));
        }
        experts.push(expert);
    }
    Ok((byte_size, experts))
}

fn owner_quiescent(owner: &GpuBuffer) -> bool {
    owner.info().is_ok_and(|info| {
        info.view_count == 0
            && info.active_readers == 0
            && info.active_writers == 0
            && info.pending_operations == 0
    })
}

fn owner_has_no_active_operations(owner: &GpuBuffer) -> bool {
    owner.info().is_ok_and(|info| {
        info.active_readers == 0 && info.active_writers == 0 && info.pending_operations == 0
    })
}

fn upload_owner_bytes(
    runtime: &GpuRuntime,
    device: GpuDeviceId,
    owner: &GpuBuffer,
    bytes: &[u8],
) -> Result<(), CudaExternalExpertError> {
    if bytes.is_empty() {
        return Err(CudaExternalExpertError::InvalidConfiguration(
            "external expert upload bytes must be non-empty".to_string(),
        ));
    }
    let mut host = runtime.allocate_host_pinned(device, bytes.len() as u64)?;
    host.write_host(0, bytes)?;
    let mut stream = runtime.create_stream(device, GpuStreamKind::Transfer)?;
    let transfer_result = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&host, 0, owner, 0, bytes.len() as u64),
        )
        .and_then(|transfer| transfer.wait());
    let _ = host.release();
    let _ = stream.release();
    let report = transfer_result?;
    if !report.completed || report.byte_length != bytes.len() as u64 {
        return Err(CudaExternalExpertError::InvalidState(format!(
            "external expert upload did not complete exactly: completed={}, bytes={} expected={}",
            report.completed,
            report.byte_length,
            bytes.len()
        )));
    }
    Ok(())
}

impl CudaExternalExpertManager {
    pub fn new(
        runtime: Arc<GpuRuntime>,
        device: GpuDeviceId,
        device_snapshot: GpuDeviceSnapshot,
        budget: Arc<DeviceMemoryBudget>,
    ) -> Self {
        Self {
            runtime,
            device,
            device_snapshot,
            budget,
            resources: BTreeMap::new(),
            tensor_bindings: BTreeMap::new(),
            binding_generation: 0,
            next_resource_id: 1,
            opened: false,
            stats: CudaExternalExpertStats::default(),
            async_jobs: Vec::new(),
            async_history: VecDeque::with_capacity(MAX_ASYNC_EXPERT_TRANSFER_HISTORY),
            async_history_evicted: 0,
            next_async_job_id: 1,
            max_async_jobs: DEFAULT_MAX_ASYNC_EXPERT_TRANSFERS,
            max_async_staging_bytes: DEFAULT_MAX_ASYNC_EXPERT_STAGING_BYTES,
            async_failed_closed: None,
            async_stats: CudaAsyncExpertTransferStats {
                schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
                submitted_jobs: 0,
                completed_jobs: 0,
                failed_jobs: 0,
                pending_jobs: 0,
                retained_failed_jobs: 0,
                submitted_bytes: 0,
                completed_bytes: 0,
                failed_bytes: 0,
                unknown_bytes: 0,
                staging_bytes_outstanding: 0,
                staging_bytes_peak: 0,
                max_staging_bytes: DEFAULT_MAX_ASYNC_EXPERT_STAGING_BYTES,
                max_pending_jobs: DEFAULT_MAX_ASYNC_EXPERT_TRANSFERS,
                cancellation_requests: 0,
                cancellation_unsupported: 0,
                admission_rejections: 0,
                staging_admission_rejections: 0,
                device_budget_rejections: 0,
                completed_resource_registrations: 0,
                history_entries: 0,
                history_capacity: MAX_ASYNC_EXPERT_TRANSFER_HISTORY,
                history_evictions: 0,
                last_error: None,
                cancelled_before_submission: 0,
                cancellation_requested_not_interruptible: 0,
                completed_before_cancellation: 0,
                abandoned_jobs: 0,
                abandoned_bytes_outstanding: 0,
                abandoned_completed_and_released: 0,
                abandoned_failed_retained: 0,
                process_restart_required: false,
            },
            abandoned_jobs: Vec::new(),
            async_groups: BTreeMap::new(),
            async_group_history: VecDeque::with_capacity(MAX_ASYNC_EXPERT_GROUP_HISTORY),
            async_group_history_evicted: 0,
            next_async_group_id: 1,
            max_async_groups: DEFAULT_MAX_ASYNC_EXPERT_GROUPS,
            async_group_stats: CudaAsyncExpertTransferGroupStats {
                schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
                groups_created: 0,
                active_groups: 0,
                published_groups: 0,
                discarded_groups: 0,
                failed_groups: 0,
                max_active_groups: DEFAULT_MAX_ASYNC_EXPERT_GROUPS,
                group_admission_rejections: 0,
                history_entries: 0,
                history_capacity: MAX_ASYNC_EXPERT_GROUP_HISTORY,
                history_evictions: 0,
                last_error: None,
            },
        }
    }

    pub fn from_r12_runtime(runtime: &R12GpuRuntime, budget: Arc<DeviceMemoryBudget>) -> Self {
        Self::new(
            runtime.runtime_arc(),
            runtime.device_id(),
            runtime.device_snapshot(),
            budget,
        )
    }

    pub fn device_snapshot(&self) -> &GpuDeviceSnapshot {
        &self.device_snapshot
    }

    pub fn budget(&self) -> &Arc<DeviceMemoryBudget> {
        &self.budget
    }

    pub fn stats(&self) -> CudaExternalExpertStats {
        self.stats.clone()
    }

    pub fn open_on_session(
        &mut self,
        session: &mut ForgeCoreSession,
    ) -> Result<(), CudaExternalExpertError> {
        if self.opened {
            return Err(CudaExternalExpertError::InvalidState(
                "CUDA external expert manager is already open on a session".to_string(),
            ));
        }
        session.gpu_expert_streaming_open(self.runtime.as_ref(), self.device)?;
        self.opened = true;
        Ok(())
    }

    fn validate_slice_request(
        &self,
        request: CudaExternalExpertSlice<'_>,
    ) -> Result<u64, CudaExternalExpertError> {
        if !self.opened {
            return Err(CudaExternalExpertError::InvalidState(
                "call open_on_session before registering external expert slices".to_string(),
            ));
        }
        if request.dtype != DType::F32 {
            return Err(CudaExternalExpertError::Unsupported(format!(
                "CUDA external expert manager currently supports only the hardware-validated F32 tiny-fixture scope; got {}",
                request.dtype.name()
            )));
        }
        if request.tensor_name.is_empty() || !request.tensor_name.ends_with("_exps.weight") {
            return Err(CudaExternalExpertError::InvalidConfiguration(format!(
                "external routed expert tensor name must be a *_exps.weight tensor, got '{}'",
                request.tensor_name
            )));
        }
        if request.n_expert <= 1 || request.expert >= request.n_expert {
            return Err(CudaExternalExpertError::InvalidConfiguration(format!(
                "expert {} is outside 0..{} for {}",
                request.expert, request.n_expert, request.tensor_name
            )));
        }
        let expected_prefix = format!("blk.{}.", request.layer);
        if !request.tensor_name.starts_with(&expected_prefix) {
            return Err(CudaExternalExpertError::InvalidConfiguration(format!(
                "tensor '{}' does not match routed layer {} prefix '{}'",
                request.tensor_name, request.layer, expected_prefix
            )));
        }
        if request.shape[0] == 0 || request.shape[1] == 0 {
            return Err(CudaExternalExpertError::InvalidConfiguration(format!(
                "external expert shape must have non-zero F32 dimensions, got {:?}",
                request.shape
            )));
        }
        let Some(expected_bytes) = expected_f32_slice_bytes(request.shape) else {
            return Err(CudaExternalExpertError::InvalidConfiguration(
                "external expert shape element count overflow".to_string(),
            ));
        };
        if request.bytes.len() as u64 != expected_bytes {
            return Err(CudaExternalExpertError::InvalidConfiguration(format!(
                "external expert slice bytes {} do not match F32 shape {:?} expected {}",
                request.bytes.len(),
                request.shape,
                expected_bytes
            )));
        }
        if let Some(existing) = self.resources.values().find(|resource| {
            resource.tensor_name == request.tensor_name && resource.expert == request.expert
        }) {
            return Err(CudaExternalExpertError::Duplicate(format!(
                "tensor {} expert {} already registered as resource {} (state={})",
                request.tensor_name,
                request.expert,
                existing.resource_id,
                existing.state.label()
            )));
        }
        if let Some(pending) = self
            .async_jobs
            .iter()
            .find(|job| job.tensor_name == request.tensor_name && job.expert == request.expert)
        {
            return Err(CudaExternalExpertError::Duplicate(format!(
                "tensor {} expert {} already has pending async upload job {}",
                request.tensor_name, request.expert, pending.policy_job_id
            )));
        }
        // All slices of one routed tensor must agree on metadata.
        if let Some(existing) = self
            .resources
            .values()
            .find(|resource| resource.tensor_name == request.tensor_name)
        {
            if existing.layer != request.layer
                || existing.n_expert != request.n_expert
                || existing.dtype != request.dtype
                || existing.shape != request.shape
                || existing.byte_size != expected_bytes
            {
                return Err(CudaExternalExpertError::InvalidConfiguration(format!(
                    "external expert tensor '{}' metadata mismatch against existing resource {}",
                    request.tensor_name, existing.resource_id
                )));
            }
        }
        if let Some(pending) = self
            .async_jobs
            .iter()
            .find(|job| job.tensor_name == request.tensor_name)
        {
            if pending.layer != request.layer
                || pending.n_expert != request.n_expert
                || pending.dtype != request.dtype
                || pending.shape != request.shape
                || pending.byte_size != expected_bytes
            {
                return Err(CudaExternalExpertError::InvalidConfiguration(format!(
                    "external expert tensor '{}' metadata mismatch against pending async job {}",
                    request.tensor_name, pending.policy_job_id
                )));
            }
        }
        Ok(expected_bytes)
    }

    pub fn register_expert_slice(
        &mut self,
        session: &mut ForgeCoreSession,
        request: CudaExternalExpertSlice<'_>,
    ) -> Result<CudaExternalExpertRegistrationReport, CudaExternalExpertError> {
        if let Some(reason) = &self.async_failed_closed {
            return Err(CudaExternalExpertError::InvalidState(format!(
                "async expert transfer manager is failed closed; refusing new synchronous expert registration: {reason}"
            )));
        }
        let expected_bytes = self.validate_slice_request(request)?;
        let resource_id = self.next_resource_id;
        self.next_resource_id = self.next_resource_id.checked_add(1).ok_or_else(|| {
            CudaExternalExpertError::InvalidState(
                "external expert resource id overflow".to_string(),
            )
        })?;
        let resource_generation = 1u64;
        let budget_name = format!(
            "cuda_expert:gpu:{}:resource:{resource_id}:{}:{}",
            self.device_snapshot.ordinal, request.tensor_name, request.expert
        );
        let reservation_id = match self.budget.reserve(budget_name, expected_bytes) {
            Ok(id) => id,
            Err(error) => {
                self.stats.budget_rejections = self.stats.budget_rejections.saturating_add(1);
                self.stats.last_error = Some(error.to_string());
                return Err(error.into());
            }
        };
        let mut owner = match self.runtime.allocate_device(self.device, expected_bytes) {
            Ok(owner) => owner,
            Err(error) => {
                let _ = self.budget.cancel_reservation(reservation_id);
                self.stats.last_error = Some(error.to_string());
                return Err(error.into());
            }
        };
        if let Err(error) =
            upload_owner_bytes(self.runtime.as_ref(), self.device, &owner, request.bytes)
        {
            let _ = self.budget.cancel_reservation(reservation_id);
            let _ = owner.release();
            self.stats.last_error = Some(error.to_string());
            return Err(error);
        }
        let view = match owner.device_view(0, expected_bytes, GpuMemoryAccess::ReadOnly) {
            Ok(view) => view,
            Err(error) => {
                let _ = self.budget.cancel_reservation(reservation_id);
                let _ = owner.release();
                self.stats.last_error = Some(error.to_string());
                return Err(error.into());
            }
        };
        let descriptor = GpuExpertBufferDescriptor::new(
            resource_id,
            resource_generation,
            request.tensor_name,
            request.layer,
            request.expert,
            request.n_expert,
            request.dtype,
            request.shape,
        );
        let observation = match session.gpu_expert_register_buffer(view, descriptor) {
            Ok(observation) => observation,
            Err(error) => {
                let _ = self.budget.cancel_reservation(reservation_id);
                let _ = owner.release();
                self.stats.last_error = Some(error.to_string());
                return Err(error.into());
            }
        };
        let validation_error = if observation.kind != forge_core::StreamingResourceKind::Expert
            || observation.placement != NativeStreamingPlacement::ExternalDevice
            || observation.device != Some(self.device)
            || !observation.immutable
            || observation.byte_size != expected_bytes
            || observation.copied_bytes != 0
            || !observation.direct_pointer_binding_verified
        {
            Some(format!(
                "native observation mismatch for external expert resource {}: kind={:?} placement={:?} device={:?} immutable={} bytes={} copied={} direct={}",
                resource_id,
                observation.kind,
                observation.placement,
                observation.device,
                observation.immutable,
                observation.byte_size,
                observation.copied_bytes,
                observation.direct_pointer_binding_verified
            ))
        } else {
            None
        };
        if let Some(message) = validation_error {
            // Best-effort rollback of the just-registered native resource.
            let _ =
                session.gpu_expert_release_buffer_with_completion(resource_id, resource_generation);
            let _ = self.budget.cancel_reservation(reservation_id);
            let _ = owner.release();
            self.stats.last_error = Some(message.clone());
            return Err(CudaExternalExpertError::InvalidState(message));
        }
        if let Err(error) = self.budget.commit(reservation_id) {
            let _ =
                session.gpu_expert_release_buffer_with_completion(resource_id, resource_generation);
            let _ = owner.release();
            self.stats.last_error = Some(error.to_string());
            return Err(error.into());
        }
        let byte_size = expected_bytes;
        self.resources.insert(
            resource_id,
            RegisteredCudaExpert {
                resource_id,
                resource_generation,
                tensor_name: request.tensor_name.to_string(),
                layer: request.layer,
                expert: request.expert,
                n_expert: request.n_expert,
                dtype: request.dtype,
                shape: request.shape,
                byte_size,
                reservation_id,
                state: CudaExternalExpertResourceState::Registered,
                bound: false,
                binding_generation: 0,
                owner: Some(owner),
                completion: None,
                async_policy_job_id: None,
                async_group_id: None,
                publication_barrier_passed: true,
            },
        );
        self.stats.resources_registered_total =
            self.stats.resources_registered_total.saturating_add(1);
        self.stats.resources_live = self.resources.len() as u32;
        self.stats.bytes_reserved_total = self.stats.bytes_reserved_total.saturating_add(byte_size);
        let budget_used_bytes = self.budget.snapshot()?.used_bytes;
        self.stats.last_error = None;
        Ok(CudaExternalExpertRegistrationReport {
            schema_version: CUDA_EXTERNAL_EXPERT_SCHEMA_VERSION,
            resource_id,
            resource_generation,
            tensor_name: request.tensor_name.to_string(),
            layer: request.layer,
            expert: request.expert,
            n_expert: request.n_expert,
            dtype: request.dtype.name().to_string(),
            shape: request.shape,
            byte_size,
            placement: "external_device".to_string(),
            direct_pointer_binding_verified: observation.direct_pointer_binding_verified,
            copied_bytes: observation.copied_bytes,
            budget_used_bytes,
        })
    }

    /// Configure RAMforge-owned admission limits for asynchronous expert
    /// uploads. Limits are policy, not provider ownership: forgeCORE still
    /// enforces resource/operation validity and retention.
    pub fn configure_async_expert_transfer_limits(
        &mut self,
        max_pending_jobs: usize,
        max_staging_bytes: u64,
    ) -> Result<(), CudaExternalExpertError> {
        if max_pending_jobs == 0 || max_pending_jobs > 1024 {
            return Err(CudaExternalExpertError::InvalidConfiguration(
                "async expert transfer max_pending_jobs must be in 1..=1024".to_string(),
            ));
        }
        if max_staging_bytes == 0 {
            return Err(CudaExternalExpertError::InvalidConfiguration(
                "async expert transfer max_staging_bytes must be non-zero".to_string(),
            ));
        }
        self.max_async_jobs = max_pending_jobs;
        self.max_async_staging_bytes = max_staging_bytes;
        self.async_stats.max_pending_jobs = max_pending_jobs;
        self.async_stats.max_staging_bytes = max_staging_bytes;
        Ok(())
    }

    pub fn async_expert_transfer_stats(&self) -> CudaAsyncExpertTransferStats {
        let mut stats = self.async_stats.clone();
        stats.pending_jobs = self.async_jobs.len() as u32;
        stats.abandoned_jobs = self.abandoned_jobs.len() as u32;
        stats.abandoned_bytes_outstanding = self
            .abandoned_jobs
            .iter()
            .map(|job| job.byte_size)
            .sum();
        stats.process_restart_required = forge_core::process_safety_observation().restart_required
            || self.async_failed_closed.is_some()
            || stats.retained_failed_jobs > 0
            || stats.abandoned_failed_retained > 0;
        stats.history_entries = self.async_history.len();
        stats.history_capacity = MAX_ASYNC_EXPERT_TRANSFER_HISTORY;
        stats.history_evictions = self.async_history_evicted;
        stats
    }

    fn push_async_history(&mut self, report: CudaAsyncExpertTransferReport) {
        if self.async_history.len() >= MAX_ASYNC_EXPERT_TRANSFER_HISTORY {
            self.async_history.pop_front();
            self.async_history_evicted = self.async_history_evicted.saturating_add(1);
        }
        self.async_history.push_back(report);
        self.async_stats.history_entries = self.async_history.len();
        self.async_stats.history_evictions = self.async_history_evicted;
    }

    fn record_async_failed(&mut self, report: CudaAsyncExpertTransferReport, error: String) {
        self.async_stats.failed_jobs = self.async_stats.failed_jobs.saturating_add(1);
        self.async_stats.failed_bytes = self
            .async_stats
            .failed_bytes
            .saturating_add(report.failed_bytes);
        self.async_stats.unknown_bytes = self
            .async_stats
            .unknown_bytes
            .saturating_add(report.unknown_bytes);
        self.async_stats.retained_failed_jobs =
            self.async_stats.retained_failed_jobs.saturating_add(1);
        self.async_stats.last_error = Some(error);
        self.push_async_history(report);
    }

    /// Submit one RAMforge-admitted asynchronous upload for a routed CUDA
    /// expert slice. RAMforge owns admission, device/host budget charging,
    /// staging owner lifetime and policy job identity; forgeCORE owns the
    /// provider job identity, pin-host/device retention, stream/fence,
    /// completion proof and provider accounting.
    pub fn begin_async_register_expert_slice(
        &mut self,
        request: CudaExternalExpertSlice<'_>,
    ) -> Result<CudaAsyncExpertTransferSubmission, CudaExternalExpertError> {
        match self.submit_async_slice(request, None, None)? {
            CudaAsyncExpertTransferSubmissionResult::Submitted { submission } => Ok(submission),
            CudaAsyncExpertTransferSubmissionResult::Cancelled { .. } => {
                Err(CudaExternalExpertError::InvalidState(
                    "non-cancellable expert transfer submission was cancelled before commit"
                        .to_string(),
                ))
            }
        }
    }

    /// Submit one async expert-upload slice with an explicit pre-submission
    /// cancellation token. If the token wins before the provider submission
    /// commit point, no native job exists and all temporary staging/device/
    /// budget resources are released; once committed, a pending copy remains
    /// non-interruptible and fully retained.
    pub fn begin_async_register_expert_slice_cancellable(
        &mut self,
        request: CudaExternalExpertSlice<'_>,
        cancellation: &GpuCancellationRequest,
    ) -> Result<CudaAsyncExpertTransferSubmissionResult, CudaExternalExpertError> {
        self.submit_async_slice(request, None, Some(cancellation))
    }

    fn submit_async_slice(
        &mut self,
        request: CudaExternalExpertSlice<'_>,
        group_id: Option<u64>,
        cancellation: Option<&GpuCancellationRequest>,
    ) -> Result<CudaAsyncExpertTransferSubmissionResult, CudaExternalExpertError> {
        let expected_bytes = self.validate_slice_request(request)?;
        if let Some(reason) = &self.async_failed_closed {
            return Err(CudaExternalExpertError::InvalidState(format!(
                "async expert transfer manager is failed closed: {reason}"
            )));
        }
        if self.async_jobs.len() >= self.max_async_jobs {
            self.async_stats.admission_rejections =
                self.async_stats.admission_rejections.saturating_add(1);
            return Err(CudaExternalExpertError::Busy(format!(
                "async expert transfer admission limit reached ({} pending jobs)",
                self.max_async_jobs
            )));
        }
        if self
            .async_stats
            .staging_bytes_outstanding
            .saturating_add(expected_bytes)
            > self.max_async_staging_bytes
        {
            self.async_stats.staging_admission_rejections = self
                .async_stats
                .staging_admission_rejections
                .saturating_add(1);
            self.async_stats.admission_rejections =
                self.async_stats.admission_rejections.saturating_add(1);
            return Err(CudaExternalExpertError::Busy(format!(
                "async expert transfer staging budget exceeded ({} + {} > {})",
                self.async_stats.staging_bytes_outstanding,
                expected_bytes,
                self.max_async_staging_bytes
            )));
        }
        let policy_job_id = self.next_async_job_id;
        self.next_async_job_id = policy_job_id.checked_add(1).ok_or_else(|| {
            CudaExternalExpertError::InvalidState(
                "async expert transfer policy job id overflow".to_string(),
            )
        })?;
        let resource_id = self.next_resource_id;
        self.next_resource_id = resource_id.checked_add(1).ok_or_else(|| {
            CudaExternalExpertError::InvalidState(
                "external expert resource id overflow".to_string(),
            )
        })?;
        let resource_generation = 1u64;
        let budget_name = format!(
            "cuda_async_expert:gpu:{}:job:{policy_job_id}:resource:{resource_id}:{}:{}",
            self.device_snapshot.ordinal, request.tensor_name, request.expert
        );
        let reservation_id = match self.budget.reserve(budget_name, expected_bytes) {
            Ok(id) => id,
            Err(error) => {
                self.stats.budget_rejections = self.stats.budget_rejections.saturating_add(1);
                self.async_stats.device_budget_rejections =
                    self.async_stats.device_budget_rejections.saturating_add(1);
                self.async_stats.last_error = Some(error.to_string());
                self.stats.last_error = Some(error.to_string());
                return Err(error.into());
            }
        };
        let mut owner = match self.runtime.allocate_device(self.device, expected_bytes) {
            Ok(owner) => owner,
            Err(error) => {
                let _ = self.budget.cancel_reservation(reservation_id);
                self.async_stats.last_error = Some(error.to_string());
                return Err(error.into());
            }
        };
        if let Err(error) = self.budget.commit(reservation_id) {
            let _ = owner.release();
            let _ = self.budget.cancel_reservation(reservation_id);
            self.async_stats.last_error = Some(error.to_string());
            return Err(error.into());
        }
        let mut source = match self
            .runtime
            .allocate_host_pinned(self.device, expected_bytes)
        {
            Ok(source) => source,
            Err(error) => {
                let _ = owner.release();
                let _ = self.budget.finalize_release(reservation_id);
                self.async_stats.last_error = Some(error.to_string());
                return Err(error.into());
            }
        };
        if let Err(error) = source.write_host(0, request.bytes) {
            let _ = source.release();
            let _ = owner.release();
            let _ = self.budget.finalize_release(reservation_id);
            self.async_stats.last_error = Some(error.to_string());
            return Err(error.into());
        }
        let fallback_cancellation = GpuCancellationRequest::new();
        let cancellation_token = cancellation.unwrap_or(&fallback_cancellation);
        let provider_job = match self.runtime.submit_expert_transfer_cancellable(
            &source,
            0,
            &owner,
            0,
            expected_bytes,
            cancellation_token,
        ) {
            Ok(GpuCancellableSubmission::Submitted(job)) => job,
            Ok(GpuCancellableSubmission::Cancelled(outcome)) => {
                let mapped = CudaCancellationOutcome::from(outcome);
                let source_released = source.release().is_ok();
                let owner_released = owner.release().is_ok();
                let budget_released = self.budget.finalize_release(reservation_id).is_ok();
                let resources_released = source_released && owner_released && budget_released;
                if !resources_released {
                    let message = format!(
                        "pre-submission cancellation cleanup failed for policy job {policy_job_id}: staging_released={source_released}, device_owner_released={owner_released}, device_budget_released={budget_released}"
                    );
                    self.async_failed_closed = Some(message.clone());
                    self.async_stats.last_error = Some(message.clone());
                    self.stats.last_error = Some(message.clone());
                    std::mem::forget(source);
                    std::mem::forget(owner);
                    return Err(CudaExternalExpertError::CleanupIncomplete(message));
                }
                self.async_stats.cancelled_before_submission = self
                    .async_stats
                    .cancelled_before_submission
                    .saturating_add(1);
                self.async_stats.last_error = None;
                let device_budget_used_bytes = self.budget.snapshot()?.used_bytes;
                return Ok(CudaAsyncExpertTransferSubmissionResult::Cancelled {
                    schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
                    policy_job_id,
                    cancellation_contract_version: GPU_CANCELLATION_CONTRACT_VERSION,
                    provider_contract_version: GPU_EXPERT_TRANSFER_CONTRACT_VERSION,
                    cancellation_outcome: mapped,
                    provider_submission_committed: false,
                    resources_released: true,
                    pending_jobs: self.async_jobs.len() as u32,
                    staging_bytes_outstanding: self.async_stats.staging_bytes_outstanding,
                    device_budget_used_bytes,
                });
            }
            Err(error) => {
                let fatal = matches!(
                    error,
                    GpuError::Cuda(_)
                        | GpuError::DeviceUnavailable(_)
                        | GpuError::DeviceNotInitialized(_)
                        | GpuError::Internal(_)
                ) || forge_core::process_safety_observation().restart_required;
                if fatal {
                    self.async_failed_closed = Some(error.to_string());
                    self.async_stats.last_error = Some(error.to_string());
                    self.stats.last_error = Some(error.to_string());
                    std::mem::forget(source);
                    std::mem::forget(owner);
                    // Keep the committed device-budget reservation charged:
                    // native completion/retention is unresolved.
                } else {
                    let _ = source.release();
                    let _ = owner.release();
                    let _ = self.budget.finalize_release(reservation_id);
                    self.async_stats.last_error = Some(error.to_string());
                }
                return Err(error.into());
            }
        };
        let snapshot = provider_job.snapshot().clone();
        if snapshot.contract_version != GPU_EXPERT_TRANSFER_CONTRACT_VERSION
            || snapshot.byte_length != expected_bytes
            || snapshot.submitted_bytes != expected_bytes
            || snapshot.inflight_bytes != expected_bytes
            || !snapshot.source_retained
            || !snapshot.destination_retained
            || snapshot.retentions_released
        {
            self.async_failed_closed = Some(format!(
                "provider async expert transfer snapshot invariants failed for policy job {policy_job_id}: contract={} bytes={}/{} retained={}/{} released={}",
                snapshot.contract_version,
                snapshot.byte_length,
                expected_bytes,
                snapshot.source_retained,
                snapshot.destination_retained,
                snapshot.retentions_released
            ));
            self.async_stats.last_error = self.async_failed_closed.clone();
            std::mem::forget(provider_job);
            std::mem::forget(source);
            std::mem::forget(owner);
            return Err(CudaExternalExpertError::InvalidState(
                self.async_failed_closed.clone().unwrap_or_default(),
            ));
        }
        let report = async_report_from_provider(
            AsyncReportFields {
                policy_job_id,
                resource_id,
                resource_generation,
                tensor_name: request.tensor_name,
                layer: request.layer,
                expert: request.expert,
                staging_released: false,
                device_budget_committed: true,
            },
            &snapshot,
        );
        self.async_stats.submitted_jobs = self.async_stats.submitted_jobs.saturating_add(1);
        self.async_stats.submitted_bytes = self
            .async_stats
            .submitted_bytes
            .saturating_add(expected_bytes);
        self.async_stats.staging_bytes_outstanding = self
            .async_stats
            .staging_bytes_outstanding
            .saturating_add(expected_bytes);
        self.async_stats.staging_bytes_peak = self
            .async_stats
            .staging_bytes_peak
            .max(self.async_stats.staging_bytes_outstanding);
        self.async_stats.pending_jobs = (self.async_jobs.len() + 1) as u32;
        self.async_stats.last_error = None;
        self.async_jobs.push(PendingAsyncExpertUpload {
            policy_job_id,
            provider_job,
            source: Some(source),
            owner: Some(owner),
            reservation_id,
            resource_id,
            resource_generation,
            tensor_name: request.tensor_name.to_string(),
            layer: request.layer,
            expert: request.expert,
            n_expert: request.n_expert,
            dtype: request.dtype,
            shape: request.shape,
            byte_size: expected_bytes,
            group_id,
            cancellation_requested: false,
            last_cancellation_outcome: None,
        });
        let budget_used_bytes = self.budget.snapshot()?.used_bytes;
        Ok(CudaAsyncExpertTransferSubmissionResult::Submitted {
            submission: CudaAsyncExpertTransferSubmission {
                schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
                policy_job_id,
                report,
                pending_jobs: self.async_jobs.len() as u32,
                staging_bytes_outstanding: self.async_stats.staging_bytes_outstanding,
                device_budget_used_bytes: budget_used_bytes,
            },
        })
    }

    fn refresh_async_group_state(group: &mut AsyncExpertGroup) {
        if group
            .members
            .values()
            .any(|member| member.state == CudaAsyncExpertTransferGroupMemberState::FailedRetained)
        {
            group.state = CudaAsyncExpertTransferGroupState::FailedRetained;
            return;
        }
        let all_registered = group.expected_experts.iter().all(|expert| {
            group.members.get(expert).is_some_and(|member| {
                member.state == CudaAsyncExpertTransferGroupMemberState::RegisteredUnpublished
            })
        });
        group.state = if all_registered {
            CudaAsyncExpertTransferGroupState::ReadyForPublication
        } else {
            CudaAsyncExpertTransferGroupState::Pending
        };
    }

    fn build_async_group_report(group: &AsyncExpertGroup) -> CudaAsyncExpertTransferGroupReport {
        let mut members = Vec::with_capacity(group.expected_experts.len());
        let mut submitted_jobs = 0u32;
        let mut pending_jobs = 0u32;
        let mut registered_unpublished_jobs = 0u32;
        let mut published_jobs = 0u32;
        let mut failed_jobs = 0u32;
        let mut discarded_jobs = 0u32;
        for expert in &group.expected_experts {
            let member = group.members.get(expert);
            let state = member
                .map(|member| member.state)
                .unwrap_or(CudaAsyncExpertTransferGroupMemberState::NotSubmitted);
            if member.is_some_and(|member| member.policy_job_id.is_some()) {
                submitted_jobs = submitted_jobs.saturating_add(1);
            }
            match state {
                CudaAsyncExpertTransferGroupMemberState::Pending => {
                    pending_jobs = pending_jobs.saturating_add(1)
                }
                CudaAsyncExpertTransferGroupMemberState::RegisteredUnpublished => {
                    registered_unpublished_jobs = registered_unpublished_jobs.saturating_add(1)
                }
                CudaAsyncExpertTransferGroupMemberState::Published => {
                    published_jobs = published_jobs.saturating_add(1)
                }
                CudaAsyncExpertTransferGroupMemberState::FailedRetained => {
                    failed_jobs = failed_jobs.saturating_add(1)
                }
                CudaAsyncExpertTransferGroupMemberState::Discarded => {
                    discarded_jobs = discarded_jobs.saturating_add(1)
                }
                CudaAsyncExpertTransferGroupMemberState::NotSubmitted => {}
            }
            let member = member.expect("group member initialized for every expected expert");
            members.push(CudaAsyncExpertTransferGroupMemberReport {
                expert: *expert,
                policy_job_id: member.policy_job_id,
                resource_id: member.resource_id,
                resource_generation: member.resource_generation,
                state,
                failure: member.failure.clone(),
            });
        }
        CudaAsyncExpertTransferGroupReport {
            schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
            group_id: group.group_id,
            tensor_name: group.tensor_name.clone(),
            layer: group.layer,
            n_expert: group.n_expert,
            dtype: group.dtype.name().to_string(),
            shape: group.shape,
            byte_size: group.byte_size,
            state: group.state,
            expected_experts: group.expected_experts.clone(),
            members,
            submitted_jobs,
            pending_jobs,
            registered_unpublished_jobs,
            published_jobs,
            failed_jobs,
            discarded_jobs,
            binding_generation: group.binding_generation,
            failure: group.failure.clone(),
        }
    }

    fn push_async_group_history(&mut self, report: CudaAsyncExpertTransferGroupReport) {
        if self.async_group_history.len() >= MAX_ASYNC_EXPERT_GROUP_HISTORY {
            self.async_group_history.pop_front();
            self.async_group_history_evicted = self.async_group_history_evicted.saturating_add(1);
        }
        self.async_group_history.push_back(report);
        self.async_group_stats.history_entries = self.async_group_history.len();
        self.async_group_stats.history_evictions = self.async_group_history_evicted;
    }

    pub fn async_expert_transfer_group_stats(&self) -> CudaAsyncExpertTransferGroupStats {
        let mut stats = self.async_group_stats.clone();
        stats.active_groups = self.async_groups.len();
        stats.history_entries = self.async_group_history.len();
        stats.history_capacity = MAX_ASYNC_EXPERT_GROUP_HISTORY;
        stats.history_evictions = self.async_group_history_evicted;
        stats
    }

    pub fn configure_async_expert_transfer_group_limit(
        &mut self,
        max_active_groups: usize,
    ) -> Result<(), CudaExternalExpertError> {
        if max_active_groups == 0 || max_active_groups > 1024 {
            return Err(CudaExternalExpertError::InvalidConfiguration(
                "async expert transfer max_active_groups must be in 1..=1024".to_string(),
            ));
        }
        self.max_async_groups = max_active_groups;
        self.async_group_stats.max_active_groups = max_active_groups;
        Ok(())
    }

    pub fn async_expert_transfer_groups_snapshot(
        &self,
    ) -> Result<CudaAsyncExpertTransferGroupsSnapshot, CudaExternalExpertError> {
        self.runtime.transfer_accounting()?;
        let active = self
            .async_groups
            .values()
            .map(Self::build_async_group_report)
            .collect();
        Ok(CudaAsyncExpertTransferGroupsSnapshot {
            schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
            stats: self.async_expert_transfer_group_stats(),
            active,
            history: self.async_group_history.iter().cloned().collect(),
        })
    }

    pub fn async_expert_transfer_group_report(
        &self,
        group_id: u64,
    ) -> Result<CudaAsyncExpertTransferGroupReport, CudaExternalExpertError> {
        if let Some(group) = self.async_groups.get(&group_id) {
            return Ok(Self::build_async_group_report(group));
        }
        if let Some(report) = self
            .async_group_history
            .iter()
            .find(|report| report.group_id == group_id)
        {
            return Ok(report.clone());
        }
        Err(CudaExternalExpertError::NotFound(format!(
            "async expert transfer group {group_id}"
        )))
    }

    /// Create one bounded all-or-nothing publication group for a fixed tensor
    /// and expected expert set. Members are submitted through
    /// `begin_async_register_expert_slice_in_group`; the group becomes ready
    /// only after every expected member is provider-completed and registered,
    /// and becomes visible only through `publish_async_expert_group`.
    pub fn begin_async_expert_transfer_group(
        &mut self,
        spec: CudaAsyncExpertTransferGroupSpec<'_>,
    ) -> Result<CudaAsyncExpertTransferGroupReport, CudaExternalExpertError> {
        if let Some(reason) = &self.async_failed_closed {
            return Err(CudaExternalExpertError::InvalidState(format!(
                "async expert transfer manager is failed closed: {reason}"
            )));
        }
        if self.async_groups.len() >= self.max_async_groups {
            self.async_group_stats.group_admission_rejections = self
                .async_group_stats
                .group_admission_rejections
                .saturating_add(1);
            self.async_group_stats.last_error = Some(format!(
                "async expert transfer group limit reached ({} active groups)",
                self.max_async_groups
            ));
            return Err(CudaExternalExpertError::Busy(format!(
                "async expert transfer group limit reached ({} active groups)",
                self.max_async_groups
            )));
        }
        let (byte_size, expected_experts) = validate_async_expert_group_spec(spec)?;
        let group_id = self.next_async_group_id;
        self.next_async_group_id = group_id.checked_add(1).ok_or_else(|| {
            CudaExternalExpertError::InvalidState(
                "async expert transfer group id overflow".to_string(),
            )
        })?;
        let mut members = BTreeMap::new();
        for &expert in &expected_experts {
            members.insert(
                expert,
                AsyncExpertGroupMember {
                    expert,
                    policy_job_id: None,
                    resource_id: None,
                    resource_generation: None,
                    state: CudaAsyncExpertTransferGroupMemberState::NotSubmitted,
                    failure: None,
                },
            );
        }
        let group = AsyncExpertGroup {
            group_id,
            tensor_name: spec.tensor_name.to_string(),
            layer: spec.layer,
            n_expert: spec.n_expert,
            dtype: spec.dtype,
            shape: spec.shape,
            byte_size,
            expected_experts,
            members,
            state: CudaAsyncExpertTransferGroupState::Pending,
            binding_generation: None,
            failure: None,
        };
        let report = Self::build_async_group_report(&group);
        self.async_groups.insert(group_id, group);
        self.async_group_stats.groups_created =
            self.async_group_stats.groups_created.saturating_add(1);
        self.async_group_stats.last_error = None;
        Ok(report)
    }

    /// Submit one member of an active async publication group. Clean
    /// pre-submit admission failures leave the group unchanged so the member can
    /// be retried; fatal post-submit uncertainty latches the group failed.
    pub fn begin_async_register_expert_slice_in_group(
        &mut self,
        group_id: u64,
        request: CudaExternalExpertSlice<'_>,
    ) -> Result<CudaAsyncExpertTransferSubmission, CudaExternalExpertError> {
        match self.submit_group_slice(group_id, request, None)? {
            CudaAsyncExpertTransferSubmissionResult::Submitted { submission } => Ok(submission),
            CudaAsyncExpertTransferSubmissionResult::Cancelled { .. } => {
                Err(CudaExternalExpertError::InvalidState(
                    "non-cancellable group expert transfer submission was cancelled before commit"
                        .to_string(),
                ))
            }
        }
    }

    /// Submit one member of an active async publication group with an explicit
    /// pre-submission cancellation token. A pre-submission cancellation leaves
    /// the member NotSubmitted and the group unchanged with no resources held.
    pub fn begin_async_register_expert_slice_in_group_cancellable(
        &mut self,
        group_id: u64,
        request: CudaExternalExpertSlice<'_>,
        cancellation: &GpuCancellationRequest,
    ) -> Result<CudaAsyncExpertTransferSubmissionResult, CudaExternalExpertError> {
        self.submit_group_slice(group_id, request, Some(cancellation))
    }

    fn submit_group_slice(
        &mut self,
        group_id: u64,
        request: CudaExternalExpertSlice<'_>,
        cancellation: Option<&GpuCancellationRequest>,
    ) -> Result<CudaAsyncExpertTransferSubmissionResult, CudaExternalExpertError> {
        if let Some(reason) = &self.async_failed_closed {
            return Err(CudaExternalExpertError::InvalidState(format!(
                "async expert transfer manager is failed closed: {reason}"
            )));
        }
        {
            let Some(group) = self.async_groups.get(&group_id) else {
                return Err(CudaExternalExpertError::NotFound(format!(
                    "async expert transfer group {group_id}"
                )));
            };
            if group.state != CudaAsyncExpertTransferGroupState::Pending {
                return Err(CudaExternalExpertError::InvalidState(format!(
                    "async expert transfer group {group_id} is {} and does not accept submissions",
                    group.state.label()
                )));
            }
            if request.tensor_name != group.tensor_name
                || request.layer != group.layer
                || request.n_expert != group.n_expert
                || request.dtype != group.dtype
                || request.shape != group.shape
            {
                return Err(CudaExternalExpertError::InvalidConfiguration(format!(
                    "async expert transfer group {group_id} metadata does not match submitted slice"
                )));
            }
            let Some(member) = group.members.get(&request.expert) else {
                return Err(CudaExternalExpertError::InvalidConfiguration(format!(
                    "expert {} is not in async expert transfer group {group_id} expected set",
                    request.expert
                )));
            };
            if member.policy_job_id.is_some()
                || member.state != CudaAsyncExpertTransferGroupMemberState::NotSubmitted
            {
                return Err(CudaExternalExpertError::Duplicate(format!(
                    "expert {} already submitted for async expert transfer group {group_id}",
                    request.expert
                )));
            }
        }
        match self.submit_async_slice(request, Some(group_id), cancellation) {
            Ok(CudaAsyncExpertTransferSubmissionResult::Submitted { submission }) => {
                if let Some(group) = self.async_groups.get_mut(&group_id) {
                    if let Some(member) = group.members.get_mut(&request.expert) {
                        member.policy_job_id = Some(submission.policy_job_id);
                        member.resource_id = Some(submission.report.resource_id);
                        member.resource_generation = Some(submission.report.resource_generation);
                        member.state = CudaAsyncExpertTransferGroupMemberState::Pending;
                        member.failure = None;
                    }
                    Self::refresh_async_group_state(group);
                }
                Ok(CudaAsyncExpertTransferSubmissionResult::Submitted { submission })
            }
            Ok(cancelled @ CudaAsyncExpertTransferSubmissionResult::Cancelled { .. }) => {
                Ok(cancelled)
            }
            Err(error) => {
                if self.async_failed_closed.is_some() {
                    self.mark_async_group_member_failed(
                        Some(group_id),
                        None,
                        Some(request.expert),
                        error.to_string(),
                    );
                }
                Err(error)
            }
        }
    }

    fn mark_async_group_member_registered(
        &mut self,
        group_id: Option<u64>,
        policy_job_id: u64,
        resource_id: u64,
        resource_generation: u64,
    ) {
        let Some(group_id) = group_id else {
            return;
        };
        let Some(group) = self.async_groups.get_mut(&group_id) else {
            return;
        };
        if let Some(member) = group
            .members
            .values_mut()
            .find(|member| member.policy_job_id == Some(policy_job_id))
        {
            member.resource_id = Some(resource_id);
            member.resource_generation = Some(resource_generation);
            member.state = CudaAsyncExpertTransferGroupMemberState::RegisteredUnpublished;
            member.failure = None;
        }
        Self::refresh_async_group_state(group);
    }

    fn mark_async_group_member_failed(
        &mut self,
        group_id: Option<u64>,
        policy_job_id: Option<u64>,
        expert: Option<u32>,
        error: String,
    ) {
        let Some(group_id) = group_id else {
            return;
        };
        let mut newly_failed = false;
        if let Some(group) = self.async_groups.get_mut(&group_id) {
            if let Some(member) = group.members.values_mut().find(|member| {
                (policy_job_id.is_some() && member.policy_job_id == policy_job_id)
                    || (policy_job_id.is_none() && expert == Some(member.expert))
            }) {
                member.state = CudaAsyncExpertTransferGroupMemberState::FailedRetained;
                member.failure = Some(error.clone());
            }
            if group.failure.is_none() {
                group.failure = Some(error.clone());
            }
            if group.state != CudaAsyncExpertTransferGroupState::FailedRetained {
                newly_failed = true;
            }
            Self::refresh_async_group_state(group);
        }
        if newly_failed {
            self.async_group_stats.failed_groups =
                self.async_group_stats.failed_groups.saturating_add(1);
        }
        self.async_group_stats.last_error = Some(error);
    }

    /// Explicitly publish a complete group by binding its full expected expert
    /// set at a quiescent boundary. Incomplete, failed, discarded or
    /// failed-closed groups are refused; repeat publication is idempotent.
    pub fn publish_async_expert_group(
        &mut self,
        session: &mut ForgeCoreSession,
        group_id: u64,
        expected_binding_generation: Option<u64>,
    ) -> Result<CudaAsyncExpertTransferGroupPublishReport, CudaExternalExpertError> {
        if let Some(report) = self
            .async_group_history
            .iter()
            .find(|report| report.group_id == group_id)
            .cloned()
        {
            return match report.state {
                CudaAsyncExpertTransferGroupState::Published => {
                    let binding_generation = report.binding_generation.ok_or_else(|| {
                        CudaExternalExpertError::InvalidState(format!(
                            "published async expert transfer group {group_id} has no binding generation"
                        ))
                    })?;
                    if let Some(expected) = expected_binding_generation {
                        if expected != binding_generation {
                            return Err(CudaExternalExpertError::StaleGeneration(format!(
                                "async expert transfer group {group_id} binding generation {binding_generation} does not match expected {expected}"
                            )));
                        }
                    }
                    Ok(CudaAsyncExpertTransferGroupPublishReport {
                        schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
                        group_id,
                        tensor_name: report.tensor_name.clone(),
                        bound_experts: report.expected_experts.clone(),
                        binding_generation,
                        bound_count: report.expected_experts.len() as u64,
                        replaced_count: 0,
                        removed_count: 0,
                        copied_bytes: 0,
                        already_published: true,
                        group: report,
                    })
                }
                CudaAsyncExpertTransferGroupState::Discarded => {
                    Err(CudaExternalExpertError::InvalidState(format!(
                        "async expert transfer group {group_id} was discarded and cannot be published"
                    )))
                }
                _ => Err(CudaExternalExpertError::InvalidState(format!(
                    "async expert transfer group {group_id} is not publishable in history state {}",
                    report.state.label()
                ))),
            };
        }
        if let Some(reason) = &self.async_failed_closed {
            return Err(CudaExternalExpertError::InvalidState(format!(
                "async expert transfer manager is failed closed; refusing group publication: {reason}"
            )));
        }
        let group = self.async_groups.get(&group_id).ok_or_else(|| {
            CudaExternalExpertError::NotFound(format!("async expert transfer group {group_id}"))
        })?;
        if group.state != CudaAsyncExpertTransferGroupState::ReadyForPublication {
            return Err(CudaExternalExpertError::InvalidState(format!(
                "async expert transfer group {group_id} is {} and cannot be published (submitted={}, pending={}, registered_unpublished={}, failed={})",
                group.state.label(),
                group.members.values().filter(|m| m.policy_job_id.is_some()).count(),
                group.members.values().filter(|m| m.state == CudaAsyncExpertTransferGroupMemberState::Pending).count(),
                group.members.values().filter(|m| m.state == CudaAsyncExpertTransferGroupMemberState::RegisteredUnpublished).count(),
                group.members.values().filter(|m| m.state == CudaAsyncExpertTransferGroupMemberState::FailedRetained).count(),
            )));
        }
        let tensor_name = group.tensor_name.clone();
        let expected_experts = group.expected_experts.clone();
        for expert in &expected_experts {
            let member = group.members.get(expert).ok_or_else(|| {
                CudaExternalExpertError::InvalidState(format!(
                    "async expert transfer group {group_id} missing member expert {expert}"
                ))
            })?;
            let resource_id = member.resource_id.ok_or_else(|| {
                CudaExternalExpertError::InvalidState(format!(
                    "async expert transfer group {group_id} expert {expert} has no registered resource"
                ))
            })?;
            let resource = self.resources.get(&resource_id).ok_or_else(|| {
                CudaExternalExpertError::InvalidState(format!(
                    "async expert transfer group {group_id} resource {resource_id} is missing"
                ))
            })?;
            if resource.state != CudaExternalExpertResourceState::Registered
                || resource.bound
                || resource.async_group_id != Some(group_id)
                || resource.async_policy_job_id != member.policy_job_id
                || resource.publication_barrier_passed
            {
                return Err(CudaExternalExpertError::InvalidState(format!(
                    "async expert transfer group {group_id} resource {resource_id} is not in expected unpublished registered state"
                )));
            }
        }
        let bind = self.bind_expert_group_internal(
            session,
            &tensor_name,
            &expected_experts,
            expected_binding_generation,
            Some(group_id),
        )?;
        for resource in self.resources.values_mut() {
            if resource.async_group_id == Some(group_id) {
                resource.publication_barrier_passed = true;
            }
        }
        let report = {
            let group = self.async_groups.get_mut(&group_id).ok_or_else(|| {
                CudaExternalExpertError::NotFound(format!("async expert transfer group {group_id}"))
            })?;
            group.state = CudaAsyncExpertTransferGroupState::Published;
            group.binding_generation = Some(bind.binding_generation);
            for member in group.members.values_mut() {
                if member.state == CudaAsyncExpertTransferGroupMemberState::RegisteredUnpublished {
                    member.state = CudaAsyncExpertTransferGroupMemberState::Published;
                }
            }
            Self::build_async_group_report(group)
        };
        self.async_groups.remove(&group_id);
        self.push_async_group_history(report.clone());
        self.async_group_stats.published_groups =
            self.async_group_stats.published_groups.saturating_add(1);
        self.async_group_stats.last_error = None;
        Ok(CudaAsyncExpertTransferGroupPublishReport {
            schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
            group_id,
            tensor_name,
            bound_experts: bind.bound_experts,
            binding_generation: bind.binding_generation,
            bound_count: bind.bound_count,
            replaced_count: bind.replaced_count,
            removed_count: bind.removed_count,
            copied_bytes: bind.copied_bytes,
            already_published: false,
            group: report,
        })
    }

    /// Discard unpublished registered members of a group that has no pending
    /// provider jobs. Safe members are released; a FailedRetained member is
    /// never freed and keeps the group failed for restart diagnostics.
    pub fn discard_async_expert_group(
        &mut self,
        session: &mut ForgeCoreSession,
        group_id: u64,
    ) -> Result<CudaAsyncExpertTransferGroupReport, CudaExternalExpertError> {
        if let Some(report) = self
            .async_group_history
            .iter()
            .find(|report| report.group_id == group_id)
            .cloned()
        {
            return match report.state {
                CudaAsyncExpertTransferGroupState::Discarded => Ok(report),
                CudaAsyncExpertTransferGroupState::Published => {
                    Err(CudaExternalExpertError::InvalidState(format!(
                        "async expert transfer group {group_id} is already published; unbind and release resources explicitly"
                    )))
                }
                _ => Err(CudaExternalExpertError::InvalidState(format!(
                    "async expert transfer group {group_id} is not active"
                ))),
            };
        }
        let Some(group) = self.async_groups.get(&group_id) else {
            return Err(CudaExternalExpertError::NotFound(format!(
                "async expert transfer group {group_id}"
            )));
        };
        if group
            .members
            .values()
            .any(|member| member.state == CudaAsyncExpertTransferGroupMemberState::Pending)
        {
            return Err(CudaExternalExpertError::Busy(format!(
                "async expert transfer group {group_id} still has pending provider jobs; poll/wait until terminal before discard"
            )));
        }
        let to_release: Vec<(u32, u64)> = group
            .members
            .values()
            .filter(|member| {
                member.state == CudaAsyncExpertTransferGroupMemberState::RegisteredUnpublished
            })
            .filter_map(|member| {
                member
                    .resource_id
                    .map(|resource_id| (member.expert, resource_id))
            })
            .collect();
        for (expert, resource_id) in to_release {
            if self.resources.contains_key(&resource_id) {
                self.release_expert_resource_internal(session, resource_id, Some(group_id))?;
            }
            if let Some(group) = self.async_groups.get_mut(&group_id) {
                if let Some(member) = group.members.get_mut(&expert) {
                    member.state = CudaAsyncExpertTransferGroupMemberState::Discarded;
                    member.failure = None;
                }
                Self::refresh_async_group_state(group);
            }
        }
        let report = {
            let group = self.async_groups.get_mut(&group_id).ok_or_else(|| {
                CudaExternalExpertError::NotFound(format!("async expert transfer group {group_id}"))
            })?;
            for member in group.members.values_mut() {
                if member.state == CudaAsyncExpertTransferGroupMemberState::NotSubmitted {
                    member.state = CudaAsyncExpertTransferGroupMemberState::Discarded;
                }
            }
            let has_failed = group.members.values().any(|member| {
                member.state == CudaAsyncExpertTransferGroupMemberState::FailedRetained
            });
            if has_failed {
                group.state = CudaAsyncExpertTransferGroupState::FailedRetained;
                let report = Self::build_async_group_report(group);
                self.async_group_stats.last_error = group.failure.clone();
                return Ok(report);
            }
            group.state = CudaAsyncExpertTransferGroupState::Discarded;
            group.failure = None;
            Self::build_async_group_report(group)
        };
        self.async_groups.remove(&group_id);
        self.push_async_group_history(report.clone());
        self.async_group_stats.discarded_groups =
            self.async_group_stats.discarded_groups.saturating_add(1);
        self.async_group_stats.last_error = None;
        Ok(report)
    }

    fn pending_async_report(job: &PendingAsyncExpertUpload) -> CudaAsyncExpertTransferReport {
        let mut report = async_report_from_provider(
            AsyncReportFields {
                policy_job_id: job.policy_job_id,
                resource_id: job.resource_id,
                resource_generation: job.resource_generation,
                tensor_name: &job.tensor_name,
                layer: job.layer,
                expert: job.expert,
                staging_released: job.source.is_none(),
                device_budget_committed: true,
            },
            job.provider_job.snapshot(),
        );
        apply_pending_job_lifecycle(&mut report, job);
        report
    }

    /// Query the lifecycle stage and honest cancellation disposition of one
    /// async policy job. No cancellation state is fabricated for pending
    /// provider work or completed/published resources.
    pub fn async_expert_transfer_lifecycle(
        &self,
        policy_job_id: u64,
    ) -> Result<CudaAsyncExpertTransferLifecycleReport, CudaExternalExpertError> {
        let process_restart_required = forge_core::process_safety_observation().restart_required
            || self.async_failed_closed.is_some()
            || self.async_stats.retained_failed_jobs > 0;
        if let Some(job) = self
            .async_jobs
            .iter()
            .find(|job| job.policy_job_id == policy_job_id)
        {
            return Ok(CudaAsyncExpertTransferLifecycleReport {
                schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
                policy_job_id,
                stage: CudaAsyncExpertTransferLifecycleStage::PendingProvider,
                state: CudaAsyncExpertTransferState::Pending,
                publication_visible: false,
                group_id: job.group_id,
                resource_id: Some(job.resource_id),
                provider_runtime_epoch: Some(job.provider_job.job_id().runtime_epoch),
                provider_job_id: Some(job.provider_job.job_id().job_id),
                provider_job_generation: Some(job.provider_job.job_id().job_generation),
                in_flight_cancellation_supported: false,
                cancellation_supported: false,
                cancellation_disposition:
                    CudaAsyncExpertTransferCancellationDisposition::UnsupportedPendingProviderWork,
                failure: None,
                provider_submitted: true,
                cancellation_requested: job.cancellation_requested,
                last_cancellation_outcome: job.last_cancellation_outcome,
                abandoned: false,
                owner_thread_drain_pending: false,
                session_shutdown_blocked: true,
                process_restart_required,
                fully_released_terminal: false,
            });
        }
        if let Some(abandoned) = self
            .abandoned_jobs
            .iter()
            .find(|job| job.policy_job_id == policy_job_id)
        {
            return Ok(CudaAsyncExpertTransferLifecycleReport {
                schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
                policy_job_id,
                stage: CudaAsyncExpertTransferLifecycleStage::AbandonedPendingCompletion,
                state: CudaAsyncExpertTransferState::Pending,
                publication_visible: false,
                group_id: abandoned.group_id,
                resource_id: Some(abandoned.snapshot.resource_id),
                provider_runtime_epoch: Some(abandoned.provider_identity.runtime_epoch),
                provider_job_id: Some(abandoned.provider_identity.job_id),
                provider_job_generation: Some(abandoned.provider_identity.job_generation),
                in_flight_cancellation_supported: false,
                cancellation_supported: false,
                cancellation_disposition:
                    CudaAsyncExpertTransferCancellationDisposition::AwaitAbandonedProviderCompletion,
                failure: None,
                provider_submitted: true,
                cancellation_requested: true,
                last_cancellation_outcome: Some(CudaCancellationOutcome::AbandonedPendingCompletion),
                abandoned: true,
                owner_thread_drain_pending: false,
                session_shutdown_blocked: true,
                process_restart_required,
                fully_released_terminal: false,
            });
        }
        let history = self
            .async_history
            .iter()
            .find(|report| report.policy_job_id == policy_job_id)
            .cloned()
            .ok_or_else(|| {
                CudaExternalExpertError::NotFound(format!(
                    "async expert transfer job {policy_job_id}"
                ))
            })?;
        let resource = self
            .resources
            .values()
            .find(|resource| resource.async_policy_job_id == Some(policy_job_id));
        if let Some(resource) = resource {
            let (stage, disposition, visible) = if resource.bound {
                (
                    CudaAsyncExpertTransferLifecycleStage::PublishedBound,
                    CudaAsyncExpertTransferCancellationDisposition::UnbindThenRelease,
                    true,
                )
            } else {
                (
                    CudaAsyncExpertTransferLifecycleStage::RegisteredUnpublished,
                    CudaAsyncExpertTransferCancellationDisposition::DiscardUnpublishedOnly,
                    false,
                )
            };
            let state = history.state;
            return Ok(CudaAsyncExpertTransferLifecycleReport {
                schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
                policy_job_id,
                stage,
                state,
                publication_visible: visible,
                group_id: resource.async_group_id,
                resource_id: Some(resource.resource_id),
                provider_runtime_epoch: Some(history.provider_runtime_epoch),
                provider_job_id: Some(history.provider_job_id),
                provider_job_generation: Some(history.provider_job_generation),
                in_flight_cancellation_supported: false,
                cancellation_supported: false,
                cancellation_disposition: disposition,
                failure: history.failure.clone(),
                provider_submitted: true,
                cancellation_requested: history.cancellation_requested,
                last_cancellation_outcome: history.last_cancellation_outcome,
                abandoned: history.abandoned,
                owner_thread_drain_pending: false,
                session_shutdown_blocked: process_restart_required,
                process_restart_required,
                fully_released_terminal: false,
            });
        }
        let failed_retained = history.state == CudaAsyncExpertTransferState::FailedRetained;
        let (stage, state, disposition) = if failed_retained {
            (
                CudaAsyncExpertTransferLifecycleStage::FailedRetained,
                CudaAsyncExpertTransferState::FailedRetained,
                CudaAsyncExpertTransferCancellationDisposition::RestartRequired,
            )
        } else {
            (
                CudaAsyncExpertTransferLifecycleStage::ReleasedOrDiscarded,
                history.state,
                CudaAsyncExpertTransferCancellationDisposition::NoActionAlreadyReleased,
            )
        };
        let fully_released_terminal = !failed_retained
            && history.state == CudaAsyncExpertTransferState::Completed
            && history.provider_retentions_released
            && history.staging_released;
        Ok(CudaAsyncExpertTransferLifecycleReport {
            schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
            policy_job_id,
            stage,
            state,
            publication_visible: false,
            group_id: None,
            resource_id: None,
            provider_runtime_epoch: Some(history.provider_runtime_epoch),
            provider_job_id: Some(history.provider_job_id),
            provider_job_generation: Some(history.provider_job_generation),
            in_flight_cancellation_supported: false,
            cancellation_supported: false,
            cancellation_disposition: disposition,
            failure: history.failure.clone(),
            provider_submitted: true,
            cancellation_requested: history.cancellation_requested,
            last_cancellation_outcome: history.last_cancellation_outcome,
            abandoned: history.abandoned,
            owner_thread_drain_pending: false,
            session_shutdown_blocked: failed_retained || process_restart_required,
            process_restart_required: process_restart_required || failed_retained,
            fully_released_terminal,
        })
    }

    fn finish_completed_async_upload(
        &mut self,
        session: &mut ForgeCoreSession,
        job: &mut PendingAsyncExpertUpload,
    ) -> Result<CudaAsyncExpertTransferReport, CudaExternalExpertError> {
        let snapshot = job.provider_job.snapshot().clone();
        if snapshot.state != GpuExpertTransferState::Completed
            || snapshot.contract_version != GPU_EXPERT_TRANSFER_CONTRACT_VERSION
            || snapshot.byte_length != job.byte_size
            || snapshot.completed_bytes != job.byte_size
            || snapshot.failed_bytes != 0
            || snapshot.unknown_bytes != 0
            || snapshot.inflight_bytes != 0
            || snapshot.source_retained
            || snapshot.destination_retained
            || !snapshot.retentions_released
            || snapshot.terminal_ns.is_none()
        {
            return Err(CudaExternalExpertError::InvalidState(format!(
                "provider job for policy job {} is not in a valid completed state",
                job.policy_job_id
            )));
        }
        if let Some(mut source) = job.source.take() {
            if let Err(error) = source.release() {
                job.source = Some(source);
                return Err(error.into());
            }
            self.async_stats.staging_bytes_outstanding = self
                .async_stats
                .staging_bytes_outstanding
                .saturating_sub(job.byte_size);
        }
        let owner = job.owner.as_mut().ok_or_else(|| {
            CudaExternalExpertError::InvalidState(format!(
                "pending async job {} lost its device owner",
                job.policy_job_id
            ))
        })?;
        let view = owner.device_view(0, job.byte_size, GpuMemoryAccess::ReadOnly)?;
        let descriptor = GpuExpertBufferDescriptor::new(
            job.resource_id,
            job.resource_generation,
            &job.tensor_name,
            job.layer,
            job.expert,
            job.n_expert,
            job.dtype,
            job.shape,
        );
        let observation = session.gpu_expert_register_buffer(view, descriptor)?;
        if observation.kind != forge_core::StreamingResourceKind::Expert
            || observation.placement != NativeStreamingPlacement::ExternalDevice
            || observation.device != Some(self.device)
            || !observation.immutable
            || observation.byte_size != job.byte_size
            || observation.copied_bytes != 0
            || !observation.direct_pointer_binding_verified
        {
            return Err(CudaExternalExpertError::InvalidState(format!(
                "native observation mismatch for async external expert resource {}",
                job.resource_id
            )));
        }
        let owner = job.owner.take().ok_or_else(|| {
            CudaExternalExpertError::InvalidState(format!(
                "pending async job {} lost its device owner",
                job.policy_job_id
            ))
        })?;
        self.resources.insert(
            job.resource_id,
            RegisteredCudaExpert {
                resource_id: job.resource_id,
                resource_generation: job.resource_generation,
                tensor_name: job.tensor_name.clone(),
                layer: job.layer,
                expert: job.expert,
                n_expert: job.n_expert,
                dtype: job.dtype,
                shape: job.shape,
                byte_size: job.byte_size,
                reservation_id: job.reservation_id,
                state: CudaExternalExpertResourceState::Registered,
                bound: false,
                binding_generation: 0,
                owner: Some(owner),
                completion: None,
                async_policy_job_id: Some(job.policy_job_id),
                async_group_id: job.group_id,
                publication_barrier_passed: job.group_id.is_none(),
            },
        );
        self.stats.resources_registered_total =
            self.stats.resources_registered_total.saturating_add(1);
        self.stats.bytes_reserved_total =
            self.stats.bytes_reserved_total.saturating_add(job.byte_size);
        self.stats.resources_live = self.resources.len() as u32;
        self.stats.last_error = None;
        self.async_stats.completed_resource_registrations = self
            .async_stats
            .completed_resource_registrations
            .saturating_add(1);
        let mut report = async_report_from_provider(
            AsyncReportFields {
                policy_job_id: job.policy_job_id,
                resource_id: job.resource_id,
                resource_generation: job.resource_generation,
                tensor_name: &job.tensor_name,
                layer: job.layer,
                expert: job.expert,
                staging_released: job.source.is_none(),
                device_budget_committed: true,
            },
            &snapshot,
        );
        apply_pending_job_lifecycle(&mut report, job);
        Ok(report)
    }

    fn drain_abandoned_async_jobs(&mut self) -> AbandonedDrainOutcome {
        if self.abandoned_jobs.is_empty() {
            self.async_stats.abandoned_jobs = 0;
            self.async_stats.abandoned_bytes_outstanding = 0;
            return AbandonedDrainOutcome {
                released: 0,
                failed: 0,
                error: None,
            };
        }
        let abandoned = std::mem::take(&mut self.abandoned_jobs);
        let mut kept = Vec::new();
        let mut released = 0u32;
        let mut failed = 0u32;
        let mut error = None;
        for mut record in abandoned {
            match self.runtime.expert_transfer_record(record.provider_identity) {
                Ok(Some(snapshot)) => match snapshot.state {
                    GpuExpertTransferState::Pending => kept.push(record),
                    GpuExpertTransferState::Completed => {
                        if snapshot.contract_version != GPU_EXPERT_TRANSFER_CONTRACT_VERSION
                            || snapshot.byte_length != record.byte_size
                            || snapshot.completed_bytes != record.byte_size
                            || snapshot.failed_bytes != 0
                            || snapshot.unknown_bytes != 0
                            || snapshot.inflight_bytes != 0
                            || snapshot.source_retained
                            || snapshot.destination_retained
                            || !snapshot.retentions_released
                        {
                            let message = format!(
                                "abandoned provider job {} reached Completed with invalid terminal accounting; retaining resources fail-closed",
                                record.policy_job_id
                            );
                            self.async_failed_closed = Some(message.clone());
                            self.async_stats.last_error = Some(message.clone());
                            self.stats.last_error = Some(message);
                            kept.push(record);
                            continue;
                        }
                        let mut release_error = None;
                        if let Some(mut source) = record.source.take() {
                            if let Err(error) = source.release() {
                                record.source = Some(source);
                                release_error = Some(format!(
                                    "release abandoned staging for policy job {}: {error}",
                                    record.policy_job_id
                                ));
                            }
                        }
                        if release_error.is_none() {
                            if let Some(mut owner) = record.owner.take() {
                                if let Err(error) = owner.release() {
                                    record.owner = Some(owner);
                                    release_error = Some(format!(
                                        "release abandoned owner for policy job {}: {error}",
                                        record.policy_job_id
                                    ));
                                }
                            }
                        }
                        if release_error.is_none() {
                            if let Err(error) =
                                self.budget.finalize_release(record.reservation_id)
                            {
                                release_error = Some(format!(
                                    "finalize abandoned device budget for policy job {}: {error}",
                                    record.policy_job_id
                                ));
                            }
                        }
                        if let Some(message) = release_error {
                            self.async_failed_closed = Some(message.clone());
                            self.async_stats.last_error = Some(message.clone());
                            self.stats.last_error = Some(message.clone());
                            kept.push(record);
                            error.get_or_insert(message);
                            continue;
                        }
                        self.async_stats.staging_bytes_outstanding = self
                            .async_stats
                            .staging_bytes_outstanding
                            .saturating_sub(record.byte_size);
                        self.async_stats.abandoned_completed_and_released = self
                            .async_stats
                            .abandoned_completed_and_released
                            .saturating_add(1);
                        let mut report = record.snapshot.clone();
                        report.state = CudaAsyncExpertTransferState::Completed;
                        report.completed_bytes = record.byte_size;
                        report.failed_bytes = 0;
                        report.unknown_bytes = 0;
                        report.inflight_bytes = 0;
                        report.provider_source_retained = false;
                        report.provider_destination_retained = false;
                        report.provider_retentions_released = true;
                        report.staging_released = record.source.is_none();
                        report.abandoned = true;
                        report.terminal_ns = snapshot.terminal_ns;
                        report.failure = snapshot
                            .failure
                            .as_ref()
                            .map(|failure| failure.message.clone());
                        self.push_async_history(report);
                        released = released.saturating_add(1);
                    }
                    GpuExpertTransferState::FailedRetained => {
                        if let Some(source) = record.source.take() {
                            std::mem::forget(source);
                        }
                        if let Some(owner) = record.owner.take() {
                            std::mem::forget(owner);
                        }
                        let message = format!(
                            "abandoned async expert transfer job {} failed and was retained fail-closed; process restart required",
                            record.policy_job_id
                        );
                        let mut report = record.snapshot.clone();
                        report.state = CudaAsyncExpertTransferState::FailedRetained;
                        report.completed_bytes = 0;
                        report.failed_bytes = record.byte_size;
                        report.unknown_bytes = 0;
                        report.inflight_bytes = 0;
                        report.provider_source_retained = true;
                        report.provider_destination_retained = true;
                        report.provider_retentions_released = false;
                        report.staging_released = false;
                        report.abandoned = true;
                        report.terminal_ns = snapshot.terminal_ns;
                        report.failure = Some(message.clone());
                        self.async_failed_closed = Some(message.clone());
                        self.async_stats.abandoned_failed_retained = self
                            .async_stats
                            .abandoned_failed_retained
                            .saturating_add(1);
                        self.record_async_failed(report, message.clone());
                        self.stats.last_error = Some(message.clone());
                        error.get_or_insert(message);
                        failed = failed.saturating_add(1);
                    }
                },
                Ok(None) => kept.push(record),
                Err(error_value) => {
                    let message = format!(
                        "observe abandoned async expert transfer job {}: {error_value}",
                        record.policy_job_id
                    );
                    self.async_failed_closed = Some(message.clone());
                    self.async_stats.last_error = Some(message.clone());
                    self.stats.last_error = Some(message.clone());
                    kept.push(record);
                    error.get_or_insert(message);
                }
            }
        }
        self.abandoned_jobs = kept;
        self.async_stats.abandoned_jobs = self.abandoned_jobs.len() as u32;
        self.async_stats.abandoned_bytes_outstanding = self
            .abandoned_jobs
            .iter()
            .map(|job| job.byte_size)
            .sum();
        AbandonedDrainOutcome {
            released,
            failed,
            error,
        }
    }

    /// Poll pending async expert uploads once without blocking. Successful
    /// provider completion is only then registered as a native external expert
    /// resource; failures enter consumer fail-closed retention and are reported
    /// in the bounded history/snapshot. Abandoned jobs are drained from the
    /// provider terminal record with resources/budget retained until proof.
    pub fn poll_async_expert_transfers(
        &mut self,
        session: &mut ForgeCoreSession,
    ) -> Result<CudaAsyncExpertTransferDrainReport, CudaExternalExpertError> {
        let abandoned_drain = self.drain_abandoned_async_jobs();
        let jobs = std::mem::take(&mut self.async_jobs);
        let mut kept = Vec::new();
        let mut completed_now = 0u32;
        let mut failed_now = 0u32;
        let mut last_error = abandoned_drain.error.clone();
        for mut job in jobs {
            match job.provider_job.query() {
                Ok(GpuExpertTransferState::Pending) => kept.push(job),
                Ok(GpuExpertTransferState::Completed) => {
                    match self.finish_completed_async_upload(session, &mut job) {
                        Ok(mut report) => {
                            apply_pending_job_lifecycle(&mut report, &job);
                            let group_id = job.group_id;
                            let policy_job_id = job.policy_job_id;
                            let resource_id = job.resource_id;
                            let resource_generation = job.resource_generation;
                            self.async_stats.completed_jobs =
                                self.async_stats.completed_jobs.saturating_add(1);
                            self.async_stats.completed_bytes = self
                                .async_stats
                                .completed_bytes
                                .saturating_add(report.completed_bytes);
                            self.mark_async_group_member_registered(
                                group_id,
                                policy_job_id,
                                resource_id,
                                resource_generation,
                            );
                            self.push_async_history(report);
                            completed_now = completed_now.saturating_add(1);
                        }
                        Err(error) => {
                            let message = format!(
                                "RAMforge completion/registration failed for policy job {}: {error}",
                                job.policy_job_id
                            );
                            let snapshot = job.provider_job.snapshot().clone();
                            let staging_released = job.source.is_none();
                            let mut report = async_report_from_provider(
                                AsyncReportFields {
                                    policy_job_id: job.policy_job_id,
                                    resource_id: job.resource_id,
                                    resource_generation: job.resource_generation,
                                    tensor_name: &job.tensor_name,
                                    layer: job.layer,
                                    expert: job.expert,
                                    staging_released,
                                    device_budget_committed: true,
                                },
                                &snapshot,
                            );
                            apply_pending_job_lifecycle(&mut report, &job);
                            report.state = CudaAsyncExpertTransferState::FailedRetained;
                            if let Some(source) = job.source.take() {
                                std::mem::forget(source);
                            }
                            if let Some(owner) = job.owner.take() {
                                std::mem::forget(owner);
                            }
                            self.async_failed_closed = Some(message.clone());
                            self.mark_async_group_member_failed(
                                job.group_id,
                                Some(job.policy_job_id),
                                None,
                                message.clone(),
                            );
                            self.record_async_failed(report, message.clone());
                            last_error = Some(message);
                            failed_now = failed_now.saturating_add(1);
                        }
                    }
                }
                Ok(GpuExpertTransferState::FailedRetained) => {
                    let message = format!(
                        "RAMforge observed terminal provider failure state for policy job {}",
                        job.policy_job_id
                    );
                    let snapshot = job.provider_job.snapshot().clone();
                    let mut report = async_report_from_provider(
                        AsyncReportFields {
                            policy_job_id: job.policy_job_id,
                            resource_id: job.resource_id,
                            resource_generation: job.resource_generation,
                            tensor_name: &job.tensor_name,
                            layer: job.layer,
                            expert: job.expert,
                            staging_released: false,
                            device_budget_committed: true,
                        },
                        &snapshot,
                    );
                    apply_pending_job_lifecycle(&mut report, &job);
                    if let Some(source) = job.source.take() {
                        std::mem::forget(source);
                    }
                    if let Some(owner) = job.owner.take() {
                        std::mem::forget(owner);
                    }
                    std::mem::forget(job.provider_job);
                    self.async_failed_closed = Some(message.clone());
                    self.mark_async_group_member_failed(
                        job.group_id,
                        Some(job.policy_job_id),
                        None,
                        message.clone(),
                    );
                    self.record_async_failed(report, message.clone());
                    last_error = Some(message);
                    failed_now = failed_now.saturating_add(1);
                }
                Err(error) => {
                    let snapshot = job.provider_job.snapshot().clone();
                    let mut report = async_report_from_provider(
                        AsyncReportFields {
                            policy_job_id: job.policy_job_id,
                            resource_id: job.resource_id,
                            resource_generation: job.resource_generation,
                            tensor_name: &job.tensor_name,
                            layer: job.layer,
                            expert: job.expert,
                            staging_released: false,
                            device_budget_committed: true,
                        },
                        &snapshot,
                    );
                    apply_pending_job_lifecycle(&mut report, &job);
                    report.state = CudaAsyncExpertTransferState::FailedRetained;
                    if let Some(source) = job.source.take() {
                        std::mem::forget(source);
                    }
                    if let Some(owner) = job.owner.take() {
                        std::mem::forget(owner);
                    }
                    let message = format!(
                        "provider async expert transfer failure for policy job {}: {error}",
                        report.policy_job_id
                    );
                    std::mem::forget(job.provider_job);
                    self.async_failed_closed = Some(message.clone());
                    self.mark_async_group_member_failed(
                        job.group_id,
                        Some(job.policy_job_id),
                        None,
                        message.clone(),
                    );
                    self.record_async_failed(report, message.clone());
                    last_error = Some(message);
                    failed_now = failed_now.saturating_add(1);
                }
            }
        }
        self.async_jobs = kept;
        self.async_stats.pending_jobs = self.async_jobs.len() as u32;
        self.async_stats.abandoned_jobs = self.abandoned_jobs.len() as u32;
        self.async_stats.abandoned_bytes_outstanding = self
            .abandoned_jobs
            .iter()
            .map(|job| job.byte_size)
            .sum();
        self.async_stats.history_entries = self.async_history.len();
        self.async_stats.history_evictions = self.async_history_evicted;
        let device_budget_used_bytes = self.budget.snapshot()?.used_bytes;
        if let Some(error) = &last_error {
            self.stats.last_error = Some(error.clone());
        }
        Ok(CudaAsyncExpertTransferDrainReport {
            schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
            pending_jobs: self.async_jobs.len() as u32,
            completed_now,
            failed_now,
            timed_out: false,
            failed_closed: self.async_failed_closed.is_some(),
            staging_bytes_outstanding: self.async_stats.staging_bytes_outstanding,
            device_budget_used_bytes,
            history_entries: self.async_history.len(),
            history_evictions: self.async_history_evicted,
            last_error,
            abandoned_pending_jobs: self.abandoned_jobs.len() as u32,
            abandoned_released_now: abandoned_drain.released,
            abandoned_failed_now: abandoned_drain.failed,
        })
    }

    pub fn wait_async_expert_transfers(
        &mut self,
        session: &mut ForgeCoreSession,
        timeout: Duration,
    ) -> Result<CudaAsyncExpertTransferDrainReport, CudaExternalExpertError> {
        let Some(deadline) = Instant::now().checked_add(timeout) else {
            return Err(CudaExternalExpertError::InvalidConfiguration(
                "async expert transfer wait timeout is too large".to_string(),
            ));
        };
        loop {
            let mut report = self.poll_async_expert_transfers(session)?;
            if report.pending_jobs == 0 && report.abandoned_pending_jobs == 0 {
                return Ok(report);
            }
            if Instant::now() >= deadline {
                report.timed_out = true;
                return Ok(report);
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    pub fn request_async_expert_transfer_cancellation(
        &mut self,
        policy_job_id: u64,
    ) -> Result<CudaAsyncExpertCancellationReport, CudaExternalExpertError> {
        self.async_stats.cancellation_requests =
            self.async_stats.cancellation_requests.saturating_add(1);
        let device_budget_used_bytes = self.budget.snapshot()?.used_bytes;
        if let Some(job) = self
            .async_jobs
            .iter_mut()
            .find(|job| job.policy_job_id == policy_job_id)
        {
            let identity = job.provider_job.job_id();
            let provider_outcome = job.provider_job.request_cancel()?;
            let mapped = CudaCancellationOutcome::from(provider_outcome);
            job.last_cancellation_outcome = Some(mapped);
            match provider_outcome {
                GpuCancellationOutcome::CancellationRequestedNotInterruptible => {
                    job.cancellation_requested = true;
                    self.async_stats.cancellation_unsupported =
                        self.async_stats.cancellation_unsupported.saturating_add(1);
                    self.async_stats.cancellation_requested_not_interruptible = self
                        .async_stats
                        .cancellation_requested_not_interruptible
                        .saturating_add(1);
                }
                GpuCancellationOutcome::CompletedBeforeCancellation => {
                    self.async_stats.completed_before_cancellation = self
                        .async_stats
                        .completed_before_cancellation
                        .saturating_add(1);
                }
                _ => {}
            }
            let state = match job.provider_job.snapshot().state {
                GpuExpertTransferState::Pending => CudaAsyncExpertTransferState::Pending,
                GpuExpertTransferState::Completed => CudaAsyncExpertTransferState::Completed,
                GpuExpertTransferState::FailedRetained => {
                    CudaAsyncExpertTransferState::FailedRetained
                }
            };
            return Ok(CudaAsyncExpertCancellationReport {
                schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
                policy_job_id,
                provider_runtime_epoch: identity.runtime_epoch,
                provider_job_id: identity.job_id,
                provider_job_generation: identity.job_generation,
                state,
                in_flight_cancellation_supported: false,
                state_unchanged: true,
                staging_bytes_outstanding: self.async_stats.staging_bytes_outstanding,
                device_budget_used_bytes,
                cancellation_contract_version: GPU_CANCELLATION_CONTRACT_VERSION,
                cancellation_outcome: Some(mapped),
                provider_submission_committed: true,
            });
        }
        if let Some(report) = self
            .async_history
            .iter()
            .find(|report| report.policy_job_id == policy_job_id)
            .cloned()
        {
            let outcome = match report.state {
                CudaAsyncExpertTransferState::Completed => {
                    CudaCancellationOutcome::CompletedBeforeCancellation
                }
                CudaAsyncExpertTransferState::FailedRetained => {
                    CudaCancellationOutcome::FailedRetained
                }
                CudaAsyncExpertTransferState::Pending => {
                    CudaCancellationOutcome::CancellationRequestedNotInterruptible
                }
            };
            Ok(CudaAsyncExpertCancellationReport {
                schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
                policy_job_id,
                provider_runtime_epoch: report.provider_runtime_epoch,
                provider_job_id: report.provider_job_id,
                provider_job_generation: report.provider_job_generation,
                state: report.state,
                in_flight_cancellation_supported: false,
                state_unchanged: true,
                staging_bytes_outstanding: self.async_stats.staging_bytes_outstanding,
                device_budget_used_bytes,
                cancellation_contract_version: GPU_CANCELLATION_CONTRACT_VERSION,
                cancellation_outcome: Some(outcome),
                provider_submission_committed: true,
            })
        } else {
            Err(CudaExternalExpertError::NotFound(format!(
                "async expert transfer job {policy_job_id}"
            )))
        }
    }

    /// Explicitly abandon caller waiting/ownership for one standalone pending
    /// async expert upload. Provider reservations/stream/fence/native memory
    /// and RAMforge staging/device-budget ownership remain retained until an
    /// owner-thread drain observes the provider terminal record; failure stays
    /// fail-closed. Grouped publication jobs must be polled/waited so their
    /// all-or-nothing group contract is preserved.
    pub fn abandon_async_expert_transfer(
        &mut self,
        policy_job_id: u64,
    ) -> Result<CudaAsyncExpertAbandonmentReport, CudaExternalExpertError> {
        if let Some(reason) = &self.async_failed_closed {
            return Err(CudaExternalExpertError::InvalidState(format!(
                "async expert transfer manager is failed closed: {reason}"
            )));
        }
        let Some(index) = self
            .async_jobs
            .iter()
            .position(|job| job.policy_job_id == policy_job_id)
        else {
            return Err(CudaExternalExpertError::NotFound(format!(
                "async expert transfer job {policy_job_id}"
            )));
        };
        if self.async_jobs[index].group_id.is_some() {
            return Err(CudaExternalExpertError::InvalidState(format!(
                "async expert transfer job {policy_job_id} belongs to a publication group and cannot be abandoned independently; poll/wait for provider completion and publish or discard the group"
            )));
        }
        let observed = self.async_jobs[index].provider_job.query()?;
        let identity = self.async_jobs[index].provider_job.job_id();
        if observed != GpuExpertTransferState::Pending {
            let device_budget_used_bytes = self.budget.snapshot()?.used_bytes;
            let outcome = match observed {
                GpuExpertTransferState::Completed => {
                    CudaCancellationOutcome::CompletedBeforeCancellation
                }
                GpuExpertTransferState::FailedRetained => CudaCancellationOutcome::FailedRetained,
                GpuExpertTransferState::Pending => unreachable!(),
            };
            let job = &mut self.async_jobs[index];
            job.last_cancellation_outcome = Some(outcome);
            return Ok(CudaAsyncExpertAbandonmentReport {
                schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
                policy_job_id,
                provider_runtime_epoch: identity.runtime_epoch,
                provider_job_id: identity.job_id,
                provider_job_generation: identity.job_generation,
                cancellation_contract_version: GPU_CANCELLATION_CONTRACT_VERSION,
                cancellation_outcome: outcome,
                abandoned_pending_jobs: self.abandoned_jobs.len() as u32,
                abandoned_bytes_outstanding: self
                    .abandoned_jobs
                    .iter()
                    .map(|job| job.byte_size)
                    .sum(),
                staging_bytes_outstanding: self.async_stats.staging_bytes_outstanding,
                device_budget_used_bytes,
                terminal_released: false,
                failed_retained: observed == GpuExpertTransferState::FailedRetained,
                process_restart_required: observed == GpuExpertTransferState::FailedRetained,
            });
        }
        let job = self.async_jobs.remove(index);
        let PendingAsyncExpertUpload {
            policy_job_id,
            provider_job,
            source,
            owner,
            reservation_id,
            resource_id,
            resource_generation,
            tensor_name,
            layer,
            expert,
            byte_size,
            n_expert: _,
            dtype: _,
            shape: _,
            group_id,
            cancellation_requested,
            last_cancellation_outcome,
        } = job;
        let provider_snapshot_before = provider_job.snapshot().clone();
        let mut base_report = async_report_from_provider(
            AsyncReportFields {
                policy_job_id,
                resource_id,
                resource_generation,
                tensor_name: &tensor_name,
                layer,
                expert,
                staging_released: source.is_none(),
                device_budget_committed: true,
            },
            &provider_snapshot_before,
        );
        base_report.cancellation_requested = cancellation_requested;
        base_report.last_cancellation_outcome = last_cancellation_outcome;
        let outcome = match provider_job.abandon() {
            Ok(outcome) => CudaCancellationOutcome::from(outcome),
            Err(error) => {
                let message = format!(
                    "abandon async expert transfer job {policy_job_id} failed: {error}"
                );
                if let Some(source) = source {
                    std::mem::forget(source);
                }
                if let Some(owner) = owner {
                    std::mem::forget(owner);
                }
                self.async_failed_closed = Some(message.clone());
                self.async_stats.last_error = Some(message.clone());
                self.stats.last_error = Some(message.clone());
                return Err(CudaExternalExpertError::CleanupIncomplete(message));
            }
        };
        let device_budget_used_bytes = self.budget.snapshot()?.used_bytes;
        let finalize_report = |pending: &[AbandonedAsyncExpertUpload],
                               stats: &CudaAsyncExpertTransferStats,
                               outcome: CudaCancellationOutcome,
                               terminal_released: bool,
                               failed_retained: bool,
                               device_budget_used_bytes: u64| {
            CudaAsyncExpertAbandonmentReport {
                schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
                policy_job_id,
                provider_runtime_epoch: identity.runtime_epoch,
                provider_job_id: identity.job_id,
                provider_job_generation: identity.job_generation,
                cancellation_contract_version: GPU_CANCELLATION_CONTRACT_VERSION,
                cancellation_outcome: outcome,
                abandoned_pending_jobs: pending.len() as u32,
                abandoned_bytes_outstanding: pending.iter().map(|job| job.byte_size).sum(),
                staging_bytes_outstanding: stats.staging_bytes_outstanding,
                device_budget_used_bytes,
                terminal_released,
                failed_retained,
                process_restart_required: failed_retained
                    || forge_core::process_safety_observation().restart_required,
            }
        };
        match outcome {
            CudaCancellationOutcome::AbandonedPendingCompletion => {
                let mut report = base_report.clone();
                report.abandoned = true;
                report.last_cancellation_outcome = Some(outcome);
                self.abandoned_jobs.push(AbandonedAsyncExpertUpload {
                    policy_job_id,
                    provider_identity: identity,
                    source,
                    owner,
                    reservation_id,
                    byte_size,
                    group_id,
                    snapshot: report,
                });
                self.async_stats.abandoned_jobs = self.abandoned_jobs.len() as u32;
                self.async_stats.abandoned_bytes_outstanding = self
                    .abandoned_jobs
                    .iter()
                    .map(|job| job.byte_size)
                    .sum();
                Ok(finalize_report(
                    &self.abandoned_jobs,
                    &self.async_stats,
                    outcome,
                    false,
                    false,
                    device_budget_used_bytes,
                ))
            }
            CudaCancellationOutcome::CompletedBeforeCancellation => {
                self.async_stats.completed_before_cancellation = self
                    .async_stats
                    .completed_before_cancellation
                    .saturating_add(1);
                let mut source = source;
                let mut owner = owner;
                let source_released = if let Some(source) = source.as_mut() {
                    source.release().is_ok()
                } else {
                    true
                };
                let owner_released = if let Some(owner) = owner.as_mut() {
                    owner.release().is_ok()
                } else {
                    true
                };
                let budget_released = self.budget.finalize_release(reservation_id).is_ok();
                if !(source_released && owner_released && budget_released) {
                    let message = format!(
                        "abandon completion cleanup failed for policy job {policy_job_id}: staging_released={source_released}, owner_released={owner_released}, budget_released={budget_released}"
                    );
                    self.async_failed_closed = Some(message.clone());
                    self.async_stats.last_error = Some(message.clone());
                    if let Some(source) = source {
                        std::mem::forget(source);
                    }
                    if let Some(owner) = owner {
                        std::mem::forget(owner);
                    }
                    return Err(CudaExternalExpertError::CleanupIncomplete(message));
                }
                self.async_stats.staging_bytes_outstanding = self
                    .async_stats
                    .staging_bytes_outstanding
                    .saturating_sub(byte_size);
                self.async_stats.abandoned_completed_and_released = self
                    .async_stats
                    .abandoned_completed_and_released
                    .saturating_add(1);
                let mut report = base_report.clone();
                report.state = CudaAsyncExpertTransferState::Completed;
                report.completed_bytes = byte_size;
                report.failed_bytes = 0;
                report.unknown_bytes = 0;
                report.inflight_bytes = 0;
                report.provider_source_retained = false;
                report.provider_destination_retained = false;
                report.provider_retentions_released = true;
                report.staging_released = true;
                report.abandoned = true;
                report.last_cancellation_outcome = Some(outcome);
                self.push_async_history(report);
                Ok(finalize_report(
                    &self.abandoned_jobs,
                    &self.async_stats,
                    outcome,
                    true,
                    false,
                    self.budget.snapshot()?.used_bytes,
                ))
            }
            CudaCancellationOutcome::FailedRetained => {
                if let Some(source) = source {
                    std::mem::forget(source);
                }
                if let Some(owner) = owner {
                    std::mem::forget(owner);
                }
                let message = format!(
                    "abandoned async expert transfer job {policy_job_id} failed and was retained fail-closed; process restart required"
                );
                let mut report = base_report.clone();
                report.state = CudaAsyncExpertTransferState::FailedRetained;
                report.completed_bytes = 0;
                report.failed_bytes = byte_size;
                report.unknown_bytes = 0;
                report.inflight_bytes = 0;
                report.provider_source_retained = true;
                report.provider_destination_retained = true;
                report.provider_retentions_released = false;
                report.staging_released = false;
                report.abandoned = true;
                report.failure = Some(message.clone());
                self.async_failed_closed = Some(message.clone());
                self.async_stats.abandoned_failed_retained = self
                    .async_stats
                    .abandoned_failed_retained
                    .saturating_add(1);
                self.record_async_failed(report, message);
                Ok(finalize_report(
                    &self.abandoned_jobs,
                    &self.async_stats,
                    outcome,
                    false,
                    true,
                    device_budget_used_bytes,
                ))
            }
            other => {
                if let Some(source) = source {
                    std::mem::forget(source);
                }
                if let Some(owner) = owner {
                    std::mem::forget(owner);
                }
                let message = format!(
                    "unexpected abandonment outcome for policy job {policy_job_id}: {}",
                    other.label()
                );
                self.async_failed_closed = Some(message.clone());
                self.async_stats.last_error = Some(message.clone());
                Err(CudaExternalExpertError::CleanupIncomplete(message))
            }
        }
    }

    pub fn async_expert_transfer_lifecycle_diagnostics(
        &self,
    ) -> CudaAsyncExpertLifecycleDiagnostics {
        let process_restart_required = forge_core::process_safety_observation().restart_required
            || self.async_failed_closed.is_some()
            || self.async_stats.retained_failed_jobs > 0
            || self.async_stats.abandoned_failed_retained > 0;
        let fully_released_terminal_jobs = self
            .async_history
            .iter()
            .filter(|report| {
                report.state == CudaAsyncExpertTransferState::Completed
                    && report.provider_retentions_released
                    && report.staging_released
            })
            .count() as u64;
        CudaAsyncExpertLifecycleDiagnostics {
            schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
            cancellation_contract_version: GPU_CANCELLATION_CONTRACT_VERSION,
            provider_contract_version: GPU_EXPERT_TRANSFER_CONTRACT_VERSION,
            owner_retirement_contract_version: GPU_OWNER_RETIREMENT_CONTRACT_VERSION,
            session_retirement_contract_version: GPU_SESSION_RETIREMENT_CONTRACT_VERSION,
            running_jobs: self.async_jobs.len() as u32,
            cancellation_requested_not_interruptible: self
                .async_stats
                .cancellation_requested_not_interruptible,
            completed_before_cancellation: self.async_stats.completed_before_cancellation,
            cancelled_before_submission: self.async_stats.cancelled_before_submission,
            abandoned_retained_jobs: self.abandoned_jobs.len() as u32,
            abandoned_bytes_outstanding: self
                .abandoned_jobs
                .iter()
                .map(|job| job.byte_size)
                .sum(),
            failed_retained_jobs: self.async_stats.retained_failed_jobs,
            process_restart_required,
            session_shutdown_blocked: !self.async_jobs.is_empty()
                || !self.abandoned_jobs.is_empty()
                || self.async_failed_closed.is_some()
                || process_restart_required,
            fully_released_terminal_jobs,
        }
    }

    pub fn async_transfer_snapshot(
        &self,
    ) -> Result<CudaAsyncExpertTransferSnapshot, CudaExternalExpertError> {
        let provider_accounting = self.runtime.transfer_accounting()?;
        let pending = self
            .async_jobs
            .iter()
            .map(Self::pending_async_report)
            .collect();
        let abandoned = self
            .abandoned_jobs
            .iter()
            .map(|job| {
                let mut report = job.snapshot.clone();
                report.abandoned = true;
                report
            })
            .collect();
        Ok(CudaAsyncExpertTransferSnapshot {
            schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
            stats: self.async_expert_transfer_stats(),
            pending,
            history: self.async_history.iter().cloned().collect(),
            failed_closed_reason: self.async_failed_closed.clone(),
            provider_accounting: provider_accounting.into(),
            device_budget: self.budget.snapshot()?,
            abandoned,
            lifecycle: Some(self.async_expert_transfer_lifecycle_diagnostics()),
        })
    }

    pub fn bind_expert_group(
        &mut self,
        session: &mut ForgeCoreSession,
        tensor_name: &str,
        experts: &[u32],
        expected_binding_generation: Option<u64>,
    ) -> Result<CudaExternalExpertBindReport, CudaExternalExpertError> {
        self.bind_expert_group_internal(
            session,
            tensor_name,
            experts,
            expected_binding_generation,
            None,
        )
    }

    fn bind_expert_group_internal(
        &mut self,
        session: &mut ForgeCoreSession,
        tensor_name: &str,
        experts: &[u32],
        expected_binding_generation: Option<u64>,
        allow_unpublished_group: Option<u64>,
    ) -> Result<CudaExternalExpertBindReport, CudaExternalExpertError> {
        if let Some(reason) = &self.async_failed_closed {
            return Err(CudaExternalExpertError::InvalidState(format!(
                "async expert transfer manager is failed closed; refusing new expert publication/binding: {reason}"
            )));
        }
        if !self.opened {
            return Err(CudaExternalExpertError::InvalidState(
                "CUDA external expert manager is not open on a session".to_string(),
            ));
        }
        if experts.is_empty() {
            return Err(CudaExternalExpertError::InvalidConfiguration(
                "bind_expert_group requires at least one expert".to_string(),
            ));
        }
        let requested: Vec<u32> = experts.to_vec();
        let unique: BTreeSet<u32> = requested.iter().copied().collect();
        let mut refs = Vec::with_capacity(unique.len());
        let mut bound_experts = Vec::with_capacity(unique.len());
        for expert in unique {
            let Some(resource) = self.resources.values().find(|resource| {
                resource.tensor_name == tensor_name
                    && resource.expert == expert
                    && resource.state == CudaExternalExpertResourceState::Registered
            }) else {
                return Err(CudaExternalExpertError::NotFound(format!(
                    "no registered external resource for tensor '{tensor_name}' expert {expert}"
                )));
            };
            if let Some(group_id) = resource.async_group_id {
                if !resource.publication_barrier_passed && allow_unpublished_group != Some(group_id)
                {
                    return Err(CudaExternalExpertError::InvalidState(format!(
                        "external expert resource {} for tensor '{tensor_name}' expert {expert} belongs to unpublished async group {group_id}; use publish_async_expert_group or discard_async_expert_group",
                        resource.resource_id
                    )));
                }
            }
            refs.push(NativeStreamingResourceRef::new(
                resource.resource_id,
                resource.resource_generation,
            ));
            bound_experts.push(expert);
        }
        let expected = expected_binding_generation.unwrap_or(self.binding_generation);
        let previous = self.tensor_bindings.get(tensor_name).cloned();
        let outcome = match session.gpu_expert_bind_group(tensor_name, &refs, expected) {
            Ok(outcome) => outcome,
            Err(error) => {
                let mapped = external_expert_provider_error(session, "gpu_expert_bind_group", error);
                self.stats.last_error = Some(mapped.to_string());
                return Err(mapped);
            }
        };
        self.binding_generation = outcome.binding_generation;
        for resource in self.resources.values_mut() {
            if resource.tensor_name == tensor_name {
                resource.bound = bound_experts.contains(&resource.expert);
                resource.binding_generation = outcome.binding_generation;
            }
        }
        let replaced_previous_group = previous.is_some();
        self.tensor_bindings.insert(
            tensor_name.to_string(),
            TensorBinding {
                bound_experts: bound_experts.clone(),
                refs,
                binding_generation: outcome.binding_generation,
            },
        );
        self.stats.bind_operations = self.stats.bind_operations.saturating_add(1);
        if replaced_previous_group {
            self.stats.replace_operations = self.stats.replace_operations.saturating_add(1);
        }
        self.stats.resources_live = self.resources.len() as u32;
        self.stats.resources_bound = self.resources.values().filter(|r| r.bound).count() as u32;
        self.stats.bound_tensors = self.tensor_bindings.len() as u32;
        self.stats.last_error = None;
        Ok(CudaExternalExpertBindReport {
            schema_version: CUDA_EXTERNAL_EXPERT_SCHEMA_VERSION,
            tensor_name: tensor_name.to_string(),
            requested_experts: requested,
            bound_experts,
            binding_generation: outcome.binding_generation,
            bound_count: outcome.bound_count,
            replaced_count: outcome.replaced_count,
            removed_count: outcome.removed_count,
            copied_bytes: outcome.copied_bytes,
            replaced_previous_group,
        })
    }

    pub fn unbind_expert_group(
        &mut self,
        session: &mut ForgeCoreSession,
        tensor_name: &str,
        expected_binding_generation: Option<u64>,
    ) -> Result<CudaExternalExpertUnbindReport, CudaExternalExpertError> {
        let Some(binding) = self.tensor_bindings.get(tensor_name).cloned() else {
            return Err(CudaExternalExpertError::InvalidState(format!(
                "tensor '{tensor_name}' has no managed bound external expert group"
            )));
        };
        let expected = expected_binding_generation.unwrap_or(self.binding_generation);
        let outcome = match session.gpu_expert_unbind_group(tensor_name, &binding.refs, expected) {
            Ok(outcome) => outcome,
            Err(error) => {
                let mapped =
                    external_expert_provider_error(session, "gpu_expert_unbind_group", error);
                self.stats.last_error = Some(mapped.to_string());
                return Err(mapped);
            }
        };
        self.binding_generation = outcome.binding_generation;
        self.tensor_bindings.remove(tensor_name);
        for resource in self.resources.values_mut() {
            if resource.tensor_name == tensor_name && resource.bound {
                resource.bound = false;
                resource.binding_generation = outcome.binding_generation;
            }
        }
        self.stats.unbind_operations = self.stats.unbind_operations.saturating_add(1);
        self.stats.resources_live = self.resources.len() as u32;
        self.stats.resources_bound = self.resources.values().filter(|r| r.bound).count() as u32;
        self.stats.bound_tensors = self.tensor_bindings.len() as u32;
        self.stats.last_error = None;
        Ok(CudaExternalExpertUnbindReport {
            schema_version: CUDA_EXTERNAL_EXPERT_SCHEMA_VERSION,
            tensor_name: tensor_name.to_string(),
            unbound_experts: binding.bound_experts,
            binding_generation: outcome.binding_generation,
            removed_count: outcome.removed_count,
            released_bytes: outcome.released_bytes,
        })
    }

    pub fn write_resource_bytes(
        &mut self,
        session: &mut ForgeCoreSession,
        resource_id: u64,
        bytes: &[u8],
    ) -> Result<CudaExternalExpertRegistrationReport, CudaExternalExpertError> {
        if let Some(reason) = &self.async_failed_closed {
            return Err(CudaExternalExpertError::InvalidState(format!(
                "async expert transfer manager is failed closed; refusing in-place resource overwrite: {reason}"
            )));
        }
        // Explicit write is allowed only for a live registered resource, not
        // pending release; callers must be at a quiescent boundary and clear
        // or re-sync native outputs appropriately.
        let resource = self
            .resources
            .get(&resource_id)
            .ok_or_else(|| CudaExternalExpertError::NotFound(resource_id.to_string()))?;
        if resource.state != CudaExternalExpertResourceState::Registered {
            return Err(CudaExternalExpertError::InvalidState(format!(
                "resource {resource_id} is not in registered state"
            )));
        }
        if bytes.len() as u64 != resource.byte_size {
            return Err(CudaExternalExpertError::InvalidConfiguration(format!(
                "write bytes {} do not match resource {resource_id} size {}",
                bytes.len(),
                resource.byte_size
            )));
        }
        let owner = resource.owner.as_ref().ok_or_else(|| {
            CudaExternalExpertError::InvalidState(format!(
                "resource {resource_id} has no live owner buffer"
            ))
        })?;
        // In-place external-buffer overwrite is an explicit quiescent-boundary
        // operation. Persistent tensor bindings may remain installed between
        // decodes, but reject if the owner buffer or live native streaming
        // observations/session state report active readers, writers, leases or
        // in-flight operations (for example an unsynchronized decode).
        if !owner_has_no_active_operations(owner) {
            return Err(CudaExternalExpertError::InvalidState(format!(
                "resource {resource_id} has active owner-buffer operations; wait for a quiescent boundary before overwriting external expert bytes"
            )));
        }
        let observations = session.gpu_expert_resources()?;
        let Some(observation) = observations.into_iter().find(|observation| {
            observation.resource_id == resource_id
                && observation.resource_generation == resource.resource_generation
        }) else {
            return Err(CudaExternalExpertError::InvalidState(format!(
                "resource {resource_id} has no live native streaming observation; refusing overwrite"
            )));
        };
        if observation.release_requested
            || observation.active_readers != 0
            || observation.active_writers != 0
            || observation.inflight_operations != 0
        {
            return Err(CudaExternalExpertError::InvalidState(format!(
                "resource {resource_id} has a live native lease/operation (release_requested={}, active_readers={}, active_writers={}, inflight_operations={}); wait for a quiescent boundary before overwriting external expert bytes",
                observation.release_requested,
                observation.active_readers,
                observation.active_writers,
                observation.inflight_operations
            )));
        }
        let native_state = session.gpu_expert_state()?;
        if native_state.inflight_operations != 0
            || native_state.active_readers != 0
            || native_state.active_writers != 0
        {
            return Err(CudaExternalExpertError::InvalidState(format!(
                "native GPU expert streaming session is not quiescent (active_readers={}, active_writers={}, inflight_operations={}); refusing overwrite",
                native_state.active_readers,
                native_state.active_writers,
                native_state.inflight_operations
            )));
        }
        upload_owner_bytes(self.runtime.as_ref(), self.device, owner, bytes)?;
        let resource = self
            .resources
            .get(&resource_id)
            .expect("resource prevalidated above");
        self.stats.overwrite_operations = self.stats.overwrite_operations.saturating_add(1);
        self.stats.overwrite_bytes_total = self
            .stats
            .overwrite_bytes_total
            .saturating_add(bytes.len() as u64);
        self.stats.last_error = None;
        Ok(CudaExternalExpertRegistrationReport {
            schema_version: CUDA_EXTERNAL_EXPERT_SCHEMA_VERSION,
            resource_id,
            resource_generation: resource.resource_generation,
            tensor_name: resource.tensor_name.clone(),
            layer: resource.layer,
            expert: resource.expert,
            n_expert: resource.n_expert,
            dtype: resource.dtype.name().to_string(),
            shape: resource.shape,
            byte_size: resource.byte_size,
            placement: "external_device".to_string(),
            direct_pointer_binding_verified: true,
            copied_bytes: 0,
            budget_used_bytes: self.budget.snapshot()?.used_bytes,
        })
    }

    pub fn release_expert_resource(
        &mut self,
        session: &mut ForgeCoreSession,
        resource_id: u64,
    ) -> Result<CudaExternalExpertReleaseReport, CudaExternalExpertError> {
        self.release_expert_resource_internal(session, resource_id, None)
    }

    fn release_expert_resource_internal(
        &mut self,
        session: &mut ForgeCoreSession,
        resource_id: u64,
        allow_unpublished_group: Option<u64>,
    ) -> Result<CudaExternalExpertReleaseReport, CudaExternalExpertError> {
        let Some(resource) = self.resources.get(&resource_id) else {
            return Err(CudaExternalExpertError::NotFound(resource_id.to_string()));
        };
        if let Some(group_id) = resource.async_group_id {
            if !resource.publication_barrier_passed && allow_unpublished_group != Some(group_id) {
                return Err(CudaExternalExpertError::InvalidState(format!(
                    "resource {resource_id} belongs to unpublished async group {group_id}; use discard_async_expert_group or publish the group first"
                )));
            }
        }
        if resource.state == CudaExternalExpertResourceState::PendingRelease {
            return Err(CudaExternalExpertError::InvalidState(format!(
                "resource {resource_id} release is already pending"
            )));
        }
        if resource.bound {
            return Err(CudaExternalExpertError::InvalidState(format!(
                "resource {resource_id} for tensor '{}' expert {} is still bound; unbind its group first",
                resource.tensor_name, resource.expert
            )));
        }
        let resource_generation = resource.resource_generation;
        let tensor_name = resource.tensor_name.clone();
        let expert = resource.expert;
        let reservation_id = resource.reservation_id;
        let (outcome, completion) =
            session.gpu_expert_release_buffer_with_completion(resource_id, resource_generation)?;
        self.stats.release_requests = self.stats.release_requests.saturating_add(1);
        self.binding_generation = outcome.binding_generation;
        let observation = completion.query();
        let failed = match &observation.state {
            NativeStreamingReleaseState::Failed(message) => Some(message.clone()),
            _ => None,
        };
        let owner_ok = self
            .resources
            .get(&resource_id)
            .and_then(|resource| resource.owner.as_ref())
            .is_some_and(owner_quiescent);
        let must_wait = outcome.deferred || !observation.destroyed || failed.is_some() || !owner_ok;
        if must_wait {
            self.budget.mark_pending_release(reservation_id)?;
            let Some(resource) = self.resources.get_mut(&resource_id) else {
                return Err(CudaExternalExpertError::NotFound(resource_id.to_string()));
            };
            resource.state = CudaExternalExpertResourceState::PendingRelease;
            resource.completion = Some(completion);
            resource.binding_generation = outcome.binding_generation;
            self.stats.releases_deferred = self.stats.releases_deferred.saturating_add(1);
            self.stats.pending_releases = self
                .resources
                .values()
                .filter(|resource| {
                    resource.state == CudaExternalExpertResourceState::PendingRelease
                })
                .count() as u32;
            self.stats.resources_live = self.resources.len() as u32;
            let budget_used_bytes = self.budget.snapshot()?.used_bytes;
            if let Some(message) = failed {
                self.stats.last_error = Some(message.clone());
                return Err(CudaExternalExpertError::CleanupIncomplete(format!(
                    "release completion for resource {resource_id} failed: {message}"
                )));
            }
            return Ok(CudaExternalExpertReleaseReport {
                schema_version: CUDA_EXTERNAL_EXPERT_SCHEMA_VERSION,
                resource_id,
                resource_generation,
                tensor_name,
                expert,
                was_bound: outcome.was_bound,
                deferred: true,
                state: "release_requested".to_string(),
                pending_releases: self.stats.pending_releases,
                budget_used_bytes,
            });
        }
        // Keep the resource and budget entry in pending-release state until
        // owner release and budget finalization both succeed; a failure leaves
        // coherent metadata that a later drain can retry rather than dropping
        // the only record while the reservation remains charged.
        self.budget.mark_pending_release(reservation_id)?;
        {
            let resource = self
                .resources
                .get_mut(&resource_id)
                .ok_or_else(|| CudaExternalExpertError::NotFound(resource_id.to_string()))?;
            resource.state = CudaExternalExpertResourceState::PendingRelease;
            resource.completion = Some(completion);
            resource.binding_generation = outcome.binding_generation;
        }
        self.finalize_pending_release(resource_id)?;
        let budget_used_bytes = self.budget.snapshot()?.used_bytes;
        Ok(CudaExternalExpertReleaseReport {
            schema_version: CUDA_EXTERNAL_EXPERT_SCHEMA_VERSION,
            resource_id,
            resource_generation,
            tensor_name,
            expert,
            was_bound: outcome.was_bound,
            deferred: false,
            state: "destroyed".to_string(),
            pending_releases: self.stats.pending_releases,
            budget_used_bytes,
        })
    }

    fn finalize_pending_release(
        &mut self,
        resource_id: u64,
    ) -> Result<(), CudaExternalExpertError> {
        let (reservation_id, byte_size) = {
            let resource = self
                .resources
                .get_mut(&resource_id)
                .ok_or_else(|| CudaExternalExpertError::NotFound(resource_id.to_string()))?;
            if resource.state != CudaExternalExpertResourceState::PendingRelease {
                return Err(CudaExternalExpertError::InvalidState(format!(
                    "resource {resource_id} is not pending release"
                )));
            }
            if let Some(mut owner) = resource.owner.take() {
                if let Err(error) = owner.release() {
                    resource.owner = Some(owner);
                    self.stats.last_error = Some(error.to_string());
                    return Err(error.into());
                }
            }
            (resource.reservation_id, resource.byte_size)
        };
        if let Err(error) = self.budget.finalize_release(reservation_id) {
            self.stats.last_error = Some(error.to_string());
            return Err(error.into());
        }
        let mut resource = self
            .resources
            .remove(&resource_id)
            .ok_or_else(|| CudaExternalExpertError::NotFound(resource_id.to_string()))?;
        resource.completion = None;
        self.stats.releases_finalized = self.stats.releases_finalized.saturating_add(1);
        self.stats.bytes_released_total = self.stats.bytes_released_total.saturating_add(byte_size);
        let pending = self
            .resources
            .values()
            .filter(|resource| resource.state == CudaExternalExpertResourceState::PendingRelease)
            .count() as u32;
        self.stats.pending_releases = pending;
        self.stats.resources_live = self.resources.len() as u32;
        self.stats.resources_bound = self.resources.values().filter(|r| r.bound).count() as u32;
        self.stats.bound_tensors = self.tensor_bindings.len() as u32;
        self.stats.last_error = None;
        Ok(())
    }

    pub fn drain_pending_releases(
        &mut self,
    ) -> Result<CudaExternalExpertDrainReport, CudaExternalExpertError> {
        let pending_ids: Vec<u64> = self
            .resources
            .values()
            .filter(|resource| resource.state == CudaExternalExpertResourceState::PendingRelease)
            .map(|resource| resource.resource_id)
            .collect();
        let mut finalized = 0u32;
        for resource_id in pending_ids {
            let ready = {
                let Some(resource) = self.resources.get(&resource_id) else {
                    continue;
                };
                let Some(completion) = resource.completion.as_ref() else {
                    continue;
                };
                let observation = completion.query();
                if let NativeStreamingReleaseState::Failed(message) = &observation.state {
                    self.stats.last_error = Some(message.clone());
                    return Err(CudaExternalExpertError::CleanupIncomplete(format!(
                        "pending release for resource {resource_id} failed: {message}"
                    )));
                }
                let owner_ok = resource.owner.is_none()
                    || resource.owner.as_ref().is_some_and(owner_quiescent);
                observation.destroyed && owner_ok
            };
            if !ready {
                continue;
            }
            self.finalize_pending_release(resource_id)?;
            finalized = finalized.saturating_add(1);
        }
        let pending = self
            .resources
            .values()
            .filter(|resource| resource.state == CudaExternalExpertResourceState::PendingRelease)
            .count() as u32;
        self.stats.pending_releases = pending;
        self.stats.resources_live = self.resources.len() as u32;
        self.stats.resources_bound = self.resources.values().filter(|r| r.bound).count() as u32;
        self.stats.bound_tensors = self.tensor_bindings.len() as u32;
        let budget_used_bytes = self.budget.snapshot()?.used_bytes;
        Ok(CudaExternalExpertDrainReport {
            schema_version: CUDA_EXTERNAL_EXPERT_SCHEMA_VERSION,
            finalized,
            pending,
            timed_out: false,
            budget_used_bytes,
        })
    }

    pub fn wait_pending_releases(
        &mut self,
        timeout: Duration,
    ) -> Result<CudaExternalExpertDrainReport, CudaExternalExpertError> {
        let Some(deadline) = Instant::now().checked_add(timeout) else {
            return Err(CudaExternalExpertError::InvalidConfiguration(
                "external expert release wait timeout is too large".to_string(),
            ));
        };
        loop {
            let mut report = self.drain_pending_releases()?;
            if report.pending == 0 {
                return Ok(report);
            }
            if Instant::now() >= deadline {
                report.timed_out = true;
                return Ok(report);
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    pub fn cleanup(
        &mut self,
        session: &mut ForgeCoreSession,
    ) -> Result<CudaExternalExpertCleanupReport, CudaExternalExpertError> {
        let abandoned_drain = self.drain_abandoned_async_jobs();
        let mut errors = Vec::new();
        if let Some(error) = abandoned_drain.error {
            errors.push(error);
        }
        if !self.abandoned_jobs.is_empty() {
            errors.push(format!(
                "{} abandoned asynchronous expert transfer job(s) remain pending provider terminal proof; owner-thread drain/poll before cleanup",
                self.abandoned_jobs.len()
            ));
        }
        if !self.async_jobs.is_empty() {
            errors.push(format!(
                "{} asynchronous expert transfer job(s) are still pending; poll/wait for completion before cleanup",
                self.async_jobs.len()
            ));
        }
        if let Some(reason) = &self.async_failed_closed {
            errors.push(format!(
                "asynchronous expert transfer state is failed closed and retained: {reason}"
            ));
        }
        let mut active_group_resource_ids = BTreeSet::new();
        for group in self.async_groups.values() {
            errors.push(format!(
                "async expert transfer group {} is {}; publish or discard it before cleanup",
                group.group_id,
                group.state.label()
            ));
            for member in group.members.values() {
                if let Some(resource_id) = member.resource_id {
                    active_group_resource_ids.insert(resource_id);
                }
            }
        }
        let tensor_names: Vec<String> = self.tensor_bindings.keys().cloned().collect();
        for tensor_name in tensor_names.into_iter().rev() {
            if let Err(error) = self.unbind_expert_group(session, &tensor_name, None) {
                errors.push(format!("unbind tensor {tensor_name}: {error}"));
            }
        }
        let unbound_ids: Vec<u64> = self
            .resources
            .values()
            .filter(|resource| {
                resource.state == CudaExternalExpertResourceState::Registered
                    && !resource.bound
                    && !active_group_resource_ids.contains(&resource.resource_id)
            })
            .map(|resource| resource.resource_id)
            .collect();
        for resource_id in unbound_ids {
            if let Err(error) = self.release_expert_resource(session, resource_id) {
                errors.push(format!("release resource {resource_id}: {error}"));
            }
        }
        if let Ok(drain) = self.wait_pending_releases(Duration::from_secs(5)) {
            if drain.pending > 0 {
                errors.push(format!(
                    "{} external expert release(s) remained pending after cleanup wait",
                    drain.pending
                ));
            }
        } else if let Err(error) = self.drain_pending_releases() {
            errors.push(format!("drain pending releases: {error}"));
        }
        let bound_tensors_remaining = self.tensor_bindings.len() as u32;
        let pending_releases_remaining = self
            .resources
            .values()
            .filter(|resource| resource.state == CudaExternalExpertResourceState::PendingRelease)
            .count() as u32;
        let resources_remaining = self.resources.len() as u32;
        let budget_after = self.budget.snapshot()?;
        let complete = errors.is_empty()
            && self.abandoned_jobs.is_empty()
            && resources_remaining == 0
            && bound_tensors_remaining == 0
            && pending_releases_remaining == 0
            && budget_after.used_bytes == 0;
        self.stats.resources_live = resources_remaining;
        self.stats.resources_bound = self.resources.values().filter(|r| r.bound).count() as u32;
        self.stats.bound_tensors = bound_tensors_remaining;
        self.stats.pending_releases = pending_releases_remaining;
        if !complete {
            self.stats.last_error = Some(errors.join("; "));
        } else {
            self.stats.last_error = None;
        }
        Ok(CudaExternalExpertCleanupReport {
            schema_version: CUDA_EXTERNAL_EXPERT_SCHEMA_VERSION,
            complete,
            resources_remaining,
            bound_tensors_remaining,
            pending_releases_remaining,
            errors,
            budget_after,
        })
    }

    pub fn snapshot(
        &self,
        session: Option<&ForgeCoreSession>,
    ) -> Result<CudaExternalExpertSnapshot, CudaExternalExpertError> {
        let native_observations = match session {
            Some(session) => Some(session.gpu_expert_resources()?),
            None => None,
        };
        let observations_by_resource: BTreeMap<u64, &NativeStreamingObservation> =
            native_observations
                .as_ref()
                .map(|observations| {
                    observations
                        .iter()
                        .map(|observation| (observation.resource_id, observation))
                        .collect()
                })
                .unwrap_or_default();
        let resources = self
            .resources
            .values()
            .map(|resource| {
                let observation = observations_by_resource.get(&resource.resource_id);
                let owner_view_count = resource
                    .owner
                    .as_ref()
                    .and_then(|owner| owner.info().ok())
                    .map(|info| info.view_count)
                    .unwrap_or(0);
                CudaExternalExpertResourceSnapshot {
                    resource_id: resource.resource_id,
                    resource_generation: resource.resource_generation,
                    tensor_name: resource.tensor_name.clone(),
                    layer: resource.layer,
                    expert: resource.expert,
                    n_expert: resource.n_expert,
                    dtype: resource.dtype.name().to_string(),
                    shape: resource.shape,
                    byte_size: resource.byte_size,
                    state: resource.state.label().to_string(),
                    bound: resource.bound,
                    binding_generation: {
                        let native_generation = observation
                            .map(|value| value.binding_generation)
                            .unwrap_or(0);
                        resource.binding_generation.max(native_generation)
                    },
                    consume_count: observation.map(|value| value.consume_count).unwrap_or(0),
                    copied_bytes: observation.map(|value| value.copied_bytes).unwrap_or(0),
                    placement: observation.map(|value| {
                        match value.placement {
                            NativeStreamingPlacement::ExternalDevice => "external_device",
                            NativeStreamingPlacement::ExternalHost => "external_host",
                            NativeStreamingPlacement::ExternalHostPinned => "external_host_pinned",
                            NativeStreamingPlacement::ModelStorage => "model_storage",
                        }
                        .to_string()
                    }),
                    ownership: observation
                        .map(|value| format!("{:?}", value.ownership).to_ascii_lowercase()),
                    direct_pointer_binding_verified: observation
                        .is_some_and(|value| value.direct_pointer_binding_verified),
                    owner_view_count,
                }
            })
            .collect();
        let tensor_bindings = self
            .tensor_bindings
            .iter()
            .map(
                |(tensor_name, binding)| CudaExternalExpertTensorBindingSnapshot {
                    tensor_name: tensor_name.clone(),
                    bound_experts: binding.bound_experts.clone(),
                    binding_generation: binding.binding_generation,
                },
            )
            .collect();
        let native_state = match session {
            Some(session) => Some(session.gpu_expert_state()?.into()),
            None => None,
        };
        Ok(CudaExternalExpertSnapshot {
            schema_version: CUDA_EXTERNAL_EXPERT_SCHEMA_VERSION,
            stats: self.stats.clone(),
            resources,
            tensor_bindings,
            budget: self.budget.snapshot()?,
            native_state,
            provider_safety: session.map(ForgeCoreSession::provider_safety_observation),
        })
    }
}

impl Clone for TensorBinding {
    fn clone(&self) -> Self {
        Self {
            bound_experts: self.bound_experts.clone(),
            refs: self.refs.clone(),
            binding_generation: self.binding_generation,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_group_spec<'a>(experts: &'a [u32]) -> CudaAsyncExpertTransferGroupSpec<'a> {
        CudaAsyncExpertTransferGroupSpec {
            tensor_name: "blk.0.ffn_gate_exps.weight",
            layer: 0,
            n_expert: 4,
            dtype: DType::F32,
            shape: [2, 2],
            expected_experts: experts,
        }
    }

    #[test]
    fn async_group_spec_validation_accepts_bounded_f32_subset_and_rejects_invalid() {
        let (bytes, experts) =
            validate_async_expert_group_spec(valid_group_spec(&[3, 0])).expect("valid spec");
        assert_eq!(bytes, 16);
        assert_eq!(experts, vec![3, 0]);

        assert!(matches!(
            validate_async_expert_group_spec(CudaAsyncExpertTransferGroupSpec {
                dtype: DType::F16,
                ..valid_group_spec(&[0])
            }),
            Err(CudaExternalExpertError::Unsupported(_))
        ));
        assert!(matches!(
            validate_async_expert_group_spec(CudaAsyncExpertTransferGroupSpec {
                tensor_name: "blk.0.ffn_gate.weight",
                ..valid_group_spec(&[0])
            }),
            Err(CudaExternalExpertError::InvalidConfiguration(_))
        ));
        assert!(matches!(
            validate_async_expert_group_spec(CudaAsyncExpertTransferGroupSpec {
                layer: 1,
                ..valid_group_spec(&[0])
            }),
            Err(CudaExternalExpertError::InvalidConfiguration(_))
        ));
        assert!(matches!(
            validate_async_expert_group_spec(CudaAsyncExpertTransferGroupSpec {
                n_expert: 1,
                expected_experts: &[0],
                ..valid_group_spec(&[0])
            }),
            Err(CudaExternalExpertError::InvalidConfiguration(_))
        ));
        assert!(matches!(
            validate_async_expert_group_spec(CudaAsyncExpertTransferGroupSpec {
                shape: [0, 2],
                ..valid_group_spec(&[0])
            }),
            Err(CudaExternalExpertError::InvalidConfiguration(_))
        ));
        assert!(matches!(
            validate_async_expert_group_spec(CudaAsyncExpertTransferGroupSpec {
                shape: [usize::MAX, 2],
                ..valid_group_spec(&[0])
            }),
            Err(CudaExternalExpertError::InvalidConfiguration(_))
        ));
        assert!(matches!(
            validate_async_expert_group_spec(valid_group_spec(&[])),
            Err(CudaExternalExpertError::InvalidConfiguration(_))
        ));
        assert!(matches!(
            validate_async_expert_group_spec(valid_group_spec(&[0, 0])),
            Err(CudaExternalExpertError::Duplicate(_))
        ));
        assert!(matches!(
            validate_async_expert_group_spec(valid_group_spec(&[4])),
            Err(CudaExternalExpertError::InvalidConfiguration(_))
        ));
    }

    #[test]
    fn async_group_report_tracks_partial_progress_and_failure_without_publication() {
        let mut members = BTreeMap::new();
        for expert in [0u32, 1] {
            members.insert(
                expert,
                AsyncExpertGroupMember {
                    expert,
                    policy_job_id: None,
                    resource_id: None,
                    resource_generation: None,
                    state: CudaAsyncExpertTransferGroupMemberState::NotSubmitted,
                    failure: None,
                },
            );
        }
        let mut group = AsyncExpertGroup {
            group_id: 7,
            tensor_name: "blk.0.ffn_gate_exps.weight".to_string(),
            layer: 0,
            n_expert: 4,
            dtype: DType::F32,
            shape: [2, 2],
            byte_size: 16,
            expected_experts: vec![0, 1],
            members,
            state: CudaAsyncExpertTransferGroupState::Pending,
            binding_generation: None,
            failure: None,
        };
        let initial = CudaExternalExpertManager::build_async_group_report(&group);
        assert_eq!(initial.submitted_jobs, 0);
        assert_eq!(initial.members.len(), 2);
        assert!(initial
            .members
            .iter()
            .all(|m| m.state == CudaAsyncExpertTransferGroupMemberState::NotSubmitted));

        group.members.get_mut(&0).expect("member 0").policy_job_id = Some(1);
        group.members.get_mut(&0).expect("member 0").resource_id = Some(11);
        group.members.get_mut(&0).expect("member 0").state =
            CudaAsyncExpertTransferGroupMemberState::RegisteredUnpublished;
        CudaExternalExpertManager::refresh_async_group_state(&mut group);
        let partial = CudaExternalExpertManager::build_async_group_report(&group);
        assert_eq!(partial.state, CudaAsyncExpertTransferGroupState::Pending);
        assert_eq!(partial.submitted_jobs, 1);
        assert_eq!(partial.registered_unpublished_jobs, 1);
        assert_eq!(partial.pending_jobs, 0);

        group.members.get_mut(&1).expect("member 1").policy_job_id = Some(2);
        group.members.get_mut(&1).expect("member 1").resource_id = Some(12);
        group.members.get_mut(&1).expect("member 1").state =
            CudaAsyncExpertTransferGroupMemberState::RegisteredUnpublished;
        CudaExternalExpertManager::refresh_async_group_state(&mut group);
        let ready = CudaExternalExpertManager::build_async_group_report(&group);
        assert_eq!(
            ready.state,
            CudaAsyncExpertTransferGroupState::ReadyForPublication
        );
        assert_eq!(ready.registered_unpublished_jobs, 2);
        assert_eq!(ready.published_jobs, 0);

        group.members.get_mut(&1).expect("member 1").state =
            CudaAsyncExpertTransferGroupMemberState::FailedRetained;
        group.members.get_mut(&1).expect("member 1").failure =
            Some("injected registration failure".to_string());
        CudaExternalExpertManager::refresh_async_group_state(&mut group);
        let failed = CudaExternalExpertManager::build_async_group_report(&group);
        assert_eq!(
            failed.state,
            CudaAsyncExpertTransferGroupState::FailedRetained
        );
        assert_eq!(failed.registered_unpublished_jobs, 1);
        assert_eq!(failed.failed_jobs, 1);
        assert_eq!(failed.published_jobs, 0);
        assert!(failed.binding_generation.is_none());
    }
    #[test]
    fn cancellation_mirror_maps_every_provider_outcome_and_lifecycle_labels_are_truthful() {
        let cases = [
            (
                GpuCancellationOutcome::CancelledBeforeSubmission,
                CudaCancellationOutcome::CancelledBeforeSubmission,
                "cancelled_before_submission",
            ),
            (
                GpuCancellationOutcome::CancelledResourcesReleased,
                CudaCancellationOutcome::CancelledResourcesReleased,
                "cancelled_resources_released",
            ),
            (
                GpuCancellationOutcome::CancellationRequestedNotInterruptible,
                CudaCancellationOutcome::CancellationRequestedNotInterruptible,
                "cancellation_requested_not_interruptible",
            ),
            (
                GpuCancellationOutcome::CompletedBeforeCancellation,
                CudaCancellationOutcome::CompletedBeforeCancellation,
                "completed_before_cancellation",
            ),
            (
                GpuCancellationOutcome::AbandonedPendingCompletion,
                CudaCancellationOutcome::AbandonedPendingCompletion,
                "abandoned_pending_completion",
            ),
            (
                GpuCancellationOutcome::FailedRolledBack,
                CudaCancellationOutcome::FailedRolledBack,
                "failed_rolled_back",
            ),
            (
                GpuCancellationOutcome::FailedRetained,
                CudaCancellationOutcome::FailedRetained,
                "failed_retained",
            ),
        ];
        for (provider, mirror, label) in cases {
            assert_eq!(CudaCancellationOutcome::from(provider), mirror);
            assert_eq!(mirror.label(), label);
            assert_eq!(
                serde_json::to_value(mirror).expect("serialize mirror"),
                serde_json::Value::String(label.to_string())
            );
        }
        let stages = [
            (
                CudaAsyncExpertTransferLifecycleStage::PendingProvider,
                "pending_provider",
            ),
            (
                CudaAsyncExpertTransferLifecycleStage::AbandonedPendingCompletion,
                "abandoned_pending_completion",
            ),
            (
                CudaAsyncExpertTransferLifecycleStage::RegisteredUnpublished,
                "registered_unpublished",
            ),
            (
                CudaAsyncExpertTransferLifecycleStage::PublishedBound,
                "published_bound",
            ),
            (
                CudaAsyncExpertTransferLifecycleStage::FailedRetained,
                "failed_retained",
            ),
            (
                CudaAsyncExpertTransferLifecycleStage::ReleasedOrDiscarded,
                "released_or_discarded",
            ),
        ];
        for (stage, label) in stages {
            assert_eq!(stage.label(), label);
        }
        assert_eq!(
            serde_json::to_value(CudaAsyncExpertTransferCancellationDisposition::RestartRequired)
                .expect("serialize disposition"),
            serde_json::Value::String("restart_required".to_string())
        );
        assert_eq!(
            serde_json::to_value(CudaAsyncExpertTransferCancellationDisposition::UnsupportedPendingProviderWork)
                .expect("serialize disposition"),
            serde_json::Value::String("unsupported_pending_provider_work".to_string())
        );
    }

    #[test]
    fn lifecycle_and_snapshot_additive_fields_are_serialized_for_diagnostics() {
        let diagnostics = CudaAsyncExpertLifecycleDiagnostics {
            schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
            cancellation_contract_version: GPU_CANCELLATION_CONTRACT_VERSION,
            provider_contract_version: GPU_EXPERT_TRANSFER_CONTRACT_VERSION,
            owner_retirement_contract_version: GPU_OWNER_RETIREMENT_CONTRACT_VERSION,
            session_retirement_contract_version: GPU_SESSION_RETIREMENT_CONTRACT_VERSION,
            running_jobs: 1,
            cancellation_requested_not_interruptible: 2,
            completed_before_cancellation: 3,
            cancelled_before_submission: 4,
            abandoned_retained_jobs: 5,
            abandoned_bytes_outstanding: 6,
            failed_retained_jobs: 7,
            process_restart_required: false,
            session_shutdown_blocked: true,
            fully_released_terminal_jobs: 8,
        };
        let value = serde_json::to_value(&diagnostics).expect("serialize diagnostics");
        assert_eq!(value["owner_retirement_contract_version"], 1);
        assert_eq!(value["session_retirement_contract_version"], 1);
        assert_eq!(value["abandoned_retained_jobs"], 5);
        assert_eq!(value["session_shutdown_blocked"], true);
        assert_eq!(value["fully_released_terminal_jobs"], 8);
        let report = CudaAsyncExpertTransferLifecycleReport {
            schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
            policy_job_id: 9,
            stage: CudaAsyncExpertTransferLifecycleStage::ReleasedOrDiscarded,
            state: CudaAsyncExpertTransferState::Completed,
            publication_visible: false,
            group_id: None,
            resource_id: None,
            provider_runtime_epoch: Some(1),
            provider_job_id: Some(2),
            provider_job_generation: Some(3),
            in_flight_cancellation_supported: false,
            cancellation_supported: false,
            cancellation_disposition:
                CudaAsyncExpertTransferCancellationDisposition::NoActionAlreadyReleased,
            failure: None,
            provider_submitted: true,
            cancellation_requested: true,
            last_cancellation_outcome: Some(CudaCancellationOutcome::AbandonedPendingCompletion),
            abandoned: true,
            owner_thread_drain_pending: false,
            session_shutdown_blocked: false,
            process_restart_required: false,
            fully_released_terminal: true,
        };
        let value = serde_json::to_value(&report).expect("serialize lifecycle report");
        assert_eq!(value["stage"], "released_or_discarded");
        assert_eq!(value["last_cancellation_outcome"], "abandoned_pending_completion");
        assert_eq!(value["fully_released_terminal"], true);
        assert_eq!(value["owner_thread_drain_pending"], false);
        let decoded: CudaAsyncExpertTransferLifecycleReport =
            serde_json::from_value(value).expect("deserialize lifecycle report");
        assert_eq!(decoded, report);
    }

}
