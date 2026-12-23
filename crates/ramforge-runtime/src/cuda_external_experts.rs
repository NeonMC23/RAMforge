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
    DType, GpuBuffer, GpuDeviceId, GpuError, GpuExpertBufferDescriptor, GpuExpertTransferJob,
    GpuExpertTransferSnapshot, GpuExpertTransferState, GpuMemoryAccess, GpuRuntime, GpuStreamKind,
    GpuTransferAccounting, GpuTransferRequest, NativeStreamingObservation,
    NativeStreamingPlacement, NativeStreamingReleaseCompletion, NativeStreamingReleaseState,
    NativeStreamingResourceRef, NativeStreamingState, GPU_EXPERT_TRANSFER_CONTRACT_VERSION,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::device_budget::{DeviceBudgetError, DeviceBudgetSnapshot, DeviceMemoryBudget};
use crate::forgecore::{ForgeCoreAdapterError, ForgeCoreSession};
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
    }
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
}

fn expected_f32_slice_bytes(shape: [usize; 2]) -> Option<u64> {
    let elements = shape[0].checked_mul(shape[1])?;
    let elements = u64::try_from(elements).ok()?;
    elements.checked_mul(4)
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
        let provider_job =
            match self
                .runtime
                .submit_expert_transfer(&source, 0, &owner, 0, expected_bytes)
            {
                Ok(job) => job,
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
        });
        let budget_used_bytes = self.budget.snapshot()?.used_bytes;
        Ok(CudaAsyncExpertTransferSubmission {
            schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
            policy_job_id,
            report,
            pending_jobs: self.async_jobs.len() as u32,
            staging_bytes_outstanding: self.async_stats.staging_bytes_outstanding,
            device_budget_used_bytes: budget_used_bytes,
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
            },
        );
        self.stats.resources_registered_total =
            self.stats.resources_registered_total.saturating_add(1);
        self.stats.bytes_reserved_total = self
            .stats
            .bytes_reserved_total
            .saturating_add(job.byte_size);
        self.stats.resources_live = self.resources.len() as u32;
        self.stats.last_error = None;
        self.async_stats.completed_resource_registrations = self
            .async_stats
            .completed_resource_registrations
            .saturating_add(1);
        Ok(async_report_from_provider(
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
        ))
    }

    /// Poll pending async expert uploads once without blocking. Successful
    /// provider completion is only then registered as a native external expert
    /// resource; failures enter consumer fail-closed retention and are reported
    /// in the bounded history/snapshot.
    pub fn poll_async_expert_transfers(
        &mut self,
        session: &mut ForgeCoreSession,
    ) -> Result<CudaAsyncExpertTransferDrainReport, CudaExternalExpertError> {
        let jobs = std::mem::take(&mut self.async_jobs);
        let mut kept = Vec::new();
        let mut completed_now = 0u32;
        let mut failed_now = 0u32;
        let mut last_error = None;
        for mut job in jobs {
            match job.provider_job.query() {
                Ok(GpuExpertTransferState::Pending) => kept.push(job),
                Ok(GpuExpertTransferState::Completed) => {
                    match self.finish_completed_async_upload(session, &mut job) {
                        Ok(report) => {
                            self.async_stats.completed_jobs =
                                self.async_stats.completed_jobs.saturating_add(1);
                            self.async_stats.completed_bytes = self
                                .async_stats
                                .completed_bytes
                                .saturating_add(report.completed_bytes);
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
                            report.state = CudaAsyncExpertTransferState::FailedRetained;
                            if let Some(source) = job.source.take() {
                                std::mem::forget(source);
                            }
                            if let Some(owner) = job.owner.take() {
                                std::mem::forget(owner);
                            }
                            self.async_failed_closed = Some(message.clone());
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
                    let report = async_report_from_provider(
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
                    if let Some(source) = job.source.take() {
                        std::mem::forget(source);
                    }
                    if let Some(owner) = job.owner.take() {
                        std::mem::forget(owner);
                    }
                    std::mem::forget(job.provider_job);
                    self.async_failed_closed = Some(message.clone());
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
                    self.record_async_failed(report, message.clone());
                    last_error = Some(message);
                    failed_now = failed_now.saturating_add(1);
                }
            }
        }
        self.async_jobs = kept;
        self.async_stats.pending_jobs = self.async_jobs.len() as u32;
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
        })
    }

    pub fn wait_async_expert_transfers(
        &mut self,
        session: &mut ForgeCoreSession,
        timeout: Duration,
    ) -> Result<CudaAsyncExpertTransferDrainReport, CudaExternalExpertError> {
        let deadline = Instant::now() + timeout;
        loop {
            let mut report = self.poll_async_expert_transfers(session)?;
            if report.pending_jobs == 0 {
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
            match job.provider_job.cancel() {
                Err(GpuError::CancellationUnsupported(_)) => {
                    self.async_stats.cancellation_unsupported =
                        self.async_stats.cancellation_unsupported.saturating_add(1);
                    Ok(CudaAsyncExpertCancellationReport {
                        schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
                        policy_job_id,
                        provider_runtime_epoch: identity.runtime_epoch,
                        provider_job_id: identity.job_id,
                        provider_job_generation: identity.job_generation,
                        state: CudaAsyncExpertTransferState::Pending,
                        in_flight_cancellation_supported: false,
                        state_unchanged: true,
                        staging_bytes_outstanding: self.async_stats.staging_bytes_outstanding,
                        device_budget_used_bytes,
                    })
                }
                Err(error) => Err(error.into()),
                Ok(state) => Ok(CudaAsyncExpertCancellationReport {
                    schema_version: CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
                    policy_job_id,
                    provider_runtime_epoch: identity.runtime_epoch,
                    provider_job_id: identity.job_id,
                    provider_job_generation: identity.job_generation,
                    state: match state {
                        GpuExpertTransferState::Pending => CudaAsyncExpertTransferState::Pending,
                        GpuExpertTransferState::Completed => {
                            CudaAsyncExpertTransferState::Completed
                        }
                        GpuExpertTransferState::FailedRetained => {
                            CudaAsyncExpertTransferState::FailedRetained
                        }
                    },
                    in_flight_cancellation_supported: false,
                    state_unchanged: true,
                    staging_bytes_outstanding: self.async_stats.staging_bytes_outstanding,
                    device_budget_used_bytes,
                }),
            }
        } else if let Some(report) = self
            .async_history
            .iter()
            .find(|report| report.policy_job_id == policy_job_id)
            .cloned()
        {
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
            })
        } else {
            Err(CudaExternalExpertError::NotFound(format!(
                "async expert transfer job {policy_job_id}"
            )))
        }
    }

    pub fn async_transfer_snapshot(
        &self,
    ) -> Result<CudaAsyncExpertTransferSnapshot, CudaExternalExpertError> {
        let provider_accounting = self.runtime.transfer_accounting()?;
        let pending = self
            .async_jobs
            .iter()
            .map(|job| {
                async_report_from_provider(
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
                )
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
        })
    }

    pub fn bind_expert_group(
        &mut self,
        session: &mut ForgeCoreSession,
        tensor_name: &str,
        experts: &[u32],
        expected_binding_generation: Option<u64>,
    ) -> Result<CudaExternalExpertBindReport, CudaExternalExpertError> {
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
            refs.push(NativeStreamingResourceRef::new(
                resource.resource_id,
                resource.resource_generation,
            ));
            bound_experts.push(expert);
        }
        let expected = expected_binding_generation.unwrap_or(self.binding_generation);
        let previous = self.tensor_bindings.get(tensor_name).cloned();
        let outcome = session.gpu_expert_bind_group(tensor_name, &refs, expected)?;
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
        let outcome = session.gpu_expert_unbind_group(tensor_name, &binding.refs, expected)?;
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
        let Some(resource) = self.resources.get(&resource_id) else {
            return Err(CudaExternalExpertError::NotFound(resource_id.to_string()));
        };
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
        // Immediate destruction: mark pending transition through the ledger,
        // release the owner allocation, finalize accounting and drop metadata.
        self.budget.mark_pending_release(reservation_id)?;
        let mut resource = self
            .resources
            .remove(&resource_id)
            .ok_or_else(|| CudaExternalExpertError::NotFound(resource_id.to_string()))?;
        if let Some(mut owner) = resource.owner.take() {
            owner.release()?;
        }
        resource.completion = None;
        self.budget.finalize_release(reservation_id)?;
        self.stats.releases_finalized = self.stats.releases_finalized.saturating_add(1);
        self.stats.bytes_released_total = self
            .stats
            .bytes_released_total
            .saturating_add(resource.byte_size);
        self.stats.resources_live = self.resources.len() as u32;
        self.stats.pending_releases = self
            .resources
            .values()
            .filter(|resource| resource.state == CudaExternalExpertResourceState::PendingRelease)
            .count() as u32;
        let budget_used_bytes = self.budget.snapshot()?.used_bytes;
        self.stats.last_error = None;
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
                let owner_ok = resource.owner.as_ref().is_some_and(owner_quiescent);
                if observation.destroyed && owner_ok {
                    Some((
                        resource.reservation_id,
                        resource.byte_size,
                        resource.owner.is_some(),
                    ))
                } else {
                    None
                }
            };
            let Some((reservation_id, byte_size, _)) = ready else {
                continue;
            };
            let mut resource = self
                .resources
                .remove(&resource_id)
                .ok_or_else(|| CudaExternalExpertError::NotFound(resource_id.to_string()))?;
            resource.completion = None;
            if let Some(mut owner) = resource.owner.take() {
                owner.release()?;
            }
            self.budget.finalize_release(reservation_id)?;
            finalized = finalized.saturating_add(1);
            self.stats.releases_finalized = self.stats.releases_finalized.saturating_add(1);
            self.stats.bytes_released_total =
                self.stats.bytes_released_total.saturating_add(byte_size);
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
        let deadline = Instant::now() + timeout;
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
        let mut errors = Vec::new();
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
                resource.state == CudaExternalExpertResourceState::Registered && !resource.bound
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
