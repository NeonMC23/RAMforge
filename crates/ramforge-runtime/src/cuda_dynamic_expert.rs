//! RAMforge integration for forgeCORE callback-scoped CUDA external-expert
//! demand streaming.
//!
//! This adapter consumes the additive forgeCORE public contract
//! `GpuExpertDemandHandler` / `GpuExpertDemandExecution` plus native
//! model-storage fallback observations. RAMforge owns demand/cache/residency
//! policy, separate host and device budgets, callback-window bookkeeping,
//! lifecycle orchestration and bounded diagnostics; forgeCORE owns native
//! callback dispatch, device allocation/upload, resource identity/generations,
//! native binding, consumption/fallback counters and release completion.
//!
//! The validated hardware scope is the F32 `tiny-qwen2moe` fixture plus the
//! exact FFI-safe routed dtype mapping exercised by the real local
//! DeepSeek-Coder-V2-Lite Q4_K_M artifact (`F32`, `Q4_K`, `Q5_0`, `Q8_0`).
//! Quantized expert slices use exact ggml row-size arithmetic from the public
//! `DType` metadata; unknown or unvalidated dtypes are rejected before any
//! budget/device work and are never reinterpreted as F32.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, ThreadId};
use std::time::Duration;

use forge_core::{
    DType, ExpertDemandRequest, ExpertFallbackObservation, ExpertReleaseRequest,
    ExpertWindowOutcome, GpuBuffer, GpuCancellableSubmission, GpuCancellationOutcome,
    GpuCancellationRequest, GpuExpertBufferDescriptor, GpuExpertDemandExecution,
    GpuExpertDemandHandler, GpuExpertTransferJob, GpuExpertTransferJobId, GpuExpertTransferState,
    GpuExpertUploadReport, GpuMemoryAccess, GpuRuntime, NativeStreamingPlacement,
    NativeStreamingReleaseCompletion, NativeStreamingResourceRef,
    CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION,
};
use ramforge_core::{DataSourceError, GgufDataSource};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::async_streaming::{AsyncStreamingConfig, AsyncStreamingStats};
use crate::cuda_external_experts::CudaCancellationOutcome;
use crate::device_budget::{DeviceBudgetError, DeviceBudgetSnapshot, DeviceMemoryBudget};
use crate::expert_cache::{
    expert_model_id, DemandProvenance, ExpertCacheCloseReport, ExpertCacheConfig, ExpertCacheError,
    ExpertCacheManager, ExpertDemand, ExpertWindowReport, ExpertWindowToken,
};
use crate::forgecore::{
    ForgeCoreAdapterError, ForgeCoreModel, ForgeCoreSession, ProviderSafetyObservation,
};
use crate::gpu_execution::{
    AdaptiveResidencyPolicy, GPU_EXECUTION_ADAPTIVE_HARD_MAX_PENDING_EXPERT_TRANSFERS,
};
use crate::gpu_runtime::R12GpuRuntime;
use crate::hybrid_pipeline::{
    HybridPipelineCoordinator, PipelineBackpressureReason, PipelineFailureKind,
    PipelineSchedulingDecision,
};
use crate::shared_budget::{SharedBudgetError, SharedBudgetSnapshot, SharedMemoryBudget};

pub const CUDA_DYNAMIC_EXPERT_SCHEMA_VERSION: u32 = 1;
const MAX_CUDA_DYNAMIC_WINDOW_REPORTS: usize = 128;
const MAX_CALLBACK_UPLOAD_REPORTS: usize = 128;
static NEXT_CUDA_DEMAND_RESOURCE_ID: AtomicU64 = AtomicU64::new(3_000_000);
static NEXT_CPU_FALLBACK_WINDOW_ID: AtomicU64 = AtomicU64::new(1 << 62);

#[derive(Debug, Error)]
pub enum CudaDynamicExpertError {
    #[error(transparent)]
    DataSource(#[from] DataSourceError),
    #[error(transparent)]
    Cache(#[from] ExpertCacheError),
    #[error(transparent)]
    HostBudget(#[from] SharedBudgetError),
    #[error(transparent)]
    DeviceBudget(#[from] DeviceBudgetError),
    #[error(transparent)]
    ForgeCore(#[from] ForgeCoreAdapterError),
    #[error("invalid CUDA dynamic expert configuration: {0}")]
    Invalid(String),
    #[error("CUDA dynamic expert model mismatch: {0}")]
    ModelMismatch(String),
    #[error("unsupported CUDA dynamic expert request: {0}")]
    Unsupported(String),
    #[error("invalid CUDA dynamic expert state: {0}")]
    InvalidState(String),
    #[error("CUDA dynamic expert work is still pending: {0}")]
    Busy(String),
    #[error("CUDA dynamic expert device unavailable (process restart required): {0}")]
    DeviceUnavailable(String),
    #[error("CUDA dynamic expert state lock poisoned")]
    StatePoisoned,
}

/// Cloneable pre-submission/pending cancellation control for callback-scoped
/// provider expert uploads. It is safe to share across threads; the provider
/// job itself remains a provider-scheduled `Send` handle and is never moved
/// from the RAMforge owner-thread lifecycle path except through the provider's
/// explicit abandonment contract.
#[derive(Debug, Clone)]
pub struct CudaDynamicExpertUploadCancellation {
    requested: Arc<AtomicBool>,
}

impl Default for CudaDynamicExpertUploadCancellation {
    fn default() -> Self {
        Self {
            requested: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl CudaDynamicExpertUploadCancellation {
    pub fn new() -> Self {
        Self::default()
    }

    /// Request cancellation for provider expert uploads. Before provider
    /// submission commitment this cancels without a provider job; once a job is
    /// committed it yields an honest non-interruptible pending outcome and
    /// preserves all retained ownership until completion/abandonment drain.
    pub fn request_cancel(&self) {
        self.requested.store(true, Ordering::Release);
    }

    /// Clear a prior request; callers control the cancellation policy window.
    pub fn clear(&self) {
        self.requested.store(false, Ordering::Release);
    }

    pub fn is_requested(&self) -> bool {
        self.requested.load(Ordering::Acquire)
    }
}

/// Lifecycle stage of one callback-scoped provider expert upload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaDynamicExpertCallbackUploadStage {
    CallbackActive,
    SubmissionNotStarted,
    UploadSubmitted,
    CancellationRequested,
    NonInterruptibleUploadPending,
    CallbackReturnedWhilePending,
    AbandonedRetained,
    OwnerThreadRetirementPending,
    CompletionObserved,
    ShutdownBlocked,
    FailedRetainedRestartRequired,
    FullyReleasedTerminal,
}

impl CudaDynamicExpertCallbackUploadStage {
    pub fn label(self) -> &'static str {
        match self {
            Self::CallbackActive => "callback_active",
            Self::SubmissionNotStarted => "submission_not_started",
            Self::UploadSubmitted => "upload_submitted",
            Self::CancellationRequested => "cancellation_requested",
            Self::NonInterruptibleUploadPending => "non_interruptible_upload_pending",
            Self::CallbackReturnedWhilePending => "callback_returned_while_pending",
            Self::AbandonedRetained => "abandoned_retained",
            Self::OwnerThreadRetirementPending => "owner_thread_retirement_pending",
            Self::CompletionObserved => "completion_observed",
            Self::ShutdownBlocked => "shutdown_blocked",
            Self::FailedRetainedRestartRequired => "failed_retained_restart_required",
            Self::FullyReleasedTerminal => "fully_released_terminal",
        }
    }
}

/// Observable lifecycle report for one callback-scoped provider expert upload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaDynamicExpertCallbackUploadReport {
    pub schema_version: u32,
    pub upload_id: u64,
    pub window_id: u64,
    pub layer: u32,
    pub tensor_name: String,
    pub expert: u32,
    pub byte_size: u64,
    pub stage: CudaDynamicExpertCallbackUploadStage,
    #[serde(default)]
    pub callback_active: bool,
    #[serde(default)]
    pub submission_not_started: bool,
    #[serde(default)]
    pub upload_submitted: bool,
    #[serde(default)]
    pub cancellation_requested: bool,
    #[serde(default)]
    pub non_interruptible_pending: bool,
    #[serde(default)]
    pub callback_returned_pending: bool,
    #[serde(default)]
    pub abandoned: bool,
    #[serde(default)]
    pub abandoned_retained: bool,
    #[serde(default)]
    pub owner_thread_retirement_pending: bool,
    #[serde(default)]
    pub completion_observed: bool,
    #[serde(default)]
    pub shutdown_blocked: bool,
    #[serde(default)]
    pub failed_retained_restart_required: bool,
    #[serde(default)]
    pub fully_released_terminal: bool,
    #[serde(default)]
    pub cancellation_outcome: Option<CudaCancellationOutcome>,
    #[serde(default)]
    pub provider_runtime_epoch: Option<u64>,
    #[serde(default)]
    pub provider_job_id: Option<u64>,
    #[serde(default)]
    pub provider_job_generation: Option<u64>,
    #[serde(default)]
    pub terminal_error: Option<String>,
}

/// Bounded result of one owner-thread drain of abandoned callback-scoped
/// provider uploads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct CudaDynamicExpertCallbackUploadDrainReport {
    pub schema_version: u32,
    pub pending_before: u32,
    pub pending_after: u32,
    pub released_now: u32,
    pub failed_retained: u32,
    pub errors: Vec<String>,
    pub shutdown_blocked: bool,
    pub process_restart_required: bool,
}

/// Per-routed-tensor metadata derived from the file-backed GGUF descriptors.
#[derive(Debug, Clone, PartialEq, Eq)]
struct RoutedTensorMeta {
    name: String,
    layer: u32,
    n_expert: u32,
    dtype: DType,
    shape: [usize; 2],
    slice_bytes: u64,
}

/// Bounded fallback/coverage snapshot converted from native observations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaExpertFallbackTensorSnapshot {
    pub tensor_name: String,
    pub layer: u32,
    pub slice_bytes: u64,
    pub bound_experts: u64,
    pub total_experts: u64,
    pub fallback_consumptions: u64,
    pub fallback_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaExpertFallbackObservationSnapshot {
    pub contract_version: u32,
    pub total_routed_tensors: u64,
    pub tracked_tensors: u64,
    pub bound_experts: u64,
    pub total_experts: u64,
    pub fallback_consumptions: u64,
    pub fallback_bytes: u64,
    pub tensors: Vec<CudaExpertFallbackTensorSnapshot>,
}

impl From<ExpertFallbackObservation> for CudaExpertFallbackObservationSnapshot {
    fn from(value: ExpertFallbackObservation) -> Self {
        Self {
            contract_version: value.contract_version,
            total_routed_tensors: value.total_routed_tensors,
            tracked_tensors: value.tracked_tensors,
            bound_experts: value.bound_experts,
            total_experts: value.total_experts,
            fallback_consumptions: value.fallback_consumptions,
            fallback_bytes: value.fallback_bytes,
            tensors: value
                .tensors
                .into_iter()
                .map(|tensor| CudaExpertFallbackTensorSnapshot {
                    tensor_name: tensor.tensor_name,
                    layer: tensor.layer,
                    slice_bytes: tensor.slice_bytes,
                    bound_experts: tensor.bound_experts,
                    total_experts: tensor.total_experts,
                    fallback_consumptions: tensor.fallback_consumptions,
                    fallback_bytes: tensor.fallback_bytes,
                })
                .collect(),
        }
    }
}

/// Policy for provider-owned asynchronous H2D expert transfer jobs used by
/// callback-scoped expert residency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderExpertTransferPolicy {
    pub max_pending_jobs: usize,
    pub max_staging_bytes: u64,
}

impl ProviderExpertTransferPolicy {
    pub fn validate(&self) -> Result<(), CudaDynamicExpertError> {
        if self.max_pending_jobs == 0 || self.max_pending_jobs > 64 {
            return Err(CudaDynamicExpertError::Invalid(
                "provider expert transfer max_pending_jobs must be in 1..=64".to_string(),
            ));
        }
        if self.max_staging_bytes == 0 {
            return Err(CudaDynamicExpertError::Invalid(
                "provider expert transfer max_staging_bytes must be non-zero".to_string(),
            ));
        }
        Ok(())
    }
}

/// Bounded callback-scoped CUDA dynamic-expert counters.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaDynamicExpertStats {
    pub demand_requests: u64,
    pub demand_successes: u64,
    pub demand_failures: u64,
    pub release_completed: u64,
    pub release_cancelled: u64,
    pub release_failures: u64,
    pub active_windows: u64,
    pub experts_requested: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub cache_bytes_requested: u64,
    pub cache_bytes_loaded: u64,
    pub cache_physical_bytes_read: u64,
    pub callback_resources_registered: u64,
    pub callback_uploads: u64,
    pub upload_bytes_total: u64,
    pub upload_host_staging_bytes_total: u64,
    pub upload_stream_wait_ns_total: u64,
    pub upload_validation_failures: u64,
    pub resources_released_total: u64,
    pub releases_deferred: u64,
    pub releases_finalized_total: u64,
    pub binding_operations: u64,
    pub unbind_operations: u64,
    pub stale_binding_rejections: u64,
    pub device_bytes_reserved_total: u64,
    pub device_bytes_committed_total: u64,
    pub device_bytes_released_total: u64,
    pub device_bytes_cancelled_total: u64,
    pub device_bytes_outstanding: u64,
    pub device_bytes_peak: u64,
    pub device_budget_rejections: u64,
    pub host_staging_bytes_reserved_total: u64,
    pub host_staging_bytes_released_total: u64,
    pub host_staging_bytes_outstanding: u64,
    pub host_staging_bytes_peak: u64,
    pub host_staging_budget_rejections: u64,
    pub native_consume_total: u64,
    pub native_copied_bytes_total: u64,
    pub cpu_fallback_windows: u64,
    pub fallback_observation_count: u64,
    pub last_fallback_consumptions: u64,
    pub last_fallback_bytes: u64,
    pub last_fallback_tracked_tensors: u64,
    pub last_fallback_bound_experts: u64,
    pub last_fallback_total_experts: u64,
    pub pending_releases: u64,
    pub dropped_active_windows: u64,
    pub last_error: Option<String>,
    pub last_layer: Option<u32>,
    pub last_window_id: Option<u64>,
    pub injected_failure_layer: Option<u32>,
    pub injected_failure_after_bind_layer: Option<u32>,
    pub injected_stale_binding_layer: Option<u32>,
    pub corrupt_layer: Option<u32>,
    pub max_experts_per_tensor: Option<u32>,
    #[serde(default)]
    pub provider_async_transfers_enabled: bool,
    #[serde(default)]
    pub provider_async_submitted_jobs: u64,
    #[serde(default)]
    pub provider_async_completed_jobs: u64,
    #[serde(default)]
    pub provider_async_failed_jobs: u64,
    #[serde(default)]
    pub provider_async_submitted_bytes: u64,
    #[serde(default)]
    pub provider_async_completed_bytes: u64,
    #[serde(default)]
    pub provider_async_staging_bytes_outstanding: u64,
    #[serde(default)]
    pub provider_async_staging_bytes_peak: u64,
    #[serde(default)]
    pub provider_async_max_pending_observed: u64,
    #[serde(default)]
    pub provider_async_publication_groups_completed: u64,
    #[serde(default)]
    pub provider_async_publication_failures: u64,
    #[serde(default)]
    pub provider_async_max_pending_jobs_limit: u64,
    #[serde(default)]
    pub provider_async_max_staging_bytes_limit: u64,
    /// Non-blocking provider job state polls performed while draining bounded
    /// provider async backpressure.
    #[serde(default)]
    pub provider_async_progress_polls: u64,
    /// Pending provider uploads already terminal-completed when polled; their
    /// completion proof is still collected with `wait()` before release.
    #[serde(default)]
    pub provider_async_reaped_completed_jobs: u64,
    /// Times the bounded drain had to block on the oldest pending upload
    /// because no pending job was observed completed by polling.
    #[serde(default)]
    pub provider_async_blocking_drains: u64,
    /// True when the explicit opt-in adaptive residency policy selected pending
    /// depth at runtime. False preserves the static N3.7 behavior.
    #[serde(default)]
    pub provider_async_adaptive_residency_enabled: bool,
    #[serde(default)]
    pub provider_async_adaptive_min_pending_jobs_limit: u64,
    #[serde(default)]
    pub provider_async_adaptive_max_pending_jobs_limit: u64,
    /// Most recent runtime-selected provider async pending depth and the
    /// observed range over adaptive windows. The static admitted limit remains
    /// `provider_async_max_pending_jobs_limit`.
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
    /// Callback-scoped provider upload lifecycle diagnostics (additive).
    #[serde(default)]
    pub callback_active: bool,
    #[serde(default)]
    pub callback_upload_submission_not_started_total: u64,
    #[serde(default)]
    pub callback_upload_submitted_total: u64,
    #[serde(default)]
    pub callback_upload_cancellation_requested_total: u64,
    #[serde(default)]
    pub callback_upload_cancelled_before_submission_total: u64,
    #[serde(default)]
    pub callback_upload_non_interruptible_pending_total: u64,
    #[serde(default)]
    pub callback_upload_completed_before_cancellation_total: u64,
    #[serde(default)]
    pub callback_upload_returned_pending_total: u64,
    #[serde(default)]
    pub callback_upload_pending_uploads: u32,
    #[serde(default)]
    pub callback_upload_abandoned_retained_jobs: u32,
    #[serde(default)]
    pub callback_upload_owner_thread_retirement_pending_jobs: u32,
    #[serde(default)]
    pub callback_upload_completion_observed_jobs: u64,
    #[serde(default)]
    pub callback_upload_shutdown_blocked: bool,
    #[serde(default)]
    pub callback_upload_failed_retained_jobs: u32,
    #[serde(default)]
    pub callback_upload_process_restart_required: bool,
    #[serde(default)]
    pub callback_upload_fully_released_terminal_jobs: u64,
    #[serde(default)]
    pub callback_upload_abandoned_completed_released_total: u64,
}

/// Residual provider/bridge state that must be drained before a context can be
/// replaced or recovered. Counters come from RAMforge bridge state; native
/// provider resources are still owned by the provider safety/lifetime contract.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct CudaDynamicExpertResidualState {
    pub active_windows: u64,
    pub pending_releases: u64,
    pub dropped_active_windows: u64,
    pub device_bytes_outstanding: u64,
    pub host_staging_bytes_outstanding: u64,
    pub provider_async_staging_bytes_outstanding: u64,
    pub provider_async_pending_jobs: u64,
    pub provider_async_failed_jobs: u64,
    pub provider_async_publication_failures: u64,
    #[serde(default)]
    pub callback_active: bool,
    #[serde(default)]
    pub callback_upload_pending_uploads: u64,
    #[serde(default)]
    pub callback_upload_abandoned_retained_jobs: u64,
    #[serde(default)]
    pub callback_upload_owner_thread_retirement_pending_jobs: u64,
    #[serde(default)]
    pub callback_upload_failed_retained_jobs: u64,
    #[serde(default)]
    pub callback_upload_process_restart_required: bool,
    #[serde(default)]
    pub callback_upload_shutdown_blocked: bool,
    pub last_error: Option<String>,
}

impl CudaDynamicExpertResidualState {
    pub fn from_stats(stats: &CudaDynamicExpertStats) -> Self {
        let completed = stats
            .provider_async_completed_jobs
            .saturating_add(stats.provider_async_failed_jobs);
        Self {
            active_windows: stats.active_windows,
            pending_releases: stats.pending_releases,
            dropped_active_windows: stats.dropped_active_windows,
            device_bytes_outstanding: stats.device_bytes_outstanding,
            host_staging_bytes_outstanding: stats.host_staging_bytes_outstanding,
            provider_async_staging_bytes_outstanding: stats
                .provider_async_staging_bytes_outstanding,
            provider_async_pending_jobs: stats
                .provider_async_submitted_jobs
                .saturating_sub(completed),
            provider_async_failed_jobs: stats.provider_async_failed_jobs,
            provider_async_publication_failures: stats.provider_async_publication_failures,
            callback_active: stats.callback_active,
            callback_upload_pending_uploads: stats.callback_upload_pending_uploads as u64,
            callback_upload_abandoned_retained_jobs: stats.callback_upload_abandoned_retained_jobs
                as u64,
            callback_upload_owner_thread_retirement_pending_jobs: stats
                .callback_upload_owner_thread_retirement_pending_jobs
                as u64,
            callback_upload_failed_retained_jobs: stats.callback_upload_failed_retained_jobs as u64,
            callback_upload_process_restart_required: stats
                .callback_upload_process_restart_required,
            callback_upload_shutdown_blocked: stats.callback_upload_shutdown_blocked,
            last_error: stats.last_error.clone(),
        }
    }

    pub fn is_clean(&self) -> bool {
        self.active_windows == 0
            && self.pending_releases == 0
            && self.device_bytes_outstanding == 0
            && self.host_staging_bytes_outstanding == 0
            && self.provider_async_staging_bytes_outstanding == 0
            && self.provider_async_pending_jobs == 0
            && !self.callback_active
            && self.callback_upload_pending_uploads == 0
            && self.callback_upload_abandoned_retained_jobs == 0
            && self.callback_upload_owner_thread_retirement_pending_jobs == 0
            && self.callback_upload_failed_retained_jobs == 0
            && !self.callback_upload_process_restart_required
            && !self.callback_upload_shutdown_blocked
    }

    pub fn summary(&self) -> String {
        format!(
            "active_windows={} pending_releases={} dropped_active_windows={} device_bytes_outstanding={} host_staging_bytes_outstanding={} provider_async_staging_bytes_outstanding={} provider_async_pending_jobs={} provider_async_failed_jobs={} publication_failures={} callback_active={} pending_callback_uploads={} abandoned_retained_jobs={} owner_thread_retirement_pending_jobs={} failed_retained_jobs={} process_restart_required={} shutdown_blocked={}{}",
            self.active_windows,
            self.pending_releases,
            self.dropped_active_windows,
            self.device_bytes_outstanding,
            self.host_staging_bytes_outstanding,
            self.provider_async_staging_bytes_outstanding,
            self.provider_async_pending_jobs,
            self.provider_async_failed_jobs,
            self.provider_async_publication_failures,
            self.callback_active,
            self.callback_upload_pending_uploads,
            self.callback_upload_abandoned_retained_jobs,
            self.callback_upload_owner_thread_retirement_pending_jobs,
            self.callback_upload_failed_retained_jobs,
            self.callback_upload_process_restart_required,
            self.callback_upload_shutdown_blocked,
            self.last_error
                .as_ref()
                .map(|error| format!(" last_error={error}"))
                .unwrap_or_default()
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaDynamicExpertResourceReport {
    pub resource_id: u64,
    pub resource_generation: u64,
    pub binding_generation: u64,
    pub tensor_name: String,
    pub layer: u32,
    pub expert: u32,
    pub byte_size: u64,
    pub placement: String,
    pub immutable: bool,
    pub bound: bool,
    pub consume_count: u64,
    pub copied_bytes: u64,
    pub direct_pointer_binding_verified: bool,
    pub upload_stream_wait_ns: u64,
    pub host_staging_bytes: u64,
    pub released: bool,
    #[serde(default)]
    pub transfer_path: String,
    #[serde(default)]
    pub provider_job_id: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaDynamicExpertWindowReport {
    pub schema_version: u32,
    pub window_id: u64,
    pub layer: u32,
    pub outcome: String,
    pub execution_generation: u64,
    pub selected_experts: Vec<u32>,
    pub unique_experts: Vec<u32>,
    pub bound_experts: Vec<u32>,
    pub n_expert_used: u32,
    pub n_tokens: u32,
    pub cache_window: ExpertWindowReport,
    pub resources: Vec<CudaDynamicExpertResourceReport>,
    pub callback_resource_count: usize,
    pub upload_count: u64,
    pub upload_bytes_total: u64,
    pub host_staging_bytes_total: u64,
    pub upload_stream_wait_ns_total: u64,
    pub device_bytes_total: u64,
    pub external_consume_total: u64,
    pub native_copied_bytes_total: u64,
    pub fallback: Option<CudaExpertFallbackObservationSnapshot>,
    pub active_windows_after: u64,
    pub cleanup_ok: bool,
    pub error: Option<String>,
    #[serde(default)]
    pub transfer_path: String,
    #[serde(default)]
    pub provider_jobs_submitted: u64,
    #[serde(default)]
    pub provider_jobs_completed: u64,
    #[serde(default)]
    pub provider_bytes: u64,
    #[serde(default)]
    pub provider_staging_bytes: u64,
    #[serde(default)]
    pub provider_wait_ns_total: u64,
    #[serde(default)]
    pub provider_publication_ready: bool,
    #[serde(default)]
    pub adaptive_pending_limit: Option<u32>,
    #[serde(default)]
    pub adaptive_decision: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaDynamicExpertBridgeSnapshot {
    pub schema_version: u32,
    pub stats: CudaDynamicExpertStats,
    pub windows: Vec<CudaDynamicExpertWindowReport>,
    pub host_budget: SharedBudgetSnapshot,
    pub device_budget: DeviceBudgetSnapshot,
    pub last_fallback: Option<CudaExpertFallbackObservationSnapshot>,
    #[serde(default)]
    pub callback_uploads: Vec<CudaDynamicExpertCallbackUploadReport>,
}

/// Bounded live evidence combining RAMforge bridge state and native context
/// streaming/fallback observations while a session is attached.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaDynamicExpertEvidenceSnapshot {
    pub schema_version: u32,
    pub bridge: CudaDynamicExpertBridgeSnapshot,
    pub native_streaming_state: Option<CudaDynamicNativeStateSnapshot>,
    pub native_live_resources: Option<u32>,
    pub native_bound_resources: Option<u32>,
    pub context_fallback: Option<CudaExpertFallbackObservationSnapshot>,
    #[serde(default)]
    pub provider_safety: Option<ProviderSafetyObservation>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaDynamicNativeStateSnapshot {
    pub contract_version: u32,
    pub live_resources: u32,
    pub bound_resources: u32,
    pub active_readers: u32,
    pub active_writers: u32,
    pub inflight_operations: u32,
    pub total_consumptions: u64,
    pub copied_bytes: u64,
    pub destroyed_resources: u64,
    pub binding_generation: u64,
}

impl From<forge_core::NativeStreamingState> for CudaDynamicNativeStateSnapshot {
    fn from(value: forge_core::NativeStreamingState) -> Self {
        Self {
            contract_version: value.contract_version,
            live_resources: value.live_resources,
            bound_resources: value.bound_resources,
            active_readers: value.active_readers,
            active_writers: value.active_writers,
            inflight_operations: value.inflight_operations,
            total_consumptions: value.total_consumptions,
            copied_bytes: value.copied_bytes,
            destroyed_resources: value.destroyed_resources,
            binding_generation: value.binding_generation,
        }
    }
}

#[derive(Debug)]
struct PendingCallbackUpload {
    upload_id: u64,
    provider_identity: Option<GpuExpertTransferJobId>,
    device: forge_core::GpuDeviceId,
    offset: u64,
    byte_length: u64,
    staging_buffer: Option<GpuBuffer>,
    target_owner: Option<GpuBuffer>,
    staging_name: String,
    reservation_id: u64,
    device_reservation_outstanding: bool,
    host_staging_outstanding: bool,
    failed_retained: bool,
    failed_counted: bool,
    completion_counted: bool,
    abandoned: bool,
    error: Option<String>,
}

impl Drop for PendingCallbackUpload {
    fn drop(&mut self) {
        // Never run destructors on buffers that may still be referenced by a
        // provider upload whose terminal disposition was not proven. Normal
        // drain paths take both options out after verified release; only a
        // fail-closed bridge teardown reaches Drop with live handles.
        if let Some(staging) = self.staging_buffer.take() {
            std::mem::forget(staging);
        }
        if let Some(owner) = self.target_owner.take() {
            std::mem::forget(owner);
        }
    }
}

#[derive(Debug, Default)]
struct CudaDynamicExpertShared {
    stats: CudaDynamicExpertStats,
    windows: VecDeque<CudaDynamicExpertWindowReport>,
    injected_failure_layer: Option<u32>,
    injected_failure_after_bind_layer: Option<u32>,
    injected_stale_binding_layer: Option<u32>,
    corrupt_layer: Option<u32>,
    max_experts_per_tensor: Option<u32>,
    last_fallback: Option<CudaExpertFallbackObservationSnapshot>,
    adaptive_effective_pending_limit: Option<u32>,
    adaptive_prev_blocking_drains: u64,
    adaptive_prev_failed_jobs: u64,
    adaptive_prev_publication_failures: u64,
    adaptive_prev_reaped_completed_jobs: u64,
    callback_active: bool,
    next_callback_upload_id: u64,
    callback_upload_reports: VecDeque<CudaDynamicExpertCallbackUploadReport>,
    pending_callback_uploads: Vec<PendingCallbackUpload>,
    owner_thread: Option<ThreadId>,
}

fn lock_shared(
    shared: &Arc<Mutex<CudaDynamicExpertShared>>,
) -> Result<MutexGuard<'_, CudaDynamicExpertShared>, String> {
    shared
        .lock()
        .map_err(|_| "CUDA dynamic expert state lock poisoned".to_string())
}

fn refresh_callback_upload_stats(state: &mut CudaDynamicExpertShared) {
    let pending = state.pending_callback_uploads.len() as u32;
    let failed_retained = state
        .pending_callback_uploads
        .iter()
        .filter(|entry| entry.failed_retained)
        .count() as u32;
    let abandoned_retained = pending.saturating_sub(failed_retained);
    let process_restart_required =
        forge_core::process_safety_observation().restart_required || failed_retained > 0;
    state.stats.callback_active = state.callback_active;
    state.stats.callback_upload_pending_uploads = pending;
    state.stats.callback_upload_abandoned_retained_jobs = abandoned_retained;
    state
        .stats
        .callback_upload_owner_thread_retirement_pending_jobs = pending;
    state.stats.callback_upload_failed_retained_jobs = failed_retained;
    state.stats.callback_upload_process_restart_required = process_restart_required;
    state.stats.callback_upload_shutdown_blocked =
        pending > 0 || failed_retained > 0 || process_restart_required;
}

fn evict_callback_upload_reports(state: &mut CudaDynamicExpertShared) {
    while state.callback_upload_reports.len() >= MAX_CALLBACK_UPLOAD_REPORTS {
        let Some(index) = state
            .callback_upload_reports
            .iter()
            .position(|report| report.fully_released_terminal)
        else {
            break;
        };
        state.callback_upload_reports.remove(index);
    }
}

fn begin_callback_upload_report(
    shared: &Arc<Mutex<CudaDynamicExpertShared>>,
    window_id: u64,
    layer: u32,
    tensor_name: &str,
    expert: u32,
    byte_size: u64,
) -> Result<u64, String> {
    let mut state = lock_shared(shared)?;
    evict_callback_upload_reports(&mut state);
    let upload_id = state.next_callback_upload_id.max(1);
    state.next_callback_upload_id = upload_id.saturating_add(1);
    let report = CudaDynamicExpertCallbackUploadReport {
        schema_version: CUDA_DYNAMIC_EXPERT_SCHEMA_VERSION,
        upload_id,
        window_id,
        layer,
        tensor_name: tensor_name.to_string(),
        expert,
        byte_size,
        stage: CudaDynamicExpertCallbackUploadStage::CallbackActive,
        callback_active: state.callback_active,
        submission_not_started: true,
        upload_submitted: false,
        cancellation_requested: false,
        non_interruptible_pending: false,
        callback_returned_pending: false,
        abandoned: false,
        abandoned_retained: false,
        owner_thread_retirement_pending: false,
        completion_observed: false,
        shutdown_blocked: false,
        failed_retained_restart_required: false,
        fully_released_terminal: false,
        cancellation_outcome: None,
        provider_runtime_epoch: None,
        provider_job_id: None,
        provider_job_generation: None,
        terminal_error: None,
    };
    state.callback_upload_reports.push_back(report);
    state.stats.callback_upload_submission_not_started_total = state
        .stats
        .callback_upload_submission_not_started_total
        .saturating_add(1);
    refresh_callback_upload_stats(&mut state);
    Ok(upload_id)
}

fn update_callback_upload_report(
    shared: &Arc<Mutex<CudaDynamicExpertShared>>,
    upload_id: u64,
    update: impl FnOnce(&mut CudaDynamicExpertCallbackUploadReport, &mut CudaDynamicExpertStats),
) -> Result<(), String> {
    let mut state = lock_shared(shared)?;
    if let Some(index) = state
        .callback_upload_reports
        .iter()
        .position(|report| report.upload_id == upload_id)
    {
        let CudaDynamicExpertShared {
            callback_upload_reports,
            stats,
            ..
        } = &mut *state;
        let report = &mut callback_upload_reports[index];
        update(report, stats);
    }
    refresh_callback_upload_stats(&mut state);
    Ok(())
}

fn mark_callback_upload_terminal(
    shared: &Arc<Mutex<CudaDynamicExpertShared>>,
    upload_id: u64,
    error: Option<String>,
    outcome: Option<CudaCancellationOutcome>,
) -> Result<(), String> {
    update_callback_upload_report(shared, upload_id, |report, stats| {
        if !report.fully_released_terminal {
            report.fully_released_terminal = true;
            stats.callback_upload_fully_released_terminal_jobs = stats
                .callback_upload_fully_released_terminal_jobs
                .saturating_add(1);
        }
        report.stage = CudaDynamicExpertCallbackUploadStage::FullyReleasedTerminal;
        report.callback_active = false;
        report.submission_not_started = false;
        report.abandoned_retained = false;
        report.callback_returned_pending = false;
        report.owner_thread_retirement_pending = false;
        report.non_interruptible_pending = false;
        report.shutdown_blocked = false;
        report.failed_retained_restart_required = false;
        if let Some(outcome) = outcome {
            report.cancellation_outcome = Some(outcome);
        }
        if let Some(error) = error {
            report.terminal_error = Some(error);
        }
    })
}

fn mark_callback_upload_failed_retained(
    shared: &Arc<Mutex<CudaDynamicExpertShared>>,
    upload_id: u64,
    error: Option<String>,
) -> Result<(), String> {
    update_callback_upload_report(shared, upload_id, |report, _stats| {
        report.failed_retained_restart_required = true;
        report.stage = CudaDynamicExpertCallbackUploadStage::FailedRetainedRestartRequired;
        report.shutdown_blocked = true;
        report.owner_thread_retirement_pending = true;
        report.fully_released_terminal = false;
        if let Some(error) = error {
            report.terminal_error = Some(error);
        }
    })
}

fn finish_callback_activity(shared: &Arc<Mutex<CudaDynamicExpertShared>>) {
    let Ok(mut state) = shared.lock() else {
        return;
    };
    state.callback_active = false;
    state.stats.callback_active = false;
    {
        let CudaDynamicExpertShared {
            callback_upload_reports,
            stats,
            ..
        } = &mut *state;
        for report in callback_upload_reports.iter_mut() {
            if !report.callback_active {
                continue;
            }
            report.callback_active = false;
            if !report.fully_released_terminal
                && (report.abandoned_retained || report.failed_retained_restart_required)
            {
                if !report.callback_returned_pending {
                    report.callback_returned_pending = true;
                    stats.callback_upload_returned_pending_total = stats
                        .callback_upload_returned_pending_total
                        .saturating_add(1);
                }
                report.owner_thread_retirement_pending = true;
                report.shutdown_blocked = true;
                if !report.failed_retained_restart_required {
                    report.stage =
                        CudaDynamicExpertCallbackUploadStage::CallbackReturnedWhilePending;
                }
            }
        }
    }
    refresh_callback_upload_stats(&mut state);
}

struct CallbackActiveGuard {
    shared: Arc<Mutex<CudaDynamicExpertShared>>,
}

impl CallbackActiveGuard {
    fn enter(shared: &Arc<Mutex<CudaDynamicExpertShared>>) -> Self {
        if let Ok(mut state) = shared.lock() {
            state.callback_active = true;
            state.stats.callback_active = true;
            refresh_callback_upload_stats(&mut state);
        }
        Self {
            shared: Arc::clone(shared),
        }
    }
}

impl Drop for CallbackActiveGuard {
    fn drop(&mut self) {
        finish_callback_activity(&self.shared);
    }
}

fn validate_completed_callback_upload_snapshot(
    entry: &PendingCallbackUpload,
    snapshot: &forge_core::GpuExpertTransferSnapshot,
) -> Result<(), String> {
    if snapshot.state != GpuExpertTransferState::Completed
        || snapshot.contract_version != forge_core::GPU_EXPERT_TRANSFER_CONTRACT_VERSION
        || snapshot.device != entry.device
        || snapshot.byte_length != entry.byte_length
        || snapshot.destination_offset != entry.offset
        || snapshot.completed_bytes != entry.byte_length
        || snapshot.failed_bytes != 0
        || snapshot.unknown_bytes != 0
        || snapshot.inflight_bytes != 0
        || snapshot.source_retained
        || snapshot.destination_retained
        || !snapshot.retentions_released
    {
        return Err(format!(
            "provider callback upload {} completion invariants failed: state={:?} device={:?} bytes={}/{} completed={} failed={} unknown={} inflight={} source_retained={} destination_retained={} retentions_released={}",
            entry.upload_id,
            snapshot.state,
            snapshot.device,
            snapshot.byte_length,
            entry.byte_length,
            snapshot.completed_bytes,
            snapshot.failed_bytes,
            snapshot.unknown_bytes,
            snapshot.inflight_bytes,
            snapshot.source_retained,
            snapshot.destination_retained,
            snapshot.retentions_released
        ));
    }
    Ok(())
}

fn drain_pending_callback_uploads(
    shared: &Arc<Mutex<CudaDynamicExpertShared>>,
    runtime: &GpuRuntime,
    host_budget: &SharedMemoryBudget,
    device_budget: &DeviceMemoryBudget,
) -> Result<CudaDynamicExpertCallbackUploadDrainReport, String> {
    let pending_before;
    {
        let mut state = lock_shared(shared)?;
        let current = thread::current().id();
        match state.owner_thread {
            Some(owner) if owner != current => {
                return Err(
                    "CUDA dynamic expert callback upload drain must run on the bridge owner thread"
                        .to_string(),
                )
            }
            None => state.owner_thread = Some(current),
            _ => {}
        }
        pending_before = state.pending_callback_uploads.len() as u32;
        refresh_callback_upload_stats(&mut state);
    }
    let pending = {
        let mut state = lock_shared(shared)?;
        std::mem::take(&mut state.pending_callback_uploads)
    };
    let mut keep = Vec::new();
    let mut errors = Vec::new();
    let mut released_now = 0u32;
    for mut entry in pending {
        if entry.failed_retained {
            keep.push(entry);
            continue;
        }
        let Some(identity) = entry.provider_identity else {
            entry.failed_retained = true;
            mark_callback_upload_failed_retained(
                shared,
                entry.upload_id,
                entry.error.clone().or_else(|| {
                    Some(
                        "provider callback upload has no provider identity after fatal submission failure"
                            .to_string(),
                    )
                }),
            )?;
            errors.push(format!(
                "callback upload {} failed closed without provider identity",
                entry.upload_id
            ));
            keep.push(entry);
            continue;
        };
        let record = match runtime.expert_transfer_record(identity) {
            Ok(record) => record,
            Err(error) => {
                errors.push(format!(
                    "observe provider callback upload {} record: {error}",
                    entry.upload_id
                ));
                keep.push(entry);
                continue;
            }
        };
        let Some(snapshot) = record else {
            keep.push(entry);
            continue;
        };
        match snapshot.state {
            GpuExpertTransferState::Pending => {
                keep.push(entry);
            }
            GpuExpertTransferState::FailedRetained => {
                let message = snapshot
                    .failure
                    .as_ref()
                    .map(|failure| failure.message.clone())
                    .unwrap_or_else(|| "provider callback upload failed-retained".to_string());
                entry.failed_retained = true;
                if !entry.failed_counted {
                    let mut state = lock_shared(shared)?;
                    state.stats.provider_async_failed_jobs =
                        state.stats.provider_async_failed_jobs.saturating_add(1);
                    state.stats.provider_async_publication_failures = state
                        .stats
                        .provider_async_publication_failures
                        .saturating_add(1);
                    refresh_callback_upload_stats(&mut state);
                    entry.failed_counted = true;
                }
                let _ = update_callback_upload_report(shared, entry.upload_id, |report, _| {
                    report.completion_observed = true;
                    report.abandoned_retained = report.abandoned;
                });
                mark_callback_upload_failed_retained(
                    shared,
                    entry.upload_id,
                    Some(message.clone()),
                )?;
                errors.push(message);
                keep.push(entry);
            }
            GpuExpertTransferState::Completed => {
                if let Err(error) = validate_completed_callback_upload_snapshot(&entry, &snapshot) {
                    entry.failed_retained = true;
                    if !entry.failed_counted {
                        let mut state = lock_shared(shared)?;
                        state.stats.provider_async_failed_jobs =
                            state.stats.provider_async_failed_jobs.saturating_add(1);
                        state.stats.provider_async_publication_failures = state
                            .stats
                            .provider_async_publication_failures
                            .saturating_add(1);
                        refresh_callback_upload_stats(&mut state);
                        entry.failed_counted = true;
                    }
                    mark_callback_upload_failed_retained(
                        shared,
                        entry.upload_id,
                        Some(error.clone()),
                    )?;
                    errors.push(error);
                    keep.push(entry);
                    continue;
                }
                if !entry.completion_counted {
                    let mut state = lock_shared(shared)?;
                    state.stats.provider_async_completed_jobs =
                        state.stats.provider_async_completed_jobs.saturating_add(1);
                    state.stats.provider_async_completed_bytes = state
                        .stats
                        .provider_async_completed_bytes
                        .saturating_add(entry.byte_length);
                    state.stats.callback_upload_completion_observed_jobs = state
                        .stats
                        .callback_upload_completion_observed_jobs
                        .saturating_add(1);
                    refresh_callback_upload_stats(&mut state);
                    entry.completion_counted = true;
                }
                update_callback_upload_report(shared, entry.upload_id, |report, _| {
                    report.completion_observed = true;
                    report.stage = CudaDynamicExpertCallbackUploadStage::CompletionObserved;
                })?;
                if let Err(error) = release_callback_upload_resources(
                    shared,
                    host_budget,
                    device_budget,
                    entry.upload_id,
                    entry.byte_length,
                    &entry.staging_name,
                    entry.reservation_id,
                    &mut entry.staging_buffer,
                    &mut entry.target_owner,
                    &mut entry.host_staging_outstanding,
                    &mut entry.device_reservation_outstanding,
                ) {
                    errors.push(error);
                    keep.push(entry);
                    continue;
                }
                if entry.abandoned {
                    let mut state = lock_shared(shared)?;
                    state
                        .stats
                        .callback_upload_abandoned_completed_released_total = state
                        .stats
                        .callback_upload_abandoned_completed_released_total
                        .saturating_add(1);
                    refresh_callback_upload_stats(&mut state);
                }
                mark_callback_upload_terminal(shared, entry.upload_id, None, None)?;
                released_now = released_now.saturating_add(1);
            }
        }
    }
    let mut state = lock_shared(shared)?;
    state.pending_callback_uploads = keep;
    refresh_callback_upload_stats(&mut state);
    let pending_after = state.pending_callback_uploads.len() as u32;
    Ok(CudaDynamicExpertCallbackUploadDrainReport {
        schema_version: CUDA_DYNAMIC_EXPERT_SCHEMA_VERSION,
        pending_before,
        pending_after,
        released_now,
        failed_retained: state.stats.callback_upload_failed_retained_jobs,
        errors,
        shutdown_blocked: state.stats.callback_upload_shutdown_blocked,
        process_restart_required: state.stats.callback_upload_process_restart_required,
    })
}

fn record_demand_failure(shared: &Arc<Mutex<CudaDynamicExpertShared>>, message: String) {
    if let Ok(mut state) = lock_shared(shared) {
        state.stats.demand_requests = state.stats.demand_requests.saturating_add(1);
        state.stats.demand_failures = state.stats.demand_failures.saturating_add(1);
        state.stats.last_error = Some(message);
    }
}

fn record_release_failure(shared: &Arc<Mutex<CudaDynamicExpertShared>>, message: String) {
    if let Ok(mut state) = lock_shared(shared) {
        state.stats.release_failures = state.stats.release_failures.saturating_add(1);
        state.stats.last_error = Some(message);
    }
}

fn reserve_device_budget(
    shared: &Arc<Mutex<CudaDynamicExpertShared>>,
    device_budget: &DeviceMemoryBudget,
    name: &str,
    bytes: u64,
) -> Result<u64, String> {
    match device_budget.reserve(name, bytes) {
        Ok(id) => {
            let mut state = lock_shared(shared)?;
            state.stats.device_bytes_reserved_total = state
                .stats
                .device_bytes_reserved_total
                .saturating_add(bytes);
            state.stats.device_bytes_outstanding =
                state.stats.device_bytes_outstanding.saturating_add(bytes);
            state.stats.device_bytes_peak = state
                .stats
                .device_bytes_peak
                .max(state.stats.device_bytes_outstanding);
            Ok(id)
        }
        Err(error) => {
            if let Ok(mut state) = lock_shared(shared) {
                state.stats.device_budget_rejections =
                    state.stats.device_budget_rejections.saturating_add(1);
                state.stats.last_error = Some(error.to_string());
            }
            Err(format!("reserve CUDA expert device budget {name}: {error}"))
        }
    }
}

fn cancel_device_reservation(
    shared: &Arc<Mutex<CudaDynamicExpertShared>>,
    device_budget: &DeviceMemoryBudget,
    reservation_id: u64,
    bytes: u64,
) -> Result<(), String> {
    device_budget
        .cancel_reservation(reservation_id)
        .map_err(|error| format!("cancel device reservation {reservation_id}: {error}"))?;
    let mut state = lock_shared(shared)?;
    state.stats.device_bytes_cancelled_total = state
        .stats
        .device_bytes_cancelled_total
        .saturating_add(bytes);
    state.stats.device_bytes_outstanding =
        state.stats.device_bytes_outstanding.saturating_sub(bytes);
    Ok(())
}

fn commit_device_reservation(
    shared: &Arc<Mutex<CudaDynamicExpertShared>>,
    device_budget: &DeviceMemoryBudget,
    reservation_id: u64,
    bytes: u64,
) -> Result<(), String> {
    device_budget
        .commit(reservation_id)
        .map_err(|error| format!("commit device reservation {reservation_id}: {error}"))?;
    if let Ok(mut state) = lock_shared(shared) {
        state.stats.device_bytes_committed_total = state
            .stats
            .device_bytes_committed_total
            .saturating_add(bytes);
    }
    Ok(())
}

fn reserve_host_staging(
    shared: &Arc<Mutex<CudaDynamicExpertShared>>,
    host_budget: &SharedMemoryBudget,
    name: &str,
    bytes: u64,
) -> Result<(), String> {
    match host_budget.reserve(name, bytes) {
        Ok(()) => {
            let mut state = lock_shared(shared)?;
            state.stats.host_staging_bytes_reserved_total = state
                .stats
                .host_staging_bytes_reserved_total
                .saturating_add(bytes);
            state.stats.host_staging_bytes_outstanding = state
                .stats
                .host_staging_bytes_outstanding
                .saturating_add(bytes);
            state.stats.host_staging_bytes_peak = state
                .stats
                .host_staging_bytes_peak
                .max(state.stats.host_staging_bytes_outstanding);
            Ok(())
        }
        Err(error) => {
            if let Ok(mut state) = lock_shared(shared) {
                state.stats.host_staging_budget_rejections =
                    state.stats.host_staging_budget_rejections.saturating_add(1);
                state.stats.last_error = Some(error.to_string());
            }
            Err(format!("reserve CUDA demand host staging {name}: {error}"))
        }
    }
}

fn release_host_staging(
    shared: &Arc<Mutex<CudaDynamicExpertShared>>,
    host_budget: &SharedMemoryBudget,
    name: &str,
) -> Result<u64, String> {
    match host_budget.release(name) {
        Ok(released) => {
            let mut state = lock_shared(shared)?;
            state.stats.host_staging_bytes_released_total = state
                .stats
                .host_staging_bytes_released_total
                .saturating_add(released);
            state.stats.host_staging_bytes_outstanding = state
                .stats
                .host_staging_bytes_outstanding
                .saturating_sub(released);
            Ok(released)
        }
        Err(error) => Err(format!("release CUDA demand host staging {name}: {error}")),
    }
}

struct ActiveCudaResource {
    resource_id: u64,
    resource_generation: u64,
    binding_generation: u64,
    tensor_name: String,
    layer: u32,
    expert: u32,
    slice_bytes: u64,
    reservation_id: u64,
    committed: bool,
    bound: bool,
    released: bool,
    registered: bool,
    owner: Option<GpuBuffer>,
    upload_stream_wait_ns: u64,
    host_staging_bytes: u64,
    transfer_path: String,
    provider_job_id: Option<u64>,
    callback_upload_id: Option<u64>,
}

struct PendingCudaRelease {
    resource_id: u64,
    slice_bytes: u64,
    reservation_id: u64,
    committed: bool,
    owner: GpuBuffer,
    completion: NativeStreamingReleaseCompletion,
    callback_upload_id: Option<u64>,
}

struct ActiveCudaWindow {
    token: ExpertWindowToken,
    selected_experts: Vec<u32>,
    unique_experts: Vec<u32>,
    bound_experts: Vec<u32>,
    n_expert_used: u32,
    n_tokens: u32,
    resources: Vec<ActiveCudaResource>,
    upload_reports: Vec<GpuExpertUploadReport>,
    transfer_path: String,
    provider_jobs_submitted: u64,
    provider_jobs_completed: u64,
    provider_bytes: u64,
    provider_staging_bytes: u64,
    provider_wait_ns: u64,
    provider_publication_ready: bool,
    adaptive_pending_limit: Option<u32>,
    adaptive_decision: Option<String>,
}

struct CudaDynamicExpertHandler {
    manager: Arc<ExpertCacheManager>,
    source: Arc<GgufDataSource>,
    host_budget: Arc<SharedMemoryBudget>,
    device_budget: Arc<DeviceMemoryBudget>,
    shared: Arc<Mutex<CudaDynamicExpertShared>>,
    tensors_by_layer: Arc<BTreeMap<u32, Vec<RoutedTensorMeta>>>,
    /// Transformer layers whose native tensors are on the GPU device. `None`
    /// means no placement filter (legacy/test handler used directly). CPU
    /// layers stay on native model storage and are reported as fallback.
    gpu_layers: Option<Arc<BTreeSet<u32>>>,
    provider_transfer_policy: Option<ProviderExpertTransferPolicy>,
    adaptive_residency_policy: Option<AdaptiveResidencyPolicy>,
    runtime: Arc<GpuRuntime>,
    device: forge_core::GpuDeviceId,
    provider_upload_cancellation: CudaDynamicExpertUploadCancellation,
    active: HashMap<u64, ActiveCudaWindow>,
    skipped_cpu_windows: HashMap<u64, u32>,
    binding_generation: u64,
    pending_releases: Vec<PendingCudaRelease>,
    /// Resources whose native unbind/register-release or owner finalization
    /// failed and could not yet be reconciled; retained for retry (and budget
    /// charges remain until native release is proven).
    pending_cleanup: Vec<ActiveCudaResource>,
    pipeline: Option<Arc<HybridPipelineCoordinator>>,
}

impl CudaDynamicExpertHandler {
    fn drain_pending_releases(&mut self) {
        if self.pending_releases.is_empty() {
            return;
        }
        let pending = std::mem::take(&mut self.pending_releases);
        let mut keep = Vec::new();
        let mut errors = Vec::new();
        for mut entry in pending {
            if !entry.completion.is_destroyed() {
                keep.push(entry);
                continue;
            }
            match finalize_pending_release(&self.shared, &self.device_budget, &mut entry) {
                Ok(()) => {}
                Err(error) => {
                    errors.push(error);
                    // Keep failed entries (and their owner buffers) tracked
                    // for retry rather than silently dropping budget metadata.
                    keep.push(entry);
                }
            }
        }
        self.pending_releases = keep;
        let pending_count = self.pending_releases.len() as u64;
        if let Ok(mut state) = lock_shared(&self.shared) {
            state.stats.pending_releases = pending_count;
            if !errors.is_empty() {
                state.stats.last_error = Some(errors.join("; "));
            }
        }
        if !errors.is_empty() {
            record_release_failure(&self.shared, errors.join("; "));
        }
    }

    /// Retry cleanup of resources that previously failed native unbind/release
    /// or owner finalization. Requires a live execution handle.
    fn retry_pending_cleanup(&mut self, execution: &mut GpuExpertDemandExecution<'_>) {
        if self.pending_cleanup.is_empty() {
            return;
        }
        let mut pending = std::mem::take(&mut self.pending_cleanup);
        let errors = self.cleanup_resources(execution, &mut pending);
        for resource in pending {
            if !resource.released {
                self.pending_cleanup.push(resource);
            }
        }
        if !errors.is_empty() {
            let combined = errors.join("; ");
            if let Ok(mut state) = lock_shared(&self.shared) {
                state.stats.last_error = Some(combined.clone());
            }
            record_release_failure(&self.shared, combined);
        }
    }

    fn release_active_resource(
        &mut self,
        execution: &mut GpuExpertDemandExecution<'_>,
        resource: &mut ActiveCudaResource,
    ) -> Result<(), String> {
        if resource.released {
            return Ok(());
        }
        if !resource.registered {
            let mut owner = resource.owner.take().ok_or_else(|| {
                format!(
                    "unregistered callback resource {} has no live owner",
                    resource.resource_id
                )
            })?;
            if let Err(error) = owner.release() {
                resource.owner = Some(owner);
                return Err(format!(
                    "release unregistered callback owner {}: {error}",
                    resource.resource_id
                ));
            }
            if resource.committed {
                self.device_budget
                    .finalize_release(resource.reservation_id)
                    .map_err(|error| format!("finalize device reservation: {error}"))?;
                if let Ok(mut state) = lock_shared(&self.shared) {
                    state.stats.device_bytes_released_total = state
                        .stats
                        .device_bytes_released_total
                        .saturating_add(resource.slice_bytes);
                    state.stats.device_bytes_outstanding = state
                        .stats
                        .device_bytes_outstanding
                        .saturating_sub(resource.slice_bytes);
                    state.stats.releases_finalized_total =
                        state.stats.releases_finalized_total.saturating_add(1);
                }
            } else {
                cancel_device_reservation(
                    &self.shared,
                    &self.device_budget,
                    resource.reservation_id,
                    resource.slice_bytes,
                )?;
            }
            resource.released = true;
            if let Ok(mut state) = lock_shared(&self.shared) {
                state.stats.resources_released_total =
                    state.stats.resources_released_total.saturating_add(1);
            }
            if let Some(upload_id) = resource.callback_upload_id {
                mark_callback_upload_terminal(&self.shared, upload_id, None, None)?;
            }
            return Ok(());
        }
        if resource.bound {
            return Err(format!(
                "callback expert resource {} ({} expert {}) is still bound; refusing per-resource unbind/release because expert tensor groups are only mutated through the provider atomic unbind_expert_group transaction",
                resource.resource_id, resource.tensor_name, resource.expert
            ));
        }
        let (outcome, completion) = execution
            .release_expert_buffer_with_completion(
                resource.resource_id,
                resource.resource_generation,
            )
            .map_err(|error| {
                format!(
                    "release callback expert resource {} ({} expert {}): {error}",
                    resource.resource_id, resource.tensor_name, resource.expert
                )
            })?;
        self.binding_generation = outcome.binding_generation;
        if completion.is_destroyed() {
            finalize_destroyed_resource(&self.shared, &self.device_budget, resource, &completion)?;
            resource.released = true;
        } else {
            let mark_result = if resource.committed {
                self.device_budget
                    .mark_pending_release(resource.reservation_id)
                    .map_err(|error| {
                        format!(
                            "mark pending device release for resource {}: {error}",
                            resource.resource_id
                        )
                    })
            } else {
                Ok(())
            };
            let owner = resource.owner.take().ok_or_else(|| {
                format!(
                    "deferred release resource {} has no live owner buffer",
                    resource.resource_id
                )
            })?;
            // Track the native completion and owner even if the budget
            // transition failed transiently: finalize_pending_release accepts
            // either committed or pending-release entries, so retrying can
            // reconcile without losing the allocation metadata.
            self.pending_releases.push(PendingCudaRelease {
                resource_id: resource.resource_id,
                slice_bytes: resource.slice_bytes,
                reservation_id: resource.reservation_id,
                committed: resource.committed,
                owner,
                completion,
                callback_upload_id: resource.callback_upload_id,
            });
            if let Some(upload_id) = resource.callback_upload_id {
                let _ = update_callback_upload_report(&self.shared, upload_id, |report, _| {
                    report.owner_thread_retirement_pending = true;
                    report.stage =
                        CudaDynamicExpertCallbackUploadStage::OwnerThreadRetirementPending;
                    report.shutdown_blocked = true;
                });
            }
            resource.released = true;
            if let Ok(mut state) = lock_shared(&self.shared) {
                state.stats.releases_deferred = state.stats.releases_deferred.saturating_add(1);
                state.stats.pending_releases = self.pending_releases.len() as u64;
            }
            if let Err(error) = mark_result {
                return Err(error);
            }
        }
        Ok(())
    }

    fn retain_unreleased_resources(&mut self, resources: &mut Vec<ActiveCudaResource>) {
        let taken = std::mem::take(resources);
        for resource in taken {
            if resource.released {
                resources.push(resource);
            } else {
                self.pending_cleanup.push(resource);
            }
        }
    }

    fn cleanup_resources(
        &mut self,
        execution: &mut GpuExpertDemandExecution<'_>,
        resources: &mut [ActiveCudaResource],
    ) -> Vec<String> {
        let mut errors = Vec::new();
        // Unbind each tensor's complete bound group with one provider atomic
        // group transaction (NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1)
        // before releasing individual unbound resources. Never reconstruct
        // group atomicity with per-resource unbind_expert_buffer calls.
        let mut bound_groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (index, resource) in resources.iter().enumerate() {
            if !resource.released && resource.registered && resource.bound {
                bound_groups
                    .entry(resource.tensor_name.clone())
                    .or_default()
                    .push(index);
            }
        }
        for (tensor_name, indices) in bound_groups.into_iter().rev() {
            let refs: Vec<NativeStreamingResourceRef> = indices
                .iter()
                .map(|index| {
                    let resource = &resources[*index];
                    NativeStreamingResourceRef::new(
                        resource.resource_id,
                        resource.resource_generation,
                    )
                })
                .collect();
            match execution.unbind_expert_group(&tensor_name, &refs, self.binding_generation) {
                Ok(outcome) => {
                    self.binding_generation = outcome.binding_generation;
                    for index in &indices {
                        let resource = &mut resources[*index];
                        resource.bound = false;
                        resource.binding_generation = outcome.binding_generation;
                    }
                    if let Ok(mut state) = lock_shared(&self.shared) {
                        state.stats.unbind_operations =
                            state.stats.unbind_operations.saturating_add(1);
                    }
                }
                Err(error) => {
                    errors.push(format!(
                        "unbind callback expert group {} ({} resource(s)): {error}",
                        tensor_name,
                        refs.len()
                    ));
                }
            }
        }
        for resource in resources.iter_mut().rev() {
            if resource.released {
                continue;
            }
            if resource.registered && resource.bound {
                errors.push(format!(
                    "callback expert resource {} ({} expert {}) retained after failed atomic group unbind",
                    resource.resource_id, resource.tensor_name, resource.expert
                ));
                continue;
            }
            if let Err(error) = self.release_active_resource(execution, resource) {
                errors.push(error);
                // Fall through: keep the resource tracked by the native
                // callback trampoline for automatic cleanup. Budget closure is
                // intentionally not faked when native release failed.
            } else if let Ok(mut state) = lock_shared(&self.shared) {
                state.stats.resources_released_total =
                    state.stats.resources_released_total.saturating_add(1);
            }
        }
        errors
    }
}

fn finalize_pending_release(
    shared: &Arc<Mutex<CudaDynamicExpertShared>>,
    device_budget: &DeviceMemoryBudget,
    entry: &mut PendingCudaRelease,
) -> Result<(), String> {
    let info = entry.owner.info().map_err(|error| {
        format!(
            "query deferred resource owner {}: {error}",
            entry.resource_id
        )
    })?;
    if info.view_count != 0 {
        return Err(format!(
            "deferred resource {} owner still has {} view(s)",
            entry.resource_id, info.view_count
        ));
    }
    // The budget transition to pending-release happened exactly once when the
    // deferred release was registered (or stays committed if that transition
    // failed and is retried here); finalize_release accepts both states.
    entry.owner.release().map_err(|error| {
        format!(
            "release deferred owner buffer for resource {}: {error}",
            entry.resource_id
        )
    })?;
    if entry.committed {
        device_budget
            .finalize_release(entry.reservation_id)
            .map_err(|error| {
                format!(
                    "finalize deferred device release for resource {}: {error}",
                    entry.resource_id
                )
            })?;
        let mut state = lock_shared(shared)?;
        state.stats.device_bytes_released_total = state
            .stats
            .device_bytes_released_total
            .saturating_add(entry.slice_bytes);
        state.stats.device_bytes_outstanding = state
            .stats
            .device_bytes_outstanding
            .saturating_sub(entry.slice_bytes);
        state.stats.releases_finalized_total =
            state.stats.releases_finalized_total.saturating_add(1);
    } else {
        cancel_device_reservation(
            shared,
            device_budget,
            entry.reservation_id,
            entry.slice_bytes,
        )?;
    }
    if let Some(upload_id) = entry.callback_upload_id {
        mark_callback_upload_terminal(shared, upload_id, None, None)?;
    }
    Ok(())
}

fn finalize_destroyed_resource(
    shared: &Arc<Mutex<CudaDynamicExpertShared>>,
    device_budget: &DeviceMemoryBudget,
    resource: &mut ActiveCudaResource,
    completion: &NativeStreamingReleaseCompletion,
) -> Result<(), String> {
    if !completion.is_destroyed() {
        return Err(format!(
            "callback expert resource {} completion is not destroyed",
            resource.resource_id
        ));
    }
    let owner = resource.owner.as_ref().ok_or_else(|| {
        format!(
            "callback expert resource {} has no owner buffer at destruction",
            resource.resource_id
        )
    })?;
    let info = owner.info().map_err(|error| {
        format!(
            "query owner buffer for resource {}: {error}",
            resource.resource_id
        )
    })?;
    if info.view_count != 0 {
        return Err(format!(
            "callback expert resource {} owner still has {} view(s) at destruction",
            resource.resource_id, info.view_count
        ));
    }
    if resource.committed {
        device_budget
            .mark_pending_release(resource.reservation_id)
            .map_err(|error| {
                format!(
                    "mark pending device release for resource {}: {error}",
                    resource.resource_id
                )
            })?;
    }
    let mut owner = resource.owner.take().ok_or_else(|| {
        format!(
            "callback expert resource {} owner disappeared",
            resource.resource_id
        )
    })?;
    if let Err(error) = owner.release() {
        resource.owner = Some(owner);
        return Err(format!(
            "strict owner release failed for resource {}: {error}",
            resource.resource_id
        ));
    }
    if resource.committed {
        device_budget
            .finalize_release(resource.reservation_id)
            .map_err(|error| {
                format!(
                    "finalize device release for resource {}: {error}",
                    resource.resource_id
                )
            })?;
        let mut state = lock_shared(shared)?;
        state.stats.device_bytes_released_total = state
            .stats
            .device_bytes_released_total
            .saturating_add(resource.slice_bytes);
        state.stats.device_bytes_outstanding = state
            .stats
            .device_bytes_outstanding
            .saturating_sub(resource.slice_bytes);
    } else {
        cancel_device_reservation(
            shared,
            device_budget,
            resource.reservation_id,
            resource.slice_bytes,
        )?;
    }
    if let Some(upload_id) = resource.callback_upload_id {
        mark_callback_upload_terminal(shared, upload_id, None, None)?;
    }
    Ok(())
}

fn choose_provider_effective_pending_limit(
    static_policy: &ProviderExpertTransferPolicy,
    adaptive: Option<&AdaptiveResidencyPolicy>,
    prepared_items: usize,
    max_slice_bytes: u64,
    shared: &Arc<Mutex<CudaDynamicExpertShared>>,
) -> (usize, Option<u32>, Option<String>) {
    let Some(adaptive) = adaptive.filter(|policy| policy.enabled) else {
        return (static_policy.max_pending_jobs, None, None);
    };
    let static_limit = static_policy.max_pending_jobs as u32;
    if prepared_items == 0 || max_slice_bytes == 0 {
        return (
            static_policy.max_pending_jobs,
            Some(static_limit),
            Some("hold: empty window or unknown slice geometry; static pending depth".to_string()),
        );
    }
    let staging_slots = static_policy.max_staging_bytes / max_slice_bytes;
    let item_cap = u32::try_from(prepared_items).unwrap_or(u32::MAX);
    let ceiling = adaptive
        .max_pending_expert_transfers
        .min(u32::try_from(staging_slots).unwrap_or(u32::MAX))
        .min(item_cap)
        .clamp(1, GPU_EXECUTION_ADAPTIVE_HARD_MAX_PENDING_EXPERT_TRANSFERS);
    let floor = adaptive.min_pending_expert_transfers.min(ceiling).max(1);
    let Ok(mut state) = shared.lock() else {
        return (
            static_policy.max_pending_jobs,
            Some(static_limit),
            Some("hold: adaptive state lock unavailable; static pending depth".to_string()),
        );
    };
    let previous = state
        .adaptive_effective_pending_limit
        .unwrap_or(static_limit)
        .clamp(floor, ceiling);
    let delta_blocking = state
        .stats
        .provider_async_blocking_drains
        .saturating_sub(state.adaptive_prev_blocking_drains);
    let delta_failed = state
        .stats
        .provider_async_failed_jobs
        .saturating_sub(state.adaptive_prev_failed_jobs);
    let delta_publication_failed = state
        .stats
        .provider_async_publication_failures
        .saturating_sub(state.adaptive_prev_publication_failures);
    let delta_reaped = state
        .stats
        .provider_async_reaped_completed_jobs
        .saturating_sub(state.adaptive_prev_reaped_completed_jobs);
    // Snapshot counters at the start of this window so the next decision
    // observes exactly the work/reaping/blocking performed by this window.
    state.adaptive_prev_blocking_drains = state.stats.provider_async_blocking_drains;
    state.adaptive_prev_failed_jobs = state.stats.provider_async_failed_jobs;
    state.adaptive_prev_publication_failures = state.stats.provider_async_publication_failures;
    state.adaptive_prev_reaped_completed_jobs = state.stats.provider_async_reaped_completed_jobs;
    let (next, reason) = if delta_blocking > 0 || delta_failed > 0 || delta_publication_failed > 0 {
        let next = (previous / 2).max(floor);
        let reason = if next < previous {
            format!(
                "shrink: blocking_drains_delta={delta_blocking} failed_jobs_delta={delta_failed} publication_failures_delta={delta_publication_failed}"
            )
        } else {
            format!(
                "hold: minimum pending depth after blocking_drains_delta={delta_blocking} failed_jobs_delta={delta_failed} publication_failures_delta={delta_publication_failed}"
            )
        };
        (next, reason)
    } else if previous < ceiling && delta_reaped > 0 {
        let next = previous.saturating_mul(2).min(ceiling);
        (
            next,
            format!("grow: reaped_completed_jobs_delta={delta_reaped} with no blocking/failure"),
        )
    } else if previous < ceiling {
        (
            previous,
            "hold: awaiting non-blocking completion-reaping evidence".to_string(),
        )
    } else {
        (
            previous,
            "hold: at window/staging/admitted ceiling".to_string(),
        )
    };
    state.adaptive_effective_pending_limit = Some(next);
    let stats = &mut state.stats;
    stats.provider_async_adaptive_residency_enabled = true;
    stats.provider_async_effective_pending_limit = u64::from(next);
    stats.provider_async_effective_pending_limit_min =
        if stats.provider_async_effective_pending_limit_min == 0 {
            u64::from(next)
        } else {
            stats
                .provider_async_effective_pending_limit_min
                .min(u64::from(next))
        };
    stats.provider_async_effective_pending_limit_max = stats
        .provider_async_effective_pending_limit_max
        .max(u64::from(next));
    stats.provider_async_adaptive_windows = stats.provider_async_adaptive_windows.saturating_add(1);
    if next > previous {
        stats.provider_async_adaptive_grow_steps =
            stats.provider_async_adaptive_grow_steps.saturating_add(1);
    } else if next < previous {
        stats.provider_async_adaptive_shrink_steps =
            stats.provider_async_adaptive_shrink_steps.saturating_add(1);
    }
    let decision = format!(
        "effective_pending_jobs={next} bounds={floor}..={ceiling} previous={previous} {reason}"
    );
    stats.provider_async_adaptive_last_decision = Some(decision.clone());
    drop(state);
    (next as usize, Some(next), Some(decision))
}

struct BuildSummary {
    upload_reports: Vec<GpuExpertUploadReport>,
    bound_experts: Vec<u32>,
    transfer_path: String,
    provider_jobs_submitted: u64,
    provider_jobs_completed: u64,
    provider_bytes: u64,
    provider_staging_bytes: u64,
    provider_wait_ns: u64,
    provider_publication_ready: bool,
    adaptive_pending_limit: Option<u32>,
    adaptive_decision: Option<String>,
}

impl CudaDynamicExpertHandler {
    fn build_window_resources(
        &mut self,
        execution: &mut GpuExpertDemandExecution<'_>,
        request: &ExpertDemandRequest,
        bound_expert_limit: Option<usize>,
        corrupt: bool,
        injected_after_bind: bool,
        injected_stale_binding: bool,
    ) -> Result<
        (
            ExpertWindowToken,
            ExpertWindowReport,
            Vec<ActiveCudaResource>,
            BuildSummary,
        ),
        String,
    > {
        if let Some(policy) = self.provider_transfer_policy {
            return self.build_window_resources_provider_async(
                execution,
                request,
                bound_expert_limit,
                corrupt,
                injected_after_bind,
                injected_stale_binding,
                policy,
            );
        }
        let tensors = self
            .tensors_by_layer
            .get(&request.layer)
            .cloned()
            .ok_or_else(|| format!("no routed expert tensors for layer {}", request.layer))?;
        if request.unique_experts.is_empty() {
            return Err(format!(
                "demand for layer {} selected no unique experts",
                request.layer
            ));
        }
        let n_expert = tensors
            .first()
            .map(|tensor| tensor.n_expert)
            .ok_or_else(|| format!("layer {} has no routed metadata", request.layer))?;
        for expert in &request.unique_experts {
            if *expert >= n_expert {
                return Err(format!(
                    "demand for layer {} selected expert {} outside n_expert {}",
                    request.layer, expert, n_expert
                ));
            }
        }
        let effective_limit = bound_expert_limit
            .unwrap_or(request.unique_experts.len())
            .min(request.unique_experts.len());
        if effective_limit == 0 {
            return Err(format!(
                "RAMforge CUDA demand policy bound zero experts for layer {}",
                request.layer
            ));
        }
        let bound_experts = request.unique_experts[..effective_limit].to_vec();
        let bound_set: BTreeSet<u32> = bound_experts.iter().copied().collect();

        let demand = ExpertDemand::new(
            request.layer,
            request.unique_experts.clone(),
            DemandProvenance::NativeRoutingObservation,
        )
        .with_source(format!(
            "callback-cuda-demand execution={} layer={} tokens={} selected={}",
            request.execution_generation,
            request.layer,
            request.n_tokens,
            request.selected_experts.len()
        ));
        let loaded = if self.manager.has_async_runtime() {
            self.manager
                .begin_expert_window_async_detailed(demand)
                .map(|load| (load.token, Some(load.completions)))
        } else {
            self.manager
                .begin_expert_window(&self.source, &self.host_budget, demand)
                .map(|token| (token, None))
        };
        let (token, _completions) = loaded.map_err(|error| {
            format!(
                "RAMforge CUDA demand cache window failed for layer {}: {error}",
                request.layer
            )
        })?;
        let cache_window = token.report.clone();
        let mut resources = Vec::new();
        let mut upload_reports = Vec::new();

        let device_index = execution.device().index();
        let corrupt_patterns: Option<BTreeMap<String, Vec<u8>>> = if corrupt {
            let unit = 0.5f32.to_ne_bytes();
            let mut patterns = BTreeMap::new();
            for tensor in &tensors {
                let len = usize::try_from(tensor.slice_bytes).map_err(|_| {
                    format!(
                        "corrupt pattern length {} exceeds usize for {}",
                        tensor.slice_bytes, tensor.name
                    )
                })?;
                let bytes = if tensor.dtype == DType::F32 {
                    let mut bytes = Vec::with_capacity(len);
                    while bytes.len() < len {
                        bytes.extend_from_slice(&unit);
                    }
                    bytes.truncate(len);
                    bytes
                } else {
                    // Zeroed quantized blocks keep scales/quants finite while
                    // changing the externally uploaded expert data.
                    vec![0u8; len]
                };
                patterns.insert(tensor.name.clone(), bytes);
            }
            Some(patterns)
        } else {
            None
        };

        let mut actual_bound_experts = Vec::new();
        let cleanup_result: Result<(), String> = (|| {
            for expert_id in token.experts.iter() {
                if !bound_set.contains(&expert_id.expert) {
                    continue;
                }
                actual_bound_experts.push(expert_id.expert);
                let segments = self
                    .manager
                    .resident_segments(&expert_id.weight_unit())
                    .map_err(|error| {
                        format!(
                            "read resident segments for layer {} expert {}: {error}",
                            request.layer, expert_id.expert
                        )
                    })?
                    .ok_or_else(|| {
                        format!(
                            "resident segments missing for layer {} expert {}",
                            request.layer, expert_id.expert
                        )
                    })?;
                let mut seen_tensors = BTreeSet::new();
                for segment in segments {
                    if !seen_tensors.insert(segment.tensor_name.clone()) {
                        return Err(format!(
                            "duplicate resident tensor segment {} for layer {} expert {}",
                            segment.tensor_name, request.layer, expert_id.expert
                        ));
                    }
                    let meta = tensors
                        .iter()
                        .find(|tensor| tensor.name == segment.tensor_name)
                        .ok_or_else(|| {
                            format!(
                                "resident segment tensor {} is not a routed tensor of layer {}",
                                segment.tensor_name, request.layer
                            )
                        })?;
                    if segment.bytes == 0 || segment.data.len() as u64 != segment.bytes {
                        return Err(format!(
                            "resident segment {} for expert {} has inconsistent length {} vs {}",
                            segment.tensor_name,
                            expert_id.expert,
                            segment.data.len(),
                            segment.bytes
                        ));
                    }
                    if segment.bytes != meta.slice_bytes {
                        return Err(format!(
                            "resident segment {} bytes {} mismatch routed metadata bytes {}",
                            segment.tensor_name, segment.bytes, meta.slice_bytes
                        ));
                    }
                    let slice_bytes = segment.bytes;
                    let resource_id = NEXT_CUDA_DEMAND_RESOURCE_ID.fetch_add(1, Ordering::Relaxed);
                    let resource_generation = 1u64;
                    let budget_name = format!(
                        "cuda_demand:gpu:{device_index}:resource:{resource_id}:{}:{}",
                        segment.tensor_name, expert_id.expert
                    );
                    let reservation_id = reserve_device_budget(
                        &self.shared,
                        &self.device_budget,
                        &budget_name,
                        slice_bytes,
                    )?;
                    let staging_name = format!("cuda_demand:staging:resource:{resource_id}");
                    if let Err(error) = reserve_host_staging(
                        &self.shared,
                        &self.host_budget,
                        &staging_name,
                        slice_bytes,
                    ) {
                        let _ = cancel_device_reservation(
                            &self.shared,
                            &self.device_budget,
                            reservation_id,
                            slice_bytes,
                        );
                        return Err(error);
                    }

                    let mut owner = match execution.allocate_device_buffer(slice_bytes) {
                        Ok(owner) => owner,
                        Err(error) => {
                            let _ = release_host_staging(
                                &self.shared,
                                &self.host_budget,
                                &staging_name,
                            );
                            let _ = cancel_device_reservation(
                                &self.shared,
                                &self.device_budget,
                                reservation_id,
                                slice_bytes,
                            );
                            return Err(format!(
                                "callback allocate device buffer for {} expert {}: {error}",
                                segment.tensor_name, expert_id.expert
                            ));
                        }
                    };
                    let upload_bytes: &[u8] = if let Some(patterns) = corrupt_patterns.as_ref() {
                        patterns
                            .get(&segment.tensor_name)
                            .map(Vec::as_slice)
                            .ok_or_else(|| {
                                format!(
                                    "missing corrupt pattern for resident segment {}",
                                    segment.tensor_name
                                )
                            })?
                    } else {
                        &segment.data
                    };
                    let upload_id = begin_callback_upload_report(
                        &self.shared,
                        token.window_id,
                        meta.layer,
                        &meta.name,
                        expert_id.expert,
                        slice_bytes,
                    )?;
                    update_callback_upload_report(&self.shared, upload_id, |report, _| {
                        report.stage = CudaDynamicExpertCallbackUploadStage::SubmissionNotStarted;
                    })?;
                    let upload_result = execution.upload_host_bytes(&owner, 0, upload_bytes);
                    let staging_release_result =
                        release_host_staging(&self.shared, &self.host_budget, &staging_name);
                    let upload = match upload_result {
                        Ok(upload) => upload,
                        Err(error) => {
                            let _ = owner.release();
                            let _ = cancel_device_reservation(
                                &self.shared,
                                &self.device_budget,
                                reservation_id,
                                slice_bytes,
                            );
                            let _ = staging_release_result;
                            if let Ok(mut state) = lock_shared(&self.shared) {
                                state.stats.upload_validation_failures =
                                    state.stats.upload_validation_failures.saturating_add(1);
                            }
                            let message = format!(
                                "callback upload host bytes for {} expert {}: {error}",
                                segment.tensor_name, expert_id.expert
                            );
                            mark_callback_upload_terminal(
                                &self.shared,
                                upload_id,
                                Some(message.clone()),
                                None,
                            )?;
                            return Err(message);
                        }
                    };
                    if let Err(error) = staging_release_result {
                        let _ = owner.release();
                        let _ = cancel_device_reservation(
                            &self.shared,
                            &self.device_budget,
                            reservation_id,
                            slice_bytes,
                        );
                        mark_callback_upload_terminal(
                            &self.shared,
                            upload_id,
                            Some(error.clone()),
                            None,
                        )?;
                        return Err(error);
                    }
                    if upload.contract_version != CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION
                        || upload.device != execution.device()
                        || upload.offset != 0
                        || upload.byte_length != slice_bytes
                        || upload.host_staging_bytes != slice_bytes
                    {
                        let _ = owner.release();
                        let _ = cancel_device_reservation(
                            &self.shared,
                            &self.device_budget,
                            reservation_id,
                            slice_bytes,
                        );
                        if let Ok(mut state) = lock_shared(&self.shared) {
                            state.stats.upload_validation_failures =
                                state.stats.upload_validation_failures.saturating_add(1);
                        }
                        let message = format!(
                            "callback upload report mismatch for {} expert {}: {:?}",
                            segment.tensor_name, expert_id.expert, upload
                        );
                        mark_callback_upload_terminal(
                            &self.shared,
                            upload_id,
                            Some(message.clone()),
                            None,
                        )?;
                        return Err(message);
                    }
                    update_callback_upload_report(&self.shared, upload_id, |report, stats| {
                        report.submission_not_started = false;
                        report.upload_submitted = true;
                        report.completion_observed = true;
                        report.stage = CudaDynamicExpertCallbackUploadStage::CompletionObserved;
                        stats.callback_upload_submitted_total =
                            stats.callback_upload_submitted_total.saturating_add(1);
                        stats.callback_upload_completion_observed_jobs = stats
                            .callback_upload_completion_observed_jobs
                            .saturating_add(1);
                    })?;
                    upload_reports.push(upload);
                    let view = match owner.device_view(0, slice_bytes, GpuMemoryAccess::ReadOnly) {
                        Ok(view) => view,
                        Err(error) => {
                            let _ = owner.release();
                            let _ = cancel_device_reservation(
                                &self.shared,
                                &self.device_budget,
                                reservation_id,
                                slice_bytes,
                            );
                            let message = format!(
                                "callback device view for {} expert {}: {error}",
                                segment.tensor_name, expert_id.expert
                            );
                            mark_callback_upload_terminal(
                                &self.shared,
                                upload_id,
                                Some(message.clone()),
                                None,
                            )?;
                            return Err(message);
                        }
                    };
                    let descriptor = GpuExpertBufferDescriptor::new(
                        resource_id,
                        resource_generation,
                        &meta.name,
                        meta.layer,
                        expert_id.expert,
                        meta.n_expert,
                        meta.dtype,
                        meta.shape,
                    );
                    let observation = match execution.register_expert_buffer(view, descriptor) {
                        Ok(observation) => observation,
                        Err(error) => {
                            let _ = owner.release();
                            let _ = cancel_device_reservation(
                                &self.shared,
                                &self.device_budget,
                                reservation_id,
                                slice_bytes,
                            );
                            let message = format!(
                                "callback register external CUDA expert {} expert {}: {error}",
                                segment.tensor_name, expert_id.expert
                            );
                            mark_callback_upload_terminal(
                                &self.shared,
                                upload_id,
                                Some(message.clone()),
                                None,
                            )?;
                            return Err(message);
                        }
                    };
                    let pending = ActiveCudaResource {
                        resource_id,
                        resource_generation,
                        binding_generation: 0,
                        tensor_name: meta.name.clone(),
                        layer: meta.layer,
                        expert: expert_id.expert,
                        slice_bytes,
                        reservation_id,
                        committed: false,
                        bound: false,
                        released: false,
                        registered: true,
                        owner: Some(owner),
                        upload_stream_wait_ns: upload.stream_wait_ns,
                        host_staging_bytes: upload.host_staging_bytes,
                        transfer_path: "synchronous_forge_demand_upload".to_string(),
                        provider_job_id: None,
                        callback_upload_id: Some(upload_id),
                    };
                    let observation_error = if observation.kind
                        != forge_core::StreamingResourceKind::Expert
                        || observation.placement != NativeStreamingPlacement::ExternalDevice
                        || observation.device != Some(execution.device())
                        || !observation.immutable
                        || observation.byte_size != slice_bytes
                        || observation.copied_bytes != 0
                        || !observation.direct_pointer_binding_verified
                        || observation.tensor_name.as_deref() != Some(meta.name.as_str())
                        || observation.expert != Some(expert_id.expert)
                        || observation.layer != Some(meta.layer)
                    {
                        Some(format!(
                            "native observation mismatch for resource {}: kind={:?} placement={:?} device={:?} immutable={} bytes={} copied={} direct={}",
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
                    resources.push(pending);
                    if let Ok(mut state) = lock_shared(&self.shared) {
                        state.stats.callback_resources_registered =
                            state.stats.callback_resources_registered.saturating_add(1);
                        state.stats.callback_uploads =
                            state.stats.callback_uploads.saturating_add(1);
                        state.stats.upload_bytes_total = state
                            .stats
                            .upload_bytes_total
                            .saturating_add(upload.byte_length);
                        state.stats.upload_host_staging_bytes_total = state
                            .stats
                            .upload_host_staging_bytes_total
                            .saturating_add(upload.host_staging_bytes);
                        state.stats.upload_stream_wait_ns_total = state
                            .stats
                            .upload_stream_wait_ns_total
                            .saturating_add(upload.stream_wait_ns);
                    }
                    if let Some(error) = observation_error {
                        return Err(error);
                    }
                    commit_device_reservation(
                        &self.shared,
                        &self.device_budget,
                        reservation_id,
                        slice_bytes,
                    )?;
                    if let Some(last) = resources.last_mut() {
                        last.committed = true;
                    }
                }
                let expected_tensors: BTreeSet<&str> =
                    tensors.iter().map(|tensor| tensor.name.as_str()).collect();
                let seen_refs: BTreeSet<&str> = seen_tensors.iter().map(String::as_str).collect();
                if expected_tensors != seen_refs {
                    return Err(format!(
                        "resident segments for layer {} expert {} cover {:?}, expected {:?}",
                        request.layer, expert_id.expert, seen_refs, expected_tensors
                    ));
                }
            }

            // Atomically bind each tensor group for this callback window.
            for (tensor_index, meta) in tensors.iter().enumerate() {
                let refs: Vec<NativeStreamingResourceRef> = resources
                    .iter()
                    .filter(|resource| resource.tensor_name == meta.name)
                    .map(|resource| {
                        NativeStreamingResourceRef::new(
                            resource.resource_id,
                            resource.resource_generation,
                        )
                    })
                    .collect();
                if refs.is_empty() {
                    continue;
                }
                let expected = if injected_stale_binding && tensor_index == 0 {
                    self.binding_generation.wrapping_add(7)
                } else {
                    self.binding_generation
                };
                match execution.bind_expert_group(&meta.name, &refs, expected) {
                    Ok(outcome) => {
                        self.binding_generation = outcome.binding_generation;
                        if outcome.copied_bytes != 0 {
                            return Err(format!(
                                "bind_expert_group returned nonzero copied_bytes {} for {}",
                                outcome.copied_bytes, meta.name
                            ));
                        }
                        for resource in resources
                            .iter_mut()
                            .filter(|resource| resource.tensor_name == meta.name)
                        {
                            resource.bound = true;
                            resource.binding_generation = outcome.binding_generation;
                        }
                        if let Ok(mut state) = lock_shared(&self.shared) {
                            state.stats.binding_operations =
                                state.stats.binding_operations.saturating_add(1);
                        }
                    }
                    Err(error) => {
                        if injected_stale_binding && tensor_index == 0 {
                            if let Ok(mut state) = lock_shared(&self.shared) {
                                state.stats.stale_binding_rejections =
                                    state.stats.stale_binding_rejections.saturating_add(1);
                            }
                        }
                        return Err(format!(
                            "callback bind external CUDA expert group {} layer {}: {error}",
                            meta.name, request.layer
                        ));
                    }
                }
                if injected_after_bind && tensor_index == 0 {
                    return Err(format!(
                        "injected RAMforge CUDA dynamic expert failure after binding at layer {}",
                        request.layer
                    ));
                }
            }
            Ok(())
        })();

        if let Err(error) = cleanup_result {
            let mut errors = vec![error];
            errors.extend(self.cleanup_resources(execution, &mut resources));
            if let Err(cancel_error) = self.manager.cancel_expert_window(&self.host_budget, token) {
                errors.push(format!("rollback CUDA cache window: {cancel_error}"));
            }
            return Err(errors.join("; "));
        }
        let summary = BuildSummary {
            upload_reports,
            bound_experts: actual_bound_experts,
            transfer_path: "synchronous_forge_demand_upload".to_string(),
            provider_jobs_submitted: 0,
            provider_jobs_completed: 0,
            provider_bytes: 0,
            provider_staging_bytes: 0,
            provider_wait_ns: 0,
            provider_publication_ready: true,
            adaptive_pending_limit: None,
            adaptive_decision: None,
        };
        Ok((token, cache_window, resources, summary))
    }
}

#[derive(Debug, Default)]
struct ProviderWindowTotals {
    jobs_submitted: u64,
    jobs_completed: u64,
    bytes: u64,
    staging_bytes: u64,
    wait_ns: u64,
}

#[allow(clippy::too_many_arguments)]
fn release_callback_upload_resources(
    shared: &Arc<Mutex<CudaDynamicExpertShared>>,
    host_budget: &SharedMemoryBudget,
    device_budget: &DeviceMemoryBudget,
    upload_id: u64,
    byte_length: u64,
    staging_name: &str,
    reservation_id: u64,
    staging_buffer: &mut Option<GpuBuffer>,
    target_owner: &mut Option<GpuBuffer>,
    host_staging_outstanding: &mut bool,
    device_reservation_outstanding: &mut bool,
) -> Result<(), String> {
    if let Some(mut staging) = staging_buffer.take() {
        if let Err(error) = staging.release() {
            *staging_buffer = Some(staging);
            return Err(format!(
                "release callback upload {upload_id} staging buffer: {error}"
            ));
        }
    }
    if *host_staging_outstanding {
        let released = release_host_staging(shared, host_budget, staging_name)?;
        *host_staging_outstanding = false;
        let mut state = lock_shared(shared)?;
        state.stats.provider_async_staging_bytes_outstanding = state
            .stats
            .provider_async_staging_bytes_outstanding
            .saturating_sub(released);
        refresh_callback_upload_stats(&mut state);
    }
    if let Some(mut owner) = target_owner.take() {
        let release_result = match owner.info() {
            Ok(info) if info.view_count == 0 => owner.release().map_err(|error| {
                format!("release callback upload {upload_id} destination owner: {error}")
            }),
            Ok(info) => Err(format!(
                "callback upload {upload_id} destination owner still has {} view(s)",
                info.view_count
            )),
            Err(error) => Err(format!(
                "observe callback upload {upload_id} destination owner: {error}"
            )),
        };
        if let Err(error) = release_result {
            *target_owner = Some(owner);
            return Err(error);
        }
    }
    if *device_reservation_outstanding {
        match cancel_device_reservation(shared, device_budget, reservation_id, byte_length) {
            Ok(()) => *device_reservation_outstanding = false,
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

struct PreparedSegment {
    meta: RoutedTensorMeta,
    expert: u32,
    data: Vec<u8>,
}

struct RawPendingProviderUpload {
    upload_id: u64,
    identity: GpuExpertTransferJobId,
    job: Option<GpuExpertTransferJob>,
    staging: Option<GpuBuffer>,
    staging_name: String,
    device: forge_core::GpuDeviceId,
    offset: u64,
    byte_length: u64,
}

impl RawPendingProviderUpload {
    fn query(&mut self) -> Result<GpuExpertTransferState, forge_core::GpuError> {
        self.job
            .as_mut()
            .ok_or_else(|| {
                forge_core::GpuError::InvalidState(
                    "pending callback provider upload has no live job".to_string(),
                )
            })?
            .query()
    }
}

#[allow(clippy::too_many_arguments)]
impl CudaDynamicExpertHandler {
    fn retain_failed_provider_upload(
        &mut self,
        resource: &mut ActiveCudaResource,
        upload: &mut RawPendingProviderUpload,
        staging_outstanding: &mut u64,
        message: String,
    ) -> Result<(), String> {
        let _ = upload.job.take();
        let identity = upload.identity;
        let upload_id = upload.upload_id;
        let entry = PendingCallbackUpload {
            upload_id,
            provider_identity: Some(identity),
            device: upload.device,
            offset: upload.offset,
            byte_length: upload.byte_length,
            staging_buffer: upload.staging.take(),
            target_owner: resource.owner.take(),
            staging_name: upload.staging_name.clone(),
            reservation_id: resource.reservation_id,
            device_reservation_outstanding: true,
            host_staging_outstanding: true,
            failed_retained: true,
            failed_counted: true,
            completion_counted: false,
            abandoned: false,
            error: Some(message.clone()),
        };
        {
            let mut state = lock_shared(&self.shared)?;
            state.pending_callback_uploads.push(entry);
            state.stats.provider_async_failed_jobs =
                state.stats.provider_async_failed_jobs.saturating_add(1);
            state.stats.provider_async_publication_failures = state
                .stats
                .provider_async_publication_failures
                .saturating_add(1);
            refresh_callback_upload_stats(&mut state);
        }
        *staging_outstanding = staging_outstanding.saturating_sub(resource.slice_bytes);
        resource.released = true;
        mark_callback_upload_failed_retained(&self.shared, upload_id, Some(message.clone()))?;
        Err(message)
    }

    fn retain_failed_submission_upload(
        &mut self,
        resource_id: u64,
        upload_id: u64,
        item: &PreparedSegment,
        staging: GpuBuffer,
        owner: GpuBuffer,
        staging_name: String,
        reservation_id: u64,
        message: String,
    ) -> Result<(), String> {
        let _ = resource_id;
        let entry = PendingCallbackUpload {
            upload_id,
            provider_identity: None,
            device: self.device,
            offset: 0,
            byte_length: item.meta.slice_bytes,
            staging_buffer: Some(staging),
            target_owner: Some(owner),
            staging_name,
            reservation_id,
            device_reservation_outstanding: true,
            host_staging_outstanding: true,
            failed_retained: true,
            failed_counted: true,
            completion_counted: false,
            abandoned: false,
            error: Some(message.clone()),
        };
        {
            let mut state = lock_shared(&self.shared)?;
            state.pending_callback_uploads.push(entry);
            state.stats.provider_async_failed_jobs =
                state.stats.provider_async_failed_jobs.saturating_add(1);
            state.stats.provider_async_publication_failures = state
                .stats
                .provider_async_publication_failures
                .saturating_add(1);
            refresh_callback_upload_stats(&mut state);
        }
        mark_callback_upload_failed_retained(&self.shared, upload_id, Some(message.clone()))?;
        Err(message)
    }

    fn abandon_pending_provider_upload(
        &mut self,
        resource: &mut ActiveCudaResource,
        mut upload: RawPendingProviderUpload,
        staging_outstanding: &mut u64,
        cancellation_outcome: Option<CudaCancellationOutcome>,
        message: String,
    ) -> Result<(), String> {
        let upload_id = upload.upload_id;
        let identity = upload.identity;
        let Some(job) = upload.job.take() else {
            return self.retain_failed_provider_upload(
                resource,
                &mut upload,
                staging_outstanding,
                message,
            );
        };
        let outcome = match job.abandon() {
            Ok(outcome) => outcome,
            Err(error) => {
                let failed = format!(
                    "abandon pending provider callback upload {upload_id} failed: {error}; {message}"
                );
                return self.retain_failed_provider_upload(
                    resource,
                    &mut upload,
                    staging_outstanding,
                    failed,
                );
            }
        };
        match outcome {
            GpuCancellationOutcome::AbandonedPendingCompletion => {
                let entry = PendingCallbackUpload {
                    upload_id,
                    provider_identity: Some(identity),
                    device: upload.device,
                    offset: upload.offset,
                    byte_length: upload.byte_length,
                    staging_buffer: upload.staging.take(),
                    target_owner: resource.owner.take(),
                    staging_name: upload.staging_name.clone(),
                    reservation_id: resource.reservation_id,
                    device_reservation_outstanding: true,
                    host_staging_outstanding: true,
                    failed_retained: false,
                    failed_counted: false,
                    completion_counted: false,
                    abandoned: true,
                    error: None,
                };
                {
                    let mut state = lock_shared(&self.shared)?;
                    state.pending_callback_uploads.push(entry);
                    refresh_callback_upload_stats(&mut state);
                }
                *staging_outstanding = staging_outstanding.saturating_sub(upload.byte_length);
                resource.released = true;
                update_callback_upload_report(&self.shared, upload_id, |report, stats| {
                    report.abandoned = true;
                    report.abandoned_retained = true;
                    report.owner_thread_retirement_pending = true;
                    report.shutdown_blocked = true;
                    report.stage = CudaDynamicExpertCallbackUploadStage::AbandonedRetained;
                    if let Some(outcome) = cancellation_outcome {
                        report.cancellation_outcome = Some(outcome);
                    }
                    stats.callback_upload_abandoned_retained_jobs =
                        stats.callback_upload_abandoned_retained_jobs.max(1);
                })?;
                Err(message)
            }
            GpuCancellationOutcome::CompletedBeforeCancellation => {
                let mut staging = upload.staging.take();
                let mut target_owner = resource.owner.take();
                let mut host_staging_outstanding = true;
                let mut device_reservation_outstanding = true;
                let release = release_callback_upload_resources(
                    &self.shared,
                    &self.host_budget,
                    &self.device_budget,
                    upload_id,
                    upload.byte_length,
                    &upload.staging_name,
                    resource.reservation_id,
                    &mut staging,
                    &mut target_owner,
                    &mut host_staging_outstanding,
                    &mut device_reservation_outstanding,
                );
                if let Err(error) = release {
                    let entry = PendingCallbackUpload {
                        upload_id,
                        provider_identity: Some(identity),
                        device: upload.device,
                        offset: upload.offset,
                        byte_length: upload.byte_length,
                        staging_buffer: staging,
                        target_owner,
                        staging_name: upload.staging_name.clone(),
                        reservation_id: resource.reservation_id,
                        device_reservation_outstanding,
                        host_staging_outstanding,
                        failed_retained: false,
                        failed_counted: false,
                        completion_counted: false,
                        abandoned: true,
                        error: Some(error.clone()),
                    };
                    {
                        let mut state = lock_shared(&self.shared)?;
                        state.pending_callback_uploads.push(entry);
                        refresh_callback_upload_stats(&mut state);
                    }
                    *staging_outstanding = staging_outstanding.saturating_sub(upload.byte_length);
                    resource.released = true;
                    update_callback_upload_report(&self.shared, upload_id, |report, _| {
                        report.abandoned = true;
                        report.abandoned_retained = true;
                        report.owner_thread_retirement_pending = true;
                        report.shutdown_blocked = true;
                        report.terminal_error = Some(error.clone());
                        report.stage =
                            CudaDynamicExpertCallbackUploadStage::OwnerThreadRetirementPending;
                    })?;
                    return Err(format!("{message}; cleanup pending: {error}"));
                }
                *staging_outstanding = staging_outstanding.saturating_sub(upload.byte_length);
                resource.released = true;
                {
                    let mut state = lock_shared(&self.shared)?;
                    state.stats.provider_async_completed_jobs =
                        state.stats.provider_async_completed_jobs.saturating_add(1);
                    state.stats.provider_async_completed_bytes = state
                        .stats
                        .provider_async_completed_bytes
                        .saturating_add(upload.byte_length);
                    state.stats.callback_upload_completion_observed_jobs = state
                        .stats
                        .callback_upload_completion_observed_jobs
                        .saturating_add(1);
                    state
                        .stats
                        .callback_upload_completed_before_cancellation_total = state
                        .stats
                        .callback_upload_completed_before_cancellation_total
                        .saturating_add(1);
                    refresh_callback_upload_stats(&mut state);
                }
                let completion_outcome = Some(CudaCancellationOutcome::CompletedBeforeCancellation);
                update_callback_upload_report(&self.shared, upload_id, |report, _| {
                    report.completion_observed = true;
                    report.cancellation_outcome = completion_outcome;
                })?;
                mark_callback_upload_terminal(
                    &self.shared,
                    upload_id,
                    Some(message.clone()),
                    completion_outcome,
                )?;
                Err(message)
            }
            GpuCancellationOutcome::FailedRetained => {
                let failed = format!("{message}; provider callback upload failed-retained");
                mark_callback_upload_failed_retained(
                    &self.shared,
                    upload_id,
                    Some(failed.clone()),
                )?;
                self.retain_failed_provider_upload(
                    resource,
                    &mut upload,
                    staging_outstanding,
                    failed,
                )
            }
            other => {
                let failed = format!(
                    "{message}; unexpected provider abandonment outcome {}",
                    CudaCancellationOutcome::from(other).label()
                );
                self.retain_failed_provider_upload(
                    resource,
                    &mut upload,
                    staging_outstanding,
                    failed,
                )
            }
        }
    }

    fn complete_provider_upload(
        &mut self,
        execution: &mut GpuExpertDemandExecution<'_>,
        resource: &mut ActiveCudaResource,
        mut upload: RawPendingProviderUpload,
        staging_outstanding: &mut u64,
    ) -> Result<(), String> {
        let upload_id = upload.upload_id;
        if execution.device() != upload.device || upload.device != self.device {
            let message = format!(
                "provider callback upload {upload_id} device changed: execution={:?} upload={:?} bridge={:?}",
                execution.device(),
                upload.device,
                self.device
            );
            return self.retain_failed_provider_upload(
                resource,
                &mut upload,
                staging_outstanding,
                message,
            );
        }
        let mut cancel_recorded = false;
        loop {
            if !cancel_recorded && self.provider_upload_cancellation.is_requested() {
                let job = upload.job.as_mut().expect("pending upload job");
                let raw_outcome = match job.request_cancel() {
                    Ok(outcome) => outcome,
                    Err(error) => {
                        let message = format!(
                            "provider callback upload {upload_id} cancellation poll failed: {error}"
                        );
                        return self.retain_failed_provider_upload(
                            resource,
                            &mut upload,
                            staging_outstanding,
                            message,
                        );
                    }
                };
                let mirror = CudaCancellationOutcome::from(raw_outcome);
                if !cancel_recorded {
                    cancel_recorded = true;
                    update_callback_upload_report(&self.shared, upload_id, |report, stats| {
                        report.cancellation_requested = true;
                        report.cancellation_outcome = Some(mirror);
                        report.stage = CudaDynamicExpertCallbackUploadStage::CancellationRequested;
                        stats.callback_upload_cancellation_requested_total = stats
                            .callback_upload_cancellation_requested_total
                            .saturating_add(1);
                    })?;
                }
                match raw_outcome {
                    GpuCancellationOutcome::CancellationRequestedNotInterruptible => {
                        update_callback_upload_report(&self.shared, upload_id, |report, stats| {
                            report.non_interruptible_pending = true;
                            report.stage =
                                CudaDynamicExpertCallbackUploadStage::NonInterruptibleUploadPending;
                            stats.callback_upload_non_interruptible_pending_total = stats
                                .callback_upload_non_interruptible_pending_total
                                .saturating_add(1);
                        })?;
                        return self.abandon_pending_provider_upload(
                            resource,
                            upload,
                            staging_outstanding,
                            Some(mirror),
                            format!(
                                "provider callback upload {upload_id} cancellation requested while pending; native copy is non-interruptible, abandoned callback waiting and retained staging/destination/budget for owner-thread drain"
                            ),
                        );
                    }
                    GpuCancellationOutcome::CompletedBeforeCancellation => {
                        update_callback_upload_report(&self.shared, upload_id, |_, stats| {
                            stats.callback_upload_completed_before_cancellation_total = stats
                                .callback_upload_completed_before_cancellation_total
                                .saturating_add(1);
                        })?;
                    }
                    GpuCancellationOutcome::FailedRetained => {
                        let message = format!(
                            "provider callback upload {upload_id} failed-retained before cancellation could complete"
                        );
                        return self.retain_failed_provider_upload(
                            resource,
                            &mut upload,
                            staging_outstanding,
                            message,
                        );
                    }
                    other => {
                        let message = format!(
                            "provider callback upload {upload_id} returned unexpected cancellation outcome {}",
                            CudaCancellationOutcome::from(other).label()
                        );
                        return self.retain_failed_provider_upload(
                            resource,
                            &mut upload,
                            staging_outstanding,
                            message,
                        );
                    }
                }
            }
            let job = upload.job.as_mut().expect("pending upload job");
            match job.wait_timeout(Duration::from_millis(1)) {
                Ok(GpuExpertTransferState::Completed) => break,
                Ok(GpuExpertTransferState::Pending) => continue,
                Ok(GpuExpertTransferState::FailedRetained) => {
                    let message = format!(
                        "provider callback upload {upload_id} wait returned failed-retained"
                    );
                    return self.retain_failed_provider_upload(
                        resource,
                        &mut upload,
                        staging_outstanding,
                        message,
                    );
                }
                Err(forge_core::GpuError::NotReady(_)) => continue,
                Err(error) => {
                    let message =
                        format!("provider callback upload {upload_id} wait failed: {error}");
                    return self.retain_failed_provider_upload(
                        resource,
                        &mut upload,
                        staging_outstanding,
                        message,
                    );
                }
            }
        }
        let snapshot = {
            let job = upload.job.as_mut().expect("pending upload job");
            if let Err(error) = job.wait() {
                let message = format!(
                    "provider callback upload {upload_id} completion proof failed: {error}"
                );
                return self.retain_failed_provider_upload(
                    resource,
                    &mut upload,
                    staging_outstanding,
                    message,
                );
            }
            job.snapshot().clone()
        };
        if snapshot.state != GpuExpertTransferState::Completed
            || snapshot.contract_version != forge_core::GPU_EXPERT_TRANSFER_CONTRACT_VERSION
            || snapshot.job_id != upload.identity
            || snapshot.device != upload.device
            || snapshot.destination_offset != upload.offset
            || snapshot.byte_length != upload.byte_length
            || snapshot.completed_bytes != upload.byte_length
            || snapshot.failed_bytes != 0
            || snapshot.unknown_bytes != 0
            || snapshot.inflight_bytes != 0
            || snapshot.source_retained
            || snapshot.destination_retained
            || !snapshot.retentions_released
        {
            let message = format!(
                "provider callback upload {upload_id} completion invariants failed: state={:?} bytes={}/{} completed={} failed={} unknown={} inflight={} source_retained={} destination_retained={} retentions_released={}",
                snapshot.state,
                snapshot.byte_length,
                upload.byte_length,
                snapshot.completed_bytes,
                snapshot.failed_bytes,
                snapshot.unknown_bytes,
                snapshot.inflight_bytes,
                snapshot.source_retained,
                snapshot.destination_retained,
                snapshot.retentions_released
            );
            return self.retain_failed_provider_upload(
                resource,
                &mut upload,
                staging_outstanding,
                message,
            );
        }
        if let Some(mut staging) = upload.staging.take() {
            if let Err(error) = staging.release() {
                upload.staging = Some(staging);
                let message =
                    format!("release callback upload {upload_id} staging buffer: {error}");
                return self.retain_failed_provider_upload(
                    resource,
                    &mut upload,
                    staging_outstanding,
                    message,
                );
            }
        }
        if let Err(error) =
            release_host_staging(&self.shared, &self.host_budget, &upload.staging_name)
        {
            return self.retain_failed_provider_upload(
                resource,
                &mut upload,
                staging_outstanding,
                error,
            );
        }
        *staging_outstanding = staging_outstanding.saturating_sub(upload.byte_length);
        {
            let mut state = lock_shared(&self.shared)?;
            state.stats.provider_async_completed_jobs =
                state.stats.provider_async_completed_jobs.saturating_add(1);
            state.stats.provider_async_completed_bytes = state
                .stats
                .provider_async_completed_bytes
                .saturating_add(upload.byte_length);
            state.stats.callback_upload_completion_observed_jobs = state
                .stats
                .callback_upload_completion_observed_jobs
                .saturating_add(1);
            state.stats.provider_async_staging_bytes_outstanding = state
                .stats
                .provider_async_staging_bytes_outstanding
                .saturating_sub(upload.byte_length);
            refresh_callback_upload_stats(&mut state);
        }
        update_callback_upload_report(&self.shared, upload_id, |report, _| {
            report.completion_observed = true;
            report.stage = CudaDynamicExpertCallbackUploadStage::CompletionObserved;
        })?;
        resource.upload_stream_wait_ns = snapshot.wait_ns;
        resource.host_staging_bytes = snapshot.byte_length;
        resource.provider_job_id = Some(upload.identity.job_id);
        resource.callback_upload_id = Some(upload_id);
        upload.job.take();
        Ok(())
    }

    fn build_window_resources_provider_async(
        &mut self,
        execution: &mut GpuExpertDemandExecution<'_>,
        request: &ExpertDemandRequest,
        bound_expert_limit: Option<usize>,
        corrupt: bool,
        injected_after_bind: bool,
        injected_stale_binding: bool,
        policy: ProviderExpertTransferPolicy,
    ) -> Result<
        (
            ExpertWindowToken,
            ExpertWindowReport,
            Vec<ActiveCudaResource>,
            BuildSummary,
        ),
        String,
    > {
        policy.validate().map_err(|error| error.to_string())?;
        let tensors = self
            .tensors_by_layer
            .get(&request.layer)
            .cloned()
            .ok_or_else(|| format!("no routed expert tensors for layer {}", request.layer))?;
        if request.unique_experts.is_empty() {
            return Err(format!(
                "demand for layer {} selected no unique experts",
                request.layer
            ));
        }
        let n_expert = tensors
            .first()
            .map(|tensor| tensor.n_expert)
            .ok_or_else(|| format!("layer {} has no routed metadata", request.layer))?;
        for expert in &request.unique_experts {
            if *expert >= n_expert {
                return Err(format!(
                    "demand for layer {} selected expert {} outside n_expert {}",
                    request.layer, expert, n_expert
                ));
            }
        }
        let effective_limit = bound_expert_limit
            .unwrap_or(request.unique_experts.len())
            .min(request.unique_experts.len());
        if effective_limit == 0 {
            return Err(format!(
                "RAMforge CUDA demand policy bound zero experts for layer {}",
                request.layer
            ));
        }
        let bound_experts = request.unique_experts[..effective_limit].to_vec();
        let bound_set: BTreeSet<u32> = bound_experts.iter().copied().collect();
        let demand = ExpertDemand::new(
            request.layer,
            request.unique_experts.clone(),
            DemandProvenance::NativeRoutingObservation,
        )
        .with_source(format!(
            "callback-cuda-demand-provider-async execution={} layer={} tokens={} selected={}",
            request.execution_generation,
            request.layer,
            request.n_tokens,
            request.selected_experts.len()
        ));
        let loaded = if self.manager.has_async_runtime() {
            self.manager
                .begin_expert_window_async_detailed(demand)
                .map(|load| (load.token, Some(load.completions)))
        } else {
            self.manager
                .begin_expert_window(&self.source, &self.host_budget, demand)
                .map(|token| (token, None))
        };
        let (token, _completions) = loaded.map_err(|error| {
            format!(
                "RAMforge CUDA demand cache window failed for layer {}: {error}",
                request.layer
            )
        })?;
        let cache_window = token.report.clone();

        let mut prepared = Vec::new();
        for expert_id in token.experts.iter() {
            if !bound_set.contains(&expert_id.expert) {
                continue;
            }
            let segments = self
                .manager
                .resident_segments(&expert_id.weight_unit())
                .map_err(|error| {
                    format!(
                        "read resident segments for layer {} expert {}: {error}",
                        request.layer, expert_id.expert
                    )
                })?
                .ok_or_else(|| {
                    format!(
                        "resident segments missing for layer {} expert {}",
                        request.layer, expert_id.expert
                    )
                })?;
            let mut seen_tensors = BTreeSet::new();
            for segment in segments {
                if !seen_tensors.insert(segment.tensor_name.clone()) {
                    return Err(format!(
                        "duplicate resident tensor segment {} for layer {} expert {}",
                        segment.tensor_name, request.layer, expert_id.expert
                    ));
                }
                let meta = tensors
                    .iter()
                    .find(|tensor| tensor.name == segment.tensor_name)
                    .ok_or_else(|| {
                        format!(
                            "resident segment tensor {} is not a routed tensor of layer {}",
                            segment.tensor_name, request.layer
                        )
                    })?;
                if segment.bytes == 0 || segment.data.len() as u64 != segment.bytes {
                    return Err(format!(
                        "resident segment {} for expert {} has inconsistent length {} vs {}",
                        segment.tensor_name,
                        expert_id.expert,
                        segment.data.len(),
                        segment.bytes
                    ));
                }
                if segment.bytes != meta.slice_bytes {
                    return Err(format!(
                        "resident segment {} bytes {} mismatch routed metadata bytes {}",
                        segment.tensor_name, segment.bytes, meta.slice_bytes
                    ));
                }
                let data = if corrupt {
                    if meta.dtype == DType::F32 {
                        let unit = 0.5f32.to_ne_bytes();
                        let len = segment.data.len();
                        let mut bytes = Vec::with_capacity(len);
                        while bytes.len() < len {
                            bytes.extend_from_slice(&unit);
                        }
                        bytes.truncate(len);
                        bytes
                    } else {
                        vec![0u8; segment.data.len()]
                    }
                } else {
                    segment.data
                };
                prepared.push(PreparedSegment {
                    meta: meta.clone(),
                    expert: expert_id.expert,
                    data,
                });
            }
            let expected_tensors: BTreeSet<&str> =
                tensors.iter().map(|tensor| tensor.name.as_str()).collect();
            let seen_refs: BTreeSet<&str> = seen_tensors.iter().map(String::as_str).collect();
            if expected_tensors != seen_refs {
                return Err(format!(
                    "resident segments for layer {} expert {} cover {:?}, expected {:?}",
                    request.layer, expert_id.expert, seen_refs, expected_tensors
                ));
            }
        }
        for item in &prepared {
            if item.meta.slice_bytes > policy.max_staging_bytes {
                return Err(format!(
                    "provider expert transfer slice {} bytes for {} exceeds policy max_staging_bytes {}",
                    item.meta.slice_bytes, item.meta.name, policy.max_staging_bytes
                ));
            }
        }
        let max_slice_bytes = prepared
            .iter()
            .map(|item| item.meta.slice_bytes)
            .max()
            .unwrap_or(0);
        let (effective_pending_jobs, adaptive_pending_limit, adaptive_decision) =
            choose_provider_effective_pending_limit(
                &policy,
                self.adaptive_residency_policy.as_ref(),
                prepared.len(),
                max_slice_bytes,
                &self.shared,
            );

        let device_index = execution.device().index();
        let mut resources: Vec<ActiveCudaResource> = Vec::new();
        let mut pending: Vec<Option<RawPendingProviderUpload>> = Vec::new();
        let mut totals = ProviderWindowTotals::default();
        let mut staging_outstanding = 0u64;
        let mut publication_ready = false;

        let prepare_result: Result<(), String> = (|| {
            for item in prepared {
                while pending.iter().filter(|slot| slot.is_some()).count() >= effective_pending_jobs
                    || staging_outstanding.saturating_add(item.meta.slice_bytes)
                        > policy.max_staging_bytes
                {
                    if let Some(pipeline) = &self.pipeline {
                        let pending_count = pending.iter().filter(|slot| slot.is_some()).count();
                        let reason = if pending_count >= effective_pending_jobs {
                            PipelineBackpressureReason::ProviderAsyncPendingLimit
                        } else {
                            PipelineBackpressureReason::HostStagingBytesLimit
                        };
                        pipeline.record_backpressure(
                            reason,
                            Some(request.layer),
                            Some(staging_outstanding),
                            Some("draining oldest provider async upload before next expert slice"),
                        );
                    }
                    let mut polled = 0u64;
                    let mut completed_index = None;
                    for (index, slot) in pending.iter_mut().enumerate() {
                        if let Some(upload) = slot.as_mut() {
                            polled = polled.saturating_add(1);
                            if matches!(upload.query(), Ok(GpuExpertTransferState::Completed)) {
                                completed_index = Some(index);
                                break;
                            }
                        }
                    }
                    let index = match completed_index
                        .or_else(|| pending.iter().position(|slot| slot.is_some()))
                    {
                        Some(index) => index,
                        None => break,
                    };
                    if let Ok(mut state) = lock_shared(&self.shared) {
                        state.stats.provider_async_progress_polls = state
                            .stats
                            .provider_async_progress_polls
                            .saturating_add(polled);
                        if completed_index.is_some() {
                            state.stats.provider_async_reaped_completed_jobs = state
                                .stats
                                .provider_async_reaped_completed_jobs
                                .saturating_add(1);
                        } else {
                            state.stats.provider_async_blocking_drains =
                                state.stats.provider_async_blocking_drains.saturating_add(1);
                        }
                    }
                    let upload = pending[index].take().expect("pending upload");
                    let resource = resources.get_mut(index).expect("resource index");
                    self.complete_provider_upload(
                        execution,
                        resource,
                        upload,
                        &mut staging_outstanding,
                    )?;
                }
                let slice_bytes = item.meta.slice_bytes;
                let resource_id = NEXT_CUDA_DEMAND_RESOURCE_ID.fetch_add(1, Ordering::Relaxed);
                let resource_generation = 1u64;
                let upload_id = begin_callback_upload_report(
                    &self.shared,
                    token.window_id,
                    item.meta.layer,
                    &item.meta.name,
                    item.expert,
                    slice_bytes,
                )?;
                update_callback_upload_report(&self.shared, upload_id, |report, _| {
                    report.stage = CudaDynamicExpertCallbackUploadStage::SubmissionNotStarted;
                })?;
                let budget_name = format!(
                    "cuda_demand_provider:gpu:{device_index}:resource:{resource_id}:{}:{}",
                    item.meta.name, item.expert
                );
                let reservation_id = match reserve_device_budget(
                    &self.shared,
                    &self.device_budget,
                    &budget_name,
                    slice_bytes,
                ) {
                    Ok(id) => id,
                    Err(error) => {
                        mark_callback_upload_terminal(
                            &self.shared,
                            upload_id,
                            Some(error.clone()),
                            None,
                        )?;
                        return Err(error);
                    }
                };
                let staging_name = format!("cuda_demand_provider:staging:resource:{resource_id}");
                if let Err(error) = reserve_host_staging(
                    &self.shared,
                    &self.host_budget,
                    &staging_name,
                    slice_bytes,
                ) {
                    let _ = cancel_device_reservation(
                        &self.shared,
                        &self.device_budget,
                        reservation_id,
                        slice_bytes,
                    );
                    mark_callback_upload_terminal(
                        &self.shared,
                        upload_id,
                        Some(error.clone()),
                        None,
                    )?;
                    return Err(error);
                }
                let mut owner = match execution.allocate_device_buffer(slice_bytes) {
                    Ok(owner) => owner,
                    Err(error) => {
                        let _ =
                            release_host_staging(&self.shared, &self.host_budget, &staging_name);
                        let _ = cancel_device_reservation(
                            &self.shared,
                            &self.device_budget,
                            reservation_id,
                            slice_bytes,
                        );
                        let message = format!(
                            "provider allocate device buffer for {} expert {}: {error}",
                            item.meta.name, item.expert
                        );
                        mark_callback_upload_terminal(
                            &self.shared,
                            upload_id,
                            Some(message.clone()),
                            None,
                        )?;
                        return Err(message);
                    }
                };
                let mut staging = match self.runtime.allocate_host_pinned(self.device, slice_bytes)
                {
                    Ok(staging) => staging,
                    Err(error) => {
                        let _ = owner.release();
                        let _ =
                            release_host_staging(&self.shared, &self.host_budget, &staging_name);
                        let _ = cancel_device_reservation(
                            &self.shared,
                            &self.device_budget,
                            reservation_id,
                            slice_bytes,
                        );
                        let message = format!(
                            "provider allocate pinned staging for {} expert {}: {error}",
                            item.meta.name, item.expert
                        );
                        mark_callback_upload_terminal(
                            &self.shared,
                            upload_id,
                            Some(message.clone()),
                            None,
                        )?;
                        return Err(message);
                    }
                };
                if let Err(error) = staging.write_host(0, &item.data) {
                    let _ = staging.release();
                    let _ = owner.release();
                    let _ = release_host_staging(&self.shared, &self.host_budget, &staging_name);
                    let _ = cancel_device_reservation(
                        &self.shared,
                        &self.device_budget,
                        reservation_id,
                        slice_bytes,
                    );
                    let message = format!(
                        "provider stage host bytes for {} expert {}: {error}",
                        item.meta.name, item.expert
                    );
                    mark_callback_upload_terminal(
                        &self.shared,
                        upload_id,
                        Some(message.clone()),
                        None,
                    )?;
                    return Err(message);
                }
                let cancellation = GpuCancellationRequest::new();
                let mut pre_cancel_recorded = false;
                if self.provider_upload_cancellation.is_requested() {
                    let _ = cancellation.request_cancel();
                    pre_cancel_recorded = true;
                    update_callback_upload_report(&self.shared, upload_id, |report, stats| {
                        report.cancellation_requested = true;
                        report.stage = CudaDynamicExpertCallbackUploadStage::CancellationRequested;
                        stats.callback_upload_cancellation_requested_total = stats
                            .callback_upload_cancellation_requested_total
                            .saturating_add(1);
                    })?;
                }
                let submission = self.runtime.submit_expert_transfer_cancellable(
                    &staging,
                    0,
                    &owner,
                    0,
                    slice_bytes,
                    &cancellation,
                );
                match submission {
                    Ok(GpuCancellableSubmission::Cancelled(provider_outcome)) => {
                        let mirror = CudaCancellationOutcome::from(provider_outcome);
                        let _ = staging.release();
                        let _ = owner.release();
                        let _ =
                            release_host_staging(&self.shared, &self.host_budget, &staging_name);
                        let _ = cancel_device_reservation(
                            &self.shared,
                            &self.device_budget,
                            reservation_id,
                            slice_bytes,
                        );
                        {
                            let mut state = lock_shared(&self.shared)?;
                            if !pre_cancel_recorded {
                                state.stats.callback_upload_cancellation_requested_total = state
                                    .stats
                                    .callback_upload_cancellation_requested_total
                                    .saturating_add(1);
                            }
                            state
                                .stats
                                .callback_upload_cancelled_before_submission_total = state
                                .stats
                                .callback_upload_cancelled_before_submission_total
                                .saturating_add(1);
                            refresh_callback_upload_stats(&mut state);
                        }
                        update_callback_upload_report(&self.shared, upload_id, |report, _| {
                            report.cancellation_requested = true;
                            report.cancellation_outcome = Some(mirror);
                        })?;
                        let message = format!(
                            "provider callback upload {upload_id} for {} expert {} cancelled before provider submission; temporary budget/staging/target released without a provider job",
                            item.meta.name, item.expert
                        );
                        mark_callback_upload_terminal(
                            &self.shared,
                            upload_id,
                            Some(message.clone()),
                            Some(mirror),
                        )?;
                        return Err(message);
                    }
                    Ok(GpuCancellableSubmission::Submitted(job)) => {
                        let identity = job.job_id();
                        totals.jobs_submitted = totals.jobs_submitted.saturating_add(1);
                        staging_outstanding = staging_outstanding.saturating_add(slice_bytes);
                        resources.push(ActiveCudaResource {
                            resource_id,
                            resource_generation,
                            binding_generation: 0,
                            tensor_name: item.meta.name.clone(),
                            layer: item.meta.layer,
                            expert: item.expert,
                            slice_bytes,
                            reservation_id,
                            committed: false,
                            bound: false,
                            released: false,
                            registered: false,
                            owner: Some(owner),
                            upload_stream_wait_ns: 0,
                            host_staging_bytes: 0,
                            transfer_path: "provider_async_h2d_job".to_string(),
                            provider_job_id: None,
                            callback_upload_id: Some(upload_id),
                        });
                        pending.push(Some(RawPendingProviderUpload {
                            upload_id,
                            identity,
                            job: Some(job),
                            staging: Some(staging),
                            staging_name,
                            device: self.device,
                            offset: 0,
                            byte_length: slice_bytes,
                        }));
                        update_callback_upload_report(&self.shared, upload_id, |report, _| {
                            report.submission_not_started = false;
                            report.upload_submitted = true;
                            report.stage = CudaDynamicExpertCallbackUploadStage::UploadSubmitted;
                            report.provider_runtime_epoch = Some(identity.runtime_epoch);
                            report.provider_job_id = Some(identity.job_id);
                            report.provider_job_generation = Some(identity.job_generation);
                        })?;
                        if let Ok(mut state) = lock_shared(&self.shared) {
                            let pending_count =
                                pending.iter().filter(|slot| slot.is_some()).count() as u64;
                            let stats = &mut state.stats;
                            stats.provider_async_transfers_enabled = true;
                            stats.provider_async_submitted_jobs =
                                stats.provider_async_submitted_jobs.saturating_add(1);
                            stats.callback_upload_submitted_total =
                                stats.callback_upload_submitted_total.saturating_add(1);
                            stats.provider_async_submitted_bytes = stats
                                .provider_async_submitted_bytes
                                .saturating_add(slice_bytes);
                            stats.provider_async_staging_bytes_outstanding = stats
                                .provider_async_staging_bytes_outstanding
                                .saturating_add(slice_bytes);
                            stats.provider_async_staging_bytes_peak = stats
                                .provider_async_staging_bytes_peak
                                .max(stats.provider_async_staging_bytes_outstanding);
                            stats.provider_async_max_pending_observed =
                                stats.provider_async_max_pending_observed.max(pending_count);
                            refresh_callback_upload_stats(&mut state);
                        }
                    }
                    Err(error) => {
                        let fatal = matches!(
                            error,
                            forge_core::GpuError::Cuda(_)
                                | forge_core::GpuError::DeviceUnavailable(_)
                                | forge_core::GpuError::DeviceNotInitialized(_)
                                | forge_core::GpuError::Internal(_)
                        ) || forge_core::process_safety_observation().restart_required;
                        let message = format!(
                            "provider submit async H2D upload for {} expert {}: {error}",
                            item.meta.name, item.expert
                        );
                        if fatal {
                            return self.retain_failed_submission_upload(
                                resource_id,
                                upload_id,
                                &item,
                                staging,
                                owner,
                                staging_name,
                                reservation_id,
                                message,
                            );
                        }
                        let _ = staging.release();
                        let _ = owner.release();
                        let _ =
                            release_host_staging(&self.shared, &self.host_budget, &staging_name);
                        let _ = cancel_device_reservation(
                            &self.shared,
                            &self.device_budget,
                            reservation_id,
                            slice_bytes,
                        );
                        if let Ok(mut state) = lock_shared(&self.shared) {
                            state.stats.provider_async_failed_jobs =
                                state.stats.provider_async_failed_jobs.saturating_add(1);
                            state.stats.provider_async_publication_failures = state
                                .stats
                                .provider_async_publication_failures
                                .saturating_add(1);
                            refresh_callback_upload_stats(&mut state);
                        }
                        mark_callback_upload_terminal(
                            &self.shared,
                            upload_id,
                            Some(message.clone()),
                            None,
                        )?;
                        return Err(message);
                    }
                }
            }
            while let Some(index) = pending.iter().position(|slot| slot.is_some()) {
                let upload = pending[index].take().expect("pending upload");
                let resource = resources.get_mut(index).expect("resource index");
                self.complete_provider_upload(
                    execution,
                    resource,
                    upload,
                    &mut staging_outstanding,
                )?;
            }
            publication_ready = true;

            for index in 0..resources.len() {
                let (meta_name, expert, layer, n_expert, dtype, shape, slice_bytes) = {
                    let resource = &resources[index];
                    let meta = tensors
                        .iter()
                        .find(|meta| meta.name == resource.tensor_name)
                        .ok_or_else(|| {
                            format!(
                                "provider resource tensor {} missing routed metadata",
                                resource.tensor_name
                            )
                        })?;
                    (
                        meta.name.clone(),
                        resource.expert,
                        resource.layer,
                        meta.n_expert,
                        meta.dtype,
                        meta.shape,
                        resource.slice_bytes,
                    )
                };
                let owner = resources[index].owner.as_ref().ok_or_else(|| {
                    format!(
                        "provider resource {} has no owner",
                        resources[index].resource_id
                    )
                })?;
                let view = match owner.device_view(0, slice_bytes, GpuMemoryAccess::ReadOnly) {
                    Ok(view) => view,
                    Err(error) => {
                        return Err(format!(
                            "provider device view for {} expert {}: {error}",
                            meta_name, expert
                        ))
                    }
                };
                let descriptor = GpuExpertBufferDescriptor::new(
                    resources[index].resource_id,
                    resources[index].resource_generation,
                    &meta_name,
                    layer,
                    expert,
                    n_expert,
                    dtype,
                    shape,
                );
                let observation = match execution.register_expert_buffer(view, descriptor) {
                    Ok(observation) => observation,
                    Err(error) => {
                        return Err(format!(
                            "provider register external CUDA expert {} expert {}: {error}",
                            meta_name, expert
                        ))
                    }
                };
                if observation.kind != forge_core::StreamingResourceKind::Expert
                    || observation.placement != NativeStreamingPlacement::ExternalDevice
                    || observation.device != Some(execution.device())
                    || !observation.immutable
                    || observation.byte_size != slice_bytes
                    || observation.copied_bytes != 0
                    || !observation.direct_pointer_binding_verified
                    || observation.tensor_name.as_deref() != Some(meta_name.as_str())
                    || observation.expert != Some(expert)
                    || observation.layer != Some(layer)
                {
                    return Err(format!(
                        "native observation mismatch for provider resource {}",
                        resources[index].resource_id
                    ));
                }
                resources[index].registered = true;
                if let Ok(mut state) = lock_shared(&self.shared) {
                    state.stats.callback_resources_registered =
                        state.stats.callback_resources_registered.saturating_add(1);
                }
                commit_device_reservation(
                    &self.shared,
                    &self.device_budget,
                    resources[index].reservation_id,
                    slice_bytes,
                )?;
                resources[index].committed = true;
            }

            for (tensor_index, meta) in tensors.iter().enumerate() {
                let refs: Vec<NativeStreamingResourceRef> = resources
                    .iter()
                    .filter(|resource| resource.tensor_name == meta.name)
                    .map(|resource| {
                        NativeStreamingResourceRef::new(
                            resource.resource_id,
                            resource.resource_generation,
                        )
                    })
                    .collect();
                if refs.is_empty() {
                    continue;
                }
                let expected = if injected_stale_binding && tensor_index == 0 {
                    self.binding_generation.wrapping_add(7)
                } else {
                    self.binding_generation
                };
                match execution.bind_expert_group(&meta.name, &refs, expected) {
                    Ok(outcome) => {
                        self.binding_generation = outcome.binding_generation;
                        if outcome.copied_bytes != 0 {
                            return Err(format!(
                                "bind_expert_group returned nonzero copied_bytes {} for {}",
                                outcome.copied_bytes, meta.name
                            ));
                        }
                        for resource in resources
                            .iter_mut()
                            .filter(|resource| resource.tensor_name == meta.name)
                        {
                            resource.bound = true;
                            resource.binding_generation = outcome.binding_generation;
                        }
                        if let Ok(mut state) = lock_shared(&self.shared) {
                            state.stats.binding_operations =
                                state.stats.binding_operations.saturating_add(1);
                        }
                    }
                    Err(error) => {
                        if injected_stale_binding && tensor_index == 0 {
                            if let Ok(mut state) = lock_shared(&self.shared) {
                                state.stats.stale_binding_rejections =
                                    state.stats.stale_binding_rejections.saturating_add(1);
                            }
                        }
                        return Err(format!(
                            "provider bind external CUDA expert group {} layer {}: {error}",
                            meta.name, request.layer
                        ));
                    }
                }
                if injected_after_bind && tensor_index == 0 {
                    return Err(format!(
                        "injected RAMforge CUDA provider expert failure after binding at layer {}",
                        request.layer
                    ));
                }
            }
            Ok(())
        })();

        if let Err(error) = prepare_result {
            let mut errors = vec![error];
            for index in 0..pending.len() {
                if let Some(upload) = pending[index].take() {
                    let resource = resources.get_mut(index).expect("resource index");
                    if let Err(wait_error) = self.complete_provider_upload(
                        execution,
                        resource,
                        upload,
                        &mut staging_outstanding,
                    ) {
                        errors.push(format!(
                            "provider cleanup wait failed for resource {}: {wait_error}",
                            resource.resource_id
                        ));
                    }
                }
            }
            errors.extend(self.cleanup_resources(execution, &mut resources));
            if let Err(cancel_error) = self.manager.cancel_expert_window(&self.host_budget, token) {
                errors.push(format!("rollback CUDA cache window: {cancel_error}"));
            }
            if let Ok(mut state) = lock_shared(&self.shared) {
                state.stats.provider_async_publication_failures = state
                    .stats
                    .provider_async_publication_failures
                    .saturating_add(1);
                state.stats.last_error = Some(errors.join("; "));
                refresh_callback_upload_stats(&mut state);
            }
            return Err(errors.join("; "));
        }
        let _ = publication_ready;
        totals.jobs_completed = resources
            .iter()
            .filter(|resource| resource.provider_job_id.is_some())
            .count() as u64;
        totals.bytes = resources.iter().map(|resource| resource.slice_bytes).sum();
        totals.staging_bytes = resources
            .iter()
            .map(|resource| resource.host_staging_bytes)
            .sum();
        totals.wait_ns = resources
            .iter()
            .map(|resource| resource.upload_stream_wait_ns)
            .sum();
        if let Ok(mut state) = lock_shared(&self.shared) {
            state.stats.provider_async_publication_groups_completed = state
                .stats
                .provider_async_publication_groups_completed
                .saturating_add(1);
            state.stats.last_error = None;
            refresh_callback_upload_stats(&mut state);
        }
        let summary = BuildSummary {
            upload_reports: Vec::new(),
            bound_experts: bound_experts.clone(),
            transfer_path: "provider_async_h2d_job".to_string(),
            provider_jobs_submitted: totals.jobs_submitted,
            provider_jobs_completed: totals.jobs_completed,
            provider_bytes: totals.bytes,
            provider_staging_bytes: totals.staging_bytes,
            provider_wait_ns: totals.wait_ns,
            provider_publication_ready: true,
            adaptive_pending_limit,
            adaptive_decision,
        };
        Ok((token, cache_window, resources, summary))
    }
}

impl GpuExpertDemandHandler for CudaDynamicExpertHandler {
    fn on_expert_demand(
        &mut self,
        execution: &mut GpuExpertDemandExecution<'_>,
        request: &ExpertDemandRequest,
    ) -> Result<u64, String> {
        let _callback_guard = CallbackActiveGuard::enter(&self.shared);
        let _ = drain_pending_callback_uploads(
            &self.shared,
            &self.runtime,
            &self.host_budget,
            &self.device_budget,
        );
        {
            let state = lock_shared(&self.shared)?;
            if state.stats.callback_upload_failed_retained_jobs > 0
                || state.stats.callback_upload_process_restart_required
            {
                let message = "CUDA dynamic expert provider upload failed-retained; process restart required before further callback demand".to_string();
                drop(state);
                record_demand_failure(&self.shared, message.clone());
                return Err(message);
            }
        }
        self.drain_pending_releases();
        self.retry_pending_cleanup(execution);
        let (injected_failure, injected_after_bind, injected_stale_binding, corrupt, max_bound) = {
            let state = lock_shared(&self.shared)?;
            (
                state.injected_failure_layer == Some(request.layer),
                state.injected_failure_after_bind_layer == Some(request.layer),
                state.injected_stale_binding_layer == Some(request.layer),
                state.corrupt_layer == Some(request.layer),
                state.max_experts_per_tensor.map(|limit| limit as usize),
            )
        };
        if injected_failure {
            let message = format!(
                "injected RAMforge CUDA dynamic expert demand failure at layer {}",
                request.layer
            );
            record_demand_failure(&self.shared, message.clone());
            if let Some(pipeline) = &self.pipeline {
                pipeline.record_expert_window_rejected(request.layer, &message);
            }
            return Err(message);
        }
        if request.unique_experts.is_empty() {
            let message = format!(
                "RAMforge CUDA dynamic demand layer {} had no unique selected experts",
                request.layer
            );
            record_demand_failure(&self.shared, message.clone());
            if let Some(pipeline) = &self.pipeline {
                pipeline.record_expert_window_rejected(request.layer, &message);
            }
            return Err(message);
        }
        if let Some(gpu_layers) = &self.gpu_layers {
            if !gpu_layers.contains(&request.layer) {
                let window_id = NEXT_CPU_FALLBACK_WINDOW_ID.fetch_add(1, Ordering::Relaxed);
                if window_id == 0
                    || self.active.contains_key(&window_id)
                    || self.skipped_cpu_windows.contains_key(&window_id)
                {
                    let message = format!(
                        "invalid or duplicate CPU fallback window id {window_id} at layer {}",
                        request.layer
                    );
                    record_demand_failure(&self.shared, message.clone());
                    return Err(message);
                }
                self.skipped_cpu_windows.insert(window_id, request.layer);
                if let Ok(mut state) = lock_shared(&self.shared) {
                    let stats = &mut state.stats;
                    stats.demand_requests = stats.demand_requests.saturating_add(1);
                    stats.demand_successes = stats.demand_successes.saturating_add(1);
                    stats.cpu_fallback_windows = stats.cpu_fallback_windows.saturating_add(1);
                    stats.active_windows =
                        (self.active.len() + self.skipped_cpu_windows.len()) as u64;
                    stats.last_layer = Some(request.layer);
                    stats.last_window_id = Some(window_id);
                    stats.last_error = None;
                }
                if let Some(pipeline) = &self.pipeline {
                    pipeline.record_scheduling(
                        PipelineSchedulingDecision::SkipCpuFallback,
                        None,
                        Some(request.layer),
                        Some(window_id),
                        None,
                        Some("layer is CPU-resident; provider native storage handles demand"),
                    );
                }
                return Ok(window_id);
            }
        }
        let build = self.build_window_resources(
            execution,
            request,
            max_bound,
            corrupt,
            injected_after_bind,
            injected_stale_binding,
        );
        let (token, cache_window, resources, summary) = match build {
            Ok(value) => value,
            Err(error) => {
                record_demand_failure(&self.shared, error.clone());
                if let Some(pipeline) = &self.pipeline {
                    pipeline.record_expert_window_rejected(request.layer, &error);
                }
                return Err(error);
            }
        };
        let window_id = token.window_id;
        if window_id == 0 || self.active.contains_key(&window_id) {
            let mut errors = vec![format!(
                "invalid or duplicate RAMforge CUDA dynamic window id {window_id}"
            )];
            let mut resources = resources;
            errors.extend(self.cleanup_resources(execution, &mut resources));
            self.retain_unreleased_resources(&mut resources);
            if let Err(error) = self.manager.cancel_expert_window(&self.host_budget, token) {
                errors.push(format!("rollback CUDA cache window: {error}"));
            }
            let message = errors.join("; ");
            record_demand_failure(&self.shared, message.clone());
            if let Some(pipeline) = &self.pipeline {
                pipeline.record_expert_window_rejected(request.layer, &message);
            }
            return Err(message);
        }
        let Ok(mut state) = lock_shared(&self.shared) else {
            let mut errors = vec!["RAMforge CUDA dynamic state lock poisoned".to_string()];
            let mut resources = resources;
            errors.extend(self.cleanup_resources(execution, &mut resources));
            self.retain_unreleased_resources(&mut resources);
            if let Err(error) = self.manager.cancel_expert_window(&self.host_budget, token) {
                errors.push(format!("rollback CUDA cache window: {error}"));
            }
            return Err(errors.join("; "));
        };
        let expert_count = cache_window.experts.len() as u64;
        state.stats.demand_requests = state.stats.demand_requests.saturating_add(1);
        state.stats.demand_successes = state.stats.demand_successes.saturating_add(1);
        state.stats.experts_requested = state.stats.experts_requested.saturating_add(expert_count);
        state.stats.cache_hits = state.stats.cache_hits.saturating_add(cache_window.hits);
        state.stats.cache_misses = state.stats.cache_misses.saturating_add(cache_window.misses);
        state.stats.cache_bytes_requested = state
            .stats
            .cache_bytes_requested
            .saturating_add(cache_window.bytes_requested);
        state.stats.cache_bytes_loaded = state
            .stats
            .cache_bytes_loaded
            .saturating_add(cache_window.bytes_loaded);
        state.stats.cache_physical_bytes_read = state
            .stats
            .cache_physical_bytes_read
            .saturating_add(cache_window.physical_bytes_read);
        state.stats.last_layer = Some(request.layer);
        state.stats.last_window_id = Some(window_id);
        state.stats.last_error = None;
        let active_windows_after = self.active.len() as u64 + 1;
        state.stats.active_windows = active_windows_after;
        drop(state);
        if let Some(pipeline) = &self.pipeline {
            pipeline.record_expert_window_admitted(
                request.layer,
                window_id,
                cache_window.hits,
                cache_window.misses,
                cache_window.evicted_units.len() as u64,
                cache_window.experts.len() as u64,
                cache_window.bytes_loaded,
                summary.provider_staging_bytes,
                summary.provider_jobs_submitted,
            );
        }
        self.active.insert(
            window_id,
            ActiveCudaWindow {
                token,
                selected_experts: request.selected_experts.clone(),
                unique_experts: request.unique_experts.clone(),
                bound_experts: summary.bound_experts,
                n_expert_used: request.n_expert_used,
                n_tokens: request.n_tokens,
                resources,
                upload_reports: summary.upload_reports,
                transfer_path: summary.transfer_path,
                provider_jobs_submitted: summary.provider_jobs_submitted,
                provider_jobs_completed: summary.provider_jobs_completed,
                provider_bytes: summary.provider_bytes,
                provider_staging_bytes: summary.provider_staging_bytes,
                provider_wait_ns: summary.provider_wait_ns,
                provider_publication_ready: summary.provider_publication_ready,
                adaptive_pending_limit: summary.adaptive_pending_limit,
                adaptive_decision: summary.adaptive_decision,
            },
        );
        Ok(window_id)
    }

    fn on_expert_release(
        &mut self,
        execution: &mut GpuExpertDemandExecution<'_>,
        request: &ExpertReleaseRequest,
    ) -> Result<(), String> {
        let _callback_guard = CallbackActiveGuard::enter(&self.shared);
        let _ = drain_pending_callback_uploads(
            &self.shared,
            &self.runtime,
            &self.host_budget,
            &self.device_budget,
        );
        self.drain_pending_releases();
        self.retry_pending_cleanup(execution);
        if let Some(layer) = self.skipped_cpu_windows.remove(&request.window_id) {
            if layer != request.layer {
                let message = format!(
                    "RAMforge CPU fallback window {} layer mismatch: {} vs request {}",
                    request.window_id, layer, request.layer
                );
                record_release_failure(&self.shared, message.clone());
                return Err(message);
            }
            if let Ok(mut state) = lock_shared(&self.shared) {
                let stats = &mut state.stats;
                match request.outcome {
                    ExpertWindowOutcome::Completed => {
                        stats.release_completed = stats.release_completed.saturating_add(1);
                    }
                    ExpertWindowOutcome::Cancelled => {
                        stats.release_cancelled = stats.release_cancelled.saturating_add(1);
                    }
                }
                stats.active_windows = (self.active.len() + self.skipped_cpu_windows.len()) as u64;
                stats.last_layer = Some(request.layer);
                stats.last_window_id = Some(request.window_id);
            }
            if let Some(pipeline) = &self.pipeline {
                pipeline.record_expert_window_released(
                    request.layer,
                    request.window_id,
                    matches!(request.outcome, ExpertWindowOutcome::Cancelled),
                    true,
                    Some("CPU-resident layer window released without external bridge resources"),
                );
            }
            return Ok(());
        }
        let pending_before = self.pending_releases.len();
        let Some(mut active) = self.active.remove(&request.window_id) else {
            let message = format!(
                "RAMforge CUDA dynamic window {} is not active for layer {}",
                request.window_id, request.layer
            );
            record_release_failure(&self.shared, message.clone());
            if let Some(pipeline) = &self.pipeline {
                pipeline.record_expert_window_rejected(request.layer, &message);
            }
            return Err(message);
        };
        let cache_window = active.token.report.clone();
        let mut errors = Vec::new();
        if active.token.layer != request.layer {
            errors.push(format!(
                "CUDA dynamic window {} layer mismatch: cache token {} request {}",
                request.window_id, active.token.layer, request.layer
            ));
        }
        let observations = match execution.resources() {
            Ok(observations) => Some(observations),
            Err(error) => {
                errors.push(format!("query callback resource observations: {error}"));
                None
            }
        };
        let outcome_label = match request.outcome {
            ExpertWindowOutcome::Completed => "completed",
            ExpertWindowOutcome::Cancelled => "cancelled",
        };
        let mut external_consume_total = 0u64;
        let mut native_copied_bytes_total = 0u64;
        for resource in &active.resources {
            let found = observations.as_ref().and_then(|observations| {
                observations.iter().find(|observation| {
                    observation.resource_id == resource.resource_id
                        && observation.resource_generation == resource.resource_generation
                })
            });
            let Some(observation) = found else {
                errors.push(format!(
                    "callback CUDA resource {} for {} expert {} missing at release",
                    resource.resource_id, resource.tensor_name, resource.expert
                ));
                continue;
            };
            if observation.kind != forge_core::StreamingResourceKind::Expert
                || observation.placement != NativeStreamingPlacement::ExternalDevice
                || observation.tensor_name.as_deref() != Some(resource.tensor_name.as_str())
                || observation.expert != Some(resource.expert)
                || observation.layer != Some(resource.layer)
                || observation.byte_size != resource.slice_bytes
                || observation.copied_bytes != 0
            {
                errors.push(format!(
                    "callback CUDA resource {} identity/layout mismatch at release",
                    resource.resource_id
                ));
            }
            if request.outcome == ExpertWindowOutcome::Completed
                && resource.bound
                && observation.consume_count == 0
            {
                errors.push(format!(
                    "bound callback CUDA resource {} ({} expert {}) was not natively consumed",
                    resource.resource_id, resource.tensor_name, resource.expert
                ));
            }
            external_consume_total =
                external_consume_total.saturating_add(observation.consume_count);
            native_copied_bytes_total =
                native_copied_bytes_total.saturating_add(observation.copied_bytes);
        }
        let cleanup_errors = self.cleanup_resources(execution, &mut active.resources);
        errors.extend(cleanup_errors);
        let mut resource_reports = Vec::with_capacity(active.resources.len());
        for resource in &active.resources {
            let Some(observation) = observations.as_ref().and_then(|observations| {
                observations.iter().find(|observation| {
                    observation.resource_id == resource.resource_id
                        && observation.resource_generation == resource.resource_generation
                })
            }) else {
                continue;
            };
            resource_reports.push(CudaDynamicExpertResourceReport {
                resource_id: observation.resource_id,
                resource_generation: observation.resource_generation,
                binding_generation: observation.binding_generation,
                tensor_name: resource.tensor_name.clone(),
                layer: resource.layer,
                expert: resource.expert,
                byte_size: observation.byte_size,
                placement: match observation.placement {
                    NativeStreamingPlacement::ExternalDevice => "external_device",
                    NativeStreamingPlacement::ExternalHost => "external_host",
                    NativeStreamingPlacement::ExternalHostPinned => "external_host_pinned",
                    NativeStreamingPlacement::ModelStorage => "model_storage",
                }
                .to_string(),
                immutable: observation.immutable,
                bound: observation.bound,
                consume_count: observation.consume_count,
                copied_bytes: observation.copied_bytes,
                direct_pointer_binding_verified: observation.direct_pointer_binding_verified,
                upload_stream_wait_ns: resource.upload_stream_wait_ns,
                host_staging_bytes: resource.host_staging_bytes,
                released: resource.released,
                transfer_path: resource.transfer_path.clone(),
                provider_job_id: resource.provider_job_id,
            });
        }
        let fallback = match execution.fallback_observation() {
            Ok(observation) => {
                let snapshot: CudaExpertFallbackObservationSnapshot = observation.into();
                if let Ok(mut state) = lock_shared(&self.shared) {
                    state.stats.fallback_observation_count =
                        state.stats.fallback_observation_count.saturating_add(1);
                    state.stats.last_fallback_consumptions = snapshot.fallback_consumptions;
                    state.stats.last_fallback_bytes = snapshot.fallback_bytes;
                    state.stats.last_fallback_tracked_tensors = snapshot.tracked_tensors;
                    state.stats.last_fallback_bound_experts = snapshot.bound_experts;
                    state.stats.last_fallback_total_experts = snapshot.total_experts;
                    state.last_fallback = Some(snapshot.clone());
                }
                Some(snapshot)
            }
            Err(error) => {
                errors.push(format!(
                    "query native CUDA expert fallback observation: {error}"
                ));
                None
            }
        };
        let cache_result = match request.outcome {
            ExpertWindowOutcome::Completed => self
                .manager
                .complete_expert_window(active.token)
                .map(|_| ())
                .map_err(|error| format!("complete CUDA demand cache window: {error}")),
            ExpertWindowOutcome::Cancelled => self
                .manager
                .cancel_expert_window(&self.host_budget, active.token)
                .map(|_| ())
                .map_err(|error| format!("cancel CUDA demand cache window: {error}")),
        };
        if let Err(error) = cache_result {
            errors.push(error);
        }
        let all_resources_released = active.resources.iter().all(|resource| resource.released);
        let pending_after = self.pending_releases.len();
        let cleanup_ok =
            errors.is_empty() && all_resources_released && pending_after == pending_before;
        let provider_path = active.transfer_path == "provider_async_h2d_job";
        let upload_count = if provider_path {
            active.provider_jobs_completed
        } else {
            active.upload_reports.len() as u64
        };
        let upload_bytes_total = if provider_path {
            active.provider_bytes
        } else {
            active
                .upload_reports
                .iter()
                .map(|report| report.byte_length)
                .sum()
        };
        let host_staging_bytes_total = if provider_path {
            active.provider_staging_bytes
        } else {
            active
                .upload_reports
                .iter()
                .map(|report| report.host_staging_bytes)
                .sum()
        };
        let upload_stream_wait_ns_total = if provider_path {
            active.provider_wait_ns
        } else {
            active
                .upload_reports
                .iter()
                .map(|report| report.stream_wait_ns)
                .sum()
        };
        let device_bytes_total = active
            .resources
            .iter()
            .map(|resource| resource.slice_bytes)
            .sum();
        let callback_resource_count = active.resources.len();
        // Preserve any resource that failed native cleanup/budget finalization
        // so a later callback can retry instead of losing budget tracking.
        self.retain_unreleased_resources(&mut active.resources);
        let active_windows_after = (self.active.len() + self.skipped_cpu_windows.len()) as u64;
        let error_text = (!errors.is_empty()).then(|| errors.join("; "));
        let report = CudaDynamicExpertWindowReport {
            schema_version: CUDA_DYNAMIC_EXPERT_SCHEMA_VERSION,
            window_id: request.window_id,
            layer: request.layer,
            outcome: outcome_label.to_string(),
            execution_generation: request.execution_generation,
            selected_experts: active.selected_experts,
            unique_experts: active.unique_experts,
            bound_experts: active.bound_experts,
            n_expert_used: active.n_expert_used,
            n_tokens: active.n_tokens,
            cache_window,
            resources: resource_reports,
            callback_resource_count,
            upload_count,
            upload_bytes_total,
            host_staging_bytes_total,
            upload_stream_wait_ns_total,
            device_bytes_total,
            external_consume_total,
            native_copied_bytes_total,
            fallback,
            active_windows_after,
            cleanup_ok,
            error: error_text.clone(),
            transfer_path: active.transfer_path.clone(),
            provider_jobs_submitted: active.provider_jobs_submitted,
            provider_jobs_completed: active.provider_jobs_completed,
            provider_bytes: active.provider_bytes,
            provider_staging_bytes: active.provider_staging_bytes,
            provider_wait_ns_total: active.provider_wait_ns,
            provider_publication_ready: active.provider_publication_ready,
            adaptive_pending_limit: active.adaptive_pending_limit,
            adaptive_decision: active.adaptive_decision.clone(),
        };
        if let Ok(mut state) = lock_shared(&self.shared) {
            let stats = &mut state.stats;
            stats.native_consume_total = stats
                .native_consume_total
                .saturating_add(external_consume_total);
            stats.native_copied_bytes_total = stats
                .native_copied_bytes_total
                .saturating_add(native_copied_bytes_total);
            match request.outcome {
                ExpertWindowOutcome::Completed => {
                    stats.release_completed = stats.release_completed.saturating_add(1);
                }
                ExpertWindowOutcome::Cancelled => {
                    stats.release_cancelled = stats.release_cancelled.saturating_add(1);
                }
            }
            if errors.is_empty() {
                stats.last_error = None;
            } else {
                stats.release_failures = stats.release_failures.saturating_add(1);
                stats.last_error = error_text.clone();
            }
            stats.active_windows = active_windows_after;
            stats.pending_releases = self.pending_releases.len() as u64;
            stats.last_layer = Some(request.layer);
            stats.last_window_id = Some(request.window_id);
            while state.windows.len() >= MAX_CUDA_DYNAMIC_WINDOW_REPORTS {
                state.windows.pop_front();
            }
            state.windows.push_back(report);
        }
        if let Some(pipeline) = &self.pipeline {
            pipeline.record_expert_window_released(
                request.layer,
                request.window_id,
                matches!(request.outcome, ExpertWindowOutcome::Cancelled),
                cleanup_ok,
                error_text.as_deref(),
            );
        }
        if let Some(error) = error_text {
            Err(error)
        } else {
            Ok(())
        }
    }
}

impl Drop for CudaDynamicExpertHandler {
    fn drop(&mut self) {
        finish_callback_activity(&self.shared);
        let _ = drain_pending_callback_uploads(
            &self.shared,
            &self.runtime,
            &self.host_budget,
            &self.device_budget,
        );
        // Drain any deferred releases whose native destruction completed.
        self.drain_pending_releases();
        let active = std::mem::take(&mut self.active);
        let pending_cleanup = std::mem::take(&mut self.pending_cleanup);
        let skipped_cpu = self.skipped_cpu_windows.len() as u64;
        self.skipped_cpu_windows.clear();
        let mut unreconciled_resources = pending_cleanup.len() as u64;
        let mut dropped = skipped_cpu;
        let mut cancel_failures = 0u64;
        if !active.is_empty() {
            let mut cancelled = 0u64;
            for (_, window) in active {
                unreconciled_resources = unreconciled_resources.saturating_add(
                    window
                        .resources
                        .iter()
                        .filter(|resource| !resource.released)
                        .count() as u64,
                );
                if self
                    .manager
                    .cancel_expert_window(&self.host_budget, window.token)
                    .is_ok()
                {
                    cancelled = cancelled.saturating_add(1);
                } else {
                    cancel_failures = cancel_failures.saturating_add(1);
                }
                // Owner buffers drop here; GpuBuffer::drop requests deferred
                // native destruction. Budget reservations are intentionally
                // not finalized because native release is not verified.
            }
            dropped = dropped.saturating_add(cancelled);
        }
        let pending_releases = self.pending_releases.len() as u64;
        let resource_cleanup_failures = cancel_failures;
        if let Ok(mut state) = lock_shared(&self.shared) {
            state.stats.dropped_active_windows =
                state.stats.dropped_active_windows.saturating_add(dropped);
            state.stats.active_windows = 0;
            state.stats.pending_releases = pending_releases;
            if unreconciled_resources > 0
                || pending_releases > 0
                || resource_cleanup_failures > 0
                || !pending_cleanup.is_empty()
            {
                let message = format!(
                    "CUDA dynamic expert handler dropped with active_windows={dropped}, unreconciled_resources={unreconciled_resources}, pending_cleanup={}, pending_releases={pending_releases}, cancellation_failures={resource_cleanup_failures}; budget charges retained fail-closed until native release/cleanup is verified",
                    pending_cleanup.len()
                );
                state.stats.last_error = Some(message.clone());
                if let Some(pipeline) = &self.pipeline {
                    pipeline.record_failure(
                        PipelineSchedulingDecision::Fail,
                        Some(PipelineBackpressureReason::ResidualOperation),
                        PipelineFailureKind::CleanupResidual,
                        &message,
                    );
                }
            }
        }
    }
}

/// RAMforge-owned bridge for callback-scoped CUDA dynamic expert execution.
pub struct CudaDynamicExpertBridge {
    manager: Arc<ExpertCacheManager>,
    source: Arc<GgufDataSource>,
    host_budget: Arc<SharedMemoryBudget>,
    device_budget: Arc<DeviceMemoryBudget>,
    runtime: Arc<forge_core::GpuRuntime>,
    device: forge_core::GpuDeviceId,
    model_id: String,
    tensors_by_layer: Arc<BTreeMap<u32, Vec<RoutedTensorMeta>>>,
    shared: Arc<Mutex<CudaDynamicExpertShared>>,
    provider_transfer_policy: Option<ProviderExpertTransferPolicy>,
    adaptive_residency_policy: Option<AdaptiveResidencyPolicy>,
    provider_upload_cancellation: CudaDynamicExpertUploadCancellation,
    pipeline: Mutex<Option<Arc<HybridPipelineCoordinator>>>,
}

impl CudaDynamicExpertBridge {
    pub fn new_with_budgets(
        model_path: impl AsRef<Path>,
        cache_config: ExpertCacheConfig,
        host_budget: Arc<SharedMemoryBudget>,
        device_budget: Arc<DeviceMemoryBudget>,
        runtime: &R12GpuRuntime,
    ) -> Result<Self, CudaDynamicExpertError> {
        cache_config.validate()?;
        let source = Arc::new(GgufDataSource::open(model_path)?);
        let manager = Arc::new(ExpertCacheManager::new(source.model(), cache_config)?);
        Self::from_parts(manager, source, host_budget, device_budget, runtime)
    }

    pub fn new_async_with_budgets(
        model_path: impl AsRef<Path>,
        cache_config: ExpertCacheConfig,
        async_config: AsyncStreamingConfig,
        host_budget: Arc<SharedMemoryBudget>,
        device_budget: Arc<DeviceMemoryBudget>,
        runtime: &R12GpuRuntime,
    ) -> Result<Self, CudaDynamicExpertError> {
        cache_config.validate()?;
        async_config.validate().map_err(|error| {
            CudaDynamicExpertError::Invalid(format!("invalid async streaming config: {error}"))
        })?;
        let source = Arc::new(GgufDataSource::open(model_path)?);
        let manager = Arc::new(ExpertCacheManager::new_async(
            source.model(),
            cache_config,
            async_config,
            Arc::clone(&host_budget),
            Arc::clone(&source),
        )?);
        Self::from_parts(manager, source, host_budget, device_budget, runtime)
    }

    pub fn from_parts(
        manager: Arc<ExpertCacheManager>,
        source: Arc<GgufDataSource>,
        host_budget: Arc<SharedMemoryBudget>,
        device_budget: Arc<DeviceMemoryBudget>,
        runtime: &R12GpuRuntime,
    ) -> Result<Self, CudaDynamicExpertError> {
        let expected = manager.catalog().model_id.clone();
        let actual = expert_model_id(source.model());
        if expected != actual {
            return Err(CudaDynamicExpertError::ModelMismatch(format!(
                "catalog={expected}, source={actual}"
            )));
        }
        let tensors_by_layer = build_tensor_metadata(&source, &manager)?;
        Ok(Self {
            manager,
            source,
            host_budget,
            device_budget,
            runtime: runtime.runtime_arc(),
            device: runtime.device_id(),
            model_id: expected,
            tensors_by_layer: Arc::new(tensors_by_layer),
            shared: Arc::new(Mutex::new(CudaDynamicExpertShared {
                owner_thread: Some(thread::current().id()),
                ..CudaDynamicExpertShared::default()
            })),
            provider_transfer_policy: None,
            adaptive_residency_policy: None,
            provider_upload_cancellation: CudaDynamicExpertUploadCancellation::new(),
            pipeline: Mutex::new(None),
        })
    }

    /// Attach the RAMforge-owned hybrid pipeline coordinator for diagnostics
    /// and scheduling decision accounting. Provider ownership is unchanged.
    pub fn set_pipeline_coordinator(&self, coordinator: Option<Arc<HybridPipelineCoordinator>>) {
        if let Ok(mut pipeline) = self.pipeline.lock() {
            *pipeline = coordinator;
        }
    }

    fn pipeline_coordinator(&self) -> Option<Arc<HybridPipelineCoordinator>> {
        self.pipeline
            .lock()
            .ok()
            .and_then(|pipeline| pipeline.clone())
    }

    pub fn manager(&self) -> &Arc<ExpertCacheManager> {
        &self.manager
    }

    pub fn source(&self) -> &Arc<GgufDataSource> {
        &self.source
    }

    pub fn host_budget(&self) -> &Arc<SharedMemoryBudget> {
        &self.host_budget
    }

    pub fn device_budget(&self) -> &Arc<DeviceMemoryBudget> {
        &self.device_budget
    }

    pub fn runtime(&self) -> &Arc<forge_core::GpuRuntime> {
        &self.runtime
    }

    pub fn device(&self) -> forge_core::GpuDeviceId {
        self.device
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn has_async_runtime(&self) -> bool {
        self.manager.has_async_runtime()
    }

    pub fn async_streaming_stats(&self) -> Option<AsyncStreamingStats> {
        self.manager.async_runtime_stats().ok().flatten()
    }

    pub fn stats(&self) -> CudaDynamicExpertStats {
        self.shared
            .lock()
            .map(|mut state| {
                refresh_callback_upload_stats(&mut state);
                state.stats.clone()
            })
            .unwrap_or_default()
    }

    pub fn windows(&self) -> Vec<CudaDynamicExpertWindowReport> {
        self.shared
            .lock()
            .map(|state| state.windows.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub fn clear_windows(&self) {
        if let Ok(mut state) = self.shared.lock() {
            state.windows.clear();
        }
    }

    pub fn set_injected_failure(&self, layer: Option<u32>) -> Result<(), CudaDynamicExpertError> {
        let mut state = self
            .shared
            .lock()
            .map_err(|_| CudaDynamicExpertError::StatePoisoned)?;
        state.injected_failure_layer = layer;
        state.stats.injected_failure_layer = layer;
        Ok(())
    }

    pub fn set_injected_failure_after_bind(
        &self,
        layer: Option<u32>,
    ) -> Result<(), CudaDynamicExpertError> {
        let mut state = self
            .shared
            .lock()
            .map_err(|_| CudaDynamicExpertError::StatePoisoned)?;
        state.injected_failure_after_bind_layer = layer;
        state.stats.injected_failure_after_bind_layer = layer;
        Ok(())
    }

    pub fn set_injected_stale_binding(
        &self,
        layer: Option<u32>,
    ) -> Result<(), CudaDynamicExpertError> {
        let mut state = self
            .shared
            .lock()
            .map_err(|_| CudaDynamicExpertError::StatePoisoned)?;
        state.injected_stale_binding_layer = layer;
        state.stats.injected_stale_binding_layer = layer;
        Ok(())
    }

    pub fn set_corrupt_layer(&self, layer: Option<u32>) -> Result<(), CudaDynamicExpertError> {
        let mut state = self
            .shared
            .lock()
            .map_err(|_| CudaDynamicExpertError::StatePoisoned)?;
        state.corrupt_layer = layer;
        state.stats.corrupt_layer = layer;
        Ok(())
    }

    pub fn set_max_experts_per_tensor(
        &self,
        limit: Option<u32>,
    ) -> Result<(), CudaDynamicExpertError> {
        if limit == Some(0) {
            return Err(CudaDynamicExpertError::Invalid(
                "max_experts_per_tensor must be positive when set".to_string(),
            ));
        }
        let mut state = self
            .shared
            .lock()
            .map_err(|_| CudaDynamicExpertError::StatePoisoned)?;
        state.max_experts_per_tensor = limit;
        state.stats.max_experts_per_tensor = limit;
        Ok(())
    }

    /// Enable provider-owned asynchronous H2D expert transfer jobs for
    /// callback-scoped demand windows. Every job completes with provider proof
    /// before any resource is registered or published for native consumption;
    /// outstanding jobs and pinned staging bytes are bounded by this policy.
    pub fn with_provider_async_transfers(
        mut self,
        policy: ProviderExpertTransferPolicy,
    ) -> Result<Self, CudaDynamicExpertError> {
        policy.validate()?;
        self.provider_transfer_policy = Some(policy);
        if let Ok(mut state) = lock_shared(&self.shared) {
            let limit = policy.max_pending_jobs as u64;
            state.stats.provider_async_transfers_enabled = true;
            state.stats.provider_async_max_pending_jobs_limit = limit;
            state.stats.provider_async_max_staging_bytes_limit = policy.max_staging_bytes;
            state.stats.provider_async_effective_pending_limit = limit;
            state.stats.provider_async_effective_pending_limit_min = limit;
            state.stats.provider_async_effective_pending_limit_max = limit;
        }
        Ok(self)
    }

    /// Enable the explicit opt-in bounded adaptive provider-transfer pending
    /// depth policy. Requires static provider async transfers already enabled
    /// and the policy bounds to contain the static initial limit. Disabled
    /// policy is a no-op and preserves static behavior.
    pub fn with_adaptive_residency(
        mut self,
        policy: AdaptiveResidencyPolicy,
    ) -> Result<Self, CudaDynamicExpertError> {
        policy.validate().map_err(CudaDynamicExpertError::Invalid)?;
        if !policy.enabled {
            self.adaptive_residency_policy = None;
            return Ok(self);
        }
        let Some(static_policy) = self.provider_transfer_policy else {
            return Err(CudaDynamicExpertError::Invalid(
                "adaptive_residency requires provider async expert transfers enabled".to_string(),
            ));
        };
        if static_policy.max_pending_jobs < policy.min_pending_expert_transfers as usize
            || static_policy.max_pending_jobs > policy.max_pending_expert_transfers as usize
        {
            return Err(CudaDynamicExpertError::Invalid(format!(
                "adaptive_residency enabled: static max_pending_jobs {} must lie within adaptive bounds {}..={}",
                static_policy.max_pending_jobs,
                policy.min_pending_expert_transfers,
                policy.max_pending_expert_transfers
            )));
        }
        self.adaptive_residency_policy = Some(policy);
        if let Ok(mut state) = lock_shared(&self.shared) {
            let static_limit = static_policy.max_pending_jobs as u64;
            state.stats.provider_async_adaptive_residency_enabled = true;
            state.stats.provider_async_adaptive_min_pending_jobs_limit =
                u64::from(policy.min_pending_expert_transfers);
            state.stats.provider_async_adaptive_max_pending_jobs_limit =
                u64::from(policy.max_pending_expert_transfers);
            state.adaptive_effective_pending_limit = Some(static_policy.max_pending_jobs as u32);
            state.stats.provider_async_effective_pending_limit = static_limit;
            state.stats.provider_async_effective_pending_limit_min = static_limit;
            state.stats.provider_async_effective_pending_limit_max = static_limit;
        }
        Ok(self)
    }

    pub fn adaptive_residency_policy(&self) -> Option<AdaptiveResidencyPolicy> {
        self.adaptive_residency_policy
    }

    pub fn provider_async_transfers_enabled(&self) -> bool {
        self.provider_transfer_policy.is_some()
    }

    /// Cloneable cancellation control for callback-scoped provider expert
    /// uploads. Callers can request cancellation before decode (pre-submission)
    /// or concurrently while an upload is pending; pending native copies are
    /// reported non-interruptible and retained until completion/drain.
    pub fn provider_upload_cancellation(&self) -> CudaDynamicExpertUploadCancellation {
        self.provider_upload_cancellation.clone()
    }

    /// Request cancellation for callback-scoped provider expert uploads.
    pub fn request_provider_upload_cancel(&self) {
        self.provider_upload_cancellation.request_cancel();
    }

    pub fn clear_provider_upload_cancel(&self) {
        self.provider_upload_cancellation.clear();
    }

    /// Owner-thread, non-blocking drain of abandoned callback-scoped provider
    /// uploads. Terminal provider records are required before RAMforge releases
    /// retained staging/destination owners or device/host budget; failed-retained
    /// work remains retained fail-closed. Retryable.
    pub fn drain_pending_provider_uploads(
        &self,
    ) -> Result<CudaDynamicExpertCallbackUploadDrainReport, CudaDynamicExpertError> {
        drain_pending_callback_uploads(
            &self.shared,
            &self.runtime,
            &self.host_budget,
            &self.device_budget,
        )
        .map_err(CudaDynamicExpertError::InvalidState)
    }

    pub fn handler(&self) -> Box<dyn GpuExpertDemandHandler> {
        self.handler_with_gpu_layers(None)
    }

    fn handler_with_gpu_layers(
        &self,
        gpu_layers: Option<BTreeSet<u32>>,
    ) -> Box<dyn GpuExpertDemandHandler> {
        Box::new(CudaDynamicExpertHandler {
            manager: Arc::clone(&self.manager),
            source: Arc::clone(&self.source),
            host_budget: Arc::clone(&self.host_budget),
            device_budget: Arc::clone(&self.device_budget),
            shared: Arc::clone(&self.shared),
            tensors_by_layer: Arc::clone(&self.tensors_by_layer),
            gpu_layers: gpu_layers.map(Arc::new),
            provider_transfer_policy: self.provider_transfer_policy,
            adaptive_residency_policy: self.adaptive_residency_policy,
            runtime: Arc::clone(&self.runtime),
            device: self.device,
            provider_upload_cancellation: self.provider_upload_cancellation.clone(),
            active: HashMap::new(),
            skipped_cpu_windows: HashMap::new(),
            binding_generation: 0,
            pending_releases: Vec::new(),
            pending_cleanup: Vec::new(),
            pipeline: self.pipeline_coordinator(),
        })
    }

    /// Open the model-level CUDA expert streaming session and install a
    /// callback-scoped demand handler on a fresh GPU context session. The
    /// handler binds only layers whose loaded native model tensors are on the
    /// GPU; CPU-resident layers remain on native model storage and are tracked
    /// through the native fallback counters.
    pub fn install_on_session(
        &self,
        session: &mut ForgeCoreSession,
    ) -> Result<(), CudaDynamicExpertError> {
        let model = session.model();
        let layer_count = model.metadata().layer_count;
        let mut gpu_layers = BTreeSet::new();
        for layer in 0..layer_count {
            if !model.layer_is_cpu(layer)? {
                gpu_layers.insert(layer);
            }
        }
        if gpu_layers.is_empty() {
            return Err(CudaDynamicExpertError::Unsupported(
                "callback-scoped CUDA dynamic experts require at least one GPU-offloaded transformer layer"
                    .to_string(),
            ));
        }
        session.gpu_expert_streaming_open(self.runtime.as_ref(), self.device)?;
        session.set_gpu_expert_demand_handler(self.handler_with_gpu_layers(Some(gpu_layers)))?;
        Ok(())
    }

    pub fn snapshot(&self) -> Result<CudaDynamicExpertBridgeSnapshot, CudaDynamicExpertError> {
        let (stats, windows, last_fallback, callback_uploads) = {
            let mut state = self
                .shared
                .lock()
                .map_err(|_| CudaDynamicExpertError::StatePoisoned)?;
            refresh_callback_upload_stats(&mut state);
            (
                state.stats.clone(),
                state.windows.iter().cloned().collect(),
                state.last_fallback.clone(),
                state.callback_upload_reports.iter().cloned().collect(),
            )
        };
        Ok(CudaDynamicExpertBridgeSnapshot {
            schema_version: CUDA_DYNAMIC_EXPERT_SCHEMA_VERSION,
            stats,
            windows,
            host_budget: self.host_budget.snapshot()?,
            device_budget: self.device_budget.snapshot()?,
            last_fallback,
            callback_uploads,
        })
    }

    pub fn evidence(
        &self,
        session: &ForgeCoreSession,
    ) -> Result<CudaDynamicExpertEvidenceSnapshot, CudaDynamicExpertError> {
        let bridge = self.snapshot()?;
        let state = session.gpu_expert_state()?;
        let resources = session.gpu_expert_resources()?;
        let fallback = session
            .expert_fallback_observation()
            .ok()
            .map(CudaExpertFallbackObservationSnapshot::from);
        Ok(CudaDynamicExpertEvidenceSnapshot {
            schema_version: CUDA_DYNAMIC_EXPERT_SCHEMA_VERSION,
            bridge,
            native_streaming_state: Some(state.into()),
            native_live_resources: Some(resources.len() as u32),
            native_bound_resources: Some(
                resources
                    .iter()
                    .filter(|observation| observation.bound)
                    .count() as u32,
            ),
            context_fallback: fallback,
            provider_safety: Some(session.provider_safety_observation()),
        })
    }

    /// Residual bridge/provider state that prevents safe context replacement or
    /// in-place recovery. Historical failed counters do not by themselves mark
    /// the bridge dirty; outstanding windows, releases, bytes or jobs do.
    pub fn residual_state(&self) -> CudaDynamicExpertResidualState {
        match self.shared.lock() {
            Ok(mut state) => {
                refresh_callback_upload_stats(&mut state);
                CudaDynamicExpertResidualState::from_stats(&state.stats)
            }
            Err(_) => CudaDynamicExpertResidualState {
                last_error: Some("CUDA dynamic expert state lock poisoned".to_string()),
                ..CudaDynamicExpertResidualState::default()
            },
        }
    }

    #[allow(clippy::result_large_err)]
    pub fn is_clean_for_new_context(&self) -> Result<(), CudaDynamicExpertResidualState> {
        let residual = self.residual_state();
        if residual.is_clean() {
            Ok(())
        } else {
            Err(residual)
        }
    }

    /// Retryable shutdown gate for the dynamic-expert bridge. Drains terminal
    /// abandoned callback-scoped provider uploads on the owner thread, returns
    /// `Busy` while owner-thread drain/resources remain pending and
    /// `DeviceUnavailable` after fail-closed failed-retained work requiring
    /// process restart; closing the cache manager only succeeds when clean.
    pub fn try_shutdown(&self) -> Result<ExpertCacheCloseReport, CudaDynamicExpertError> {
        let drain = self.drain_pending_provider_uploads()?;
        let stats = self.stats();
        let provider_async_completed = stats
            .provider_async_completed_jobs
            .saturating_add(stats.provider_async_failed_jobs);
        let provider_async_pending = stats
            .provider_async_submitted_jobs
            .saturating_sub(provider_async_completed);
        if stats.callback_upload_process_restart_required
            || stats.callback_upload_failed_retained_jobs > 0
            || drain.process_restart_required
            || drain.failed_retained > 0
        {
            return Err(CudaDynamicExpertError::DeviceUnavailable(format!(
                "cannot shutdown CUDA dynamic expert bridge: failed-retained callback upload work (failed_retained_jobs={}) requires process restart",
                stats.callback_upload_failed_retained_jobs
            )));
        }
        if drain.pending_after > 0
            || stats.callback_upload_shutdown_blocked
            || stats.callback_active
            || stats.active_windows != 0
            || stats.device_bytes_outstanding != 0
            || stats.host_staging_bytes_outstanding != 0
            || stats.pending_releases != 0
            || stats.provider_async_staging_bytes_outstanding != 0
            || provider_async_pending != 0
        {
            return Err(CudaDynamicExpertError::Busy(format!(
                "cannot shutdown CUDA dynamic expert bridge with active_windows={} callback_active={} pending_callback_uploads={} device_outstanding={} host_staging_outstanding={} pending_releases={} provider_async_staging_outstanding={} provider_async_pending_jobs={} drain_errors={:?}",
                stats.active_windows,
                stats.callback_active,
                drain.pending_after,
                stats.device_bytes_outstanding,
                stats.host_staging_bytes_outstanding,
                stats.pending_releases,
                stats.provider_async_staging_bytes_outstanding,
                provider_async_pending,
                drain.errors
            )));
        }
        Ok(self.manager.close(&self.host_budget)?)
    }

    pub fn close(&self) -> Result<ExpertCacheCloseReport, CudaDynamicExpertError> {
        self.try_shutdown()
    }
}

fn build_tensor_metadata(
    source: &GgufDataSource,
    manager: &ExpertCacheManager,
) -> Result<BTreeMap<u32, Vec<RoutedTensorMeta>>, CudaDynamicExpertError> {
    let model = source.model();
    let info = model.info();
    let n_expert = info
        .expert_count
        .and_then(|count| u32::try_from(count).ok())
        .filter(|count| *count > 1)
        .ok_or_else(|| {
            CudaDynamicExpertError::Unsupported(
                "model has no usable routed expert count metadata".to_string(),
            )
        })?;
    let mut by_layer: BTreeMap<u32, Vec<RoutedTensorMeta>> = BTreeMap::new();
    for layer in &manager.catalog().layers {
        if layer.expert_count != n_expert {
            return Err(CudaDynamicExpertError::Unsupported(format!(
                "layer {} expert count {} disagrees with model metadata {}",
                layer.layer, layer.expert_count, n_expert
            )));
        }
        let mut metas = Vec::new();
        for tensor_name in &layer.routed_tensor_names {
            if !tensor_name.starts_with(&format!("blk.{}.", layer.layer))
                || !tensor_name.ends_with("_exps.weight")
            {
                return Err(CudaDynamicExpertError::Unsupported(format!(
                    "catalog routed tensor '{}' is not blk.<layer>.*_exps.weight for layer {}",
                    tensor_name, layer.layer
                )));
            }
            let descriptor = model
                .tensors
                .iter()
                .find(|tensor| &tensor.name == tensor_name)
                .ok_or_else(|| {
                    CudaDynamicExpertError::Unsupported(format!(
                        "catalog routed tensor '{}' is missing from GGUF descriptors",
                        tensor_name
                    ))
                })?;
            let geometry =
                crate::moe_routing::expert_tensor_geometry(descriptor, u64::from(n_expert))
                    .map_err(|message| {
                        CudaDynamicExpertError::Unsupported(format!(
                            "routed tensor '{}' failed expert-layout validation: {}",
                            tensor_name, message
                        ))
                    })?;
            if geometry.non_expert_dimensions.len() < 2 {
                return Err(CudaDynamicExpertError::Unsupported(format!(
                    "routed tensor '{}' has fewer than two non-expert dimensions for callback slicing",
                    tensor_name
                )));
            }
            let ne0 = usize::try_from(geometry.non_expert_dimensions[0]).map_err(|_| {
                CudaDynamicExpertError::Unsupported(format!(
                    "routed tensor '{}' dimension 0 exceeds usize",
                    tensor_name
                ))
            })?;
            let ne1 = usize::try_from(geometry.non_expert_dimensions[1]).map_err(|_| {
                CudaDynamicExpertError::Unsupported(format!(
                    "routed tensor '{}' dimension 1 exceeds usize",
                    tensor_name
                ))
            })?;
            if ne0 == 0 || ne1 == 0 {
                return Err(CudaDynamicExpertError::Unsupported(format!(
                    "routed tensor '{}' has a zero dimension",
                    tensor_name
                )));
            }
            let dtype = DType::from_ggml(descriptor.ggml_type.as_u32() as i32).map_err(|_| {
                CudaDynamicExpertError::Unsupported(format!(
                    "routed tensor '{}' has unsupported GGML dtype {}",
                    tensor_name,
                    descriptor.ggml_type.name()
                ))
            })?;
            if !validated_cuda_routed_dtype(dtype) {
                return Err(CudaDynamicExpertError::Unsupported(format!(
                    "callback-scoped CUDA dynamic experts support validated routed dtypes F32, Q4_K, Q5_0, Q8_0, MXFP4; routed tensor '{}' has dtype {}",
                    tensor_name,
                    dtype.name()
                )));
            }
            let shape = [ne0, ne1];
            let slice_bytes = routed_slice_bytes(dtype, shape, tensor_name)?;
            if let Some(total) = descriptor.byte_length {
                let expected_total =
                    slice_bytes
                        .checked_mul(u64::from(n_expert))
                        .ok_or_else(|| {
                            CudaDynamicExpertError::Unsupported(format!(
                                "routed tensor '{}' total byte arithmetic overflow",
                                tensor_name
                            ))
                        })?;
                if total != expected_total {
                    return Err(CudaDynamicExpertError::Unsupported(format!(
                        "routed tensor '{}' byte length {} differs from routed slice {} * experts {}",
                        tensor_name, total, slice_bytes, n_expert
                    )));
                }
            }
            metas.push(RoutedTensorMeta {
                name: tensor_name.clone(),
                layer: layer.layer,
                n_expert,
                dtype,
                shape,
                slice_bytes,
            });
        }
        if metas.is_empty() {
            continue;
        }
        metas.sort_by(|left, right| left.name.cmp(&right.name));
        by_layer.insert(layer.layer, metas);
    }
    if by_layer.is_empty() {
        return Err(CudaDynamicExpertError::Unsupported(
            "model catalog contains no routed expert layers".to_string(),
        ));
    }
    Ok(by_layer)
}

fn validated_cuda_routed_dtype(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32 | DType::Q4_K | DType::Q5_0 | DType::Q8_0 | DType::MXFP4
    )
}

fn routed_slice_bytes(
    dtype: DType,
    shape: [usize; 2],
    tensor_name: &str,
) -> Result<u64, CudaDynamicExpertError> {
    let block_len = dtype.block_len();
    if block_len == 0 || !shape[0].is_multiple_of(block_len) {
        return Err(CudaDynamicExpertError::Unsupported(format!(
            "routed tensor '{}' dim0 {} is not a multiple of {} block length {}",
            tensor_name,
            shape[0],
            dtype.name(),
            block_len
        )));
    }
    let blocks_per_row = (shape[0] / block_len) as u64;
    let row_bytes = blocks_per_row
        .checked_mul(dtype.type_size() as u64)
        .ok_or_else(|| {
            CudaDynamicExpertError::Unsupported(format!(
                "routed tensor '{}' row byte arithmetic overflow",
                tensor_name
            ))
        })?;
    row_bytes.checked_mul(shape[1] as u64).ok_or_else(|| {
        CudaDynamicExpertError::Unsupported(format!(
            "routed tensor '{}' slice byte arithmetic overflow",
            tensor_name
        ))
    })
}

/// Verify that a bridge's model identity matches the loaded native model.
pub fn verify_cuda_dynamic_bridge_model(
    bridge: &CudaDynamicExpertBridge,
    model: &ForgeCoreModel,
) -> Result<(), CudaDynamicExpertError> {
    let source = GgufDataSource::open(model.path())?;
    let actual = expert_model_id(source.model());
    if actual != bridge.model_id {
        return Err(CudaDynamicExpertError::ModelMismatch(format!(
            "bridge model={}, forge-core model={actual}",
            bridge.model_id
        )));
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_async_transfer_policy_is_bounded() {
        assert!(ProviderExpertTransferPolicy {
            max_pending_jobs: 0,
            max_staging_bytes: 1,
        }
        .validate()
        .is_err());
        assert!(ProviderExpertTransferPolicy {
            max_pending_jobs: 1,
            max_staging_bytes: 0,
        }
        .validate()
        .is_err());
        assert!(ProviderExpertTransferPolicy {
            max_pending_jobs: 4,
            max_staging_bytes: 64 * 1024 * 1024,
        }
        .validate()
        .is_ok());
    }

    #[test]
    fn validated_cuda_routed_dtype_policy_is_strict() {
        for dtype in [
            DType::F32,
            DType::Q4_K,
            DType::Q5_0,
            DType::Q8_0,
            DType::MXFP4,
        ] {
            assert!(validated_cuda_routed_dtype(dtype), "{}", dtype.name());
        }
        for dtype in [
            DType::F16,
            DType::BF16,
            DType::Q4_0,
            DType::Q5_K,
            DType::Q6_K,
        ] {
            assert!(!validated_cuda_routed_dtype(dtype), "{}", dtype.name());
        }
    }

    #[test]
    fn routed_slice_bytes_use_exact_ggml_block_geometry() {
        assert_eq!(
            routed_slice_bytes(DType::F32, [2048, 1408], "f32").expect("F32 slice"),
            2048 * 1408 * 4
        );
        assert_eq!(
            routed_slice_bytes(DType::Q4_K, [2048, 1408], "q4k").expect("Q4_K slice"),
            1_622_016
        );
        assert_eq!(
            routed_slice_bytes(DType::Q8_0, [1408, 2048], "q8").expect("Q8_0 slice"),
            3_063_808
        );
        assert_eq!(
            routed_slice_bytes(DType::Q5_0, [1408, 2048], "q5").expect("Q5_0 slice"),
            1_982_464
        );
        assert!(matches!(
            routed_slice_bytes(DType::Q4_K, [2047, 1408], "unaligned"),
            Err(CudaDynamicExpertError::Unsupported(_))
        ));
    }
}

#[cfg(test)]
mod residual_state_tests {
    use super::*;

    #[test]
    fn residual_state_detects_outstanding_windows_bytes_and_jobs() {
        let clean = CudaDynamicExpertStats::default();
        let residual = CudaDynamicExpertResidualState::from_stats(&clean);
        assert!(residual.is_clean(), "{}", residual.summary());

        let mut dirty = clean.clone();
        dirty.active_windows = 1;
        dirty.device_bytes_outstanding = 64;
        dirty.host_staging_bytes_outstanding = 32;
        dirty.provider_async_submitted_jobs = 3;
        dirty.provider_async_completed_jobs = 1;
        dirty.provider_async_failed_jobs = 1;
        dirty.provider_async_staging_bytes_outstanding = 128;
        dirty.pending_releases = 2;
        let residual = CudaDynamicExpertResidualState::from_stats(&dirty);
        assert!(!residual.is_clean());
        assert_eq!(residual.provider_async_pending_jobs, 1);
        let summary = residual.summary();
        assert!(summary.contains("active_windows=1"));
        assert!(summary.contains("pending_releases=2"));
        assert!(summary.contains("provider_async_pending_jobs=1"));

        let mut finished = dirty.clone();
        finished.active_windows = 0;
        finished.pending_releases = 0;
        finished.device_bytes_outstanding = 0;
        finished.host_staging_bytes_outstanding = 0;
        finished.provider_async_staging_bytes_outstanding = 0;
        finished.provider_async_completed_jobs = 2;
        let residual = CudaDynamicExpertResidualState::from_stats(&finished);
        assert!(residual.is_clean(), "{}", residual.summary());
        assert_eq!(residual.provider_async_failed_jobs, 1);
    }
}

#[cfg(test)]
mod adaptive_transfer_tests {
    use super::*;

    #[test]
    fn adaptive_pending_limit_grows_shrinks_and_respects_staging_ceiling() {
        let static_policy = ProviderExpertTransferPolicy {
            max_pending_jobs: 2,
            max_staging_bytes: 16 * 1024,
        };
        let adaptive = AdaptiveResidencyPolicy {
            enabled: true,
            min_pending_expert_transfers: 1,
            max_pending_expert_transfers: 8,
        };
        let shared = Arc::new(Mutex::new(CudaDynamicExpertShared::default()));
        // 20 items * 1 KiB, staging limit 16 KiB -> staging slots 16, item
        // cap 20, adaptive max 8, so ceiling is 8 and initial static depth 2.
        let (limit, reported, decision) = choose_provider_effective_pending_limit(
            &static_policy,
            Some(&adaptive),
            20,
            1024,
            &shared,
        );
        assert_eq!(limit, 2);
        assert_eq!(reported, Some(2));
        assert!(decision.unwrap().contains("hold"));

        {
            let mut state = shared.lock().unwrap();
            state.stats.provider_async_reaped_completed_jobs = 3;
        }
        let (limit, _, decision) = choose_provider_effective_pending_limit(
            &static_policy,
            Some(&adaptive),
            20,
            1024,
            &shared,
        );
        assert_eq!(limit, 4);
        assert!(decision.unwrap().contains("grow"));
        {
            let mut state = shared.lock().unwrap();
            state.stats.provider_async_reaped_completed_jobs = 5;
        }
        let (limit, _, _) = choose_provider_effective_pending_limit(
            &static_policy,
            Some(&adaptive),
            20,
            1024,
            &shared,
        );
        assert_eq!(limit, 8); // reached adaptive ceiling
        {
            let mut state = shared.lock().unwrap();
            state.stats.provider_async_blocking_drains = 1;
        }
        let (limit, _, decision) = choose_provider_effective_pending_limit(
            &static_policy,
            Some(&adaptive),
            20,
            1024,
            &shared,
        );
        assert_eq!(limit, 4);
        assert!(decision.unwrap().contains("shrink"));
        let stats = shared.lock().unwrap().stats.clone();
        assert!(stats.provider_async_adaptive_residency_enabled);
        assert_eq!(stats.provider_async_adaptive_windows, 4);
        assert_eq!(stats.provider_async_adaptive_grow_steps, 2);
        assert_eq!(stats.provider_async_adaptive_shrink_steps, 1);
        assert_eq!(stats.provider_async_effective_pending_limit, 4);
        assert_eq!(stats.provider_async_effective_pending_limit_min, 2);
        assert_eq!(stats.provider_async_effective_pending_limit_max, 8);
        assert!(stats.provider_async_adaptive_last_decision.is_some());

        // Staging byte budget caps the ceiling below the adaptive bound.
        let tight_static = ProviderExpertTransferPolicy {
            max_pending_jobs: 2,
            max_staging_bytes: 4 * 1024,
        };
        let shared_tight = Arc::new(Mutex::new(CudaDynamicExpertShared::default()));
        let (limit, _, decision) = choose_provider_effective_pending_limit(
            &tight_static,
            Some(&adaptive),
            20,
            1024,
            &shared_tight,
        );
        assert_eq!(limit, 2);
        assert!(decision.is_some());

        // Disabled adaptive policy preserves static behavior exactly.
        let mut disabled = adaptive;
        disabled.enabled = false;
        let (limit, reported, decision) = choose_provider_effective_pending_limit(
            &static_policy,
            Some(&disabled),
            20,
            1024,
            &shared,
        );
        assert_eq!(limit, static_policy.max_pending_jobs);
        assert_eq!(reported, None);
        assert!(decision.is_none());
    }
}

#[cfg(test)]
mod callback_upload_lifecycle_tests {
    use super::*;

    #[test]
    fn callback_upload_stage_labels_cover_required_lifecycle_states() {
        let cases = [
            (
                CudaDynamicExpertCallbackUploadStage::CallbackActive,
                "callback_active",
            ),
            (
                CudaDynamicExpertCallbackUploadStage::SubmissionNotStarted,
                "submission_not_started",
            ),
            (
                CudaDynamicExpertCallbackUploadStage::UploadSubmitted,
                "upload_submitted",
            ),
            (
                CudaDynamicExpertCallbackUploadStage::CancellationRequested,
                "cancellation_requested",
            ),
            (
                CudaDynamicExpertCallbackUploadStage::NonInterruptibleUploadPending,
                "non_interruptible_upload_pending",
            ),
            (
                CudaDynamicExpertCallbackUploadStage::CallbackReturnedWhilePending,
                "callback_returned_while_pending",
            ),
            (
                CudaDynamicExpertCallbackUploadStage::AbandonedRetained,
                "abandoned_retained",
            ),
            (
                CudaDynamicExpertCallbackUploadStage::OwnerThreadRetirementPending,
                "owner_thread_retirement_pending",
            ),
            (
                CudaDynamicExpertCallbackUploadStage::CompletionObserved,
                "completion_observed",
            ),
            (
                CudaDynamicExpertCallbackUploadStage::ShutdownBlocked,
                "shutdown_blocked",
            ),
            (
                CudaDynamicExpertCallbackUploadStage::FailedRetainedRestartRequired,
                "failed_retained_restart_required",
            ),
            (
                CudaDynamicExpertCallbackUploadStage::FullyReleasedTerminal,
                "fully_released_terminal",
            ),
        ];
        for (stage, label) in cases {
            assert_eq!(stage.label(), label);
            assert_eq!(
                serde_json::to_value(stage).expect("serialize stage"),
                serde_json::Value::String(label.to_string())
            );
        }
    }

    #[test]
    fn callback_upload_report_and_drain_report_serde_preserve_truthful_flags() {
        let report = CudaDynamicExpertCallbackUploadReport {
            schema_version: CUDA_DYNAMIC_EXPERT_SCHEMA_VERSION,
            upload_id: 7,
            window_id: 3,
            layer: 1,
            tensor_name: "blk.1.ffn_gate_exps.weight".to_string(),
            expert: 2,
            byte_size: 64,
            stage: CudaDynamicExpertCallbackUploadStage::CallbackReturnedWhilePending,
            callback_active: false,
            submission_not_started: false,
            upload_submitted: true,
            cancellation_requested: true,
            non_interruptible_pending: true,
            callback_returned_pending: true,
            abandoned: true,
            abandoned_retained: true,
            owner_thread_retirement_pending: true,
            completion_observed: false,
            shutdown_blocked: true,
            failed_retained_restart_required: false,
            fully_released_terminal: false,
            cancellation_outcome: Some(
                CudaCancellationOutcome::CancellationRequestedNotInterruptible,
            ),
            provider_runtime_epoch: Some(5),
            provider_job_id: Some(9),
            provider_job_generation: Some(1),
            terminal_error: None,
        };
        let value = serde_json::to_value(&report).expect("serialize upload report");
        assert_eq!(value["stage"], "callback_returned_while_pending");
        assert_eq!(value["callback_returned_pending"], true);
        assert_eq!(value["abandoned_retained"], true);
        assert_eq!(value["owner_thread_retirement_pending"], true);
        assert_eq!(value["shutdown_blocked"], true);
        assert_eq!(value["fully_released_terminal"], false);
        assert_eq!(
            value["cancellation_outcome"],
            "cancellation_requested_not_interruptible"
        );
        let decoded: CudaDynamicExpertCallbackUploadReport =
            serde_json::from_value(value).expect("deserialize upload report");
        assert_eq!(decoded, report);

        let drain = CudaDynamicExpertCallbackUploadDrainReport {
            schema_version: CUDA_DYNAMIC_EXPERT_SCHEMA_VERSION,
            pending_before: 2,
            pending_after: 1,
            released_now: 1,
            failed_retained: 0,
            errors: vec!["owner-thread drain retry".to_string()],
            shutdown_blocked: true,
            process_restart_required: false,
        };
        let value = serde_json::to_value(&drain).expect("serialize drain");
        assert_eq!(value["pending_before"], 2);
        assert_eq!(value["released_now"], 1);
        assert_eq!(value["shutdown_blocked"], true);
        assert_eq!(
            serde_json::from_value::<CudaDynamicExpertCallbackUploadDrainReport>(value)
                .expect("deserialize drain"),
            drain
        );
        let busy = CudaDynamicExpertError::Busy("pending".to_string()).to_string();
        assert!(busy.contains("pending"));
        let unavailable =
            CudaDynamicExpertError::DeviceUnavailable("restart".to_string()).to_string();
        assert!(unavailable.contains("restart"));
    }

    #[test]
    fn callback_upload_cancellation_handle_is_cloneable_and_independent_per_bridge() {
        let first = CudaDynamicExpertUploadCancellation::new();
        let clone = first.clone();
        let second = CudaDynamicExpertUploadCancellation::new();
        assert!(!first.is_requested());
        assert!(!second.is_requested());
        clone.request_cancel();
        assert!(first.is_requested());
        assert!(clone.is_requested());
        assert!(!second.is_requested());
        first.clear();
        assert!(!first.is_requested());
        assert!(!clone.is_requested());
    }

    #[test]
    fn residual_state_includes_callback_upload_lifecycle_and_shutdown_gate() {
        let clean = CudaDynamicExpertStats::default();
        let residual = CudaDynamicExpertResidualState::from_stats(&clean);
        assert!(residual.is_clean(), "{}", residual.summary());

        let mut dirty = clean.clone();
        dirty.callback_active = true;
        dirty.callback_upload_pending_uploads = 2;
        dirty.callback_upload_abandoned_retained_jobs = 1;
        dirty.callback_upload_owner_thread_retirement_pending_jobs = 2;
        dirty.callback_upload_failed_retained_jobs = 1;
        dirty.callback_upload_process_restart_required = true;
        dirty.callback_upload_shutdown_blocked = true;
        dirty.provider_async_submitted_jobs = 2;
        let residual = CudaDynamicExpertResidualState::from_stats(&dirty);
        assert!(!residual.is_clean());
        assert!(residual.callback_active);
        assert_eq!(residual.callback_upload_pending_uploads, 2);
        assert_eq!(residual.callback_upload_abandoned_retained_jobs, 1);
        assert_eq!(
            residual.callback_upload_owner_thread_retirement_pending_jobs,
            2
        );
        assert_eq!(residual.callback_upload_failed_retained_jobs, 1);
        assert!(residual.callback_upload_process_restart_required);
        assert!(residual.callback_upload_shutdown_blocked);
        assert_eq!(residual.provider_async_pending_jobs, 2);
        let summary = residual.summary();
        assert!(summary.contains("pending_callback_uploads=2"));
        assert!(summary.contains("callback_active=true"));
        assert!(summary.contains("process_restart_required=true"));

        let mut finished = clean;
        finished.provider_async_submitted_jobs = 3;
        finished.provider_async_completed_jobs = 3;
        finished.provider_async_failed_jobs = 1;
        finished.callback_upload_fully_released_terminal_jobs = 3;
        let residual = CudaDynamicExpertResidualState::from_stats(&finished);
        assert!(residual.is_clean(), "{}", residual.summary());
    }
}
