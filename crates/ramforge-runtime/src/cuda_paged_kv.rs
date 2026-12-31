//! RAMforge device-tier paged-KV pool/ownership manager for forgeCORE R14.
//!
//! RAMforge owns allocation policy, block-pool states and reuse/eviction,
//! sequence ownership/mapping validation, assignment generations,
//! device-budget accounting and owner-allocation lifetime. forgeCORE owns
//! native resource identity/validation, native generations, leases, sequence
//! table validation and native attention/store execution.
//!
//! Blocks move through explicit `free`, `reserved`, `mapped` and
//! `pending-release` states. Sequences may share read-only prefix blocks via
//! forgeCORE R14 `fork_sequence`; writes to shared or immutable blocks require
//! transactional `cow_prepare_write` through native D2D copies. Normal
//! sequence completion can retain a bounded free LRU pool (`max_free_blocks`);
//! only free blocks that are natively quiescent (no sequence refs, leases,
//! operations or owner views left over) can be reused or evicted. Deferred
//! releases stay charged until forgeCORE's exact per-resource completion
//! reports `Destroyed` and the native owner view disappears; drain then
//! finalizes them.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use forge_core::{
    GpuBuffer, GpuDeviceId, GpuError, GpuMemoryAccess,
    GpuOperationObservation, GpuOperationSafetyState, GpuOwnerRetirementObservation,
    GpuOwnerRetirementOutcome, GpuOwnerRetirementQueue, GpuPagedKvBlockDescriptor,
    GpuPagedKvBlockObservation, GpuPagedKvCopyObservation, GpuPagedKvCopyState,
    GpuPagedKvCowDestination, GpuPagedKvLayout, GpuPagedKvLayoutDerived,
    GpuPagedKvMirrorIntegrityObservation, GpuPagedKvScratchObservation,
    GpuPagedKvSequenceObservation, GpuPagedKvState, GpuRuntime, GpuRuntimeStats, GpuStream,
    GpuStreamKind, GpuTransferDirection, GpuTransferRequest, MemoryMutationIntegrityObservation,
    NativeStreamingLease,
    NativeStreamingObservation, NativeStreamingOperationLease, NativeStreamingReleaseCompletion,
    NativeStreamingReleaseObservation, NativeStreamingReleaseOutcome, NativeStreamingReleaseState,
    NativeStreamingResourceRef, NativeStreamingState,
    CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION, CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION,
    CUDA_PAGED_KV_PRESSURE_RECLAMATION_CONTRACT_VERSION, GPU_CANCELLATION_CONTRACT_VERSION,
    GPU_OWNER_RETIREMENT_CONTRACT_VERSION, GPU_SESSION_RETIREMENT_CONTRACT_VERSION,
    PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION,
};

use ramforge_core::MetadataValue;

use crate::context_config::KvCacheType;
use crate::device_budget::{DeviceBudgetError, DeviceBudgetSnapshot, DeviceMemoryBudget};
use crate::forgecore::{ForgeCoreModelMetadata, ForgeCoreSession, ProviderSafetyObservation};
use crate::gpu_runtime::{
    GpuAdapterError, GpuDeviceSnapshot, R12GpuRuntime, R12GpuRuntimeReport, R12PagedKvProbeResult,
};
use crate::model_architecture::{inspect_architecture, ModelArchitecture};

pub const CUDA_PAGED_KV_SCHEMA_VERSION: u32 = 1;
pub const CUDA_PAGED_KV_CONTRACT_VERSION: u32 = 1;
pub const CUDA_PAGED_KV_DIAGNOSTIC_SCHEMA_VERSION: u32 = 1;
pub const CUDA_PAGED_KV_SUPPORTED_ARCHITECTURES: [&str; 3] = ["llama", "qwen2", "qwen2moe"];

/// Provider-owned paged-KV guarantees consumed by RAMforge at the current pin:
/// populated sequence fork, mutation-integrity/mirror coherence, atomic expert
/// group operations and transactional copy/COW destination bytes.
pub const CUDA_PAGED_KV_PROVIDER_FORK_CONTRACT_VERSION: u32 =
    forge_core::CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION;
pub const CUDA_PAGED_KV_PROVIDER_MUTATION_INTEGRITY_CONTRACT_VERSION: u32 =
    PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION;
pub const CUDA_PAGED_KV_PROVIDER_BYTE_TRANSACTION_CONTRACT_VERSION: u32 =
    CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION;
pub const CUDA_PAGED_KV_PROVIDER_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION: u32 =
    forge_core::NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION;

/// Structured, bounded classification for CUDA paged-KV model/config
/// compatibility. It classifies failures without exposing raw native internals;
/// the existing typed errors and human-readable detail remain unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaPagedKvCompatibilityCode {
    Supported,
    InvalidBlockConfiguration,
    InvalidVramConfiguration,
    UnsupportedKvDtype,
    ModelMetadataUnavailable,
    ModelMetadataMismatch,
    UnsupportedArchitecture,
    UnsupportedAttentionLayout,
    MissingGeometryMetadata,
    InvalidHeadGeometry,
    UnsupportedHeadDimension,
    InvalidLayout,
}

impl CudaPagedKvCompatibilityCode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Supported => "supported",
            Self::InvalidBlockConfiguration => "invalid_block_configuration",
            Self::InvalidVramConfiguration => "invalid_vram_configuration",
            Self::UnsupportedKvDtype => "unsupported_kv_dtype",
            Self::ModelMetadataUnavailable => "model_metadata_unavailable",
            Self::ModelMetadataMismatch => "model_metadata_mismatch",
            Self::UnsupportedArchitecture => "unsupported_architecture",
            Self::UnsupportedAttentionLayout => "unsupported_attention_layout",
            Self::MissingGeometryMetadata => "missing_geometry_metadata",
            Self::InvalidHeadGeometry => "invalid_head_geometry",
            Self::UnsupportedHeadDimension => "unsupported_head_dimension",
            Self::InvalidLayout => "invalid_layout",
        }
    }
}

/// Bounded compatibility diagnostic included in read-only readiness reports.
/// `detected_features` is limited to stable, known feature tags read from GGUF
/// metadata; `detail` explains the failing condition and relevant config.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvCompatibilityDiagnostic {
    pub schema_version: u32,
    pub code: CudaPagedKvCompatibilityCode,
    pub architecture: Option<String>,
    pub plan_architecture: Option<String>,
    pub supported_architectures: Vec<String>,
    pub detected_features: Vec<String>,
    pub block_tokens: u32,
    pub kv_type_k: String,
    pub kv_type_v: String,
    pub detail: String,
}

impl CudaPagedKvCompatibilityDiagnostic {
    fn new(
        code: CudaPagedKvCompatibilityCode,
        architecture: Option<String>,
        plan_architecture: Option<String>,
        detected_features: Vec<String>,
        config: &CudaPagedKvConfig,
        detail: String,
    ) -> Self {
        Self {
            schema_version: CUDA_PAGED_KV_DIAGNOSTIC_SCHEMA_VERSION,
            code,
            architecture,
            plan_architecture,
            supported_architectures: CUDA_PAGED_KV_SUPPORTED_ARCHITECTURES
                .iter()
                .map(|value| (*value).to_string())
                .collect(),
            detected_features,
            block_tokens: config.block_tokens,
            kv_type_k: config.kv_type_k.label().to_string(),
            kv_type_v: config.kv_type_v.label().to_string(),
            detail,
        }
    }
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CudaPagedKvError {
    #[error("invalid CUDA paged-KV configuration: {0}")]
    InvalidConfiguration(String),
    #[error("unsupported CUDA paged-KV request: {0}")]
    Unsupported(String),
    #[error("CUDA paged-KV device unavailable: {0}")]
    DeviceUnavailable(String),
    #[error("CUDA paged-KV invalid layout: {0}")]
    InvalidLayout(String),
    #[error("CUDA paged-KV invalid sequence: {0}")]
    InvalidSequence(String),
    #[error("CUDA paged-KV stale generation: {0}")]
    StaleGeneration(String),
    #[error("CUDA paged-KV block not found: {0}")]
    BlockNotFound(String),
    #[error("CUDA paged-KV block in use: {0}")]
    BlockInUse(String),
    #[error("CUDA paged-KV busy: {0}")]
    Busy(String),
    #[error("CUDA paged-KV pending release timeout: {0}")]
    PendingReleaseTimeout(String),
    #[error("CUDA paged-KV copy failed: {0}")]
    CopyFailed(String),
    #[error("CUDA paged-KV copy retirement pending on owner-thread drain: {0}")]
    CopyPendingRetirement(String),
    #[error("CUDA paged-KV cleanup incomplete: {0}")]
    CleanupIncomplete(String),
    #[error("CUDA paged-KV out of memory: {0}")]
    OutOfMemory(String),
    #[error("CUDA paged-KV device budget: {0}")]
    Budget(String),
    #[error("CUDA paged-KV prefix sharing/COW is unsupported: {0}")]
    UnsupportedCow(String),
    #[error("CUDA paged-KV native error: {0}")]
    Native(String),
    #[error("CUDA paged-KV runtime shut down")]
    Shutdown,
    #[error("CUDA paged-KV internal error: {0}")]
    Internal(String),
    #[error("CUDA paged-KV operation failed and provider destination bytes were rolled back (FailedRolledBack): {0}")]
    FailedRolledBack(String),
    #[error("CUDA paged-KV operation failed with retained provider resources requiring process restart (FailedRetained/ProcessRestart): {0}")]
    FailedRetained(String),
}

impl From<DeviceBudgetError> for CudaPagedKvError {
    fn from(error: DeviceBudgetError) -> Self {
        Self::Budget(error.to_string())
    }
}

impl From<GpuAdapterError> for CudaPagedKvError {
    fn from(error: GpuAdapterError) -> Self {
        match error {
            GpuAdapterError::InvalidArgument(message) => Self::InvalidConfiguration(message),
            GpuAdapterError::Unsupported(message) => Self::Unsupported(message),
            GpuAdapterError::DeviceUnavailable(message) => Self::DeviceUnavailable(message),
            GpuAdapterError::OutOfMemory(message) => Self::OutOfMemory(message),
            GpuAdapterError::Busy(message) => Self::Busy(message),
            GpuAdapterError::StaleGeneration(message) => Self::StaleGeneration(message),
            GpuAdapterError::NotFound(message) => Self::BlockNotFound(message),
            GpuAdapterError::Budget(message) => Self::Budget(message),
            GpuAdapterError::Internal(message) => Self::Native(message),
            GpuAdapterError::Shutdown => Self::Shutdown,
            GpuAdapterError::InvalidState(message) => Self::Native(message),
        }
    }
}

fn map_forge_gpu_error(
    operation: &str,
    error: crate::forgecore::ForgeCoreAdapterError,
) -> CudaPagedKvError {
    let text = format!("{operation}: {error}");
    let lower = error.to_string().to_ascii_lowercase();
    if lower.contains("busy") {
        CudaPagedKvError::Busy(text)
    } else if lower.contains("stale") {
        CudaPagedKvError::StaleGeneration(text)
    } else if lower.contains("not found") || lower.contains("missing") {
        CudaPagedKvError::BlockNotFound(text)
    } else if lower.contains("unsupported") {
        CudaPagedKvError::Unsupported(text)
    } else if lower.contains("out of memory") || lower.contains("allocation failed") {
        CudaPagedKvError::OutOfMemory(text)
    } else if lower.contains("invalid") {
        CudaPagedKvError::InvalidConfiguration(text)
    } else {
        CudaPagedKvError::Native(text)
    }
}

impl From<GpuError> for CudaPagedKvError {
    fn from(error: GpuError) -> Self {
        match error {
            GpuError::InvalidArgument(message) => Self::InvalidConfiguration(message),
            GpuError::NotFound(message) => Self::BlockNotFound(message),
            GpuError::StaleGeneration(message) => Self::StaleGeneration(message),
            GpuError::Unsupported(message) => Self::Unsupported(message),
            GpuError::DeviceUnavailable(message) | GpuError::DeviceNotInitialized(message) => {
                Self::DeviceUnavailable(message)
            }
            GpuError::OutOfMemory(message) => Self::OutOfMemory(message),
            GpuError::Busy(message) => Self::Busy(message),
            GpuError::Misaligned(message) | GpuError::SizeMismatch(message) => {
                Self::InvalidLayout(message)
            }
            GpuError::Cuda(message)
            | GpuError::Internal(message)
            | GpuError::NotReady(message)
            | GpuError::Io(message) => Self::Native(message),
            GpuError::CancellationUnsupported(message) => Self::Unsupported(message),
            GpuError::NotHostAccessible(message)
            | GpuError::NotDeviceAccessible(message)
            | GpuError::AlreadyReleased(message)
            | GpuError::InvalidState(message) => Self::Native(message),
            GpuError::Shutdown => Self::Shutdown,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaPagedKvEvictionPolicy {
    /// Do not reclaim free blocks; reject allocation when budget is full.
    Reject,
    /// Deterministically reclaim the least-recently-used free, quiescent
    /// blocks. Mapped, reserved, blocked-by-lease and pending-release blocks
    /// are never evicted.
    #[default]
    EvictFreeLru,
}

impl CudaPagedKvEvictionPolicy {
    pub fn label(self) -> &'static str {
        match self {
            Self::Reject => "reject",
            Self::EvictFreeLru => "evict-free-lru",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "reject" => Some(Self::Reject),
            "evict-free-lru" | "evictfreelru" | "lru" => Some(Self::EvictFreeLru),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvConfig {
    pub block_tokens: u32,
    pub kv_type_k: KvCacheType,
    pub kv_type_v: KvCacheType,
    /// Capacity of the RAMforge-owned paged-KV VRAM ledger. `None` uses the
    /// device free bytes observed when the session/paged-KV attachment opens.
    pub vram_budget_bytes: Option<u64>,
    pub vram_headroom_bytes: u64,
    /// Optional R12.0 CUDA device selector (`cuda:0`, `0`, name/UUID suffix).
    pub device_selector: Option<String>,
    /// Maximum number of free registered blocks retained for reuse after a
    /// sequence completes normally. `0` preserves M1 behavior: all blocks are
    /// physically released at sequence end.
    #[serde(default)]
    pub max_free_blocks: u32,
    /// Deterministic policy used when a new allocation needs VRAM capacity.
    #[serde(default)]
    pub eviction_policy: CudaPagedKvEvictionPolicy,
}

impl Default for CudaPagedKvConfig {
    fn default() -> Self {
        Self {
            block_tokens: 3,
            kv_type_k: KvCacheType::F16,
            kv_type_v: KvCacheType::F16,
            vram_budget_bytes: None,
            vram_headroom_bytes: 128 * 1024 * 1024,
            device_selector: None,
            max_free_blocks: 0,
            eviction_policy: CudaPagedKvEvictionPolicy::EvictFreeLru,
        }
    }
}

fn config_validation_failure(
    config: &CudaPagedKvConfig,
) -> Option<(CudaPagedKvCompatibilityCode, String)> {
    if config.block_tokens == 0 {
        return Some((
            CudaPagedKvCompatibilityCode::InvalidBlockConfiguration,
            "block_tokens must be greater than zero".to_string(),
        ));
    }
    if config.kv_type_k != config.kv_type_v {
        return Some((
            CudaPagedKvCompatibilityCode::UnsupportedKvDtype,
            format!(
                "model-level CUDA paged KV requires equal K/V formats; got {} / {}",
                config.kv_type_k.label(),
                config.kv_type_v.label()
            ),
        ));
    }
    if config.kv_type_k.is_quantized() {
        return Some((
            CudaPagedKvCompatibilityCode::UnsupportedKvDtype,
            format!(
                "quantized KV dtype {} is unsupported; CUDA paged KV supports F32/F16/BF16 only",
                config.kv_type_k.label()
            ),
        ));
    }
    if let Some(capacity) = config.vram_budget_bytes {
        if capacity == 0 {
            return Some((
                CudaPagedKvCompatibilityCode::InvalidVramConfiguration,
                "vram_budget_bytes must be greater than zero when specified".to_string(),
            ));
        }
        if config.vram_headroom_bytes > capacity {
            return Some((
                CudaPagedKvCompatibilityCode::InvalidVramConfiguration,
                format!(
                    "vram_headroom_bytes {} exceeds vram_budget_bytes {}",
                    config.vram_headroom_bytes, capacity
                ),
            ));
        }
    }
    None
}

pub(crate) fn paged_kv_block_count_for_tokens(tokens: u32, block_tokens: u32) -> Option<u32> {
    if block_tokens == 0 {
        return None;
    }
    if tokens == 0 {
        return Some(0);
    }
    tokens
        .checked_add(block_tokens - 1)
        .map(|rounded| rounded / block_tokens)
}

fn paged_kv_capacity_tokens_for_blocks(blocks: usize, block_tokens: u32) -> Option<u32> {
    if block_tokens == 0 {
        return None;
    }
    u32::try_from(blocks)
        .ok()?
        .checked_mul(block_tokens)
}

impl CudaPagedKvConfig {
    pub fn validate(&self) -> Result<(), CudaPagedKvError> {
        if let Some((code, detail)) = config_validation_failure(self) {
            return Err(match code {
                CudaPagedKvCompatibilityCode::UnsupportedKvDtype => {
                    CudaPagedKvError::Unsupported(detail)
                }
                _ => CudaPagedKvError::InvalidConfiguration(detail),
            });
        }
        Ok(())
    }
}

pub fn kv_cache_type_to_dtype(kv_type: KvCacheType) -> Result<forge_core::DType, CudaPagedKvError> {
    match kv_type {
        KvCacheType::F32 => Ok(forge_core::DType::F32),
        KvCacheType::F16 => Ok(forge_core::DType::F16),
        KvCacheType::BF16 => Ok(forge_core::DType::BF16),
        other => Err(CudaPagedKvError::Unsupported(format!(
            "KV dtype {} is unsupported for CUDA paged KV; F32/F16/BF16 only",
            other.label()
        ))),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaPagedKvBlockState {
    Free,
    Reserved,
    Mapped,
    PendingRelease,
}

impl CudaPagedKvBlockState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Free => "free",
            Self::Reserved => "reserved",
            Self::Mapped => "mapped",
            Self::PendingRelease => "pending-release",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvLayoutSnapshot {
    pub n_layer: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub head_dim_k: u32,
    pub head_dim_v: u32,
    pub block_tokens: u32,
    pub dtype_k: String,
    pub dtype_v: String,
    pub row_bytes_k: u64,
    pub row_bytes_v: u64,
    pub layer_stride_k: u64,
    pub layer_stride_v: u64,
    pub block_bytes_k: u64,
    pub block_bytes_v: u64,
    pub total_block_bytes: u64,
}

impl CudaPagedKvLayoutSnapshot {
    pub(crate) fn from_layout(layout: &GpuPagedKvLayout, derived: &GpuPagedKvLayoutDerived) -> Self {
        Self {
            n_layer: layout.n_layer,
            n_head: layout.n_head,
            n_head_kv: layout.n_head_kv,
            head_dim_k: layout.head_dim_k,
            head_dim_v: layout.head_dim_v,
            block_tokens: layout.block_tokens,
            dtype_k: layout.dtype_k.name().to_string(),
            dtype_v: layout.dtype_v.name().to_string(),
            row_bytes_k: derived.row_bytes_k,
            row_bytes_v: derived.row_bytes_v,
            layer_stride_k: derived.layer_stride_k,
            layer_stride_v: derived.layer_stride_v,
            block_bytes_k: derived.block_bytes_k,
            block_bytes_v: derived.block_bytes_v,
            total_block_bytes: derived.block_bytes_k.saturating_add(derived.block_bytes_v),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeStreamingObservationSnapshot {
    pub contract_version: u32,
    pub kind: String,
    pub resource_id: u64,
    pub resource_generation: u64,
    pub binding_generation: u64,
    pub tensor_name: Option<String>,
    pub expert: Option<u32>,
    pub layer: Option<u32>,
    pub byte_size: u64,
    pub alignment: u64,
    pub placement: String,
    pub ownership: String,
    pub device: Option<u32>,
    pub immutable: bool,
    pub bound: bool,
    pub release_requested: bool,
    pub active_readers: u32,
    pub active_writers: u32,
    pub inflight_operations: u32,
    pub consume_count: u64,
    pub read_count: u64,
    pub write_count: u64,
    pub copied_bytes: u64,
    pub direct_pointer_binding_verified: bool,
    pub bound_backend_name: Option<String>,
}

impl From<&NativeStreamingObservation> for NativeStreamingObservationSnapshot {
    fn from(value: &NativeStreamingObservation) -> Self {
        Self {
            contract_version: value.contract_version,
            kind: format!("{:?}", value.kind).to_ascii_lowercase(),
            resource_id: value.resource_id,
            resource_generation: value.resource_generation,
            binding_generation: value.binding_generation,
            tensor_name: value.tensor_name.clone(),
            expert: value.expert,
            layer: value.layer,
            byte_size: value.byte_size,
            alignment: value.alignment,
            placement: format!("{:?}", value.placement).to_ascii_lowercase(),
            ownership: format!("{:?}", value.ownership).to_ascii_lowercase(),
            device: value.device.map(|device| device.index()),
            immutable: value.immutable,
            bound: value.bound,
            release_requested: value.release_requested,
            active_readers: value.active_readers,
            active_writers: value.active_writers,
            inflight_operations: value.inflight_operations,
            consume_count: value.consume_count,
            read_count: value.read_count,
            write_count: value.write_count,
            copied_bytes: value.copied_bytes,
            direct_pointer_binding_verified: value.direct_pointer_binding_verified,
            bound_backend_name: value.bound_backend_name.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvReleaseCompletionSnapshot {
    pub contract_version: u32,
    pub resource_id: u64,
    pub resource_generation: u64,
    pub state: String,
    pub release_requested: bool,
    pub retired: bool,
    pub destroyed: bool,
    pub deferred: bool,
    pub outstanding_operations: u32,
    pub outstanding_read_leases: u32,
    pub outstanding_write_leases: u32,
    pub outstanding_retained_references: u32,
}

impl From<NativeStreamingReleaseObservation> for CudaPagedKvReleaseCompletionSnapshot {
    fn from(value: NativeStreamingReleaseObservation) -> Self {
        let state = match &value.state {
            NativeStreamingReleaseState::Active => "active".to_string(),
            NativeStreamingReleaseState::ReleaseRequested => "release_requested".to_string(),
            NativeStreamingReleaseState::Destroyed => "destroyed".to_string(),
            NativeStreamingReleaseState::Failed(message) => format!("failed:{message}"),
        };
        Self {
            contract_version: value.contract_version,
            resource_id: value.resource_id,
            resource_generation: value.resource_generation,
            state,
            release_requested: value.release_requested,
            retired: value.retired,
            destroyed: value.destroyed,
            deferred: value.deferred,
            outstanding_operations: value.outstanding_operations,
            outstanding_read_leases: value.outstanding_read_leases,
            outstanding_write_leases: value.outstanding_write_leases,
            outstanding_retained_references: value.outstanding_retained_references,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvPendingReleaseReport {
    pub schema_version: u32,
    pub finalized: u32,
    pub pending: u32,
    pub pending_blocks: Vec<u64>,
    pub pending_release_bytes: u64,
    pub timed_out: bool,
    pub completions: Vec<CudaPagedKvReleaseCompletionSnapshot>,
}

/// RAMforge translation of forgeCORE's operation-safety outcome for paged-KV
/// copy/COW transactions. `failed_rolled_back` is the successful byte-restore
/// outcome (`FailedRolledBack`, no quarantine/retention); `failed_retained`
/// means provider resources/process quarantine remain (`FailedRetained` +
/// `ProcessRestart`), and RAMforge must not free or reuse affected resources.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvOperationSafety {
    pub provider_state: String,
    pub failed_rolled_back: bool,
    pub failed_retained: bool,
    pub recovery: String,
    pub process_restart_required: bool,
    pub failure: Option<String>,
    pub affected_resources: u32,
    pub retained_operation_leases: u32,
    pub retained_read_leases: u32,
    pub retained_write_leases: u32,
    pub retained_tensors: u32,
    pub retained_transfer_operations: u32,
    #[serde(default)]
    pub context_health: Option<String>,
    #[serde(default)]
    pub context_recovery: Option<String>,
}

impl CudaPagedKvOperationSafety {
    pub fn requires_recovery(&self) -> bool {
        self.failed_retained || self.process_restart_required || self.recovery == "process_restart"
    }
}

fn provider_operation_state_label(state: GpuOperationSafetyState) -> &'static str {
    match state {
        GpuOperationSafetyState::InFlight => "in_flight",
        GpuOperationSafetyState::Completed => "completed",
        GpuOperationSafetyState::FailedRetained => "failed_retained",
        GpuOperationSafetyState::FailedRolledBack => "failed_rolled_back",
        _ => "unknown",
    }
}

fn provider_recovery_label(recovery: forge_core::GpuRecoveryRequirement) -> &'static str {
    match recovery {
        forge_core::GpuRecoveryRequirement::None => "none",
        forge_core::GpuRecoveryRequirement::ProcessRestart => "process_restart",
        _ => "unknown",
    }
}

fn operation_safety_from_provider(
    observation: &GpuOperationObservation,
    provider: &ProviderSafetyObservation,
) -> CudaPagedKvOperationSafety {
    let state = observation.state;
    let failed_retained = state == GpuOperationSafetyState::FailedRetained;
    let provider_requires_recovery = provider.requires_recovery();
    let process_restart_required = failed_retained
        || matches!(
            observation.recovery,
            forge_core::GpuRecoveryRequirement::ProcessRestart
        )
        || provider_requires_recovery
        || provider.requires_process_restart();
    CudaPagedKvOperationSafety {
        provider_state: provider_operation_state_label(state).to_string(),
        failed_rolled_back: state == GpuOperationSafetyState::FailedRolledBack
            && !process_restart_required,
        failed_retained: failed_retained || provider_requires_recovery,
        recovery: if process_restart_required {
            "process_restart".to_string()
        } else {
            provider_recovery_label(observation.recovery).to_string()
        },
        process_restart_required,
        failure: observation
            .failure
            .as_ref()
            .map(|failure| failure.message.clone()),
        affected_resources: observation.affected_resources,
        retained_operation_leases: observation.retained_operation_leases,
        retained_read_leases: observation.retained_read_leases,
        retained_write_leases: observation.retained_write_leases,
        retained_tensors: observation.retained_tensors,
        retained_transfer_operations: observation.retained_transfer_operations,
        context_health: provider.context_health.clone(),
        context_recovery: provider.context_recovery.clone(),
    }
}

fn operation_safety_from_provider_snapshot(
    state_label: &str,
    failure: Option<String>,
    provider: &ProviderSafetyObservation,
) -> CudaPagedKvOperationSafety {
    let provider_requires_recovery = provider.requires_recovery();
    let failed_retained = state_label == "failed_retained" || provider_requires_recovery;
    let process_restart_required =
        failed_retained || provider.requires_process_restart();
    CudaPagedKvOperationSafety {
        provider_state: state_label.to_string(),
        failed_rolled_back: state_label == "failed_rolled_back" && !process_restart_required,
        failed_retained,
        recovery: if process_restart_required {
            "process_restart".to_string()
        } else if state_label == "failed_rolled_back" {
            "none".to_string()
        } else {
            "none".to_string()
        },
        process_restart_required,
        failure,
        affected_resources: 0,
        retained_operation_leases: 0,
        retained_read_leases: 0,
        retained_write_leases: 0,
        retained_tensors: 0,
        retained_transfer_operations: 0,
        context_health: provider.context_health.clone(),
        context_recovery: provider.context_recovery.clone(),
    }
}

fn completed_operation_safety(session: &ForgeCoreSession) -> CudaPagedKvOperationSafety {
    operation_safety_from_provider_snapshot(
        "completed",
        None,
        &session.provider_safety_observation(),
    )
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvMirrorIntegritySnapshot {
    pub contract_version: u32,
    pub coherence: String,
    pub native_registered_blocks: u32,
    pub mirrored_registered_blocks: u32,
    pub native_active_sequences: u32,
    pub mirrored_sequences: u32,
    pub checked_sequences: u32,
    pub native_committed_tokens: u64,
    pub mirrored_committed_tokens: u64,
    pub committed_lag_sequences: u32,
    pub native_block_references: u64,
    pub mirrored_block_references: u64,
    pub detail: Option<String>,
}

impl From<GpuPagedKvMirrorIntegrityObservation> for CudaPagedKvMirrorIntegritySnapshot {
    fn from(value: GpuPagedKvMirrorIntegrityObservation) -> Self {
        let coherence = match value.coherence {
            forge_core::GpuPagedKvMirrorCoherence::Coherent => "coherent",
            forge_core::GpuPagedKvMirrorCoherence::Inconsistent => "inconsistent",
            _ => "unknown",
        };
        Self {
            contract_version: value.contract_version,
            coherence: coherence.to_string(),
            native_registered_blocks: value.native_registered_blocks,
            mirrored_registered_blocks: value.mirrored_registered_blocks,
            native_active_sequences: value.native_active_sequences,
            mirrored_sequences: value.mirrored_sequences,
            checked_sequences: value.checked_sequences,
            native_committed_tokens: value.native_committed_tokens,
            mirrored_committed_tokens: value.mirrored_committed_tokens,
            committed_lag_sequences: value.committed_lag_sequences,
            native_block_references: value.native_block_references,
            mirrored_block_references: value.mirrored_block_references,
            detail: value.detail,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvMutationIntegritySnapshot {
    pub contract_version: u32,
    pub policy: String,
    pub direct_mutations_allowed: bool,
    pub provider_owned_mutations_required: bool,
    pub paged_kv_session_active: bool,
    pub rejected_generic_mutation_attempts: u64,
}

impl From<MemoryMutationIntegrityObservation> for CudaPagedKvMutationIntegritySnapshot {
    fn from(value: MemoryMutationIntegrityObservation) -> Self {
        let policy = match value.policy {
            forge_core::MemoryMutationPolicy::Native => "native",
            forge_core::MemoryMutationPolicy::ProviderOwnedPagedKv => "provider_owned_paged_kv",
            _ => "unknown",
        };
        Self {
            contract_version: value.contract_version,
            policy: policy.to_string(),
            direct_mutations_allowed: value.direct_mutations_allowed,
            provider_owned_mutations_required: value.provider_owned_mutations_required,
            paged_kv_session_active: value.paged_kv_session_active,
            rejected_generic_mutation_attempts: value.rejected_generic_mutation_attempts,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvCopyReport {
    pub schema_version: u32,
    pub contract_version: u32,
    pub source_block_id: u64,
    pub source_resource_id: u64,
    pub source_resource_generation: u64,
    pub destination_block_id: u64,
    pub destination_resource_id: u64,
    pub destination_resource_generation: u64,
    pub k_bytes: u64,
    pub v_bytes: u64,
    pub total_bytes: u64,
    pub async_d2d: bool,
    pub k_direction: String,
    pub v_direction: String,
    pub host_staging_bytes: u64,
    pub completed: bool,
    #[serde(default)]
    pub operation_safety: CudaPagedKvOperationSafety,
}

fn transfer_direction_label(direction: GpuTransferDirection) -> String {
    match direction {
        GpuTransferDirection::HostToDevice => "host_to_device".to_string(),
        GpuTransferDirection::DeviceToHost => "device_to_host".to_string(),
        GpuTransferDirection::DeviceToDevice => "device_to_device".to_string(),
        GpuTransferDirection::HostToHost => "host_to_host".to_string(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvCopyObservationSnapshot {
    pub contract_version: u32,
    pub source_block_id: u64,
    pub source_block_generation: u64,
    pub source_resource_id: u64,
    pub source_resource_generation: u64,
    pub destination_block_id: u64,
    pub destination_block_generation: u64,
    pub destination_resource_id: u64,
    pub destination_resource_generation: u64,
    pub k_bytes: u64,
    pub v_bytes: u64,
    pub total_bytes: u64,
    pub async_d2d: bool,
    pub k_direction: String,
    pub v_direction: String,
    pub host_staging_bytes: u64,
}

impl From<GpuPagedKvCopyObservation> for CudaPagedKvCopyObservationSnapshot {
    fn from(value: GpuPagedKvCopyObservation) -> Self {
        Self {
            contract_version: value.contract_version,
            source_block_id: value.source_block_id,
            source_block_generation: value.source_block_generation,
            source_resource_id: value.source_resource_id,
            source_resource_generation: value.source_resource_generation,
            destination_block_id: value.destination_block_id,
            destination_block_generation: value.destination_block_generation,
            destination_resource_id: value.destination_resource_id,
            destination_resource_generation: value.destination_resource_generation,
            k_bytes: value.k_bytes,
            v_bytes: value.v_bytes,
            total_bytes: value.total_bytes,
            async_d2d: value.async_d2d,
            k_direction: transfer_direction_label(value.k_direction),
            v_direction: transfer_direction_label(value.v_direction),
            host_staging_bytes: value.host_staging_bytes,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvCowReport {
    pub schema_version: u32,
    pub contract_version: u32,
    pub changed: bool,
    pub sequence: CudaPagedKvSequenceSnapshot,
    pub copied_blocks: Vec<CudaPagedKvCopyObservationSnapshot>,
    pub bytes_copied: u64,
    pub host_staging_bytes: u64,
    #[serde(default)]
    pub operation_safety: CudaPagedKvOperationSafety,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvBlockObservationSnapshot {
    pub resource_id: u64,
    pub resource_generation: u64,
    pub block_id: u64,
    pub block_generation: u64,
    pub k_bytes: u64,
    pub v_bytes: u64,
    pub sequence_refs: u32,
    pub mapped_logical_blocks: u32,
    pub device_pointer_verified: bool,
    pub observation: NativeStreamingObservationSnapshot,
}

impl From<GpuPagedKvBlockObservation> for CudaPagedKvBlockObservationSnapshot {
    fn from(value: GpuPagedKvBlockObservation) -> Self {
        Self {
            resource_id: value.block_resource_id(),
            resource_generation: value.observation.resource_generation,
            block_id: value.block_id,
            block_generation: value.block_generation,
            k_bytes: value.k_bytes,
            v_bytes: value.v_bytes,
            sequence_refs: value.sequence_refs,
            mapped_logical_blocks: value.mapped_logical_blocks,
            device_pointer_verified: value.device_pointer_verified,
            observation: NativeStreamingObservationSnapshot::from(&value.observation),
        }
    }
}

// Helper extension because GpuPagedKvBlockObservation exposes resource_id via
// its embedded NativeStreamingObservation.
trait BlockObservationResourceId {
    fn block_resource_id(&self) -> u64;
}

impl BlockObservationResourceId for GpuPagedKvBlockObservation {
    fn block_resource_id(&self) -> u64 {
        self.observation.resource_id
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvLogicalBlockBinding {
    pub logical_index: u32,
    pub logical_start_position: u32,
    pub block_id: u64,
    pub block_generation: u64,
    pub resource_id: u64,
    pub resource_generation: u64,
    pub assignment_generation: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvSequenceSnapshot {
    pub sequence: u32,
    pub managed_generation: u64,
    pub managed_block_ids: Vec<u64>,
    pub managed_committed_tokens: u32,
    pub capacity_tokens: u32,
    pub native_generation: Option<u64>,
    pub native_committed_tokens: Option<u32>,
    pub native_capacity_tokens: Option<u32>,
    pub native_block_ids: Option<Vec<u64>>,
    #[serde(default)]
    pub logical_mapping: Vec<CudaPagedKvLogicalBlockBinding>,
    #[serde(default)]
    pub shared_block_count: u32,
    #[serde(default)]
    pub private_block_count: u32,
    #[serde(default)]
    pub created_tick: u64,
    #[serde(default)]
    pub last_used_tick: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvBlockSnapshot {
    pub block_id: u64,
    pub block_generation: u64,
    pub resource_id: u64,
    pub resource_generation: u64,
    #[serde(default)]
    pub assignment_generation: u64,
    pub reservation_id: u64,
    pub k_bytes: u64,
    pub v_bytes: u64,
    pub sequence: Option<u32>,
    #[serde(default)]
    pub owners: Vec<u32>,
    #[serde(default)]
    pub shared: bool,
    pub state: String,
    pub reservation_state: String,
    #[serde(default)]
    pub reusable: bool,
    #[serde(default)]
    pub reuse_rejection_reason: Option<String>,
    #[serde(default)]
    pub last_used_tick: u64,
    #[serde(default)]
    pub ever_mapped: bool,
    pub owner_k_buffer_id: Option<u64>,
    pub owner_v_buffer_id: Option<u64>,
    pub owner_k_generation: Option<u64>,
    pub owner_v_generation: Option<u64>,
    #[serde(default)]
    pub owner_k_view_count: Option<u32>,
    #[serde(default)]
    pub owner_v_view_count: Option<u32>,
    #[serde(default)]
    pub owner_k_active_readers: Option<u32>,
    #[serde(default)]
    pub owner_v_active_readers: Option<u32>,
    #[serde(default)]
    pub owner_k_active_writers: Option<u32>,
    #[serde(default)]
    pub owner_v_active_writers: Option<u32>,
    #[serde(default)]
    pub owner_k_pending_operations: Option<u32>,
    #[serde(default)]
    pub owner_v_pending_operations: Option<u32>,
    pub deferred_release: bool,
    #[serde(default)]
    pub release_completion: Option<CudaPagedKvReleaseCompletionSnapshot>,
    pub native_observation: Option<CudaPagedKvBlockObservationSnapshot>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvNativeStateSnapshot {
    pub contract_version: u32,
    pub layout: CudaPagedKvLayoutSnapshot,
    pub registered_blocks: u32,
    pub mapped_blocks: u32,
    pub active_sequences: u32,
    pub metadata_transfer_bytes: u64,
    pub native_attention_paged: bool,
    pub total_block_reads: u64,
    pub total_token_writes: u64,
    pub last_table_generation: u64,
    pub registry: NativeStreamingStateSnapshot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeStreamingStateSnapshot {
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

impl From<NativeStreamingState> for NativeStreamingStateSnapshot {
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

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvPoolCounts {
    pub active_sequences: u32,
    pub registered_blocks: u32,
    pub free_blocks: u32,
    pub reserved_blocks: u32,
    pub mapped_blocks: u32,
    #[serde(default)]
    pub shared_mapped_blocks: u32,
    #[serde(default)]
    pub private_mapped_blocks: u32,
    pub pending_release_blocks: u32,
    pub reusable_blocks: u32,
    pub blocked_free_blocks: u32,
    pub reserved_budget_entries: u64,
    pub committed_budget_entries: u64,
    pub pending_release_budget_entries: u64,
    pub active_readers: u64,
    pub active_writers: u64,
    pub inflight_operations: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvPoolCounters {
    pub blocks_allocated_total: u64,
    pub blocks_bound_total: u64,
    pub blocks_reused_total: u64,
    pub blocks_unbound_total: u64,
    pub blocks_evicted_total: u64,
    pub blocks_released_physical_total: u64,
    pub blocks_pending_release_deferred_total: u64,
    pub blocks_pending_release_drained_total: u64,
    pub sequences_created_total: u64,
    pub sequences_completed_total: u64,
    pub sequences_cancelled_total: u64,
    #[serde(default)]
    pub sequences_unloaded_total: u64,
    pub allocation_failures_total: u64,
    pub budget_rejections_total: u64,
    pub reuse_rejections_total: u64,
    pub eviction_rejections_total: u64,
    pub bind_failures_total: u64,
    pub last_allocation_rejection: Option<String>,
    pub last_reuse_rejection: Option<String>,
    pub last_eviction_rejection: Option<String>,
    #[serde(default)]
    pub release_completions_destroyed_total: u64,
    #[serde(default)]
    pub release_completion_timeouts_total: u64,
    #[serde(default)]
    pub blocks_copied_total: u64,
    #[serde(default)]
    pub copy_bytes_total: u64,
    #[serde(default)]
    pub sequences_forked_total: u64,
    #[serde(default)]
    pub cow_preparations_total: u64,
    #[serde(default)]
    pub cow_blocks_copied_total: u64,
    #[serde(default)]
    pub cow_bytes_copied_total: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvConsistencyCheck {
    pub ok: bool,
    pub checked_sequences: u32,
    pub checked_blocks: u32,
    pub issues: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvEvictionSkip {
    pub block_id: u64,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvEvictionReport {
    pub schema_version: u32,
    pub policy: CudaPagedKvEvictionPolicy,
    pub candidates_considered: u32,
    pub evicted_blocks: Vec<u64>,
    pub pending_releases: Vec<u64>,
    pub skipped: Vec<CudaPagedKvEvictionSkip>,
    pub bytes_release_requested: u64,
    pub bytes_finalized: u64,
    pub free_blocks_before: u32,
    pub free_blocks_after: u32,
    pub reusable_blocks_after: u32,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvCowCapability {
    pub supported: bool,
    pub required_native_contract: String,
    pub reason: String,
}

/// Serializable mirror of the provider's transactional scratch-pool
/// observation (FC-PAGED-KV-D09/D10, contract versions 1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct CudaPagedKvScratchPoolSnapshot {
    pub contract_version: u32,
    pub pressure_reclamation_contract_version: u32,
    pub max_cached_bytes: u64,
    pub max_cached_buffers: u32,
    pub cached_bytes: u64,
    pub cached_buffers: u32,
    pub active_leases: u32,
    pub active_capacity_bytes: u64,
    pub peak_reserved_bytes: u64,
    pub reuse_count: u64,
    pub allocation_requests: u64,
    pub allocation_failures: u64,
    pub allocation_retries: u64,
    pub allocation_retry_failures: u64,
    pub pressure_reclaim_events: u64,
    pub pressure_reclaimed_buffers: u64,
    pub pressure_reclaimed_bytes: u64,
    pub release_count: u64,
    pub discard_count: u64,
}

impl From<GpuPagedKvScratchObservation> for CudaPagedKvScratchPoolSnapshot {
    fn from(value: GpuPagedKvScratchObservation) -> Self {
        Self {
            contract_version: value.contract_version,
            pressure_reclamation_contract_version:
                CUDA_PAGED_KV_PRESSURE_RECLAMATION_CONTRACT_VERSION,
            max_cached_bytes: value.max_cached_bytes,
            max_cached_buffers: value.max_cached_buffers,
            cached_bytes: value.cached_bytes,
            cached_buffers: value.cached_buffers,
            active_leases: value.active_leases,
            active_capacity_bytes: value.active_capacity_bytes,
            peak_reserved_bytes: value.peak_reserved_bytes,
            reuse_count: value.reuse_count,
            allocation_requests: value.allocation_requests,
            allocation_failures: value.allocation_failures,
            allocation_retries: value.allocation_retries,
            allocation_retry_failures: value.allocation_retry_failures,
            pressure_reclaim_events: value.pressure_reclaim_events,
            pressure_reclaimed_buffers: value.pressure_reclaimed_buffers,
            pressure_reclaimed_bytes: value.pressure_reclaimed_bytes,
            release_count: value.release_count,
            discard_count: value.discard_count,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvSnapshot {
    pub schema_version: u32,
    pub contract_version: u32,
    pub device: GpuDeviceSnapshot,
    pub layout: CudaPagedKvLayoutSnapshot,
    pub budget: DeviceBudgetSnapshot,
    pub blocks: Vec<CudaPagedKvBlockSnapshot>,
    pub sequences: Vec<CudaPagedKvSequenceSnapshot>,
    pub pending_release_blocks: Vec<u64>,
    pub native_state: Option<CudaPagedKvNativeStateSnapshot>,
    pub native_blocks: Vec<CudaPagedKvBlockObservationSnapshot>,
    #[serde(default)]
    pub pool_counts: CudaPagedKvPoolCounts,
    #[serde(default)]
    pub counters: CudaPagedKvPoolCounters,
    #[serde(default)]
    pub pending_release_bytes: u64,
    #[serde(default)]
    pub clean: bool,
    #[serde(default)]
    pub consistency: Option<CudaPagedKvConsistencyCheck>,
    #[serde(default)]
    pub provider_mirror_integrity: Option<CudaPagedKvMirrorIntegritySnapshot>,
    #[serde(default)]
    pub provider_mutation_integrity: Option<CudaPagedKvMutationIntegritySnapshot>,
    #[serde(default)]
    pub retirement: CudaPagedKvRetirementSnapshot,
    #[serde(default)]
    pub scratch_pool: Option<CudaPagedKvScratchPoolSnapshot>,
    pub cpu_baseline_spread_policy: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvSequenceReleaseReport {
    pub sequence: u32,
    pub blocks_released: u32,
    pub pending_releases: u32,
    #[serde(default)]
    pub blocks_returned_to_pool: u32,
    #[serde(default)]
    pub blocks_evicted: u32,
    #[serde(default)]
    pub free_blocks_after: u32,
    #[serde(default)]
    pub reusable_blocks_after: u32,
    #[serde(default)]
    pub shared_blocks_retained: u32,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogitProbeStep {
    pub label: String,
    pub position: u32,
    pub token_id: Option<u32>,
    pub logits: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogitProbeReport {
    pub schema_version: u32,
    pub mode: String,
    pub prompt: String,
    pub prompt_tokens: Vec<u32>,
    pub continuation_tokens: Vec<u32>,
    pub steps: Vec<LogitProbeStep>,
    pub reversed_physical_order: bool,
    pub corrupted_block_id: Option<u64>,
    pub paged_kv_snapshot_before_cleanup: Option<CudaPagedKvSnapshot>,
    pub paged_kv_cleanup: Option<CudaPagedKvCleanupReport>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvCleanupReport {
    pub schema_version: u32,
    pub sequences_unbound: u32,
    pub blocks_released: u32,
    pub pending_releases: u32,
    pub pending_releases_drained: u32,
    pub blocks_remaining: u32,
    pub sequences_remaining: u32,
    pub budget_before: DeviceBudgetSnapshot,
    pub budget_after: DeviceBudgetSnapshot,
    pub budget_accounting_ok: bool,
    pub native_state_after: Option<CudaPagedKvNativeStateSnapshot>,
    #[serde(default)]
    pub pool_counts_after: Option<CudaPagedKvPoolCounts>,
    pub errors: Vec<String>,
    pub complete: bool,
}

#[derive(Debug, Clone)]
struct SequenceBlockBinding {
    logical_index: u32,
    logical_start_position: u32,
    block_id: u64,
    block_generation: u64,
    resource_id: u64,
    resource_generation: u64,
    assignment_generation: u64,
}

struct DeviceBlock {
    block_id: u64,
    block_generation: u64,
    resource_id: u64,
    resource_generation: u64,
    assignment_generation: u64,
    reservation_id: u64,
    k_bytes: u64,
    v_bytes: u64,
    owner_k: GpuBuffer,
    owner_v: GpuBuffer,
    owner_sequence: Option<u32>,
    owners: BTreeSet<u32>,
    last_owner_sequence: Option<u32>,
    state: CudaPagedKvBlockState,
    last_used_tick: u64,
    ever_mapped: bool,
    deferred_release: bool,
    release_completion: Option<NativeStreamingReleaseCompletion>,
    reuse_rejection_reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct CudaPagedKvPendingCopySnapshot {
    pub source_block_id: u64,
    pub destination_block_id: u64,
    pub owner_queue_pending: bool,
    pub failed_retained: bool,
    pub operation_state: String,
    pub operation_safety: Option<CudaPagedKvOperationSafety>,
    pub base_owner_buffers_retained: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct CudaPagedKvRetirementSnapshot {
    pub schema_version: u32,
    pub cancellation_contract_version: u32,
    pub owner_retirement_contract_version: u32,
    pub session_retirement_contract_version: u32,
    pub owner_queue_pending: u32,
    pub owner_queue_completed_and_released: u64,
    pub owner_queue_failed_rolled_back_and_released: u64,
    pub owner_queue_failed_retained: u64,
    pub owner_queue_total_retired: u64,
    pub pending_copy: Option<CudaPagedKvPendingCopySnapshot>,
    pub owner_thread_drain_pending: bool,
    pub session_shutdown_blocked: bool,
    pub shutdown_gate: String,
    pub process_restart_required: bool,
    pub fully_released_terminal: bool,
    pub notes: Vec<String>,
}

#[derive(Debug)]
struct PendingPagedCopy {
    source_block_id: u64,
    destination_block_id: u64,
    baseline_completed_and_released: u64,
    baseline_failed_rolled_back_and_released: u64,
    baseline_failed_retained: u64,
    failed_retained: bool,
    operation_state: String,
    operation_safety: Option<CudaPagedKvOperationSafety>,
    stream: Option<GpuStream>,
}

#[derive(Debug, Clone)]
struct DeviceSequence {
    generation: u64,
    blocks: Vec<SequenceBlockBinding>,
    committed_tokens: u32,
    capacity_tokens: u32,
    created_tick: u64,
    last_used_tick: u64,
}

impl DeviceSequence {
    fn block_ids(&self) -> Vec<u64> {
        self.blocks.iter().map(|binding| binding.block_id).collect()
    }
}

/// RAMforge-owned device-tier paged-KV block and sequence manager.
pub struct CudaPagedKvManager {
    runtime: Arc<GpuRuntime>,
    device: GpuDeviceId,
    device_snapshot: GpuDeviceSnapshot,
    layout: GpuPagedKvLayout,
    derived: GpuPagedKvLayoutDerived,
    budget: Arc<DeviceMemoryBudget>,
    blocks: BTreeMap<u64, DeviceBlock>,
    sequences: BTreeMap<u32, DeviceSequence>,
    next_block_id: u64,
    next_resource_id: u64,
    tick: u64,
    max_free_blocks: u32,
    eviction_policy: CudaPagedKvEvictionPolicy,
    counters: CudaPagedKvPoolCounters,
    retirement_queue: GpuOwnerRetirementQueue,
    pending_copy: Option<PendingPagedCopy>,
}

impl CudaPagedKvManager {
    pub fn new(
        runtime: Arc<GpuRuntime>,
        device: GpuDeviceId,
        device_snapshot: GpuDeviceSnapshot,
        layout: GpuPagedKvLayout,
        budget: Arc<DeviceMemoryBudget>,
    ) -> Result<Self, CudaPagedKvError> {
        if layout.dtype_k != layout.dtype_v {
            return Err(CudaPagedKvError::Unsupported(format!(
                "CUDA paged-KV manager requires equal K/V dtypes; got {} / {}",
                layout.dtype_k.name(),
                layout.dtype_v.name()
            )));
        }
        let derived = layout.validate()?;
        if derived.block_bytes_k == 0 || derived.block_bytes_v == 0 {
            return Err(CudaPagedKvError::InvalidLayout(
                "validated paged-KV layout produced zero K/V block bytes".to_string(),
            ));
        }
        Ok(Self {
            runtime,
            device,
            device_snapshot,
            layout,
            derived,
            budget,
            blocks: BTreeMap::new(),
            sequences: BTreeMap::new(),
            next_block_id: 1,
            next_resource_id: 1,
            tick: 0,
            max_free_blocks: 0,
            eviction_policy: CudaPagedKvEvictionPolicy::EvictFreeLru,
            counters: CudaPagedKvPoolCounters::default(),
            retirement_queue: GpuOwnerRetirementQueue::new(),
            pending_copy: None,
        })
    }

    /// Configure sequence-end free-block retention and allocation eviction
    /// policy. M1 defaults remain `max_free_blocks = 0` (release all blocks at
    /// sequence end) and `EvictFreeLru` (only free quiescent blocks may be
    /// evicted for new allocations).
    pub fn with_policy(
        mut self,
        max_free_blocks: u32,
        eviction_policy: CudaPagedKvEvictionPolicy,
    ) -> Self {
        self.max_free_blocks = max_free_blocks;
        self.eviction_policy = eviction_policy;
        self
    }

    pub fn max_free_blocks(&self) -> u32 {
        self.max_free_blocks
    }

    pub fn eviction_policy(&self) -> CudaPagedKvEvictionPolicy {
        self.eviction_policy
    }

    pub fn counters(&self) -> CudaPagedKvPoolCounters {
        self.counters.clone()
    }

    pub fn pending_copy_blocks(&self) -> Option<(u64, u64)> {
        self.pending_copy
            .as_ref()
            .map(|pending| (pending.source_block_id, pending.destination_block_id))
    }

    pub fn retirement_observation(
        &self,
    ) -> Result<GpuOwnerRetirementObservation, CudaPagedKvError> {
        self.retirement_queue
            .observation()
            .map_err(CudaPagedKvError::from)
    }

    pub fn retirement_snapshot(&self) -> Result<CudaPagedKvRetirementSnapshot, CudaPagedKvError> {
        let obs = self.retirement_observation()?;
        let pending_copy = self.pending_copy.as_ref().map(|pending| {
            let owner_queue_pending = self
                .retirement_queue
                .observation()
                .map(|observation| observation.pending > 0)
                .unwrap_or(true);
            CudaPagedKvPendingCopySnapshot {
                source_block_id: pending.source_block_id,
                destination_block_id: pending.destination_block_id,
                owner_queue_pending,
                failed_retained: pending.failed_retained
                    || obs.failed_retained > pending.baseline_failed_retained,
                operation_state: pending.operation_state.clone(),
                operation_safety: pending.operation_safety.clone(),
                base_owner_buffers_retained: self.blocks.contains_key(&pending.source_block_id)
                    && self.blocks.contains_key(&pending.destination_block_id),
            }
        });
        let queue_failed = obs.failed_retained > 0
            || pending_copy
                .as_ref()
                .is_some_and(|copy| copy.failed_retained);
        let pending_copy_draining = pending_copy
            .as_ref()
            .is_some_and(|copy| !copy.failed_retained);
        let owner_thread_drain_pending = obs.pending > 0 || pending_copy_draining;
        let process_restart_required =
            queue_failed || forge_core::process_safety_observation().restart_required;
        let shutdown_gate = if process_restart_required {
            "failed_retained_restart_required"
        } else if owner_thread_drain_pending {
            "busy_owner_thread_drain_pending"
        } else {
            "clear"
        }
        .to_string();
        let budget_clean = self
            .budget
            .snapshot()
            .map(|snapshot| snapshot.used_bytes == 0)
            .unwrap_or(false);
        let fully_released_terminal = obs.pending == 0
            && obs.failed_retained == 0
            && pending_copy.is_none()
            && self.blocks.is_empty()
            && self.sequences.is_empty()
            && budget_clean;
        Ok(CudaPagedKvRetirementSnapshot {
            schema_version: CUDA_PAGED_KV_SCHEMA_VERSION,
            cancellation_contract_version: GPU_CANCELLATION_CONTRACT_VERSION,
            owner_retirement_contract_version: GPU_OWNER_RETIREMENT_CONTRACT_VERSION,
            session_retirement_contract_version: GPU_SESSION_RETIREMENT_CONTRACT_VERSION,
            owner_queue_pending: obs.pending,
            owner_queue_completed_and_released: obs.completed_and_released,
            owner_queue_failed_rolled_back_and_released: obs.failed_rolled_back_and_released,
            owner_queue_failed_retained: obs.failed_retained,
            owner_queue_total_retired: obs.total_retired,
            pending_copy,
            owner_thread_drain_pending,
            session_shutdown_blocked: owner_thread_drain_pending || process_restart_required,
            shutdown_gate,
            process_restart_required,
            fully_released_terminal,
            notes: vec![
                "Model-level Context::gpu_paged_kv_copy_block operations are caller-owned and intentionally unassociated with a provider streaming-session retirement tracker; RAMforge keeps base owner GpuBuffers alive until the owner-thread queue reaches terminal disposition.".to_string(),
                "Owner-thread retirement queue is bound to the manager's creating thread; wrong-thread access/Drop fails closed and is rejected by the provider.".to_string(),
                "Session retirement contract version is reported for provider standalone sessions (GpuPagedKv try_shutdown/retirement_observation); it is not fabricated for unassociated Context copies.".to_string(),
            ],
        })
    }

    fn pending_copy_block_reason(&self, block_id: u64) -> Option<String> {
        self.pending_copy.as_ref().and_then(|pending| {
            if block_id == pending.source_block_id || block_id == pending.destination_block_id {
                Some(format!(
                    "block {block_id} is retained by a pending paged-KV copy retirement (source={}, destination={}); drain the owner-thread retirement queue first",
                    pending.source_block_id, pending.destination_block_id
                ))
            } else {
                None
            }
        })
    }

    fn drain_owner_copy_retirement(
        &mut self,
        session: &mut ForgeCoreSession,
    ) -> Result<Option<GpuOwnerRetirementOutcome>, CudaPagedKvError> {
        if self.pending_copy.is_none() {
            return Ok(None);
        }
        let obs = self.retirement_queue.drain()?;
        let Some(pending) = self.pending_copy.as_ref() else {
            return Ok(None);
        };
        if pending.failed_retained || obs.failed_retained > pending.baseline_failed_retained {
            if let Some(pending) = self.pending_copy.as_mut() {
                pending.failed_retained = true;
            }
            return Ok(Some(GpuOwnerRetirementOutcome::FailedRetained));
        }
        if obs.pending > 0 {
            return Ok(Some(GpuOwnerRetirementOutcome::PendingOwnerThreadDrain));
        }
        let completed =
            obs.completed_and_released > pending.baseline_completed_and_released;
        let rolled_back = obs.failed_rolled_back_and_released
            > pending.baseline_failed_rolled_back_and_released;
        if !completed && !rolled_back {
            return Ok(Some(GpuOwnerRetirementOutcome::PendingOwnerThreadDrain));
        }
        let mut pending = self.pending_copy.take().expect("pending copy checked");
        if let Some(mut stream) = pending.stream.take() {
            let _ = stream.release();
        }
        match self.release_block_internal(
            session,
            pending.destination_block_id,
            ReleaseReason::Rollback,
        ) {
            Ok(_) => Ok(Some(if completed {
                GpuOwnerRetirementOutcome::CompletedAndReleased
            } else {
                GpuOwnerRetirementOutcome::FailedRolledBackAndReleased
            })),
            Err(error) => {
                self.pending_copy = Some(pending);
                Err(error)
            }
        }
    }

    /// Retryable in-place shutdown gate for the model-level paged-KV manager.
    /// Drains the owner-thread copy retirement queue (nonblocking) and refuses
    /// `Busy` while retired work remains pending, `DeviceUnavailable` after a
    /// fail-closed failed-retained disposition, or `CleanupIncomplete` when
    /// other sequences/blocks/budget remain. On refusal the manager, pending
    /// copy handle, base owner buffers and device budget remain intact so the
    /// caller can retry on the same owner thread.
    pub fn try_shutdown(
        &mut self,
        session: &mut ForgeCoreSession,
    ) -> Result<CudaPagedKvCleanupReport, CudaPagedKvError> {
        let copy_outcome = self.drain_owner_copy_retirement(session)?;
        if matches!(
            copy_outcome,
            Some(GpuOwnerRetirementOutcome::FailedRetained)
        ) || self
            .pending_copy
            .as_ref()
            .is_some_and(|pending| pending.failed_retained)
        {
            return Err(CudaPagedKvError::DeviceUnavailable(
                "retired paged-KV copy work failed and was retained fail-closed; process restart required"
                    .to_string(),
            ));
        }
        if self.pending_copy.is_some()
            || matches!(
                copy_outcome,
                Some(GpuOwnerRetirementOutcome::PendingOwnerThreadDrain)
            )
        {
            return Err(CudaPagedKvError::Busy(
                "retired paged-KV copy work is still pending owner-thread drain; keep the manager and base owner buffers alive and retry"
                    .to_string(),
            ));
        }
        let queue_observation = self
            .retirement_queue
            .try_shutdown()
            .map_err(CudaPagedKvError::from)?;
        if queue_observation.failed_retained > 0 {
            return Err(CudaPagedKvError::DeviceUnavailable(
                "retired paged-KV work failed and was retained fail-closed; process restart required"
                    .to_string(),
            ));
        }
        let report = self.cleanup(session)?;
        if report.complete {
            Ok(report)
        } else {
            Err(CudaPagedKvError::CleanupIncomplete(format!(
                "{} attached block(s), {} sequence(s), budget_used={}, errors={:?}",
                report.blocks_remaining,
                report.sequences_remaining,
                report.budget_after.used_bytes,
                report.errors
            )))
        }
    }

    pub fn device_id(&self) -> GpuDeviceId {
        self.device
    }

    pub fn layout(&self) -> GpuPagedKvLayout {
        self.layout
    }

    pub fn derived(&self) -> GpuPagedKvLayoutDerived {
        self.derived
    }

    pub fn budget(&self) -> &Arc<DeviceMemoryBudget> {
        &self.budget
    }

    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    pub fn sequence_count(&self) -> usize {
        self.sequences.len()
    }

    pub fn runtime_stats(&self) -> Result<GpuRuntimeStats, CudaPagedKvError> {
        self.runtime.stats().map_err(CudaPagedKvError::from)
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.saturating_add(1);
        self.tick
    }

    fn block_total_bytes(&self) -> Result<u64, CudaPagedKvError> {
        self.derived
            .block_bytes_k
            .checked_add(self.derived.block_bytes_v)
            .ok_or_else(|| {
                CudaPagedKvError::InvalidLayout("block byte total overflow".to_string())
            })
    }

    fn block_ids_for_tokens(&self, tokens: u32) -> Result<u32, CudaPagedKvError> {
        paged_kv_block_count_for_tokens(tokens, self.layout.block_tokens).ok_or_else(|| {
            CudaPagedKvError::InvalidSequence(format!(
                "block count overflow for tokens={tokens} block_tokens={}",
                self.layout.block_tokens
            ))
        })
    }

    fn capacity_tokens_for_blocks(&self, blocks: usize) -> Result<u32, CudaPagedKvError> {
        paged_kv_capacity_tokens_for_blocks(blocks, self.layout.block_tokens).ok_or_else(|| {
            CudaPagedKvError::InvalidSequence(format!(
                "sequence table capacity overflow for blocks={blocks} block_tokens={}",
                self.layout.block_tokens
            ))
        })
    }

    fn validate_sequence_slot(
        &self,
        session: &ForgeCoreSession,
        sequence: u32,
    ) -> Result<(), CudaPagedKvError> {
        let max_sequences = session.effective_sequence_max();
        if sequence >= max_sequences {
            return Err(CudaPagedKvError::InvalidSequence(format!(
                "sequence {sequence} is outside context n_seq_max {max_sequences}"
            )));
        }
        Ok(())
    }

    /// Return the first unused native sequence slot below the context's
    /// `n_seq_max`. Multi-sequence callers can use this to avoid accidentally
    /// reusing an active sequence id.
    pub fn allocate_sequence_slot(
        &self,
        session: &ForgeCoreSession,
    ) -> Result<u32, CudaPagedKvError> {
        let max_sequences = session.effective_sequence_max();
        for sequence in 0..max_sequences {
            if !self.sequences.contains_key(&sequence) {
                return Ok(sequence);
            }
        }
        Err(CudaPagedKvError::InvalidSequence(format!(
            "no free CUDA paged-KV sequence slot below n_seq_max {max_sequences}"
        )))
    }

    fn sync_block_primary_owner(block: &mut DeviceBlock) {
        block.owner_sequence = if block.owners.len() == 1 {
            block.owners.iter().next().copied()
        } else {
            None
        };
    }

    fn owner_buffers_quiescent(&self, block: &DeviceBlock) -> bool {
        match (block.owner_k.info(), block.owner_v.info()) {
            (Ok(k), Ok(v)) => {
                k.view_count == 0
                    && v.view_count == 0
                    && k.active_readers == 0
                    && k.active_writers == 0
                    && k.pending_operations == 0
                    && v.active_readers == 0
                    && v.active_writers == 0
                    && v.pending_operations == 0
            }
            _ => false,
        }
    }

    fn completion_snapshot(
        completion: &NativeStreamingReleaseCompletion,
    ) -> CudaPagedKvReleaseCompletionSnapshot {
        CudaPagedKvReleaseCompletionSnapshot::from(completion.query())
    }

    fn pending_release_report_from_state(
        &self,
        finalized: u32,
        timed_out: bool,
    ) -> CudaPagedKvPendingReleaseReport {
        let mut pending_blocks = Vec::new();
        let mut pending_release_bytes = 0u64;
        let mut completions = Vec::new();
        for (block_id, block) in &self.blocks {
            if block.state != CudaPagedKvBlockState::PendingRelease {
                continue;
            }
            pending_blocks.push(*block_id);
            pending_release_bytes = pending_release_bytes
                .saturating_add(block.k_bytes.saturating_add(block.v_bytes));
            if let Some(completion) = block.release_completion.as_ref() {
                completions.push(Self::completion_snapshot(completion));
            }
        }
        CudaPagedKvPendingReleaseReport {
            schema_version: CUDA_PAGED_KV_SCHEMA_VERSION,
            finalized,
            pending: pending_blocks.len() as u32,
            pending_blocks,
            pending_release_bytes,
            timed_out,
            completions,
        }
    }

    fn owner_buffer_state(&self, block: &DeviceBlock) -> (Option<u32>, Option<u32>, Option<String>) {
        let k_info = block.owner_k.info();
        let v_info = block.owner_v.info();
        let (k_views, v_views) = match (&k_info, &v_info) {
            (Ok(k), Ok(v)) => (Some(k.view_count), Some(v.view_count)),
            (Err(error), _) => return (None, None, Some(format!("K owner buffer unavailable: {error}"))),
            (_, Err(error)) => return (None, None, Some(format!("V owner buffer unavailable: {error}"))),
        };
        let mut issues = Vec::new();
        if k_info.as_ref().is_ok_and(|info| {
            info.active_readers > 0 || info.active_writers > 0 || info.pending_operations > 0
        }) || v_info.as_ref().is_ok_and(|info| {
            info.active_readers > 0 || info.active_writers > 0 || info.pending_operations > 0
        }) {
            issues.push("owner buffers have active readers/writers/operations".to_string());
        }
        let reason = (!issues.is_empty()).then(|| issues.join("; "));
        (k_views, v_views, reason)
    }

    fn block_native_quiescence(
        &self,
        session: &ForgeCoreSession,
        block: &DeviceBlock,
    ) -> (bool, Option<String>) {
        let observation = match session
            .gpu_paged_kv_resource_observation(block.resource_id, block.resource_generation)
        {
            Ok(observation) => observation,
            Err(error) => {
                return (
                    false,
                    Some(format!(
                        "native resource observation unavailable for block {}: {error}",
                        block.block_id
                    )),
                )
            }
        };
        let mut reasons = Vec::new();
        if observation.observation.release_requested {
            reasons.push("native release already requested".to_string());
        }
        if observation.sequence_refs > 0 {
            reasons.push(format!(
                "block still referenced by {} sequence table(s)",
                observation.sequence_refs
            ));
        }
        if observation.observation.active_readers > 0 {
            reasons.push(format!(
                "{} active shared-read lease(s)",
                observation.observation.active_readers
            ));
        }
        if observation.observation.active_writers > 0 {
            reasons.push(format!(
                "{} active exclusive-write lease(s)",
                observation.observation.active_writers
            ));
        }
        if observation.observation.inflight_operations > 0 {
            reasons.push(format!(
                "{} in-flight native operation(s)",
                observation.observation.inflight_operations
            ));
        }
        if observation.observation.immutable {
            reasons.push("block is immutable; mutable reuse requires COW".to_string());
        }
        let (k_views, v_views, owner_reason) = self.owner_buffer_state(block);
        if let Some(reason) = owner_reason {
            reasons.push(reason);
        }
        if k_views == Some(0) || v_views == Some(0) {
            reasons.push("native owner view is no longer present (release pending completion)"
                .to_string());
        }
        if reasons.is_empty() {
            (true, None)
        } else {
            (false, Some(reasons.join("; ")))
        }
    }

    fn block_reuse_state(
        &self,
        session: &ForgeCoreSession,
        block: &DeviceBlock,
    ) -> (bool, Option<String>) {
        let mut reasons = Vec::new();
        if let Some(reason) = self.pending_copy_block_reason(block.block_id) {
            reasons.push(reason);
        }
        if !block.owners.is_empty() {
            reasons.push(format!(
                "block is owned by sequence(s) {:?}",
                block.owners
            ));
        }
        match block.state {
            CudaPagedKvBlockState::Free => {}
            CudaPagedKvBlockState::Reserved => {
                reasons.push("block is reserved for pending sequence binding".to_string())
            }
            CudaPagedKvBlockState::Mapped => reasons.push("block is mapped to a sequence".to_string()),
            CudaPagedKvBlockState::PendingRelease => {
                reasons.push("block is pending physical release".to_string())
            }
        }
        if block.deferred_release {
            reasons.push("deferred release is still active".to_string());
        }
        if !reasons.is_empty() {
            return (false, Some(reasons.join("; ")));
        }
        self.block_native_quiescence(session, block)
    }

    fn free_blocks_lru(&self) -> Vec<u64> {
        let mut candidates = self
            .blocks
            .values()
            .filter(|block| {
                block.state == CudaPagedKvBlockState::Free
                    && block.owners.is_empty()
                    && self.pending_copy_block_reason(block.block_id).is_none()
            })
            .map(|block| (block.last_used_tick, block.block_id))
            .collect::<Vec<_>>();
        candidates.sort_unstable();
        candidates.into_iter().map(|(_, block_id)| block_id).collect()
    }

    fn block_reuse_state_from_native(
        &self,
        block: &DeviceBlock,
        native_blocks: &BTreeMap<(u64, u64), CudaPagedKvBlockObservationSnapshot>,
    ) -> (bool, Option<String>) {
        let mut reasons = Vec::new();
        if let Some(reason) = self.pending_copy_block_reason(block.block_id) {
            reasons.push(reason);
        }
        if !block.owners.is_empty() {
            reasons.push(format!(
                "block is owned by sequence(s) {:?}",
                block.owners
            ));
        }
        match block.state {
            CudaPagedKvBlockState::Free => {}
            CudaPagedKvBlockState::Reserved => {
                reasons.push("block is reserved for pending sequence binding".to_string())
            }
            CudaPagedKvBlockState::Mapped => reasons.push("block is mapped to a sequence".to_string()),
            CudaPagedKvBlockState::PendingRelease => {
                reasons.push("block is pending physical release".to_string())
            }
        }
        if block.deferred_release {
            reasons.push("deferred release is still active".to_string());
        }
        if !reasons.is_empty() {
            return (false, Some(reasons.join("; ")));
        }
        let Some(observation) = native_blocks.get(&(block.resource_id, block.resource_generation))
        else {
            return (
                false,
                Some("native resource observation unavailable".to_string()),
            );
        };
        if observation.sequence_refs > 0 {
            reasons.push("block still referenced by a sequence table".to_string());
        }
        if observation.observation.active_readers > 0
            || observation.observation.active_writers > 0
            || observation.observation.inflight_operations > 0
        {
            reasons.push("active native lease or in-flight operation".to_string());
        }
        if observation.observation.release_requested {
            reasons.push("native release already requested".to_string());
        }
        if observation.observation.immutable {
            reasons.push("block is immutable".to_string());
        }
        let (k_views, v_views, owner_reason) = self.owner_buffer_state(block);
        if let Some(reason) = owner_reason {
            reasons.push(reason);
        }
        if k_views == Some(0) || v_views == Some(0) {
            reasons.push("native owner view is no longer present".to_string());
        }
        if reasons.is_empty() {
            (true, None)
        } else {
            (false, Some(reasons.join("; ")))
        }
    }

    /// Attempt to acquire an already registered free block without allocating
    /// new device memory. The block becomes `reserved` until bound to a
    /// sequence or explicitly released/rolled back.
    fn acquire_free_reusable_block(
        &mut self,
        session: &ForgeCoreSession,
    ) -> Result<Option<u64>, CudaPagedKvError> {
        let candidates = self.free_blocks_lru();
        let mut blocked = Vec::new();
        for block_id in candidates {
            let Some(block) = self.blocks.get(&block_id) else {
                continue;
            };
            let (reusable, reason) = self.block_reuse_state(session, block);
            if reusable {
                if let Some(block) = self.blocks.get_mut(&block_id) {
                    block.state = CudaPagedKvBlockState::Reserved;
                    block.owners.clear();
                    block.owner_sequence = None;
                    block.deferred_release = false;
                    block.release_completion = None;
                    block.reuse_rejection_reason = None;
                }
                return Ok(Some(block_id));
            }
            blocked.push(format!(
                "block {block_id}: {}",
                reason.unwrap_or_else(|| "not reusable".to_string())
            ));
        }
        if !blocked.is_empty() {
            self.counters.reuse_rejections_total = self
                .counters
                .reuse_rejections_total
                .saturating_add(1);
            let message = blocked.join("; ");
            self.counters.last_reuse_rejection = Some(message);
        }
        Ok(None)
    }

    fn ensure_budget_for_new_block(
        &mut self,
        session: &mut ForgeCoreSession,
    ) -> Result<(), CudaPagedKvError> {
        let total = self.block_total_bytes()?;
        let snapshot = self.budget.snapshot()?;
        if snapshot.available_bytes >= total {
            return Ok(());
        }
        if self.eviction_policy == CudaPagedKvEvictionPolicy::Reject {
            let message = format!(
                "insufficient VRAM capacity for one {total}-byte block: available={} capacity={} used={} reserved={} committed={} pending_release={} active_sequences={} free_blocks={} (eviction policy reject)",
                snapshot.available_bytes,
                snapshot.capacity_bytes,
                snapshot.used_bytes,
                snapshot.reserved_bytes,
                snapshot.committed_bytes,
                snapshot.pending_release_bytes,
                self.sequences.len(),
                self.free_blocks_lru().len()
            );
            self.counters.budget_rejections_total =
                self.counters.budget_rejections_total.saturating_add(1);
            self.counters.eviction_rejections_total =
                self.counters.eviction_rejections_total.saturating_add(1);
            self.counters.last_eviction_rejection = Some(message.clone());
            self.counters.last_allocation_rejection = Some(message.clone());
            return Err(CudaPagedKvError::Budget(message));
        }
        let candidates = self.free_blocks_lru();
        let mut reclaimable = 0u64;
        let mut reusable_candidates = Vec::new();
        let mut skipped = Vec::new();
        for block_id in candidates {
            let Some(block) = self.blocks.get(&block_id) else {
                continue;
            };
            let (reusable, reason) = self.block_reuse_state(session, block);
            if reusable {
                reclaimable = reclaimable.saturating_add(block.k_bytes.saturating_add(block.v_bytes));
                reusable_candidates.push(block_id);
            } else {
                skipped.push(format!(
                    "block {block_id}: {}",
                    reason.unwrap_or_else(|| "not reusable".to_string())
                ));
            }
        }
        if snapshot.available_bytes.saturating_add(reclaimable) < total {
            let message = format!(
                "insufficient VRAM capacity for one {total}-byte block: available={} reclaimable_free={} capacity={} used={} active_sequences={} pending_release_bytes={} blocked_free=[{}]",
                snapshot.available_bytes,
                reclaimable,
                snapshot.capacity_bytes,
                snapshot.used_bytes,
                self.sequences.len(),
                snapshot.pending_release_bytes,
                skipped.join("; ")
            );
            self.counters.budget_rejections_total =
                self.counters.budget_rejections_total.saturating_add(1);
            self.counters.eviction_rejections_total =
                self.counters.eviction_rejections_total.saturating_add(1);
            self.counters.last_eviction_rejection = Some(message.clone());
            self.counters.last_allocation_rejection = Some(message.clone());
            return Err(CudaPagedKvError::Budget(message));
        }
        for block_id in reusable_candidates {
            let available = self.budget.snapshot()?.available_bytes;
            if available >= total {
                break;
            }
            self.counters.blocks_evicted_total =
                self.counters.blocks_evicted_total.saturating_add(1);
            if let Err(error) = self.release_block_internal(session, block_id, ReleaseReason::Eviction)
            {
                let message = format!("eviction of free block {block_id} failed: {error}");
                self.counters.last_eviction_rejection = Some(message.clone());
                self.counters.last_allocation_rejection = Some(message.clone());
                self.counters.eviction_rejections_total =
                    self.counters.eviction_rejections_total.saturating_add(1);
                return Err(CudaPagedKvError::Budget(message));
            }
        }
        let after = self.budget.snapshot()?;
        if after.available_bytes < total {
            let message = format!(
                "insufficient VRAM capacity after deterministic free-block eviction for one {total}-byte block: available={} used={} pending_release={} active_sequences={}",
                after.available_bytes,
                after.used_bytes,
                after.pending_release_bytes,
                self.sequences.len()
            );
            self.counters.budget_rejections_total =
                self.counters.budget_rejections_total.saturating_add(1);
            self.counters.eviction_rejections_total =
                self.counters.eviction_rejections_total.saturating_add(1);
            self.counters.last_eviction_rejection = Some(message.clone());
            self.counters.last_allocation_rejection = Some(message.clone());
            return Err(CudaPagedKvError::Budget(message));
        }
        Ok(())
    }

    fn allocate_fresh_block(
        &mut self,
        session: &mut ForgeCoreSession,
    ) -> Result<u64, CudaPagedKvError> {
        if self.runtime.is_shutdown() {
            return Err(CudaPagedKvError::Shutdown);
        }
        let total_bytes = self.block_total_bytes()?;
        let next_block_id = self.next_block_id;
        let next_resource_id = self.next_resource_id;
        let reservation_id = match self.budget.reserve(
            format!(
                "kv:gpu:{}:block:{}",
                self.device_snapshot.ordinal, next_block_id
            ),
            total_bytes,
        ) {
            Ok(id) => id,
            Err(error) => {
                self.counters.allocation_failures_total =
                    self.counters.allocation_failures_total.saturating_add(1);
                self.counters.budget_rejections_total =
                    self.counters.budget_rejections_total.saturating_add(1);
                self.counters.last_allocation_rejection = Some(error.to_string());
                return Err(error.into());
            }
        };
        let owner_k = match self
            .runtime
            .allocate_device(self.device, self.derived.block_bytes_k)
        {
            Ok(buffer) => buffer,
            Err(error) => {
                let _ = self.budget.cancel_reservation(reservation_id);
                self.counters.allocation_failures_total =
                    self.counters.allocation_failures_total.saturating_add(1);
                self.counters.last_allocation_rejection = Some(error.to_string());
                return Err(error.into());
            }
        };
        let owner_v = match self
            .runtime
            .allocate_device(self.device, self.derived.block_bytes_v)
        {
            Ok(buffer) => buffer,
            Err(error) => {
                drop(owner_k);
                let _ = self.budget.cancel_reservation(reservation_id);
                self.counters.allocation_failures_total =
                    self.counters.allocation_failures_total.saturating_add(1);
                self.counters.last_allocation_rejection = Some(error.to_string());
                return Err(error.into());
            }
        };
        let view_k =
            match owner_k.device_view(0, self.derived.block_bytes_k, GpuMemoryAccess::ReadWrite) {
                Ok(view) => view,
                Err(error) => {
                    drop(owner_v);
                    drop(owner_k);
                    let _ = self.budget.cancel_reservation(reservation_id);
                    self.counters.allocation_failures_total =
                        self.counters.allocation_failures_total.saturating_add(1);
                    self.counters.last_allocation_rejection = Some(error.to_string());
                    return Err(error.into());
                }
            };
        let view_v =
            match owner_v.device_view(0, self.derived.block_bytes_v, GpuMemoryAccess::ReadWrite) {
                Ok(view) => view,
                Err(error) => {
                    drop(view_k);
                    drop(owner_v);
                    drop(owner_k);
                    let _ = self.budget.cancel_reservation(reservation_id);
                    self.counters.allocation_failures_total =
                        self.counters.allocation_failures_total.saturating_add(1);
                    self.counters.last_allocation_rejection = Some(error.to_string());
                    return Err(error.into());
                }
            };
        session.synchronize();
        let descriptor =
            GpuPagedKvBlockDescriptor::new(next_resource_id, 1, next_block_id, 1, false);
        if let Err(error) = session.gpu_paged_kv_register_block(view_k, view_v, descriptor) {
            drop(owner_v);
            drop(owner_k);
            let _ = self.budget.cancel_reservation(reservation_id);
            self.counters.allocation_failures_total =
                self.counters.allocation_failures_total.saturating_add(1);
            let message = format!("register paged-KV block {next_block_id}: {error}");
            self.counters.last_allocation_rejection = Some(message.clone());
            return Err(CudaPagedKvError::Native(message));
        }
        if let Err(error) = self.budget.commit(reservation_id) {
            let _ = session.gpu_paged_kv_release_block(next_resource_id, 1);
            drop(owner_v);
            drop(owner_k);
            self.counters.allocation_failures_total =
                self.counters.allocation_failures_total.saturating_add(1);
            self.counters.last_allocation_rejection = Some(error.to_string());
            return Err(error.into());
        }
        self.next_block_id = self.next_block_id.saturating_add(1);
        self.next_resource_id = self.next_resource_id.saturating_add(1);
        let tick = self.next_tick();
        self.blocks.insert(
            next_block_id,
            DeviceBlock {
                block_id: next_block_id,
                block_generation: 1,
                resource_id: next_resource_id,
                resource_generation: 1,
                assignment_generation: 0,
                reservation_id,
                k_bytes: self.derived.block_bytes_k,
                v_bytes: self.derived.block_bytes_v,
                owner_k,
                owner_v,
                owner_sequence: None,
                owners: BTreeSet::new(),
                last_owner_sequence: None,
                state: CudaPagedKvBlockState::Reserved,
                last_used_tick: tick,
                ever_mapped: false,
                deferred_release: false,
                release_completion: None,
                reuse_rejection_reason: None,
            },
        );
        self.counters.blocks_allocated_total =
            self.counters.blocks_allocated_total.saturating_add(1);
        Ok(next_block_id)
    }

    /// Acquire one block for a sequence binding: reuse a free quiescent block
    /// when available, otherwise evict free quiescent blocks under the
    /// configured policy and allocate a fresh registered block.
    pub fn allocate_block(
        &mut self,
        session: &mut ForgeCoreSession,
    ) -> Result<u64, CudaPagedKvError> {
        if self.runtime.is_shutdown() {
            return Err(CudaPagedKvError::Shutdown);
        }
        self.drain_pending_releases(session)?;
        if let Some(block_id) = self.acquire_free_reusable_block(session)? {
            return Ok(block_id);
        }
        self.ensure_budget_for_new_block(session)?;
        self.allocate_fresh_block(session)
    }

    /// Acquire `count` blocks atomically with rollback on failure. Rollback
    /// physically releases reserved blocks (never returns a partially
    /// prepared/failed path to the reusable pool).
    pub fn allocate_blocks(
        &mut self,
        session: &mut ForgeCoreSession,
        count: u32,
    ) -> Result<Vec<u64>, CudaPagedKvError> {
        let mut allocated = Vec::with_capacity(count as usize);
        for _ in 0..count {
            match self.allocate_block(session) {
                Ok(block_id) => allocated.push(block_id),
                Err(error) => {
                    let rollback_errors = self.rollback_reserved_blocks(session, &allocated);
                    if !rollback_errors.is_empty() {
                        return Err(CudaPagedKvError::Internal(format!(
                            "{error}; rollback errors: {}",
                            rollback_errors.join("; ")
                        )));
                    }
                    return Err(error);
                }
            }
        }
        Ok(allocated)
    }

    fn rollback_reserved_blocks(
        &mut self,
        session: &mut ForgeCoreSession,
        block_ids: &[u64],
    ) -> Vec<String> {
        let mut errors = Vec::new();
        for block_id in block_ids.iter().rev() {
            match self.release_block_internal(session, *block_id, ReleaseReason::Rollback) {
                Ok(_) => {}
                Err(error) => errors.push(format!("release block {block_id}: {error}")),
            }
        }
        errors
    }

    fn validate_reserved_block_table(
        &self,
        session: &ForgeCoreSession,
        block_ids: &[u64],
    ) -> Result<(), CudaPagedKvError> {
        if block_ids.is_empty() {
            return Err(CudaPagedKvError::InvalidSequence(
                "sequence block table cannot be empty".to_string(),
            ));
        }
        let mut seen = BTreeSet::new();
        for block_id in block_ids {
            if !seen.insert(*block_id) {
                return Err(CudaPagedKvError::InvalidSequence(format!(
                    "duplicate block id {block_id} in sequence table"
                )));
            }
            let block = self.blocks.get(block_id).ok_or_else(|| {
                CudaPagedKvError::BlockNotFound(format!("block id {block_id} is not registered"))
            })?;
            if !block.owners.is_empty()
                || block.state != CudaPagedKvBlockState::Reserved
            {
                return Err(CudaPagedKvError::BlockInUse(format!(
                    "block id {block_id} is not a reserved unowned block (state={}, owners={:?})",
                    block.state.label(),
                    block.owners
                )));
            }
            let (quiescent, reason) = self.block_native_quiescence(session, block);
            if !quiescent {
                return Err(CudaPagedKvError::Busy(format!(
                    "block id {block_id} is not natively quiescent: {}",
                    reason.unwrap_or_else(|| "unknown".to_string())
                )));
            }
        }
        Ok(())
    }

    fn precheck_assignment_generations(&self, block_ids: &[u64]) -> Result<(), CudaPagedKvError> {
        for block_id in block_ids {
            let block = self.blocks.get(block_id).ok_or_else(|| {
                CudaPagedKvError::BlockNotFound(format!("block id {block_id} is not registered"))
            })?;
            if block.assignment_generation == u64::MAX {
                return Err(CudaPagedKvError::Internal(format!(
                    "block {block_id} assignment generation overflow"
                )));
            }
        }
        Ok(())
    }

    fn mark_blocks_mapped(
        &mut self,
        sequence: u32,
        block_ids: &[u64],
    ) -> Result<Vec<SequenceBlockBinding>, CudaPagedKvError> {
        let tick = self.next_tick();
        let mut bindings = Vec::with_capacity(block_ids.len());
        for (index, block_id) in block_ids.iter().copied().enumerate() {
            let block = self.blocks.get_mut(&block_id).ok_or_else(|| {
                CudaPagedKvError::Internal(format!("block {block_id} disappeared during bind"))
            })?;
            let assignment_generation = block
                .assignment_generation
                .checked_add(1)
                .ok_or_else(|| {
                    CudaPagedKvError::Internal(format!(
                        "block {block_id} assignment generation overflow"
                    ))
                })?;
            if block.ever_mapped {
                self.counters.blocks_reused_total =
                    self.counters.blocks_reused_total.saturating_add(1);
            }
            block.assignment_generation = assignment_generation;
            block.owners.insert(sequence);
            Self::sync_block_primary_owner(block);
            block.last_owner_sequence = Some(sequence);
            block.state = CudaPagedKvBlockState::Mapped;
            block.last_used_tick = tick;
            block.ever_mapped = true;
            block.deferred_release = false;
            block.release_completion = None;
            block.reuse_rejection_reason = None;
            self.counters.blocks_bound_total =
                self.counters.blocks_bound_total.saturating_add(1);
            bindings.push(SequenceBlockBinding {
                logical_index: index as u32,
                logical_start_position: (index as u32).saturating_mul(self.layout.block_tokens),
                block_id,
                block_generation: block.block_generation,
                resource_id: block.resource_id,
                resource_generation: block.resource_generation,
                assignment_generation,
            });
        }
        Ok(bindings)
    }

    fn validate_sequence_owned(
        &self,
        record: &DeviceSequence,
        sequence: u32,
    ) -> Result<(), CudaPagedKvError> {
        let mut seen = BTreeSet::new();
        for binding in &record.blocks {
            if !seen.insert(binding.block_id) {
                return Err(CudaPagedKvError::InvalidSequence(format!(
                    "sequence {sequence} has duplicate block {}",
                    binding.block_id
                )));
            }
            let Some(block) = self.blocks.get(&binding.block_id) else {
                return Err(CudaPagedKvError::BlockNotFound(format!(
                    "sequence {sequence} references missing block {}",
                    binding.block_id
                )));
            };
            if !block.owners.contains(&sequence)
                || block.state != CudaPagedKvBlockState::Mapped
            {
                return Err(CudaPagedKvError::BlockInUse(format!(
                    "sequence {sequence} lost ownership of block {} (owners={:?}, state={})",
                    binding.block_id,
                    block.owners,
                    block.state.label()
                )));
            }
            if block.assignment_generation != binding.assignment_generation
                || block.resource_id != binding.resource_id
                || block.resource_generation != binding.resource_generation
                || block.block_generation != binding.block_generation
            {
                return Err(CudaPagedKvError::StaleGeneration(format!(
                    "sequence {sequence} block {} binding identity/generation is stale",
                    binding.block_id
                )));
            }
        }
        Ok(())
    }

    fn sequence_block_ownership_counts(
        blocks: &BTreeMap<u64, DeviceBlock>,
        record: &DeviceSequence,
    ) -> (u32, u32) {
        let mut shared = 0u32;
        let mut private = 0u32;
        for binding in &record.blocks {
            if let Some(block) = blocks.get(&binding.block_id) {
                if block.owners.len() > 1 {
                    shared = shared.saturating_add(1);
                } else {
                    private = private.saturating_add(1);
                }
            }
        }
        (shared, private)
    }

    pub fn sequence_snapshot(&self, sequence: u32) -> Option<CudaPagedKvSequenceSnapshot> {
        let record = self.sequences.get(&sequence)?;
        let (shared_block_count, private_block_count) =
            Self::sequence_block_ownership_counts(&self.blocks, record);
        Some(CudaPagedKvSequenceSnapshot {
            sequence,
            managed_generation: record.generation,
            managed_block_ids: record.block_ids(),
            managed_committed_tokens: record.committed_tokens,
            capacity_tokens: record.capacity_tokens,
            native_generation: None,
            native_committed_tokens: None,
            native_capacity_tokens: None,
            native_block_ids: None,
            logical_mapping: record
                .blocks
                .iter()
                .map(|binding| CudaPagedKvLogicalBlockBinding {
                    logical_index: binding.logical_index,
                    logical_start_position: binding.logical_start_position,
                    block_id: binding.block_id,
                    block_generation: binding.block_generation,
                    resource_id: binding.resource_id,
                    resource_generation: binding.resource_generation,
                    assignment_generation: binding.assignment_generation,
                })
                .collect(),
            shared_block_count,
            private_block_count,
            created_tick: record.created_tick,
            last_used_tick: record.last_used_tick,
        })
    }

    pub fn create_sequence(
        &mut self,
        session: &mut ForgeCoreSession,
        sequence: u32,
        required_tokens: u32,
        committed_tokens: u32,
    ) -> Result<CudaPagedKvSequenceSnapshot, CudaPagedKvError> {
        self.validate_sequence_slot(session, sequence)?;
        if self.sequences.contains_key(&sequence) {
            return Err(CudaPagedKvError::InvalidSequence(format!(
                "sequence {sequence} is already bound"
            )));
        }
        let blocks_needed = self.block_ids_for_tokens(required_tokens)?;
        if blocks_needed == 0 {
            return Err(CudaPagedKvError::InvalidSequence(
                "required_tokens must be greater than zero".to_string(),
            ));
        }
        let block_ids = self.allocate_blocks(session, blocks_needed)?;
        if let Err(error) = self.bind_new_sequence(session, sequence, &block_ids, committed_tokens)
        {
            let rollback_errors = self.rollback_reserved_blocks(session, &block_ids);
            if !rollback_errors.is_empty() {
                return Err(CudaPagedKvError::Internal(format!(
                    "{error}; rollback errors: {}",
                    rollback_errors.join("; ")
                )));
            }
            return Err(error);
        }
        self.sequence_snapshot(sequence).ok_or_else(|| {
            CudaPagedKvError::Internal("sequence disappeared after binding".to_string())
        })
    }

    /// Bind an explicit list of reserved, unowned blocks as a new sequence.
    /// Manager-side ownership, table identity/generation and native
    /// quiescence are validated before native binding; forgeCORE still owns
    /// native table/generation validation.
    pub fn bind_new_sequence(
        &mut self,
        session: &mut ForgeCoreSession,
        sequence: u32,
        block_ids: &[u64],
        committed_tokens: u32,
    ) -> Result<CudaPagedKvSequenceSnapshot, CudaPagedKvError> {
        self.validate_sequence_slot(session, sequence)?;
        if self.sequences.contains_key(&sequence) {
            return Err(CudaPagedKvError::InvalidSequence(format!(
                "sequence {sequence} is already bound"
            )));
        }
        self.validate_reserved_block_table(session, block_ids)?;
        self.precheck_assignment_generations(block_ids)?;
        let capacity_tokens = self.capacity_tokens_for_blocks(block_ids.len())?;
        if committed_tokens > capacity_tokens {
            return Err(CudaPagedKvError::InvalidSequence(format!(
                "committed_tokens {committed_tokens} exceeds table capacity {capacity_tokens}"
            )));
        }
        session.synchronize();
        let observation = match session.gpu_paged_kv_bind_sequence(
            sequence,
            1,
            0,
            block_ids,
            committed_tokens,
        ) {
            Ok(observation) => observation,
            Err(error) => {
                self.counters.bind_failures_total =
                    self.counters.bind_failures_total.saturating_add(1);
                return Err(map_forge_gpu_error(
                    &format!("bind new sequence {sequence}"),
                    error,
                ));
            }
        };
        let bindings = match self.mark_blocks_mapped(sequence, block_ids) {
            Ok(bindings) => bindings,
            Err(error) => {
                let _ = session.gpu_paged_kv_unbind_sequence(sequence, observation.generation.max(1));
                return Err(error);
            }
        };
        let tick = self.next_tick();
        self.sequences.insert(
            sequence,
            DeviceSequence {
                generation: observation.generation.max(1),
                blocks: bindings,
                committed_tokens: observation.committed_tokens,
                capacity_tokens: observation.capacity_tokens.max(capacity_tokens),
                created_tick: tick,
                last_used_tick: tick,
            },
        );
        self.counters.sequences_created_total =
            self.counters.sequences_created_total.saturating_add(1);
        self.sequence_snapshot(sequence).ok_or_else(|| {
            CudaPagedKvError::Internal("sequence disappeared after binding".to_string())
        })
    }

    /// Extend a sequence's logical block table to cover `required_tokens`,
    /// acquiring blocks from the reuse pool or allocating unique blocks and
    /// rebinding with a new generation only at page boundaries.
    pub fn ensure_sequence_capacity(
        &mut self,
        session: &mut ForgeCoreSession,
        sequence: u32,
        required_tokens: u32,
        committed_tokens: u32,
    ) -> Result<CudaPagedKvSequenceSnapshot, CudaPagedKvError> {
        self.validate_sequence_slot(session, sequence)?;
        let record = self.sequences.get(&sequence).cloned().ok_or_else(|| {
            CudaPagedKvError::InvalidSequence(format!("sequence {sequence} is not bound"))
        })?;
        self.validate_sequence_owned(&record, sequence)?;
        if required_tokens <= record.capacity_tokens {
            return self
                .sequence_snapshot(sequence)
                .ok_or_else(|| CudaPagedKvError::Internal("sequence disappeared".to_string()));
        }
        let blocks_needed = self.block_ids_for_tokens(required_tokens)?;
        let current_blocks = u32::try_from(record.blocks.len()).map_err(|_| {
            CudaPagedKvError::InvalidSequence("sequence block count exceeds u32".to_string())
        })?;
        if current_blocks >= blocks_needed {
            return self
                .sequence_snapshot(sequence)
                .ok_or_else(|| CudaPagedKvError::Internal("sequence disappeared".to_string()));
        }
        let planned_capacity_tokens = self.capacity_tokens_for_blocks(blocks_needed as usize)?;
        let additional = blocks_needed - current_blocks;
        let new_blocks = self.allocate_blocks(session, additional)?;
        if let Err(error) = self.precheck_assignment_generations(&new_blocks) {
            let rollback_errors = self.rollback_reserved_blocks(session, &new_blocks);
            if rollback_errors.is_empty() {
                return Err(error);
            }
            return Err(CudaPagedKvError::Internal(format!(
                "{error}; rollback errors: {}",
                rollback_errors.join("; ")
            )));
        }
        let mut extended_ids = record.block_ids();
        extended_ids.extend_from_slice(&new_blocks);
        let expected_generation = record.generation;
        let next_generation = expected_generation.checked_add(1).ok_or_else(|| {
            CudaPagedKvError::Internal("sequence generation overflow".to_string())
        })?;
        session.synchronize();
        let observation = match session.gpu_paged_kv_bind_sequence(
            sequence,
            next_generation,
            expected_generation,
            &extended_ids,
            committed_tokens,
        ) {
            Ok(observation) => observation,
            Err(error) => {
                let mapped_error =
                    map_forge_gpu_error(&format!("extend sequence {sequence}"), error);
                self.counters.bind_failures_total =
                    self.counters.bind_failures_total.saturating_add(1);
                let rollback_errors = self.rollback_reserved_blocks(session, &new_blocks);
                let message = mapped_error.to_string();
                if rollback_errors.is_empty() {
                    return Err(mapped_error);
                }
                return Err(CudaPagedKvError::Internal(format!(
                    "{message}; rollback errors: {}",
                    rollback_errors.join("; ")
                )));
            }
        };
        let mut blocks = record.blocks.clone();
        let new_bindings = match self.mark_blocks_mapped(sequence, &new_blocks) {
            Ok(bindings) => bindings,
            Err(error) => {
                // Best-effort restore of the prior native table generation.
                let restore_generation = observation.generation.saturating_add(1);
                let restore_committed = record.committed_tokens;
                let restore_ids = record.block_ids();
                let restore = session.gpu_paged_kv_bind_sequence(
                    sequence,
                    restore_generation,
                    observation.generation,
                    &restore_ids,
                    restore_committed,
                );
                let rollback_errors = self.rollback_reserved_blocks(session, &new_blocks);
                if restore.is_err() || !rollback_errors.is_empty() {
                    return Err(CudaPagedKvError::Internal(format!(
                        "{error}; restore={:?}; rollback errors: {}",
                        restore.err().map(|e| e.to_string()),
                        rollback_errors.join("; ")
                    )));
                }
                return Err(error);
            }
        };
        blocks.extend(new_bindings);
        let tick = self.next_tick();
        let updated = DeviceSequence {
            generation: observation.generation.max(next_generation),
            blocks,
            committed_tokens: observation.committed_tokens,
            capacity_tokens: observation
                .capacity_tokens
                .max(planned_capacity_tokens),
            created_tick: record.created_tick,
            last_used_tick: tick,
        };
        self.sequences.insert(sequence, updated);
        self.sequence_snapshot(sequence).ok_or_else(|| {
            CudaPagedKvError::Internal("sequence disappeared after extension".to_string())
        })
    }

    /// Update RAMforge's bookkeeping for the native committed-token count after
    /// a successful decode. Native sequence info remains authoritative.
    pub fn note_committed_tokens(
        &mut self,
        sequence: u32,
        committed_tokens: u32,
    ) -> Result<(), CudaPagedKvError> {
        let record = self.sequences.get_mut(&sequence).ok_or_else(|| {
            CudaPagedKvError::InvalidSequence(format!("sequence {sequence} is not bound"))
        })?;
        if committed_tokens > record.capacity_tokens {
            return Err(CudaPagedKvError::InvalidSequence(format!(
                "committed_tokens {committed_tokens} exceeds managed capacity {}",
                record.capacity_tokens
            )));
        }
        record.committed_tokens = committed_tokens;
        record.last_used_tick = self.tick.saturating_add(1);
        self.tick = self.tick.saturating_add(1);
        Ok(())
    }

    pub fn sequence_committed_tokens(&self, sequence: u32) -> Result<u32, CudaPagedKvError> {
        self.sequences
            .get(&sequence)
            .map(|record| record.committed_tokens)
            .ok_or_else(|| {
                CudaPagedKvError::InvalidSequence(format!("sequence {sequence} is not bound"))
            })
    }

    fn release_block_internal(
        &mut self,
        session: &mut ForgeCoreSession,
        block_id: u64,
        _reason: ReleaseReason,
    ) -> Result<NativeStreamingReleaseOutcome, CudaPagedKvError> {
        if let Some(reason) = self.pending_copy_block_reason(block_id) {
            return Err(CudaPagedKvError::Busy(reason));
        }
        let block = self.blocks.get(&block_id).ok_or_else(|| {
            CudaPagedKvError::BlockNotFound(format!("block id {block_id} is not registered"))
        })?;
        if !block.owners.is_empty() || block.state == CudaPagedKvBlockState::Mapped {
            return Err(CudaPagedKvError::Busy(format!(
                "block id {block_id} is referenced by sequence owner(s) {:?}; unbind their tables first",
                block.owners
            )));
        }
        if block.state == CudaPagedKvBlockState::PendingRelease {
            return Err(CudaPagedKvError::BlockInUse(format!(
                "block id {block_id} is already pending deferred release"
            )));
        }
        let resource_id = block.resource_id;
        let resource_generation = block.resource_generation;
        let reservation_id = block.reservation_id;
        let release_result = session
            .gpu_paged_kv_release_block_with_completion(resource_id, resource_generation);
        let (outcome, completion) = match release_result {
            Ok(result) => result,
            Err(error) => {
                let mapped =
                    map_forge_gpu_error(&format!("release block {block_id}"), error);
                let safety = session.provider_safety_observation();
                if safety.requires_recovery() || safety.requires_process_restart() {
                    return Err(CudaPagedKvError::FailedRetained(format!(
                        "{mapped}; provider safety requires process restart: {}",
                        safety.summary()
                    )));
                }
                return Err(mapped);
            }
        };
        let observation = completion.query();
        let completion_destroyed =
            matches!(observation.state, NativeStreamingReleaseState::Destroyed);
        let completion_failed = match &observation.state {
            NativeStreamingReleaseState::Failed(message) => Some(message.clone()),
            _ => None,
        };
        let owner_quiescent = self.owner_buffers_quiescent(block);
        let must_wait = outcome.deferred
            || !completion_destroyed
            || completion_failed.is_some()
            || !owner_quiescent;
        if must_wait {
            // Transition the budget reservation before mutating block state
            // so a failed transition cannot leave the block ledger divergent.
            self.budget.mark_pending_release(reservation_id)?;
            let tick = self.next_tick();
            if let Some(block) = self.blocks.get_mut(&block_id) {
                block.state = CudaPagedKvBlockState::PendingRelease;
                block.deferred_release = true;
                block.owner_sequence = None;
                block.owners.clear();
                block.release_completion = Some(completion);
                block.last_used_tick = tick;
                block.reuse_rejection_reason = Some("pending deferred release".to_string());
            }
            self.counters.blocks_pending_release_deferred_total = self
                .counters
                .blocks_pending_release_deferred_total
                .saturating_add(1);
            if let Some(message) = completion_failed {
                return Err(CudaPagedKvError::Native(format!(
                    "forgeCORE release completion for block {block_id} failed: {message}"
                )));
            }
            return Ok(outcome);
        }
        // Native deferred-release completion reports Destroyed and owner
        // buffers are quiescent. Transition and finalize the budget before
        // removing the block so a failed transition cannot orphan the charge.
        self.counters.release_completions_destroyed_total = self
            .counters
            .release_completions_destroyed_total
            .saturating_add(1);
        self.budget.mark_pending_release(reservation_id)?;
        self.budget.finalize_release(reservation_id)?;
        let removed = self.blocks.remove(&block_id).ok_or_else(|| {
            CudaPagedKvError::Internal("block disappeared during release".to_string())
        })?;
        drop(removed.release_completion);
        drop(removed.owner_k);
        drop(removed.owner_v);
        self.counters.blocks_released_physical_total = self
            .counters
            .blocks_released_physical_total
            .saturating_add(1);
        Ok(outcome)
    }

    pub fn release_block(
        &mut self,
        session: &mut ForgeCoreSession,
        block_id: u64,
    ) -> Result<NativeStreamingReleaseOutcome, CudaPagedKvError> {
        self.release_block_internal(session, block_id, ReleaseReason::Manual)
    }

    /// Deterministic eviction of free, quiescent blocks in LRU order
    /// (`last_used_tick`, then `block_id`). Mapped, reserved, blocked-by-lease
    /// and pending-release blocks are never evicted. Deferred physical releases
    /// remain pending and charged until their native views drain.
    ///
    /// The configured [`CudaPagedKvEvictionPolicy`] governs this explicit
    /// eviction request: `Reject` reports a skip and evicts nothing;
    /// `EvictFreeLru` reclaims eligible free blocks deterministically.
    pub fn evict_free_blocks(
        &mut self,
        session: &mut ForgeCoreSession,
        max_blocks: Option<u32>,
    ) -> Result<CudaPagedKvEvictionReport, CudaPagedKvError> {
        self.evict_free_blocks_internal(session, max_blocks, true)
    }

    fn evict_free_blocks_internal(
        &mut self,
        session: &mut ForgeCoreSession,
        max_blocks: Option<u32>,
        respect_policy: bool,
    ) -> Result<CudaPagedKvEvictionReport, CudaPagedKvError> {
        let free_before = self
            .blocks
            .values()
            .filter(|block| block.state == CudaPagedKvBlockState::Free)
            .count() as u32;
        let candidates = self.free_blocks_lru();
        let mut report = CudaPagedKvEvictionReport {
            schema_version: CUDA_PAGED_KV_SCHEMA_VERSION,
            policy: self.eviction_policy,
            candidates_considered: 0,
            evicted_blocks: Vec::new(),
            pending_releases: Vec::new(),
            skipped: Vec::new(),
            bytes_release_requested: 0,
            bytes_finalized: 0,
            free_blocks_before: free_before,
            free_blocks_after: free_before,
            reusable_blocks_after: 0,
            errors: Vec::new(),
        };
        if respect_policy && self.eviction_policy == CudaPagedKvEvictionPolicy::Reject {
            report.skipped.push(CudaPagedKvEvictionSkip {
                block_id: 0,
                reason: "eviction policy reject".to_string(),
            });
            report.reusable_blocks_after = self
                .blocks
                .values()
                .filter(|block| {
                    block.state == CudaPagedKvBlockState::Free
                        && self.block_reuse_state(session, block).0
                })
                .count() as u32;
            return Ok(report);
        }
        let limit = max_blocks.unwrap_or(u32::MAX);
        let mut attempted = 0u32;
        for block_id in candidates {
            if attempted >= limit {
                break;
            }
            let Some(block) = self.blocks.get(&block_id) else {
                continue;
            };
            report.candidates_considered = report.candidates_considered.saturating_add(1);
            let bytes = block.k_bytes.saturating_add(block.v_bytes);
            let (reusable, reason) = self.block_reuse_state(session, block);
            if !reusable {
                let reason = reason.unwrap_or_else(|| "not reusable".to_string());
                report.skipped.push(CudaPagedKvEvictionSkip {
                    block_id,
                    reason: reason.clone(),
                });
                self.counters.reuse_rejections_total =
                    self.counters.reuse_rejections_total.saturating_add(1);
                self.counters.last_reuse_rejection = Some(format!("block {block_id}: {reason}"));
                continue;
            }
            attempted = attempted.saturating_add(1);
            self.counters.blocks_evicted_total =
                self.counters.blocks_evicted_total.saturating_add(1);
            match self.release_block_internal(session, block_id, ReleaseReason::Eviction) {
                Ok(outcome) => {
                    report.evicted_blocks.push(block_id);
                    report.bytes_release_requested =
                        report.bytes_release_requested.saturating_add(bytes);
                    if outcome.deferred {
                        report.pending_releases.push(block_id);
                    } else {
                        report.bytes_finalized = report.bytes_finalized.saturating_add(bytes);
                    }
                }
                Err(error) => {
                    self.counters.eviction_rejections_total =
                        self.counters.eviction_rejections_total.saturating_add(1);
                    self.counters.last_eviction_rejection =
                        Some(format!("block {block_id}: {error}"));
                    report.errors.push(format!("block {block_id}: {error}"));
                }
            }
        }
        report.free_blocks_after = self
            .blocks
            .values()
            .filter(|block| block.state == CudaPagedKvBlockState::Free)
            .count() as u32;
        report.reusable_blocks_after = self
            .blocks
            .values()
            .filter(|block| {
                block.state == CudaPagedKvBlockState::Free
                    && self.block_reuse_state(session, block).0
            })
            .count() as u32;
        Ok(report)
    }

    /// Drain pending deferred releases whose native views have actually
    /// drained. Owner buffer `view_count == 0` (plus zero active R12.0
    /// users/operations on the owner) proves the forgeCORE payload dropped its
    /// view; only then are owners dropped and VRAM reservations finalized.
    pub fn drain_pending_releases(
        &mut self,
        session: &mut ForgeCoreSession,
    ) -> Result<u32, CudaPagedKvError> {
        let _ = self.drain_owner_copy_retirement(session)?;
        let pending = self
            .blocks
            .iter()
            .filter(|(_, block)| block.state == CudaPagedKvBlockState::PendingRelease)
            .map(|(block_id, block)| {
                (
                    *block_id,
                    block.reservation_id,
                    block.k_bytes.saturating_add(block.v_bytes),
                )
            })
            .collect::<Vec<_>>();
        if pending.is_empty() {
            return Ok(0);
        }
        let mut finalized = 0u32;
        let mut errors = Vec::new();
        for (block_id, reservation_id, _bytes) in pending {
            let Some(block) = self.blocks.get(&block_id) else {
                continue;
            };
            let Some(completion) = block.release_completion.as_ref() else {
                continue;
            };
            let observation = completion.query();
            if let NativeStreamingReleaseState::Failed(message) = &observation.state {
                // Keep this block pending/charged, but do not wedge draining of
                // other pending blocks behind one failed completion.
                errors.push(format!(
                    "pending release completion for block {block_id} failed: {message}"
                ));
                continue;
            }
            if !observation.destroyed || !self.owner_buffers_quiescent(block) {
                continue;
            }
            if let Err(error) = self.budget.finalize_release(reservation_id) {
                errors.push(format!(
                    "finalize pending release budget for block {block_id}: {error}"
                ));
                continue;
            }
            self.counters.release_completions_destroyed_total = self
                .counters
                .release_completions_destroyed_total
                .saturating_add(1);
            let Some(removed) = self.blocks.remove(&block_id) else {
                errors.push(format!(
                    "pending block {block_id} disappeared during drain after budget finalization"
                ));
                continue;
            };
            drop(removed.release_completion);
            drop(removed.owner_k);
            drop(removed.owner_v);
            self.counters.blocks_released_physical_total = self
                .counters
                .blocks_released_physical_total
                .saturating_add(1);
            self.counters.blocks_pending_release_drained_total = self
                .counters
                .blocks_pending_release_drained_total
                .saturating_add(1);
            finalized = finalized.saturating_add(1);
        }
        if !errors.is_empty() {
            return Err(CudaPagedKvError::Native(format!(
                "pending release drain completed {finalized} block(s) with errors: {}",
                errors.join("; ")
            )));
        }
        Ok(finalized)
    }

    /// Non-blocking snapshot of pending deferred releases and forgeCORE's
    /// exact completion observations.
    pub fn pending_release_report(&self, finalized: u32) -> CudaPagedKvPendingReleaseReport {
        self.pending_release_report_from_state(finalized, false)
    }

    /// Wait with a bounded timeout for all pending deferred releases to report
    /// `Destroyed` and finalize their VRAM reservations. Uses forgeCORE's
    /// per-resource completion `wait_timeout` (targeted, no global sync).
    pub fn wait_pending_releases(
        &mut self,
        session: &mut ForgeCoreSession,
        timeout: Duration,
    ) -> Result<CudaPagedKvPendingReleaseReport, CudaPagedKvError> {
        let deadline = Instant::now() + timeout;
        let mut finalized_total = 0u32;
        loop {
            let finalized = self.drain_pending_releases(session)?;
            finalized_total = finalized_total.saturating_add(finalized);
            let report = self.pending_release_report_from_state(finalized_total, false);
            if report.pending == 0 {
                return Ok(report);
            }
            let now = Instant::now();
            if now >= deadline {
                self.counters.release_completion_timeouts_total = self
                    .counters
                    .release_completion_timeouts_total
                    .saturating_add(1);
                return Err(CudaPagedKvError::PendingReleaseTimeout(format!(
                    "{} block(s) still pending release after {:?}: blocks={:?}",
                    report.pending, timeout, report.pending_blocks
                )));
            }
            let remaining = deadline.saturating_duration_since(now);
            let first_pending = self
                .blocks
                .iter()
                .filter(|(_, block)| block.state == CudaPagedKvBlockState::PendingRelease)
                .map(|(block_id, block)| (*block_id, block.release_completion.as_ref()))
                .find_map(|(block_id, completion)| completion.map(|c| (block_id, c)));
            let Some((_block_id, completion)) = first_pending else {
                continue;
            };
            match completion.wait_timeout(remaining) {
                Ok(_) => continue,
                Err(GpuError::NotReady(_)) => {
                    let _ = self.drain_pending_releases(session)?;
                    let report = self.pending_release_report_from_state(finalized_total, true);
                    if report.pending > 0 {
                        self.counters.release_completion_timeouts_total = self
                            .counters
                            .release_completion_timeouts_total
                            .saturating_add(1);
                    }
                    return Err(CudaPagedKvError::PendingReleaseTimeout(format!(
                        "{} block(s) still pending release after {:?}: blocks={:?}",
                        report.pending, timeout, report.pending_blocks
                    )));
                }
                Err(error) => {
                    return Err(CudaPagedKvError::Native(format!(
                        "completion wait failed: {error}"
                    )))
                }
            }
        }
    }

    fn unbind_sequence_core(
        &mut self,
        session: &mut ForgeCoreSession,
        sequence: u32,
        retain_blocks: bool,
    ) -> Result<CudaPagedKvSequenceReleaseReport, CudaPagedKvError> {
        let record = self.sequences.get(&sequence).cloned().ok_or_else(|| {
            CudaPagedKvError::InvalidSequence(format!("sequence {sequence} is not bound"))
        })?;
        self.validate_sequence_owned(&record, sequence)?;
        session.synchronize();
        if let Err(error) =
            session.gpu_paged_kv_unbind_sequence(sequence, record.generation)
        {
            let mapped =
                map_forge_gpu_error(&format!("unbind sequence {sequence}"), error);
            let safety = session.provider_safety_observation();
            if safety.requires_recovery() || safety.requires_process_restart() {
                return Err(CudaPagedKvError::FailedRetained(format!(
                    "{mapped}; provider safety requires process restart: {}",
                    safety.summary()
                )));
            }
            return Err(mapped);
        }
        self.sequences.remove(&sequence);
        let tick = self.next_tick();
        let mut release_ids = Vec::new();
        let mut shared_blocks_retained = 0u32;
        for binding in &record.blocks {
            let Some(block) = self.blocks.get_mut(&binding.block_id) else {
                continue;
            };
            block.owners.remove(&sequence);
            Self::sync_block_primary_owner(block);
            block.last_owner_sequence = Some(sequence);
            self.counters.blocks_unbound_total =
                self.counters.blocks_unbound_total.saturating_add(1);
            if block.owners.is_empty() {
                block.last_used_tick = tick;
                block.deferred_release = false;
                block.release_completion = None;
                block.reuse_rejection_reason = None;
                if retain_blocks {
                    block.state = CudaPagedKvBlockState::Free;
                } else {
                    block.state = CudaPagedKvBlockState::Free;
                    release_ids.push(binding.block_id);
                }
            } else {
                block.last_used_tick = tick;
                shared_blocks_retained = shared_blocks_retained.saturating_add(1);
            }
        }
        let mut report = CudaPagedKvSequenceReleaseReport {
            sequence,
            blocks_released: 0,
            pending_releases: 0,
            blocks_returned_to_pool: 0,
            blocks_evicted: 0,
            free_blocks_after: 0,
            reusable_blocks_after: 0,
            shared_blocks_retained,
            errors: Vec::new(),
        };
        if retain_blocks {
            // Bound by policy: keep at most max_free_blocks free blocks,
            // evicting excess reusable free blocks in deterministic LRU order.
            let free_blocks = self
                .blocks
                .values()
                .filter(|b| b.state == CudaPagedKvBlockState::Free)
                .count() as u32;
            let excess = free_blocks.saturating_sub(self.max_free_blocks);
            if excess > 0 {
                let eviction = self.evict_free_blocks_internal(session, Some(excess), false)?;
                report.blocks_released = eviction.evicted_blocks.len() as u32;
                report.blocks_evicted = eviction.evicted_blocks.len() as u32;
                report.pending_releases = eviction.pending_releases.len() as u32;
                report.errors.extend(eviction.errors);
            }
            report.free_blocks_after = self
                .blocks
                .values()
                .filter(|b| b.state == CudaPagedKvBlockState::Free)
                .count() as u32;
            report.reusable_blocks_after = self
                .blocks
                .values()
                .filter(|b| {
                    b.state == CudaPagedKvBlockState::Free
                        && self.block_reuse_state(session, b).0
                })
                .count() as u32;
            report.blocks_returned_to_pool = report.free_blocks_after;
        } else {
            for block_id in release_ids {
                match self.release_block_internal(
                    session,
                    block_id,
                    ReleaseReason::SequenceRelease,
                ) {
                    Ok(outcome) => {
                        report.blocks_released = report.blocks_released.saturating_add(1);
                        if outcome.deferred {
                            report.pending_releases = report.pending_releases.saturating_add(1);
                        }
                    }
                    Err(error) => report.errors.push(format!("block {block_id}: {error}")),
                }
            }
            report.free_blocks_after = self
                .blocks
                .values()
                .filter(|b| b.state == CudaPagedKvBlockState::Free)
                .count() as u32;
            report.reusable_blocks_after = self
                .blocks
                .values()
                .filter(|b| {
                    b.state == CudaPagedKvBlockState::Free
                        && self.block_reuse_state(session, b).0
                })
                .count() as u32;
        }
        if report.errors.is_empty() {
            Ok(report)
        } else {
            Err(CudaPagedKvError::Native(format!(
                "release sequence {sequence} completed with errors: {}",
                report.errors.join("; ")
            )))
        }
    }

    /// Unbind a sequence and release all of its blocks physically (M1
    /// behavior; used for explicit release/cleanup paths).
    pub fn unbind_and_release_sequence(
        &mut self,
        session: &mut ForgeCoreSession,
        sequence: u32,
    ) -> Result<CudaPagedKvSequenceReleaseReport, CudaPagedKvError> {
        self.unbind_sequence_core(session, sequence, false)
    }

    /// Unbind a normally completed sequence, returning its blocks to the
    /// bounded free reuse pool (evicting excess in deterministic LRU order).
    pub fn unbind_sequence_to_pool(
        &mut self,
        session: &mut ForgeCoreSession,
        sequence: u32,
    ) -> Result<CudaPagedKvSequenceReleaseReport, CudaPagedKvError> {
        let report = self.unbind_sequence_core(session, sequence, true)?;
        self.counters.sequences_completed_total =
            self.counters.sequences_completed_total.saturating_add(1);
        Ok(report)
    }

    /// Cancel/fail a sequence: release its blocks physically rather than
    /// returning potentially failed-path blocks to the free pool.
    pub fn cancel_sequence(
        &mut self,
        session: &mut ForgeCoreSession,
        sequence: u32,
    ) -> Result<CudaPagedKvSequenceReleaseReport, CudaPagedKvError> {
        let mut report = self.unbind_sequence_core(session, sequence, false)?;
        self.counters.sequences_cancelled_total =
            self.counters.sequences_cancelled_total.saturating_add(1);
        if let Err(error) = self.drain_pending_releases(session) {
            report.errors.push(format!("drain pending releases: {error}"));
            return Err(CudaPagedKvError::Native(format!(
                "sequence {sequence} cancelled but pending-release drain failed: {}",
                report.errors.join("; ")
            )));
        }
        Ok(report)
    }

    /// Explicitly unload a sequence: unbind it and release its private blocks
    /// physically. Blocks still owned by sibling forks remain mapped/charged;
    /// unique blocks are released through forgeCORE's completion contract and
    /// any deferred release is drained before reporting success.
    pub fn unload_sequence(
        &mut self,
        session: &mut ForgeCoreSession,
        sequence: u32,
    ) -> Result<CudaPagedKvSequenceReleaseReport, CudaPagedKvError> {
        let mut report = self.unbind_sequence_core(session, sequence, false)?;
        self.counters.sequences_unloaded_total =
            self.counters.sequences_unloaded_total.saturating_add(1);
        if let Err(error) = self.drain_pending_releases(session) {
            report.errors.push(format!("drain pending releases: {error}"));
            return Err(CudaPagedKvError::Native(format!(
                "sequence {sequence} unloaded but pending-release drain failed: {}",
                report.errors.join("; ")
            )));
        }
        Ok(report)
    }

    pub fn acquire_read_lease(
        &self,
        session: &ForgeCoreSession,
        block_id: u64,
    ) -> Result<NativeStreamingLease, CudaPagedKvError> {
        let block = self.blocks.get(&block_id).ok_or_else(|| {
            CudaPagedKvError::BlockNotFound(format!("block id {block_id} is not registered"))
        })?;
        session
            .gpu_paged_kv_acquire_read_lease(block.resource_id, block.resource_generation)
            .map_err(|error| map_forge_gpu_error("acquire read lease", error))
    }

    pub fn acquire_write_lease(
        &self,
        session: &ForgeCoreSession,
        block_id: u64,
    ) -> Result<NativeStreamingLease, CudaPagedKvError> {
        let block = self.blocks.get(&block_id).ok_or_else(|| {
            CudaPagedKvError::BlockNotFound(format!("block id {block_id} is not registered"))
        })?;
        session
            .gpu_paged_kv_acquire_write_lease(block.resource_id, block.resource_generation)
            .map_err(|error| map_forge_gpu_error("acquire write lease", error))
    }

    pub fn acquire_operation_lease(
        &self,
        session: &ForgeCoreSession,
        block_ids: &[u64],
    ) -> Result<NativeStreamingOperationLease, CudaPagedKvError> {
        let mut refs = Vec::with_capacity(block_ids.len());
        for block_id in block_ids {
            let block = self.blocks.get(block_id).ok_or_else(|| {
                CudaPagedKvError::BlockNotFound(format!("block id {block_id} is not registered"))
            })?;
            refs.push(NativeStreamingResourceRef::new(
                block.resource_id,
                block.resource_generation,
            ));
        }
        session
            .gpu_paged_kv_acquire_operation_lease(&refs)
            .map_err(|error| map_forge_gpu_error("acquire operation lease", error))
    }

    /// Explicit evidence/test mutation: overwrite one external block's K and V
    /// allocations with zeros through R12.0 transfers. Caller must ensure the
    /// context is synchronized and this is not an execution-time staging copy.
    pub fn overwrite_block_with_zeros_for_evidence(
        &self,
        block_id: u64,
    ) -> Result<(), CudaPagedKvError> {
        let block = self.blocks.get(&block_id).ok_or_else(|| {
            CudaPagedKvError::BlockNotFound(format!("block id {block_id} is not registered"))
        })?;
        let max_bytes = block.k_bytes.max(block.v_bytes);
        let mut stream = self
            .runtime
            .create_stream(self.device, GpuStreamKind::Transfer)?;
        let mut host = self
            .runtime
            .allocate_host_pinned(self.device, max_bytes)?;
        let zeros = vec![0u8; usize::try_from(max_bytes).map_err(|_| {
            CudaPagedKvError::InvalidLayout("block size exceeds usize".to_string())
        })?];
        host.write_host(0, &zeros)?;
        let report = self
            .runtime
            .submit_transfer(
                &stream,
                GpuTransferRequest::between(&host, 0, &block.owner_k, 0, block.k_bytes),
            )?
            .wait()?;
        if !report.completed {
            return Err(CudaPagedKvError::Internal(
                "zero overwrite of K block did not complete".to_string(),
            ));
        }
        let report = self
            .runtime
            .submit_transfer(
                &stream,
                GpuTransferRequest::between(&host, 0, &block.owner_v, 0, block.v_bytes),
            )?
            .wait()?;
        if !report.completed {
            return Err(CudaPagedKvError::Internal(
                "zero overwrite of V block did not complete".to_string(),
            ));
        }
        let _ = host.release();
        let _ = stream.release();
        Ok(())
    }

    /// Inspect manager bookkeeping against native state. This is read-only and
    /// intended for diagnostics/tests before and after lifecycle operations.
    pub fn verify_consistency(
        &self,
        session: &ForgeCoreSession,
    ) -> Result<CudaPagedKvConsistencyCheck, CudaPagedKvError> {
        let mut issues = Vec::new();
        let mut checked_sequences = 0u32;
        let mut checked_blocks = 0u32;
        let native_sequences = session
            .gpu_paged_kv_sequences()
            .map_err(|error| map_forge_gpu_error("query native sequences", error))?;
        let native_by_sequence = native_sequences
            .iter()
            .map(|observation| (observation.sequence, observation.clone()))
            .collect::<BTreeMap<_, _>>();
        let native_resources = session
            .gpu_paged_kv_resources()
            .map_err(|error| map_forge_gpu_error("query native resources", error))?;
        let native_by_resource = native_resources
            .iter()
            .map(|observation| {
                (
                    (
                        observation.observation.resource_id,
                        observation.observation.resource_generation,
                    ),
                    observation.clone(),
                )
            })
            .collect::<BTreeMap<_, _>>();
        for (sequence, record) in &self.sequences {
            checked_sequences = checked_sequences.saturating_add(1);
            if let Err(error) = self.validate_sequence_owned(record, *sequence) {
                issues.push(format!("sequence {sequence}: {error}"));
            }
            match native_by_sequence.get(sequence) {
                Some(native) => {
                    if native.generation != record.generation {
                        issues.push(format!(
                            "sequence {sequence} generation mismatch: managed={} native={}",
                            record.generation, native.generation
                        ));
                    }
                    if native.committed_tokens != record.committed_tokens {
                        issues.push(format!(
                            "sequence {sequence} committed mismatch: managed={} native={}",
                            record.committed_tokens, native.committed_tokens
                        ));
                    }
                    let managed_blocks = record.block_ids();
                    if native.block_ids != managed_blocks {
                        issues.push(format!(
                            "sequence {sequence} block table mismatch: managed={:?} native={:?}",
                            managed_blocks, native.block_ids
                        ));
                    }
                }
                None => issues.push(format!(
                    "managed sequence {sequence} is absent from native state"
                )),
            }
        }
        for native in &native_sequences {
            if !self.sequences.contains_key(&native.sequence) {
                issues.push(format!(
                    "native sequence {} is not managed by RAMforge",
                    native.sequence
                ));
            }
        }
        for (block_id, block) in &self.blocks {
            checked_blocks = checked_blocks.saturating_add(1);
            if !block.owners.is_empty() {
                if block.state != CudaPagedKvBlockState::Mapped {
                    issues.push(format!(
                        "block {block_id} has sequence owner(s) {:?} but state {}",
                        block.owners,
                        block.state.label()
                    ));
                }
                for owner in &block.owners {
                    let Some(sequence) = self.sequences.get(owner) else {
                        issues.push(format!(
                            "block {block_id} is owned by missing sequence {owner}"
                        ));
                        continue;
                    };
                    let matches = sequence
                        .blocks
                        .iter()
                        .filter(|binding| binding.block_id == *block_id)
                        .count();
                    if matches != 1 {
                        issues.push(format!(
                            "block {block_id} has {matches} bindings in owner sequence {owner}"
                        ));
                    }
                }
            } else if block.state == CudaPagedKvBlockState::Mapped {
                issues.push(format!("mapped block {block_id} has no owner sequence"));
            }
            match native_by_resource.get(&(block.resource_id, block.resource_generation)) {
                Some(native) => {
                    if block.state == CudaPagedKvBlockState::PendingRelease {
                        issues.push(format!(
                            "pending-release block {block_id} is still present in native resources"
                        ));
                    }
                    if native.block_id != block.block_id
                        || native.block_generation != block.block_generation
                    {
                        issues.push(format!(
                            "block {block_id} native identity mismatch: block={}/{} native={}/{}",
                            block.block_id,
                            block.block_generation,
                            native.block_id,
                            native.block_generation
                        ));
                    }
                    let expected_refs = match block.state {
                        CudaPagedKvBlockState::Mapped => block.owners.len() as u32,
                        _ => 0,
                    };
                    if native.sequence_refs != expected_refs {
                        issues.push(format!(
                            "block {block_id} native sequence_refs {} != expected {expected_refs} for state {}",
                            native.sequence_refs,
                            block.state.label()
                        ));
                    }
                    if native.observation.immutable {
                        issues.push(format!("block {block_id} is unexpectedly immutable"));
                    }
                }
                None => {
                    if block.state != CudaPagedKvBlockState::PendingRelease {
                        issues.push(format!(
                            "block {block_id} ({}) is missing from native resources",
                            block.state.label()
                        ));
                    }
                }
            }
        }
        let budget = self.budget.snapshot()?;
        let accounting = self.budget.verify_accounting()?;
        if !accounting.ok {
            issues.extend(accounting.issues.iter().cloned());
        }
        for block in self.blocks.values() {
            let Some(entry) = budget
                .entries
                .iter()
                .find(|entry| entry.reservation_id == block.reservation_id)
            else {
                issues.push(format!(
                    "block {} reservation {} is missing from device budget",
                    block.block_id, block.reservation_id
                ));
                continue;
            };
            let expected_state = if block.state == CudaPagedKvBlockState::PendingRelease {
                crate::device_budget::DeviceReservationState::PendingRelease
            } else {
                crate::device_budget::DeviceReservationState::Committed
            };
            if entry.state != expected_state {
                issues.push(format!(
                    "block {} reservation state {:?} != expected {:?}",
                    block.block_id, entry.state, expected_state
                ));
            }
        }
        Ok(CudaPagedKvConsistencyCheck {
            ok: issues.is_empty(),
            checked_sequences,
            checked_blocks,
            issues,
        })
    }

    /// Clean up every sequence and block on the owner thread. All native
    /// mutations happen through public forgeCORE APIs in safe order.
    pub fn cleanup(
        &mut self,
        session: &mut ForgeCoreSession,
    ) -> Result<CudaPagedKvCleanupReport, CudaPagedKvError> {
        let budget_before = self.budget.snapshot()?;
        let mut errors = Vec::new();
        // FC-PAGED-KV-D09/D10: idle transactional preimage scratch buffers are
        // cached in runtime-owned allocations until trimmed or the context is
        // dropped. A clean manager shutdown disables the cache so released
        // buffers are destroyed instead of lingering in runtime accounting;
        // active transaction leases are unaffected and release on terminal
        // proof (or remain retained fail-closed) below.
        if let Err(error) = session.set_gpu_paged_kv_scratch_cache_limit(0, 0) {
            errors.push(format!("clear paged-KV scratch cache limit: {error}"));
        }
        if let Err(error) = self.drain_owner_copy_retirement(session) {
            errors.push(format!("drain paged-KV copy retirement: {error}"));
        }
        if let Some(pending) = self.pending_copy.as_ref() {
            errors.push(format!(
                "pending paged-KV copy retirement retains source block {}, destination block {} and base owner GpuBuffers ({})",
                pending.source_block_id,
                pending.destination_block_id,
                if pending.failed_retained {
                    "failed-retained; process restart required"
                } else {
                    "owner-thread drain pending"
                }
            ));
        }
        let mut sequences_unbound = 0u32;
        let mut blocks_released = 0u32;
        let mut pending_releases = 0u32;
        let sequence_ids = self.sequences.keys().copied().collect::<Vec<_>>();
        for sequence in sequence_ids {
            match self.unbind_and_release_sequence(session, sequence) {
                Ok(report) => {
                    sequences_unbound = sequences_unbound.saturating_add(1);
                    blocks_released = blocks_released.saturating_add(report.blocks_released);
                    pending_releases = pending_releases.saturating_add(report.pending_releases);
                }
                Err(error) => errors.push(format!("sequence {sequence}: {error}")),
            }
        }
        let bound_blocks = self
            .blocks
            .iter()
            .filter(|(block_id, block)| {
                block.state != CudaPagedKvBlockState::PendingRelease
                    && block.state != CudaPagedKvBlockState::Mapped
                    && block.owners.is_empty()
                    && self.pending_copy_block_reason(**block_id).is_none()
            })
            .map(|(block_id, _)| *block_id)
            .collect::<Vec<_>>();
        for block_id in bound_blocks {
            match self.release_block_internal(session, block_id, ReleaseReason::Cleanup) {
                Ok(outcome) => {
                    blocks_released = blocks_released.saturating_add(1);
                    if outcome.deferred {
                        pending_releases = pending_releases.saturating_add(1);
                    }
                }
                Err(error) => errors.push(format!("block {block_id}: {error}")),
            }
        }
        let pending_releases_drained = match self.drain_pending_releases(session) {
            Ok(count) => count,
            Err(error) => {
                errors.push(format!("drain pending releases: {error}"));
                0
            }
        };
        let budget_after = self.budget.snapshot()?;
        let accounting = self.budget.verify_accounting()?;
        let native_state = session
            .gpu_paged_kv_state()
            .ok()
            .map(|state| self.native_state_snapshot(&state));
        let consistency = self.verify_consistency(session).ok();
        if let Some(check) = consistency.as_ref() {
            if !check.ok {
                errors.extend(check.issues.iter().cloned());
            }
        }
        let sequences_remaining = self.sequences.len() as u32;
        let blocks_remaining = self.blocks.len() as u32;
        let native_clean = native_state.as_ref().is_some_and(|state| {
            state.registered_blocks == 0
                && state.mapped_blocks == 0
                && state.active_sequences == 0
                && state.registry.live_resources == 0
                && state.registry.bound_resources == 0
                && state.registry.inflight_operations == 0
        });
        if !accounting.ok {
            errors.extend(accounting.issues.iter().cloned());
        }
        let pool_counts_after = self.pool_counts_from_current_state(session);
        let complete = errors.is_empty()
            && self.pending_copy.is_none()
            && self.retirement_queue.observation().map(|obs| obs.pending == 0).unwrap_or(false)
            && sequences_remaining == 0
            && blocks_remaining == 0
            && budget_after.used_bytes == 0
            && native_clean;
        Ok(CudaPagedKvCleanupReport {
            schema_version: CUDA_PAGED_KV_SCHEMA_VERSION,
            sequences_unbound,
            blocks_released,
            pending_releases,
            pending_releases_drained,
            blocks_remaining,
            sequences_remaining,
            budget_before,
            budget_after,
            budget_accounting_ok: accounting.ok,
            native_state_after: native_state,
            pool_counts_after: Some(pool_counts_after),
            errors,
            complete,
        })
    }

    /// Drop any retained owner records and finalize the ledger after the
    /// context has already been dropped and native resources are gone. Blocks
    /// with a tracked release completion are only finalized when the exact
    /// `(resource_id, resource_generation)` completion reports `Destroyed`;
    /// records whose completion did not reach `Destroyed` are retained so the
    /// ledger never treats an unproven release as finalized.
    pub fn finalize_after_context_drop(&mut self) {
        if self.pending_copy.is_some() {
            let observation = self.retirement_queue.drain().ok();
            let failed_retained = self.pending_copy.as_ref().is_some_and(|pending| {
                pending.failed_retained
                    || observation.as_ref().is_some_and(|obs| {
                        obs.failed_retained > pending.baseline_failed_retained
                    })
            });
            if failed_retained {
                if let Some(pending) = self.pending_copy.as_mut() {
                    pending.failed_retained = true;
                }
                // Fail-closed: keep all base owner buffers and budget charges
                // until process restart. Context teardown cannot prove the
                // retired operation reached a safe terminal disposition.
                return;
            }
            let Some(observation) = observation else {
                return;
            };
            if observation.pending > 0 {
                // Owner-thread drain is still required; retain base owners.
                return;
            }
            let mut pending = self.pending_copy.take().expect("pending copy checked");
            if let Some(mut stream) = pending.stream.take() {
                let _ = stream.release();
            }
            for block_id in [pending.source_block_id, pending.destination_block_id] {
                if let Some(block) = self.blocks.remove(&block_id) {
                    drop(block.release_completion);
                    drop(block.owner_k);
                    drop(block.owner_v);
                    let _ = self.budget.finalize_release(block.reservation_id);
                    self.counters.blocks_released_physical_total = self
                        .counters
                        .blocks_released_physical_total
                        .saturating_add(1);
                }
            }
        }
        let block_ids = self.blocks.keys().copied().collect::<Vec<_>>();
        for block_id in block_ids {
            let completion_destroyed = self
                .blocks
                .get(&block_id)
                .and_then(|block| block.release_completion.as_ref())
                .is_none_or(|completion| completion.query().destroyed);
            if !completion_destroyed {
                continue;
            }
            if let Some(block) = self.blocks.remove(&block_id) {
                drop(block.owner_k);
                drop(block.owner_v);
                let _ = self.budget.finalize_release(block.reservation_id);
                self.counters.blocks_released_physical_total = self
                    .counters
                    .blocks_released_physical_total
                    .saturating_add(1);
            }
        }
        if self.blocks.is_empty() {
            self.sequences.clear();
        }
    }

    fn native_state_snapshot(&self, state: &GpuPagedKvState) -> CudaPagedKvNativeStateSnapshot {
        CudaPagedKvNativeStateSnapshot {
            contract_version: state.contract_version,
            layout: CudaPagedKvLayoutSnapshot::from_layout(&state.layout, &self.derived),
            registered_blocks: state.registered_blocks,
            mapped_blocks: state.mapped_blocks,
            active_sequences: state.active_sequences,
            metadata_transfer_bytes: state.metadata_transfer_bytes,
            native_attention_paged: state.native_attention_paged,
            total_block_reads: state.total_block_reads,
            total_token_writes: state.total_token_writes,
            last_table_generation: state.last_table_generation,
            registry: NativeStreamingStateSnapshot::from(state.registry),
        }
    }

    fn pool_counts_from_current_state(
        &self,
        session: &ForgeCoreSession,
    ) -> CudaPagedKvPoolCounts {
        let mut counts = CudaPagedKvPoolCounts {
            active_sequences: self.sequences.len() as u32,
            registered_blocks: self.blocks.len() as u32,
            ..CudaPagedKvPoolCounts::default()
        };
        for block in self.blocks.values() {
            match block.state {
                CudaPagedKvBlockState::Free => {
                    counts.free_blocks = counts.free_blocks.saturating_add(1);
                    if self.block_reuse_state(session, block).0 {
                        counts.reusable_blocks = counts.reusable_blocks.saturating_add(1);
                    } else {
                        counts.blocked_free_blocks =
                            counts.blocked_free_blocks.saturating_add(1);
                    }
                }
                CudaPagedKvBlockState::Reserved => {
                    counts.reserved_blocks = counts.reserved_blocks.saturating_add(1)
                }
                CudaPagedKvBlockState::Mapped => {
                    counts.mapped_blocks = counts.mapped_blocks.saturating_add(1);
                    if block.owners.len() > 1 {
                        counts.shared_mapped_blocks =
                            counts.shared_mapped_blocks.saturating_add(1);
                    } else {
                        counts.private_mapped_blocks =
                            counts.private_mapped_blocks.saturating_add(1);
                    }
                }
                CudaPagedKvBlockState::PendingRelease => {
                    counts.pending_release_blocks =
                        counts.pending_release_blocks.saturating_add(1)
                }
            }
        }
        if let Ok(budget) = self.budget.snapshot() {
            counts.reserved_budget_entries = budget
                .entries
                .iter()
                .filter(|entry| {
                    entry.state == crate::device_budget::DeviceReservationState::Reserved
                })
                .count() as u64;
            counts.committed_budget_entries = budget
                .entries
                .iter()
                .filter(|entry| {
                    entry.state == crate::device_budget::DeviceReservationState::Committed
                })
                .count() as u64;
            counts.pending_release_budget_entries = budget
                .entries
                .iter()
                .filter(|entry| {
                    entry.state == crate::device_budget::DeviceReservationState::PendingRelease
                })
                .count() as u64;
        }
        if let Ok(state) = session.gpu_paged_kv_state() {
            counts.active_readers = u64::from(state.registry.active_readers);
            counts.active_writers = u64::from(state.registry.active_writers);
            counts.inflight_operations = u64::from(state.registry.inflight_operations);
        }
        counts
    }

    pub fn snapshot(
        &self,
        session: Option<&ForgeCoreSession>,
    ) -> Result<CudaPagedKvSnapshot, CudaPagedKvError> {
        let budget = self.budget.snapshot()?;
        let native_state = match session {
            Some(session) => Some(self.native_state_snapshot(
                &session.gpu_paged_kv_state().map_err(|error| {
                    CudaPagedKvError::Native(format!("query paged-KV state: {error}"))
                })?,
            )),
            None => None,
        };
        let native_blocks = match session {
            Some(session) => session
                .gpu_paged_kv_resources()
                .map_err(|error| {
                    CudaPagedKvError::Native(format!("query paged-KV resources: {error}"))
                })?
                .into_iter()
                .map(CudaPagedKvBlockObservationSnapshot::from)
                .collect::<Vec<_>>(),
            None => Vec::new(),
        };
        let native_sequences = match session {
            Some(session) => session
                .gpu_paged_kv_sequences()
                .map_err(|error| {
                    CudaPagedKvError::Native(format!("query paged-KV sequences: {error}"))
                })?
                .into_iter()
                .map(|observation| (observation.sequence, observation))
                .collect::<BTreeMap<_, _>>(),
            None => BTreeMap::new(),
        };
        let native_by_resource = native_blocks
            .iter()
            .map(|block| {
                (
                    (block.resource_id, block.resource_generation),
                    block.clone(),
                )
            })
            .collect::<BTreeMap<_, _>>();
        let reservation_states = budget
            .entries
            .iter()
            .map(|entry| (entry.reservation_id, entry.state))
            .collect::<BTreeMap<_, _>>();
        let mut pool_counts = CudaPagedKvPoolCounts {
            active_sequences: self.sequences.len() as u32,
            registered_blocks: self.blocks.len() as u32,
            ..CudaPagedKvPoolCounts::default()
        };
        pool_counts.reserved_budget_entries = budget
            .entries
            .iter()
            .filter(|entry| entry.state == crate::device_budget::DeviceReservationState::Reserved)
            .count() as u64;
        pool_counts.committed_budget_entries = budget
            .entries
            .iter()
            .filter(|entry| entry.state == crate::device_budget::DeviceReservationState::Committed)
            .count() as u64;
        pool_counts.pending_release_budget_entries = budget
            .entries
            .iter()
            .filter(|entry| {
                entry.state == crate::device_budget::DeviceReservationState::PendingRelease
            })
            .count() as u64;
        if let Some(state) = native_state.as_ref() {
            pool_counts.active_readers = u64::from(state.registry.active_readers);
            pool_counts.active_writers = u64::from(state.registry.active_writers);
            pool_counts.inflight_operations = u64::from(state.registry.inflight_operations);
        }
        let mut pending_release_bytes = 0u64;
        let blocks = self
            .blocks
            .values()
            .map(|block| {
                let (reusable, reason) = if block.state == CudaPagedKvBlockState::Free {
                    match session {
                        Some(_) => self.block_reuse_state_from_native(block, &native_by_resource),
                        None => (
                            false,
                            Some("native session unavailable for quiescence check".to_string()),
                        ),
                    }
                } else {
                    (
                        false,
                        Some(match block.state {
                            CudaPagedKvBlockState::Reserved => {
                                "block is reserved for pending sequence binding".to_string()
                            }
                            CudaPagedKvBlockState::Mapped => format!(
                                "block is owned by sequence(s) {:?}",
                                block.owners
                            ),
                            CudaPagedKvBlockState::PendingRelease => {
                                "block is pending physical release".to_string()
                            }
                            CudaPagedKvBlockState::Free => "not reusable".to_string(),
                        }),
                    )
                };
                match block.state {
                    CudaPagedKvBlockState::Free => {
                        pool_counts.free_blocks = pool_counts.free_blocks.saturating_add(1);
                        if reusable {
                            pool_counts.reusable_blocks =
                                pool_counts.reusable_blocks.saturating_add(1);
                        } else {
                            pool_counts.blocked_free_blocks =
                                pool_counts.blocked_free_blocks.saturating_add(1);
                        }
                    }
                    CudaPagedKvBlockState::Reserved => {
                        pool_counts.reserved_blocks = pool_counts.reserved_blocks.saturating_add(1)
                    }
                    CudaPagedKvBlockState::Mapped => {
                        pool_counts.mapped_blocks = pool_counts.mapped_blocks.saturating_add(1);
                        if block.owners.len() > 1 {
                            pool_counts.shared_mapped_blocks =
                                pool_counts.shared_mapped_blocks.saturating_add(1);
                        } else {
                            pool_counts.private_mapped_blocks =
                                pool_counts.private_mapped_blocks.saturating_add(1);
                        }
                    }
                    CudaPagedKvBlockState::PendingRelease => {
                        pool_counts.pending_release_blocks =
                            pool_counts.pending_release_blocks.saturating_add(1);
                        pending_release_bytes =
                            pending_release_bytes.saturating_add(block.k_bytes.saturating_add(block.v_bytes));
                    }
                }
                let k_info = block.owner_k.info().ok();
                let v_info = block.owner_v.info().ok();
                CudaPagedKvBlockSnapshot {
                    block_id: block.block_id,
                    block_generation: block.block_generation,
                    resource_id: block.resource_id,
                    resource_generation: block.resource_generation,
                    assignment_generation: block.assignment_generation,
                    reservation_id: block.reservation_id,
                    k_bytes: block.k_bytes,
                    v_bytes: block.v_bytes,
                    sequence: if block.owners.len() == 1 {
                        block.owners.iter().next().copied()
                    } else {
                        None
                    },
                    owners: block.owners.iter().copied().collect(),
                    shared: block.owners.len() > 1,
                    state: block.state.label().to_string(),
                    reservation_state: reservation_states
                        .get(&block.reservation_id)
                        .map(|state| state.label().to_string())
                        .unwrap_or_else(|| "unknown".to_string()),
                    reusable,
                    reuse_rejection_reason: reason,
                    last_used_tick: block.last_used_tick,
                    ever_mapped: block.ever_mapped,
                    owner_k_buffer_id: k_info.as_ref().map(|info| info.resource_id.get()),
                    owner_v_buffer_id: v_info.as_ref().map(|info| info.resource_id.get()),
                    owner_k_generation: k_info.as_ref().map(|info| info.generation),
                    owner_v_generation: v_info.as_ref().map(|info| info.generation),
                    owner_k_view_count: k_info.as_ref().map(|info| info.view_count),
                    owner_v_view_count: v_info.as_ref().map(|info| info.view_count),
                    owner_k_active_readers: k_info.as_ref().map(|info| info.active_readers),
                    owner_v_active_readers: v_info.as_ref().map(|info| info.active_readers),
                    owner_k_active_writers: k_info.as_ref().map(|info| info.active_writers),
                    owner_v_active_writers: v_info.as_ref().map(|info| info.active_writers),
                    owner_k_pending_operations: k_info
                        .as_ref()
                        .map(|info| info.pending_operations),
                    owner_v_pending_operations: v_info
                        .as_ref()
                        .map(|info| info.pending_operations),
                    deferred_release: block.state == CudaPagedKvBlockState::PendingRelease,
                    release_completion: block
                        .release_completion
                        .as_ref()
                        .map(Self::completion_snapshot),
                    native_observation: native_by_resource
                        .get(&(block.resource_id, block.resource_generation))
                        .cloned(),
                }
            })
            .collect::<Vec<_>>();
        let sequences = self
            .sequences
            .iter()
            .map(|(sequence, record)| {
                let (shared_block_count, private_block_count) =
                    Self::sequence_block_ownership_counts(&self.blocks, record);
                let mut snapshot = self.sequence_snapshot(*sequence).unwrap_or_else(|| {
                    CudaPagedKvSequenceSnapshot {
                        sequence: *sequence,
                        managed_generation: record.generation,
                        managed_block_ids: record.block_ids(),
                        managed_committed_tokens: record.committed_tokens,
                        capacity_tokens: record.capacity_tokens,
                        native_generation: None,
                        native_committed_tokens: None,
                        native_capacity_tokens: None,
                        native_block_ids: None,
                        logical_mapping: Vec::new(),
                        shared_block_count,
                        private_block_count,
                        created_tick: record.created_tick,
                        last_used_tick: record.last_used_tick,
                    }
                });
                if let Some(native) = native_sequences.get(sequence) {
                    snapshot.native_generation = Some(native.generation);
                    snapshot.native_committed_tokens = Some(native.committed_tokens);
                    snapshot.native_capacity_tokens = Some(native.capacity_tokens);
                    snapshot.native_block_ids = Some(native.block_ids.clone());
                }
                snapshot
            })
            .collect::<Vec<_>>();
        let pending_release_blocks = self
            .blocks
            .values()
            .filter(|block| block.state == CudaPagedKvBlockState::PendingRelease)
            .map(|block| block.block_id)
            .collect::<Vec<_>>();
        let consistency = session.map(|session| {
            self.verify_consistency(session).unwrap_or(CudaPagedKvConsistencyCheck {
                ok: false,
                checked_sequences: self.sequences.len() as u32,
                checked_blocks: self.blocks.len() as u32,
                issues: vec!["consistency verification query failed".to_string()],
            })
        });
        let native_clean = native_state.as_ref().is_none_or(|state| {
            state.registered_blocks == 0
                && state.mapped_blocks == 0
                && state.active_sequences == 0
                && state.registry.live_resources == 0
                && state.registry.bound_resources == 0
                && state.registry.inflight_operations == 0
        });
        let clean = self.sequences.is_empty()
            && self.blocks.is_empty()
            && budget.used_bytes == 0
            && native_clean
            && consistency.as_ref().is_none_or(|check| check.ok);
        let provider_mirror_integrity = session.and_then(|session| {
            session
                .gpu_paged_kv_mirror_integrity()
                .ok()
                .map(CudaPagedKvMirrorIntegritySnapshot::from)
        });
        let provider_mutation_integrity = session
            .map(|session| session.memory_mutation_integrity().into());
        let retirement = self.retirement_snapshot()?;
        let scratch_pool = session.and_then(|session| {
            session
                .gpu_paged_kv_scratch_pool_observation()
                .ok()
                .map(CudaPagedKvScratchPoolSnapshot::from)
        });
        Ok(CudaPagedKvSnapshot {
            schema_version: CUDA_PAGED_KV_SCHEMA_VERSION,
            contract_version: CUDA_PAGED_KV_CONTRACT_VERSION,
            device: self.device_snapshot.clone(),
            layout: CudaPagedKvLayoutSnapshot::from_layout(&self.layout, &self.derived),
            budget,
            blocks,
            sequences,
            pending_release_blocks,
            native_state,
            native_blocks,
            pool_counts,
            counters: self.counters.clone(),
            pending_release_bytes,
            clean,
            consistency,
            provider_mirror_integrity,
            provider_mutation_integrity,
            retirement,
            scratch_pool,
            cpu_baseline_spread_policy:
                "Qwen2.5-1.5B Q4_0 behavioral comparison only; strict logit parity is not claimed"
                    .to_string(),
        })
    }

    pub fn native_block_observation(
        &self,
        session: &ForgeCoreSession,
        block_id: u64,
    ) -> Result<CudaPagedKvBlockObservationSnapshot, CudaPagedKvError> {
        let block = self.blocks.get(&block_id).ok_or_else(|| {
            CudaPagedKvError::BlockNotFound(format!("block id {block_id} is not registered"))
        })?;
        let observation = session
            .gpu_paged_kv_resource_observation(block.resource_id, block.resource_generation)
            .map_err(|error| {
                CudaPagedKvError::Native(format!("query block observation: {error}"))
            })?;
        Ok(CudaPagedKvBlockObservationSnapshot::from(observation))
    }

    pub fn native_sequence_observation(
        &self,
        session: &ForgeCoreSession,
        sequence: u32,
    ) -> Result<GpuPagedKvSequenceObservation, CudaPagedKvError> {
        session.gpu_paged_kv_sequence(sequence).map_err(|error| {
            CudaPagedKvError::Native(format!("query paged-KV sequence {sequence}: {error}"))
        })
    }

    pub fn native_sequences(
        &self,
        session: &ForgeCoreSession,
    ) -> Result<Vec<GpuPagedKvSequenceObservation>, CudaPagedKvError> {
        session
            .gpu_paged_kv_sequences()
            .map_err(|error| CudaPagedKvError::Native(format!("query paged-KV sequences: {error}")))
    }

    /// Read-only provider native/mirror coherence observation for the active
    /// model-level CUDA paged-KV session.
    pub fn mirror_integrity(
        &self,
        session: &ForgeCoreSession,
    ) -> Result<GpuPagedKvMirrorIntegrityObservation, CudaPagedKvError> {
        session
            .gpu_paged_kv_mirror_integrity()
            .map_err(|error| map_forge_gpu_error("query paged-KV mirror integrity", error))
    }

    /// Explicit provider mirror committed-token synchronization. Fork/COW
    /// provider operations reconcile committed-token lag internally; callers
    /// should use this only when an explicit mirror sync observation is
    /// required. Manager committed-token bookkeeping is updated from the
    /// authoritative native observations returned after the provider sync.
    pub fn sync_provider_mirror(
        &mut self,
        session: &mut ForgeCoreSession,
    ) -> Result<GpuPagedKvMirrorIntegrityObservation, CudaPagedKvError> {
        let observation = session
            .gpu_paged_kv_sync_mirror()
            .map_err(|error| map_forge_gpu_error("sync paged-KV mirror", error))?;
        let native_sequences = session
            .gpu_paged_kv_sequences()
            .map_err(|error| map_forge_gpu_error("observe synced paged-KV sequences", error))?;
        for native in native_sequences {
            if let Some(record) = self.sequences.get_mut(&native.sequence) {
                if record.generation == native.generation
                    && record.block_ids() == native.block_ids
                    && native.committed_tokens <= record.capacity_tokens
                {
                    record.committed_tokens = native.committed_tokens;
                }
            }
        }
        Ok(observation)
    }

    /// Fork a sequence's block table, committed prefix, native cell membership
    /// and shared-prefix ownership into a new destination sequence through the
    /// provider-owned atomic `gpu_paged_kv_fork_sequence` transaction
    /// (`CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION = 1`).
    ///
    /// RAMforge validates manager ownership/generation preconditions, asks
    /// forgeCORE to perform the native/Rust-mirror transaction, and mirrors the
    /// new sequence owner on shared blocks only after native success. No
    /// placeholder bind, generic `Memory::copy_seq`, source generation rebind
    /// or generic cell-range removal is used. Provider fork reconciles source
    /// native committed tokens and commits both mirrors atomically; RAMforge
    /// adopts the authoritative committed-token count for its own bookkeeping.
    pub fn fork_sequence(
        &mut self,
        session: &mut ForgeCoreSession,
        source_sequence: u32,
        destination_sequence: u32,
    ) -> Result<CudaPagedKvSequenceSnapshot, CudaPagedKvError> {
        self.validate_sequence_slot(session, destination_sequence)?;
        if source_sequence == destination_sequence {
            return Err(CudaPagedKvError::InvalidSequence(
                "paged-KV fork source and destination sequence ids must differ".to_string(),
            ));
        }
        let source_record = self.sequences.get(&source_sequence).cloned().ok_or_else(|| {
            CudaPagedKvError::InvalidSequence(format!(
                "source sequence {source_sequence} is not bound"
            ))
        })?;
        if self.sequences.contains_key(&destination_sequence) {
            return Err(CudaPagedKvError::InvalidSequence(format!(
                "destination sequence {destination_sequence} is already bound"
            )));
        }
        self.validate_sequence_owned(&source_record, source_sequence)?;
        let source_block_ids = source_record.block_ids();
        // Prevalidate every source block before the native transaction so no
        // fallible manager bookkeeping remains after provider commit.
        if source_record.blocks.iter().any(|binding| {
            !self.blocks.contains_key(&binding.block_id)
        }) {
            return Err(CudaPagedKvError::Internal(format!(
                "source sequence {source_sequence} references a missing managed block"
            )));
        }
        let destination_generation = source_record
            .generation
            .checked_add(1)
            .ok_or_else(|| {
                CudaPagedKvError::Internal(
                    "destination sequence generation overflow during fork".to_string(),
                )
            })?;
        let observation = session
            .gpu_paged_kv_fork_sequence(
                source_sequence,
                destination_sequence,
                destination_generation,
                0,
            )
            .map_err(|error| map_forge_gpu_error("fork paged-KV sequence", error))?;
        if observation.generation != destination_generation
            || observation.block_ids != source_block_ids
            || observation.committed_tokens > source_record.capacity_tokens
        {
            return Err(CudaPagedKvError::Internal(format!(
                "forgeCORE fork sequence {source_sequence} -> {destination_sequence} returned an unexpected table (generation={}, expected={destination_generation}, committed={}, capacity={}, blocks={:?})",
                observation.generation,
                observation.committed_tokens,
                source_record.capacity_tokens,
                observation.block_ids,
            )));
        }
        let tick = self.next_tick();
        let committed_tokens = observation.committed_tokens;
        if let Some(source) = self.sequences.get_mut(&source_sequence) {
            source.committed_tokens = committed_tokens;
            source.last_used_tick = tick;
        }
        for binding in &source_record.blocks {
            let block = self
                .blocks
                .get_mut(&binding.block_id)
                .expect("prevalidated fork source block must exist");
            block.owners.insert(destination_sequence);
            Self::sync_block_primary_owner(block);
            block.last_used_tick = tick;
        }
        self.sequences.insert(
            destination_sequence,
            DeviceSequence {
                generation: observation.generation,
                blocks: source_record.blocks.clone(),
                committed_tokens,
                capacity_tokens: observation
                    .capacity_tokens
                    .max(source_record.capacity_tokens),
                created_tick: tick,
                last_used_tick: tick,
            },
        );
        self.counters.sequences_created_total =
            self.counters.sequences_created_total.saturating_add(1);
        self.counters.sequences_forked_total =
            self.counters.sequences_forked_total.saturating_add(1);
        self.sequence_snapshot(destination_sequence).ok_or_else(|| {
            CudaPagedKvError::Internal("forked sequence disappeared after binding".to_string())
        })
    }

    /// Transactional COW-aware write preparation for one sequence. For each
    /// touched position whose block is shared by multiple sequences (or
    /// natively immutable), RAMforge reserves a fresh/reused block, validates
    /// every manager precondition, asks forgeCORE R14 `cow_prepare_write` to
    /// copy K/V D2D and atomically republish the native sequence table, then
    /// mirrors the new block mapping, generations and ownership. On any
    /// failure provisional blocks are rolled back and the original
    /// sequence/native mapping remain unchanged.
    pub fn prepare_cow_write(
        &mut self,
        session: &mut ForgeCoreSession,
        sequence: u32,
        positions: &[u32],
    ) -> Result<CudaPagedKvCowReport, CudaPagedKvError> {
        if positions.is_empty() {
            return Err(CudaPagedKvError::InvalidConfiguration(
                "COW write preparation requires at least one position".to_string(),
            ));
        }
        let record = self.sequences.get(&sequence).cloned().ok_or_else(|| {
            CudaPagedKvError::InvalidSequence(format!("sequence {sequence} is not bound"))
        })?;
        self.validate_sequence_owned(&record, sequence)?;
        let positions_i32 = positions
            .iter()
            .map(|position| {
                i32::try_from(*position).map_err(|_| {
                    CudaPagedKvError::InvalidConfiguration(format!(
                        "COW position {position} exceeds i32"
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut needed: BTreeMap<u64, SequenceBlockBinding> = BTreeMap::new();
        for &position in positions {
            if position >= record.capacity_tokens {
                return Err(CudaPagedKvError::InvalidSequence(format!(
                    "COW position {position} is outside sequence {sequence} capacity {}",
                    record.capacity_tokens
                )));
            }
            let logical_index = position / self.layout.block_tokens;
            let binding = record.blocks.get(logical_index as usize).ok_or_else(|| {
                CudaPagedKvError::InvalidSequence(format!(
                    "COW position {position} maps to missing logical block {logical_index}"
                ))
            })?;
            let block = self.blocks.get(&binding.block_id).ok_or_else(|| {
                CudaPagedKvError::BlockNotFound(format!(
                    "sequence {sequence} references missing block {}",
                    binding.block_id
                ))
            })?;
            let natively_immutable = match session.gpu_paged_kv_resource_observation(
                binding.resource_id,
                binding.resource_generation,
            ) {
                Ok(observation) => observation.observation.immutable,
                Err(error) => {
                    return Err(map_forge_gpu_error(
                        "observe COW source block",
                        error,
                    ));
                }
            };
            if block.owners.len() > 1 || natively_immutable {
                needed.insert(binding.block_id, binding.clone());
            }
        }
        if needed.is_empty() {
            let snapshot = self.sequence_snapshot(sequence).ok_or_else(|| {
                CudaPagedKvError::Internal("sequence disappeared during COW no-op".to_string())
            })?;
            return Ok(CudaPagedKvCowReport {
                schema_version: CUDA_PAGED_KV_SCHEMA_VERSION,
                contract_version: CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION,
                changed: false,
                sequence: snapshot,
                copied_blocks: Vec::new(),
                bytes_copied: 0,
                host_staging_bytes: 0,
                operation_safety: completed_operation_safety(session),
            });
        }
        let mut destinations = Vec::with_capacity(needed.len());
        let mut allocated = Vec::with_capacity(needed.len());
        let mut replacement = BTreeMap::new();
        for source_block_id in needed.keys() {
            let destination_block_id = match self.allocate_block(session) {
                Ok(block_id) => block_id,
                Err(error) => {
                    let rollback = self.rollback_reserved_blocks(session, &allocated);
                    if rollback.is_empty() {
                        return Err(error);
                    }
                    return Err(CudaPagedKvError::Internal(format!(
                        "{error}; COW provisional rollback errors: {}",
                        rollback.join("; ")
                    )));
                }
            };
            allocated.push(destination_block_id);
            let Some(destination) = self.blocks.get(&destination_block_id) else {
                let error = CudaPagedKvError::Internal(format!(
                    "allocated COW destination block {destination_block_id} disappeared"
                ));
                let rollback = self.rollback_reserved_blocks(session, &allocated);
                if rollback.is_empty() {
                    return Err(error);
                }
                return Err(CudaPagedKvError::Internal(format!(
                    "{error}; COW provisional rollback errors: {}",
                    rollback.join("; ")
                )));
            };
            if destination.state != CudaPagedKvBlockState::Reserved
                || !destination.owners.is_empty()
            {
                let error = CudaPagedKvError::Internal(format!(
                    "COW destination block {destination_block_id} is not reserved and unowned (state={}, owners={:?})",
                    destination.state.label(),
                    destination.owners
                ));
                let rollback = self.rollback_reserved_blocks(session, &allocated);
                if rollback.is_empty() {
                    return Err(error);
                }
                return Err(CudaPagedKvError::Internal(format!(
                    "{error}; COW provisional rollback errors: {}",
                    rollback.join("; ")
                )));
            }
            if destination.assignment_generation == u64::MAX {
                let error = CudaPagedKvError::Internal(format!(
                    "COW destination block {destination_block_id} assignment generation overflow"
                ));
                let rollback = self.rollback_reserved_blocks(session, &allocated);
                if rollback.is_empty() {
                    return Err(error);
                }
                return Err(CudaPagedKvError::Internal(format!(
                    "{error}; COW provisional rollback errors: {}",
                    rollback.join("; ")
                )));
            }
            destinations.push(GpuPagedKvCowDestination::new(
                *source_block_id,
                destination.resource_id,
                destination.resource_generation,
            ));
            replacement.insert(*source_block_id, destination_block_id);
        }
        // Provider COW validates native/mirror coherence and reconciles
        // decode-owned committed-token lag internally; no generic Memory
        // mutation or source-generation rebind is required or permitted here.
        let mut expected_block_ids = record.block_ids();
        for block_id in &mut expected_block_ids {
            if let Some(replacement_id) = replacement.get(block_id) {
                *block_id = *replacement_id;
            }
        }
        // Precompute the complete post-COW sequence table before the native
        // transaction so no fallible manager work remains after native commit.
        let mut planned_blocks = Vec::with_capacity(record.blocks.len());
        for binding in &record.blocks {
            if let Some(destination_block_id) = replacement.get(&binding.block_id) {
                let Some(destination) = self.blocks.get(destination_block_id) else {
                    let error = CudaPagedKvError::Internal(format!(
                        "COW destination block {destination_block_id} disappeared before commit planning"
                    ));
                    let rollback = self.rollback_reserved_blocks(session, &allocated);
                    if rollback.is_empty() {
                        return Err(error);
                    }
                    return Err(CudaPagedKvError::Internal(format!(
                        "{error}; COW provisional rollback errors: {}",
                        rollback.join("; ")
                    )));
                };
                let Some(assignment_generation) =
                    destination.assignment_generation.checked_add(1)
                else {
                    let error = CudaPagedKvError::Internal(format!(
                        "block {destination_block_id} assignment generation overflow"
                    ));
                    let rollback = self.rollback_reserved_blocks(session, &allocated);
                    if rollback.is_empty() {
                        return Err(error);
                    }
                    return Err(CudaPagedKvError::Internal(format!(
                        "{error}; COW provisional rollback errors: {}",
                        rollback.join("; ")
                    )));
                };
                planned_blocks.push(SequenceBlockBinding {
                    logical_index: binding.logical_index,
                    logical_start_position: binding.logical_start_position,
                    block_id: *destination_block_id,
                    block_generation: destination.block_generation,
                    resource_id: destination.resource_id,
                    resource_generation: destination.resource_generation,
                    assignment_generation,
                });
            } else {
                planned_blocks.push(binding.clone());
            }
        }
        let mut stream = match self.runtime.create_stream(self.device, GpuStreamKind::Transfer) {
            Ok(stream) => stream,
            Err(error) => {
                let _ = self.rollback_reserved_blocks(session, &allocated);
                return Err(error.into());
            }
        };
        let native_result = session.gpu_paged_kv_cow_prepare_write(
            sequence,
            &positions_i32,
            &destinations,
            record.generation,
            &stream,
        );
        let _ = stream.release();
        let native_report = match native_result {
            Ok(report) => report,
            Err(error) => {
                let mapped = map_forge_gpu_error("prepare COW write", error);
                let provider_safety = session.provider_safety_observation();
                if provider_safety.requires_recovery() {
                    return Err(CudaPagedKvError::FailedRetained(format!(
                        "{mapped}; provider safety requires process restart after COW failure: {}; retained {} allocated reserved destination block(s) {:?} and skipped manager rollback",
                        provider_safety.summary(),
                        allocated.len(),
                        allocated
                    )));
                }
                let rollback = self.rollback_reserved_blocks(session, &allocated);
                if !rollback.is_empty() {
                    return Err(CudaPagedKvError::Internal(format!(
                        "{mapped}; COW provisional rollback errors: {}",
                        rollback.join("; ")
                    )));
                }
                let preflight_like = matches!(
                    &mapped,
                    CudaPagedKvError::InvalidConfiguration(_)
                        | CudaPagedKvError::Unsupported(_)
                        | CudaPagedKvError::InvalidSequence(_)
                        | CudaPagedKvError::StaleGeneration(_)
                        | CudaPagedKvError::BlockNotFound(_)
                        | CudaPagedKvError::BlockInUse(_)
                        | CudaPagedKvError::Busy(_)
                        | CudaPagedKvError::OutOfMemory(_)
                        | CudaPagedKvError::Budget(_)
                );
                if preflight_like {
                    return Err(mapped);
                }
                return Err(CudaPagedKvError::FailedRolledBack(format!(
                    "{mapped}; provider context is healthy after COW transaction failure (destination bytes restored or preflight-rejected; resources released) per CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION=1"
                )));
            }
        };
        if !native_report.changed
            || native_report.sequence.block_ids != expected_block_ids
            || native_report.host_staging_bytes != 0
        {
            // Native may have changed the table only if validation
            // unexpectedly disagreed. Restore the original mapping only when
            // native actually committed a different table; otherwise the
            // synchronized original table is already intact. Keep the manager
            // generation aligned with any successful restore and surface
            // restore/rollback failures explicitly.
            let native_table_unchanged = !native_report.changed
                && native_report.sequence.generation == record.generation
                && native_report.sequence.block_ids == record.block_ids()
                && native_report.sequence.committed_tokens == record.committed_tokens;
            let (restore_status, restore_verified) = if native_table_unchanged {
                ("not-needed (native table unchanged)".to_string(), true)
            } else {
                match native_report.sequence.generation.checked_add(1) {
                    Some(restore_generation) => match session.gpu_paged_kv_bind_sequence(
                        sequence,
                        restore_generation,
                        native_report.sequence.generation,
                        &record.block_ids(),
                        record.committed_tokens,
                    ) {
                        Ok(_) => {
                            if let Some(updated) = self.sequences.get_mut(&sequence) {
                                updated.generation = restore_generation;
                            }
                            (format!("restored_generation={restore_generation}"), true)
                        }
                        Err(error) => (format!("restore_failed={error}"), false),
                    },
                    None => ("restore_failed=sequence generation overflow".to_string(), false),
                }
            };
            if !restore_verified {
                // Native may still reference the allocated destination blocks
                // from its partially committed table. Physically releasing
                // them here would leave dangling native references and budget
                // ownership divergence; retain them tracked fail-closed.
                let detail = format!(
                    "forgeCORE COW result did not match manager preconditions (changed={}, expected_blocks={:?}, native_blocks={:?}, host_staging_bytes={}); restore={restore_status}; rollback skipped: retained {} allocated destination block(s) {:?} for unverified native table",
                    native_report.changed,
                    expected_block_ids,
                    native_report.sequence.block_ids,
                    native_report.host_staging_bytes,
                    allocated.len(),
                    allocated
                );
                let provider_safety = session.provider_safety_observation();
                if provider_safety.requires_recovery() {
                    return Err(CudaPagedKvError::FailedRetained(format!(
                        "{detail}; provider safety requires process restart: {}",
                        provider_safety.summary()
                    )));
                }
                return Err(CudaPagedKvError::Internal(detail));
            }
            let rollback = self.rollback_reserved_blocks(session, &allocated);
            return Err(CudaPagedKvError::Internal(format!(
                "forgeCORE COW result did not match manager preconditions (changed={}, expected_blocks={:?}, native_blocks={:?}, host_staging_bytes={}); restore={restore_status}; rollback errors: {}",
                native_report.changed,
                expected_block_ids,
                native_report.sequence.block_ids,
                native_report.host_staging_bytes,
                rollback.join("; ")
            )));
        }
        // Native COW succeeded and all manager preconditions were validated
        // before the call; mirror the mapping without any fallible step.
        let tick = self.next_tick();
        for binding in &record.blocks {
            if let Some(destination_block_id) = replacement.get(&binding.block_id) {
                let source_block = self
                    .blocks
                    .get_mut(&binding.block_id)
                    .expect("prevalidated COW source block must exist");
                source_block.owners.remove(&sequence);
                Self::sync_block_primary_owner(source_block);
                source_block.last_owner_sequence = Some(sequence);
                source_block.last_used_tick = tick;
                if source_block.owners.is_empty() {
                    source_block.state = CudaPagedKvBlockState::Free;
                    source_block.deferred_release = false;
                    source_block.release_completion = None;
                    source_block.reuse_rejection_reason = None;
                }
                let destination_block = self
                    .blocks
                    .get_mut(destination_block_id)
                    .expect("prevalidated COW destination block must exist");
                let previous_ever_mapped = destination_block.ever_mapped;
                let assignment_generation = destination_block
                    .assignment_generation
                    .checked_add(1)
                    .expect("prevalidated COW assignment generation must not overflow");
                destination_block.assignment_generation = assignment_generation;
                destination_block.owners.insert(sequence);
                Self::sync_block_primary_owner(destination_block);
                destination_block.last_owner_sequence = Some(sequence);
                destination_block.state = CudaPagedKvBlockState::Mapped;
                destination_block.last_used_tick = tick;
                destination_block.ever_mapped = true;
                destination_block.deferred_release = false;
                destination_block.release_completion = None;
                destination_block.reuse_rejection_reason = None;
                if previous_ever_mapped {
                    self.counters.blocks_reused_total =
                        self.counters.blocks_reused_total.saturating_add(1);
                }
                self.counters.blocks_bound_total =
                    self.counters.blocks_bound_total.saturating_add(1);
            }
        }
        let updated_record = self
            .sequences
            .get_mut(&sequence)
            .expect("prevalidated COW sequence must exist");
        updated_record.generation = native_report.sequence.generation;
        updated_record.blocks = planned_blocks;
        updated_record.committed_tokens = native_report.sequence.committed_tokens;
        updated_record.capacity_tokens = updated_record
            .capacity_tokens
            .max(native_report.sequence.capacity_tokens);
        updated_record.last_used_tick = tick;
        self.counters.cow_preparations_total =
            self.counters.cow_preparations_total.saturating_add(1);
        self.counters.cow_blocks_copied_total = self
            .counters
            .cow_blocks_copied_total
            .saturating_add(native_report.copied_blocks.len() as u64);
        self.counters.cow_bytes_copied_total = self
            .counters
            .cow_bytes_copied_total
            .saturating_add(native_report.bytes_copied);
        self.counters.blocks_copied_total = self
            .counters
            .blocks_copied_total
            .saturating_add(native_report.copied_blocks.len() as u64);
        self.counters.copy_bytes_total = self
            .counters
            .copy_bytes_total
            .saturating_add(native_report.bytes_copied);
        let snapshot = self
            .sequence_snapshot(sequence)
            .expect("prevalidated COW sequence snapshot must exist");
        Ok(CudaPagedKvCowReport {
            schema_version: CUDA_PAGED_KV_SCHEMA_VERSION,
            contract_version: native_report.contract_version,
            changed: true,
            sequence: snapshot,
            copied_blocks: native_report
                .copied_blocks
                .into_iter()
                .map(CudaPagedKvCopyObservationSnapshot::from)
                .collect(),
            bytes_copied: native_report.bytes_copied,
            host_staging_bytes: native_report.host_staging_bytes,
            operation_safety: completed_operation_safety(session),
        })
    }

    /// Native shared-block ownership observation from forgeCORE R14.
    pub fn native_shared_blocks(
        &self,
        session: &ForgeCoreSession,
    ) -> Result<Vec<GpuPagedKvBlockObservation>, CudaPagedKvError> {
        session
            .gpu_paged_kv_shared_blocks()
            .map_err(|error| map_forge_gpu_error("query shared paged-KV blocks", error))
    }

    /// forgeCORE R14 provides save native D2D paged-KV block copy and
    /// transactional COW preparation. RAMforge still owns allocation policy,
    /// budget reservations and sequence metadata; no host staging fallback is
    /// used.
    pub fn cow_capability(&self) -> CudaPagedKvCowCapability {
        CudaPagedKvCowCapability {
            supported: true,
            required_native_contract:
                "forgeCORE R14 CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION=1 + CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION=1 + PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION=1 + CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION=1 (atomic provider populated fork, native/mirror coherence, transactional copy/COW destination bytes with FailedRolledBack/FailedRetained safety, native D2D copy_block, shared-block observations)"
                    .to_string(),
            reason:
                "provider native D2D copy/fork/COW is integrated through the safe adapter; populated fork is one provider transaction with no placeholder/Memory::copy_seq workaround; COW preparation is transactional and synchronous with targeted completion waits, does not use host staging, distinguishes FailedRolledBack from FailedRetained/ProcessRestart, and does not provide async commit scheduling"
                    .to_string(),
        }
    }

    /// Copy one registered source block's K and V allocations into a reserved,
    /// unowned destination block through forgeCORE's transactional native CUDA
    /// D2D path (`CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1`).
    /// Uses targeted completion waits (no global device synchronization) and
    /// zero host staging bytes. A pending operation that cannot complete within
    /// the bounded wait is retired through the manager's owner-thread
    /// `GpuOwnerRetirementQueue`; base owner GpuBuffers, device budget and the
    /// reserved destination remain retained until owner-thread drain proves a
    /// terminal disposition. A proven failure restoration (`FailedRolledBack`)
    /// releases the reserved destination safely; a fail-closed
    /// `FailedRetained`/`ProcessRestart` outcome retains the destination block
    /// record and surfaces process-restart recovery instead of freeing
    /// potentially referenced resources.
    pub fn copy_block(
        &mut self,
        session: &mut ForgeCoreSession,
        source_block_id: u64,
        destination_block_id: u64,
    ) -> Result<CudaPagedKvCopyReport, CudaPagedKvError> {
        let stream = self
            .runtime
            .create_stream(self.device, GpuStreamKind::Transfer)?;
        self.copy_block_on_stream(
            session,
            source_block_id,
            destination_block_id,
            stream,
            Duration::from_secs(30),
        )
    }

    fn copy_block_on_stream(
        &mut self,
        session: &mut ForgeCoreSession,
        source_block_id: u64,
        destination_block_id: u64,
        mut stream: GpuStream,
        wait_timeout: Duration,
    ) -> Result<CudaPagedKvCopyReport, CudaPagedKvError> {
        if self.pending_copy.is_some() {
            let _ = self.drain_owner_copy_retirement(session);
        }
        if let Some(pending) = self.pending_copy.as_ref() {
            let _ = stream.release();
            if pending.failed_retained {
                return Err(CudaPagedKvError::FailedRetained(format!(
                    "previous paged-KV copy retirement failed and was retained (source={}, destination={}); process restart required",
                    pending.source_block_id, pending.destination_block_id
                )));
            }
            return Err(CudaPagedKvError::Busy(format!(
                "previous paged-KV copy retirement is still pending owner-thread drain (source={}, destination={})",
                pending.source_block_id, pending.destination_block_id
            )));
        }
        if source_block_id == destination_block_id {
            let _ = stream.release();
            return Err(CudaPagedKvError::InvalidConfiguration(
                "paged-KV copy source and destination block ids must differ".to_string(),
            ));
        }
        let (source_resource_id, source_generation) = {
            let source = match self.blocks.get(&source_block_id) {
                Some(source) => source,
                None => {
                    let _ = stream.release();
                    return Err(CudaPagedKvError::BlockNotFound(format!(
                        "source block id {source_block_id} is not registered"
                    )));
                }
            };
            if source.state == CudaPagedKvBlockState::PendingRelease {
                let _ = stream.release();
                return Err(CudaPagedKvError::BlockInUse(format!(
                    "source block id {source_block_id} is pending release"
                )));
            }
            (source.resource_id, source.resource_generation)
        };
        let (destination_resource_id, destination_generation) = {
            let destination = match self.blocks.get(&destination_block_id) {
                Some(destination) => destination,
                None => {
                    let _ = stream.release();
                    return Err(CudaPagedKvError::BlockNotFound(format!(
                        "destination block id {destination_block_id} is not registered"
                    )));
                }
            };
            if destination.state != CudaPagedKvBlockState::Reserved
                || !destination.owners.is_empty()
            {
                let _ = stream.release();
                return Err(CudaPagedKvError::BlockInUse(format!(
                    "destination block id {destination_block_id} must be reserved and unowned (state={}, owners={:?})",
                    destination.state.label(),
                    destination.owners
                )));
            }
            (
                destination.resource_id,
                destination.resource_generation,
            )
        };
        let mut operation = match session.gpu_paged_kv_copy_block(
            source_resource_id,
            source_generation,
            destination_resource_id,
            destination_generation,
            &stream,
        ) {
            Ok(operation) => operation,
            Err(error) => {
                let _ = stream.release();
                let mapped = map_forge_gpu_error("copy paged-KV block", error);
                let provider_safety = session.provider_safety_observation();
                if provider_safety.requires_recovery() {
                    return Err(CudaPagedKvError::FailedRetained(format!(
                        "{mapped}; provider safety requires process restart: {}; retained reserved destination block {destination_block_id} and skipped manager rollback",
                        provider_safety.summary()
                    )));
                }
                if let Err(rollback_error) = self.release_block_internal(
                    session,
                    destination_block_id,
                    ReleaseReason::Rollback,
                ) {
                    return Err(CudaPagedKvError::Internal(format!(
                        "{mapped}; rollback of destination block {destination_block_id} failed: {rollback_error}"
                    )));
                }
                return Err(mapped);
            }
        };
        let wait_result = operation.wait_timeout(wait_timeout);
        let wait_was_pending = matches!(wait_result, Err(GpuError::NotReady(_)));
        let mut operation_result: Result<CudaPagedKvCopyReport, CudaPagedKvError> = (|| {
            let state = wait_result.map_err(|error| match error {
                GpuError::NotReady(message) => CudaPagedKvError::CopyFailed(format!(
                    "forgeCORE paged-KV D2D copy timed out: {message}"
                )),
                other => CudaPagedKvError::from(other),
            })?;
            if state != GpuPagedKvCopyState::Completed {
                return Err(CudaPagedKvError::CopyFailed(format!(
                    "forgeCORE paged-KV D2D copy ended in state {state:?}"
                )));
            }
            let observation = operation.observation().clone();
            if !observation.async_d2d
                || observation.k_direction != GpuTransferDirection::DeviceToDevice
                || observation.v_direction != GpuTransferDirection::DeviceToDevice
                || observation.host_staging_bytes != 0
            {
                return Err(CudaPagedKvError::CopyFailed(format!(
                    "forgeCORE copy observation is not async D2D with zero host staging: {observation:?}"
                )));
            }
            let (k_report, v_report) = operation
                .transfer_reports()
                .map_err(CudaPagedKvError::from)?;
            if !k_report.completed
                || !v_report.completed
                || k_report.direction != GpuTransferDirection::DeviceToDevice
                || v_report.direction != GpuTransferDirection::DeviceToDevice
                || !k_report.asynchronous
                || !v_report.asynchronous
            {
                return Err(CudaPagedKvError::CopyFailed(
                    "forgeCORE copy transfer reports did not confirm completed async D2D transfers"
                        .to_string(),
                ));
            }
            Ok(CudaPagedKvCopyReport {
                schema_version: CUDA_PAGED_KV_SCHEMA_VERSION,
                contract_version: observation.contract_version,
                source_block_id,
                source_resource_id: observation.source_resource_id,
                source_resource_generation: observation.source_resource_generation,
                destination_block_id,
                destination_resource_id: observation.destination_resource_id,
                destination_resource_generation: observation.destination_resource_generation,
                k_bytes: observation.k_bytes,
                v_bytes: observation.v_bytes,
                total_bytes: observation.total_bytes,
                async_d2d: observation.async_d2d,
                k_direction: transfer_direction_label(observation.k_direction),
                v_direction: transfer_direction_label(observation.v_direction),
                host_staging_bytes: observation.host_staging_bytes,
                completed: true,
                operation_safety: CudaPagedKvOperationSafety::default(),
            })
        })();
        let pre_safety = operation.safety();
        let provider_safety_before = session.provider_safety_observation();
        let operation_safety =
            operation_safety_from_provider(&pre_safety, &provider_safety_before);
        let cancellation_outcome = operation
            .request_cancel()
            .ok()
            .map(|outcome| format!("{outcome:?}"));
        let baseline = self.retirement_queue.observation()?;
        let retirement_outcome = self.retirement_queue.retire_paged_kv_copy(operation);
        let provider_safety_after = session.provider_safety_observation();
        let restart_required = forge_core::process_safety_observation().restart_required;
        let outcome = match retirement_outcome {
            Ok(outcome) => outcome,
            Err(error) => {
                let _ = stream.release();
                return Err(CudaPagedKvError::Internal(format!(
                    "owner-thread paged-KV copy retirement failed: {error}"
                )));
            }
        };
        match outcome {
            GpuOwnerRetirementOutcome::PendingOwnerThreadDrain => {
                let pending = PendingPagedCopy {
                    source_block_id,
                    destination_block_id,
                    baseline_completed_and_released: baseline.completed_and_released,
                    baseline_failed_rolled_back_and_released: baseline
                        .failed_rolled_back_and_released,
                    baseline_failed_retained: baseline.failed_retained,
                    failed_retained: false,
                    operation_state: "pending".to_string(),
                    operation_safety: Some(operation_safety),
                    stream: Some(stream),
                };
                self.pending_copy = Some(pending);
                return Err(CudaPagedKvError::CopyPendingRetirement(format!(
                    "paged-KV copy blocks {source_block_id}->{destination_block_id} remains pending after wait timeout; cancellation_outcome={}; operation retained on owner-thread retirement queue with reserved destination block and base owner GpuBuffers alive",
                    cancellation_outcome.as_deref().unwrap_or("unavailable")
                )));
            }
            GpuOwnerRetirementOutcome::FailedRetained => {
                let _ = stream.release();
                let original = operation_result
                    .err()
                    .map(|error| error.to_string())
                    .unwrap_or_else(|| "completed paged-KV copy failed safety verification".to_string());
                self.pending_copy = Some(PendingPagedCopy {
                    source_block_id,
                    destination_block_id,
                    baseline_completed_and_released: baseline.completed_and_released,
                    baseline_failed_rolled_back_and_released: baseline
                        .failed_rolled_back_and_released,
                    baseline_failed_retained: baseline.failed_retained,
                    failed_retained: true,
                    operation_state: "failed_retained".to_string(),
                    operation_safety: Some(operation_safety.clone()),
                    stream: None,
                });
                return Err(CudaPagedKvError::FailedRetained(format!(
                    "{original}; provider operation safety state={} failed_rolled_back={} failed_retained={} process_restart_required={}; provider_context={}; retained reserved destination block {destination_block_id}, base owner GpuBuffers and device budget",
                    operation_safety.provider_state,
                    operation_safety.failed_rolled_back,
                    operation_safety.failed_retained,
                    restart_required || provider_safety_after.process_restart_required,
                    provider_safety_after.summary()
                )));
            }
            GpuOwnerRetirementOutcome::FailedRolledBackAndReleased => {
                let _ = stream.release();
                if operation_safety.requires_recovery()
                    || provider_safety_after.requires_recovery()
                    || provider_safety_after.requires_process_restart()
                    || restart_required
                {
                    return Err(CudaPagedKvError::FailedRetained(format!(
                        "provider copy reported FailedRolledBackAndReleased but provider safety requires recovery/restart: {}; retained reserved destination block {destination_block_id}",
                        provider_safety_after.summary()
                    )));
                }
                let original = operation_result
                    .err()
                    .map(|error| error.to_string())
                    .unwrap_or_else(|| "paged-KV copy failed".to_string());
                if let Err(rollback_error) = self.release_block_internal(
                    session,
                    destination_block_id,
                    ReleaseReason::Rollback,
                ) {
                    return Err(CudaPagedKvError::Internal(format!(
                        "{original}; rollback of destination block {destination_block_id} failed: {rollback_error}"
                    )));
                }
                return Err(CudaPagedKvError::FailedRolledBack(format!(
                    "{original}; provider copy retired with FailedRolledBackAndReleased: exact destination bytes restored and provider leases/preimages released; destination block {destination_block_id} released"
                )));
            }
            GpuOwnerRetirementOutcome::CompletedAndReleased => {
                let _ = stream.release();
                if wait_was_pending && operation_result.is_err() {
                    let original = operation_result.expect_err("pending copy result is error");
                    if operation_safety.requires_recovery()
                        || provider_safety_after.requires_recovery()
                        || provider_safety_after.requires_process_restart()
                        || restart_required
                    {
                        return Err(CudaPagedKvError::FailedRetained(format!(
                            "{original}; completed copy during retirement but provider safety requires recovery/restart; retained destination block {destination_block_id}"
                        )));
                    }
                    if let Err(rollback_error) = self.release_block_internal(
                        session,
                        destination_block_id,
                        ReleaseReason::Rollback,
                    ) {
                        return Err(CudaPagedKvError::Internal(format!(
                            "{original}; rollback of destination block {destination_block_id} failed: {rollback_error}"
                        )));
                    }
                    return Err(original);
                }
            }
            _ => {
                let _ = stream.release();
                return Err(CudaPagedKvError::Internal(format!(
                    "unexpected paged-KV copy retirement outcome {outcome:?}; retaining reserved destination block {destination_block_id}"
                )));
            }
        }
        // Completed copy: apply the same validation/recovery/rollback policy as
        // the synchronous path.
        let operation_safety =
            operation_safety_from_provider(&pre_safety, &provider_safety_after);
        if !operation_safety.requires_recovery()
            && !provider_safety_after.requires_recovery()
            && !provider_safety_after.requires_process_restart()
            && !restart_required
        {
            if let Ok(report) = operation_result.as_mut() {
                report.operation_safety = operation_safety;
                let total_bytes = report.total_bytes;
                self.counters.blocks_copied_total =
                    self.counters.blocks_copied_total.saturating_add(1);
                self.counters.copy_bytes_total = self
                    .counters
                    .copy_bytes_total
                    .saturating_add(total_bytes);
                return operation_result;
            }
        }
        let original = match operation_result {
            Ok(mut report) => {
                report.operation_safety = operation_safety.clone();
                CudaPagedKvError::Internal(format!(
                    "paged-KV copy observation validation failed or provider safety requires recovery after completed transfer: {report:?}"
                ))
            }
            Err(error) => error,
        };
        if operation_safety.requires_recovery()
            || provider_safety_after.requires_recovery()
            || provider_safety_after.requires_process_restart()
            || restart_required
        {
            return Err(CudaPagedKvError::FailedRetained(format!(
                "{original}; provider operation safety state={} failed_rolled_back={} failed_retained={} process_restart_required={}; provider_context={}; retained reserved destination block {destination_block_id} and skipped manager rollback",
                operation_safety.provider_state,
                operation_safety.failed_rolled_back,
                operation_safety.failed_retained,
                restart_required || provider_safety_after.process_restart_required,
                provider_safety_after.summary()
            )));
        }
        if let Err(rollback_error) = self.release_block_internal(
            session,
            destination_block_id,
            ReleaseReason::Rollback,
        ) {
            return Err(CudaPagedKvError::Internal(format!(
                "{original}; rollback of destination block {destination_block_id} failed: {rollback_error}"
            )));
        }
        if operation_safety.failed_rolled_back {
            return Err(CudaPagedKvError::FailedRolledBack(format!(
                "{original}; provider operation safety state FailedRolledBack: exact destination bytes restored and provider leases/preimages released; destination block {destination_block_id} released"
            )));
        }
        Err(original)
    }

    /// Compatibility wrapper kept for existing M2 call sites; performs the
    /// real forgeCORE native D2D copy and returns its report through
    /// [`Self::copy_block`].
    pub fn copy_block_for_cow(
        &mut self,
        session: &mut ForgeCoreSession,
        source_block_id: u64,
        destination_block_id: u64,
    ) -> Result<(), CudaPagedKvError> {
        let _ = self.copy_block(session, source_block_id, destination_block_id)?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReleaseReason {
    Manual,
    Eviction,
    SequenceRelease,
    Cleanup,
    Rollback,
}

/// Runtime + manager attachment owned by the inference service on the decode
/// thread.
pub struct CudaPagedKvAttachment {
    pub runtime: R12GpuRuntime,
    pub manager: CudaPagedKvManager,
}

impl CudaPagedKvAttachment {
    /// Retryable manager-level shutdown gate (drains owner-thread copy
    /// retirement and refuses Busy/DeviceUnavailable without consuming the
    /// attachment when retired work is unresolved).
    pub fn try_shutdown(
        &mut self,
        session: &mut ForgeCoreSession,
    ) -> Result<CudaPagedKvCleanupReport, CudaPagedKvError> {
        self.manager.try_shutdown(session)
    }

    pub fn runtime_report(&self) -> Result<R12GpuRuntimeReport, CudaPagedKvError> {
        self.runtime.report().map_err(Into::into)
    }

    pub fn probe(&self) -> R12PagedKvProbeResult {
        self.runtime.probe_cuda_paged_kv()
    }

    pub fn snapshot(
        &self,
        session: Option<&ForgeCoreSession>,
    ) -> Result<CudaPagedKvSnapshot, CudaPagedKvError> {
        self.manager.snapshot(session)
    }
}

fn metadata_effectively_present(value: &MetadataValue) -> bool {
    match value {
        MetadataValue::UInt8(v) => *v != 0,
        MetadataValue::Int8(v) => *v != 0,
        MetadataValue::UInt16(v) => *v != 0,
        MetadataValue::Int16(v) => *v != 0,
        MetadataValue::UInt32(v) => *v != 0,
        MetadataValue::Int32(v) => *v != 0,
        MetadataValue::UInt64(v) => *v != 0,
        MetadataValue::Int64(v) => *v != 0,
        MetadataValue::Float32(v) => *v != 0.0 && v.is_finite(),
        MetadataValue::Float64(v) => *v != 0.0 && v.is_finite(),
        MetadataValue::Bool(v) => *v,
        MetadataValue::String(v) => !v.trim().is_empty(),
        MetadataValue::Array(array) => array.values.iter().any(metadata_effectively_present),
    }
}

fn architecture_metadata<'a>(
    gguf: &'a ramforge_core::GgufModel,
    architecture: Option<&str>,
    suffix: &str,
) -> Option<&'a MetadataValue> {
    if let Some(architecture) = architecture {
        return gguf.get_metadata(&format!("{architecture}.{suffix}"));
    }
    let needle = format!(".{suffix}");
    gguf.metadata
        .iter()
        .find_map(|(key, value)| key.ends_with(&needle).then_some(value))
}

fn architecture_metadata_u64(
    gguf: &ramforge_core::GgufModel,
    architecture: Option<&str>,
    suffix: &str,
) -> Option<u64> {
    architecture_metadata(gguf, architecture, suffix).and_then(MetadataValue::as_u64)
}

fn architecture_metadata_is_array(
    gguf: &ramforge_core::GgufModel,
    architecture: Option<&str>,
    suffix: &str,
) -> bool {
    matches!(
        architecture_metadata(gguf, architecture, suffix),
        Some(MetadataValue::Array(_))
    )
}

fn detect_model_features(
    gguf: &ramforge_core::GgufModel,
    architecture: Option<&str>,
) -> Vec<String> {
    let mut features = Vec::new();
    let mut push_unique = |feature: &str| {
        if !features.iter().any(|existing| existing == feature) {
            features.push(feature.to_string());
        }
    };
    let has_effective = |suffix: &str| {
        architecture_metadata(gguf, architecture, suffix)
            .is_some_and(metadata_effectively_present)
    };

    if ["attention.key_length_mla", "attention.value_length_mla", "attention.kv_lora_rank"]
        .iter()
        .any(|suffix| has_effective(suffix))
    {
        push_unique("mla");
    }
    if ["attention.sliding_window", "attention.sliding_window_pattern"]
        .iter()
        .any(|suffix| has_effective(suffix))
    {
        push_unique("sliding_window");
    }
    if ["ple.heads_per_ngram", "ple.layers"]
        .iter()
        .any(|suffix| has_effective(suffix))
    {
        push_unique("ple");
    }
    if has_effective("attention.logit_softcapping") {
        push_unique("logit_softcapping");
    }
    if ["attention.max_alibi_bias", "attention.alibi"]
        .iter()
        .any(|suffix| has_effective(suffix))
    {
        push_unique("alibi");
    }
    if ["attention.head_count", "attention.head_count_kv"]
        .iter()
        .any(|suffix| architecture_metadata_is_array(gguf, architecture, suffix))
    {
        push_unique("heterogeneous_layer_geometry");
    }

    let info = gguf.info();
    let derived_head_dim = info
        .embedding_length
        .zip(info.head_count)
        .filter(|(embedding, heads)| *heads > 0 && embedding % heads == 0)
        .map(|(embedding, heads)| embedding / heads);
    let key_length = architecture_metadata_u64(gguf, architecture, "attention.key_length");
    let value_length = architecture_metadata_u64(gguf, architecture, "attention.value_length");
    let explicit_nonstandard = match (key_length, value_length, derived_head_dim) {
        (Some(key), Some(value), Some(derived)) => key != derived || value != derived,
        (Some(key), None, Some(derived)) => key != derived,
        (None, Some(value), Some(derived)) => value != derived,
        (Some(_), Some(_), None) => true,
        _ => false,
    };
    if explicit_nonstandard {
        push_unique("nonstandard_kv_head_dimensions");
    }

    if info.head_count.is_none() {
        push_unique("missing_head_count_metadata");
    }
    if info.head_count_kv.is_none() {
        push_unique("missing_kv_head_metadata");
    }
    if info.block_count.is_none()
        || info.embedding_length.is_none()
        || info.context_length.is_none()
    {
        push_unique("missing_geometry_metadata");
    }
    features
}

#[derive(Debug)]
struct PreflightRejection {
    code: CudaPagedKvCompatibilityCode,
    detail: String,
    architecture: Option<String>,
    plan_architecture: Option<String>,
    features: Vec<String>,
}

fn append_features(mut detail: String, features: &[String]) -> String {
    if !features.is_empty() {
        detail.push_str("; detected model/attention features: ");
        detail.push_str(&features.join(", "));
    }
    detail
}

fn evaluate_model_preflight(
    gguf: &ramforge_core::GgufModel,
    plan_architecture: Option<&ModelArchitecture>,
    config: &CudaPagedKvConfig,
) -> Result<(String, Vec<String>), PreflightRejection> {
    let plan_arch_name = plan_architecture.and_then(|value| value.architecture.clone());
    let gguf_arch = gguf
        .get_metadata("general.architecture")
        .and_then(MetadataValue::as_string)
        .map(str::to_string);
    let features = detect_model_features(gguf, gguf_arch.as_deref());

    let reject = |code: CudaPagedKvCompatibilityCode,
                  detail: String,
                  features: Vec<String>|
     -> PreflightRejection {
        PreflightRejection {
            code,
            detail,
            architecture: gguf_arch.clone(),
            plan_architecture: plan_arch_name.clone(),
            features,
        }
    };

    if let Some((code, detail)) = config_validation_failure(config) {
        return Err(reject(code, detail, features));
    }
    let Some(architecture) = gguf_arch.clone() else {
        return Err(reject(
            CudaPagedKvCompatibilityCode::ModelMetadataUnavailable,
            "model architecture metadata (general.architecture) is unavailable; CUDA paged KV cannot prove a supported architecture without trusting stale plan metadata"
                .to_string(),
            features,
        ));
    };
    if let Some(plan_name) = plan_arch_name.as_deref() {
        if plan_name != architecture {
            return Err(reject(
                CudaPagedKvCompatibilityCode::ModelMetadataMismatch,
                format!(
                    "runtime plan architecture '{plan_name}' does not match model GGUF architecture '{architecture}'"
                ),
                features,
            ));
        }
    }
    if !CUDA_PAGED_KV_SUPPORTED_ARCHITECTURES.contains(&architecture.as_str()) {
        return Err(reject(
            CudaPagedKvCompatibilityCode::UnsupportedArchitecture,
            append_features(
                format!(
                    "architecture '{architecture}' is unsupported for CUDA paged KV; supported standard-attention architectures are llama, qwen2 and qwen2moe (MLA/SWA/PLE/multi-position/soft-capped layouts are rejected)"
                ),
                &features,
            ),
            features,
        ));
    }

    if let Some(plan) = plan_architecture {
        let gguf_architecture = inspect_architecture(gguf);
        let mut mismatches = Vec::new();
        fn compare_field(
            label: &str,
            plan_value: Option<u64>,
            model_value: Option<u64>,
            mismatches: &mut Vec<String>,
        ) {
            if let (Some(plan_value), Some(model_value)) = (plan_value, model_value) {
                if plan_value != model_value {
                    mismatches.push(format!(
                        "{label}: plan={plan_value} model={model_value}"
                    ));
                }
            }
        }
        compare_field(
            "layer_count",
            plan.layer_count,
            gguf_architecture.layer_count,
            &mut mismatches,
        );
        compare_field(
            "head_count",
            plan.head_count,
            gguf_architecture.head_count,
            &mut mismatches,
        );
        compare_field(
            "head_count_kv",
            plan.head_count_kv,
            gguf_architecture.head_count_kv,
            &mut mismatches,
        );
        compare_field(
            "embedding_length",
            plan.embedding_length,
            gguf_architecture.embedding_length,
            &mut mismatches,
        );
        compare_field(
            "context_max",
            plan.context_max,
            gguf_architecture.context_max,
            &mut mismatches,
        );
        if !mismatches.is_empty() {
            return Err(reject(
                CudaPagedKvCompatibilityCode::ModelMetadataMismatch,
                format!(
                    "runtime plan model geometry does not match GGUF metadata: {}",
                    mismatches.join("; ")
                ),
                features,
            ));
        }
    }

    let unsupported_layout = features.iter().any(|feature| {
        matches!(
            feature.as_str(),
            "mla"
                | "sliding_window"
                | "ple"
                | "logit_softcapping"
                | "alibi"
                | "heterogeneous_layer_geometry"
                | "nonstandard_kv_head_dimensions"
        )
    });
    if unsupported_layout {
        return Err(reject(
            CudaPagedKvCompatibilityCode::UnsupportedAttentionLayout,
            append_features(
                format!(
                    "architecture '{architecture}' selects an attention layout unsupported by CUDA paged KV (standard homogeneous single-attention without MLA/SWA/PLE/soft-cap/ALiBi/nonstandard K/V head dimensions is required)"
                ),
                &features,
            ),
            features,
        ));
    }

    let info = gguf.info();
    let missing_geometry = info.block_count.is_none()
        || info.head_count.is_none()
        || info.head_count_kv.is_none()
        || info.embedding_length.is_none()
        || info.context_length.is_none();
    if missing_geometry
        || features.iter().any(|feature| feature.starts_with("missing_"))
    {
        return Err(reject(
            CudaPagedKvCompatibilityCode::MissingGeometryMetadata,
            append_features(
                format!(
                    "model metadata for architecture '{architecture}' has incomplete geometry/context facts (layers, query/KV heads, embedding length and context length are required)"
                ),
                &features,
            ),
            features,
        ));
    }
    let layers = info.block_count.unwrap_or(0);
    let heads = info.head_count.unwrap_or(0);
    let kv_heads = info.head_count_kv.unwrap_or(0);
    let embedding = info.embedding_length.unwrap_or(0);
    let context = info.context_length.unwrap_or(0);
    if layers == 0 || heads == 0 || kv_heads == 0 || embedding == 0 || context == 0 {
        return Err(reject(
            CudaPagedKvCompatibilityCode::InvalidHeadGeometry,
            format!(
                "model metadata for architecture '{architecture}' has zero geometry/context: layers={layers}, heads={heads}, kv_heads={kv_heads}, embedding={embedding}, context={context}"
            ),
            features,
        ));
    }
    if !heads.is_multiple_of(kv_heads) {
        return Err(reject(
            CudaPagedKvCompatibilityCode::InvalidHeadGeometry,
            format!(
                "architecture '{architecture}' GQA geometry requires head_count {heads} to be divisible by head_count_kv {kv_heads}"
            ),
            features,
        ));
    }
    if !embedding.is_multiple_of(heads) {
        return Err(reject(
            CudaPagedKvCompatibilityCode::InvalidHeadGeometry,
            format!(
                "architecture '{architecture}' embedding_length {embedding} is not divisible by head_count {heads}"
            ),
            features,
        ));
    }
    let head_dim = embedding / heads;
    if head_dim == 0 {
        return Err(reject(
            CudaPagedKvCompatibilityCode::InvalidHeadGeometry,
            format!("architecture '{architecture}' derived head_dim is zero"),
            features,
        ));
    }
    if head_dim > 256 {
        return Err(reject(
            CudaPagedKvCompatibilityCode::UnsupportedHeadDimension,
            format!(
                "architecture '{architecture}' head_dim {head_dim} exceeds the supported 1..=256 range"
            ),
            features,
        ));
    }
    let to_u32 = |label: &str, value: u64| {
        u32::try_from(value).map_err(|_| {
            reject(
                CudaPagedKvCompatibilityCode::InvalidLayout,
                format!("architecture '{architecture}' {label} {value} exceeds u32 range"),
                features.clone(),
            )
        })
    };
    let layout = GpuPagedKvLayout {
        n_layer: to_u32("layer_count", layers)?,
        n_head: to_u32("head_count", heads)?,
        n_head_kv: to_u32("head_count_kv", kv_heads)?,
        head_dim_k: to_u32("head_dim", head_dim)?,
        head_dim_v: to_u32("head_dim", head_dim)?,
        block_tokens: config.block_tokens,
        dtype_k: kv_cache_type_to_dtype(config.kv_type_k)
            .map_err(|error| reject(CudaPagedKvCompatibilityCode::UnsupportedKvDtype, error.to_string(), features.clone()))?,
        dtype_v: kv_cache_type_to_dtype(config.kv_type_v)
            .map_err(|error| reject(CudaPagedKvCompatibilityCode::UnsupportedKvDtype, error.to_string(), features.clone()))?,
    };
    if let Err(error) = layout.validate() {
        return Err(reject(
            CudaPagedKvCompatibilityCode::InvalidLayout,
            format!("architecture '{architecture}' paged-KV layout validation failed: {error}"),
            features,
        ));
    }
    if u32::try_from(context).is_err() {
        return Err(reject(
            CudaPagedKvCompatibilityCode::InvalidLayout,
            format!("architecture '{architecture}' context length {context} exceeds u32 range"),
            features,
        ));
    }
    Ok((architecture, features))
}

/// Structured model/config compatibility diagnosis from GGUF metadata and the
/// pinned forgeCORE R14 paged-KV contract. It does not load the model or open a
/// context; native open/probe remains authoritative for actual execution.
pub fn diagnose_model_compatibility(
    gguf: &ramforge_core::GgufModel,
    plan_architecture: Option<&ModelArchitecture>,
    config: &CudaPagedKvConfig,
) -> CudaPagedKvCompatibilityDiagnostic {
    let gguf_arch = gguf
        .get_metadata("general.architecture")
        .and_then(MetadataValue::as_string)
        .map(str::to_string);
    let plan_arch = plan_architecture.and_then(|value| value.architecture.clone());
    match evaluate_model_preflight(gguf, plan_architecture, config) {
        Ok((architecture, features)) => {
            let info = gguf.info();
            let layers = info.block_count.unwrap_or(0);
            let heads = info.head_count.unwrap_or(0);
            let kv_heads = info.head_count_kv.unwrap_or(0);
            let embedding = info.embedding_length.unwrap_or(0);
            let head_dim = embedding.checked_div(heads).unwrap_or(0);
            let detail = format!(
                "architecture '{architecture}' is compatible with CUDA paged-KV metadata checks: layers={layers}, heads={heads}/{kv_heads}, embedding={embedding}, head_dim={head_dim}, context_max={}, block_tokens={}, kv={}; native context open and runtime probe are still required before claiming execution",
                info.context_length.unwrap_or(0),
                config.block_tokens,
                config.kv_type_k.label()
            );
            CudaPagedKvCompatibilityDiagnostic::new(
                CudaPagedKvCompatibilityCode::Supported,
                Some(architecture),
                plan_arch,
                features,
                config,
                detail,
            )
        }
        Err(rejection) => {
            let architecture = rejection.architecture.clone().or(gguf_arch);
            CudaPagedKvCompatibilityDiagnostic::new(
                rejection.code,
                architecture,
                rejection.plan_architecture.or(plan_arch),
                rejection.features,
                config,
                rejection.detail,
            )
        }
    }
}

/// Preflight GGUF architecture constraints before model load/session open.
/// Native forgeCORE still validates the actual loaded model; this catches
/// clearly unsupported architectures, plan/model metadata mismatches, layout
/// features and impossible geometry early with typed errors.
pub fn validate_model_preflight(
    gguf: &ramforge_core::GgufModel,
    plan_architecture: Option<&ModelArchitecture>,
    config: &CudaPagedKvConfig,
) -> Result<(), CudaPagedKvError> {
    match evaluate_model_preflight(gguf, plan_architecture, config) {
        Ok(_) => Ok(()),
        Err(rejection) => Err(match rejection.code {
            CudaPagedKvCompatibilityCode::InvalidBlockConfiguration
            | CudaPagedKvCompatibilityCode::InvalidVramConfiguration
            | CudaPagedKvCompatibilityCode::ModelMetadataMismatch => {
                CudaPagedKvError::InvalidConfiguration(rejection.detail)
            }
            CudaPagedKvCompatibilityCode::MissingGeometryMetadata
            | CudaPagedKvCompatibilityCode::InvalidHeadGeometry
            | CudaPagedKvCompatibilityCode::InvalidLayout => {
                CudaPagedKvError::InvalidLayout(rejection.detail)
            }
            _ => CudaPagedKvError::Unsupported(rejection.detail),
        }),
    }
}

/// Verify that the loaded native model metadata matches the validated runtime
/// plan geometry before opening/using the paged-KV attachment. This rejects a
/// stale plan describing a different model shape than the one actually loaded.
pub fn validate_model_metadata_binding(
    metadata: &ForgeCoreModelMetadata,
    plan_architecture: Option<&ModelArchitecture>,
) -> Result<(), CudaPagedKvError> {
    let Some(plan) = plan_architecture else {
        return Ok(());
    };
    let mut mismatches = Vec::new();
    if let Some(expected) = plan.layer_count {
        let actual = u64::from(metadata.layer_count);
        if expected != actual {
            mismatches.push(format!("layer_count plan={expected} loaded={actual}"));
        }
    }
    if let Some(expected) = plan.head_count {
        let actual = u64::from(metadata.head_count);
        if expected != actual {
            mismatches.push(format!("head_count plan={expected} loaded={actual}"));
        }
    }
    if let Some(expected) = plan.head_count_kv {
        let actual = u64::from(metadata.kv_head_count);
        if expected != actual {
            mismatches.push(format!("head_count_kv plan={expected} loaded={actual}"));
        }
    }
    if let Some(expected) = plan.embedding_length {
        let actual = u64::from(metadata.embedding_length);
        if expected != actual {
            mismatches.push(format!(
                "embedding_length plan={expected} loaded={actual}"
            ));
        }
    }
    if let Some(expected) = plan.context_max {
        let actual = u64::from(metadata.context_length);
        if actual != 0 && expected != actual {
            mismatches.push(format!("context_max plan={expected} loaded={actual}"));
        }
    }
    if mismatches.is_empty() {
        Ok(())
    } else {
        Err(CudaPagedKvError::InvalidConfiguration(format!(
            "runtime plan/model metadata mismatch after native load: {}",
            mismatches.join("; ")
        )))
    }
}

/// Validate a model-derived layout before opening a CUDA paged-KV session.
/// Model metadata is observations from forgeCORE; the native open/configure
/// call still validates the actual model/context and rejects mismatches.
pub fn layout_for_model(
    metadata: &crate::forgecore::ForgeCoreModelMetadata,
    config: &CudaPagedKvConfig,
) -> Result<GpuPagedKvLayout, CudaPagedKvError> {
    config.validate()?;
    if metadata.layer_count == 0 || metadata.head_count == 0 || metadata.kv_head_count == 0 {
        return Err(CudaPagedKvError::InvalidLayout(format!(
            "model metadata has incomplete attention geometry (layers={}, heads={}, kv_heads={})",
            metadata.layer_count, metadata.head_count, metadata.kv_head_count
        )));
    }
    if metadata.embedding_length == 0
        || !metadata.embedding_length.is_multiple_of(metadata.head_count)
    {
        return Err(CudaPagedKvError::InvalidLayout(format!(
            "embedding_length {} is not divisible by head_count {}",
            metadata.embedding_length, metadata.head_count
        )));
    }
    if !metadata.head_count.is_multiple_of(metadata.kv_head_count) {
        return Err(CudaPagedKvError::InvalidLayout(format!(
            "GQA geometry requires head_count {} divisible by kv_head_count {}",
            metadata.head_count, metadata.kv_head_count
        )));
    }
    let head_dim = metadata.embedding_length / metadata.head_count;
    if head_dim == 0 || head_dim > 256 {
        return Err(CudaPagedKvError::Unsupported(format!(
            "head_dim {head_dim} is outside the supported 1..=256 range"
        )));
    }
    let dtype_k = kv_cache_type_to_dtype(config.kv_type_k)?;
    let dtype_v = kv_cache_type_to_dtype(config.kv_type_v)?;
    let layout = GpuPagedKvLayout {
        n_layer: metadata.layer_count,
        n_head: metadata.head_count,
        n_head_kv: metadata.kv_head_count,
        head_dim_k: head_dim,
        head_dim_v: head_dim,
        block_tokens: config.block_tokens,
        dtype_k,
        dtype_v,
    };
    let _ = layout.validate()?;
    Ok(layout)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn metadata(heads: u32, kv_heads: u32, embd: u32) -> crate::forgecore::ForgeCoreModelMetadata {
        crate::forgecore::ForgeCoreModelMetadata {
            n_params: 1,
            vocab_size: 1,
            size_bytes: 1,
            context_length: 128,
            embedding_length: embd,
            layer_count: 2,
            head_count: heads,
            kv_head_count: kv_heads,
            load_mode: forge_core::ModelLoadMode::Mmap,
            use_extra_bufts: false,
            effective_gpu_layers: 2,
            gpu_transformer_layers: 2,
            cpu_transformer_layers: 0,
            output_device_type: "gpu".to_string(),
            description: "test".to_string(),
        }
    }

    #[test]
    fn valid_qwen_layout_uses_validated_native_geometry() {
        let config = CudaPagedKvConfig::default();
        let layout = layout_for_model(&metadata(12, 2, 1536), &config).unwrap();
        assert_eq!(layout.n_layer, 2);
        assert_eq!(layout.n_head, 12);
        assert_eq!(layout.n_head_kv, 2);
        assert_eq!(layout.head_dim_k, 128);
        assert_eq!(layout.block_tokens, 3);
        let derived = layout.validate().unwrap();
        assert_eq!(derived.block_bytes_k, 2 * 3 * 2 * 128 * 2);
        assert_eq!(derived.block_bytes_v, derived.block_bytes_k);
    }

    #[test]
    fn rejects_unsupported_dtypes_and_geometry() {
        let config = CudaPagedKvConfig {
            kv_type_k: KvCacheType::Q8_0,
            kv_type_v: KvCacheType::Q8_0,
            ..Default::default()
        };
        assert!(matches!(
            layout_for_model(&metadata(12, 2, 1536), &config),
            Err(CudaPagedKvError::Unsupported(_))
        ));
        let config = CudaPagedKvConfig::default();
        assert!(matches!(
            layout_for_model(&metadata(12, 5, 1536), &config),
            Err(CudaPagedKvError::InvalidLayout(_))
        ));
        assert!(matches!(
            layout_for_model(&metadata(12, 2, 1537), &config),
            Err(CudaPagedKvError::InvalidLayout(_))
        ));
    }

    #[test]
    fn rejects_mismatched_kv_types_and_bad_config() {
        let config = CudaPagedKvConfig {
            kv_type_k: KvCacheType::F16,
            kv_type_v: KvCacheType::BF16,
            ..Default::default()
        };
        assert!(matches!(
            config.validate(),
            Err(CudaPagedKvError::Unsupported(_))
        ));
        let config = CudaPagedKvConfig {
            block_tokens: 0,
            ..Default::default()
        };
        assert!(matches!(
            config.validate(),
            Err(CudaPagedKvError::InvalidConfiguration(_))
        ));
        let config = CudaPagedKvConfig {
            vram_budget_bytes: Some(128),
            vram_headroom_bytes: 256,
            ..Default::default()
        };
        assert!(matches!(
            config.validate(),
            Err(CudaPagedKvError::InvalidConfiguration(_))
        ));
    }

    #[test]
    fn preflight_rejects_deepseek_mla_ple_and_accepts_qwen2() {
        let mut gguf = ramforge_core::GgufModel {
            path: std::path::PathBuf::from("/tmp/fake.gguf"),
            file_size: 1,
            version: 3,
            metadata: std::collections::BTreeMap::new(),
            tensors: Vec::new(),
            alignment: 32,
            data_start_offset: 0,
        };
        gguf.metadata.insert(
            "general.architecture".to_string(),
            ramforge_core::MetadataValue::String("qwen2".to_string()),
        );
        for (key, value) in [
            ("qwen2.block_count", 2u64),
            ("qwen2.attention.head_count", 8),
            ("qwen2.attention.head_count_kv", 2),
            ("qwen2.embedding_length", 64),
            ("qwen2.context_length", 128),
        ] {
            gguf.metadata.insert(
                key.to_string(),
                ramforge_core::MetadataValue::UInt64(value),
            );
        }
        let config = CudaPagedKvConfig::default();
        assert!(validate_model_preflight(&gguf, None, &config).is_ok());

        gguf.metadata.insert(
            "general.architecture".to_string(),
            ramforge_core::MetadataValue::String("deepseek2".to_string()),
        );
        assert!(matches!(
            validate_model_preflight(&gguf, None, &config),
            Err(CudaPagedKvError::Unsupported(_))
        ));

        gguf.metadata.insert(
            "general.architecture".to_string(),
            ramforge_core::MetadataValue::String("qwen2".to_string()),
        );
        gguf.metadata.insert(
            "qwen2.attention.key_length_mla".to_string(),
            ramforge_core::MetadataValue::UInt64(512),
        );
        assert!(matches!(
            validate_model_preflight(&gguf, None, &config),
            Err(CudaPagedKvError::Unsupported(_))
        ));
        gguf.metadata.remove("qwen2.attention.key_length_mla");
        gguf.metadata.insert(
            "qwen2.ple.layers".to_string(),
            ramforge_core::MetadataValue::UInt64(1),
        );
        assert!(matches!(
            validate_model_preflight(&gguf, None, &config),
            Err(CudaPagedKvError::Unsupported(_))
        ));
    }

    #[test]
    fn m2_policy_defaults_and_eviction_policy_parsing() {
        let config = CudaPagedKvConfig::default();
        assert_eq!(config.max_free_blocks, 0);
        assert_eq!(config.eviction_policy, CudaPagedKvEvictionPolicy::EvictFreeLru);
        assert_eq!(
            CudaPagedKvEvictionPolicy::parse("evict-free-lru"),
            Some(CudaPagedKvEvictionPolicy::EvictFreeLru)
        );
        assert_eq!(
            CudaPagedKvEvictionPolicy::parse("reject"),
            Some(CudaPagedKvEvictionPolicy::Reject)
        );
        assert_eq!(CudaPagedKvEvictionPolicy::parse("bogus"), None);
        assert_eq!(CudaPagedKvEvictionPolicy::Reject.label(), "reject");
        assert_eq!(
            CudaPagedKvEvictionPolicy::EvictFreeLru.label(),
            "evict-free-lru"
        );
    }

    #[test]
    fn block_byte_derivation_is_exact_for_geometry() {
        let config = CudaPagedKvConfig::default();
        let layout = layout_for_model(&metadata(12, 2, 1536), &config).unwrap();
        let derived = layout.validate().unwrap();
        assert_eq!(derived.block_bytes_k, 2 * 3 * 2 * 128 * 2);
        assert_eq!(derived.block_bytes_k + derived.block_bytes_v, 6_144);
    }

    fn diagnostic_gguf(
        architecture: Option<&str>,
        with_geometry: bool,
        extras: &[(&str, ramforge_core::MetadataValue)],
    ) -> ramforge_core::GgufModel {
        let mut metadata = std::collections::BTreeMap::new();
        if let Some(architecture) = architecture {
            metadata.insert(
                "general.architecture".to_string(),
                ramforge_core::MetadataValue::String(architecture.to_string()),
            );
            if with_geometry {
                for (suffix, value) in [
                    ("block_count", 2u64),
                    ("attention.head_count", 8),
                    ("attention.head_count_kv", 2),
                    ("embedding_length", 64),
                    ("context_length", 128),
                ] {
                    metadata.insert(
                        format!("{architecture}.{suffix}"),
                        ramforge_core::MetadataValue::UInt64(value),
                    );
                }
            }
        }
        for (key, value) in extras {
            metadata.insert((*key).to_string(), value.clone());
        }
        ramforge_core::GgufModel {
            path: std::path::PathBuf::from("/tmp/fake-diagnostic.gguf"),
            file_size: 1024,
            version: 3,
            metadata,
            tensors: Vec::new(),
            alignment: 32,
            data_start_offset: 0,
        }
    }

    fn loaded_metadata(
        layer_count: u32,
        head_count: u32,
        kv_head_count: u32,
        embedding_length: u32,
        context_length: u32,
    ) -> ForgeCoreModelMetadata {
        ForgeCoreModelMetadata {
            n_params: 0,
            vocab_size: 0,
            size_bytes: 0,
            context_length,
            embedding_length,
            layer_count,
            head_count,
            kv_head_count,
            load_mode: forge_core::ModelLoadMode::Mmap,
            use_extra_bufts: false,
            effective_gpu_layers: layer_count,
            gpu_transformer_layers: layer_count,
            cpu_transformer_layers: 0,
            output_device_type: "gpu".to_string(),
            description: "test".to_string(),
        }
    }

    #[test]
    fn compatibility_diagnostic_classifies_supported_models_and_config() {
        let config = CudaPagedKvConfig::default();
        for architecture in CUDA_PAGED_KV_SUPPORTED_ARCHITECTURES {
            let gguf = diagnostic_gguf(Some(architecture), true, &[]);
            let plan = inspect_architecture(&gguf);
            let diagnostic =
                diagnose_model_compatibility(&gguf, Some(&plan), &config);
            assert_eq!(
                diagnostic.code,
                CudaPagedKvCompatibilityCode::Supported,
                "{architecture}: {diagnostic:?}"
            );
            assert_eq!(diagnostic.architecture.as_deref(), Some(architecture));
            assert!(diagnostic.detected_features.is_empty());
            assert_eq!(diagnostic.kv_type_k, "f16");
            assert_eq!(diagnostic.block_tokens, 3);
            assert!(validate_model_preflight(&gguf, Some(&plan), &config).is_ok());
        }

        let invalid_dtype = CudaPagedKvConfig {
            kv_type_k: KvCacheType::Q8_0,
            kv_type_v: KvCacheType::Q8_0,
            ..Default::default()
        };
        let gguf = diagnostic_gguf(Some("qwen2"), true, &[]);
        let diagnostic = diagnose_model_compatibility(&gguf, None, &invalid_dtype);
        assert_eq!(
            diagnostic.code,
            CudaPagedKvCompatibilityCode::UnsupportedKvDtype
        );
        assert!(matches!(
            validate_model_preflight(&gguf, None, &invalid_dtype),
            Err(CudaPagedKvError::Unsupported(_))
        ));

        let invalid_block = CudaPagedKvConfig {
            block_tokens: 0,
            ..Default::default()
        };
        let diagnostic = diagnose_model_compatibility(&gguf, None, &invalid_block);
        assert_eq!(
            diagnostic.code,
            CudaPagedKvCompatibilityCode::InvalidBlockConfiguration
        );
        let invalid_vram = CudaPagedKvConfig {
            vram_budget_bytes: Some(1024),
            vram_headroom_bytes: 2048,
            ..Default::default()
        };
        let diagnostic = diagnose_model_compatibility(&gguf, None, &invalid_vram);
        assert_eq!(
            diagnostic.code,
            CudaPagedKvCompatibilityCode::InvalidVramConfiguration
        );
    }

    #[test]
    fn compatibility_diagnostic_detects_layout_features_and_bad_geometry() {
        let config = CudaPagedKvConfig::default();

        let deepseek = diagnostic_gguf(
            Some("deepseek2"),
            true,
            &[
                (
                    "deepseek2.attention.kv_lora_rank",
                    ramforge_core::MetadataValue::UInt64(512),
                ),
                (
                    "deepseek2.attention.key_length",
                    ramforge_core::MetadataValue::UInt64(192),
                ),
                (
                    "deepseek2.attention.value_length",
                    ramforge_core::MetadataValue::UInt64(128),
                ),
            ],
        );
        let diagnostic = diagnose_model_compatibility(&deepseek, None, &config);
        assert_eq!(
            diagnostic.code,
            CudaPagedKvCompatibilityCode::UnsupportedArchitecture
        );
        assert!(diagnostic.detected_features.iter().any(|f| f == "mla"));
        assert!(diagnostic
            .detected_features
            .iter()
            .any(|f| f == "nonstandard_kv_head_dimensions"));
        assert!(diagnostic.detail.contains("deepseek2"));
        assert!(matches!(
            validate_model_preflight(&deepseek, None, &config),
            Err(CudaPagedKvError::Unsupported(_))
        ));

        let lfm3 = diagnostic_gguf(
            Some("lfm3"),
            true,
            &[
                (
                    "lfm3.attention.sliding_window",
                    ramforge_core::MetadataValue::UInt64(256),
                ),
                (
                    "lfm3.attention.head_count_kv",
                    ramforge_core::MetadataValue::Array(ramforge_core::types::ArrayValue {
                        element_type: ramforge_core::types::GgufValueType::UInt32,
                        values: vec![
                            ramforge_core::MetadataValue::UInt32(0),
                            ramforge_core::MetadataValue::UInt32(4),
                        ],
                    }),
                ),
            ],
        );
        let diagnostic = diagnose_model_compatibility(&lfm3, None, &config);
        assert_eq!(
            diagnostic.code,
            CudaPagedKvCompatibilityCode::UnsupportedArchitecture
        );
        assert!(diagnostic
            .detected_features
            .iter()
            .any(|f| f == "sliding_window"));
        assert!(diagnostic
            .detected_features
            .iter()
            .any(|f| f == "heterogeneous_layer_geometry"));

        for (key, value, expected_feature) in [
            (
                "qwen2.attention.logit_softcapping",
                ramforge_core::MetadataValue::Float32(30.0),
                "logit_softcapping",
            ),
            (
                "qwen2.attention.max_alibi_bias",
                ramforge_core::MetadataValue::Float32(8.0),
                "alibi",
            ),
            (
                "qwen2.attention.key_length",
                ramforge_core::MetadataValue::UInt64(128),
                "nonstandard_kv_head_dimensions",
            ),
            (
                "qwen2.ple.heads_per_ngram",
                ramforge_core::MetadataValue::UInt64(2),
                "ple",
            ),
            (
                "qwen2.attention.sliding_window",
                ramforge_core::MetadataValue::UInt64(32),
                "sliding_window",
            ),
        ] {
            let gguf = diagnostic_gguf(Some("qwen2"), true, &[(key, value)]);
            let diagnostic = diagnose_model_compatibility(&gguf, None, &config);
            assert_eq!(
                diagnostic.code,
                CudaPagedKvCompatibilityCode::UnsupportedAttentionLayout,
                "{key}: {diagnostic:?}"
            );
            assert!(
                diagnostic
                    .detected_features
                    .iter()
                    .any(|feature| feature == expected_feature),
                "{key}: {:?}",
                diagnostic.detected_features
            );
            assert!(matches!(
                validate_model_preflight(&gguf, None, &config),
                Err(CudaPagedKvError::Unsupported(_))
            ));
        }

        // Zero-valued softcap/SWA metadata does not select an unsupported layout.
        let zero_softcap = diagnostic_gguf(
            Some("qwen2"),
            true,
            &[(
                "qwen2.attention.logit_softcapping",
                ramforge_core::MetadataValue::Float32(0.0),
            )],
        );
        assert_eq!(
            diagnose_model_compatibility(&zero_softcap, None, &config).code,
            CudaPagedKvCompatibilityCode::Supported
        );

        let missing = diagnostic_gguf(Some("llama"), false, &[]);
        let diagnostic = diagnose_model_compatibility(&missing, None, &config);
        assert_eq!(
            diagnostic.code,
            CudaPagedKvCompatibilityCode::MissingGeometryMetadata
        );
        assert!(diagnostic.detected_features.iter().any(|f| f.starts_with("missing_")));
        assert!(matches!(
            validate_model_preflight(&missing, None, &config),
            Err(CudaPagedKvError::InvalidLayout(_))
        ));

        let bad_heads = diagnostic_gguf(
            Some("qwen2"),
            true,
            &[(
                "qwen2.attention.head_count",
                ramforge_core::MetadataValue::UInt64(7),
            )],
        );
        assert_eq!(
            diagnose_model_compatibility(&bad_heads, None, &config).code,
            CudaPagedKvCompatibilityCode::InvalidHeadGeometry
        );
        let large_dim = diagnostic_gguf(
            Some("qwen2"),
            true,
            &[
                (
                    "qwen2.attention.head_count",
                    ramforge_core::MetadataValue::UInt64(2),
                ),
                (
                    "qwen2.attention.head_count_kv",
                    ramforge_core::MetadataValue::UInt64(2),
                ),
                (
                    "qwen2.embedding_length",
                    ramforge_core::MetadataValue::UInt64(2048),
                ),
            ],
        );
        let diagnostic = diagnose_model_compatibility(&large_dim, None, &config);
        assert_eq!(
            diagnostic.code,
            CudaPagedKvCompatibilityCode::UnsupportedHeadDimension
        );
        assert!(diagnostic.detail.contains("head_dim 1024"));
    }

    #[test]
    fn compatibility_diagnostic_rejects_plan_model_mismatch_and_stale_metadata() {
        let config = CudaPagedKvConfig::default();
        let gguf = diagnostic_gguf(Some("llama"), true, &[]);
        let mut wrong_name = inspect_architecture(&gguf);
        wrong_name.architecture = Some("qwen2".to_string());
        let diagnostic = diagnose_model_compatibility(&gguf, Some(&wrong_name), &config);
        assert_eq!(
            diagnostic.code,
            CudaPagedKvCompatibilityCode::ModelMetadataMismatch
        );
        assert!(diagnostic.detail.contains("runtime plan architecture"));
        assert!(matches!(
            validate_model_preflight(&gguf, Some(&wrong_name), &config),
            Err(CudaPagedKvError::InvalidConfiguration(_))
        ));

        let mut wrong_geometry = inspect_architecture(&gguf);
        wrong_geometry.layer_count = Some(4);
        let diagnostic = diagnose_model_compatibility(&gguf, Some(&wrong_geometry), &config);
        assert_eq!(
            diagnostic.code,
            CudaPagedKvCompatibilityCode::ModelMetadataMismatch
        );
        assert!(diagnostic.detail.contains("layer_count"));
        assert!(matches!(
            validate_model_preflight(&gguf, Some(&wrong_geometry), &config),
            Err(CudaPagedKvError::InvalidConfiguration(_))
        ));

        let missing = diagnostic_gguf(None, false, &[]);
        assert_eq!(
            diagnose_model_compatibility(&missing, Some(&inspect_architecture(&gguf)), &config)
                .code,
            CudaPagedKvCompatibilityCode::ModelMetadataUnavailable
        );

        let plan = inspect_architecture(&gguf);
        let loaded = loaded_metadata(2, 8, 2, 64, 128);
        assert!(validate_model_metadata_binding(&loaded, Some(&plan)).is_ok());
        let stale = loaded_metadata(3, 8, 2, 64, 128);
        let error = validate_model_metadata_binding(&stale, Some(&plan))
            .expect_err("stale layer count must be rejected");
        assert!(matches!(error, CudaPagedKvError::InvalidConfiguration(_)));
        assert!(error.to_string().contains("layer_count"));
        let stale_context = loaded_metadata(2, 8, 2, 64, 256);
        let error = validate_model_metadata_binding(&stale_context, Some(&plan))
            .expect_err("stale context length must be rejected");
        assert!(error.to_string().contains("context_max"));
    }

    #[test]
    fn m34_dtype_and_geometry_validation_uses_exact_checked_arithmetic() {
        let layout_block_bytes = |kv_type: KvCacheType| {
            let config = CudaPagedKvConfig {
                kv_type_k: kv_type,
                kv_type_v: kv_type,
                ..Default::default()
            };
            config.validate().expect("supported equal K/V dtype config");
            let layout = layout_for_model(&metadata(12, 2, 1536), &config).expect("layout");
            assert_eq!(layout.dtype_k, layout.dtype_v);
            let derived = layout.validate().expect("derived");
            assert_eq!(
                layout.dtype_k,
                kv_cache_type_to_dtype(kv_type).expect("supported dtype")
            );
            (derived.block_bytes_k, derived.block_bytes_v)
        };
        assert_eq!(layout_block_bytes(KvCacheType::F16), (3072, 3072));
        assert_eq!(layout_block_bytes(KvCacheType::BF16), (3072, 3072));
        assert_eq!(layout_block_bytes(KvCacheType::F32), (6144, 6144));

        // K/V must agree for model-level paged KV; quantized dtypes stay rejected.
        let mismatched = CudaPagedKvConfig {
            kv_type_k: KvCacheType::F16,
            kv_type_v: KvCacheType::BF16,
            ..Default::default()
        };
        assert!(matches!(
            mismatched.validate(),
            Err(CudaPagedKvError::Unsupported(_))
        ));
        for dtype in [
            KvCacheType::Q8_0,
            KvCacheType::Q5_1,
            KvCacheType::Q5_0,
            KvCacheType::Q4_1,
            KvCacheType::Q4_0,
        ] {
            assert!(kv_cache_type_to_dtype(dtype).is_err());
        }

        // Block geometry arithmetic handles exact boundaries, partial final
        // blocks and overflow without truncation or silent rounding.
        assert_eq!(paged_kv_block_count_for_tokens(0, 3), Some(0));
        assert_eq!(paged_kv_block_count_for_tokens(1, 3), Some(1));
        assert_eq!(paged_kv_block_count_for_tokens(3, 3), Some(1));
        assert_eq!(paged_kv_block_count_for_tokens(4, 3), Some(2));
        assert_eq!(paged_kv_block_count_for_tokens(7, 3), Some(3));
        assert_eq!(paged_kv_block_count_for_tokens(4, 1), Some(4));
        assert_eq!(paged_kv_block_count_for_tokens(64, 64), Some(1));
        assert_eq!(paged_kv_block_count_for_tokens(1, u32::MAX), Some(1));
        assert_eq!(paged_kv_block_count_for_tokens(2, u32::MAX), None);
        assert_eq!(paged_kv_block_count_for_tokens(u32::MAX, 3), None);
        assert_eq!(paged_kv_block_count_for_tokens(1, 0), None);
        assert_eq!(paged_kv_capacity_tokens_for_blocks(0, 3), Some(0));
        assert_eq!(paged_kv_capacity_tokens_for_blocks(2, 3), Some(6));
        assert_eq!(paged_kv_capacity_tokens_for_blocks(1_431_655_765, 3), Some(u32::MAX));
        assert_eq!(paged_kv_capacity_tokens_for_blocks(1_431_655_766, 3), None);
        assert_eq!(paged_kv_capacity_tokens_for_blocks(1, 0), None);

        // Oversized geometry that overflows native block byte derivation is
        // rejected by checked layout validation.
        let huge_block = CudaPagedKvConfig {
            block_tokens: u32::MAX,
            ..Default::default()
        };
        let mut huge_model = metadata(12, 2, 1536);
        huge_model.layer_count = u32::MAX;
        assert!(layout_for_model(&huge_model, &huge_block).is_err());

        // A context-aligned larger block increases demanded block bytes.
        let mut context = metadata(12, 2, 1536);
        context.context_length = 32;
        let block_16 = layout_for_model(
            &context,
            &CudaPagedKvConfig {
                block_tokens: 16,
                ..Default::default()
            },
        )
        .expect("16-token block")
        .validate()
        .expect("derived 16");
        let block_32 = layout_for_model(
            &context,
            &CudaPagedKvConfig {
                block_tokens: 32,
                ..Default::default()
            },
        )
        .expect("32-token block")
        .validate()
        .expect("derived 32");
        let bytes_16 = block_16.block_bytes_k + block_16.block_bytes_v;
        let bytes_32 = block_32.block_bytes_k + block_32.block_bytes_v;
        assert_eq!(bytes_32, bytes_16 * 2);
        assert_eq!(paged_kv_block_count_for_tokens(32, 16), Some(2));
        assert_eq!(paged_kv_block_count_for_tokens(32, 32), Some(1));
    }

    #[test]
    fn operation_safety_distinguishes_rolled_back_from_retained_process_restart() {
        let healthy = ProviderSafetyObservation {
            context_id: Some(1),
            context_health: Some("healthy".to_string()),
            context_recovery: Some("none".to_string()),
            context_can_decode: Some(true),
            context_can_destroy_cleanly: Some(true),
            model_health: Some("healthy".to_string()),
            model_can_open_context: Some(true),
            model_can_destroy_cleanly: Some(true),
            process_restart_required: false,
            ..ProviderSafetyObservation::default()
        };
        let rolled_back = operation_safety_from_provider_snapshot(
            "failed_rolled_back",
            Some("copy failed; destination restored".to_string()),
            &healthy,
        );
        assert!(rolled_back.failed_rolled_back);
        assert!(!rolled_back.failed_retained);
        assert!(!rolled_back.requires_recovery());
        assert_eq!(rolled_back.recovery, "none");

        let retained = operation_safety_from_provider_snapshot(
            "failed_retained",
            Some("completion unproven".to_string()),
            &healthy,
        );
        assert!(!retained.failed_rolled_back);
        assert!(retained.failed_retained);
        assert!(retained.requires_recovery());
        assert!(retained.process_restart_required);
        assert_eq!(retained.recovery, "process_restart");

        let quarantined = ProviderSafetyObservation {
            context_health: Some("quarantined".to_string()),
            context_recovery: Some("process_restart".to_string()),
            context_can_decode: Some(false),
            context_can_destroy_cleanly: Some(false),
            process_restart_required: true,
            ..ProviderSafetyObservation::default()
        };
        let rolled_back_with_quarantine = operation_safety_from_provider_snapshot(
            "failed_rolled_back",
            Some("copy failed".to_string()),
            &quarantined,
        );
        assert!(!rolled_back_with_quarantine.failed_rolled_back);
        assert!(rolled_back_with_quarantine.failed_retained);
        assert!(rolled_back_with_quarantine.requires_recovery());
        assert!(rolled_back_with_quarantine.process_restart_required);
    }
    #[test]
    #[ignore = "requires FORGE_TEST_MODEL and a CUDA native build with CUDA paged-KV"]
    fn gpu_paged_copy_owner_thread_retirement_retains_base_owners_until_retryable_drain() {
        let Some(path) = std::env::var_os("FORGE_TEST_MODEL").map(std::path::PathBuf::from) else {
            eprintln!("SKIP: FORGE_TEST_MODEL not set");
            return;
        };
        if !path.is_file() {
            eprintln!("SKIP: FORGE_TEST_MODEL missing");
            return;
        }
        forge_core::model::set_log_quiet(true);
        let runtime = crate::R12GpuRuntime::open(Some("cuda:0")).expect("R12 GPU runtime");
        let registry = crate::DeviceRegistry::discover();
        let cuda_ordinal = runtime.device().ordinal;
        let selected = registry
            .devices()
            .iter()
            .find(|device| {
                device.kind == crate::DeviceKind::Gpu
                    && device.selectable
                    && (device.id.as_str().contains(&format!("cuda:{cuda_ordinal}"))
                        || device.name == runtime.device().name)
            })
            .or_else(|| {
                registry
                    .devices()
                    .iter()
                    .find(|device| device.kind == crate::DeviceKind::Gpu && device.selectable)
            })
            .expect("selectable CUDA device")
            .clone();
        let device_id = selected.id.clone();
        let execution = crate::ExecutionConfig {
            device: crate::DeviceSelection::by_id(device_id),
            cpu_thread_count: 1,
            context_length: Some(64),
            check_tensors: false,
        };
        let options = crate::ForgeCoreModelOptions {
            use_extra_bufts: false,
            gpu_layers: 999,
            gpu_device_index: selected.registry_index,
            load_mode: forge_core::ModelLoadMode::MmapNoPrefetch,
            ..crate::ForgeCoreModelOptions::default()
        };
        let model = crate::ForgeCoreModel::load_for_execution_with_options(
            &path, execution, &registry, options,
        )
        .expect("load GPU model");
        let mut session = model
            .open_context(crate::ForgeCoreContextOptions {
                n_ctx: Some(64),
                n_threads: 1,
                n_threads_batch: Some(1),
                n_batch: Some(16),
                n_ubatch: Some(16),
                n_seq_max: Some(2),
                kv_unified: Some(false),
                kv_type_k: crate::context_config::KvCacheType::F16,
                kv_type_v: crate::context_config::KvCacheType::F16,
                flash_attn: crate::context_config::FlashAttentionMode::Disabled,
                offload_kqv: Some(true),
                op_offload: Some(true),
                paged_kv: true,
                ..crate::ForgeCoreContextOptions::default()
            })
            .expect("open paged context");
        // 128 MiB K + 128 MiB V per block: large enough that immediate
        // owner-thread retirement deterministically sees the native D2D copy
        // still pending after the zero-timeout wait.
        let one_token_config = CudaPagedKvConfig {
            block_tokens: 1,
            kv_type_k: crate::context_config::KvCacheType::F16,
            kv_type_v: crate::context_config::KvCacheType::F16,
            device_selector: Some("cuda:0".to_string()),
            ..CudaPagedKvConfig::default()
        };
        let one_token_layout =
            layout_for_model(model.metadata(), &one_token_config).expect("layout");
        let per_token_bytes = one_token_layout
            .validate()
            .expect("valid one-token layout")
            .block_bytes_k;
        let target_block_bytes = 128u64 * 1024 * 1024;
        assert!(per_token_bytes > 0 && target_block_bytes.is_multiple_of(per_token_bytes));
        let block_tokens = u32::try_from(target_block_bytes / per_token_bytes)
            .expect("block token count fits u32");
        let config = CudaPagedKvConfig {
            block_tokens,
            ..one_token_config
        };
        let layout = layout_for_model(model.metadata(), &config).expect("large layout");
        let derived = layout.validate().expect("valid large layout");
        assert_eq!(derived.block_bytes_k, target_block_bytes);
        assert_eq!(derived.block_bytes_v, target_block_bytes);
        session
            .gpu_paged_kv_open(runtime.runtime(), runtime.device_id(), layout)
            .expect("open model paged KV");
        let observed = runtime.device_memory().expect("device memory");
        let budget = Arc::new(
            crate::DeviceMemoryBudget::new(
                format!(
                    "cuda:{} {}",
                    runtime.device().ordinal,
                    runtime.device().name
                ),
                observed.free_bytes.min(1024 * 1024 * 1024),
                0,
            )
            .expect("device budget"),
        );
        let mut manager = CudaPagedKvManager::new(
            runtime.runtime_arc(),
            runtime.device_id(),
            runtime.device_snapshot(),
            layout,
            budget,
        )
        .expect("manager");
        let blocks = manager.allocate_blocks(&mut session, 2).expect("blocks");
        let (source_block, destination_block) = (blocks[0], blocks[1]);
        let stream = runtime
            .runtime()
            .create_stream(runtime.device_id(), forge_core::GpuStreamKind::Transfer)
            .expect("transfer stream");

        let err = manager
            .copy_block_on_stream(
                &mut session,
                source_block,
                destination_block,
                stream,
                Duration::from_millis(0),
            )
            .expect_err("large D2D copy must retire pending");
        assert!(
            matches!(err, CudaPagedKvError::CopyPendingRetirement(_)),
            "unexpected copy error: {err:?}"
        );
        assert_eq!(
            manager.pending_copy_blocks(),
            Some((source_block, destination_block))
        );
        let snapshot = manager.snapshot(Some(&session)).expect("pending snapshot");
        assert!(snapshot.retirement.owner_thread_drain_pending);
        assert_eq!(snapshot.retirement.owner_queue_pending, 1);
        assert_eq!(
            snapshot.retirement.shutdown_gate,
            "busy_owner_thread_drain_pending"
        );
        let pending = snapshot
            .retirement
            .pending_copy
            .as_ref()
            .expect("pending copy snapshot");
        assert!(pending.base_owner_buffers_retained);
        assert!(pending.owner_queue_pending);
        assert!(!pending.failed_retained);
        let source_snapshot = snapshot
            .blocks
            .iter()
            .find(|block| block.block_id == source_block)
            .expect("source owner block retained");
        let destination_snapshot = snapshot
            .blocks
            .iter()
            .find(|block| block.block_id == destination_block)
            .expect("destination owner block retained");
        assert!(source_snapshot.owner_k_view_count.unwrap_or(0) >= 1);
        assert!(source_snapshot.owner_v_view_count.unwrap_or(0) >= 1);
        assert!(destination_snapshot.owner_k_view_count.unwrap_or(0) >= 1);
        assert!(destination_snapshot.owner_v_view_count.unwrap_or(0) >= 1);
        assert!(manager
            .release_block(&mut session, destination_block)
            .is_err());
        let blocked_cleanup = manager.cleanup(&mut session).expect("cleanup report");
        assert!(!blocked_cleanup.complete);
        assert!(blocked_cleanup
            .errors
            .iter()
            .any(|error| error.contains("pending paged-KV copy retirement")));
        assert!(blocked_cleanup.budget_after.used_bytes > 0);
        assert!(manager.drain_pending_releases(&mut session).is_ok());
        for _ in 0..3 {
            assert!(matches!(
                manager.try_shutdown(&mut session),
                Err(CudaPagedKvError::Busy(_))
            ));
            assert_eq!(
                manager.pending_copy_blocks(),
                Some((source_block, destination_block))
            );
        }

        let deadline = std::time::Instant::now() + Duration::from_secs(15);
        let report = loop {
            match manager.try_shutdown(&mut session) {
                Ok(report) => break report,
                Err(CudaPagedKvError::Busy(_)) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "large copy never completed"
                    );
                    std::thread::sleep(Duration::from_millis(2));
                }
                Err(error) => panic!("unexpected shutdown error: {error:?}"),
            }
        };
        assert!(report.complete, "{:?}", report.errors);
        assert_eq!(report.blocks_remaining, 0);
        assert_eq!(report.sequences_remaining, 0);
        assert_eq!(report.budget_after.used_bytes, 0);
        let terminal = manager.snapshot(Some(&session)).expect("terminal snapshot");
        assert!(terminal.retirement.fully_released_terminal);
        assert!(!terminal.retirement.owner_thread_drain_pending);
        assert_eq!(terminal.retirement.shutdown_gate, "clear");
        assert_eq!(terminal.retirement.owner_queue_completed_and_released, 1);
        assert_eq!(terminal.retirement.pending_copy, None);
        drop(session);
        drop(model);
        let stats = runtime.runtime().stats().expect("runtime stats");
        assert_eq!(stats.current_owned_bytes, 0);
        assert_eq!(stats.current_registered_bytes, 0);
        assert_eq!(stats.inflight_operations, 0);
        runtime.shutdown().expect("runtime shutdown");
    }

    #[test]
    fn scratch_pool_snapshot_serde_preserves_reuse_and_pressure_fields() {
        let snapshot = CudaPagedKvScratchPoolSnapshot {
            contract_version: forge_core::CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION,
            pressure_reclamation_contract_version:
                CUDA_PAGED_KV_PRESSURE_RECLAMATION_CONTRACT_VERSION,
            max_cached_bytes: 64,
            max_cached_buffers: 2,
            cached_bytes: 32,
            cached_buffers: 1,
            active_leases: 0,
            active_capacity_bytes: 0,
            peak_reserved_bytes: 64,
            reuse_count: 3,
            allocation_requests: 2,
            allocation_failures: 0,
            allocation_retries: 1,
            allocation_retry_failures: 0,
            pressure_reclaim_events: 1,
            pressure_reclaimed_buffers: 1,
            pressure_reclaimed_bytes: 32,
            release_count: 4,
            discard_count: 1,
        };
        let value = serde_json::to_value(&snapshot).expect("serialize scratch snapshot");
        assert_eq!(value["cached_bytes"], 32);
        assert_eq!(value["reuse_count"], 3);
        assert_eq!(value["pressure_reclaim_events"], 1);
        let decoded: CudaPagedKvScratchPoolSnapshot =
            serde_json::from_value(value).expect("deserialize scratch snapshot");
        assert_eq!(decoded, snapshot);
    }

    #[test]
    fn retirement_snapshot_serde_exposes_pending_retained_and_restart_gate_fields() {
        let busy = CudaPagedKvRetirementSnapshot {
            schema_version: CUDA_PAGED_KV_SCHEMA_VERSION,
            cancellation_contract_version: GPU_CANCELLATION_CONTRACT_VERSION,
            owner_retirement_contract_version: GPU_OWNER_RETIREMENT_CONTRACT_VERSION,
            session_retirement_contract_version: GPU_SESSION_RETIREMENT_CONTRACT_VERSION,
            owner_queue_pending: 1,
            owner_queue_completed_and_released: 0,
            owner_queue_failed_rolled_back_and_released: 0,
            owner_queue_failed_retained: 0,
            owner_queue_total_retired: 1,
            pending_copy: Some(CudaPagedKvPendingCopySnapshot {
                source_block_id: 1,
                destination_block_id: 2,
                owner_queue_pending: true,
                failed_retained: false,
                operation_state: "pending".to_string(),
                operation_safety: None,
                base_owner_buffers_retained: true,
            }),
            owner_thread_drain_pending: true,
            session_shutdown_blocked: true,
            shutdown_gate: "busy_owner_thread_drain_pending".to_string(),
            process_restart_required: false,
            fully_released_terminal: false,
            notes: vec!["pending copy retained".to_string()],
        };
        let value = serde_json::to_value(&busy).expect("serialize retirement snapshot");
        assert_eq!(value["owner_retirement_contract_version"], 1);
        assert_eq!(value["session_retirement_contract_version"], 1);
        assert_eq!(value["owner_queue_pending"], 1);
        assert_eq!(value["owner_thread_drain_pending"], true);
        assert_eq!(value["shutdown_gate"], "busy_owner_thread_drain_pending");
        assert_eq!(value["pending_copy"]["base_owner_buffers_retained"], true);
        assert_eq!(value["fully_released_terminal"], false);
        let decoded: CudaPagedKvRetirementSnapshot =
            serde_json::from_value(value).expect("deserialize retirement snapshot");
        assert_eq!(decoded, busy);

        let terminal = CudaPagedKvRetirementSnapshot {
            owner_queue_pending: 0,
            pending_copy: None,
            owner_thread_drain_pending: false,
            session_shutdown_blocked: false,
            shutdown_gate: "clear".to_string(),
            fully_released_terminal: true,
            ..busy
        };
        assert_eq!(
            serde_json::to_value(&terminal).expect("serialize terminal")["shutdown_gate"],
            "clear"
        );
        assert!(CudaPagedKvError::CopyPendingRetirement("source=1 destination=2".to_string())
            .to_string()
            .contains("owner-thread drain"));
        assert!(CudaPagedKvError::FailedRetained("process restart required".to_string())
            .to_string()
            .contains("process restart"));
        assert!(CudaPagedKvError::CleanupIncomplete("pending retirement".to_string())
            .to_string()
            .contains("cleanup incomplete"));
    }

}
