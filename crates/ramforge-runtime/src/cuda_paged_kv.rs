//! Conservative RAMforge device-tier paged-KV manager for forgeCORE R12.4.
//!
//! RAMforge owns allocation policy, block-pool bookkeeping, sequence table
//! policy, device-budget accounting and owner-allocation lifetime. forgeCORE
//! owns native resource identity/validation, native generations, leases,
//! sequence-table validation and native attention/store execution.
//!
//! The initial policy deliberately allocates unique mutable blocks per
//! sequence. Prefix sharing and copy-on-write require a future native-safe
//! GPU block-copy contract and are explicitly rejected by this manager.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use forge_core::{
    GpuBuffer, GpuDeviceId, GpuError, GpuMemoryAccess, GpuPagedKvBlockDescriptor,
    GpuPagedKvBlockObservation, GpuPagedKvLayout, GpuPagedKvLayoutDerived,
    GpuPagedKvSequenceObservation, GpuPagedKvState, GpuRuntime, GpuRuntimeStats, GpuStreamKind,
    GpuTransferRequest, NativeStreamingLease, NativeStreamingObservation,
    NativeStreamingOperationLease, NativeStreamingReleaseOutcome, NativeStreamingResourceRef,
    NativeStreamingState,
};

use crate::context_config::KvCacheType;
use crate::device_budget::{DeviceBudgetError, DeviceBudgetSnapshot, DeviceMemoryBudget};
use crate::forgecore::ForgeCoreSession;
use crate::gpu_runtime::{
    GpuAdapterError, GpuDeviceSnapshot, R12GpuRuntime, R12GpuRuntimeReport, R12PagedKvProbeResult,
};

pub const CUDA_PAGED_KV_SCHEMA_VERSION: u32 = 1;
pub const CUDA_PAGED_KV_CONTRACT_VERSION: u32 = 1;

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
            GpuError::Cuda(message) | GpuError::Internal(message) | GpuError::NotReady(message) => {
                Self::Native(message)
            }
            GpuError::CancellationUnsupported(message) => Self::Unsupported(message),
            GpuError::NotHostAccessible(message)
            | GpuError::NotDeviceAccessible(message)
            | GpuError::AlreadyReleased(message)
            | GpuError::InvalidState(message) => Self::Native(message),
            GpuError::Shutdown => Self::Shutdown,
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
        }
    }
}

impl CudaPagedKvConfig {
    pub fn validate(&self) -> Result<(), CudaPagedKvError> {
        if self.block_tokens == 0 {
            return Err(CudaPagedKvError::InvalidConfiguration(
                "block_tokens must be greater than zero".to_string(),
            ));
        }
        if self.kv_type_k != self.kv_type_v {
            return Err(CudaPagedKvError::Unsupported(format!(
                "model-level CUDA paged KV requires equal K/V formats; got {} / {}",
                self.kv_type_k.label(),
                self.kv_type_v.label()
            )));
        }
        if self.kv_type_k.is_quantized() {
            return Err(CudaPagedKvError::Unsupported(format!(
                "quantized KV dtype {} is unsupported; CUDA paged KV supports F32/F16/BF16 only",
                self.kv_type_k.label()
            )));
        }
        if let Some(capacity) = self.vram_budget_bytes {
            if capacity == 0 {
                return Err(CudaPagedKvError::InvalidConfiguration(
                    "vram_budget_bytes must be greater than zero when specified".to_string(),
                ));
            }
            if self.vram_headroom_bytes > capacity {
                return Err(CudaPagedKvError::InvalidConfiguration(format!(
                    "vram_headroom_bytes {} exceeds vram_budget_bytes {}",
                    self.vram_headroom_bytes, capacity
                )));
            }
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
    fn from_layout(layout: &GpuPagedKvLayout, derived: &GpuPagedKvLayoutDerived) -> Self {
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
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvBlockSnapshot {
    pub block_id: u64,
    pub block_generation: u64,
    pub resource_id: u64,
    pub resource_generation: u64,
    pub reservation_id: u64,
    pub k_bytes: u64,
    pub v_bytes: u64,
    pub sequence: Option<u32>,
    pub state: String,
    pub reservation_state: String,
    pub owner_k_buffer_id: Option<u64>,
    pub owner_v_buffer_id: Option<u64>,
    pub owner_k_generation: Option<u64>,
    pub owner_v_generation: Option<u64>,
    pub deferred_release: bool,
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
    pub cpu_baseline_spread_policy: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvSequenceReleaseReport {
    pub sequence: u32,
    pub blocks_released: u32,
    pub pending_releases: u32,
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
    pub errors: Vec<String>,
    pub complete: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum BlockState {
    Registered,
    Mapped,
    PendingRelease,
}

impl BlockState {
    fn label(&self) -> &'static str {
        match self {
            Self::Registered => "registered",
            Self::Mapped => "mapped",
            Self::PendingRelease => "pending-release",
        }
    }
}

struct DeviceBlock {
    block_id: u64,
    block_generation: u64,
    resource_id: u64,
    resource_generation: u64,
    reservation_id: u64,
    k_bytes: u64,
    v_bytes: u64,
    owner_k: GpuBuffer,
    owner_v: GpuBuffer,
    sequence: Option<u32>,
    state: BlockState,
}

#[derive(Debug, Clone)]
struct DeviceSequence {
    generation: u64,
    block_ids: Vec<u64>,
    committed_tokens: u32,
    capacity_tokens: u32,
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
}

impl CudaPagedKvManager {
    pub fn new(
        runtime: Arc<GpuRuntime>,
        device: GpuDeviceId,
        device_snapshot: GpuDeviceSnapshot,
        layout: GpuPagedKvLayout,
        budget: Arc<DeviceMemoryBudget>,
    ) -> Result<Self, CudaPagedKvError> {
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
        })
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

    fn block_ids_for_tokens(&self, tokens: u32) -> u32 {
        if tokens == 0 {
            0
        } else {
            tokens.div_ceil(self.layout.block_tokens)
        }
    }

    fn sequence_refs_internal(&self, block_id: u64) -> usize {
        self.sequences
            .values()
            .filter(|sequence| sequence.block_ids.contains(&block_id))
            .count()
    }

    /// Allocate one registered external block through R12.0/R12.4.
    ///
    /// The returned block is registered and unbound; it can be bound via
    /// `bind_new_sequence` or `create_sequence`. Unique mutable blocks only.
    pub fn allocate_block(
        &mut self,
        session: &mut ForgeCoreSession,
    ) -> Result<u64, CudaPagedKvError> {
        if self.runtime.is_shutdown() {
            return Err(CudaPagedKvError::Shutdown);
        }
        let total_bytes = self
            .derived
            .block_bytes_k
            .checked_add(self.derived.block_bytes_v)
            .ok_or_else(|| {
                CudaPagedKvError::InvalidLayout("block byte total overflow".to_string())
            })?;
        let next_block_id = self.next_block_id;
        let next_resource_id = self.next_resource_id;
        let reservation_id = self.budget.reserve(
            format!(
                "kv:gpu:{}:block:{}",
                self.device_snapshot.ordinal, next_block_id
            ),
            total_bytes,
        )?;
        let owner_k = match self
            .runtime
            .allocate_device(self.device, self.derived.block_bytes_k)
        {
            Ok(buffer) => buffer,
            Err(error) => {
                let _ = self.budget.cancel_reservation(reservation_id);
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
            return Err(CudaPagedKvError::Native(format!(
                "register paged-KV block {next_block_id}: {error}"
            )));
        }
        if let Err(error) = self.budget.commit(reservation_id) {
            let _ = session.gpu_paged_kv_release_block(next_resource_id, 1);
            drop(owner_v);
            drop(owner_k);
            return Err(error.into());
        }
        self.next_block_id = self.next_block_id.saturating_add(1);
        self.next_resource_id = self.next_resource_id.saturating_add(1);
        self.blocks.insert(
            next_block_id,
            DeviceBlock {
                block_id: next_block_id,
                block_generation: 1,
                resource_id: next_resource_id,
                resource_generation: 1,
                reservation_id,
                k_bytes: self.derived.block_bytes_k,
                v_bytes: self.derived.block_bytes_v,
                owner_k,
                owner_v,
                sequence: None,
                state: BlockState::Registered,
            },
        );
        Ok(next_block_id)
    }

    /// Allocate `count` registered blocks atomically with rollback on failure.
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
                    let rollback_errors = self.rollback_unbound_blocks(session, &allocated);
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

    fn rollback_unbound_blocks(
        &mut self,
        session: &mut ForgeCoreSession,
        block_ids: &[u64],
    ) -> Vec<String> {
        let mut errors = Vec::new();
        for block_id in block_ids.iter().rev() {
            if let Err(error) = self.release_block(session, *block_id) {
                errors.push(format!("release block {block_id}: {error}"));
            }
        }
        errors
    }

    fn validate_unique_unbound_blocks(&self, block_ids: &[u64]) -> Result<(), CudaPagedKvError> {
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
            if block.sequence.is_some() || block.state != BlockState::Registered {
                return Err(CudaPagedKvError::BlockInUse(format!(
                    "block id {block_id} is already mapped or pending release"
                )));
            }
        }
        Ok(())
    }

    fn mark_blocks_mapped(&mut self, sequence: u32, block_ids: &[u64]) {
        for block_id in block_ids {
            if let Some(block) = self.blocks.get_mut(block_id) {
                block.sequence = Some(sequence);
                block.state = BlockState::Mapped;
            }
        }
    }

    pub fn sequence_snapshot(&self, sequence: u32) -> Option<CudaPagedKvSequenceSnapshot> {
        let record = self.sequences.get(&sequence)?;
        Some(CudaPagedKvSequenceSnapshot {
            sequence,
            managed_generation: record.generation,
            managed_block_ids: record.block_ids.clone(),
            managed_committed_tokens: record.committed_tokens,
            capacity_tokens: record.capacity_tokens,
            native_generation: None,
            native_committed_tokens: None,
            native_capacity_tokens: None,
            native_block_ids: None,
        })
    }

    pub fn create_sequence(
        &mut self,
        session: &mut ForgeCoreSession,
        sequence: u32,
        required_tokens: u32,
        committed_tokens: u32,
    ) -> Result<CudaPagedKvSequenceSnapshot, CudaPagedKvError> {
        if self.sequences.contains_key(&sequence) {
            return Err(CudaPagedKvError::InvalidSequence(format!(
                "sequence {sequence} is already bound"
            )));
        }
        let blocks_needed = self.block_ids_for_tokens(required_tokens);
        if blocks_needed == 0 {
            return Err(CudaPagedKvError::InvalidSequence(
                "required_tokens must be greater than zero".to_string(),
            ));
        }
        let block_ids = self.allocate_blocks(session, blocks_needed)?;
        if let Err(error) = self.bind_new_sequence(session, sequence, &block_ids, committed_tokens)
        {
            let rollback_errors = self.rollback_unbound_blocks(session, &block_ids);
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

    /// Bind an explicit list of registered, unbound blocks as a new sequence.
    /// This supports deterministic physical-block ordering tests while leaving
    /// all native generation/table validation to forgeCORE.
    pub fn bind_new_sequence(
        &mut self,
        session: &mut ForgeCoreSession,
        sequence: u32,
        block_ids: &[u64],
        committed_tokens: u32,
    ) -> Result<CudaPagedKvSequenceSnapshot, CudaPagedKvError> {
        if self.sequences.contains_key(&sequence) {
            return Err(CudaPagedKvError::InvalidSequence(format!(
                "sequence {sequence} is already bound"
            )));
        }
        self.validate_unique_unbound_blocks(block_ids)?;
        let capacity_tokens = u32::try_from(block_ids.len())
            .unwrap_or(u32::MAX)
            .saturating_mul(self.layout.block_tokens);
        if committed_tokens > capacity_tokens {
            return Err(CudaPagedKvError::InvalidSequence(format!(
                "committed_tokens {committed_tokens} exceeds table capacity {capacity_tokens}"
            )));
        }
        session.synchronize();
        let observation = session
            .gpu_paged_kv_bind_sequence(sequence, 1, 0, block_ids, committed_tokens)
            .map_err(|error| {
                map_forge_gpu_error(&format!("bind new sequence {sequence}"), error)
            })?;
        self.mark_blocks_mapped(sequence, block_ids);
        self.sequences.insert(
            sequence,
            DeviceSequence {
                generation: observation.generation.max(1),
                block_ids: block_ids.to_vec(),
                committed_tokens: observation.committed_tokens,
                capacity_tokens: observation.capacity_tokens.max(capacity_tokens),
            },
        );
        self.sequence_snapshot(sequence).ok_or_else(|| {
            CudaPagedKvError::Internal("sequence disappeared after binding".to_string())
        })
    }

    /// Extend a sequence's logical block table to cover `required_tokens`,
    /// allocating unique blocks and rebinding with a new generation only at
    /// page boundaries. `committed_tokens` is the number of native cells
    /// already committed before the next decode.
    pub fn ensure_sequence_capacity(
        &mut self,
        session: &mut ForgeCoreSession,
        sequence: u32,
        required_tokens: u32,
        committed_tokens: u32,
    ) -> Result<CudaPagedKvSequenceSnapshot, CudaPagedKvError> {
        let record = self.sequences.get(&sequence).cloned().ok_or_else(|| {
            CudaPagedKvError::InvalidSequence(format!("sequence {sequence} is not bound"))
        })?;
        if required_tokens <= record.capacity_tokens {
            return self
                .sequence_snapshot(sequence)
                .ok_or_else(|| CudaPagedKvError::Internal("sequence disappeared".to_string()));
        }
        let blocks_needed = self.block_ids_for_tokens(required_tokens);
        let current_blocks = u32::try_from(record.block_ids.len()).unwrap_or(u32::MAX);
        let additional = blocks_needed.saturating_sub(current_blocks);
        if additional == 0 {
            return self
                .sequence_snapshot(sequence)
                .ok_or_else(|| CudaPagedKvError::Internal("sequence disappeared".to_string()));
        }
        let new_blocks = self.allocate_blocks(session, additional)?;
        let mut extended_blocks = record.block_ids.clone();
        extended_blocks.extend_from_slice(&new_blocks);
        let expected_generation = record.generation;
        let next_generation = expected_generation.checked_add(1).ok_or_else(|| {
            CudaPagedKvError::Internal("sequence generation overflow".to_string())
        })?;
        session.synchronize();
        let observation = match session.gpu_paged_kv_bind_sequence(
            sequence,
            next_generation,
            expected_generation,
            &extended_blocks,
            committed_tokens,
        ) {
            Ok(observation) => observation,
            Err(error) => {
                let mapped_error =
                    map_forge_gpu_error(&format!("extend sequence {sequence}"), error);
                let rollback_errors = self.rollback_unbound_blocks(session, &new_blocks);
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
        self.mark_blocks_mapped(sequence, &new_blocks);
        let updated = DeviceSequence {
            generation: observation.generation.max(next_generation),
            block_ids: extended_blocks,
            committed_tokens: observation.committed_tokens,
            capacity_tokens: observation
                .capacity_tokens
                .max(blocks_needed.saturating_mul(self.layout.block_tokens)),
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

    pub fn release_block(
        &mut self,
        session: &mut ForgeCoreSession,
        block_id: u64,
    ) -> Result<NativeStreamingReleaseOutcome, CudaPagedKvError> {
        let block = self.blocks.get(&block_id).ok_or_else(|| {
            CudaPagedKvError::BlockNotFound(format!("block id {block_id} is not registered"))
        })?;
        if block.sequence.is_some() {
            return Err(CudaPagedKvError::Busy(format!(
                "block id {block_id} is referenced by a sequence mapping; unbind the sequence first"
            )));
        }
        if block.state == BlockState::PendingRelease {
            return Err(CudaPagedKvError::BlockInUse(format!(
                "block id {block_id} is already pending deferred release"
            )));
        }
        let resource_id = block.resource_id;
        let resource_generation = block.resource_generation;
        let reservation_id = block.reservation_id;
        session.synchronize();
        let outcome = session
            .gpu_paged_kv_release_block(resource_id, resource_generation)
            .map_err(|error| map_forge_gpu_error(&format!("release block {block_id}"), error))?;
        if outcome.deferred {
            if let Some(block) = self.blocks.get_mut(&block_id) {
                block.state = BlockState::PendingRelease;
            }
            self.budget.mark_pending_release(reservation_id)?;
            return Ok(outcome);
        }
        // Native resource is gone. Drop owner allocations before finalizing
        // the VRAM reservation so the ledger never undercounts live owners.
        self.budget.mark_pending_release(reservation_id)?;
        let removed = self.blocks.remove(&block_id).ok_or_else(|| {
            CudaPagedKvError::Internal("block disappeared during release".to_string())
        })?;
        drop(removed.owner_k);
        drop(removed.owner_v);
        self.budget.finalize_release(reservation_id)?;
        Ok(outcome)
    }

    /// Drain pending deferred releases whose native resources are no longer
    /// present in forgeCORE's shared registry.
    pub fn drain_pending_releases(
        &mut self,
        session: &mut ForgeCoreSession,
    ) -> Result<u32, CudaPagedKvError> {
        let pending = self
            .blocks
            .iter()
            .filter(|(_, block)| block.state == BlockState::PendingRelease)
            .map(|(block_id, block)| {
                (
                    *block_id,
                    block.resource_id,
                    block.resource_generation,
                    block.reservation_id,
                )
            })
            .collect::<Vec<_>>();
        if pending.is_empty() {
            return Ok(0);
        }
        session.synchronize();
        let live = session.gpu_paged_kv_resources().map_err(|error| {
            CudaPagedKvError::Native(format!("query paged-KV resources: {error}"))
        })?;
        let live_refs = live
            .iter()
            .map(|block| {
                (
                    block.observation.resource_id,
                    block.observation.resource_generation,
                )
            })
            .collect::<BTreeSet<_>>();
        let mut finalized = 0u32;
        for (block_id, resource_id, resource_generation, reservation_id) in pending {
            if live_refs.contains(&(resource_id, resource_generation)) {
                continue;
            }
            let removed = self.blocks.remove(&block_id).ok_or_else(|| {
                CudaPagedKvError::Internal("pending block disappeared during drain".to_string())
            })?;
            drop(removed.owner_k);
            drop(removed.owner_v);
            self.budget.finalize_release(reservation_id)?;
            finalized = finalized.saturating_add(1);
        }
        Ok(finalized)
    }

    /// Unbind a sequence and release its unique blocks. Shared mutable blocks
    /// and GPU COW are deliberately unsupported in this milestone.
    pub fn unbind_and_release_sequence(
        &mut self,
        session: &mut ForgeCoreSession,
        sequence: u32,
    ) -> Result<CudaPagedKvSequenceReleaseReport, CudaPagedKvError> {
        let record = self.sequences.get(&sequence).cloned().ok_or_else(|| {
            CudaPagedKvError::InvalidSequence(format!("sequence {sequence} is not bound"))
        })?;
        for block_id in &record.block_ids {
            if self.sequence_refs_internal(*block_id) > 1 {
                return Err(CudaPagedKvError::UnsupportedCow(format!(
                    "block id {block_id} is shared by multiple sequences; GPU COW is unsupported"
                )));
            }
        }
        session.synchronize();
        session
            .gpu_paged_kv_unbind_sequence(sequence, record.generation)
            .map_err(|error| map_forge_gpu_error(&format!("unbind sequence {sequence}"), error))?;
        self.sequences.remove(&sequence);
        for block_id in &record.block_ids {
            if let Some(block) = self.blocks.get_mut(block_id) {
                block.sequence = None;
                block.state = BlockState::Registered;
            }
        }
        let mut report = CudaPagedKvSequenceReleaseReport {
            sequence,
            blocks_released: 0,
            pending_releases: 0,
            errors: Vec::new(),
        };
        for block_id in &record.block_ids {
            match self.release_block(session, *block_id) {
                Ok(outcome) => {
                    report.blocks_released = report.blocks_released.saturating_add(1);
                    if outcome.deferred {
                        report.pending_releases = report.pending_releases.saturating_add(1);
                    }
                }
                Err(error) => report.errors.push(format!("block {block_id}: {error}")),
            }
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
        let mut host = self.runtime.allocate_host_pinned(self.device, max_bytes)?;
        let zeros = vec![
            0u8;
            usize::try_from(max_bytes).map_err(|_| {
                CudaPagedKvError::InvalidLayout("block size exceeds usize".to_string())
            })?
        ];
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

    /// Clean up every sequence and block on the owner thread. All native
    /// mutations happen through public forgeCORE APIs in safe order.
    pub fn cleanup(
        &mut self,
        session: &mut ForgeCoreSession,
    ) -> Result<CudaPagedKvCleanupReport, CudaPagedKvError> {
        let budget_before = self.budget.snapshot()?;
        let mut errors = Vec::new();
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
            .filter(|(_, block)| {
                block.sequence.is_none() && block.state != BlockState::PendingRelease
            })
            .map(|(block_id, _)| *block_id)
            .collect::<Vec<_>>();
        for block_id in bound_blocks {
            match self.release_block(session, block_id) {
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
        let complete = errors.is_empty()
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
            errors,
            complete,
        })
    }

    /// Drop any retained owner records and finalize the ledger after the
    /// context has already been dropped and native resources are gone.
    pub fn finalize_after_context_drop(&mut self) {
        let block_ids = self.blocks.keys().copied().collect::<Vec<_>>();
        for block_id in block_ids {
            if let Some(block) = self.blocks.remove(&block_id) {
                drop(block.owner_k);
                drop(block.owner_v);
                let _ = self.budget.finalize_release(block.reservation_id);
            }
        }
        self.sequences.clear();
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
        let blocks = self
            .blocks
            .values()
            .map(|block| CudaPagedKvBlockSnapshot {
                block_id: block.block_id,
                block_generation: block.block_generation,
                resource_id: block.resource_id,
                resource_generation: block.resource_generation,
                reservation_id: block.reservation_id,
                k_bytes: block.k_bytes,
                v_bytes: block.v_bytes,
                sequence: block.sequence,
                state: block.state.label().to_string(),
                reservation_state: reservation_states
                    .get(&block.reservation_id)
                    .map(|state| match state {
                        crate::device_budget::DeviceReservationState::Reserved => "reserved",
                        crate::device_budget::DeviceReservationState::Committed => "committed",
                        crate::device_budget::DeviceReservationState::PendingRelease => {
                            "pending-release"
                        }
                    })
                    .unwrap_or("unknown")
                    .to_string(),
                owner_k_buffer_id: block.owner_k.info().ok().map(|info| info.resource_id.get()),
                owner_v_buffer_id: block.owner_v.info().ok().map(|info| info.resource_id.get()),
                owner_k_generation: block.owner_k.info().ok().map(|info| info.generation),
                owner_v_generation: block.owner_v.info().ok().map(|info| info.generation),
                deferred_release: block.state == BlockState::PendingRelease,
                native_observation: native_by_resource
                    .get(&(block.resource_id, block.resource_generation))
                    .cloned(),
            })
            .collect::<Vec<_>>();
        let sequences = self
            .sequences
            .keys()
            .filter_map(|sequence| self.sequence_snapshot(*sequence))
            .collect::<Vec<_>>();
        let pending_release_blocks = self
            .blocks
            .values()
            .filter(|block| block.state == BlockState::PendingRelease)
            .map(|block| block.block_id)
            .collect::<Vec<_>>();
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
}

/// Runtime + manager attachment owned by the inference service on the decode
/// thread.
pub struct CudaPagedKvAttachment {
    pub runtime: R12GpuRuntime,
    pub manager: CudaPagedKvManager,
}

impl CudaPagedKvAttachment {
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

/// Preflight GGUF architecture constraints before model load/session open.
/// Native forgeCORE still validates the actual loaded model; this catches
/// clearly unsupported architectures and MLA/PLE metadata early with a
/// truthful typed reason.
pub fn validate_model_preflight(
    gguf: &ramforge_core::GgufModel,
    plan_architecture: Option<&crate::model_architecture::ModelArchitecture>,
    config: &CudaPagedKvConfig,
) -> Result<(), CudaPagedKvError> {
    config.validate()?;
    let architecture = plan_architecture
        .and_then(|info| info.architecture.clone())
        .or_else(|| {
            gguf.metadata
                .get("general.architecture")
                .and_then(|value| match value {
                    ramforge_core::MetadataValue::String(text) => Some(text.clone()),
                    _ => None,
                })
        })
        .ok_or_else(|| {
            CudaPagedKvError::Unsupported(
                "model architecture metadata is unavailable; CUDA paged KV cannot prove a supported architecture"
                    .to_string(),
            )
        })?;
    if !matches!(architecture.as_str(), "llama" | "qwen2" | "qwen2moe") {
        return Err(CudaPagedKvError::Unsupported(format!(
            "architecture '{architecture}' is unsupported for CUDA paged KV; supported standard-attention architectures are llama, qwen2 and qwen2moe (MLA/SWA/PLE/multi-position layouts are rejected)"
        )));
    }
    for suffix in [
        ".attention.key_length_mla",
        ".attention.value_length_mla",
        ".attention.sliding_window",
        ".ple.heads_per_ngram",
        ".ple.layers",
    ] {
        let key = format!("{architecture}{suffix}");
        if gguf.metadata.contains_key(&key) {
            return Err(CudaPagedKvError::Unsupported(format!(
                "model metadata key '{key}' selects an MLA/SWA/PLE layout unsupported by CUDA paged KV"
            )));
        }
    }
    Ok(())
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
    fn block_byte_derivation_is_exact_for_geometry() {
        let config = CudaPagedKvConfig::default();
        let layout = layout_for_model(&metadata(12, 2, 1536), &config).unwrap();
        let derived = layout.validate().unwrap();
        assert_eq!(derived.block_bytes_k, 2 * 3 * 2 * 128 * 2);
        assert_eq!(derived.block_bytes_k + derived.block_bytes_v, 6_144);
    }
}
