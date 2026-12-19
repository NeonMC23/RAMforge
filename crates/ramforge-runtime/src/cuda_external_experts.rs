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

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use forge_core::{
    DType, GpuBuffer, GpuDeviceId, GpuError, GpuExpertBufferDescriptor, GpuMemoryAccess,
    GpuRuntime, GpuStreamKind, GpuTransferRequest, NativeStreamingObservation,
    NativeStreamingPlacement, NativeStreamingReleaseCompletion, NativeStreamingReleaseState,
    NativeStreamingResourceRef, NativeStreamingState,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::device_budget::{DeviceBudgetError, DeviceBudgetSnapshot, DeviceMemoryBudget};
use crate::forgecore::{ForgeCoreAdapterError, ForgeCoreSession};
use crate::gpu_runtime::{GpuDeviceSnapshot, R12GpuRuntime};

pub const CUDA_EXTERNAL_EXPERT_SCHEMA_VERSION: u32 = 1;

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

    pub fn register_expert_slice(
        &mut self,
        session: &mut ForgeCoreSession,
        request: CudaExternalExpertSlice<'_>,
    ) -> Result<CudaExternalExpertRegistrationReport, CudaExternalExpertError> {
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
        if resource.bound
            || self.tensor_bindings.values().any(|binding| {
                binding
                    .refs
                    .iter()
                    .any(|reference| reference.resource_id == resource_id)
            })
        {
            return Err(CudaExternalExpertError::InvalidState(format!(
                "resource {resource_id} is still bound in a live tensor binding; unbind before overwriting external expert bytes"
            )));
        }
        // In-place external-buffer overwrite is an explicit quiescent-boundary
        // operation; reject if the owner buffer, the cached tensor bindings or
        // native streaming observations still report a live binding/lease/
        // operation for this resource.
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
        if observation.bound
            || observation.release_requested
            || observation.active_readers != 0
            || observation.active_writers != 0
            || observation.inflight_operations != 0
        {
            return Err(CudaExternalExpertError::InvalidState(format!(
                "resource {resource_id} has a live native binding/lease/operation (bound={}, release_requested={}, active_readers={}, active_writers={}, inflight_operations={}); wait for a quiescent boundary before overwriting external expert bytes",
                observation.bound,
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
