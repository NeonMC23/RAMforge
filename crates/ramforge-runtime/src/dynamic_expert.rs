//! RAMforge integration for forgeCORE R11.8 callback-scoped CPU external
//! expert streaming.
//!
//! This module owns RAMforge policy and accounting around the safe public
//! `forge_core::StreamingExpertHandler` contract:
//! - actual post-top-k demand drives the existing R11.2/R11.3 host expert
//!   cache windows;
//! - resident expert slices are copied into RAMforge-owned, charged
//!   `StreamingHostBuffer` allocations and registered/bound through the
//!   callback-scoped `StreamingExecution` handle;
//! - release observes native consumption/copied-byte counters, unbinds,
//!   unregisters and releases external-buffer budget charges;
//! - failure, cancellation and injected-fault paths roll back bound resources
//!   and active cache windows.
//!
//! forgeCORE owns native allocation/identity/validation/consumption; RAMforge
//! never copies native resource ownership or calls raw FFI.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use forge_core::{
    ExpertDemandRequest, ExpertReleaseRequest, ExpertWindowOutcome, StreamingBindOutcome,
    StreamingExecution, StreamingExecutionState, StreamingExpertHandler, StreamingHostBuffer,
    StreamingPlacement, StreamingResourceKind, StreamingResourceObservation,
};
use ramforge_core::{DataSourceError, GgufDataSource};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::async_streaming::{AsyncStreamingConfig, AsyncStreamingStats};
use crate::expert_cache::{
    expert_model_id, DemandProvenance, ExpertCacheCloseReport, ExpertCacheConfig, ExpertCacheError,
    ExpertCacheManager, ExpertDemand, ExpertWindowReport, ExpertWindowToken,
};
use crate::forgecore::{ForgeCoreAdapterError, ForgeCoreModel};
use crate::shared_budget::{SharedBudgetError, SharedBudgetSnapshot, SharedMemoryBudget};

pub const DYNAMIC_EXPERT_SCHEMA_VERSION: u32 = 1;
const MAX_DYNAMIC_WINDOW_REPORTS: usize = 128;
static NEXT_DYNAMIC_RESOURCE_ID: AtomicU64 = AtomicU64::new(1_000_000);

#[derive(Debug, Error)]
pub enum DynamicExpertError {
    #[error(transparent)]
    DataSource(#[from] DataSourceError),
    #[error(transparent)]
    Cache(#[from] ExpertCacheError),
    #[error(transparent)]
    Budget(#[from] SharedBudgetError),
    #[error(transparent)]
    ForgeCore(#[from] ForgeCoreAdapterError),
    #[error("invalid dynamic expert request: {0}")]
    Invalid(String),
    #[error("dynamic expert model mismatch: {0}")]
    ModelMismatch(String),
    #[error("dynamic expert state lock poisoned")]
    StatePoisoned,
}

/// Bounded callback-scoped dynamic expert counters.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynamicExpertStats {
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
    pub external_resources_registered: u64,
    pub external_bind_operations: u64,
    pub external_unbind_operations: u64,
    pub external_unregister_operations: u64,
    pub external_bytes_reserved_total: u64,
    pub external_bytes_released_total: u64,
    pub external_bytes_outstanding: u64,
    pub external_bytes_peak: u64,
    pub native_consume_total: u64,
    pub native_copied_bytes_total: u64,
    pub dropped_active_windows: u64,
    pub last_error: Option<String>,
    pub last_layer: Option<u32>,
    pub last_window_id: Option<u64>,
    pub injected_failure_layer: Option<u32>,
    pub injected_failure_after_bind_layer: Option<u32>,
    pub corrupt_layer: Option<u32>,
}

/// One externally registered CPU expert slice as observed by forgeCORE.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynamicExpertResourceReport {
    pub resource_id: u64,
    pub resource_generation: u64,
    pub binding_generation: u64,
    pub tensor_name: String,
    pub expert: u32,
    pub layer: u32,
    pub byte_size: u64,
    pub placement: String,
    pub immutable: bool,
    pub bound: bool,
    pub consume_count: u64,
    pub read_count: u64,
    pub copied_bytes: u64,
}

/// Bounded evidence for one callback-scoped demand/release window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynamicExpertWindowReport {
    pub schema_version: u32,
    pub window_id: u64,
    pub layer: u32,
    pub outcome: String,
    pub unique_experts: Vec<u32>,
    pub selected_experts: Vec<u32>,
    pub n_expert_used: u32,
    pub n_tokens: u32,
    pub cache_window: ExpertWindowReport,
    pub resources: Vec<DynamicExpertResourceReport>,
    pub external_bytes: u64,
    pub total_consume: u64,
    pub copied_bytes: u64,
    pub active_windows_after: u64,
    pub cleanup_ok: bool,
    pub error: Option<String>,
}

/// Bridge-local diagnostics snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynamicExpertBridgeSnapshot {
    pub schema_version: u32,
    pub stats: DynamicExpertStats,
    pub windows: Vec<DynamicExpertWindowReport>,
    pub budget: SharedBudgetSnapshot,
}

/// Converted forged-core context streaming state for bounded diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynamicExpertContextStateSnapshot {
    pub contract_version: u32,
    pub context_id: u64,
    pub execution_generation: u64,
    pub model_binding_generation: u64,
    pub inflight: bool,
    pub synchronized: bool,
    pub active_windows: u32,
    pub registered_expert_resources: u32,
    pub bound_expert_resources: u32,
    pub registered_dense_resources: u32,
    pub bound_dense_resources: u32,
    pub paged_registered_blocks: u32,
    pub paged_active_sequences: u32,
    pub total_expert_consumptions: u64,
    pub total_dense_consumptions: u64,
    pub paged_block_reads: u64,
    pub paged_token_writes: u64,
    pub total_copy_bytes: u64,
}

impl From<StreamingExecutionState> for DynamicExpertContextStateSnapshot {
    fn from(value: StreamingExecutionState) -> Self {
        Self {
            contract_version: value.contract_version,
            context_id: value.context_id,
            execution_generation: value.execution_generation,
            model_binding_generation: value.model_binding_generation,
            inflight: value.inflight,
            synchronized: value.synchronized,
            active_windows: value.active_windows,
            registered_expert_resources: value.registered_expert_resources,
            bound_expert_resources: value.bound_expert_resources,
            registered_dense_resources: value.registered_dense_resources,
            bound_dense_resources: value.bound_dense_resources,
            paged_registered_blocks: value.paged_registered_blocks,
            paged_active_sequences: value.paged_active_sequences,
            total_expert_consumptions: value.total_expert_consumptions,
            total_dense_consumptions: value.total_dense_consumptions,
            paged_block_reads: value.paged_block_reads,
            paged_token_writes: value.paged_token_writes,
            total_copy_bytes: value.total_copy_bytes,
        }
    }
}

/// Converted forge-core streaming resource observation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynamicExpertResourceObservationSnapshot {
    pub kind: String,
    pub resource_id: u64,
    pub resource_generation: u64,
    pub binding_generation: u64,
    pub tensor_name: String,
    pub expert: Option<u32>,
    pub layer: Option<u32>,
    pub byte_size: u64,
    pub consume_count: u64,
    pub read_count: u64,
    pub write_count: u64,
    pub copied_bytes: u64,
    pub bound: bool,
    pub immutable: bool,
    pub placement: String,
    pub ref_count: u32,
}

impl From<StreamingResourceObservation> for DynamicExpertResourceObservationSnapshot {
    fn from(value: StreamingResourceObservation) -> Self {
        Self {
            kind: match value.kind {
                StreamingResourceKind::Expert => "expert",
                StreamingResourceKind::Dense => "dense",
                StreamingResourceKind::PagedKv => "paged_kv",
            }
            .to_string(),
            resource_id: value.resource_id,
            resource_generation: value.resource_generation,
            binding_generation: value.binding_generation,
            tensor_name: value.tensor_name,
            expert: value.expert,
            layer: value.layer,
            byte_size: value.byte_size,
            consume_count: value.consume_count,
            read_count: value.read_count,
            write_count: value.write_count,
            copied_bytes: value.copied_bytes,
            bound: value.bound,
            immutable: value.immutable,
            placement: match value.placement {
                StreamingPlacement::ExternalHost => "external_host",
                StreamingPlacement::ExternalDevice => "external_device",
                StreamingPlacement::ModelStorage => "model_storage",
            }
            .to_string(),
            ref_count: value.ref_count,
        }
    }
}

/// Full dynamic-expert diagnostics view (bridge counters/windows + live
/// native context streaming state when a session is attached).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynamicExpertEvidenceSnapshot {
    pub schema_version: u32,
    pub bridge: DynamicExpertBridgeSnapshot,
    pub context_state: Option<DynamicExpertContextStateSnapshot>,
    pub active_resources: Vec<DynamicExpertResourceObservationSnapshot>,
}

#[derive(Debug, Clone, Default)]
struct DynamicExpertShared {
    stats: DynamicExpertStats,
    windows: VecDeque<DynamicExpertWindowReport>,
    injected_failure_layer: Option<u32>,
    injected_failure_after_bind_layer: Option<u32>,
    corrupt_layer: Option<u32>,
}

#[derive(Debug)]
struct PendingDynamicResource {
    resource_id: u64,
    resource_generation: u64,
    tensor_name: String,
    expert: u32,
    layer: u32,
    byte_size: u64,
    budget_name: String,
    bound: bool,
    unregistered: bool,
}

struct ActiveDynamicWindow {
    token: ExpertWindowToken,
    unique_experts: Vec<u32>,
    selected_experts: Vec<u32>,
    n_expert_used: u32,
    n_tokens: u32,
    resources: Vec<PendingDynamicResource>,
}

struct DynamicExpertHandler {
    manager: Arc<ExpertCacheManager>,
    source: Arc<GgufDataSource>,
    budget: Arc<SharedMemoryBudget>,
    shared: Arc<Mutex<DynamicExpertShared>>,
    active: HashMap<u64, ActiveDynamicWindow>,
    binding_generation: Option<u64>,
    pending_cleanup: Vec<PendingDynamicResource>,
}

fn lock_shared(
    shared: &Arc<Mutex<DynamicExpertShared>>,
) -> Result<std::sync::MutexGuard<'_, DynamicExpertShared>, String> {
    shared
        .lock()
        .map_err(|_| "dynamic expert state lock poisoned".to_string())
}

fn record_failure(shared: &Arc<Mutex<DynamicExpertShared>>, message: String) {
    if let Ok(mut state) = lock_shared(shared) {
        state.stats.demand_requests = state.stats.demand_requests.saturating_add(1);
        state.stats.demand_failures = state.stats.demand_failures.saturating_add(1);
        state.stats.last_error = Some(message);
    }
}

fn record_release_failure(shared: &Arc<Mutex<DynamicExpertShared>>, message: String) {
    if let Ok(mut state) = lock_shared(shared) {
        state.stats.release_failures = state.stats.release_failures.saturating_add(1);
        state.stats.last_error = Some(message);
    }
}

fn reserve_external_bytes(
    shared: &Arc<Mutex<DynamicExpertShared>>,
    budget: &SharedMemoryBudget,
    name: &str,
    bytes: u64,
) -> Result<(), String> {
    budget
        .reserve(name, bytes)
        .map_err(|error| format!("reserve external expert buffer {name}: {error}"))?;
    if let Ok(mut state) = lock_shared(shared) {
        state.stats.external_bytes_reserved_total = state
            .stats
            .external_bytes_reserved_total
            .saturating_add(bytes);
        state.stats.external_bytes_outstanding =
            state.stats.external_bytes_outstanding.saturating_add(bytes);
        state.stats.external_bytes_peak = state
            .stats
            .external_bytes_peak
            .max(state.stats.external_bytes_outstanding);
    }
    Ok(())
}

fn release_external_bytes(
    shared: &Arc<Mutex<DynamicExpertShared>>,
    budget: &SharedMemoryBudget,
    name: &str,
    bytes: u64,
) -> Result<(), String> {
    let released = budget
        .release(name)
        .map_err(|error| format!("release external expert buffer {name}: {error}"))?;
    if let Ok(mut state) = lock_shared(shared) {
        state.stats.external_bytes_released_total = state
            .stats
            .external_bytes_released_total
            .saturating_add(released);
        state.stats.external_bytes_outstanding = state
            .stats
            .external_bytes_outstanding
            .saturating_sub(released);
    }
    let _ = bytes;
    Ok(())
}

fn expected_binding_generation(
    execution: &StreamingExecution<'_>,
    binding_generation: &mut Option<u64>,
) -> Result<u64, String> {
    if let Some(generation) = *binding_generation {
        return Ok(generation);
    }
    let state = execution
        .state()
        .map_err(|error| format!("query streaming state binding generation: {error}"))?;
    *binding_generation = Some(state.model_binding_generation);
    Ok(state.model_binding_generation)
}

/// Unbind/unregister pending resources in reverse order. Resources whose
/// native cleanup or budget release fails are returned for retry instead of
/// being dropped with live charges.
fn cleanup_pending_resources(
    execution: &mut StreamingExecution<'_>,
    budget: &SharedMemoryBudget,
    shared: &Arc<Mutex<DynamicExpertShared>>,
    binding_generation: &mut Option<u64>,
    resources: &mut Vec<PendingDynamicResource>,
) -> (Vec<String>, Vec<PendingDynamicResource>) {
    let mut errors = Vec::new();
    let mut retained = Vec::new();
    while let Some(mut resource) = resources.pop() {
        if resource.unregistered {
            if let Err(error) = release_external_bytes(
                shared,
                budget,
                &resource.budget_name,
                resource.byte_size,
            ) {
                errors.push(error);
                retained.push(resource);
            }
            continue;
        }
        if resource.bound {
            let expected = match expected_binding_generation(execution, binding_generation) {
                Ok(expected) => expected,
                Err(error) => {
                    errors.push(error);
                    retained.push(resource);
                    continue;
                }
            };
            match execution.unbind_resource(
                StreamingResourceKind::Expert,
                resource.resource_id,
                resource.resource_generation,
                expected,
            ) {
                Ok(outcome) => {
                    *binding_generation = Some(outcome.binding_generation);
                    resource.bound = false;
                    if let Ok(mut state) = lock_shared(shared) {
                        state.stats.external_unbind_operations =
                            state.stats.external_unbind_operations.saturating_add(1);
                    }
                }
                Err(error) => {
                    errors.push(format!(
                        "unbind external resource {}: {error}",
                        resource.resource_id
                    ));
                    retained.push(resource);
                    continue;
                }
            }
        }
        let expected = match expected_binding_generation(execution, binding_generation) {
            Ok(expected) => expected,
            Err(error) => {
                errors.push(error);
                retained.push(resource);
                continue;
            }
        };
        match execution.unregister_resource(
            StreamingResourceKind::Expert,
            resource.resource_id,
            resource.resource_generation,
            expected,
        ) {
            Ok(outcome) => {
                *binding_generation = Some(outcome.binding_generation);
                if let Ok(mut state) = lock_shared(shared) {
                    state.stats.external_unregister_operations =
                        state.stats.external_unregister_operations.saturating_add(1);
                }
                resource.unregistered = true;
                if let Err(error) = release_external_bytes(
                    shared,
                    budget,
                    &resource.budget_name,
                    resource.byte_size,
                ) {
                    errors.push(error);
                    retained.push(resource);
                }
            }
            Err(error) => {
                errors.push(format!(
                    "unregister external resource {}: {error}",
                    resource.resource_id
                ));
                retained.push(resource);
            }
        }
    }
    retained.reverse();
    (errors, retained)
}

fn record_registered(shared: &Arc<Mutex<DynamicExpertShared>>) {
    if let Ok(mut state) = lock_shared(shared) {
        state.stats.external_resources_registered =
            state.stats.external_resources_registered.saturating_add(1);
    }
}

fn record_bind(shared: &Arc<Mutex<DynamicExpertShared>>, outcome: &StreamingBindOutcome) {
    if let Ok(mut state) = lock_shared(shared) {
        state.stats.external_bind_operations =
            state.stats.external_bind_operations.saturating_add(1);
        let _ = outcome;
    }
}

impl DynamicExpertHandler {
    fn retry_pending_cleanup(&mut self, execution: &mut StreamingExecution<'_>) {
        if self.pending_cleanup.is_empty() {
            return;
        }
        let mut pending = std::mem::take(&mut self.pending_cleanup);
        let (errors, retained) = cleanup_pending_resources(
            execution,
            &self.budget,
            &self.shared,
            &mut self.binding_generation,
            &mut pending,
        );
        self.pending_cleanup = retained;
        if !errors.is_empty() {
            record_release_failure(&self.shared, errors.join("; "));
        }
    }
}

impl StreamingExpertHandler for DynamicExpertHandler {
    fn on_expert_demand(
        &mut self,
        execution: &mut StreamingExecution<'_>,
        request: &ExpertDemandRequest,
    ) -> Result<u64, String> {
        self.retry_pending_cleanup(execution);
        let (injected, injected_after_bind, corrupt) = {
            let state = lock_shared(&self.shared)?;
            (
                state.injected_failure_layer == Some(request.layer),
                state.injected_failure_after_bind_layer == Some(request.layer),
                state.corrupt_layer == Some(request.layer),
            )
        };
        if injected {
            let message = format!(
                "injected RAMforge dynamic expert demand failure at layer {}",
                request.layer
            );
            record_failure(&self.shared, message.clone());
            return Err(message);
        }
        let demand = ExpertDemand::new(
            request.layer,
            request.unique_experts.clone(),
            DemandProvenance::NativeRoutingObservation,
        )
        .with_source(format!(
            "callback-scoped-dynamic-expert execution={} layer={} tokens={} selected={}",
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
                .begin_expert_window(&self.source, &self.budget, demand)
                .map(|token| (token, None))
        };
        let (token, completions) = match loaded {
            Ok(value) => value,
            Err(error) => {
                let message = format!(
                    "RAMforge dynamic expert cache window failed for layer {}: {error}",
                    request.layer
                );
                record_failure(&self.shared, message.clone());
                return Err(message);
            }
        };
        let window_id = token.window_id;
        let cache_window = token.report.clone();
        let mut pending: Vec<PendingDynamicResource> = Vec::new();
        let build_result = (|| -> Result<(), String> {
            for expert_id in &cache_window.experts {
                let segments = self
                    .manager
                    .resident_segments(&expert_id.weight_unit())
                    .map_err(|error| {
                        format!("read resident segments for expert {expert_id}: {error}")
                    })?
                    .ok_or_else(|| format!("resident segment missing for {expert_id}"))?;
                let mut seen_tensors = std::collections::BTreeSet::new();
                for segment in segments {
                    if !seen_tensors.insert(segment.tensor_name.clone()) {
                        return Err(format!(
                            "duplicate resident tensor segment {} for expert {expert_id}",
                            segment.tensor_name
                        ));
                    }
                    if segment.bytes == 0 || segment.data.len() as u64 != segment.bytes {
                        return Err(format!(
                            "resident segment {} for expert {expert_id} has inconsistent length {} vs {}",
                            segment.tensor_name,
                            segment.data.len(),
                            segment.bytes
                        ));
                    }
                    let resource_id = NEXT_DYNAMIC_RESOURCE_ID.fetch_add(1, Ordering::Relaxed);
                    let resource_generation = 1u64;
                    let byte_size = segment.bytes;
                    let budget_name = format!(
                        "streaming_expert:unit:expert:{}:{}:resource:{resource_id}",
                        request.layer, expert_id.expert
                    );
                    let len = usize::try_from(byte_size).map_err(|_| {
                        format!("external expert buffer size {byte_size} exceeds usize")
                    })?;
                    reserve_external_bytes(&self.shared, &self.budget, &budget_name, byte_size)?;
                    let mut buffer = match StreamingHostBuffer::zeroed(len) {
                        Ok(buffer) => buffer,
                        Err(error) => {
                            let _ = release_external_bytes(
                                &self.shared,
                                &self.budget,
                                &budget_name,
                                byte_size,
                            );
                            return Err(format!(
                                "allocate external expert buffer for {} expert {}: {error}",
                                segment.tensor_name, expert_id.expert
                            ));
                        }
                    };
                    if !corrupt {
                        buffer.as_mut_slice().copy_from_slice(&segment.data);
                    }
                    let observation = match execution.register_expert_buffer(
                        resource_id,
                        resource_generation,
                        &segment.tensor_name,
                        expert_id.expert,
                        buffer,
                    ) {
                        Ok(observation) => observation,
                        Err(error) => {
                            let _ = release_external_bytes(
                                &self.shared,
                                &self.budget,
                                &budget_name,
                                byte_size,
                            );
                            return Err(format!(
                                "register external expert {} expert {}: {error}",
                                segment.tensor_name, expert_id.expert
                            ));
                        }
                    };
                    pending.push(PendingDynamicResource {
                        resource_id,
                        resource_generation,
                        tensor_name: segment.tensor_name.clone(),
                        expert: expert_id.expert,
                        layer: request.layer,
                        byte_size,
                        budget_name,
                        bound: false,
                        unregistered: false,
                    });
                    record_registered(&self.shared);
                    if observation.kind != StreamingResourceKind::Expert
                        || observation.placement != StreamingPlacement::ExternalHost
                        || observation.byte_size != byte_size
                        || !observation.immutable
                    {
                        return Err(format!(
                            "registered external expert {} expert {} observation mismatch: kind={:?}, placement={:?}, bytes={}, immutable={}",
                            segment.tensor_name,
                            expert_id.expert,
                            observation.kind,
                            observation.placement,
                            observation.byte_size,
                            observation.immutable
                        ));
                    }
                    let expected_generation =
                        expected_binding_generation(execution, &mut self.binding_generation)?;
                    let outcome = execution
                        .bind_expert_resource(
                            resource_id,
                            resource_generation,
                            expected_generation,
                        )
                        .map_err(|error| {
                            format!(
                                "bind external expert {} expert {}: {error}",
                                segment.tensor_name, expert_id.expert
                            )
                        })?;
                    self.binding_generation = Some(outcome.binding_generation);
                    if let Some(resource) = pending.last_mut() {
                        resource.bound = true;
                    }
                    record_bind(&self.shared, &outcome);
                }
            }
            if injected_after_bind {
                return Err(format!(
                    "injected RAMforge dynamic expert failure after binding at layer {}",
                    request.layer
                ));
            }
            Ok(())
        })();
        if let Err(error) = build_result {
            let mut errors = vec![error];
            let (cleanup_errors, retained) = cleanup_pending_resources(
                execution,
                &self.budget,
                &self.shared,
                &mut self.binding_generation,
                &mut pending,
            );
            errors.extend(cleanup_errors);
            self.pending_cleanup.extend(retained);
            if let Err(cancel_error) = self.manager.cancel_expert_window(&self.budget, token) {
                errors.push(format!("rollback cache window {window_id}: {cancel_error}"));
            }
            let combined = errors.join("; ");
            record_failure(&self.shared, combined.clone());
            return Err(combined);
        }
        if self.active.contains_key(&window_id) {
            let mut errors = vec![format!("duplicate dynamic expert window id {window_id}")];
            let (cleanup_errors, retained) = cleanup_pending_resources(
                execution,
                &self.budget,
                &self.shared,
                &mut self.binding_generation,
                &mut pending,
            );
            errors.extend(cleanup_errors);
            self.pending_cleanup.extend(retained);
            if let Err(cancel_error) = self.manager.cancel_expert_window(&self.budget, token) {
                errors.push(format!("rollback cache window {window_id}: {cancel_error}"));
            }
            let combined = errors.join("; ");
            record_failure(&self.shared, combined.clone());
            return Err(combined);
        }
        // Update demand/cache stats only after both cache and external
        // registration/binding succeed.
        if let Ok(mut state) = lock_shared(&self.shared) {
            state.stats.demand_requests = state.stats.demand_requests.saturating_add(1);
            state.stats.demand_successes = state.stats.demand_successes.saturating_add(1);
            state.stats.experts_requested = state
                .stats
                .experts_requested
                .saturating_add(cache_window.experts.len() as u64);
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
            state.stats.active_windows = (self.active.len() as u64).saturating_add(1);
            state.stats.last_layer = Some(request.layer);
            state.stats.last_window_id = Some(window_id);
            state.stats.last_error = None;
            let _ = completions;
        }
        self.active.insert(
            window_id,
            ActiveDynamicWindow {
                token,
                unique_experts: request.unique_experts.clone(),
                selected_experts: request.selected_experts.clone(),
                n_expert_used: request.n_expert_used,
                n_tokens: request.n_tokens,
                resources: pending,
            },
        );
        Ok(window_id)
    }

    fn on_expert_release(
        &mut self,
        execution: &mut StreamingExecution<'_>,
        request: &ExpertReleaseRequest,
    ) -> Result<(), String> {
        self.retry_pending_cleanup(execution);
        let Some(mut active) = self.active.remove(&request.window_id) else {
            let message = format!(
                "RAMforge dynamic expert window {} is not active for layer {}",
                request.window_id, request.layer
            );
            record_release_failure(&self.shared, message.clone());
            return Err(message);
        };
        let window_report = active.token.report.clone();
        let layer_matches = active.token.layer == request.layer;
        let observations = execution
            .resources(Some(StreamingResourceKind::Expert))
            .map_err(|error| format!("query streaming resources: {error}"));
        let mut errors = Vec::new();
        if !layer_matches {
            errors.push(format!(
                "dynamic expert window {} layer mismatch: token {} request {}",
                request.window_id, active.token.layer, request.layer
            ));
        }
        let mut resource_reports = Vec::with_capacity(active.resources.len());
        let mut total_consume = 0u64;
        let mut copied_bytes = 0u64;
        // Report registered bytes even when native observation query fails.
        let external_bytes: u64 = active
            .resources
            .iter()
            .map(|resource| resource.byte_size)
            .fold(0u64, u64::saturating_add);
        match observations {
            Ok(observations) => {
                for resource in &mut active.resources {
                    let found = observations.iter().find(|observation| {
                        observation.resource_id == resource.resource_id
                            && observation.resource_generation == resource.resource_generation
                    });
                    let Some(observation) = found else {
                        errors.push(format!(
                            "resource {} for {} expert {} missing at release",
                            resource.resource_id, resource.tensor_name, resource.expert
                        ));
                        continue;
                    };
                    resource.bound = observation.bound;
                    if observation.kind != StreamingResourceKind::Expert
                        || observation.placement != StreamingPlacement::ExternalHost
                        || observation.tensor_name != resource.tensor_name
                        || observation.expert != Some(resource.expert)
                        || observation.layer != Some(resource.layer)
                        || observation.byte_size != resource.byte_size
                    {
                        errors.push(format!(
                            "resource {} identity/layout mismatch at release",
                            resource.resource_id
                        ));
                    }
                    if request.outcome == ExpertWindowOutcome::Completed
                        && observation.consume_count == 0
                    {
                        errors.push(format!(
                            "external resource {} {} expert {} was not natively consumed",
                            resource.resource_id, resource.tensor_name, resource.expert
                        ));
                    }
                    total_consume = total_consume.saturating_add(observation.consume_count);
                    copied_bytes = copied_bytes.saturating_add(observation.copied_bytes);
                    resource_reports.push(DynamicExpertResourceReport {
                        resource_id: observation.resource_id,
                        resource_generation: observation.resource_generation,
                        binding_generation: observation.binding_generation,
                        tensor_name: observation.tensor_name.clone(),
                        expert: observation.expert.unwrap_or(resource.expert),
                        layer: observation.layer.unwrap_or(resource.layer),
                        byte_size: observation.byte_size,
                        placement: match observation.placement {
                            StreamingPlacement::ExternalHost => "external_host",
                            StreamingPlacement::ExternalDevice => "external_device",
                            StreamingPlacement::ModelStorage => "model_storage",
                        }
                        .to_string(),
                        immutable: observation.immutable,
                        bound: observation.bound,
                        consume_count: observation.consume_count,
                        read_count: observation.read_count,
                        copied_bytes: observation.copied_bytes,
                    });
                }
            }
            Err(error) => errors.push(error),
        }
        let (cleanup_errors, retained) = cleanup_pending_resources(
            execution,
            &self.budget,
            &self.shared,
            &mut self.binding_generation,
            &mut active.resources,
        );
        errors.extend(cleanup_errors);
        self.pending_cleanup.extend(retained);
        let outcome_label = match request.outcome {
            ExpertWindowOutcome::Completed => "completed",
            ExpertWindowOutcome::Cancelled => "cancelled",
        };
        let cache_result = match request.outcome {
            ExpertWindowOutcome::Completed => self
                .manager
                .complete_expert_window(active.token)
                .map(|_| ())
                .map_err(|error| format!("complete cache window: {error}")),
            ExpertWindowOutcome::Cancelled => self
                .manager
                .cancel_expert_window(&self.budget, active.token)
                .map(|_| ())
                .map_err(|error| format!("cancel cache window: {error}")),
        };
        if let Err(error) = cache_result {
            errors.push(error);
        }
        let active_windows_after = self.active.len() as u64;
        let cleanup_ok = errors.is_empty();
        let report = DynamicExpertWindowReport {
            schema_version: DYNAMIC_EXPERT_SCHEMA_VERSION,
            window_id: request.window_id,
            layer: request.layer,
            outcome: outcome_label.to_string(),
            unique_experts: active.unique_experts,
            selected_experts: active.selected_experts,
            n_expert_used: active.n_expert_used,
            n_tokens: active.n_tokens,
            cache_window: window_report,
            resources: resource_reports,
            external_bytes,
            total_consume,
            copied_bytes,
            active_windows_after,
            cleanup_ok,
            error: (!errors.is_empty()).then(|| errors.join("; ")),
        };
        if let Ok(mut state) = lock_shared(&self.shared) {
            let stats = &mut state.stats;
            stats.native_consume_total = stats.native_consume_total.saturating_add(total_consume);
            stats.native_copied_bytes_total =
                stats.native_copied_bytes_total.saturating_add(copied_bytes);
            match request.outcome {
                ExpertWindowOutcome::Completed => {
                    stats.release_completed = stats.release_completed.saturating_add(1);
                }
                ExpertWindowOutcome::Cancelled => {
                    stats.release_cancelled = stats.release_cancelled.saturating_add(1);
                }
            }
            if !errors.is_empty() {
                stats.release_failures = stats.release_failures.saturating_add(1);
                stats.last_error = Some(errors.join("; "));
            } else {
                stats.last_error = None;
            }
            stats.active_windows = active_windows_after;
            stats.last_layer = Some(request.layer);
            stats.last_window_id = Some(request.window_id);
            while state.windows.len() >= MAX_DYNAMIC_WINDOW_REPORTS {
                state.windows.pop_front();
            }
            state.windows.push_back(report);
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors.join("; "))
        }
    }
}

impl Drop for DynamicExpertHandler {
    fn drop(&mut self) {
        // Native unregister/unbind requires a streaming execution handle; in
        // Drop keep budget charges fail-closed and report every unreconciled
        // resource/window instead of discarding metadata.
        let active = std::mem::take(&mut self.active);
        let pending_cleanup = std::mem::take(&mut self.pending_cleanup);
        let mut unreconciled_resources = pending_cleanup.len() as u64;
        let mut cancelled = 0u64;
        let mut cancel_failures = 0u64;
        for (_, window) in active {
            unreconciled_resources = unreconciled_resources
                .saturating_add(window.resources.len() as u64);
            if self
                .manager
                .cancel_expert_window(&self.budget, window.token)
                .is_ok()
            {
                cancelled = cancelled.saturating_add(1);
            } else {
                cancel_failures = cancel_failures.saturating_add(1);
            }
        }
        if cancelled > 0 || unreconciled_resources > 0 || cancel_failures > 0 {
            if let Ok(mut state) = lock_shared(&self.shared) {
                state.stats.dropped_active_windows =
                    state.stats.dropped_active_windows.saturating_add(cancelled);
                state.stats.active_windows = 0;
                state.stats.last_error = Some(format!(
                    "dynamic expert handler dropped with active_windows={cancelled}, unreconciled_resources={unreconciled_resources}, pending_cleanup={}, cancellation_failures={cancel_failures}; external host budget charges retained fail-closed until native cleanup is verified",
                    pending_cleanup.len()
                ));
            }
        }
    }
}

/// RAMforge-owned bridge for callback-scoped R11.8 CPU dynamic expert
/// execution. It owns the host cache/source/shared budget and bounded
/// observation/counter state; forgeCORE owns native resources and consumption.
pub struct DynamicExpertBridge {
    manager: Arc<ExpertCacheManager>,
    source: Arc<GgufDataSource>,
    budget: Arc<SharedMemoryBudget>,
    shared: Arc<Mutex<DynamicExpertShared>>,
}

impl DynamicExpertBridge {
    pub fn new(
        model_path: impl AsRef<Path>,
        cache_config: ExpertCacheConfig,
        budget_bytes: u64,
    ) -> Result<Self, DynamicExpertError> {
        let budget = Arc::new(SharedMemoryBudget::new(budget_bytes)?);
        Self::new_with_budget(model_path, cache_config, budget)
    }

    pub fn new_with_budget(
        model_path: impl AsRef<Path>,
        cache_config: ExpertCacheConfig,
        budget: Arc<SharedMemoryBudget>,
    ) -> Result<Self, DynamicExpertError> {
        cache_config.validate()?;
        let source = Arc::new(GgufDataSource::open(model_path)?);
        let manager = Arc::new(ExpertCacheManager::new(source.model(), cache_config)?);
        Self::from_parts(manager, source, budget)
    }

    pub fn new_async_with_budget(
        model_path: impl AsRef<Path>,
        cache_config: ExpertCacheConfig,
        async_config: AsyncStreamingConfig,
        budget: Arc<SharedMemoryBudget>,
    ) -> Result<Self, DynamicExpertError> {
        cache_config.validate()?;
        async_config.validate().map_err(|error| {
            DynamicExpertError::Invalid(format!("invalid async streaming config: {error}"))
        })?;
        let source = Arc::new(GgufDataSource::open(model_path)?);
        let manager = Arc::new(ExpertCacheManager::new_async(
            source.model(),
            cache_config,
            async_config,
            Arc::clone(&budget),
            Arc::clone(&source),
        )?);
        Self::from_parts(manager, source, budget)
    }

    pub fn from_parts(
        manager: Arc<ExpertCacheManager>,
        source: Arc<GgufDataSource>,
        budget: Arc<SharedMemoryBudget>,
    ) -> Result<Self, DynamicExpertError> {
        let expected = manager.catalog().model_id.clone();
        let actual = expert_model_id(source.model());
        if expected != actual {
            return Err(DynamicExpertError::ModelMismatch(format!(
                "catalog={expected}, source={actual}"
            )));
        }
        Ok(Self {
            manager,
            source,
            budget,
            shared: Arc::new(Mutex::new(DynamicExpertShared::default())),
        })
    }

    pub fn manager(&self) -> &Arc<ExpertCacheManager> {
        &self.manager
    }

    pub fn source(&self) -> &Arc<GgufDataSource> {
        &self.source
    }

    pub fn budget(&self) -> &Arc<SharedMemoryBudget> {
        &self.budget
    }

    pub fn has_async_runtime(&self) -> bool {
        self.manager.has_async_runtime()
    }

    pub fn async_streaming_stats(&self) -> Option<AsyncStreamingStats> {
        self.manager.async_runtime_stats().ok().flatten()
    }

    pub fn stats(&self) -> DynamicExpertStats {
        self.shared
            .lock()
            .map(|state| state.stats.clone())
            .unwrap_or_default()
    }

    pub fn windows(&self) -> Vec<DynamicExpertWindowReport> {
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

    pub fn set_injected_demand_failure(
        &self,
        layer: Option<u32>,
    ) -> Result<(), DynamicExpertError> {
        let mut state = self
            .shared
            .lock()
            .map_err(|_| DynamicExpertError::StatePoisoned)?;
        state.injected_failure_layer = layer;
        state.stats.injected_failure_layer = layer;
        Ok(())
    }

    pub fn set_injected_demand_failure_after_bind(
        &self,
        layer: Option<u32>,
    ) -> Result<(), DynamicExpertError> {
        let mut state = self
            .shared
            .lock()
            .map_err(|_| DynamicExpertError::StatePoisoned)?;
        state.injected_failure_after_bind_layer = layer;
        state.stats.injected_failure_after_bind_layer = layer;
        Ok(())
    }

    pub fn set_corrupt_layer(&self, layer: Option<u32>) -> Result<(), DynamicExpertError> {
        let mut state = self
            .shared
            .lock()
            .map_err(|_| DynamicExpertError::StatePoisoned)?;
        state.corrupt_layer = layer;
        state.stats.corrupt_layer = layer;
        Ok(())
    }

    pub fn handler(&self) -> Box<dyn StreamingExpertHandler> {
        Box::new(DynamicExpertHandler {
            manager: Arc::clone(&self.manager),
            source: Arc::clone(&self.source),
            budget: Arc::clone(&self.budget),
            shared: Arc::clone(&self.shared),
            active: HashMap::new(),
            binding_generation: None,
            pending_cleanup: Vec::new(),
        })
    }

    pub fn snapshot(&self) -> Result<DynamicExpertBridgeSnapshot, DynamicExpertError> {
        let state = self
            .shared
            .lock()
            .map_err(|_| DynamicExpertError::StatePoisoned)?;
        Ok(DynamicExpertBridgeSnapshot {
            schema_version: DYNAMIC_EXPERT_SCHEMA_VERSION,
            stats: state.stats.clone(),
            windows: state.windows.iter().cloned().collect(),
            budget: self.budget.snapshot()?,
        })
    }

    pub fn close(&self) -> Result<ExpertCacheCloseReport, DynamicExpertError> {
        Ok(self.manager.close(&self.budget)?)
    }
}

/// Verify that a bridge's cached model identity matches the loaded native
/// model before installing its demand handler.
pub fn verify_dynamic_bridge_model(
    bridge: &DynamicExpertBridge,
    model: &ForgeCoreModel,
) -> Result<(), DynamicExpertError> {
    let source = GgufDataSource::open(model.path())?;
    let actual = expert_model_id(source.model());
    let expected = bridge.manager.catalog().model_id.clone();
    if actual != expected {
        return Err(DynamicExpertError::ModelMismatch(format!(
            "bridge catalog={expected}, forge-core model={actual}"
        )));
    }
    Ok(())
}

/// Convenience constructor matching RAMforge's existing expert-boundary API.
pub fn open_dynamic_expert_bridge(
    model_path: impl AsRef<Path>,
    cache_config: ExpertCacheConfig,
    budget_bytes: u64,
) -> Result<DynamicExpertBridge, DynamicExpertError> {
    DynamicExpertBridge::new(model_path, cache_config, budget_bytes)
}
