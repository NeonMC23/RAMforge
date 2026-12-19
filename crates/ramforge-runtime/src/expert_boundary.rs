//! RAMforge ↔ ForgeCore native expert boundary bridge.
//!
//! Connects actual pre-layer native routed-expert demand to the existing
//! R11.2 host-RAM [`ExpertCacheManager`] windows, and binds selected resident
//! expert slices into ForgeCore's native host-slab static placement API.
//!
//! Truthfulness boundaries:
//! - Demand windows are driven only by actual native top-k ids delivered by
//!   ForgeCore after the layer's top-k node completed.
//! - RAMforge loads/pins resident host bytes. ForgeCore copies validated slices
//!   into native-owned aligned host slabs; those slab bytes are reported
//!   separately and are not silently claimed as RAMforge budget usage or GPU
//!   residency.
//! - No VRAM/device expert tier, dynamic device transfer, or within-layer
//!   prefetch benefit is claimed. Explicit caller-supplied prefetch hints may
//!   use the existing R11.2 prefetch policy.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use forge_core::{
    ExpertDemandHandler, ExpertDemandRequest, ExpertReleaseRequest, ExpertSlice,
    ExpertWindowOutcome,
};
use ramforge_core::{DataSourceError, GgufDataSource};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::async_streaming::{AsyncStreamingConfig, AsyncStreamingStats};
use crate::expert_cache::{
    expert_model_id, DemandProvenance, ExpertCacheConfig, ExpertCacheError, ExpertCacheManager,
    ExpertCacheStats, ExpertDemand, ExpertWindowCompletion, ExpertWindowReport, ExpertWindowToken,
    PrefetchRunReport,
};
use crate::forgecore::{ForgeCoreAdapterError, ForgeCoreModel, ForgeCoreSession};
use crate::shared_budget::{SharedBudgetError, SharedBudgetSnapshot, SharedMemoryBudget};

pub const EXPERT_BOUNDARY_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Error)]
pub enum ExpertBoundaryError {
    #[error(transparent)]
    DataSource(#[from] DataSourceError),
    #[error(transparent)]
    Cache(#[from] ExpertCacheError),
    #[error(transparent)]
    Budget(#[from] SharedBudgetError),
    #[error(transparent)]
    ForgeCore(#[from] ForgeCoreAdapterError),
    #[error("invalid expert boundary request: {0}")]
    Invalid(String),
    #[error("expert boundary model mismatch: {0}")]
    ModelMismatch(String),
    #[error("resident segment missing for {0}")]
    MissingResidentSegment(String),
}

/// Observable outcomes of the native-demand-to-RAMforge bridge.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertBoundaryStats {
    pub demand_requests: u64,
    pub demand_successes: u64,
    pub demand_failures: u64,
    pub release_completed: u64,
    pub release_cancelled: u64,
    pub release_failures: u64,
    pub active_windows: u64,
    pub experts_requested: u64,
    pub hits: u64,
    pub misses: u64,
    pub bytes_requested: u64,
    pub bytes_loaded: u64,
    pub physical_bytes_read: u64,
    pub evictions: u64,
    pub evicted_bytes: u64,
    pub rolled_back_bytes: u64,
    #[serde(default)]
    pub async_demand_windows: u64,
    #[serde(default)]
    pub async_requests: u64,
    #[serde(default)]
    pub async_joined_requests: u64,
    #[serde(default)]
    pub async_load_ns_total: u64,
    pub last_error: Option<String>,
    pub injected_failure_layer: Option<u32>,
}

/// One native binding reported after static placement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StaticExpertBinding {
    pub tensor_name: String,
    pub expert: u32,
    pub bytes: u64,
    pub binding_generation: u64,
    pub effective_placement: String,
    pub consume_count: u64,
}

/// Evidence for one static selected-expert placement operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StaticExpertPlacementReport {
    pub schema_version: u32,
    pub model_id: String,
    pub layer: u32,
    pub experts: Vec<u32>,
    pub bindings: Vec<StaticExpertBinding>,
    pub native_binding_generation: u64,
    pub native_copied_bytes: u64,
    pub native_slab_bytes: u64,
    pub window: ExpertWindowReport,
    pub completion: ExpertWindowCompletion,
    pub cache_stats_after: ExpertCacheStats,
    pub budget_after: SharedBudgetSnapshot,
    pub notes: Vec<String>,
}

struct SharedBridgeState {
    stats: ExpertBoundaryStats,
}

struct BridgeHandler {
    manager: Arc<ExpertCacheManager>,
    source: Arc<GgufDataSource>,
    budget: Arc<SharedMemoryBudget>,
    shared: Arc<Mutex<SharedBridgeState>>,
    active: HashMap<u64, ExpertWindowToken>,
}

fn record_failure(shared: &Arc<Mutex<SharedBridgeState>>, message: String) {
    if let Ok(mut state) = shared.lock() {
        state.stats.demand_failures = state.stats.demand_failures.saturating_add(1);
        state.stats.last_error = Some(message);
    }
}

impl ExpertDemandHandler for BridgeHandler {
    fn on_expert_demand(&mut self, request: &ExpertDemandRequest) -> Result<u64, String> {
        let injected = self
            .shared
            .lock()
            .ok()
            .and_then(|state| state.stats.injected_failure_layer);
        if injected == Some(request.layer) {
            let message = format!(
                "injected RAMforge expert boundary failure at layer {}",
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
            "native-expert-boundary execution={} layer={} tokens={} selected={}",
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
        match loaded {
            Ok((token, completions)) => {
                let window_id = token.window_id;
                let report = token.report.clone();
                self.active.insert(window_id, token);
                if let Ok(mut state) = self.shared.lock() {
                    let stats = &mut state.stats;
                    stats.demand_requests = stats.demand_requests.saturating_add(1);
                    stats.demand_successes = stats.demand_successes.saturating_add(1);
                    stats.experts_requested = stats
                        .experts_requested
                        .saturating_add(report.experts.len() as u64);
                    stats.hits = stats.hits.saturating_add(report.hits);
                    stats.misses = stats.misses.saturating_add(report.misses);
                    stats.bytes_requested =
                        stats.bytes_requested.saturating_add(report.bytes_requested);
                    stats.bytes_loaded = stats.bytes_loaded.saturating_add(report.bytes_loaded);
                    stats.physical_bytes_read = stats
                        .physical_bytes_read
                        .saturating_add(report.physical_bytes_read);
                    stats.evictions = stats
                        .evictions
                        .saturating_add(report.evicted_units.len() as u64);
                    let evicted_bytes: u64 = report
                        .evicted_units
                        .iter()
                        .filter_map(|expert| {
                            self.manager
                                .catalog()
                                .layer(expert.layer)
                                .map(|layer| layer.expert_bytes)
                        })
                        .sum();
                    stats.evicted_bytes = stats.evicted_bytes.saturating_add(evicted_bytes);
                    if let Some(completions) = completions.as_ref() {
                        stats.async_demand_windows = stats.async_demand_windows.saturating_add(1);
                        stats.async_requests = stats
                            .async_requests
                            .saturating_add(completions.len() as u64);
                        stats.async_joined_requests = stats.async_joined_requests.saturating_add(
                            completions
                                .iter()
                                .filter(|completion| completion.joined_existing)
                                .count() as u64,
                        );
                        stats.async_load_ns_total = stats.async_load_ns_total.saturating_add(
                            completions
                                .iter()
                                .fold(0u64, |total, completion| {
                                    total.saturating_add(completion.load_ns)
                                }),
                        );
                    }
                    stats.active_windows = self.active.len() as u64;
                    stats.last_error = None;
                }
                Ok(window_id)
            }
            Err(error) => {
                let message = format!(
                    "RAMforge expert window failed for layer {}: {error}",
                    request.layer
                );
                record_failure(&self.shared, message.clone());
                Err(message)
            }
        }
    }

    fn on_expert_release(&mut self, request: &ExpertReleaseRequest) -> Result<(), String> {
        let Some(token) = self.active.remove(&request.window_id) else {
            let message = format!(
                "RAMforge expert window {} is not active for layer {}",
                request.window_id, request.layer
            );
            if let Ok(mut state) = self.shared.lock() {
                state.stats.release_failures = state.stats.release_failures.saturating_add(1);
                state.stats.active_windows = self.active.len() as u64;
                state.stats.last_error = Some(message.clone());
            }
            return Err(message);
        };
        if token.layer != request.layer {
            let message = format!(
                "RAMforge expert window {} layer mismatch: token {} request {}",
                request.window_id, token.layer, request.layer
            );
            // The window was already consumed or cancelled by native; put the
            // token back only long enough to cancel it cleanly.
            let _ = self.manager.cancel_expert_window(&self.budget, token);
            if let Ok(mut state) = self.shared.lock() {
                state.stats.release_failures = state.stats.release_failures.saturating_add(1);
                state.stats.active_windows = self.active.len() as u64;
                state.stats.last_error = Some(message.clone());
            }
            return Err(message);
        }
        let result = match request.outcome {
            ExpertWindowOutcome::Completed => self.manager.complete_expert_window(token),
            ExpertWindowOutcome::Cancelled => {
                self.manager.cancel_expert_window(&self.budget, token)
            }
        };
        match result {
            Ok(completion) => {
                if let Ok(mut state) = self.shared.lock() {
                    let stats = &mut state.stats;
                    match request.outcome {
                        ExpertWindowOutcome::Completed => {
                            stats.release_completed = stats.release_completed.saturating_add(1);
                        }
                        ExpertWindowOutcome::Cancelled => {
                            stats.release_cancelled = stats.release_cancelled.saturating_add(1);
                        }
                    }
                    stats.rolled_back_bytes = stats
                        .rolled_back_bytes
                        .saturating_add(completion.rolled_back_bytes);
                    stats.active_windows = self.active.len() as u64;
                    stats.last_error = None;
                }
                Ok(())
            }
            Err(error) => {
                let message = format!(
                    "RAMforge expert window release failed for layer {} window {}: {error}",
                    request.layer, request.window_id
                );
                if let Ok(mut state) = self.shared.lock() {
                    state.stats.release_failures = state.stats.release_failures.saturating_add(1);
                    state.stats.active_windows = self.active.len() as u64;
                    state.stats.last_error = Some(message.clone());
                }
                Err(message)
            }
        }
    }
}

impl Drop for BridgeHandler {
    fn drop(&mut self) {
        let active = std::mem::take(&mut self.active);
        let mut cancelled = 0u64;
        for (_, token) in active {
            if self
                .manager
                .cancel_expert_window(&self.budget, token)
                .is_ok()
            {
                cancelled = cancelled.saturating_add(1);
            }
        }
        if cancelled > 0 {
            if let Ok(mut state) = self.shared.lock() {
                state.stats.release_cancelled =
                    state.stats.release_cancelled.saturating_add(cancelled);
                state.stats.active_windows = 0;
            }
        }
    }
}

/// Bridge owning one host expert cache, source, and shared budget.
pub struct ExpertBoundaryBridge {
    manager: Arc<ExpertCacheManager>,
    source: Arc<GgufDataSource>,
    budget: Arc<SharedMemoryBudget>,
    shared: Arc<Mutex<SharedBridgeState>>,
}

impl ExpertBoundaryBridge {
    /// Open a model source and create a host expert cache/manager plus shared
    /// budget for the R11.3 boundary integration.
    pub fn new(
        model_path: impl AsRef<Path>,
        cache_config: ExpertCacheConfig,
        budget_bytes: u64,
    ) -> Result<Self, ExpertBoundaryError> {
        let budget = Arc::new(SharedMemoryBudget::new(budget_bytes)?);
        Self::new_with_budget(model_path, cache_config, budget)
    }

    /// Open a model source and create a synchronous host expert cache using a
    /// caller-owned shared budget (for coordination with other runtime tiers).
    pub fn new_with_budget(
        model_path: impl AsRef<Path>,
        cache_config: ExpertCacheConfig,
        budget: Arc<SharedMemoryBudget>,
    ) -> Result<Self, ExpertBoundaryError> {
        let source = Arc::new(GgufDataSource::open(model_path)?);
        let manager = Arc::new(ExpertCacheManager::new(source.model(), cache_config)?);
        Self::from_parts(manager, source, budget)
    }

    /// Open a model source and create an asynchronous host expert cache using
    /// the R11.3 bounded runtime and a caller-owned shared budget.
    pub fn new_async_with_budget(
        model_path: impl AsRef<Path>,
        cache_config: ExpertCacheConfig,
        async_config: AsyncStreamingConfig,
        budget: Arc<SharedMemoryBudget>,
    ) -> Result<Self, ExpertBoundaryError> {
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

    /// Build from already-owned components, verifying model identity.
    pub fn from_parts(
        manager: Arc<ExpertCacheManager>,
        source: Arc<GgufDataSource>,
        budget: Arc<SharedMemoryBudget>,
    ) -> Result<Self, ExpertBoundaryError> {
        let expected = manager.catalog().model_id.clone();
        let actual = expert_model_id(source.model());
        if expected != actual {
            return Err(ExpertBoundaryError::ModelMismatch(format!(
                "catalog={expected}, source={actual}"
            )));
        }
        Ok(Self {
            manager,
            source,
            budget,
            shared: Arc::new(Mutex::new(SharedBridgeState {
                stats: ExpertBoundaryStats::default(),
            })),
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

    pub fn stats(&self) -> ExpertBoundaryStats {
        self.shared
            .lock()
            .map(|state| state.stats.clone())
            .unwrap_or_default()
    }

    /// Latest R11.3 asynchronous runtime statistics when this bridge owns an
    /// async expert cache.
    pub fn async_streaming_stats(&self) -> Option<AsyncStreamingStats> {
        self.manager
            .async_runtime_stats()
            .ok()
            .flatten()
    }

    pub fn has_async_runtime(&self) -> bool {
        self.manager.has_async_runtime()
    }

    /// Test/fault-injection hook: make the next demand at `layer` fail
    /// cleanly before loading experts.
    pub fn set_injected_demand_failure(
        &self,
        layer: Option<u32>,
    ) -> Result<(), ExpertBoundaryError> {
        let mut state = self.shared.lock().map_err(|_| {
            ExpertBoundaryError::Invalid("expert boundary state poisoned".to_string())
        })?;
        state.stats.injected_failure_layer = layer;
        Ok(())
    }

    /// Create a fresh ForgeCore demand handler backed by this bridge. The
    /// handler owns its active-window tokens; dropping it cancels any leftover
    /// windows through the shared budget.
    pub fn handler(&self) -> Box<dyn ExpertDemandHandler> {
        Box::new(BridgeHandler {
            manager: Arc::clone(&self.manager),
            source: Arc::clone(&self.source),
            budget: Arc::clone(&self.budget),
            shared: Arc::clone(&self.shared),
            active: HashMap::new(),
        })
    }

    /// Load/pin selected experts through the existing manager window boundary
    /// and bind their resident slices into the ForgeCore context's static host
    /// slabs. The window is completed only after the native bind succeeds; a
    /// bind failure cancels/rolls back the window.
    pub fn bind_static_experts(
        &self,
        session: &ForgeCoreSession,
        layer: u32,
        experts: &[u32],
    ) -> Result<StaticExpertPlacementReport, ExpertBoundaryError> {
        let catalog = self.manager.catalog();
        let layer_catalog = catalog.layer(layer).ok_or_else(|| {
            ExpertBoundaryError::Invalid(format!(
                "layer {layer} is not a routed-expert layer in this model"
            ))
        })?;
        let mut unique = experts.to_vec();
        for &expert in &unique {
            if expert >= layer_catalog.expert_count {
                return Err(ExpertBoundaryError::Invalid(format!(
                    "expert {expert} is outside 0..{} for layer {layer}",
                    layer_catalog.expert_count
                )));
            }
        }
        unique.sort_unstable();
        unique.dedup();
        if unique.is_empty() {
            return Err(ExpertBoundaryError::Invalid(
                "static expert placement requires at least one expert".to_string(),
            ));
        }

        let demand = ExpertDemand::new(layer, unique.clone(), DemandProvenance::CallerSupplied)
            .with_source(format!(
                "static-expert-placement layer={layer} experts={}",
                unique.len()
            ));
        let token = self
            .manager
            .begin_expert_window(&self.source, &self.budget, demand)?;
        let window_report = token.report.clone();
        let expected_generation = match session.model().expert_info() {
            Ok(info) => info.binding_generation,
            Err(error) => {
                if let Err(cancel_error) = self.manager.cancel_expert_window(&self.budget, token) {
                    return Err(ExpertBoundaryError::Invalid(format!(
                        "query native expert binding generation failed: {error}; rollback cache window failed: {cancel_error}"
                    )));
                }
                return Err(error.into());
            }
        };

        let window_experts = token.report.experts.clone();
        let mut owned: Vec<(String, Vec<u8>, u32)> = Vec::new();
        for expert_id in &window_experts {
            let segments = match self.manager.resident_segments(&expert_id.weight_unit()) {
                Ok(Some(segments)) => segments,
                Ok(None) => {
                    if let Err(cancel_error) =
                        self.manager.cancel_expert_window(&self.budget, token)
                    {
                        return Err(ExpertBoundaryError::Invalid(format!(
                            "resident segment missing for {expert_id}; rollback cache window failed: {cancel_error}"
                        )));
                    }
                    return Err(ExpertBoundaryError::MissingResidentSegment(
                        expert_id.to_string(),
                    ));
                }
                Err(error) => {
                    if let Err(cancel_error) =
                        self.manager.cancel_expert_window(&self.budget, token)
                    {
                        return Err(ExpertBoundaryError::Invalid(format!(
                            "read resident segments for expert {expert_id} failed: {error}; rollback cache window failed: {cancel_error}"
                        )));
                    }
                    return Err(error.into());
                }
            };
            for segment in segments {
                owned.push((segment.tensor_name, segment.data, expert_id.expert));
            }
        }
        let slices: Vec<ExpertSlice<'_>> = owned
            .iter()
            .map(|(name, data, expert)| ExpertSlice {
                tensor_name: name.as_str(),
                expert: *expert,
                data: data.as_slice(),
            })
            .collect();
        let bind_outcome = match session.bind_expert_slices(expected_generation, &slices) {
            Ok(outcome) => outcome,
            Err(error) => {
                // Release pins and roll back newly loaded experts on failure.
                if let Err(cancel_error) =
                    self.manager.cancel_expert_window(&self.budget, token)
                {
                    return Err(ExpertBoundaryError::Invalid(format!(
                        "native bind failed: {error}; rollback cache window failed: {cancel_error}"
                    )));
                }
                return Err(error.into());
            }
        };
        let completion = match self.manager.complete_expert_window(token) {
            Ok(completion) => completion,
            Err(error) => {
                return Err(ExpertBoundaryError::Invalid(format!(
                    "complete static expert cache window failed: {error}"
                )));
            }
        };
        let _ = completion;
        let all_bindings = session.expert_bindings()?;
        let bindings: Vec<StaticExpertBinding> = all_bindings
            .into_iter()
            .filter(|binding| binding.layer == layer && unique.contains(&binding.expert))
            .map(|binding| StaticExpertBinding {
                tensor_name: binding.tensor_name,
                expert: binding.expert,
                bytes: binding.bytes,
                binding_generation: binding.binding_generation,
                effective_placement: match binding.effective_placement {
                    forge_core::ExpertPlacement::HostBoundSlab => "host-bound-slab".to_string(),
                    forge_core::ExpertPlacement::ModelStorage => "model-storage".to_string(),
                },
                consume_count: binding.consume_count,
            })
            .collect();
        let native_slab_bytes = bindings.iter().map(|binding| binding.bytes).sum();
        let cache_stats_after = self.manager.stats()?;
        let budget_after = self.budget.snapshot()?;
        Ok(StaticExpertPlacementReport {
            schema_version: EXPERT_BOUNDARY_SCHEMA_VERSION,
            model_id: catalog.model_id.clone(),
            layer,
            experts: unique,
            bindings,
            native_binding_generation: bind_outcome.binding_generation,
            native_copied_bytes: bind_outcome.copied_bytes,
            native_slab_bytes,
            window: window_report,
            completion,
            cache_stats_after,
            budget_after,
            notes: vec![
                "actual selected slices were loaded through the R11.2 host expert cache and copied into native-owned aligned host slabs".to_string(),
                "native_slab_bytes are owned by ForgeCore/native and are separate from the RAMforge SharedMemoryBudget snapshot".to_string(),
                "bindings are static host placement only; no GPU/VRAM residency or transfer is claimed".to_string(),
            ],
        })
    }

    /// Caller-supplied explicit future hints may drive the bounded R11.2
    /// prefetch pass. No predicted routing is invented here; prefetch benefit
    /// still requires lead time outside the synchronous layer boundary.
    pub fn prefetch_explicit(
        &self,
        future_hints: &[ExpertDemand],
        cancel: Option<&AtomicBool>,
    ) -> Result<PrefetchRunReport, ExpertBoundaryError> {
        Ok(self
            .manager
            .prefetch(&self.source, &self.budget, future_hints, cancel)?)
    }

    /// Close the manager and return its final report (host cache/budget cleanup).
    pub fn close(
        &self,
    ) -> Result<crate::expert_cache::ExpertCacheCloseReport, ExpertBoundaryError> {
        Ok(self.manager.close(&self.budget)?)
    }
}

/// Convenience: initialize the R11.3 bridge for a model path with the default
/// ExpertCacheConfig and a caller budget. Kept explicit; no policy is hidden.
pub fn open_expert_boundary(
    model_path: impl AsRef<Path>,
    cache_config: ExpertCacheConfig,
    budget_bytes: u64,
) -> Result<ExpertBoundaryBridge, ExpertBoundaryError> {
    ExpertBoundaryBridge::new(model_path, cache_config, budget_bytes)
}

/// Convenience helper to check that a ForgeCore model matches the manager's
/// model identity before installing a handler.
pub fn verify_bridge_model(
    bridge: &ExpertBoundaryBridge,
    model: &ForgeCoreModel,
) -> Result<(), ExpertBoundaryError> {
    let path = model.path();
    let source = GgufDataSource::open(path)?;
    let actual = expert_model_id(source.model());
    let expected = bridge.manager.catalog().model_id.clone();
    if actual != expected {
        return Err(ExpertBoundaryError::ModelMismatch(format!(
            "bridge catalog={expected}, forge-core model={actual}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expert_cache::PrefetchConfig;
    use crate::weight_streaming::WeightStreamingConfig;
    use ramforge_core::model::align_offset;
    use std::io::Write;
    use tempfile::NamedTempFile;

    fn write_string(buffer: &mut Vec<u8>, value: &str) {
        buffer
            .write_all(&(value.len() as u64).to_le_bytes())
            .unwrap();
        buffer.write_all(value.as_bytes()).unwrap();
    }

    fn write_u32(buffer: &mut Vec<u8>, value: u32) {
        buffer.write_all(&value.to_le_bytes()).unwrap();
    }

    fn write_u64(buffer: &mut Vec<u8>, value: u64) {
        buffer.write_all(&value.to_le_bytes()).unwrap();
    }

    fn write_kv_string(buffer: &mut Vec<u8>, key: &str, value: &str) {
        write_string(buffer, key);
        write_u32(buffer, 8);
        write_string(buffer, value);
    }

    fn write_kv_u32(buffer: &mut Vec<u8>, key: &str, value: u32) {
        write_string(buffer, key);
        write_u32(buffer, 4);
        write_u32(buffer, value);
    }

    fn make_expert_model() -> NamedTempFile {
        let tensors: Vec<(&str, Vec<u64>, u64)> = vec![
            ("token_embd.weight", vec![4], 0),
            ("blk.1.ffn_gate_exps.weight", vec![2, 2, 4], 128),
            ("blk.1.ffn_down_exps.weight", vec![2, 2, 4], 70 * 1024 + 256),
        ];
        let payload: Vec<u8> = (0..(72 * 1024u32))
            .map(|index| ((index * 5 + 3) & 0xff) as u8)
            .collect();
        let mut buffer = Vec::new();
        buffer.extend_from_slice(b"GGUF");
        write_u32(&mut buffer, 3);
        write_u64(&mut buffer, tensors.len() as u64);
        write_u64(&mut buffer, 4);
        write_kv_string(&mut buffer, "general.architecture", "deepseek2");
        write_kv_u32(&mut buffer, "deepseek2.expert_count", 4);
        write_kv_u32(&mut buffer, "deepseek2.expert_used_count", 2);
        write_kv_u32(&mut buffer, "deepseek2.block_count", 2);
        for (name, dimensions, offset) in &tensors {
            write_string(&mut buffer, name);
            write_u32(&mut buffer, dimensions.len() as u32);
            for dimension in dimensions {
                write_u64(&mut buffer, *dimension);
            }
            write_u32(&mut buffer, 0); // F32
            write_u64(&mut buffer, *offset);
        }
        let position = buffer.len() as u64;
        let aligned = align_offset(position, 32);
        buffer.extend(vec![0u8; (aligned - position) as usize]);
        buffer.extend_from_slice(&payload);
        let mut file = NamedTempFile::new().unwrap();
        file.write_all(&buffer).unwrap();
        file.flush().unwrap();
        file
    }

    fn config() -> ExpertCacheConfig {
        ExpertCacheConfig {
            weight: WeightStreamingConfig {
                resident_capacity_bytes: 128,
                staging_bytes: 16,
            },
            prefetch: PrefetchConfig::demand_only(),
        }
    }

    fn demand(layer: u32, experts: Vec<u32>) -> ExpertDemandRequest {
        ExpertDemandRequest {
            execution_generation: 1,
            layer,
            selected_experts: experts.clone(),
            unique_experts: experts,
            n_expert_used: 2,
            n_tokens: 1,
        }
    }

    fn release(layer: u32, window_id: u64, outcome: ExpertWindowOutcome) -> ExpertReleaseRequest {
        ExpertReleaseRequest {
            execution_generation: 1,
            layer,
            window_id,
            outcome,
        }
    }

    #[test]
    fn handler_bridge_demand_release_reuse_failure_and_cancel_cleanup() {
        let file = make_expert_model();
        let bridge = ExpertBoundaryBridge::new(file.path(), config(), 1_024).unwrap();
        let mut handler = bridge.handler();

        let window_a = handler
            .on_expert_demand(&demand(1, vec![0, 1]))
            .expect("demand window A");
        let stats = bridge.stats();
        assert_eq!(stats.demand_requests, 1);
        assert_eq!(stats.demand_successes, 1);
        assert_eq!(stats.misses, 2);
        assert_eq!(stats.hits, 0);
        assert_eq!(stats.bytes_loaded, 64);
        assert_eq!(stats.active_windows, 1);
        assert_eq!(bridge.manager().stats().unwrap().active_windows, 1);

        let window_b = handler
            .on_expert_demand(&demand(1, vec![0, 1]))
            .expect("demand window B");
        assert_ne!(window_a, window_b);
        let stats = bridge.stats();
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.misses, 2);
        assert_eq!(stats.active_windows, 2);
        assert_eq!(bridge.manager().stats().unwrap().active_windows, 2);

        handler
            .on_expert_release(&release(1, window_a, ExpertWindowOutcome::Completed))
            .expect("complete A");
        assert_eq!(bridge.stats().release_completed, 1);
        assert_eq!(bridge.stats().active_windows, 1);
        handler
            .on_expert_release(&release(1, window_b, ExpertWindowOutcome::Cancelled))
            .expect("cancel B");
        let stats = bridge.stats();
        assert_eq!(stats.release_cancelled, 1);
        assert_eq!(stats.active_windows, 0);
        assert_eq!(bridge.manager().stats().unwrap().active_windows, 0);

        // Unknown window release is an explicit error, not silent success.
        assert!(handler
            .on_expert_release(&release(1, window_a, ExpertWindowOutcome::Completed))
            .is_err());
        assert_eq!(bridge.stats().release_failures, 1);

        // Fresh layer-1 expert window cancellation rolls back the newly loaded
        // unit when no other window pins it.
        let window_c = handler
            .on_expert_demand(&demand(1, vec![2]))
            .expect("demand window C");
        handler
            .on_expert_release(&release(1, window_c, ExpertWindowOutcome::Cancelled))
            .expect("cancel C");
        assert_eq!(bridge.stats().release_cancelled, 2);
        assert!(bridge.stats().rolled_back_bytes > 0);
        assert_eq!(bridge.stats().active_windows, 0);

        // Injected demand failure is reported and leaves no active window.
        bridge.set_injected_demand_failure(Some(1)).unwrap();
        assert!(handler.on_expert_demand(&demand(1, vec![0])).is_err());
        let stats = bridge.stats();
        assert_eq!(stats.demand_failures, 1);
        assert_eq!(stats.active_windows, 0);
        assert!(stats
            .last_error
            .as_deref()
            .unwrap_or("")
            .contains("injected RAMforge"));
        bridge.set_injected_demand_failure(None).unwrap();

        // Dropping a handler with an active window cancels it through the
        // manager instead of leaking the pin.
        let _active = handler
            .on_expert_demand(&demand(1, vec![3]))
            .expect("demand active");
        assert_eq!(bridge.stats().active_windows, 1);
        drop(handler);
        assert_eq!(bridge.stats().active_windows, 0);
        assert_eq!(bridge.stats().release_cancelled, 3);
        assert_eq!(bridge.manager().stats().unwrap().active_windows, 0);

        bridge.close().unwrap();
        assert_eq!(bridge.budget().snapshot().unwrap().used_bytes, 0);
    }

    #[test]
    fn async_handler_bridge_uses_r11_3_runtime_and_cleans_up() {
        use crate::async_streaming::AsyncStreamingConfig;
        let file = make_expert_model();
        let budget = Arc::new(SharedMemoryBudget::new(1_024).unwrap());
        let bridge = ExpertBoundaryBridge::new_async_with_budget(
            file.path(),
            config(),
            AsyncStreamingConfig {
                worker_count: 2,
                queue_capacity: 4,
            },
            Arc::clone(&budget),
        )
        .unwrap();
        assert!(bridge.has_async_runtime());
        assert!(bridge.async_streaming_stats().is_some());
        let mut handler = bridge.handler();
        let window = handler
            .on_expert_demand(&demand(1, vec![0, 1]))
            .expect("async demand window");
        let stats = bridge.stats();
        assert_eq!(stats.demand_requests, 1);
        assert_eq!(stats.demand_successes, 1);
        assert_eq!(stats.misses, 2);
        assert_eq!(stats.async_demand_windows, 1);
        assert_eq!(stats.async_requests, 2);
        assert_eq!(stats.async_joined_requests, 0);
        assert_eq!(stats.active_windows, 1);
        let runtime = bridge.async_streaming_stats().unwrap();
        assert_eq!(runtime.worker_count, 2);
        assert_eq!(runtime.completed_loads, 2);
        assert_eq!(runtime.worker_panics, 0);
        assert!(budget.snapshot().unwrap().used_bytes > 0);

        handler
            .on_expert_release(&release(1, window, ExpertWindowOutcome::Completed))
            .expect("complete async window");
        assert_eq!(bridge.stats().release_completed, 1);
        assert_eq!(bridge.stats().active_windows, 0);
        assert_eq!(bridge.manager().stats().unwrap().active_windows, 0);

        bridge.set_injected_demand_failure(Some(1)).unwrap();
        assert!(handler.on_expert_demand(&demand(1, vec![2])).is_err());
        assert_eq!(bridge.stats().demand_failures, 1);
        assert_eq!(bridge.stats().active_windows, 0);
        bridge.set_injected_demand_failure(None).unwrap();
        drop(handler);
        let close = bridge.close().unwrap();
        let shutdown = close.async_shutdown.expect("async shutdown report");
        assert!(shutdown.shutdown_complete);
        assert_eq!(shutdown.remaining_in_flight, 0);
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);
    }

    #[test]
    fn bridge_rejects_missing_model_and_supports_explicit_prefetch() {
        let file_a = make_expert_model();
        let file_b = make_expert_model();
        let bridge = ExpertBoundaryBridge::new(file_a.path(), config(), 1_024).unwrap();
        let other_source = Arc::new(GgufDataSource::open(file_b.path()).unwrap());
        // Same bytes/content in this synthetic model => same fingerprint; use
        // a different path-content source mismatch via an explicit modified
        // model id check by changing config only if possible. Just assert the
        // identity check succeeds for matching components and fails for a
        // missing/bad static model path.
        assert!(ExpertBoundaryBridge::from_parts(
            Arc::clone(bridge.manager()),
            Arc::clone(&other_source),
            Arc::clone(bridge.budget()),
        )
        .is_ok());
        assert!(matches!(
            ExpertBoundaryBridge::new("/definitely/missing/model.gguf", config(), 1_024),
            Err(ExpertBoundaryError::DataSource(_))
        ));

        // prefetch_explicit with demand-only policy is a no-op report.
        let report = bridge
            .prefetch_explicit(
                &[ExpertDemand::new(
                    1,
                    vec![0],
                    DemandProvenance::CallerSupplied,
                )],
                None,
            )
            .unwrap();
        assert_eq!(report.candidate_count, 0);
        assert_eq!(report.loaded_units, 0);
    }
}
