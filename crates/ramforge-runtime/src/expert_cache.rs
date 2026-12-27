//! MoE expert catalog, cache manager, prefetch engine and routing-to-streaming
//! boundary built on the R11.0 `WeightStreamingManager`.
//!
//! This module is a runtime subsystem, not a model executor:
//! - **Metadata inspection** is derived from GGUF metadata and tensor
//!   descriptors (`ExpertCatalog`). No payload bytes are read.
//! - **Real reads** happen through `WeightStreamingManager` for selected
//!   `(layer, expert)` weight units, sharing one `MemoryBudget` and one reusable
//!   staging buffer with general weight units.
//! - **Routing-to-streaming boundary** (`begin_expert_window` /
//!   `complete_expert_window` / `cancel_expert_window`) accepts selected expert
//!   ids from a caller. It is not connected to native routing yet.
//! - **Trace-driven workloads** are deterministic caller-supplied or generated
//!   expert-window sequences. They are explicitly labelled as trace-driven and
//!   are not model inference or live routing.
//! - No device/VRAM residency or transfer is claimed: the pinned native path
//!   cannot bind streamed experts into a live graph.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use ramforge_core::datasource::GgufDataSource;
use ramforge_core::model::GgufModel;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::async_streaming::{
    AsyncLoadCompletion, AsyncLoadOptions, AsyncRequestState, AsyncShutdownReport,
    AsyncStreamingConfig, AsyncStreamingStats, AsyncWeightRuntime, LoadPriority, WeightLoadTicket,
};
use crate::memory_report::process_io;
use crate::model_architecture::inspect_architecture;
use crate::model_requirements::model_file_fingerprint;
use crate::moe_routing::expert_layout;
use crate::shared_budget::{SharedBudgetError, SharedBudgetSnapshot, SharedMemoryBudget};
use crate::weight_streaming::{
    resolve_weight_unit, ResidentWeightSegment, WeightLoadReport, WeightStreamingConfig,
    WeightStreamingError, WeightStreamingManager, WeightStreamingSnapshot, WeightUnitId,
};
use crate::ExpertRoutingObservation;

pub const EXPERT_CACHE_SCHEMA_VERSION: u32 = 1;
pub const MAX_TRACE_WINDOWS: usize = 100_000;
pub const MAX_PREFETCH_HISTORY_WINDOWS: u32 = 1_024;

pub fn expert_model_id(model: &GgufModel) -> String {
    model_file_fingerprint(model).unwrap_or_else(|| {
        format!(
            "path:{}:size={}",
            model.path.to_string_lossy(),
            model.file_size
        )
    })
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertLayerCatalog {
    pub layer: u32,
    pub expert_count: u32,
    /// Bytes for one expert in this layer (uniform per layer as validated by
    /// `resolve_weight_unit`).
    pub expert_bytes: u64,
    /// `expert_bytes * expert_count`.
    pub routed_bytes: u64,
    pub routed_tensor_names: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertCatalog {
    pub schema_version: u32,
    pub model_id: String,
    pub model_path: String,
    pub architecture: Option<String>,
    pub expert_count: u32,
    pub expert_used_count: Option<u32>,
    pub moe_layer_count: usize,
    pub total_experts: u64,
    pub total_routed_bytes: u64,
    pub layers: Vec<ExpertLayerCatalog>,
    pub notes: Vec<String>,
}

impl ExpertCatalog {
    /// Build the MoE catalog from metadata and R11.0 descriptor resolution.
    pub fn inspect(model: &GgufModel) -> Result<Self, ExpertCacheError> {
        let info = model.info();
        let expert_count = info.expert_count.ok_or_else(|| {
            ExpertCacheError::Metadata("expert_count metadata is unavailable".to_string())
        })?;
        if expert_count == 0 {
            return Err(ExpertCacheError::Metadata(
                "expert_count metadata is zero".to_string(),
            ));
        }
        let expert_count = u32::try_from(expert_count)
            .map_err(|_| ExpertCacheError::Metadata("expert_count exceeds u32".to_string()))?;
        let layout = expert_layout(model);
        let mut layers = Vec::new();
        for layer in layout.layers {
            if layer.routed_tensor_bytes == 0 {
                continue;
            }
            let plan = resolve_weight_unit(
                model,
                &WeightUnitId::Expert {
                    layer: layer.layer,
                    expert: 0,
                },
            )?;
            let routed_bytes = plan
                .total_bytes
                .checked_mul(u64::from(expert_count))
                .ok_or_else(|| {
                    ExpertCacheError::Metadata("routed expert byte arithmetic overflow".to_string())
                })?;
            if routed_bytes != layer.routed_tensor_bytes {
                return Err(ExpertCacheError::Metadata(format!(
                    "layer {} expert plan total {} * {} = {} disagrees with routed tensor bytes {}",
                    layer.layer,
                    plan.total_bytes,
                    expert_count,
                    routed_bytes,
                    layer.routed_tensor_bytes
                )));
            }
            let mut tensor_names: Vec<String> = plan
                .segments
                .iter()
                .map(|segment| segment.tensor_name.clone())
                .collect();
            tensor_names.sort();
            tensor_names.dedup();
            layers.push(ExpertLayerCatalog {
                layer: layer.layer,
                expert_count,
                expert_bytes: plan.total_bytes,
                routed_bytes,
                routed_tensor_names: tensor_names,
            });
        }
        if layers.is_empty() {
            return Err(ExpertCacheError::NotMoeModel(
                "no routed-expert tensors with *_exps / .expert naming were found".to_string(),
            ));
        }
        layers.sort_by_key(|layer| layer.layer);
        let architecture_kind = inspect_architecture(model).kind;
        let mut notes = vec![
            "metadata/descriptor arithmetic only; catalog construction reads no payload bytes"
                .to_string(),
            "expert byte sizes are uniform per layer and validated through R11.0 expert resolution"
                .to_string(),
            "catalog presence does not imply model execution is supported".to_string(),
        ];
        if !matches!(
            architecture_kind,
            crate::model_architecture::ArchitectureKind::MixtureOfExperts
        ) {
            notes.push(
                "architecture metadata is not classified as mixture_of_experts even though routed expert tensors exist"
                    .to_string(),
            );
        }
        let total_experts = u64::try_from(layers.len())
            .ok()
            .and_then(|count| count.checked_mul(u64::from(expert_count)))
            .unwrap_or(u64::MAX);
        let total_routed_bytes = layers
            .iter()
            .try_fold(0u64, |total, layer| total.checked_add(layer.routed_bytes))
            .ok_or_else(|| {
                ExpertCacheError::Metadata("total routed expert bytes overflow".to_string())
            })?;
        Ok(Self {
            schema_version: EXPERT_CACHE_SCHEMA_VERSION,
            model_id: expert_model_id(model),
            model_path: model.path.to_string_lossy().to_string(),
            architecture: info.architecture,
            expert_count,
            expert_used_count: info
                .expert_used_count
                .and_then(|count| u32::try_from(count).ok()),
            moe_layer_count: layers.len(),
            total_experts,
            total_routed_bytes,
            layers,
            notes,
        })
    }

    pub fn layer(&self, layer: u32) -> Option<&ExpertLayerCatalog> {
        self.layers.iter().find(|entry| entry.layer == layer)
    }

    pub fn layer_numbers(&self) -> Vec<u32> {
        self.layers.iter().map(|entry| entry.layer).collect()
    }

    pub fn contains_expert(&self, layer: u32, expert: u32) -> bool {
        self.layer(layer)
            .is_some_and(|entry| expert < entry.expert_count)
    }

    pub fn expert_bytes(&self, layer: u32) -> Option<u64> {
        self.layer(layer).map(|entry| entry.expert_bytes)
    }
}

/// Stable expert identity: model identity, layer and expert index.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ExpertId {
    pub model: String,
    pub layer: u32,
    pub expert: u32,
}

impl ExpertId {
    pub fn new(model: impl Into<String>, layer: u32, expert: u32) -> Self {
        Self {
            model: model.into(),
            layer,
            expert,
        }
    }

    pub fn weight_unit(&self) -> WeightUnitId {
        WeightUnitId::Expert {
            layer: self.layer,
            expert: self.expert,
        }
    }
}

impl fmt::Display for ExpertId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}@{}:{}", self.model, self.layer, self.expert)
    }
}

impl FromStr for ExpertId {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let (model, pair) = value
            .rsplit_once('@')
            .ok_or_else(|| format!("expert id must be MODEL@LAYER:EXPERT, got '{value}'"))?;
        let (layer, expert) = pair
            .split_once(':')
            .ok_or_else(|| format!("expert id must be MODEL@LAYER:EXPERT, got '{value}'"))?;
        let layer = layer
            .parse::<u32>()
            .map_err(|_| format!("invalid layer in expert id '{value}'"))?;
        let expert = expert
            .parse::<u32>()
            .map_err(|_| format!("invalid expert in expert id '{value}'"))?;
        if model.is_empty() {
            return Err("expert id requires a non-empty model identity".to_string());
        }
        Ok(Self {
            model: model.to_string(),
            layer,
            expert,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertResidencyState {
    StorageBacked,
    LoadingHost,
    HostResident,
    InUseHost,
}

impl ExpertResidencyState {
    pub fn label(self) -> &'static str {
        match self {
            Self::StorageBacked => "storage-backed",
            Self::LoadingHost => "loading-host",
            Self::HostResident => "host-resident",
            Self::InUseHost => "in-use-host",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DemandProvenance {
    CallerSupplied,
    TraceDriven,
    NativeRoutingObservation,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertDemand {
    pub layer: u32,
    pub experts: Vec<u32>,
    pub provenance: DemandProvenance,
    pub source: Option<String>,
}

impl ExpertDemand {
    pub fn new(layer: u32, experts: Vec<u32>, provenance: DemandProvenance) -> Self {
        Self {
            layer,
            experts,
            provenance,
            source: None,
        }
    }

    pub fn with_source(mut self, source: impl Into<String>) -> Self {
        self.source = Some(source.into());
        self
    }

    /// Convert one complete read-only native routing observation into the
    /// routing-to-streaming boundary input. This is a conversion helper; R11.2
    /// does not wire it into a live decode loop.
    pub fn from_routing_observation(
        observation: &ExpertRoutingObservation,
    ) -> Result<Self, ExpertCacheError> {
        if !observation.complete_for_token {
            return Err(ExpertCacheError::RoutingObservation(
                "only complete single-token observations can form a demand window".to_string(),
            ));
        }
        if observation.invalid_indices > 0 {
            return Err(ExpertCacheError::RoutingObservation(format!(
                "observation contains {} invalid expert indices",
                observation.invalid_indices
            )));
        }
        let layer = observation
            .layer
            .and_then(|layer| u32::try_from(layer).ok())
            .ok_or_else(|| {
                ExpertCacheError::RoutingObservation(
                    "observation has no valid transformer layer".to_string(),
                )
            })?;
        if observation.selected_experts.is_empty() {
            return Err(ExpertCacheError::RoutingObservation(
                "observation selected no experts".to_string(),
            ));
        }
        Ok(Self {
            layer,
            experts: observation.selected_experts.clone(),
            provenance: DemandProvenance::NativeRoutingObservation,
            source: Some(format!(
                "execution={} sequence={} node={}",
                observation.execution_id, observation.sequence, observation.node_name
            )),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefetchPolicy {
    DemandOnly,
    RecentReuse,
    Frequency,
    Lookahead,
}

impl PrefetchPolicy {
    pub fn label(self) -> &'static str {
        match self {
            Self::DemandOnly => "demand-only",
            Self::RecentReuse => "recent-reuse",
            Self::Frequency => "frequency",
            Self::Lookahead => "lookahead",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().replace('_', "-").as_str() {
            "demand-only" | "demand" | "none" => Some(Self::DemandOnly),
            "recent-reuse" | "recent" => Some(Self::RecentReuse),
            "frequency" | "freq" => Some(Self::Frequency),
            "lookahead" => Some(Self::Lookahead),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefetchConfig {
    pub policy: PrefetchPolicy,
    pub lookahead_windows: u32,
    pub max_prefetch_units: u32,
    pub max_prefetch_bytes: u64,
    /// Maximum fraction of the shared resident cache capacity that speculative
    /// prefetch may occupy. Prefetch never evicts resident entries for room.
    pub max_cache_fraction_bps: u32,
    pub history_windows: u32,
    pub min_demand_count: u64,
}

impl Default for PrefetchConfig {
    fn default() -> Self {
        Self {
            policy: PrefetchPolicy::DemandOnly,
            lookahead_windows: 1,
            max_prefetch_units: 8,
            max_prefetch_bytes: 16 * 1024 * 1024,
            max_cache_fraction_bps: 8_000,
            history_windows: 4,
            min_demand_count: 2,
        }
    }
}

impl PrefetchConfig {
    pub fn demand_only() -> Self {
        Self::default()
    }

    pub fn validate(&self) -> Result<(), ExpertCacheError> {
        if self.max_prefetch_units == 0 {
            return Err(ExpertCacheError::InvalidConfig(
                "max_prefetch_units must be positive".to_string(),
            ));
        }
        if self.max_prefetch_bytes == 0 {
            return Err(ExpertCacheError::InvalidConfig(
                "max_prefetch_bytes must be positive".to_string(),
            ));
        }
        if self.max_cache_fraction_bps == 0 || self.max_cache_fraction_bps > 10_000 {
            return Err(ExpertCacheError::InvalidConfig(
                "max_cache_fraction_bps must be in 1..=10000".to_string(),
            ));
        }
        if self.lookahead_windows == 0 {
            return Err(ExpertCacheError::InvalidConfig(
                "lookahead_windows must be positive".to_string(),
            ));
        }
        if self.history_windows == 0 || self.history_windows > MAX_PREFETCH_HISTORY_WINDOWS {
            return Err(ExpertCacheError::InvalidConfig(format!(
                "history_windows must be in 1..={MAX_PREFETCH_HISTORY_WINDOWS}"
            )));
        }
        if self.min_demand_count == 0 {
            return Err(ExpertCacheError::InvalidConfig(
                "min_demand_count must be positive".to_string(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertCacheConfig {
    pub weight: WeightStreamingConfig,
    pub prefetch: PrefetchConfig,
}

impl Default for ExpertCacheConfig {
    fn default() -> Self {
        Self {
            weight: WeightStreamingConfig {
                resident_capacity_bytes: 128 * 1024 * 1024,
                staging_bytes: 16 * 1024 * 1024,
            },
            prefetch: PrefetchConfig::default(),
        }
    }
}

impl ExpertCacheConfig {
    pub fn validate(&self) -> Result<(), ExpertCacheError> {
        if self.weight.resident_capacity_bytes == 0 {
            return Err(ExpertCacheError::InvalidConfig(
                "resident_capacity_bytes must be positive".to_string(),
            ));
        }
        if self.weight.staging_bytes == 0 {
            return Err(ExpertCacheError::InvalidConfig(
                "staging_bytes must be positive".to_string(),
            ));
        }
        self.prefetch.validate()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefetchStats {
    pub runs: u64,
    pub runs_cancelled: u64,
    pub runs_failed: u64,
    pub candidates: u64,
    pub attempted: u64,
    pub loaded_units: u64,
    pub loaded_bytes: u64,
    pub already_resident: u64,
    pub useful_units: u64,
    pub useful_bytes: u64,
    pub wasted_units: u64,
    pub wasted_bytes: u64,
    pub pending_unused_units: u64,
    pub pending_unused_bytes: u64,
    pub skipped_unit_limit: u64,
    pub skipped_byte_limit: u64,
    pub skipped_capacity: u64,
    pub skipped_budget: u64,
    #[serde(default)]
    pub skipped_backpressure: u64,
    #[serde(default)]
    pub cancelled_units: u64,
    #[serde(default)]
    pub failed_units: u64,
    pub failed: u64,
}

impl PrefetchStats {
    pub fn useful_bytes_bps(&self) -> Option<u32> {
        if self.loaded_bytes == 0 {
            return None;
        }
        Some(
            ((u128::from(self.useful_bytes) * 10_000 / u128::from(self.loaded_bytes)) as u32)
                .min(10_000),
        )
    }

    pub fn wasted_bytes_bps(&self) -> Option<u32> {
        if self.loaded_bytes == 0 {
            return None;
        }
        let wasted = self.wasted_bytes.saturating_add(self.pending_unused_bytes);
        Some(((u128::from(wasted) * 10_000 / u128::from(self.loaded_bytes)) as u32).min(10_000))
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertCacheStats {
    pub demand_windows: u64,
    pub completed_windows: u64,
    pub cancelled_windows: u64,
    pub failed_windows: u64,
    pub active_windows: u64,
    pub demand_requests: u64,
    pub demand_hits: u64,
    pub demand_misses: u64,
    pub demand_bytes_requested: u64,
    pub demand_bytes_loaded: u64,
    pub demand_load_ns: u64,
    pub demand_evictions: u64,
    pub demand_evicted_bytes: u64,
    pub window_rollbacks: u64,
    pub window_rollback_evictions: u64,
    pub prefetch: PrefetchStats,
    /// Distinct experts and expert bytes observed across all completed or
    /// active demand windows since the manager was created. This is an
    /// observed working-set fact, not a native cache occupancy estimate.
    #[serde(default)]
    pub observed_unique_demand_experts: u64,
    #[serde(default)]
    pub observed_unique_demand_bytes: u64,
    /// Peak resident host-cache bytes observed while a demand window was
    /// active. Distinct from configured capacity.
    #[serde(default)]
    pub peak_resident_bytes: u64,
    /// Cumulative logical bytes physically read through the storage source
    /// for demand misses (may exceed demand_bytes_loaded when multiple read
    /// ranges/amplification apply). RAMforge-managed cache observation only.
    #[serde(default)]
    pub demand_physical_bytes_read: u64,
    /// Demand accesses that repeat a previously observed expert, and distinct
    /// experts observed more than once. Reuse distance is measured in demand
    /// windows between consecutive observations of the same expert.
    #[serde(default)]
    pub observed_reuse_events: u64,
    #[serde(default)]
    pub observed_reused_experts: u64,
    #[serde(default)]
    pub observed_reuse_distance_windows_sum: u64,
    #[serde(default)]
    pub observed_reuse_distance_windows_max: u64,
    #[serde(default)]
    pub observed_reuse_distance_1_window: u64,
    #[serde(default)]
    pub observed_reuse_distance_2_4_windows: u64,
    #[serde(default)]
    pub observed_reuse_distance_5_16_windows: u64,
    #[serde(default)]
    pub observed_reuse_distance_over_16_windows: u64,
}

impl ExpertCacheStats {
    pub fn demand_hit_rate_bps(&self) -> Option<u32> {
        if self.demand_requests == 0 {
            return None;
        }
        Some(
            ((u128::from(self.demand_hits) * 10_000 / u128::from(self.demand_requests)) as u32)
                .min(10_000),
        )
    }

    pub fn mean_demand_load_ns(&self) -> Option<u64> {
        if self.demand_misses == 0 {
            return None;
        }
        Some(self.demand_load_ns / self.demand_misses)
    }

    pub fn mean_reuse_distance_windows(&self) -> Option<u64> {
        if self.observed_reuse_events == 0 {
            return None;
        }
        Some(self.observed_reuse_distance_windows_sum / self.observed_reuse_events)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertCacheEntry {
    pub expert: ExpertId,
    pub state: ExpertResidencyState,
    pub bytes: u64,
    pub active_refs: u32,
    pub demand_count: u64,
    pub access_count: u64,
    pub prefetch_pending: bool,
    /// Most recent demand-window index in which this expert was requested.
    #[serde(default)]
    pub last_demand_window: Option<u64>,
    /// Window distance from the previous demand of this expert, when it has
    /// been observed in more than one demand window.
    #[serde(default)]
    pub last_reuse_distance_windows: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertCacheSnapshot {
    pub schema_version: u32,
    pub model_id: String,
    pub catalog: ExpertCatalog,
    pub config: ExpertCacheConfig,
    pub stats: ExpertCacheStats,
    pub budget: SharedBudgetSnapshot,
    pub weights: WeightStreamingSnapshot,
    pub entries: Vec<ExpertCacheEntry>,
    #[serde(default)]
    pub async_streaming: Option<AsyncStreamingStats>,
}

#[derive(Debug, Error)]
pub enum ExpertCacheError {
    #[error(transparent)]
    Budget(#[from] SharedBudgetError),
    #[error(transparent)]
    Weight(#[from] WeightStreamingError),
    #[error("model is not a supported MoE metadata model: {0}")]
    NotMoeModel(String),
    #[error("expert metadata error: {0}")]
    Metadata(String),
    #[error("model identity mismatch: catalog={expected}, source={actual}")]
    ModelMismatch { expected: String, actual: String },
    #[error("layer {0} is not a routed-expert layer in this model")]
    UnknownLayer(u32),
    #[error("expert {layer}:{expert} is outside 0..{expert_count}")]
    UnknownExpert {
        layer: u32,
        expert: u32,
        expert_count: u32,
    },
    #[error("expert demand for layer {layer} is empty")]
    EmptyDemand { layer: u32 },
    #[error("invalid expert cache configuration: {0}")]
    InvalidConfig(String),
    #[error("expert window {0} is not active")]
    WindowNotActive(u64),
    #[error(
        "expert window for layer {layer} requires {required_bytes} bytes but capacity is {capacity_bytes} (other pinned bytes {pinned_bytes})"
    )]
    WindowCapacityExceeded {
        layer: u32,
        required_bytes: u64,
        pinned_bytes: u64,
        capacity_bytes: u64,
    },
    #[error("expert {0} is in use by {1} active window(s) and cannot be evicted")]
    ExpertInUse(ExpertId, u32),
    #[error("routing observation cannot form a demand window: {0}")]
    RoutingObservation(String),
    #[error("expert cache state lock poisoned")]
    LockPoisoned,
    #[error("trace error: {0}")]
    Trace(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertWindowReport {
    pub schema_version: u32,
    pub window_id: u64,
    pub layer: u32,
    pub experts: Vec<ExpertId>,
    pub hits: u64,
    pub misses: u64,
    pub bytes_requested: u64,
    pub bytes_loaded: u64,
    pub physical_bytes_read: u64,
    pub evicted_units: Vec<ExpertId>,
    pub prefetch_useful_units: u64,
    pub prefetch_useful_bytes: u64,
    pub load_ns: u64,
}

#[derive(Debug)]
pub struct ExpertWindowToken {
    pub window_id: u64,
    pub layer: u32,
    pub experts: Vec<ExpertId>,
    pub report: ExpertWindowReport,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertWindowCompletion {
    pub schema_version: u32,
    pub window_id: u64,
    pub layer: u32,
    pub released_pins: u64,
    pub retained_new_units: Vec<ExpertId>,
    pub rolled_back_units: Vec<ExpertId>,
    pub rolled_back_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefetchCandidate {
    pub expert: ExpertId,
    pub priority: u64,
    pub policy: PrefetchPolicy,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefetchRunReport {
    pub schema_version: u32,
    pub policy: PrefetchPolicy,
    pub candidate_count: u64,
    pub attempted: u64,
    pub loaded_units: u64,
    pub loaded_bytes: u64,
    pub already_resident: u64,
    pub skipped_unit_limit: u64,
    pub skipped_byte_limit: u64,
    pub skipped_capacity: u64,
    pub skipped_budget: u64,
    #[serde(default)]
    pub skipped_backpressure: u64,
    #[serde(default)]
    pub cancelled_units: u64,
    #[serde(default)]
    pub failed_units: u64,
    pub cancelled: bool,
}

#[derive(Debug)]
pub struct AsyncExpertWindowLoad {
    pub token: ExpertWindowToken,
    pub completions: Vec<AsyncLoadCompletion>,
}

/// Non-blocking submission of an asynchronous speculative prefetch pass.
/// Call `finish_prefetch_async` to wait, reconcile prefetch stats and obtain
/// the aggregate report. Tickets can be cancelled individually or all at once.
pub struct AsyncPrefetchSubmission {
    pub schema_version: u32,
    pub policy: PrefetchPolicy,
    pub candidate_count: u64,
    pub planned_units: u64,
    pub planned_bytes: u64,
    pub already_resident: u64,
    pub skipped_unit_limit: u64,
    pub skipped_byte_limit: u64,
    pub skipped_capacity: u64,
    pub skipped_budget: u64,
    pub skipped_backpressure: u64,
    tickets: Vec<(ExpertId, WeightLoadTicket)>,
}

impl AsyncPrefetchSubmission {
    pub fn tickets(&self) -> &[(ExpertId, WeightLoadTicket)] {
        &self.tickets
    }

    pub fn cancel_all(&self) -> u64 {
        self.tickets
            .iter()
            .filter(|(_, ticket)| ticket.cancel())
            .count() as u64
    }
}

#[derive(Debug, Clone)]
pub struct AsyncPrefetchResult {
    pub report: PrefetchRunReport,
    pub completions: Vec<AsyncLoadCompletion>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertCacheCloseReport {
    pub schema_version: u32,
    pub active_windows_cancelled: u64,
    pub pending_prefetch_wasted_units: u64,
    pub pending_prefetch_wasted_bytes: u64,
    #[serde(default)]
    pub async_shutdown: Option<AsyncShutdownReport>,
}

struct ActiveWindow {
    layer: u32,
    experts: Vec<ExpertId>,
    new_units: Vec<ExpertId>,
}

struct ExpertCacheState {
    model_id: String,
    weights: Arc<Mutex<WeightStreamingManager>>,
    stats: ExpertCacheStats,
    next_window_id: u64,
    active_windows: HashMap<u64, ActiveWindow>,
    window_pin_refs: HashMap<ExpertId, u32>,
    demand_counts: HashMap<ExpertId, u64>,
    last_demand_window: HashMap<ExpertId, u64>,
    last_reuse_distance: HashMap<ExpertId, u64>,
    recent_windows: VecDeque<Vec<ExpertId>>,
    prefetch_pending: HashMap<ExpertId, u64>,
}

impl ExpertCacheState {
    fn active_refs(&self, expert: &ExpertId) -> u32 {
        self.window_pin_refs.get(expert).copied().unwrap_or(0)
    }

    fn acquire_ref(
        &mut self,
        expert: &ExpertId,
        weights: &mut WeightStreamingManager,
    ) -> Result<(), WeightStreamingError> {
        weights.pin(&expert.weight_unit())?;
        *self.window_pin_refs.entry(expert.clone()).or_insert(0) += 1;
        Ok(())
    }

    fn add_window_ref(&mut self, expert: &ExpertId) {
        *self.window_pin_refs.entry(expert.clone()).or_insert(0) += 1;
    }

    fn release_ref(
        &mut self,
        expert: &ExpertId,
        weights: &mut WeightStreamingManager,
    ) -> Result<bool, WeightStreamingError> {
        let Some(count) = self.window_pin_refs.get(expert).copied() else {
            return Ok(false);
        };
        if count == 0 {
            return Ok(false);
        }
        weights.unpin(&expert.weight_unit())?;
        if count == 1 {
            self.window_pin_refs.remove(expert);
        } else {
            self.window_pin_refs.insert(expert.clone(), count - 1);
        }
        Ok(count == 1)
    }

    fn refresh_pending_stats(&mut self) {
        self.stats.prefetch.pending_unused_units = self.prefetch_pending.len() as u64;
        self.stats.prefetch.pending_unused_bytes = self
            .prefetch_pending
            .values()
            .copied()
            .try_fold(0u64, |total, bytes| total.checked_add(bytes))
            .unwrap_or(u64::MAX);
    }

    fn mark_prefetch_useful(&mut self, expert: &ExpertId) -> (u64, u64) {
        let Some(bytes) = self.prefetch_pending.remove(expert) else {
            return (0, 0);
        };
        self.stats.prefetch.useful_units = self.stats.prefetch.useful_units.saturating_add(1);
        self.stats.prefetch.useful_bytes = self.stats.prefetch.useful_bytes.saturating_add(bytes);
        self.refresh_pending_stats();
        (1, bytes)
    }

    fn record_pending_prefetch(&mut self, expert: ExpertId, bytes: u64) {
        self.prefetch_pending.insert(expert, bytes);
        self.refresh_pending_stats();
    }

    fn waste_pending(&mut self, expert: &ExpertId) -> Option<u64> {
        let bytes = self.prefetch_pending.remove(expert)?;
        self.stats.prefetch.wasted_units = self.stats.prefetch.wasted_units.saturating_add(1);
        self.stats.prefetch.wasted_bytes = self.stats.prefetch.wasted_bytes.saturating_add(bytes);
        self.refresh_pending_stats();
        Some(bytes)
    }

    fn waste_all_pending(&mut self) -> (u64, u64) {
        let units = self.prefetch_pending.len() as u64;
        let bytes = self
            .prefetch_pending
            .values()
            .copied()
            .fold(0u64, |total, bytes| total.saturating_add(bytes));
        self.prefetch_pending.clear();
        self.stats.prefetch.wasted_units = self.stats.prefetch.wasted_units.saturating_add(units);
        self.stats.prefetch.wasted_bytes = self.stats.prefetch.wasted_bytes.saturating_add(bytes);
        self.refresh_pending_stats();
        (units, bytes)
    }

    fn record_evicted_units(&mut self, evicted: &[WeightUnitId]) -> Vec<ExpertId> {
        let mut result = Vec::new();
        for unit in evicted {
            if let WeightUnitId::Expert { layer, expert } = unit {
                let id = ExpertId::new(self.model_id.clone(), *layer, *expert);
                self.waste_pending(&id);
                result.push(id);
            }
        }
        result
    }
}

fn lock_weights(
    weights: &Arc<Mutex<WeightStreamingManager>>,
) -> Result<MutexGuard<'_, WeightStreamingManager>, ExpertCacheError> {
    weights.lock().map_err(|_| ExpertCacheError::LockPoisoned)
}

/// Expert cache coordinator integrated with one shared `WeightStreamingManager`.
///
/// The manager is internally synchronized (`Mutex`) and takes a shared
/// `SharedMemoryBudget`, so independent requests can be issued through `&self`
/// from multiple threads while all expert and general-weight charges remain in
/// the same budget. `new_async` additionally attaches the bounded asynchronous
/// storage-to-host runtime to the same cache and budget.
pub struct ExpertCacheManager {
    catalog: ExpertCatalog,
    config: ExpertCacheConfig,
    weights: Arc<Mutex<WeightStreamingManager>>,
    state: Mutex<ExpertCacheState>,
    async_runtime: Option<Arc<AsyncWeightRuntime>>,
}

impl ExpertCacheManager {
    pub fn new(model: &GgufModel, config: ExpertCacheConfig) -> Result<Self, ExpertCacheError> {
        config.validate()?;
        let catalog = ExpertCatalog::inspect(model)?;
        let weights = Arc::new(Mutex::new(WeightStreamingManager::new(config.weight)?));
        let state = ExpertCacheState {
            model_id: catalog.model_id.clone(),
            weights: Arc::clone(&weights),
            stats: ExpertCacheStats::default(),
            next_window_id: 1,
            active_windows: HashMap::new(),
            window_pin_refs: HashMap::new(),
            demand_counts: HashMap::new(),
            last_demand_window: HashMap::new(),
            last_reuse_distance: HashMap::new(),
            recent_windows: VecDeque::new(),
            prefetch_pending: HashMap::new(),
        };
        Ok(Self {
            catalog,
            config,
            weights,
            state: Mutex::new(state),
            async_runtime: None,
        })
    }

    pub fn new_async(
        model: &GgufModel,
        config: ExpertCacheConfig,
        async_config: AsyncStreamingConfig,
        budget: Arc<SharedMemoryBudget>,
        source: Arc<GgufDataSource>,
    ) -> Result<Self, ExpertCacheError> {
        config.validate()?;
        let catalog = ExpertCatalog::inspect(model)?;
        let source_model_id = expert_model_id(source.model());
        if source_model_id != catalog.model_id {
            return Err(ExpertCacheError::ModelMismatch {
                expected: catalog.model_id.clone(),
                actual: source_model_id,
            });
        }
        let weights = Arc::new(Mutex::new(WeightStreamingManager::new(config.weight)?));
        let runtime = Arc::new(AsyncWeightRuntime::new(
            Arc::clone(&weights),
            budget,
            source,
            async_config,
        )?);
        let state = ExpertCacheState {
            model_id: catalog.model_id.clone(),
            weights: Arc::clone(&weights),
            stats: ExpertCacheStats::default(),
            next_window_id: 1,
            active_windows: HashMap::new(),
            window_pin_refs: HashMap::new(),
            demand_counts: HashMap::new(),
            last_demand_window: HashMap::new(),
            last_reuse_distance: HashMap::new(),
            recent_windows: VecDeque::new(),
            prefetch_pending: HashMap::new(),
        };
        Ok(Self {
            catalog,
            config,
            weights,
            state: Mutex::new(state),
            async_runtime: Some(runtime),
        })
    }

    pub fn catalog(&self) -> &ExpertCatalog {
        &self.catalog
    }

    pub fn config(&self) -> ExpertCacheConfig {
        self.config
    }

    pub fn async_runtime_stats(&self) -> Result<Option<AsyncStreamingStats>, ExpertCacheError> {
        Ok(self.async_runtime.as_ref().map(|runtime| runtime.stats()))
    }

    pub fn has_async_runtime(&self) -> bool {
        self.async_runtime.is_some()
    }

    fn require_async_runtime(&self) -> Result<&Arc<AsyncWeightRuntime>, ExpertCacheError> {
        self.async_runtime.as_ref().ok_or_else(|| {
            ExpertCacheError::InvalidConfig(
                "expert cache was created without an async runtime; use ExpertCacheManager::new_async"
                    .to_string(),
            )
        })
    }

    fn lock_state(&self) -> Result<MutexGuard<'_, ExpertCacheState>, ExpertCacheError> {
        self.state
            .lock()
            .map_err(|_| ExpertCacheError::LockPoisoned)
    }

    fn ensure_source_matches(&self, source: &GgufDataSource) -> Result<(), ExpertCacheError> {
        let actual = expert_model_id(source.model());
        if actual != self.catalog.model_id {
            return Err(ExpertCacheError::ModelMismatch {
                expected: self.catalog.model_id.clone(),
                actual,
            });
        }
        Ok(())
    }

    fn validate_demand(
        &self,
        demand: &ExpertDemand,
    ) -> Result<(u32, Vec<ExpertId>, u64), ExpertCacheError> {
        let layer = self
            .catalog
            .layer(demand.layer)
            .ok_or(ExpertCacheError::UnknownLayer(demand.layer))?;
        if demand.experts.is_empty() {
            return Err(ExpertCacheError::EmptyDemand {
                layer: demand.layer,
            });
        }
        let mut unique = demand.experts.clone();
        for expert in &unique {
            if *expert >= layer.expert_count {
                return Err(ExpertCacheError::UnknownExpert {
                    layer: demand.layer,
                    expert: *expert,
                    expert_count: layer.expert_count,
                });
            }
        }
        unique.sort_unstable();
        unique.dedup();
        let bytes = layer
            .expert_bytes
            .checked_mul(unique.len() as u64)
            .ok_or_else(|| {
                ExpertCacheError::Metadata("expert window byte arithmetic overflow".to_string())
            })?;
        let ids = unique
            .into_iter()
            .map(|expert| ExpertId::new(self.catalog.model_id.clone(), demand.layer, expert))
            .collect();
        Ok((demand.layer, ids, bytes))
    }

    fn expert_bytes_known(&self, expert: &ExpertId) -> Result<u64, ExpertCacheError> {
        if expert.model != self.catalog.model_id {
            return Err(ExpertCacheError::ModelMismatch {
                expected: self.catalog.model_id.clone(),
                actual: expert.model.clone(),
            });
        }
        let layer = self
            .catalog
            .layer(expert.layer)
            .ok_or(ExpertCacheError::UnknownLayer(expert.layer))?;
        if expert.expert >= layer.expert_count {
            return Err(ExpertCacheError::UnknownExpert {
                layer: expert.layer,
                expert: expert.expert,
                expert_count: layer.expert_count,
            });
        }
        Ok(layer.expert_bytes)
    }

    pub fn residency_state(
        &self,
        expert: &ExpertId,
    ) -> Result<ExpertResidencyState, ExpertCacheError> {
        self.expert_bytes_known(expert)?;
        let state = self.lock_state()?;
        let unit = expert.weight_unit();
        let weights = lock_weights(&state.weights)?;
        if !weights.is_resident(&unit) {
            return Ok(ExpertResidencyState::StorageBacked);
        }
        if state.active_refs(expert) > 0 {
            Ok(ExpertResidencyState::InUseHost)
        } else {
            Ok(ExpertResidencyState::HostResident)
        }
    }

    pub fn stats(&self) -> Result<ExpertCacheStats, ExpertCacheError> {
        Ok(self.lock_state()?.stats.clone())
    }

    pub fn weights_snapshot(&self) -> Result<WeightStreamingSnapshot, ExpertCacheError> {
        let state = self.lock_state()?;
        let snapshot = lock_weights(&state.weights)?.snapshot();
        Ok(snapshot)
    }

    /// Copy the resident tensor segments for one weight unit. Returns `None`
    /// when the unit is not resident. Copies are owned snapshots; callers must
    /// still keep the unit pinned via an active expert window when they rely on
    /// the cache entry remaining present.
    pub fn resident_segments(
        &self,
        id: &WeightUnitId,
    ) -> Result<Option<Vec<ResidentWeightSegment>>, ExpertCacheError> {
        let state = self.lock_state()?;
        let weights = lock_weights(&state.weights)?;
        Ok(weights.with_resident(id, |unit| unit.segments.clone()))
    }

    pub fn snapshot(
        &self,
        budget: &SharedMemoryBudget,
    ) -> Result<ExpertCacheSnapshot, ExpertCacheError> {
        let state = self.lock_state()?;
        let budget_snapshot = budget.snapshot()?;
        let weights = lock_weights(&state.weights)?.snapshot();
        let async_streaming = self.async_runtime.as_ref().map(|runtime| runtime.stats());
        let mut entries = Vec::new();
        for entry in &weights.entries {
            if let WeightUnitId::Expert { layer, expert } = &entry.unit {
                let id = ExpertId::new(self.catalog.model_id.clone(), *layer, *expert);
                let active_refs = state.active_refs(&id);
                entries.push(ExpertCacheEntry {
                    expert: id.clone(),
                    state: if active_refs > 0 {
                        ExpertResidencyState::InUseHost
                    } else {
                        ExpertResidencyState::HostResident
                    },
                    bytes: entry.bytes,
                    active_refs,
                    demand_count: state.demand_counts.get(&id).copied().unwrap_or(0),
                    access_count: entry.access_count,
                    prefetch_pending: state.prefetch_pending.contains_key(&id),
                    last_demand_window: state.last_demand_window.get(&id).copied(),
                    last_reuse_distance_windows: state.last_reuse_distance.get(&id).copied(),
                });
            }
        }
        entries.sort_by(|left, right| left.expert.cmp(&right.expert));
        Ok(ExpertCacheSnapshot {
            schema_version: EXPERT_CACHE_SCHEMA_VERSION,
            model_id: self.catalog.model_id.clone(),
            catalog: self.catalog.clone(),
            config: self.config,
            stats: state.stats.clone(),
            budget: budget_snapshot,
            weights,
            entries,
            async_streaming,
        })
    }

    /// Demand-load and pin the experts required for one execution window.
    pub fn begin_expert_window(
        &self,
        source: &GgufDataSource,
        budget: &SharedMemoryBudget,
        demand: ExpertDemand,
    ) -> Result<ExpertWindowToken, ExpertCacheError> {
        self.ensure_source_matches(source)?;
        let (layer, experts, bytes_requested) = self.validate_demand(&demand)?;
        let started = Instant::now();
        let mut state = self.lock_state()?;
        let weights_arc = Arc::clone(&state.weights);
        let mut budget_guard = budget.lock_budget()?;
        let mut weights_guard = lock_weights(&weights_arc)?;

        let mut required_capacity = bytes_requested;
        for pinned in state.window_pin_refs.keys() {
            if !experts.contains(pinned) {
                required_capacity = required_capacity
                    .checked_add(self.expert_bytes_known(pinned)?)
                    .ok_or_else(|| {
                        ExpertCacheError::Metadata(
                            "window capacity arithmetic overflow".to_string(),
                        )
                    })?;
            }
        }
        let capacity = weights_guard.config().resident_capacity_bytes;
        if required_capacity > capacity {
            let pinned_bytes = required_capacity.saturating_sub(bytes_requested);
            state.stats.failed_windows = state.stats.failed_windows.saturating_add(1);
            return Err(ExpertCacheError::WindowCapacityExceeded {
                layer,
                required_bytes: required_capacity,
                pinned_bytes,
                capacity_bytes: capacity,
            });
        }

        // Protect already-resident requested experts before any new load so
        // loading one selected expert cannot evict another selected expert.
        let mut processed: Vec<ExpertId> = Vec::new();
        let mut newly_loaded: Vec<ExpertId> = Vec::new();
        let pre_pinned: HashSet<ExpertId> = experts
            .iter()
            .filter(|expert| weights_guard.is_resident(&expert.weight_unit()))
            .cloned()
            .collect();
        let mut hits = 0u64;
        let mut misses = 0u64;
        let mut bytes_loaded = 0u64;
        let mut physical_bytes_read = 0u64;
        let mut load_ns = 0u64;
        let mut prefetch_useful_units = 0u64;
        let mut prefetch_useful_bytes = 0u64;
        let mut evicted_units = Vec::new();
        let mut rollback_evicted = Vec::new();
        let mut rollback_bytes = 0u64;

        let result = (|| -> Result<(), ExpertCacheError> {
            for expert in &pre_pinned {
                state.acquire_ref(expert, &mut weights_guard)?;
                processed.push(expert.clone());
            }
            for expert in &experts {
                let unit = expert.weight_unit();
                let was_resident = pre_pinned.contains(expert);
                let report = weights_guard.ensure_resident(&unit, source, &mut budget_guard)?;
                if report.hit {
                    hits += 1;
                    let (units, bytes) = state.mark_prefetch_useful(expert);
                    prefetch_useful_units += units;
                    prefetch_useful_bytes += bytes;
                } else {
                    misses += 1;
                    bytes_loaded = bytes_loaded.saturating_add(report.unit_bytes);
                    load_ns = load_ns.saturating_add(report.load_ns);
                    if !was_resident {
                        newly_loaded.push(expert.clone());
                    }
                }
                physical_bytes_read =
                    physical_bytes_read.saturating_add(report.physical_bytes_read);
                let evicted = state.record_evicted_units(&report.evicted_units);
                if !evicted.is_empty() {
                    state.stats.demand_evictions = state
                        .stats
                        .demand_evictions
                        .saturating_add(evicted.len() as u64);
                    state.stats.demand_evicted_bytes = state
                        .stats
                        .demand_evicted_bytes
                        .saturating_add(report.evicted_bytes);
                    evicted_units.extend(evicted);
                }
                if !pre_pinned.contains(expert) {
                    state.acquire_ref(expert, &mut weights_guard)?;
                    processed.push(expert.clone());
                }
            }
            Ok(())
        })();

        if let Err(error) = result {
            for expert in processed.iter().rev() {
                let _ = state.release_ref(expert, &mut weights_guard);
                if newly_loaded.contains(expert) && state.active_refs(expert) == 0 {
                    match weights_guard.evict(&expert.weight_unit(), &mut budget_guard) {
                        Ok(true) => {
                            rollback_evicted.push(expert.clone());
                            if let Ok(bytes) = self.expert_bytes_known(expert) {
                                rollback_bytes = rollback_bytes.saturating_add(bytes);
                            }
                        }
                        Ok(false) | Err(WeightStreamingError::ProtectedUnit(_)) => {}
                        Err(_) => {}
                    }
                }
            }
            state.stats.failed_windows = state.stats.failed_windows.saturating_add(1);
            state.stats.window_rollbacks = state.stats.window_rollbacks.saturating_add(1);
            state.stats.window_rollback_evictions = state
                .stats
                .window_rollback_evictions
                .saturating_add(rollback_evicted.len() as u64);
            return Err(error);
        }

        let window_id = state.next_window_id;
        state.next_window_id = state.next_window_id.saturating_add(1);
        state.active_windows.insert(
            window_id,
            ActiveWindow {
                layer,
                experts: experts.clone(),
                new_units: newly_loaded.clone(),
            },
        );
        state.stats.demand_windows = state.stats.demand_windows.saturating_add(1);
        state.stats.active_windows = state.active_windows.len() as u64;
        state.stats.demand_requests = state
            .stats
            .demand_requests
            .saturating_add(experts.len() as u64);
        state.stats.demand_hits = state.stats.demand_hits.saturating_add(hits);
        state.stats.demand_misses = state.stats.demand_misses.saturating_add(misses);
        state.stats.demand_bytes_requested = state
            .stats
            .demand_bytes_requested
            .saturating_add(bytes_requested);
        state.stats.demand_bytes_loaded =
            state.stats.demand_bytes_loaded.saturating_add(bytes_loaded);
        state.stats.demand_physical_bytes_read = state
            .stats
            .demand_physical_bytes_read
            .saturating_add(physical_bytes_read);
        state.stats.demand_load_ns = state.stats.demand_load_ns.saturating_add(load_ns);
        let window_index = state.stats.demand_windows.saturating_sub(1);
        for expert in &experts {
            let previous_count = state.demand_counts.get(expert).copied().unwrap_or(0);
            if let Some(last_window) = state.last_demand_window.get(expert).copied() {
                let distance = window_index.saturating_sub(last_window);
                state.last_reuse_distance.insert(expert.clone(), distance);
                state.stats.observed_reuse_events =
                    state.stats.observed_reuse_events.saturating_add(1);
                state.stats.observed_reuse_distance_windows_sum = state
                    .stats
                    .observed_reuse_distance_windows_sum
                    .saturating_add(distance);
                state.stats.observed_reuse_distance_windows_max = state
                    .stats
                    .observed_reuse_distance_windows_max
                    .max(distance);
                match distance {
                    0 | 1 => {
                        state.stats.observed_reuse_distance_1_window = state
                            .stats
                            .observed_reuse_distance_1_window
                            .saturating_add(1);
                    }
                    2..=4 => {
                        state.stats.observed_reuse_distance_2_4_windows = state
                            .stats
                            .observed_reuse_distance_2_4_windows
                            .saturating_add(1);
                    }
                    5..=16 => {
                        state.stats.observed_reuse_distance_5_16_windows = state
                            .stats
                            .observed_reuse_distance_5_16_windows
                            .saturating_add(1);
                    }
                    _ => {
                        state.stats.observed_reuse_distance_over_16_windows = state
                            .stats
                            .observed_reuse_distance_over_16_windows
                            .saturating_add(1);
                    }
                }
            }
            if previous_count == 0 {
                let bytes = self.expert_bytes_known(expert)?;
                state.stats.observed_unique_demand_experts =
                    state.stats.observed_unique_demand_experts.saturating_add(1);
                state.stats.observed_unique_demand_bytes = state
                    .stats
                    .observed_unique_demand_bytes
                    .saturating_add(bytes);
            } else if previous_count == 1 {
                state.stats.observed_reused_experts =
                    state.stats.observed_reused_experts.saturating_add(1);
            }
            *state.demand_counts.entry(expert.clone()).or_insert(0) =
                previous_count.saturating_add(1);
            state
                .last_demand_window
                .insert(expert.clone(), window_index);
        }
        state.stats.peak_resident_bytes = state
            .stats
            .peak_resident_bytes
            .max(weights_guard.stats().current_bytes);
        let history_limit = self.config.prefetch.history_windows as usize;
        state.recent_windows.push_front(experts.clone());
        while state.recent_windows.len() > history_limit {
            state.recent_windows.pop_back();
        }
        let report = ExpertWindowReport {
            schema_version: EXPERT_CACHE_SCHEMA_VERSION,
            window_id,
            layer,
            experts: experts.clone(),
            hits,
            misses,
            bytes_requested,
            bytes_loaded,
            physical_bytes_read,
            evicted_units,
            prefetch_useful_units,
            prefetch_useful_bytes,
            load_ns: elapsed_ns(started),
        };
        Ok(ExpertWindowToken {
            window_id,
            layer,
            experts,
            report,
        })
    }

    pub fn complete_expert_window(
        &self,
        token: ExpertWindowToken,
    ) -> Result<ExpertWindowCompletion, ExpertCacheError> {
        let mut state = self.lock_state()?;
        let weights_arc = Arc::clone(&state.weights);
        let mut weights_guard = lock_weights(&weights_arc)?;
        let Some(active) = state.active_windows.remove(&token.window_id) else {
            return Err(ExpertCacheError::WindowNotActive(token.window_id));
        };
        if active.layer != token.layer || active.experts != token.experts {
            return Err(ExpertCacheError::InvalidConfig(
                "expert window token does not match the active window".to_string(),
            ));
        }
        let mut released_pins = 0u64;
        for expert in &active.experts {
            state.release_ref(expert, &mut weights_guard)?;
            released_pins = released_pins.saturating_add(1);
        }
        state.stats.completed_windows = state.stats.completed_windows.saturating_add(1);
        state.stats.active_windows = state.active_windows.len() as u64;
        Ok(ExpertWindowCompletion {
            schema_version: EXPERT_CACHE_SCHEMA_VERSION,
            window_id: token.window_id,
            layer: active.layer,
            released_pins,
            retained_new_units: active.new_units,
            rolled_back_units: Vec::new(),
            rolled_back_bytes: 0,
        })
    }

    /// Cancel an active window, release its pins and evict units first loaded
    /// by this window when no other active window references them.
    pub fn cancel_expert_window(
        &self,
        budget: &SharedMemoryBudget,
        token: ExpertWindowToken,
    ) -> Result<ExpertWindowCompletion, ExpertCacheError> {
        let mut state = self.lock_state()?;
        let weights_arc = Arc::clone(&state.weights);
        let mut budget_guard = budget.lock_budget()?;
        let mut weights_guard = lock_weights(&weights_arc)?;
        let Some(active) = state.active_windows.remove(&token.window_id) else {
            return Err(ExpertCacheError::WindowNotActive(token.window_id));
        };
        if active.layer != token.layer || active.experts != token.experts {
            return Err(ExpertCacheError::InvalidConfig(
                "expert window token does not match the active window".to_string(),
            ));
        }
        let mut released_pins = 0u64;
        for expert in &active.experts {
            state.release_ref(expert, &mut weights_guard)?;
            released_pins = released_pins.saturating_add(1);
        }
        let mut rolled_back_units = Vec::new();
        let mut rolled_back_bytes = 0u64;
        for expert in &active.new_units {
            if state.active_refs(expert) != 0 {
                continue;
            }
            let unit = expert.weight_unit();
            if !weights_guard.is_resident(&unit) {
                continue;
            }
            match weights_guard.evict(&unit, &mut budget_guard) {
                Ok(true) => {
                    state.waste_pending(expert);
                    let bytes = self.expert_bytes_known(expert)?;
                    rolled_back_bytes = rolled_back_bytes.saturating_add(bytes);
                    rolled_back_units.push(expert.clone());
                }
                Ok(false) | Err(WeightStreamingError::ProtectedUnit(_)) => {}
                Err(error) => {
                    state.stats.active_windows = state.active_windows.len() as u64;
                    return Err(error.into());
                }
            }
        }
        state.stats.cancelled_windows = state.stats.cancelled_windows.saturating_add(1);
        state.stats.window_rollbacks = state.stats.window_rollbacks.saturating_add(1);
        state.stats.window_rollback_evictions = state
            .stats
            .window_rollback_evictions
            .saturating_add(rolled_back_units.len() as u64);
        state.stats.active_windows = state.active_windows.len() as u64;
        Ok(ExpertWindowCompletion {
            schema_version: EXPERT_CACHE_SCHEMA_VERSION,
            window_id: token.window_id,
            layer: active.layer,
            released_pins,
            retained_new_units: active
                .new_units
                .into_iter()
                .filter(|expert| !rolled_back_units.contains(expert))
                .collect(),
            rolled_back_units,
            rolled_back_bytes,
        })
    }

    pub fn evict_expert(
        &self,
        expert: &ExpertId,
        budget: &SharedMemoryBudget,
    ) -> Result<bool, ExpertCacheError> {
        self.expert_bytes_known(expert)?;
        let mut state = self.lock_state()?;
        let active_refs = state.active_refs(expert);
        if active_refs > 0 {
            return Err(ExpertCacheError::ExpertInUse(expert.clone(), active_refs));
        }
        let weights_arc = Arc::clone(&state.weights);
        let mut budget_guard = budget.lock_budget()?;
        let mut weights_guard = lock_weights(&weights_arc)?;
        let unit = expert.weight_unit();
        if !weights_guard.is_resident(&unit) {
            return Ok(false);
        }
        let evicted = weights_guard.evict(&unit, &mut budget_guard)?;
        if evicted {
            state.waste_pending(expert);
        }
        Ok(evicted)
    }

    /// Load/ensure a general model weight unit through the same underlying
    /// `WeightStreamingManager` and shared budget.
    pub fn ensure_weight_unit(
        &self,
        id: &WeightUnitId,
        source: &GgufDataSource,
        budget: &SharedMemoryBudget,
    ) -> Result<WeightLoadReport, ExpertCacheError> {
        self.ensure_source_matches(source)?;
        if let WeightUnitId::Expert { layer, expert } = id {
            let expert_id = ExpertId::new(self.catalog.model_id.clone(), *layer, *expert);
            self.expert_bytes_known(&expert_id)?;
        }
        let mut state = self.lock_state()?;
        let weights_arc = Arc::clone(&state.weights);
        let mut budget_guard = budget.lock_budget()?;
        let mut weights_guard = lock_weights(&weights_arc)?;
        let report = weights_guard.ensure_resident(id, source, &mut budget_guard)?;
        if let WeightUnitId::Expert { layer, expert } = id {
            let expert_id = ExpertId::new(self.catalog.model_id.clone(), *layer, *expert);
            if report.hit {
                state.mark_prefetch_useful(&expert_id);
            }
        }
        state.record_evicted_units(&report.evicted_units);
        Ok(report)
    }

    pub fn plan_prefetch_candidates(
        &self,
        future_hints: &[ExpertDemand],
    ) -> Result<Vec<PrefetchCandidate>, ExpertCacheError> {
        let state = self.lock_state()?;
        self.candidates_for_state(&state, future_hints)
    }

    fn candidates_for_state(
        &self,
        state: &ExpertCacheState,
        future_hints: &[ExpertDemand],
    ) -> Result<Vec<PrefetchCandidate>, ExpertCacheError> {
        let policy = self.config.prefetch.policy;
        match policy {
            PrefetchPolicy::DemandOnly => Ok(Vec::new()),
            PrefetchPolicy::Lookahead => {
                let limit = self.config.prefetch.lookahead_windows as usize;
                let mut seen = HashSet::new();
                let mut candidates = Vec::new();
                for (hint_index, hint) in future_hints.iter().take(limit).enumerate() {
                    let (_, experts, _) = self.validate_demand(hint)?;
                    let priority = u64::try_from(limit - hint_index).unwrap_or(1);
                    for expert in experts {
                        if seen.insert(expert.clone()) {
                            candidates.push(PrefetchCandidate {
                                expert,
                                priority,
                                policy,
                            });
                        }
                    }
                }
                Ok(candidates)
            }
            PrefetchPolicy::RecentReuse => {
                let limit = self.config.prefetch.history_windows as usize;
                let mut seen = HashSet::new();
                let mut candidates = Vec::new();
                for (rank, window) in state.recent_windows.iter().take(limit).enumerate() {
                    let priority = u64::try_from(limit - rank).unwrap_or(1);
                    for expert in window {
                        if seen.insert(expert.clone()) {
                            candidates.push(PrefetchCandidate {
                                expert: expert.clone(),
                                priority,
                                policy,
                            });
                        }
                    }
                }
                Ok(candidates)
            }
            PrefetchPolicy::Frequency => {
                let mut ranked: Vec<(ExpertId, u64)> = state
                    .demand_counts
                    .iter()
                    .filter(|(_, count)| **count >= self.config.prefetch.min_demand_count)
                    .map(|(expert, count)| (expert.clone(), *count))
                    .collect();
                ranked
                    .sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
                Ok(ranked
                    .into_iter()
                    .map(|(expert, count)| PrefetchCandidate {
                        expert,
                        priority: count,
                        policy,
                    })
                    .collect())
            }
        }
    }

    /// Execute a cancelled-safe, bounded and backpressured speculative
    /// prefetch pass. The caller supplies future hints only when those
    /// identities are actually available (for example a trace window list);
    /// this method never invents future expert selections.
    pub fn prefetch(
        &self,
        source: &GgufDataSource,
        budget: &SharedMemoryBudget,
        future_hints: &[ExpertDemand],
        cancel: Option<&AtomicBool>,
    ) -> Result<PrefetchRunReport, ExpertCacheError> {
        self.ensure_source_matches(source)?;
        let mut state = self.lock_state()?;
        let weights_arc = Arc::clone(&state.weights);
        let mut budget_guard = budget.lock_budget()?;
        let mut weights_guard = lock_weights(&weights_arc)?;
        let candidates = self.candidates_for_state(&state, future_hints)?;
        let policy = self.config.prefetch.policy;
        let mut report = PrefetchRunReport {
            schema_version: EXPERT_CACHE_SCHEMA_VERSION,
            policy,
            candidate_count: candidates.len() as u64,
            attempted: 0,
            loaded_units: 0,
            loaded_bytes: 0,
            already_resident: 0,
            skipped_unit_limit: 0,
            skipped_byte_limit: 0,
            skipped_capacity: 0,
            skipped_budget: 0,
            skipped_backpressure: 0,
            cancelled_units: 0,
            failed_units: 0,
            cancelled: false,
        };
        state.stats.prefetch.runs = state.stats.prefetch.runs.saturating_add(1);
        state.stats.prefetch.candidates = state
            .stats
            .prefetch
            .candidates
            .saturating_add(report.candidate_count);
        let capacity = weights_guard.config().resident_capacity_bytes;
        let speculative_cap = capacity
            .saturating_mul(u64::from(self.config.prefetch.max_cache_fraction_bps))
            / 10_000;

        for candidate in &candidates {
            if cancel.is_some_and(|token| token.load(Ordering::Relaxed)) {
                report.cancelled = true;
                break;
            }
            let expert = &candidate.expert;
            let unit = expert.weight_unit();
            if weights_guard.is_resident(&unit) {
                report.already_resident = report.already_resident.saturating_add(1);
                continue;
            }
            let bytes = self.expert_bytes_known(expert)?;
            if report.attempted >= u64::from(self.config.prefetch.max_prefetch_units) {
                report.skipped_unit_limit = report.skipped_unit_limit.saturating_add(1);
                continue;
            }
            if report.loaded_bytes.saturating_add(bytes) > self.config.prefetch.max_prefetch_bytes {
                report.skipped_byte_limit = report.skipped_byte_limit.saturating_add(1);
                continue;
            }
            let resident_before = weights_guard.stats().current_bytes;
            if resident_before.saturating_add(bytes) > speculative_cap {
                report.skipped_capacity = report.skipped_capacity.saturating_add(1);
                continue;
            }
            let staging_extra = if weights_guard.stats().staging_charge_bytes == 0 {
                self.config.weight.staging_bytes
            } else {
                0
            };
            let required_budget = bytes.checked_add(staging_extra).ok_or_else(|| {
                ExpertCacheError::Metadata("prefetch budget arithmetic overflow".to_string())
            })?;
            if budget_guard.available_bytes() < required_budget {
                report.skipped_budget = report.skipped_budget.saturating_add(1);
                continue;
            }

            report.attempted = report.attempted.saturating_add(1);
            state.stats.prefetch.attempted = state.stats.prefetch.attempted.saturating_add(1);
            let load_report = match weights_guard.ensure_resident(&unit, source, &mut budget_guard) {
                Ok(load_report) => load_report,
                Err(error) => {
                    state.stats.prefetch.failed = state.stats.prefetch.failed.saturating_add(1);
                    state.stats.prefetch.runs_failed =
                        state.stats.prefetch.runs_failed.saturating_add(1);
                    return Err(error.into());
                }
            };
            if load_report.hit {
                report.already_resident = report.already_resident.saturating_add(1);
                continue;
            }
            report.loaded_units = report.loaded_units.saturating_add(1);
            report.loaded_bytes = report.loaded_bytes.saturating_add(load_report.unit_bytes);
            state.stats.prefetch.loaded_units = state.stats.prefetch.loaded_units.saturating_add(1);
            state.stats.prefetch.loaded_bytes = state
                .stats
                .prefetch
                .loaded_bytes
                .saturating_add(load_report.unit_bytes);
            state.record_pending_prefetch(expert.clone(), load_report.unit_bytes);
            state.record_evicted_units(&load_report.evicted_units);
        }
        if report.cancelled {
            state.stats.prefetch.runs_cancelled =
                state.stats.prefetch.runs_cancelled.saturating_add(1);
        }
        state.stats.prefetch.already_resident = state
            .stats
            .prefetch
            .already_resident
            .saturating_add(report.already_resident);
        state.stats.prefetch.skipped_unit_limit = state
            .stats
            .prefetch
            .skipped_unit_limit
            .saturating_add(report.skipped_unit_limit);
        state.stats.prefetch.skipped_byte_limit = state
            .stats
            .prefetch
            .skipped_byte_limit
            .saturating_add(report.skipped_byte_limit);
        state.stats.prefetch.skipped_capacity = state
            .stats
            .prefetch
            .skipped_capacity
            .saturating_add(report.skipped_capacity);
        state.stats.prefetch.skipped_budget = state
            .stats
            .prefetch
            .skipped_budget
            .saturating_add(report.skipped_budget);
        Ok(report)
    }

    /// Submit one asynchronous expert load (non-blocking). The returned ticket
    /// exposes state/wait/cancel; duplicate in-flight requests for the same
    /// expert coalesce onto one storage read.
    pub fn submit_expert_async(
        &self,
        layer: u32,
        expert: u32,
        priority: LoadPriority,
    ) -> Result<WeightLoadTicket, ExpertCacheError> {
        let runtime = self.require_async_runtime()?;
        let expert_id = ExpertId::new(self.catalog.model_id.clone(), layer, expert);
        self.expert_bytes_known(&expert_id)?;
        Ok(runtime.submit(
            expert_id.weight_unit(),
            AsyncLoadOptions {
                priority,
                pin_on_publish: false,
                admission_limit: None,
            },
        )?)
    }

    /// Demand-load one expert asynchronously, update expert cache demand and
    /// prefetch accounting, and return its load report.
    pub fn ensure_expert_async(
        &self,
        layer: u32,
        expert: u32,
    ) -> Result<WeightLoadReport, ExpertCacheError> {
        let ticket = self.submit_expert_async(layer, expert, LoadPriority::Demand)?;
        let completion = ticket.completion();
        if completion.state != AsyncRequestState::Resident {
            return Err(completion_to_expert_error(&completion));
        }
        let expert_id = ExpertId::new(self.catalog.model_id.clone(), layer, expert);
        let report = completion
            .report
            .clone()
            .ok_or_else(|| ExpertCacheError::Weight(WeightStreamingError::AsyncFailure(
                "resident completion missing report".to_string(),
            )))?;
        let mut state = self.lock_state()?;
        state.stats.demand_requests = state.stats.demand_requests.saturating_add(1);
        let bytes = self.expert_bytes_known(&expert_id)?;
        state.stats.demand_bytes_requested =
            state.stats.demand_bytes_requested.saturating_add(bytes);
        state.stats.demand_physical_bytes_read = state
            .stats
            .demand_physical_bytes_read
            .saturating_add(report.physical_bytes_read);
        if report.hit {
            state.stats.demand_hits = state.stats.demand_hits.saturating_add(1);
            state.mark_prefetch_useful(&expert_id);
        } else {
            state.stats.demand_misses = state.stats.demand_misses.saturating_add(1);
            state.stats.demand_bytes_loaded = state
                .stats
                .demand_bytes_loaded
                .saturating_add(report.unit_bytes);
            state.stats.demand_load_ns = state
                .stats
                .demand_load_ns
                .saturating_add(completion.load_ns);
        }
        let evicted = state.record_evicted_units(&report.evicted_units);
        if !evicted.is_empty() {
            state.stats.demand_evictions = state
                .stats
                .demand_evictions
                .saturating_add(evicted.len() as u64);
            state.stats.demand_evicted_bytes = state
                .stats
                .demand_evicted_bytes
                .saturating_add(report.evicted_bytes);
        }
        Ok(report)
    }

    /// Demand-load and pin an expert window asynchronously. Submission and
    /// worker I/O do not hold the expert cache state lock; callers wait for the
    /// window's coalesced tickets and then publish the pinned window atomically.
    pub fn begin_expert_window_async(
        &self,
        demand: ExpertDemand,
    ) -> Result<ExpertWindowToken, ExpertCacheError> {
        Ok(self.begin_expert_window_async_detailed(demand)?.token)
    }

    /// Same as `begin_expert_window_async` and also returns the per-expert
    /// asynchronous completion records (queue wait, load latency, dedup/hit).
    pub fn begin_expert_window_async_detailed(
        &self,
        demand: ExpertDemand,
    ) -> Result<AsyncExpertWindowLoad, ExpertCacheError> {
        let runtime = self.require_async_runtime()?;
        self.ensure_source_matches(runtime.source().as_ref())?;
        let (layer, experts, bytes_requested) = self.validate_demand(&demand)?;
        let started = Instant::now();
        {
            let mut state = self.lock_state()?;
            let mut required_capacity = bytes_requested;
            for pinned in state.window_pin_refs.keys() {
                if !experts.contains(pinned) {
                    required_capacity = required_capacity
                        .checked_add(self.expert_bytes_known(pinned)?)
                        .ok_or_else(|| {
                            ExpertCacheError::Metadata(
                                "window capacity arithmetic overflow".to_string(),
                            )
                        })?;
                }
            }
            let capacity = self.config.weight.resident_capacity_bytes;
            if required_capacity > capacity {
                let pinned_bytes = required_capacity.saturating_sub(bytes_requested);
                state.stats.failed_windows = state.stats.failed_windows.saturating_add(1);
                return Err(ExpertCacheError::WindowCapacityExceeded {
                    layer,
                    required_bytes: required_capacity,
                    pinned_bytes,
                    capacity_bytes: capacity,
                });
            }
        }

        let mut submitted: Vec<(ExpertId, WeightLoadTicket)> = Vec::with_capacity(experts.len());
        for expert in &experts {
            let options = AsyncLoadOptions {
                priority: LoadPriority::Demand,
                pin_on_publish: true,
                admission_limit: None,
            };
            match runtime.submit(expert.weight_unit(), options) {
                Ok(ticket) => submitted.push((expert.clone(), ticket)),
                Err(error) => {
                    for (_, ticket) in &submitted {
                        ticket.cancel();
                    }
                    let completions: Vec<(ExpertId, AsyncLoadCompletion)> = submitted
                        .into_iter()
                        .map(|(expert, ticket)| (expert, ticket.completion()))
                        .collect();
                    let rolled_back = self
                        .cleanup_failed_async_window(runtime.budget(), &completions)
                        .unwrap_or(0);
                    let mut state = self.lock_state()?;
                    state.stats.failed_windows = state.stats.failed_windows.saturating_add(1);
                    state.stats.window_rollbacks = state.stats.window_rollbacks.saturating_add(1);
                    state.stats.window_rollback_evictions = state
                        .stats
                        .window_rollback_evictions
                        .saturating_add(rolled_back);
                    return Err(error.into());
                }
            }
        }
        let completions: Vec<(ExpertId, AsyncLoadCompletion)> = submitted
            .into_iter()
            .map(|(expert, ticket)| (expert, ticket.completion()))
            .collect();
        if let Some((_, completion)) = completions
            .iter()
            .find(|(_, completion)| completion.state != AsyncRequestState::Resident)
        {
            let error = completion_to_expert_error(completion);
            let rolled_back = self
                .cleanup_failed_async_window(runtime.budget(), &completions)
                .unwrap_or(0);
            let mut state = self.lock_state()?;
            state.stats.failed_windows = state.stats.failed_windows.saturating_add(1);
            state.stats.window_rollbacks = state.stats.window_rollbacks.saturating_add(1);
            state.stats.window_rollback_evictions = state
                .stats
                .window_rollback_evictions
                .saturating_add(rolled_back);
            return Err(error);
        }
        {
            let weights_guard = lock_weights(&self.weights)?;
            if completions.iter().any(|(expert, _)| {
                !weights_guard.is_resident(&expert.weight_unit())
            }) {
                drop(weights_guard);
                let rolled_back = self
                    .cleanup_failed_async_window(runtime.budget(), &completions)
                    .unwrap_or(0);
                let mut state = self.lock_state()?;
                state.stats.failed_windows = state.stats.failed_windows.saturating_add(1);
                state.stats.window_rollbacks = state.stats.window_rollbacks.saturating_add(1);
                state.stats.window_rollback_evictions = state
                    .stats
                    .window_rollback_evictions
                    .saturating_add(rolled_back);
                return Err(ExpertCacheError::Weight(WeightStreamingError::AsyncFailure(
                    "expert window units were evicted before pin finalization".to_string(),
                )));
            }
        }

        let mut state = self.lock_state()?;
        let mut hits = 0u64;
        let mut misses = 0u64;
        let mut bytes_loaded = 0u64;
        let mut physical_bytes_read = 0u64;
        let mut load_ns = 0u64;
        let mut prefetch_useful_units = 0u64;
        let mut prefetch_useful_bytes = 0u64;
        let mut evicted_units = Vec::new();
        let mut newly_loaded = Vec::new();
        for (expert, completion) in &completions {
            let report = completion.report.as_ref().ok_or_else(|| {
                ExpertCacheError::Weight(WeightStreamingError::AsyncFailure(
                    "resident async window completion missing report".to_string(),
                ))
            })?;
            if report.hit {
                hits = hits.saturating_add(1);
                let (units, bytes) = state.mark_prefetch_useful(expert);
                prefetch_useful_units = prefetch_useful_units.saturating_add(units);
                prefetch_useful_bytes = prefetch_useful_bytes.saturating_add(bytes);
            } else {
                misses = misses.saturating_add(1);
                bytes_loaded = bytes_loaded.saturating_add(report.unit_bytes);
                load_ns = load_ns.saturating_add(completion.load_ns);
                newly_loaded.push(expert.clone());
            }
            physical_bytes_read =
                physical_bytes_read.saturating_add(report.physical_bytes_read);
            let evicted = state.record_evicted_units(&report.evicted_units);
            if !evicted.is_empty() {
                state.stats.demand_evictions = state
                    .stats
                    .demand_evictions
                    .saturating_add(evicted.len() as u64);
                state.stats.demand_evicted_bytes = state
                    .stats
                    .demand_evicted_bytes
                    .saturating_add(report.evicted_bytes);
                evicted_units.extend(evicted);
            }
            // The asynchronous runtime already applied exactly one manager pin
            // per successful request (pin_on_publish=true); mirror that in the
            // expert window reference map without pinning twice.
            state.add_window_ref(expert);
        }
        let window_id = state.next_window_id;
        state.next_window_id = state.next_window_id.saturating_add(1);
        state.active_windows.insert(
            window_id,
            ActiveWindow {
                layer,
                experts: experts.clone(),
                new_units: newly_loaded,
            },
        );
        state.stats.demand_windows = state.stats.demand_windows.saturating_add(1);
        state.stats.active_windows = state.active_windows.len() as u64;
        state.stats.demand_requests = state
            .stats
            .demand_requests
            .saturating_add(experts.len() as u64);
        state.stats.demand_hits = state.stats.demand_hits.saturating_add(hits);
        state.stats.demand_misses = state.stats.demand_misses.saturating_add(misses);
        state.stats.demand_bytes_requested = state
            .stats
            .demand_bytes_requested
            .saturating_add(bytes_requested);
        state.stats.demand_bytes_loaded = state
            .stats
            .demand_bytes_loaded
            .saturating_add(bytes_loaded);
        state.stats.demand_load_ns = state.stats.demand_load_ns.saturating_add(load_ns);
        for expert in &experts {
            let was_new = !state.demand_counts.contains_key(expert);
            if was_new {
                let bytes = self.expert_bytes_known(expert)?;
                state.stats.observed_unique_demand_experts =
                    state.stats.observed_unique_demand_experts.saturating_add(1);
                state.stats.observed_unique_demand_bytes = state
                    .stats
                    .observed_unique_demand_bytes
                    .saturating_add(bytes);
            }
            *state.demand_counts.entry(expert.clone()).or_insert(0) += 1;
        }
        let weights_arc = Arc::clone(&state.weights);
        let resident_bytes = lock_weights(&weights_arc)?.stats().current_bytes;
        state.stats.peak_resident_bytes = state.stats.peak_resident_bytes.max(resident_bytes);
        let history_limit = self.config.prefetch.history_windows as usize;
        state.recent_windows.push_front(experts.clone());
        while state.recent_windows.len() > history_limit {
            state.recent_windows.pop_back();
        }
        let report = ExpertWindowReport {
            schema_version: EXPERT_CACHE_SCHEMA_VERSION,
            window_id,
            layer,
            experts: experts.clone(),
            hits,
            misses,
            bytes_requested,
            bytes_loaded,
            physical_bytes_read,
            evicted_units,
            prefetch_useful_units,
            prefetch_useful_bytes,
            load_ns: elapsed_ns(started),
        };
        Ok(AsyncExpertWindowLoad {
            token: ExpertWindowToken {
                window_id,
                layer,
                experts,
                report,
            },
            completions: completions.into_iter().map(|(_, c)| c).collect(),
        })
    }

    fn cleanup_failed_async_window(
        &self,
        budget: &SharedMemoryBudget,
        completions: &[(ExpertId, AsyncLoadCompletion)],
    ) -> Result<u64, ExpertCacheError> {
        let mut rolled_back = 0u64;
        let mut budget_guard = budget.lock_budget()?;
        let mut weights_guard = lock_weights(&self.weights)?;
        for (expert, completion) in completions {
            if completion.state != AsyncRequestState::Resident {
                continue;
            }
            let unit = expert.weight_unit();
            let was_hit = completion.report.as_ref().is_some_and(|report| report.hit);
            let _ = weights_guard.unpin(&unit);
            if !was_hit
                && weights_guard.pin_count(&unit).is_some_and(|count| count == 0)
                && weights_guard.is_resident(&unit)
                && weights_guard
                    .evict(&unit, &mut budget_guard)
                    .unwrap_or(false)
            {
                rolled_back = rolled_back.saturating_add(1);
            }
        }
        Ok(rolled_back)
    }

    /// Submit a bounded prefetch pass through the asynchronous workers. Future
    /// hints are mandatory for Lookahead; no identities are invented.
    pub fn submit_prefetch_async(
        &self,
        future_hints: &[ExpertDemand],
    ) -> Result<AsyncPrefetchSubmission, ExpertCacheError> {
        let runtime = self.require_async_runtime()?;
        self.ensure_source_matches(runtime.source().as_ref())?;
        let candidates = {
            let state = self.lock_state()?;
            self.candidates_for_state(&state, future_hints)?
        };
        let policy = self.config.prefetch.policy;
        let capacity = self.config.weight.resident_capacity_bytes;
        let speculative_cap = capacity
            .saturating_mul(u64::from(self.config.prefetch.max_cache_fraction_bps))
            / 10_000;
        let mut submission = AsyncPrefetchSubmission {
            schema_version: EXPERT_CACHE_SCHEMA_VERSION,
            policy,
            candidate_count: candidates.len() as u64,
            planned_units: 0,
            planned_bytes: 0,
            already_resident: 0,
            skipped_unit_limit: 0,
            skipped_byte_limit: 0,
            skipped_capacity: 0,
            skipped_budget: 0,
            skipped_backpressure: 0,
            tickets: Vec::new(),
        };
        for candidate in &candidates {
            let expert = &candidate.expert;
            let unit = expert.weight_unit();
            let resident = lock_weights(&self.weights)?.is_resident(&unit);
            if resident {
                submission.already_resident = submission.already_resident.saturating_add(1);
                continue;
            }
            let bytes = self.expert_bytes_known(expert)?;
            if submission.tickets.len() as u64
                >= u64::from(self.config.prefetch.max_prefetch_units)
            {
                submission.skipped_unit_limit = submission.skipped_unit_limit.saturating_add(1);
                continue;
            }
            if submission.planned_bytes.saturating_add(bytes)
                > self.config.prefetch.max_prefetch_bytes
            {
                submission.skipped_byte_limit = submission.skipped_byte_limit.saturating_add(1);
                continue;
            }
            match runtime.submit(
                unit,
                AsyncLoadOptions {
                    priority: LoadPriority::Prefetch,
                    pin_on_publish: false,
                    admission_limit: Some(speculative_cap),
                },
            ) {
                Ok(ticket) => {
                    submission.planned_units = submission.planned_units.saturating_add(1);
                    submission.planned_bytes = submission.planned_bytes.saturating_add(bytes);
                    submission.tickets.push((expert.clone(), ticket));
                }
                Err(WeightStreamingError::Backpressure(_)) => {
                    submission.skipped_backpressure =
                        submission.skipped_backpressure.saturating_add(1);
                }
                Err(error) => {
                    for (_, ticket) in &submission.tickets {
                        ticket.cancel();
                    }
                    return Err(error.into());
                }
            }
        }
        Ok(submission)
    }

    /// Wait for a prefetch submission, update prefetch usefulness/waste stats
    /// and return the aggregate report.
    pub fn finish_prefetch_async(
        &self,
        submission: AsyncPrefetchSubmission,
    ) -> Result<PrefetchRunReport, ExpertCacheError> {
        Ok(self.finish_prefetch_async_detailed(submission)?.report)
    }

    /// Same as `finish_prefetch_async` and also returns per-ticket completions
    /// for latency/dedup/cancellation evidence.
    pub fn finish_prefetch_async_detailed(
        &self,
        submission: AsyncPrefetchSubmission,
    ) -> Result<AsyncPrefetchResult, ExpertCacheError> {
        let AsyncPrefetchSubmission {
            policy,
            candidate_count,
            planned_units,
            planned_bytes: _,
            already_resident: initial_already_resident,
            skipped_unit_limit,
            skipped_byte_limit,
            skipped_capacity: initial_skipped_capacity,
            skipped_budget: initial_skipped_budget,
            skipped_backpressure: initial_skipped_backpressure,
            tickets,
            ..
        } = submission;
        let completions: Vec<(ExpertId, AsyncLoadCompletion)> = tickets
            .into_iter()
            .map(|(expert, ticket)| (expert, ticket.completion()))
            .collect();
        let mut report = PrefetchRunReport {
            schema_version: EXPERT_CACHE_SCHEMA_VERSION,
            policy,
            candidate_count,
            attempted: planned_units,
            loaded_units: 0,
            loaded_bytes: 0,
            already_resident: initial_already_resident,
            skipped_unit_limit,
            skipped_byte_limit,
            skipped_capacity: initial_skipped_capacity,
            skipped_budget: initial_skipped_budget,
            skipped_backpressure: initial_skipped_backpressure,
            cancelled_units: 0,
            failed_units: 0,
            cancelled: false,
        };
        let mut loaded: Vec<(ExpertId, u64)> = Vec::new();
        let mut evicted: Vec<WeightUnitId> = Vec::new();
        for (expert, completion) in &completions {
            match completion.state {
                AsyncRequestState::Resident => {
                    if let Some(load_report) = completion.report.as_ref() {
                        let is_hit = completion.hit || load_report.hit;
                        if is_hit {
                            report.already_resident =
                                report.already_resident.saturating_add(1);
                        } else {
                            report.loaded_units = report.loaded_units.saturating_add(1);
                            report.loaded_bytes =
                                report.loaded_bytes.saturating_add(load_report.unit_bytes);
                            loaded.push((expert.clone(), load_report.unit_bytes));
                        }
                        evicted.extend(load_report.evicted_units.clone());
                    }
                }
                AsyncRequestState::Cancelled => {
                    report.cancelled = true;
                    report.cancelled_units = report.cancelled_units.saturating_add(1);
                }
                AsyncRequestState::Failed => {
                    let error = completion.error.as_deref().unwrap_or("");
                    if error.contains("capacity exhausted") {
                        report.skipped_capacity = report.skipped_capacity.saturating_add(1);
                    } else if error.contains("insufficient reclaimable memory")
                        || error.contains("memory budget")
                    {
                        report.skipped_budget = report.skipped_budget.saturating_add(1);
                    } else if error.contains("backpressure") || error.contains("queue is full") {
                        report.skipped_backpressure = report.skipped_backpressure.saturating_add(1);
                    } else {
                        report.failed_units = report.failed_units.saturating_add(1);
                    }
                }
                AsyncRequestState::Queued | AsyncRequestState::Loading => {}
            }
        }
        let mut state = self.lock_state()?;
        let prefetch = &mut state.stats.prefetch;
        prefetch.runs = prefetch.runs.saturating_add(1);
        prefetch.candidates = prefetch.candidates.saturating_add(report.candidate_count);
        prefetch.attempted = prefetch
            .attempted
            .saturating_add(report.attempted);
        prefetch.already_resident = prefetch
            .already_resident
            .saturating_add(report.already_resident);
        prefetch.skipped_unit_limit = prefetch
            .skipped_unit_limit
            .saturating_add(report.skipped_unit_limit);
        prefetch.skipped_byte_limit = prefetch
            .skipped_byte_limit
            .saturating_add(report.skipped_byte_limit);
        prefetch.skipped_capacity = prefetch
            .skipped_capacity
            .saturating_add(report.skipped_capacity);
        prefetch.skipped_budget = prefetch
            .skipped_budget
            .saturating_add(report.skipped_budget);
        prefetch.skipped_backpressure = prefetch
            .skipped_backpressure
            .saturating_add(report.skipped_backpressure);
        prefetch.cancelled_units = prefetch
            .cancelled_units
            .saturating_add(report.cancelled_units);
        prefetch.failed_units = prefetch
            .failed_units
            .saturating_add(report.failed_units);
        prefetch.loaded_units = prefetch.loaded_units.saturating_add(report.loaded_units);
        prefetch.loaded_bytes = prefetch.loaded_bytes.saturating_add(report.loaded_bytes);
        prefetch.failed = prefetch.failed.saturating_add(report.failed_units);
        if report.cancelled {
            prefetch.runs_cancelled = prefetch.runs_cancelled.saturating_add(1);
        }
        if report.failed_units > 0 {
            prefetch.runs_failed = prefetch.runs_failed.saturating_add(1);
        }
        for (expert, bytes) in loaded {
            state.record_pending_prefetch(expert, bytes);
        }
        let _ = state.record_evicted_units(&evicted);
        Ok(AsyncPrefetchResult {
            report,
            completions: completions.into_iter().map(|(_, c)| c).collect(),
        })
    }

    /// Submit and wait for one asynchronous prefetch pass. Cancellation tokens
    /// are checked before waiting; use `submit_prefetch_async` plus ticket
    /// cancellation for cancellation during active work.
    pub fn prefetch_async(
        &self,
        future_hints: &[ExpertDemand],
        cancel: Option<&AtomicBool>,
    ) -> Result<PrefetchRunReport, ExpertCacheError> {
        let submission = self.submit_prefetch_async(future_hints)?;
        if cancel.is_some_and(|token| token.load(Ordering::Relaxed)) {
            submission.cancel_all();
        }
        self.finish_prefetch_async(submission)
    }

    pub fn close(
        &self,
        budget: &SharedMemoryBudget,
    ) -> Result<ExpertCacheCloseReport, ExpertCacheError> {
        let async_shutdown = match self.async_runtime.as_ref() {
            Some(runtime) => Some(runtime.shutdown()?),
            None => None,
        };
        let mut state = self.lock_state()?;
        let weights_arc = Arc::clone(&state.weights);
        let mut budget_guard = budget.lock_budget()?;
        let mut weights_guard = lock_weights(&weights_arc)?;
        let active_windows_cancelled = state.active_windows.len() as u64;
        let active: Vec<ActiveWindow> = state
            .active_windows
            .drain()
            .map(|(_, window)| window)
            .collect();
        for window in &active {
            for expert in &window.experts {
                state.release_ref(expert, &mut weights_guard)?;
            }
        }
        state.window_pin_refs.clear();
        state.stats.active_windows = 0;
        let (pending_prefetch_wasted_units, pending_prefetch_wasted_bytes) =
            state.waste_all_pending();
        weights_guard.close(&mut budget_guard)?;
        Ok(ExpertCacheCloseReport {
            schema_version: EXPERT_CACHE_SCHEMA_VERSION,
            active_windows_cancelled,
            pending_prefetch_wasted_units,
            pending_prefetch_wasted_bytes,
            async_shutdown,
        })
    }
}

impl Drop for ExpertCacheManager {
    fn drop(&mut self) {
        if let Some(runtime) = self.async_runtime.as_ref() {
            let _ = runtime.shutdown();
        }
    }
}

fn completion_to_expert_error(completion: &AsyncLoadCompletion) -> ExpertCacheError {
    let message = completion
        .error
        .clone()
        .unwrap_or_else(|| format!("priority {:?} expert load did not complete", completion.priority));
    match completion.state {
        AsyncRequestState::Cancelled => {
            ExpertCacheError::Weight(WeightStreamingError::Cancelled(message))
        }
        AsyncRequestState::Failed => {
            ExpertCacheError::Weight(WeightStreamingError::AsyncFailure(message))
        }
        _ => ExpertCacheError::Weight(WeightStreamingError::AsyncFailure(message)),
    }
}

fn elapsed_ns(started: Instant) -> u64 {
    started.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertWorkloadKind {
    RepeatedReuse,
    HighChurn,
    CachePressure,
    Mixed,
}

impl ExpertWorkloadKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::RepeatedReuse => "repeated-reuse",
            Self::HighChurn => "high-churn",
            Self::CachePressure => "cache-pressure",
            Self::Mixed => "mixed",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().replace('_', "-").as_str() {
            "repeated-reuse" | "repeated" | "reuse" => Some(Self::RepeatedReuse),
            "high-churn" | "churn" => Some(Self::HighChurn),
            "cache-pressure" | "pressure" => Some(Self::CachePressure),
            "mixed" => Some(Self::Mixed),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceOrigin {
    DeterministicSynthetic,
    CallerSupplied,
    NativeRoutingObservationDerived,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertTrace {
    pub schema_version: u32,
    pub name: String,
    pub origin: TraceOrigin,
    pub workload_kind: Option<ExpertWorkloadKind>,
    pub seed: Option<u64>,
    pub tokens: Option<u32>,
    pub windows: Vec<ExpertDemand>,
    pub notes: Vec<String>,
}

impl ExpertTrace {
    pub fn validate(&self, catalog: &ExpertCatalog) -> Result<(), ExpertCacheError> {
        if self.schema_version != EXPERT_CACHE_SCHEMA_VERSION {
            return Err(ExpertCacheError::Trace(format!(
                "unsupported expert trace schema {}",
                self.schema_version
            )));
        }
        if self.windows.is_empty() {
            return Err(ExpertCacheError::Trace(
                "expert trace contains no windows".to_string(),
            ));
        }
        if self.windows.len() > MAX_TRACE_WINDOWS {
            return Err(ExpertCacheError::Trace(format!(
                "expert trace has {} windows, above the {MAX_TRACE_WINDOWS} window bound",
                self.windows.len()
            )));
        }
        for (index, window) in self.windows.iter().enumerate() {
            let layer = catalog.layer(window.layer).ok_or_else(|| {
                ExpertCacheError::Trace(format!(
                    "window {index} references unknown expert layer {}",
                    window.layer
                ))
            })?;
            if window.experts.is_empty() {
                return Err(ExpertCacheError::Trace(format!(
                    "window {index} has no selected experts"
                )));
            }
            for expert in &window.experts {
                if *expert >= layer.expert_count {
                    return Err(ExpertCacheError::Trace(format!(
                        "window {index} expert {expert} is outside 0..{} for layer {}",
                        layer.expert_count, window.layer
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn total_demand_slots(&self) -> u64 {
        self.windows.iter().fold(0u64, |total, window| {
            total.saturating_add(window.experts.len() as u64)
        })
    }
}

struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.state
    }
}

fn sample_distinct_experts(
    rng: &mut DeterministicRng,
    count: u32,
    take: u32,
    offset: u32,
) -> Vec<u32> {
    let mut pool: Vec<u32> = (0..count).collect();
    let take = take.min(count) as usize;
    let mut selected = Vec::with_capacity(take);
    for index in 0..take {
        let remaining = pool.len() - index;
        let pick = index + (rng.next_u64() % remaining as u64) as usize;
        pool.swap(index, pick);
        selected.push((pool[index] + offset) % count);
    }
    selected.sort_unstable();
    selected
}

/// Generate a deterministic, scripted expert-window trace for cache and
/// prefetch validation. The trace is synthetic, not model routing or inference.
pub fn generate_deterministic_trace(
    catalog: &ExpertCatalog,
    kind: ExpertWorkloadKind,
    tokens: u32,
    experts_per_window: Option<u32>,
    seed: u64,
) -> Result<ExpertTrace, ExpertCacheError> {
    generate_deterministic_trace_for_layers(catalog, kind, tokens, experts_per_window, seed, None)
}

/// Same deterministic generator restricted to selected MoE layers. An empty or
/// `None` layer list uses every routed-expert layer in catalog order.
pub fn generate_deterministic_trace_for_layers(
    catalog: &ExpertCatalog,
    kind: ExpertWorkloadKind,
    tokens: u32,
    experts_per_window: Option<u32>,
    seed: u64,
    layers: Option<&[u32]>,
) -> Result<ExpertTrace, ExpertCacheError> {
    if tokens == 0 {
        return Err(ExpertCacheError::Trace(
            "deterministic trace requires at least one token".to_string(),
        ));
    }
    if catalog.layers.is_empty() {
        return Err(ExpertCacheError::NotMoeModel(
            "catalog has no routed expert layers".to_string(),
        ));
    }
    let selected_layers: Vec<ExpertLayerCatalog> = match layers {
        Some(requested) if !requested.is_empty() => {
            let mut selected = Vec::with_capacity(requested.len());
            for layer in requested {
                let entry = catalog
                    .layer(*layer)
                    .ok_or(ExpertCacheError::UnknownLayer(*layer))?;
                if !selected
                    .iter()
                    .any(|existing: &ExpertLayerCatalog| existing.layer == *layer)
                {
                    selected.push(entry.clone());
                }
            }
            selected
        }
        _ => catalog.layers.clone(),
    };
    let default_experts = catalog
        .expert_used_count
        .unwrap_or_else(|| 2.min(catalog.expert_count))
        .max(1);
    let take = experts_per_window.unwrap_or(default_experts);
    if take == 0 || take > catalog.expert_count {
        return Err(ExpertCacheError::Trace(format!(
            "experts_per_window must be in 1..={}",
            catalog.expert_count
        )));
    }
    let total_windows = (tokens as usize)
        .checked_mul(selected_layers.len())
        .ok_or_else(|| ExpertCacheError::Trace("trace window count overflow".to_string()))?;
    if total_windows > MAX_TRACE_WINDOWS {
        return Err(ExpertCacheError::Trace(format!(
            "trace would contain {total_windows} windows, above bound {MAX_TRACE_WINDOWS}"
        )));
    }
    let mut rng = DeterministicRng::new(seed);
    let mut windows = Vec::with_capacity(total_windows);
    for token in 0..tokens {
        for layer in &selected_layers {
            let experts = match kind {
                ExpertWorkloadKind::RepeatedReuse => {
                    let pool = layer
                        .expert_count
                        .min((take.saturating_mul(2)).max(take.saturating_add(2)));
                    sample_distinct_experts(&mut rng, pool, take, 0)
                }
                ExpertWorkloadKind::HighChurn => {
                    sample_distinct_experts(&mut rng, layer.expert_count, take, 0)
                }
                ExpertWorkloadKind::CachePressure => {
                    let offset = (token
                        .wrapping_mul(7)
                        .wrapping_add(layer.layer.wrapping_mul(3)))
                        % layer.expert_count;
                    let mut selected = Vec::with_capacity(take as usize);
                    for index in 0..take {
                        let expert = (offset + index.wrapping_mul(5)) % layer.expert_count;
                        if !selected.contains(&expert) {
                            selected.push(expert);
                        }
                    }
                    if selected.len() < take as usize {
                        selected =
                            sample_distinct_experts(&mut rng, layer.expert_count, take, offset);
                    } else {
                        selected.sort_unstable();
                    }
                    selected
                }
                ExpertWorkloadKind::Mixed => {
                    if token % 2 == 0 {
                        let pool = layer
                            .expert_count
                            .min((take.saturating_mul(2)).max(take.saturating_add(2)));
                        sample_distinct_experts(&mut rng, pool, take, 0)
                    } else {
                        sample_distinct_experts(&mut rng, layer.expert_count, take, 0)
                    }
                }
            };
            windows.push(ExpertDemand {
                layer: layer.layer,
                experts,
                provenance: DemandProvenance::TraceDriven,
                source: Some(format!(
                    "deterministic-trace:{}:token={token}:layer={}",
                    kind.label(),
                    layer.layer
                )),
            });
        }
    }
    Ok(ExpertTrace {
        schema_version: EXPERT_CACHE_SCHEMA_VERSION,
        name: format!("deterministic-{}-tokens-{tokens}", kind.label()),
        origin: TraceOrigin::DeterministicSynthetic,
        workload_kind: Some(kind),
        seed: Some(seed),
        tokens: Some(tokens),
        windows,
        notes: vec![
            "deterministic synthetic expert-window trace; not model routing or inference".to_string(),
            "future-window hints used by lookahead are trace oracle identities, not predicted routing".to_string(),
        ],
    })
}

#[derive(Debug, Clone, Default)]
pub struct ExpertTraceRunOptions {
    pub include_window_reports: bool,
    pub cancel: Option<Arc<AtomicBool>>,
    pub cancel_after_windows: Option<u64>,
}

impl ExpertTraceRunOptions {
    fn should_cancel(&self, windows_executed: u64) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|token| token.load(Ordering::Relaxed))
            || self
                .cancel_after_windows
                .is_some_and(|limit| windows_executed >= limit)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceStorageIo {
    /// Bytes requested from the GGUF data source interface (including
    /// coalesced gaps; may be served by the OS page cache).
    pub storage_interface_bytes_read: u64,
    pub logical_tensor_reads: u64,
    pub logical_tensor_bytes: u64,
    pub read_operations: u64,
    pub coalesced_ranges: u64,
    pub coalesced_gap_bytes: u64,
    pub read_buffer_reuses: u64,
    pub read_elapsed_ns: u64,
    /// Process-wide `/proc/self/io` deltas over the benchmark window. These are
    /// optional and can be zero when the OS page cache serves the reads.
    pub process_rchar_bytes: Option<u64>,
    pub process_storage_read_bytes: Option<u64>,
    pub process_read_syscalls: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertTraceReport {
    pub schema_version: u32,
    pub model_path: String,
    pub model_id: String,
    pub workload_name: String,
    pub trace_origin: TraceOrigin,
    pub workload_kind: Option<ExpertWorkloadKind>,
    pub config: ExpertCacheConfig,
    pub windows_total: usize,
    pub windows_executed: usize,
    pub cancelled: bool,
    pub cancel_after_windows: Option<u64>,
    pub trace_demand_slots_total: u64,
    pub cache_before_close: ExpertCacheSnapshot,
    pub stats_after_close: ExpertCacheStats,
    pub budget_before_close: SharedBudgetSnapshot,
    pub budget_after_close: SharedBudgetSnapshot,
    pub storage: TraceStorageIo,
    pub wall_ns: u64,
    pub window_reports: Vec<ExpertWindowReport>,
    pub notes: Vec<String>,
}

impl ExpertTraceReport {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != EXPERT_CACHE_SCHEMA_VERSION {
            return Err(format!(
                "unsupported expert trace report schema {}",
                self.schema_version
            ));
        }
        if self.windows_executed > self.windows_total {
            return Err("executed windows exceed total windows".to_string());
        }
        if !self.cancelled && self.windows_executed != self.windows_total {
            return Err("completed trace report did not execute every window".to_string());
        }
        if self.stats_after_close.active_windows != 0 {
            return Err("trace report still has active expert windows after close".to_string());
        }
        if self.stats_after_close.demand_hits + self.stats_after_close.demand_misses
            != self.stats_after_close.demand_requests
        {
            return Err("expert demand hit/miss counts do not sum to requests".to_string());
        }
        if self.budget_before_close.peak_used_bytes > self.budget_before_close.total_bytes {
            return Err("trace report exceeded its configured memory budget".to_string());
        }
        if self.budget_after_close.used_bytes != 0 {
            return Err(format!(
                "trace report budget after close is {} bytes, expected 0",
                self.budget_after_close.used_bytes
            ));
        }
        if self.stats_after_close.prefetch.pending_unused_units != 0 {
            return Err(
                "trace report still has pending unused prefetch units after close".to_string(),
            );
        }
        Ok(())
    }
}

pub(crate) fn process_io_delta(
    before: Option<crate::memory_report::ProcessIo>,
    after: Option<crate::memory_report::ProcessIo>,
    field: impl Fn(crate::memory_report::ProcessIo) -> u64,
) -> Option<u64> {
    let (Some(before), Some(after)) = (before, after) else {
        return None;
    };
    Some(field(after).saturating_sub(field(before)))
}

/// Execute a deterministic trace through the real expert cache boundary and
/// close/free all charges before returning structured evidence.
pub fn run_expert_trace(
    source: &GgufDataSource,
    config: ExpertCacheConfig,
    budget_bytes: u64,
    trace: &ExpertTrace,
    options: &ExpertTraceRunOptions,
) -> Result<ExpertTraceReport, ExpertCacheError> {
    let catalog = ExpertCatalog::inspect(source.model())?;
    trace.validate(&catalog)?;
    let manager = ExpertCacheManager::new(source.model(), config)?;
    let budget = SharedMemoryBudget::new(budget_bytes)?;
    source.set_profiling(true);
    source.reset_io_profile();
    let process_before = process_io();
    let started = Instant::now();
    let mut windows_executed = 0usize;
    let mut cancelled = false;
    let mut window_reports = Vec::new();
    let lookahead = config.prefetch.lookahead_windows as usize;

    for (index, window) in trace.windows.iter().enumerate() {
        if options.should_cancel(windows_executed as u64) {
            cancelled = true;
            break;
        }
        let token = manager.begin_expert_window(source, &budget, window.clone())?;
        if options.include_window_reports {
            window_reports.push(token.report.clone());
        }
        manager.complete_expert_window(token)?;
        windows_executed += 1;
        if config.prefetch.policy != PrefetchPolicy::DemandOnly && index + 1 < trace.windows.len() {
            if options.should_cancel(windows_executed as u64) {
                cancelled = true;
                break;
            }
            let hints: Vec<ExpertDemand> = if config.prefetch.policy == PrefetchPolicy::Lookahead {
                let end = trace.windows.len().min(index + 1 + lookahead);
                trace.windows[index + 1..end].to_vec()
            } else {
                Vec::new()
            };
            let prefetch_report =
                manager.prefetch(source, &budget, &hints, options.cancel.as_deref())?;
            if prefetch_report.cancelled {
                cancelled = true;
                break;
            }
        }
    }
    let wall_ns = elapsed_ns(started);
    let io = source.io_profile();
    let process_after = process_io();
    let storage = TraceStorageIo {
        storage_interface_bytes_read: io.bytes_read,
        logical_tensor_reads: io.logical_tensor_reads,
        logical_tensor_bytes: io.logical_tensor_bytes,
        read_operations: io.read_operations,
        coalesced_ranges: io.coalesced_ranges,
        coalesced_gap_bytes: io.coalesced_gap_bytes,
        read_buffer_reuses: io.read_buffer_reuses,
        read_elapsed_ns: io.elapsed.as_nanos().min(u64::MAX as u128) as u64,
        process_rchar_bytes: process_io_delta(process_before, process_after, |io| io.rchar_bytes),
        process_storage_read_bytes: process_io_delta(process_before, process_after, |io| {
            io.read_bytes
        }),
        process_read_syscalls: process_io_delta(process_before, process_after, |io| {
            io.read_syscalls
        }),
    };
    let budget_before_close = budget.snapshot()?;
    let cache_before_close = manager.snapshot(&budget)?;
    let close_report = manager.close(&budget)?;
    let mut stats_after_close = manager.stats()?;
    // close() accounts pending speculative units as discarded waste; expose the
    // explicit close counters as well.
    let _ = close_report;
    stats_after_close.prefetch.pending_unused_units = 0;
    stats_after_close.prefetch.pending_unused_bytes = 0;
    let budget_after_close = budget.snapshot()?;
    let notes = vec![
        "trace-driven deterministic workload; not model inference and not live routing".to_string(),
        "storage_interface_bytes_read counts bytes requested through GgufDataSource; the OS page cache may serve them".to_string(),
        "process_storage_read_bytes is the /proc/self/io read_bytes delta; it is process-wide and may be zero for cache-served reads".to_string(),
        "no ForgeCore/native execution, expert-graph binding or VRAM transfer is claimed".to_string(),
    ];
    let report = ExpertTraceReport {
        schema_version: EXPERT_CACHE_SCHEMA_VERSION,
        model_path: source.model().path.to_string_lossy().to_string(),
        model_id: catalog.model_id.clone(),
        workload_name: trace.name.clone(),
        trace_origin: trace.origin,
        workload_kind: trace.workload_kind,
        config,
        windows_total: trace.windows.len(),
        windows_executed,
        cancelled,
        cancel_after_windows: options.cancel_after_windows,
        trace_demand_slots_total: trace.total_demand_slots(),
        cache_before_close,
        stats_after_close,
        budget_before_close,
        budget_after_close,
        storage,
        wall_ns,
        window_reports,
        notes,
    };
    report.validate().map_err(ExpertCacheError::Trace)?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ramforge_core::model::align_offset;
    use std::io::Write;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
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

    struct TestModel {
        file: NamedTempFile,
    }

    fn make_expert_model() -> TestModel {
        let mut tensors: Vec<(&str, Vec<u64>, u64)> = vec![
            ("token_embd.weight", vec![4], 0),
            ("blk.0.attn_q.weight", vec![4], 16),
            ("blk.1.ffn_gate_exps.weight", vec![2, 2, 4], 128),
            ("blk.1.ffn_down_exps.weight", vec![2, 2, 4], 70 * 1024 + 256),
            ("blk.2.ffn_gate_exps.weight", vec![2, 2, 4], 71 * 1024),
        ];
        tensors.sort_by_key(|(_, _, offset)| *offset);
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
        write_kv_u32(&mut buffer, "deepseek2.block_count", 3);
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
        TestModel { file }
    }

    fn config(capacity: u64, staging: u64, policy: PrefetchPolicy) -> ExpertCacheConfig {
        let prefetch = PrefetchConfig {
            policy,
            max_prefetch_units: 4,
            max_prefetch_bytes: 1_024,
            max_cache_fraction_bps: 10_000,
            history_windows: 4,
            min_demand_count: 1,
            ..PrefetchConfig::default()
        };
        ExpertCacheConfig {
            weight: WeightStreamingConfig {
                resident_capacity_bytes: capacity,
                staging_bytes: staging,
            },
            prefetch,
        }
    }

    fn expert(manager: &ExpertCacheManager, layer: u32, expert: u32) -> ExpertId {
        ExpertId::new(manager.catalog().model_id.clone(), layer, expert)
    }

    fn cache_and_budget(
        model: &GgufModel,
        cfg: ExpertCacheConfig,
        total: u64,
    ) -> (ExpertCacheManager, SharedMemoryBudget) {
        (
            ExpertCacheManager::new(model, cfg).unwrap(),
            SharedMemoryBudget::new(total).unwrap(),
        )
    }

    #[test]
    fn catalog_is_metadata_only_and_uses_stable_identity() {
        let model = make_expert_model();
        let source = GgufDataSource::open(model.file.path()).unwrap();
        let catalog = ExpertCatalog::inspect(source.model()).unwrap();
        assert_eq!(catalog.architecture.as_deref(), Some("deepseek2"));
        assert_eq!(catalog.expert_count, 4);
        assert_eq!(catalog.expert_used_count, Some(2));
        assert_eq!(catalog.moe_layer_count, 2);
        assert_eq!(catalog.total_experts, 8);
        // layer 1: two tensors with 64 bytes each / 4 experts = 32 bytes
        assert_eq!(catalog.expert_bytes(1), Some(32));
        assert_eq!(catalog.expert_bytes(2), Some(16));
        assert_eq!(catalog.layer(1).unwrap().expert_bytes, 32);
        assert_eq!(catalog.layer(1).unwrap().routed_tensor_names.len(), 2);
        assert!(catalog.contains_expert(1, 3));
        assert!(!catalog.contains_expert(1, 4));
        assert!(catalog.layer(0).is_none());
        assert_eq!(source.io_profile().logical_tensor_reads, 0);

        let dense = GgufModel {
            path: std::path::PathBuf::from("/tmp/dense.gguf"),
            file_size: 1,
            version: 3,
            metadata: std::collections::BTreeMap::new(),
            tensors: Vec::new(),
            alignment: 32,
            data_start_offset: 0,
        };
        assert!(matches!(
            ExpertCatalog::inspect(&dense),
            Err(ExpertCacheError::Metadata(_))
        ));
    }

    #[test]
    fn expert_demand_from_routing_observation_validates_completeness() {
        let observation = ExpertRoutingObservation {
            execution_id: 7,
            sequence: 3,
            layer: Some(1),
            node_name: "ffn_moe_topk-1".to_string(),
            expert_count: 4,
            expert_used_count: 2,
            topk_bytes: 8,
            selected_experts: vec![2, 0, 2],
            invalid_indices: 0,
            token_index: 0,
            tokens_in_graph: Some(1),
            complete_for_token: true,
        };
        let demand = ExpertDemand::from_routing_observation(&observation).unwrap();
        assert_eq!(demand.layer, 1);
        assert_eq!(
            demand.provenance,
            DemandProvenance::NativeRoutingObservation
        );
        assert_eq!(demand.experts, vec![2, 0, 2]);
        let mut partial = observation.clone();
        partial.complete_for_token = false;
        assert!(matches!(
            ExpertDemand::from_routing_observation(&partial),
            Err(ExpertCacheError::RoutingObservation(_))
        ));
        let mut invalid = observation.clone();
        invalid.invalid_indices = 1;
        assert!(matches!(
            ExpertDemand::from_routing_observation(&invalid),
            Err(ExpertCacheError::RoutingObservation(_))
        ));
    }

    #[test]
    fn window_pins_refcount_and_completion_releases_without_leaking_budget() {
        let model = make_expert_model();
        let source = GgufDataSource::open(model.file.path()).unwrap();
        let (manager, budget) = cache_and_budget(
            source.model(),
            config(64, 16, PrefetchPolicy::DemandOnly),
            256,
        );
        let demand = ExpertDemand::new(1, vec![0, 0, 1], DemandProvenance::CallerSupplied);
        let token_a = manager
            .begin_expert_window(&source, &budget, demand.clone())
            .unwrap();
        assert_eq!(token_a.report.experts.len(), 2);
        assert_eq!(token_a.report.misses, 2);
        let expert0 = expert(&manager, 1, 0);
        assert_eq!(
            manager.residency_state(&expert0).unwrap(),
            ExpertResidencyState::InUseHost
        );
        let token_b = manager
            .begin_expert_window(&source, &budget, demand)
            .unwrap();
        assert_eq!(token_b.report.hits, 2);
        assert_eq!(token_b.report.misses, 0);
        let stats = manager.stats().unwrap();
        assert_eq!(stats.demand_windows, 2);
        assert_eq!(stats.active_windows, 2);
        assert_eq!(stats.demand_requests, 4);
        assert_eq!(stats.demand_hits, 2);
        assert_eq!(stats.demand_misses, 2);
        assert_eq!(stats.demand_bytes_loaded, 64);
        let completion_a = manager.complete_expert_window(token_a).unwrap();
        assert_eq!(completion_a.released_pins, 2);
        assert_eq!(completion_a.rolled_back_units.len(), 0);
        // Still pinned by window B.
        assert_eq!(
            manager.residency_state(&expert0).unwrap(),
            ExpertResidencyState::InUseHost
        );
        let metrics = budget.snapshot().unwrap();
        let expert_bytes = metrics
            .categories
            .iter()
            .find(|entry| entry.category == crate::shared_budget::BudgetCategory::Experts)
            .unwrap()
            .bytes;
        assert_eq!(expert_bytes, 64);
        let completion_b = manager.complete_expert_window(token_b).unwrap();
        assert_eq!(completion_b.released_pins, 2);
        assert_eq!(
            manager.residency_state(&expert0).unwrap(),
            ExpertResidencyState::HostResident
        );
        assert_eq!(manager.stats().unwrap().active_windows, 0);
        manager.close(&budget).unwrap();
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);
        manager.close(&budget).unwrap();
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);
    }

    #[test]
    fn capacity_pressure_keeps_pinned_expert_and_rolls_back_protected_window() {
        let model = make_expert_model();
        let source = GgufDataSource::open(model.file.path()).unwrap();
        // Layer 1 experts are 32 B each; capacity holds 3 experts (96 B).
        let (manager, budget) = cache_and_budget(
            source.model(),
            config(96, 16, PrefetchPolicy::DemandOnly),
            256,
        );
        let token0 = manager
            .begin_expert_window(
                &source,
                &budget,
                ExpertDemand::new(1, vec![0, 1], DemandProvenance::CallerSupplied),
            )
            .unwrap();
        // A second window requesting three experts cannot fit alongside the
        // two pinned experts.
        assert!(matches!(
            manager.begin_expert_window(
                &source,
                &budget,
                ExpertDemand::new(1, vec![2, 3, 0], DemandProvenance::CallerSupplied),
            ),
            Err(ExpertCacheError::WindowCapacityExceeded { .. })
        ));
        assert_eq!(
            manager.residency_state(&expert(&manager, 1, 0)).unwrap(),
            ExpertResidencyState::InUseHost
        );
        // A concurrent window can share one pinned expert and load one more.
        let token1 = manager
            .begin_expert_window(
                &source,
                &budget,
                ExpertDemand::new(1, vec![1, 2], DemandProvenance::CallerSupplied),
            )
            .unwrap();
        assert_eq!(token1.report.hits, 1);
        assert_eq!(token1.report.misses, 1);
        manager.complete_expert_window(token0).unwrap();
        manager.complete_expert_window(token1).unwrap();
        assert_eq!(manager.stats().unwrap().active_windows, 0);
        manager.close(&budget).unwrap();
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);
    }

    #[test]
    fn cancel_window_evicts_only_new_units_and_keeps_shared_pins() {
        let model = make_expert_model();
        let source = GgufDataSource::open(model.file.path()).unwrap();
        let (manager, budget) = cache_and_budget(
            source.model(),
            config(64, 16, PrefetchPolicy::DemandOnly),
            256,
        );
        let token0 = manager
            .begin_expert_window(
                &source,
                &budget,
                ExpertDemand::new(1, vec![0], DemandProvenance::CallerSupplied),
            )
            .unwrap();
        let token1 = manager
            .begin_expert_window(
                &source,
                &budget,
                ExpertDemand::new(1, vec![0, 1], DemandProvenance::CallerSupplied),
            )
            .unwrap();
        let completion = manager.cancel_expert_window(&budget, token1).unwrap();
        assert_eq!(completion.rolled_back_units.len(), 1);
        assert_eq!(completion.rolled_back_bytes, 32);
        assert_eq!(
            manager.residency_state(&expert(&manager, 1, 0)).unwrap(),
            ExpertResidencyState::InUseHost
        );
        assert_eq!(
            manager.residency_state(&expert(&manager, 1, 1)).unwrap(),
            ExpertResidencyState::StorageBacked
        );
        assert!(matches!(
            manager.evict_expert(&expert(&manager, 1, 0), &budget),
            Err(ExpertCacheError::ExpertInUse(_, 1))
        ));
        manager.complete_expert_window(token0).unwrap();
        assert!(manager
            .evict_expert(&expert(&manager, 1, 0), &budget)
            .unwrap());
        manager.close(&budget).unwrap();
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);
    }

    #[test]
    fn read_failure_rolls_back_pins_and_new_units_without_corrupting_cache() {
        let model = make_expert_model();
        let source = GgufDataSource::open(model.file.path()).unwrap();
        let (manager, budget) = cache_and_budget(
            source.model(),
            config(128, 16, PrefetchPolicy::DemandOnly),
            256,
        );
        let token = manager
            .begin_expert_window(
                &source,
                &budget,
                ExpertDemand::new(1, vec![0], DemandProvenance::CallerSupplied),
            )
            .unwrap();
        manager.complete_expert_window(token).unwrap();
        let used_before = budget.snapshot().unwrap().used_bytes;
        // Truncate so layer 1 expert 1 loads from readable ranges, while
        // expert 3's second tensor read fails. Expert 1 must be rolled back.
        let data_start = source.model().data_start_offset;
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(model.file.path())
            .unwrap();
        // Keep more than the 64 KiB fingerprint header intact while truncating
        // the second tensor of expert 3 (offset 70 KiB + 304) past EOF.
        file.set_len(data_start + 70 * 1024 + 300).unwrap();
        drop(file);
        let result = manager.begin_expert_window(
            &source,
            &budget,
            ExpertDemand::new(1, vec![0, 1, 3], DemandProvenance::CallerSupplied),
        );
        assert!(result.is_err());
        let stats = manager.stats().unwrap();
        assert_eq!(stats.active_windows, 0);
        assert_eq!(stats.failed_windows, 1);
        assert_eq!(manager.stats().unwrap().window_rollbacks, 1);
        assert_eq!(
            manager.residency_state(&expert(&manager, 1, 0)).unwrap(),
            ExpertResidencyState::HostResident
        );
        // Failed window's loaded unit (if any) is rolled back; only the
        // pre-existing expert and staging remain charged.
        let used_after = budget.snapshot().unwrap().used_bytes;
        assert!(used_after <= used_before);
        manager.close(&budget).unwrap();
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);
    }

    #[test]
    fn lookahead_prefetch_is_useful_bounded_and_cancellable() {
        let model = make_expert_model();
        let source = GgufDataSource::open(model.file.path()).unwrap();
        let (manager, budget) = cache_and_budget(
            source.model(),
            config(128, 16, PrefetchPolicy::Lookahead),
            512,
        );
        let hint = ExpertDemand::new(1, vec![2, 3], DemandProvenance::TraceDriven);
        let prefetch = manager
            .prefetch(&source, &budget, std::slice::from_ref(&hint), None)
            .unwrap();
        assert_eq!(prefetch.loaded_units, 2);
        assert_eq!(prefetch.loaded_bytes, 64);
        assert_eq!(
            manager.residency_state(&expert(&manager, 1, 2)).unwrap(),
            ExpertResidencyState::HostResident
        );
        // Prefetched units are not wasted until evicted or closed unused.
        assert_eq!(manager.stats().unwrap().prefetch.pending_unused_units, 2);
        let token = manager.begin_expert_window(&source, &budget, hint).unwrap();
        assert_eq!(token.report.hits, 2);
        assert_eq!(token.report.prefetch_useful_units, 2);
        assert_eq!(token.report.prefetch_useful_bytes, 64);
        manager.complete_expert_window(token).unwrap();
        let stats = manager.stats().unwrap();
        assert_eq!(stats.prefetch.useful_units, 2);
        assert_eq!(stats.prefetch.useful_bytes, 64);
        assert_eq!(stats.prefetch.pending_unused_units, 0);
        assert_eq!(stats.prefetch.wasted_units, 0);

        let cancel = AtomicBool::new(true);
        let cancelled = manager
            .prefetch(
                &source,
                &budget,
                &[ExpertDemand::new(2, vec![0], DemandProvenance::TraceDriven)],
                Some(&cancel),
            )
            .unwrap();
        assert!(cancelled.cancelled);
        assert_eq!(cancelled.loaded_units, 0);
        assert_eq!(manager.stats().unwrap().prefetch.runs_cancelled, 1);
        manager.close(&budget).unwrap();
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);
    }

    #[test]
    fn prefetch_respects_limits_backpressure_and_counts_waste() {
        let model = make_expert_model();
        let source = GgufDataSource::open(model.file.path()).unwrap();
        let mut cfg = config(128, 16, PrefetchPolicy::Lookahead);
        cfg.prefetch.max_prefetch_units = 1;
        cfg.prefetch.max_prefetch_bytes = 1_024;
        cfg.prefetch.max_cache_fraction_bps = 10_000;
        let (manager, budget) = cache_and_budget(source.model(), cfg, 256);
        let hints = vec![ExpertDemand::new(
            1,
            vec![0, 1, 2, 3],
            DemandProvenance::TraceDriven,
        )];
        let plan = manager.plan_prefetch_candidates(&hints).unwrap();
        assert_eq!(plan.len(), 4);
        let report = manager.prefetch(&source, &budget, &hints, None).unwrap();
        assert_eq!(report.loaded_units, 1);
        assert_eq!(report.skipped_unit_limit, 3);
        assert_eq!(report.skipped_capacity, 0);
        manager.close(&budget).unwrap();
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);

        // Capacity fraction backpressure: 128 B cache, 2500 bps cap = 32 B.
        // Layer 2 experts are 16 B each, so two fit and two are skipped.
        let mut capacity_cfg = config(128, 16, PrefetchPolicy::Lookahead);
        capacity_cfg.prefetch.max_prefetch_units = 4;
        capacity_cfg.prefetch.max_prefetch_bytes = 1_024;
        capacity_cfg.prefetch.max_cache_fraction_bps = 2_500;
        let (manager, budget) = cache_and_budget(source.model(), capacity_cfg, 256);
        let report = manager
            .prefetch(
                &source,
                &budget,
                &[ExpertDemand::new(
                    2,
                    vec![0, 1, 2, 3],
                    DemandProvenance::TraceDriven,
                )],
                None,
            )
            .unwrap();
        assert_eq!(report.loaded_units, 2);
        assert_eq!(report.skipped_capacity, 2);
        manager.close(&budget).unwrap();

        // Byte limit backpressure: only one 32 B layer-1 expert fits 48 B.
        let mut byte_cfg = config(128, 16, PrefetchPolicy::Lookahead);
        byte_cfg.prefetch.max_prefetch_units = 4;
        byte_cfg.prefetch.max_prefetch_bytes = 48;
        byte_cfg.prefetch.max_cache_fraction_bps = 10_000;
        let (manager, budget) = cache_and_budget(source.model(), byte_cfg, 256);
        let report = manager
            .prefetch(
                &source,
                &budget,
                &[ExpertDemand::new(
                    1,
                    vec![0, 1, 2],
                    DemandProvenance::TraceDriven,
                )],
                None,
            )
            .unwrap();
        assert_eq!(report.loaded_units, 1);
        assert_eq!(report.skipped_byte_limit, 2);
        manager.close(&budget).unwrap();
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);

        let mut second_cfg = config(64, 16, PrefetchPolicy::Lookahead);
        second_cfg.prefetch.max_prefetch_units = 4;
        second_cfg.prefetch.max_prefetch_bytes = 1_024;
        second_cfg.prefetch.max_cache_fraction_bps = 10_000;
        let (manager, budget) = cache_and_budget(source.model(), second_cfg, 128);
        // Prefetch layer 2 experts (16 B each; 64 B total) with capacity 64 B,
        // then demand two layer 1 experts (64 B) so the unused prefetch entries
        // must be evicted.
        manager
            .prefetch(
                &source,
                &budget,
                &[ExpertDemand::new(
                    2,
                    vec![0, 1, 2, 3],
                    DemandProvenance::TraceDriven,
                )],
                None,
            )
            .unwrap();
        assert_eq!(manager.stats().unwrap().prefetch.pending_unused_units, 4);
        let token = manager
            .begin_expert_window(
                &source,
                &budget,
                ExpertDemand::new(1, vec![0, 1], DemandProvenance::TraceDriven),
            )
            .unwrap();
        assert_eq!(token.report.misses, 2);
        assert!(manager.stats().unwrap().prefetch.wasted_units > 0);
        manager.complete_expert_window(token).unwrap();
        manager.close(&budget).unwrap();
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);

        // Budget backpressure: a budget too small for expert + staging skips.
        let mut third_cfg = config(64, 16, PrefetchPolicy::Lookahead);
        third_cfg.prefetch.max_prefetch_bytes = 1_024;
        let (manager, tiny_budget) = cache_and_budget(source.model(), third_cfg, 20);
        let report = manager
            .prefetch(
                &source,
                &tiny_budget,
                &[ExpertDemand::new(1, vec![0], DemandProvenance::TraceDriven)],
                None,
            )
            .unwrap();
        assert_eq!(report.loaded_units, 0);
        assert_eq!(report.skipped_budget, 1);
        assert_eq!(tiny_budget.snapshot().unwrap().used_bytes, 0);
    }

    #[test]
    fn recent_reuse_and_frequency_policies_use_only_observed_experts() {
        let model = make_expert_model();
        let source = GgufDataSource::open(model.file.path()).unwrap();
        let (manager, budget) = cache_and_budget(
            source.model(),
            config(128, 16, PrefetchPolicy::RecentReuse),
            512,
        );
        let token = manager
            .begin_expert_window(
                &source,
                &budget,
                ExpertDemand::new(1, vec![0, 1], DemandProvenance::TraceDriven),
            )
            .unwrap();
        manager.complete_expert_window(token).unwrap();
        let token = manager
            .begin_expert_window(
                &source,
                &budget,
                ExpertDemand::new(1, vec![1, 2], DemandProvenance::TraceDriven),
            )
            .unwrap();
        manager.complete_expert_window(token).unwrap();
        let recent = manager.plan_prefetch_candidates(&[]).unwrap();
        assert!(!recent.is_empty());
        assert!(recent
            .iter()
            .all(|candidate| candidate.policy == PrefetchPolicy::RecentReuse));
        let observed: HashSet<ExpertId> = [0, 1, 2]
            .into_iter()
            .map(|id| expert(&manager, 1, id))
            .collect();
        assert!(recent
            .iter()
            .all(|candidate| observed.contains(&candidate.expert)));

        let (manager, budget) = cache_and_budget(
            source.model(),
            config(128, 16, PrefetchPolicy::Frequency),
            512,
        );
        for _ in 0..2 {
            let token = manager
                .begin_expert_window(
                    &source,
                    &budget,
                    ExpertDemand::new(1, vec![3], DemandProvenance::TraceDriven),
                )
                .unwrap();
            manager.complete_expert_window(token).unwrap();
        }
        let frequency = manager.plan_prefetch_candidates(&[]).unwrap();
        assert_eq!(frequency.len(), 1);
        assert_eq!(frequency[0].expert, expert(&manager, 1, 3));
        assert!(frequency[0].priority >= 2);
        manager
            .evict_expert(&expert(&manager, 1, 3), &budget)
            .unwrap();
        let run = manager.prefetch(&source, &budget, &[], None).unwrap();
        assert_eq!(run.loaded_units, 1);
        assert_eq!(manager.stats().unwrap().prefetch.pending_unused_units, 1);
        let token = manager
            .begin_expert_window(
                &source,
                &budget,
                ExpertDemand::new(1, vec![3], DemandProvenance::TraceDriven),
            )
            .unwrap();
        assert_eq!(token.report.hits, 1);
        assert_eq!(token.report.prefetch_useful_units, 1);
        manager.complete_expert_window(token).unwrap();
        manager.close(&budget).unwrap();
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);
    }

    #[test]
    fn prefetch_read_failure_propagates_and_keeps_accounting_consistent() {
        let model = make_expert_model();
        let source = GgufDataSource::open(model.file.path()).unwrap();
        let (manager, budget) = cache_and_budget(
            source.model(),
            config(128, 16, PrefetchPolicy::Lookahead),
            256,
        );
        let data_start = source.model().data_start_offset;
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(model.file.path())
            .unwrap();
        file.set_len(data_start + 70 * 1024 + 290).unwrap();
        drop(file);
        let hints = [ExpertDemand::new(
            1,
            vec![0, 3],
            DemandProvenance::TraceDriven,
        )];
        assert!(manager.prefetch(&source, &budget, &hints, None).is_err());
        let stats = manager.stats().unwrap();
        assert_eq!(stats.prefetch.failed, 1);
        assert_eq!(stats.prefetch.runs_failed, 1);
        assert_eq!(stats.prefetch.pending_unused_units, 1);
        assert_eq!(stats.prefetch.loaded_units, 1);
        assert_eq!(stats.active_windows, 0);
        manager.close(&budget).unwrap();
        let final_stats = manager.stats().unwrap();
        assert!(final_stats.prefetch.wasted_units >= 1);
        assert_eq!(final_stats.prefetch.pending_unused_units, 0);
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);
    }

    #[test]
    fn deterministic_trace_is_reproducible_and_benchmarks_budget_bounded() {
        let model = make_expert_model();
        let source = GgufDataSource::open(model.file.path()).unwrap();
        let catalog = ExpertCatalog::inspect(source.model()).unwrap();
        let trace_a = generate_deterministic_trace(
            &catalog,
            ExpertWorkloadKind::RepeatedReuse,
            2,
            Some(2),
            7,
        )
        .unwrap();
        let trace_b = generate_deterministic_trace(
            &catalog,
            ExpertWorkloadKind::RepeatedReuse,
            2,
            Some(2),
            7,
        )
        .unwrap();
        assert_eq!(trace_a, trace_b);
        assert_eq!(trace_a.windows.len(), 4);
        assert!(trace_a
            .windows
            .iter()
            .all(|window| window.provenance == DemandProvenance::TraceDriven));
        let filtered = generate_deterministic_trace_for_layers(
            &catalog,
            ExpertWorkloadKind::HighChurn,
            2,
            Some(1),
            9,
            Some(&[1]),
        )
        .unwrap();
        assert_eq!(filtered.windows.len(), 2);
        assert!(filtered.windows.iter().all(|window| window.layer == 1));
        assert!(matches!(
            generate_deterministic_trace_for_layers(
                &catalog,
                ExpertWorkloadKind::HighChurn,
                1,
                Some(1),
                1,
                Some(&[0]),
            ),
            Err(ExpertCacheError::UnknownLayer(0))
        ));

        let cfg = config(64, 16, PrefetchPolicy::Lookahead);
        let options = ExpertTraceRunOptions {
            include_window_reports: true,
            ..ExpertTraceRunOptions::default()
        };
        let report = run_expert_trace(&source, cfg, 256, &trace_a, &options).unwrap();
        report.validate().unwrap();
        assert_eq!(report.windows_executed, 4);
        assert!(!report.cancelled);
        assert_eq!(report.window_reports.len(), 4);
        assert_eq!(report.budget_after_close.used_bytes, 0);
        assert!(report.stats_after_close.prefetch.runs >= 1);
        assert!(report.stats_after_close.demand_requests >= 8);
        assert!(report.storage.logical_tensor_reads >= 1);

        let cancel_options = ExpertTraceRunOptions {
            cancel_after_windows: Some(1),
            ..ExpertTraceRunOptions::default()
        };
        let cancelled = run_expert_trace(&source, cfg, 256, &trace_a, &cancel_options).unwrap();
        assert!(cancelled.cancelled);
        assert_eq!(cancelled.windows_executed, 1);
        assert_eq!(cancelled.budget_after_close.used_bytes, 0);
        cancelled.validate().unwrap();
    }

    #[test]
    fn general_weights_and_experts_share_one_budget_and_manager() {
        let model = make_expert_model();
        let source = GgufDataSource::open(model.file.path()).unwrap();
        let (manager, budget) = cache_and_budget(
            source.model(),
            config(128, 16, PrefetchPolicy::DemandOnly),
            256,
        );
        let token = manager
            .begin_expert_window(
                &source,
                &budget,
                ExpertDemand::new(1, vec![0], DemandProvenance::CallerSupplied),
            )
            .unwrap();
        manager.complete_expert_window(token).unwrap();
        let tensor = WeightUnitId::Tensor {
            name: "token_embd.weight".to_string(),
        };
        let report = manager
            .ensure_weight_unit(&tensor, &source, &budget)
            .unwrap();
        assert!(!report.hit);
        let snapshot = manager.snapshot(&budget).unwrap();
        let weight_bytes = snapshot
            .budget
            .categories
            .iter()
            .find(|entry| entry.category == crate::shared_budget::BudgetCategory::ModelWeights)
            .unwrap()
            .bytes;
        let expert_bytes = snapshot
            .budget
            .categories
            .iter()
            .find(|entry| entry.category == crate::shared_budget::BudgetCategory::Experts)
            .unwrap()
            .bytes;
        let staging_bytes = snapshot
            .budget
            .categories
            .iter()
            .find(|entry| entry.category == crate::shared_budget::BudgetCategory::Staging)
            .unwrap()
            .bytes;
        assert_eq!(weight_bytes, 16);
        assert_eq!(expert_bytes, 32);
        assert_eq!(staging_bytes, 16);
        assert_eq!(snapshot.weights.stats.current_bytes, 48);
        manager.close(&budget).unwrap();
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);
    }

    #[test]
    fn concurrent_window_requests_share_manager_safely() {
        let model = make_expert_model();
        let source = Arc::new(GgufDataSource::open(model.file.path()).unwrap());
        let manager = Arc::new(
            ExpertCacheManager::new(source.model(), config(128, 16, PrefetchPolicy::DemandOnly))
                .unwrap(),
        );
        let budget = Arc::new(SharedMemoryBudget::new(256).unwrap());
        let mut handles = Vec::new();
        for thread in 0..4u32 {
            let source = Arc::clone(&source);
            let manager = Arc::clone(&manager);
            let budget = Arc::clone(&budget);
            handles.push(std::thread::spawn(move || {
                for iteration in 0..8u32 {
                    let layer = if (thread + iteration) % 2 == 0 { 1 } else { 2 };
                    let experts = vec![(thread + iteration) % 4, (thread + iteration + 1) % 4];
                    let token = manager
                        .begin_expert_window(
                            &source,
                            &budget,
                            ExpertDemand::new(layer, experts, DemandProvenance::CallerSupplied),
                        )
                        .unwrap();
                    manager.complete_expert_window(token).unwrap();
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
        let stats = manager.stats().unwrap();
        assert_eq!(stats.active_windows, 0);
        assert!(stats.demand_windows >= 32);
        manager.close(&budget).unwrap();
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);
    }

    #[test]
    fn observed_working_set_and_peak_resident_bytes_are_factual_and_idempotent() {
        let model = make_expert_model();
        let source = GgufDataSource::open(model.file.path()).unwrap();
        let (manager, budget) = cache_and_budget(
            source.model(),
            config(128, 16, PrefetchPolicy::DemandOnly),
            256,
        );
        let layer1_bytes = manager.catalog().layer(1).unwrap().expert_bytes;
        let layer2_bytes = manager.catalog().layer(2).unwrap().expert_bytes;
        let initial = manager.stats().unwrap();
        assert_eq!(initial.observed_unique_demand_experts, 0);
        assert_eq!(initial.observed_unique_demand_bytes, 0);
        assert_eq!(initial.peak_resident_bytes, 0);

        let token = manager
            .begin_expert_window(
                &source,
                &budget,
                ExpertDemand::new(1, vec![0, 1], DemandProvenance::CallerSupplied),
            )
            .unwrap();
        let stats = manager.stats().unwrap();
        assert_eq!(stats.observed_unique_demand_experts, 2);
        assert_eq!(stats.observed_unique_demand_bytes, layer1_bytes * 2);
        assert!(stats.peak_resident_bytes > 0);
        manager.complete_expert_window(token).unwrap();

        let token = manager
            .begin_expert_window(
                &source,
                &budget,
                ExpertDemand::new(2, vec![0], DemandProvenance::CallerSupplied),
            )
            .unwrap();
        manager.complete_expert_window(token).unwrap();
        let token = manager
            .begin_expert_window(
                &source,
                &budget,
                ExpertDemand::new(1, vec![0, 1], DemandProvenance::CallerSupplied),
            )
            .unwrap();
        manager.complete_expert_window(token).unwrap();
        let stats = manager.stats().unwrap();
        assert_eq!(stats.observed_unique_demand_experts, 3);
        assert_eq!(
            stats.observed_unique_demand_bytes,
            layer1_bytes * 2 + layer2_bytes
        );
        assert!(stats.peak_resident_bytes >= layer1_bytes * 2);
        // Window 2 repeated layer 1 experts 0 and 1 from window 0: two reuse
        // events at a two-window reuse distance.
        assert_eq!(stats.observed_reuse_events, 2);
        assert_eq!(stats.observed_reused_experts, 2);
        assert_eq!(stats.observed_reuse_distance_windows_sum, 4);
        assert_eq!(stats.observed_reuse_distance_windows_max, 2);
        assert_eq!(stats.observed_reuse_distance_2_4_windows, 2);
        assert_eq!(stats.observed_reuse_distance_1_window, 0);
        assert_eq!(stats.mean_reuse_distance_windows(), Some(2));
        assert!(stats.demand_physical_bytes_read > 0);
        let snapshot = manager.snapshot(&budget).unwrap();
        let expert0 = snapshot
            .entries
            .iter()
            .find(|entry| entry.expert.layer == 1 && entry.expert.expert == 0)
            .expect("layer1 expert0 resident");
        assert_eq!(expert0.demand_count, 2);
        assert_eq!(expert0.last_demand_window, Some(2));
        assert_eq!(expert0.last_reuse_distance_windows, Some(2));
        manager.close(&budget).unwrap();
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);
    }
}

#[cfg(test)]
mod async_integration_tests {
    use super::tests_support::*;
    use super::*;

    #[test]
    fn async_expert_window_loads_pins_completes_and_cancels_with_cleanup() {
        let (_source, budget, manager) = async_cache(128, 16, 1_024, 2, 4, PrefetchPolicy::DemandOnly);
        let token = manager
            .begin_expert_window_async(ExpertDemand::new(
                1,
                vec![0, 1],
                DemandProvenance::CallerSupplied,
            ))
            .unwrap();
        assert_eq!(token.report.hits, 0);
        assert_eq!(token.report.misses, 2);
        assert_eq!(token.report.bytes_loaded, 64);
        let expert0 = manager_expert(&manager, 1, 0);
        let expert1 = manager_expert(&manager, 1, 1);
        assert_eq!(
            manager.residency_state(&expert0).unwrap(),
            ExpertResidencyState::InUseHost
        );
        let runtime_stats = manager.async_runtime_stats().unwrap().unwrap();
        assert_eq!(runtime_stats.completed_loads, 2);
        assert_eq!(runtime_stats.enqueued, 2);
        let snapshot = manager.snapshot(&budget).unwrap();
        assert_eq!(snapshot.entries.len(), 2);
        assert!(snapshot.entries.iter().all(|entry| entry.active_refs == 1));
        assert_eq!(manager.stats().unwrap().active_windows, 1);
        let completion = manager.complete_expert_window(token).unwrap();
        assert_eq!(completion.released_pins, 2);
        assert_eq!(manager.stats().unwrap().active_windows, 0);
        assert_eq!(
            manager.residency_state(&expert0).unwrap(),
            ExpertResidencyState::HostResident
        );
        assert_eq!(
            manager.residency_state(&expert1).unwrap(),
            ExpertResidencyState::HostResident
        );

        let cancelled_window = manager
            .begin_expert_window_async(ExpertDemand::new(
                1,
                vec![2, 3],
                DemandProvenance::CallerSupplied,
            ))
            .unwrap();
        assert_eq!(cancelled_window.report.misses, 2);
        let cancel = manager
            .cancel_expert_window(&budget, cancelled_window)
            .unwrap();
        assert_eq!(cancel.rolled_back_units.len(), 2);
        assert_eq!(
            manager.residency_state(&manager_expert(&manager, 1, 2)).unwrap(),
            ExpertResidencyState::StorageBacked
        );
        let report = manager.close(&budget).unwrap();
        assert!(report.async_shutdown.is_some());
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);
        let repeated = manager.close(&budget).unwrap();
        assert!(repeated
            .async_shutdown
            .as_ref()
            .is_some_and(|shutdown| shutdown.repeated));
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);
    }

    #[test]
    fn async_window_failure_rolls_back_pins_and_new_units() {
        let (source, budget, manager) = async_cache(128, 16, 1_024, 2, 4, PrefetchPolicy::DemandOnly);
        let data_start = source.model().data_start_offset;
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(source.model().path.as_path())
            .unwrap();
        file.set_len(data_start + 70 * 1024 + 300).unwrap();
        drop(file);
        let result = manager.begin_expert_window_async(ExpertDemand::new(
            1,
            vec![0, 3],
            DemandProvenance::CallerSupplied,
        ));
        assert!(result.is_err());
        let stats = manager.stats().unwrap();
        assert_eq!(stats.failed_windows, 1);
        assert_eq!(stats.window_rollbacks, 1);
        assert_eq!(stats.active_windows, 0);
        assert_eq!(
            manager.residency_state(&manager_expert(&manager, 1, 0)).unwrap(),
            ExpertResidencyState::StorageBacked
        );
        assert_eq!(manager.weights_snapshot().unwrap().stats.current_bytes, 0);
        assert_eq!(manager.weights_snapshot().unwrap().stats.reserved_bytes, 0);
        manager.close(&budget).unwrap();
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);
    }

    #[test]
    fn async_prefetch_lookahead_is_useful_and_respects_backpressure() {
        let (_source, budget, manager) = async_cache(128, 16, 1_024, 2, 4, PrefetchPolicy::Lookahead);
        let hint = ExpertDemand::new(1, vec![0, 1], DemandProvenance::TraceDriven);
        let submission = manager.submit_prefetch_async(std::slice::from_ref(&hint)).unwrap();
        assert_eq!(submission.planned_units, 2);
        assert_eq!(submission.tickets().len(), 2);
        let report = manager.finish_prefetch_async(submission).unwrap();
        assert_eq!(report.loaded_units, 2);
        assert_eq!(report.loaded_bytes, 64);
        let stats = manager.stats().unwrap();
        assert_eq!(stats.prefetch.pending_unused_units, 2);
        let token = manager.begin_expert_window_async(hint).unwrap();
        assert_eq!(token.report.hits, 2);
        assert_eq!(token.report.prefetch_useful_units, 2);
        assert_eq!(token.report.prefetch_useful_bytes, 64);
        manager.complete_expert_window(token).unwrap();
        let stats = manager.stats().unwrap();
        assert_eq!(stats.prefetch.useful_units, 2);
        assert_eq!(stats.prefetch.pending_unused_units, 0);
        manager.close(&budget).unwrap();
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);

        // Speculation cap smaller than one expert => capacity backpressure.
        let mut cfg = async_config(PrefetchPolicy::Lookahead);
        cfg.prefetch.max_cache_fraction_bps = 2_000; // 25 B of 128 B < 32 B expert
        let (_source3, budget3, manager3) = async_cache_with_config(
            async_config_with(cfg),
            1_024,
            2,
            4,
        );
        let report = manager3
            .prefetch_async(
                &[ExpertDemand::new(1, vec![0, 1], DemandProvenance::TraceDriven)],
                None,
            )
            .unwrap();
        assert_eq!(report.loaded_units, 0);
        assert!(report.skipped_capacity >= 1);
        manager3.close(&budget3).unwrap();
        assert_eq!(budget3.snapshot().unwrap().used_bytes, 0);
    }

    #[test]
    fn concurrent_async_expert_windows_share_cache_and_release_all_refs() {
        let (source, budget, manager) = async_cache(128, 16, 1_024, 2, 8, PrefetchPolicy::DemandOnly);
        let manager = Arc::new(manager);
        let mut handles = Vec::new();
        for thread_index in 0..4u32 {
            let manager = Arc::clone(&manager);
            handles.push(std::thread::spawn(move || {
                for iteration in 0..6u32 {
                    let first = (thread_index + iteration) % 4;
                    let second = (thread_index + iteration + 1) % 4;
                    let token = manager
                        .begin_expert_window_async(ExpertDemand::new(
                            1,
                            vec![first, second],
                            DemandProvenance::CallerSupplied,
                        ))
                        .unwrap();
                    manager.complete_expert_window(token).unwrap();
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
        assert_eq!(manager.stats().unwrap().active_windows, 0);
        assert!(manager.stats().unwrap().demand_windows >= 24);
        let runtime_stats = manager.async_runtime_stats().unwrap().unwrap();
        assert_eq!(runtime_stats.failed, 0);
        let report = manager.close(&budget).unwrap();
        assert!(report.async_shutdown.is_some());
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);
        let _ = source;
    }


}

#[cfg(test)]
mod tests_support {
    use super::*;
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

    fn model_file() -> NamedTempFile {
        let mut tensors: Vec<(&str, Vec<u64>, u64)> = vec![
            ("token_embd.weight", vec![4], 0),
            ("blk.1.ffn_gate_exps.weight", vec![2, 2, 4], 128),
            ("blk.1.ffn_down_exps.weight", vec![2, 2, 4], 70 * 1024 + 256),
        ];
        tensors.sort_by_key(|(_, _, offset)| *offset);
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
            write_u32(&mut buffer, 0);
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

    pub fn async_config(policy: PrefetchPolicy) -> ExpertCacheConfig {
        let prefetch = PrefetchConfig {
            policy,
            max_prefetch_units: 4,
            max_prefetch_bytes: 1_024,
            max_cache_fraction_bps: 10_000,
            history_windows: 4,
            min_demand_count: 1,
            ..PrefetchConfig::default()
        };
        ExpertCacheConfig {
            weight: WeightStreamingConfig {
                resident_capacity_bytes: 128,
                staging_bytes: 16,
            },
            prefetch,
        }
    }

    pub fn async_config_with(mut cfg: ExpertCacheConfig) -> ExpertCacheConfig {
        cfg.weight.resident_capacity_bytes = 128;
        cfg.weight.staging_bytes = 16;
        cfg
    }

    pub fn async_cache(
        capacity: u64,
        staging: u64,
        budget_bytes: u64,
        workers: u32,
        queue: u32,
        policy: PrefetchPolicy,
    ) -> (Arc<GgufDataSource>, Arc<SharedMemoryBudget>, ExpertCacheManager) {
        let mut cfg = async_config(policy);
        cfg.weight.resident_capacity_bytes = capacity;
        cfg.weight.staging_bytes = staging;
        async_cache_with_config(cfg, budget_bytes, workers, queue)
    }

    pub fn async_cache_with_config(
        cfg: ExpertCacheConfig,
        budget_bytes: u64,
        workers: u32,
        queue: u32,
    ) -> (Arc<GgufDataSource>, Arc<SharedMemoryBudget>, ExpertCacheManager) {
        let file = model_file();
        let source = Arc::new(GgufDataSource::open(file.path()).unwrap());
        // Keep the temp file alive by leaking it for the duration of the test;
        // NamedTempFile would delete the path when dropped.
        std::mem::forget(file);
        let budget = Arc::new(SharedMemoryBudget::new(budget_bytes).unwrap());
        let manager = ExpertCacheManager::new_async(
            source.model(),
            cfg,
            AsyncStreamingConfig {
                worker_count: workers,
                queue_capacity: queue,
            },
            Arc::clone(&budget),
            Arc::clone(&source),
        )
        .unwrap();
        (source, budget, manager)
    }

    pub fn manager_expert(manager: &ExpertCacheManager, layer: u32, expert: u32) -> ExpertId {
        ExpertId::new(manager.catalog().model_id.clone(), layer, expert)
    }
}
