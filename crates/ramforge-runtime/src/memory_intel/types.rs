//! Unified memory tiers, components, snapshots and estimates.
//!
//! Measurements, allocations, reservations, mappings and estimates are
//! explicitly different. Components carry an overlap flag so aggregates cannot
//! be silently double-counted.

use serde::{Deserialize, Serialize};

pub const MEMORY_INTEL_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryTier {
    DeviceVram,
    HostRam,
    HostPinned,
    MappedFile,
    PageCache,
    Storage,
    Unknown,
}

impl MemoryTier {
    pub fn label(self) -> &'static str {
        match self {
            Self::DeviceVram => "device-vram",
            Self::HostRam => "host-ram",
            Self::HostPinned => "host-pinned",
            Self::MappedFile => "mapped-file",
            Self::PageCache => "page-cache",
            Self::Storage => "storage",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComponentKind {
    Weights,
    KvCache,
    ComputeBuffers,
    BackendWorkspace,
    Staging,
    Metadata,
    Tokenizer,
    MappedFile,
    ProcessTotal,
    MoeExperts,
    Other,
    Unaccounted,
}

impl ComponentKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Weights => "weights",
            Self::KvCache => "kv-cache",
            Self::ComputeBuffers => "compute-buffers",
            Self::BackendWorkspace => "backend-workspace",
            Self::Staging => "staging",
            Self::Metadata => "metadata",
            Self::Tokenizer => "tokenizer",
            Self::MappedFile => "mapped-file",
            Self::ProcessTotal => "process-total",
            Self::MoeExperts => "moe-experts",
            Self::Other => "other",
            Self::Unaccounted => "unaccounted",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeasurementBasis {
    Measured,
    Allocated,
    Reserved,
    Mapped,
    Estimated,
    Inferred,
}

impl MeasurementBasis {
    pub fn is_measured(self) -> bool {
        matches!(self, Self::Measured | Self::Allocated)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryComponent {
    pub kind: ComponentKind,
    pub tier: MemoryTier,
    pub device_id: Option<String>,
    pub bytes: u64,
    pub basis: MeasurementBasis,
    pub source: String,
    pub confidence_bps: u16,
    /// True when this component overlaps another component in the same
    /// snapshot (for example process RSS includes mapped weights).
    pub overlapping: bool,
    pub detail: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierCapacity {
    pub tier: MemoryTier,
    pub device_id: Option<String>,
    pub total_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemorySnapshot {
    pub schema_version: u32,
    pub snapshot_id: String,
    pub model_fingerprint: Option<String>,
    pub hardware_fingerprint: String,
    pub runtime_key: String,
    pub backend: String,
    pub device_ids: Vec<String>,
    pub context_tokens: u32,
    pub gpu_layers: u32,
    /// `model-loaded` or `steady-state` when the observation phase is known.
    #[serde(default)]
    pub phase: String,
    pub captured_at_unix_ms: Option<u64>,
    pub capacities: Vec<TierCapacity>,
    pub components: Vec<MemoryComponent>,
    pub process_rss_bytes: Option<u64>,
    pub process_pss_bytes: Option<u64>,
    pub unaccounted_bytes: Option<u64>,
    pub notes: Vec<String>,
    pub limitations: Vec<String>,
}

impl MemorySnapshot {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != MEMORY_INTEL_SCHEMA_VERSION {
            return Err(format!(
                "unsupported memory snapshot schema {}",
                self.schema_version
            ));
        }
        if self.snapshot_id.is_empty() {
            return Err("memory snapshot id is empty".to_string());
        }
        if self.hardware_fingerprint.is_empty() {
            return Err("memory snapshot has no hardware fingerprint".to_string());
        }
        for component in &self.components {
            if component.confidence_bps > 10_000 {
                return Err("component confidence exceeds 10000 bps".to_string());
            }
        }
        Ok(())
    }

    pub fn total_for(&self, kind: ComponentKind, tier: MemoryTier) -> u64 {
        self.components
            .iter()
            .filter(|component| component.kind == kind && component.tier == tier)
            .fold(0u64, |total, component| {
                total.saturating_add(component.bytes)
            })
    }

    /// Sum of non-overlapping components. Overlapping process totals/mappings
    /// are deliberately excluded.
    pub fn accounted_bytes(&self) -> u64 {
        self.components
            .iter()
            .filter(|component| {
                !component.overlapping && component.kind != ComponentKind::Unaccounted
            })
            .fold(0u64, |total, component| {
                total.saturating_add(component.bytes)
            })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryEstimate {
    pub schema_version: u32,
    pub model_fingerprint: Option<String>,
    pub context_tokens: u32,
    pub batch_tokens: u32,
    pub sequences: u32,
    pub kv_type_k: String,
    pub kv_type_v: String,
    pub gpu_layers: u32,
    pub total_layers: u32,
    pub weights_bytes: u64,
    pub kv_cache_bytes: u64,
    pub compute_bytes: u64,
    pub runtime_overhead_bytes: u64,
    pub repack_overhead_bytes: u64,
    pub staging_bytes: u64,
    pub host_required_bytes: u64,
    pub vram_required_bytes: u64,
    pub per_layer_weight_bytes: u64,
    pub confidence_bps: u16,
    pub assumptions: Vec<String>,
    pub unknowns: Vec<String>,
}

impl MemoryEstimate {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != MEMORY_INTEL_SCHEMA_VERSION {
            return Err(format!(
                "unsupported memory estimate schema {}",
                self.schema_version
            ));
        }
        if self.confidence_bps > 10_000 {
            return Err("memory estimate confidence exceeds 10000 bps".to_string());
        }
        if self.total_layers == 0 {
            return Err("memory estimate has no layers".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryPressureState {
    Normal,
    Elevated,
    High,
    Critical,
    Unknown,
}

impl MemoryPressureState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Elevated => "elevated",
            Self::High => "high",
            Self::Critical => "critical",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryPressure {
    pub schema_version: u32,
    pub state: MemoryPressureState,
    pub host_used_bps: Option<u32>,
    pub device_used_bps: Option<u32>,
    pub slot_used_bps: Option<u32>,
    pub sampled_at_unix_ms: Option<u64>,
    pub reasons: Vec<String>,
    pub limitations: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyState {
    Unloaded,
    Loading,
    HostResident,
    HostPinned,
    DeviceResident,
    PartiallyResident,
    Mapped,
    StorageBacked,
    Evicting,
    Transferring,
    Unknown,
    Unsupported,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyOperation {
    GpuLayerPlacement,
    KvOffload,
    PagePrefetch,
    PageRelease,
    HostPinnedStaging,
    TensorTransferBenchmark,
    DynamicWeightMove,
    DynamicKvMove,
    ExpertGranularMove,
    StorageBackedMmap,
    MultiDeviceLayerSplit,
}

impl ResidencyOperation {
    pub fn label(self) -> &'static str {
        match self {
            Self::GpuLayerPlacement => "gpu-layer-placement",
            Self::KvOffload => "kv-offload",
            Self::PagePrefetch => "page-prefetch",
            Self::PageRelease => "page-release",
            Self::HostPinnedStaging => "host-pinned-staging",
            Self::TensorTransferBenchmark => "tensor-transfer-benchmark",
            Self::DynamicWeightMove => "dynamic-weight-move",
            Self::DynamicKvMove => "dynamic-kv-move",
            Self::ExpertGranularMove => "expert-granular-move",
            Self::StorageBackedMmap => "storage-backed-mmap",
            Self::MultiDeviceLayerSplit => "multi-device-layer-split",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    Supported,
    Restricted,
    Unverified,
    Unsupported,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidencyCapability {
    pub operation: ResidencyOperation,
    pub capability: Capability,
    pub requires_restart: bool,
    pub note: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryObjective {
    MaxThroughput,
    MinTtft,
    MinMemory,
    MaxContext,
    Balanced,
    UserConstrained,
}

impl MemoryObjective {
    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().replace('_', "-").as_str() {
            "throughput" | "max-throughput" => Some(Self::MaxThroughput),
            "ttft" | "min-ttft" => Some(Self::MinTtft),
            "memory" | "min-memory" => Some(Self::MinMemory),
            "context" | "max-context" => Some(Self::MaxContext),
            "balanced" => Some(Self::Balanced),
            "constrained" | "user-constrained" => Some(Self::UserConstrained),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::MaxThroughput => "max-throughput",
            Self::MinTtft => "min-ttft",
            Self::MinMemory => "min-memory",
            Self::MaxContext => "max-context",
            Self::Balanced => "balanced",
            Self::UserConstrained => "user-constrained",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryConstraints {
    pub max_ram_bytes: Option<u64>,
    pub max_vram_bytes: Option<u64>,
    pub max_context_tokens: Option<u32>,
    pub min_headroom_bytes: u64,
    pub objective: MemoryObjective,
}

impl Default for MemoryConstraints {
    fn default() -> Self {
        Self {
            max_ram_bytes: None,
            max_vram_bytes: None,
            max_context_tokens: None,
            min_headroom_bytes: 256 * 1024 * 1024,
            objective: MemoryObjective::Balanced,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredictedPerformance {
    pub decode_tokens_per_second: Option<f64>,
    pub time_to_first_token_ns: Option<u64>,
    pub confidence_bps: u16,
    pub evidence_count: u32,
    pub basis: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlacementCandidate {
    pub id: String,
    pub gpu_layers: u32,
    pub context_tokens: u32,
    pub kv_type_k: String,
    pub kv_type_v: String,
    pub estimate: MemoryEstimate,
    pub feasible: bool,
    pub rejection_reasons: Vec<String>,
    pub predicted: Option<PredictedPerformance>,
    pub residency: ResidencyState,
    pub explanation: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryPlan {
    pub schema_version: u32,
    pub plan_id: String,
    pub model_fingerprint: Option<String>,
    pub hardware_fingerprint: String,
    pub constraints: MemoryConstraints,
    pub candidates: Vec<PlacementCandidate>,
    pub selected: Option<String>,
    pub alternatives: Vec<String>,
    pub capabilities: Vec<ResidencyCapability>,
    pub explanations: Vec<String>,
    pub unsupported_operations: Vec<String>,
    pub calibration_recommendation: Option<String>,
    pub confidence_bps: u16,
    pub created_at_unix_ms: Option<u64>,
    pub limitations: Vec<String>,
}

impl MemoryPlan {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != MEMORY_INTEL_SCHEMA_VERSION {
            return Err(format!(
                "unsupported memory plan schema {}",
                self.schema_version
            ));
        }
        if self.plan_id.is_empty() {
            return Err("memory plan id is empty".to_string());
        }
        if let Some(selected) = &self.selected {
            if !self
                .candidates
                .iter()
                .any(|candidate| &candidate.id == selected)
            {
                return Err("selected placement is not a candidate".to_string());
            }
        }
        Ok(())
    }
}
