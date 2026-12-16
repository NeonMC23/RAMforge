//! Bounded weight streaming foundations: GGUF storage -> managed host RAM.
//!
//! This module owns the RAMforge side of a practical three-tier weight model:
//!
//! - **Storage tier**: immutable weight bytes in GGUF file(s), read through
//!   `GgufDataSource` positional reads. The source may be split into shards;
//!   offsets in descriptors are virtual data-source offsets.
//! - **Host RAM tier**: resident weight units and one reusable staging buffer,
//!   both charged to a shared `MemoryBudget`. Units are admitted under an
//!   explicit resident capacity and evicted LRU while respecting logical pins.
//! - **Device VRAM tier**: owned by forgeCORE/forge-staging. At the current pin
//!   only static whole-layer staging and explicit transfer primitives exist;
//!   there is no live-graph weight replacement contract, so this module never
//!   fabricates a device-resident state or a SSD -> VRAM execution claim.
//!
//! A weight unit is a tensor, a transformer layer, or a routed MoE expert
//! (all routed expert tensors for one layer/expert). The manager performs real
//! reads into an accounted staging buffer and copies them into accounted
//! resident storage. It does not execute inference or modify live native
//! graphs. See `docs/research/R11_WEIGHT_STREAMING/README.md` for the ownership
//! model and the forgeCORE integration contract required for native streaming.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use ramforge_core::datasource::GgufDataSource;
use ramforge_core::memory::MemoryBudget;
use ramforge_core::model::{GgufModel, TensorDescriptor};
use ramforge_core::{DataSourceError, MemoryError};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::layer_read::{MAX_COALESCED_GAP_BYTES, MAX_COALESCED_SPAN_BYTES};

pub const WEIGHT_STREAMING_SCHEMA_VERSION: u32 = 1;

static NEXT_MANAGER_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightTier {
    Storage,
    HostRam,
    DeviceVram,
}

impl WeightTier {
    pub fn label(self) -> &'static str {
        match self {
            Self::Storage => "storage",
            Self::HostRam => "host-ram",
            Self::DeviceVram => "device-vram",
        }
    }
}

/// Ownership and capability boundary for one tier. This is a description of
/// the current substrate, not a claim that every transition is executable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightTierBoundary {
    pub tier: WeightTier,
    pub owner: String,
    pub backing: String,
    pub live_streaming_supported: bool,
    pub notes: Vec<String>,
}

pub fn weight_tier_boundaries() -> Vec<WeightTierBoundary> {
    vec![
        WeightTierBoundary {
            tier: WeightTier::Storage,
            owner: "RAMforge (GgufDataSource); the OS owns page cache".to_string(),
            backing: "GGUF file(s), single or split shards".to_string(),
            live_streaming_supported: true,
            notes: vec![
                "RAMforge issues bounded positional reads for selected tensor/expert ranges"
                    .to_string(),
                "reads may be served from the OS page cache; physical bytes are not guaranteed"
                    .to_string(),
            ],
        },
        WeightTierBoundary {
            tier: WeightTier::HostRam,
            owner: "RAMforge (MemoryBudget + WeightStreamingManager)".to_string(),
            backing: "managed resident byte vectors + one reusable staging buffer".to_string(),
            live_streaming_supported: true,
            notes: vec![
                "resident units and staging capacity are charged to the caller's MemoryBudget"
                    .to_string(),
                "logical pins protect a unit from cache eviction; they are not CUDA pinned memory"
                    .to_string(),
            ],
        },
        WeightTierBoundary {
            tier: WeightTier::DeviceVram,
            owner: "forgeCORE / forge-staging (not RAMforge live weight replacement)".to_string(),
            backing: "static whole-layer staging or explicit staging buffers".to_string(),
            live_streaming_supported: false,
            notes: vec![
                "no live-graph tensor/layer/expert replacement or per-tensor override API at the pin"
                    .to_string(),
                "no controlled SSD-to-VRAM streaming during ForgeCore decode; RAMforge does not simulate one"
                    .to_string(),
            ],
        },
    ]
}

/// Explicit residency state for a weight unit managed by this module.
///
/// `LoadingHost` is transient while a load is in progress; callers observe
/// either `StorageBacked` or `HostResident`. No device state is exposed because
/// the pinned ForgeCore API cannot consume streamed weights in a live graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightResidencyState {
    StorageBacked,
    LoadingHost,
    HostResident,
}

impl WeightResidencyState {
    pub fn label(self) -> &'static str {
        match self {
            Self::StorageBacked => "storage-backed",
            Self::LoadingHost => "loading-host",
            Self::HostResident => "host-resident",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WeightUnitId {
    Tensor { name: String },
    Layer { layer: u32 },
    Expert { layer: u32, expert: u32 },
}

impl fmt::Display for WeightUnitId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tensor { name } => write!(formatter, "tensor:{name}"),
            Self::Layer { layer } => write!(formatter, "layer:{layer}"),
            Self::Expert { layer, expert } => write!(formatter, "expert:{layer}:{expert}"),
        }
    }
}

impl FromStr for WeightUnitId {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let trimmed = value.trim();
        if let Some(name) = trimmed.strip_prefix("tensor:") {
            if name.is_empty() {
                return Err("tensor weight unit requires a tensor name".to_string());
            }
            return Ok(Self::Tensor {
                name: name.to_string(),
            });
        }
        if let Some(layer) = trimmed.strip_prefix("layer:") {
            let layer = layer
                .parse::<u32>()
                .map_err(|_| format!("invalid layer weight unit '{trimmed}'"))?;
            return Ok(Self::Layer { layer });
        }
        if let Some(rest) = trimmed.strip_prefix("expert:") {
            let (layer, expert) = rest.split_once(':').ok_or_else(|| {
                format!("expert weight unit must be expert:LAYER:EXPERT, got '{trimmed}'")
            })?;
            let layer = layer
                .parse::<u32>()
                .map_err(|_| format!("invalid layer in expert weight unit '{trimmed}'"))?;
            let expert = expert
                .parse::<u32>()
                .map_err(|_| format!("invalid expert in expert weight unit '{trimmed}'"))?;
            return Ok(Self::Expert { layer, expert });
        }
        Err(format!(
            "unknown weight unit '{trimmed}' (expected layer:N, tensor:NAME, or expert:LAYER:EXPERT)"
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WeightSegment {
    pub descriptor_index: usize,
    pub tensor_name: String,
    /// Byte offset inside the tensor (non-zero for expert slices).
    pub tensor_offset: u64,
    /// Data-source virtual file offset where this segment begins.
    pub file_offset: u64,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WeightReadMember {
    pub segment_index: usize,
    pub offset_in_range: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WeightReadRange {
    pub file_offset: u64,
    pub bytes: u64,
    pub logical_bytes: u64,
    pub gap_bytes: u64,
    /// True when every member is a full tensor descriptor. A coalesced range
    /// of multiple full tensors can use the data source's tensor-coalescing
    /// read path; partial expert slices are read individually.
    pub full_tensor_group: bool,
    pub members: Vec<WeightReadMember>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WeightReadPlan {
    pub logical_bytes: u64,
    pub physical_bytes: u64,
    pub gap_bytes: u64,
    pub coalesced_ranges: usize,
    pub ranges: Vec<WeightReadRange>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WeightUnitPlan {
    pub id: WeightUnitId,
    pub segments: Vec<WeightSegment>,
    pub total_bytes: u64,
    pub physical_bytes: u64,
    pub gap_bytes: u64,
    pub read_plan: WeightReadPlan,
}

/// Resolve a weight unit from GGUF metadata/descriptors and build a bounded
/// read plan. No payload bytes are read.
pub fn resolve_weight_unit(
    model: &GgufModel,
    id: &WeightUnitId,
) -> Result<WeightUnitPlan, WeightStreamingError> {
    let mut segments = Vec::new();
    match id {
        WeightUnitId::Tensor { name } => {
            let (index, descriptor) = model
                .tensors
                .iter()
                .enumerate()
                .find(|(_, descriptor)| descriptor.name == *name)
                .ok_or_else(|| WeightStreamingError::UnitNotFound(id.to_string()))?;
            segments.push(full_tensor_segment(index, descriptor)?);
        }
        WeightUnitId::Layer { layer } => {
            let prefix = format!("blk.{layer}.");
            for (index, descriptor) in model.tensors.iter().enumerate() {
                if descriptor.name.starts_with(&prefix) {
                    segments.push(full_tensor_segment(index, descriptor)?);
                }
            }
            if segments.is_empty() {
                return Err(WeightStreamingError::UnitNotFound(format!(
                    "{id} (no tensors with prefix '{prefix}')"
                )));
            }
        }
        WeightUnitId::Expert { layer, expert } => {
            let info = model.info();
            let expert_count = info.expert_count.ok_or_else(|| {
                WeightStreamingError::ExpertMetadataUnavailable(format!(
                    "{id}: expert_count metadata is unavailable"
                ))
            })?;
            if expert_count == 0 {
                return Err(WeightStreamingError::ExpertMetadataUnavailable(format!(
                    "{id}: expert_count is zero"
                )));
            }
            if u64::from(*expert) >= expert_count {
                return Err(WeightStreamingError::ExpertOutOfRange {
                    layer: *layer,
                    expert: *expert,
                    expert_count,
                });
            }
            let prefix = format!("blk.{layer}.");
            for (index, descriptor) in model.tensors.iter().enumerate() {
                if !descriptor.name.starts_with(&prefix)
                    || !is_routed_expert_tensor(&descriptor.name)
                {
                    continue;
                }
                let byte_length = descriptor.byte_length.ok_or_else(|| {
                    WeightStreamingError::UnknownByteLength(descriptor.name.clone())
                })?;
                if byte_length == 0 {
                    return Err(WeightStreamingError::InvalidDescriptor(format!(
                        "tensor '{}' has zero byte length",
                        descriptor.name
                    )));
                }
                if let Some(last_dimension) = descriptor.dimensions.last() {
                    if *last_dimension != expert_count {
                        return Err(WeightStreamingError::ExpertMetadataUnavailable(format!(
                            "{id}: tensor '{}' outermost dimension {} disagrees with expert_count {}",
                            descriptor.name, last_dimension, expert_count
                        )));
                    }
                }
                if byte_length % expert_count != 0 {
                    return Err(WeightStreamingError::ExpertMetadataUnavailable(format!(
                        "{id}: tensor '{}' byte length {} is not divisible by {} experts",
                        descriptor.name, byte_length, expert_count
                    )));
                }
                let per_expert = byte_length / expert_count;
                if per_expert == 0 {
                    return Err(WeightStreamingError::InvalidDescriptor(format!(
                        "tensor '{}' has zero bytes per expert",
                        descriptor.name
                    )));
                }
                let tensor_offset = u64::from(*expert).saturating_mul(per_expert);
                let file_offset = descriptor
                    .file_offset
                    .checked_add(tensor_offset)
                    .ok_or_else(|| {
                        WeightStreamingError::InvalidDescriptor(format!(
                            "expert slice offset overflow for '{}'",
                            descriptor.name
                        ))
                    })?;
                segments.push(WeightSegment {
                    descriptor_index: index,
                    tensor_name: descriptor.name.clone(),
                    tensor_offset,
                    file_offset,
                    bytes: per_expert,
                });
            }
            if segments.is_empty() {
                return Err(WeightStreamingError::UnitNotFound(format!(
                    "{id} (no routed expert tensors with prefix '{prefix}')"
                )));
            }
        }
    }

    let read_plan = build_weight_read_plan(model, &segments)?;
    let total_bytes = segments.iter().try_fold(0u64, |total, segment| {
        total.checked_add(segment.bytes).ok_or_else(|| {
            WeightStreamingError::InvalidDescriptor("weight unit size overflow".to_string())
        })
    })?;
    Ok(WeightUnitPlan {
        id: id.clone(),
        segments,
        total_bytes,
        physical_bytes: read_plan.physical_bytes,
        gap_bytes: read_plan.gap_bytes,
        read_plan,
    })
}

fn is_routed_expert_tensor(name: &str) -> bool {
    name.contains("_exps") || name.contains(".expert")
}

fn full_tensor_segment(
    descriptor_index: usize,
    descriptor: &TensorDescriptor,
) -> Result<WeightSegment, WeightStreamingError> {
    let bytes = descriptor
        .byte_length
        .ok_or_else(|| WeightStreamingError::UnknownByteLength(descriptor.name.clone()))?;
    if bytes == 0 {
        return Err(WeightStreamingError::InvalidDescriptor(format!(
            "tensor '{}' has zero byte length",
            descriptor.name
        )));
    }
    if descriptor.file_offset.checked_add(bytes).is_none() {
        return Err(WeightStreamingError::InvalidDescriptor(format!(
            "tensor '{}' file range overflows",
            descriptor.name
        )));
    }
    Ok(WeightSegment {
        descriptor_index,
        tensor_name: descriptor.name.clone(),
        tensor_offset: 0,
        file_offset: descriptor.file_offset,
        bytes,
    })
}

fn segment_is_full_tensor(segment: &WeightSegment, descriptor: &TensorDescriptor) -> bool {
    segment.tensor_offset == 0 && descriptor.byte_length == Some(segment.bytes)
}

fn build_weight_read_plan(
    model: &GgufModel,
    segments: &[WeightSegment],
) -> Result<WeightReadPlan, WeightStreamingError> {
    if segments.is_empty() {
        return Err(WeightStreamingError::InvalidDescriptor(
            "weight unit has no segments".to_string(),
        ));
    }
    let mut ordered: Vec<usize> = (0..segments.len()).collect();
    ordered.sort_by_key(|index| (segments[*index].file_offset, *index));
    let mut ranges: Vec<WeightReadRange> = Vec::new();
    let mut previous_end: Option<u64> = None;

    for segment_index in ordered {
        let segment = &segments[segment_index];
        let descriptor = model.tensors.get(segment.descriptor_index).ok_or_else(|| {
            WeightStreamingError::InvalidDescriptor(format!(
                "segment tensor '{}' descriptor index {} is out of bounds",
                segment.tensor_name, segment.descriptor_index
            ))
        })?;
        let tensor_bytes = descriptor
            .byte_length
            .ok_or_else(|| WeightStreamingError::UnknownByteLength(descriptor.name.clone()))?;
        let slice_end = segment
            .tensor_offset
            .checked_add(segment.bytes)
            .ok_or_else(|| {
                WeightStreamingError::InvalidDescriptor(format!(
                    "segment '{}' slice overflows",
                    segment.tensor_name
                ))
            })?;
        if slice_end > tensor_bytes {
            return Err(WeightStreamingError::InvalidDescriptor(format!(
                "segment '{}' slice {}..{} exceeds tensor length {}",
                segment.tensor_name, segment.tensor_offset, slice_end, tensor_bytes
            )));
        }
        let segment_end = segment
            .file_offset
            .checked_add(segment.bytes)
            .ok_or_else(|| {
                WeightStreamingError::InvalidDescriptor(format!(
                    "segment '{}' file range overflows",
                    segment.tensor_name
                ))
            })?;
        if let Some(previous_end) = previous_end {
            if segment.file_offset < previous_end {
                return Err(WeightStreamingError::InvalidDescriptor(format!(
                    "segment '{}' overlaps a previous weight segment",
                    segment.tensor_name
                )));
            }
        }
        let full_tensor = segment_is_full_tensor(segment, descriptor);
        let mut appended = false;
        if full_tensor {
            if let Some(last) = ranges.last_mut() {
                if last.full_tensor_group {
                    let last_end = last.file_offset.checked_add(last.bytes).ok_or_else(|| {
                        WeightStreamingError::InvalidDescriptor(
                            "weight read range end overflow".to_string(),
                        )
                    })?;
                    let gap = segment.file_offset.saturating_sub(last_end);
                    let candidate_span =
                        segment_end.checked_sub(last.file_offset).ok_or_else(|| {
                            WeightStreamingError::InvalidDescriptor(
                                "weight read range span underflow".to_string(),
                            )
                        })?;
                    if segment.file_offset >= last_end
                        && gap <= MAX_COALESCED_GAP_BYTES
                        && candidate_span <= MAX_COALESCED_SPAN_BYTES
                    {
                        let offset_in_range = segment.file_offset - last.file_offset;
                        last.members.push(WeightReadMember {
                            segment_index,
                            offset_in_range,
                        });
                        last.bytes = candidate_span;
                        last.logical_bytes = last
                            .logical_bytes
                            .checked_add(segment.bytes)
                            .ok_or_else(|| {
                                WeightStreamingError::InvalidDescriptor(
                                    "weight read range logical bytes overflow".to_string(),
                                )
                            })?;
                        last.gap_bytes = last.gap_bytes.checked_add(gap).ok_or_else(|| {
                            WeightStreamingError::InvalidDescriptor(
                                "weight read range gap bytes overflow".to_string(),
                            )
                        })?;
                        appended = true;
                    }
                }
            }
        }
        if !appended {
            ranges.push(WeightReadRange {
                file_offset: segment.file_offset,
                bytes: segment.bytes,
                logical_bytes: segment.bytes,
                gap_bytes: 0,
                full_tensor_group: full_tensor,
                members: vec![WeightReadMember {
                    segment_index,
                    offset_in_range: 0,
                }],
            });
        }
        previous_end = Some(segment_end);
    }

    let physical_bytes = ranges.iter().try_fold(0u64, |total, range| {
        total.checked_add(range.bytes).ok_or_else(|| {
            WeightStreamingError::InvalidDescriptor("weight read plan size overflow".to_string())
        })
    })?;
    let gap_bytes = ranges.iter().try_fold(0u64, |total, range| {
        total.checked_add(range.gap_bytes).ok_or_else(|| {
            WeightStreamingError::InvalidDescriptor(
                "weight read plan gap size overflow".to_string(),
            )
        })
    })?;
    let logical_bytes = segments.iter().try_fold(0u64, |total, segment| {
        total.checked_add(segment.bytes).ok_or_else(|| {
            WeightStreamingError::InvalidDescriptor("weight read plan logical overflow".to_string())
        })
    })?;
    Ok(WeightReadPlan {
        logical_bytes,
        physical_bytes,
        gap_bytes,
        coalesced_ranges: ranges
            .iter()
            .filter(|range| range.members.len() > 1)
            .count(),
        ranges,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightStreamingConfig {
    /// Maximum resident weight bytes retained by the manager. Staging bytes are
    /// bounded separately and charged to the same MemoryBudget.
    pub resident_capacity_bytes: u64,
    /// Reusable staging buffer capacity. The largest physical read range of a
    /// loaded unit must fit here.
    pub staging_bytes: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightStreamingStats {
    pub hits: u64,
    pub misses: u64,
    pub loads: u64,
    pub load_failures: u64,
    pub evictions: u64,
    pub evicted_bytes: u64,
    pub bytes_loaded: u64,
    pub physical_bytes_read: u64,
    pub gap_bytes_read: u64,
    pub read_ranges: u64,
    pub coalesced_ranges: u64,
    pub bytes_copied: u64,
    pub read_ns: u64,
    pub staging_allocations: u64,
    pub staging_reuses: u64,
    pub staging_charge_bytes: u64,
    pub current_entries: u64,
    pub current_bytes: u64,
    /// Bytes reserved for asynchronous loads that have not published yet.
    pub reserved_bytes: u64,
    pub peak_entries: u64,
    pub peak_bytes: u64,
    pub pinned_entries: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightResidencyEntry {
    pub unit: WeightUnitId,
    pub state: WeightResidencyState,
    pub bytes: u64,
    pub segments: usize,
    pub pinned: bool,
    pub access_count: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightStreamingSnapshot {
    pub schema_version: u32,
    pub config: WeightStreamingConfig,
    pub stats: WeightStreamingStats,
    pub entries: Vec<WeightResidencyEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightLoadReport {
    pub schema_version: u32,
    pub unit: WeightUnitId,
    pub hit: bool,
    pub state_before: WeightResidencyState,
    pub state_after: WeightResidencyState,
    pub unit_bytes: u64,
    pub segments: usize,
    pub read_ranges: usize,
    pub coalesced_ranges: usize,
    pub physical_bytes_read: u64,
    pub gap_bytes_read: u64,
    pub evicted_units: Vec<WeightUnitId>,
    pub evicted_bytes: u64,
    pub staging_bytes_used: u64,
    pub staging_reused: bool,
    pub resident_entries_after: u64,
    pub resident_bytes_after: u64,
    pub load_ns: u64,
}

#[derive(Debug, Clone)]
pub struct ResidentWeightSegment {
    pub descriptor_index: usize,
    pub tensor_name: String,
    pub tensor_offset: u64,
    pub file_offset: u64,
    pub bytes: u64,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct ResidentWeightUnit {
    pub plan: WeightUnitPlan,
    pub segments: Vec<ResidentWeightSegment>,
    pub pinned: bool,
    pub access_count: u64,
}

#[derive(Debug, Error)]
pub enum WeightStreamingError {
    #[error("invalid weight streaming configuration: {0}")]
    InvalidConfig(String),
    #[error("weight unit not found: {0}")]
    UnitNotFound(String),
    #[error("tensor byte length is unknown: {0}")]
    UnknownByteLength(String),
    #[error("invalid weight descriptor: {0}")]
    InvalidDescriptor(String),
    #[error("expert metadata unavailable: {0}")]
    ExpertMetadataUnavailable(String),
    #[error("expert {expert} is outside 0..{expert_count} for layer {layer}")]
    ExpertOutOfRange {
        layer: u32,
        expert: u32,
        expert_count: u64,
    },
    #[error(
        "weight unit {unit} requires {required_bytes} resident bytes, exceeding capacity {capacity_bytes}"
    )]
    UnitTooLarge {
        unit: String,
        required_bytes: u64,
        capacity_bytes: u64,
    },
    #[error(
        "weight unit {unit} needs a {required_bytes}-byte read range, exceeding the {staging_bytes}-byte staging buffer"
    )]
    StagingTooSmall {
        unit: String,
        required_bytes: u64,
        staging_bytes: u64,
    },
    #[error(
        "insufficient reclaimable memory for {unit}: need {required_bytes} bytes, available including reclaimable cache {available_bytes} bytes"
    )]
    InsufficientMemory {
        unit: String,
        required_bytes: u64,
        available_bytes: u64,
    },
    #[error(
        "capacity exhausted for {unit}: resident {resident_bytes} bytes plus unit {unit_bytes} bytes exceeds capacity {capacity_bytes} after reclaiming unprotected entries"
    )]
    CapacityExhausted {
        unit: String,
        unit_bytes: u64,
        resident_bytes: u64,
        capacity_bytes: u64,
    },
    #[error("weight unit {0} is protected (pinned) from eviction")]
    ProtectedUnit(String),
    #[error("weight unit {0} is not resident")]
    UnitNotResident(String),
    #[error("weight unit {0} already has an in-flight asynchronous request")]
    UnitInFlight(String),
    #[error("weight request cancelled: {0}")]
    Cancelled(String),
    #[error("asynchronous streaming runtime is shut down: {0}")]
    AsyncShutdown(String),
    #[error("asynchronous weight load failed: {0}")]
    AsyncFailure(String),
    #[error("asynchronous streaming backpressure: {0}")]
    Backpressure(String),
    #[error("asynchronous reservations are still active: {0}")]
    ActiveAsyncReservations(String),
    #[error("memory budget error: {0}")]
    Budget(String),
    #[error("data source error: {0}")]
    DataSource(#[from] DataSourceError),
    #[error("allocation failed: {0}")]
    Allocation(String),
    #[error("accounting invariant violation: {0}")]
    Accounting(String),
}

impl From<MemoryError> for WeightStreamingError {
    fn from(error: MemoryError) -> Self {
        Self::Budget(error.to_string())
    }
}

struct CachedResidentUnit {
    unit: ResidentWeightUnit,
    charge_names: Vec<String>,
    pin_count: u32,
}

struct ReservedUnitCharge {
    bytes: u64,
    charge_names: Vec<String>,
}

/// Reserved destination buffers and accounting for one asynchronous load.
/// The manager has already charged `MemoryBudget` and reserved resident capacity;
/// callers read into `data` without holding cache or budget locks, then call
/// `publish_async_reserved` or `abort_async_reserved`.
pub(crate) struct ReservedWeightUnit {
    pub id: WeightUnitId,
    pub plan: WeightUnitPlan,
    pub data: Vec<Vec<u8>>,
    pub evicted_units: Vec<WeightUnitId>,
    pub evicted_bytes: u64,
}

pub(crate) enum AsyncReservationOutcome {
    Resident(WeightLoadReport),
    Reserved(ReservedWeightUnit),
}

pub(crate) struct LoadIoStats {
    pub read_ranges: u64,
    pub coalesced_ranges: u64,
    pub bytes_copied: u64,
    pub read_ns: u64,
}

/// Bounded SSD -> host RAM weight streaming cache.
///
/// The manager owns no ambient memory accounting: every resident byte and the
/// staging buffer are charged to the caller's `MemoryBudget`. Call `close` (or
/// `clear` followed by releasing the staging charge) before discarding a
/// manager that shares a long-lived budget. `close` is idempotent.
pub struct WeightStreamingManager {
    config: WeightStreamingConfig,
    charge_prefix: String,
    entries: HashMap<WeightUnitId, CachedResidentUnit>,
    /// Front is most recently used; back is least recently used.
    lru: VecDeque<WeightUnitId>,
    staging: Option<Vec<u8>>,
    stats: WeightStreamingStats,
    reserved_units: HashMap<WeightUnitId, ReservedUnitCharge>,
}

impl WeightStreamingManager {
    pub fn new(config: WeightStreamingConfig) -> Result<Self, WeightStreamingError> {
        if config.resident_capacity_bytes == 0 {
            return Err(WeightStreamingError::InvalidConfig(
                "resident capacity must be positive".to_string(),
            ));
        }
        if config.staging_bytes == 0 {
            return Err(WeightStreamingError::InvalidConfig(
                "staging capacity must be positive".to_string(),
            ));
        }
        let id = NEXT_MANAGER_ID.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            config,
            charge_prefix: format!("weight_stream:{id}"),
            entries: HashMap::new(),
            lru: VecDeque::new(),
            staging: None,
            stats: WeightStreamingStats {
                staging_charge_bytes: 0,
                ..WeightStreamingStats::default()
            },
            reserved_units: HashMap::new(),
        })
    }

    pub fn config(&self) -> WeightStreamingConfig {
        self.config
    }

    pub(crate) fn charge_prefix(&self) -> &str {
        &self.charge_prefix
    }

    pub fn stats(&self) -> WeightStreamingStats {
        self.stats.clone()
    }

    pub fn is_resident(&self, id: &WeightUnitId) -> bool {
        self.entries.contains_key(id)
    }

    pub fn residency_state(&self, id: &WeightUnitId) -> WeightResidencyState {
        if self.entries.contains_key(id) {
            WeightResidencyState::HostResident
        } else {
            WeightResidencyState::StorageBacked
        }
    }

    pub fn resident_bytes(&self, id: &WeightUnitId) -> Option<u64> {
        self.entries
            .get(id)
            .map(|entry| entry.unit.plan.total_bytes)
    }

    pub fn with_resident<R>(
        &self,
        id: &WeightUnitId,
        use_unit: impl FnOnce(&ResidentWeightUnit) -> R,
    ) -> Option<R> {
        self.entries.get(id).map(|entry| use_unit(&entry.unit))
    }

    /// Current logical pin reference count for a resident unit. Zero means the
    /// unit is not protected from eviction.
    pub fn pin_count(&self, id: &WeightUnitId) -> Option<u32> {
        self.entries.get(id).map(|entry| entry.pin_count)
    }

    fn resident_hit_report(&mut self, id: &WeightUnitId) -> Option<WeightLoadReport> {
        if !self.entries.contains_key(id) {
            return None;
        }
        let entry = self.entries.get_mut(id).expect("entry validated above");
        entry.unit.access_count = entry.unit.access_count.saturating_add(1);
        let report = WeightLoadReport {
            schema_version: WEIGHT_STREAMING_SCHEMA_VERSION,
            unit: id.clone(),
            hit: true,
            state_before: WeightResidencyState::HostResident,
            state_after: WeightResidencyState::HostResident,
            unit_bytes: entry.unit.plan.total_bytes,
            segments: entry.unit.plan.segments.len(),
            read_ranges: 0,
            coalesced_ranges: 0,
            physical_bytes_read: 0,
            gap_bytes_read: 0,
            evicted_units: Vec::new(),
            evicted_bytes: 0,
            staging_bytes_used: 0,
            staging_reused: false,
            resident_entries_after: self.stats.current_entries,
            resident_bytes_after: self.stats.current_bytes,
            load_ns: 0,
        };
        self.touch_lru(id);
        self.stats.hits = self.stats.hits.saturating_add(1);
        Some(report)
    }

    pub(crate) fn record_hit_if_resident(
        &mut self,
        id: &WeightUnitId,
    ) -> Option<WeightLoadReport> {
        self.resident_hit_report(id)
    }

    /// Demand-load a weight unit into managed host RAM. Hits touch the LRU
    /// without reading from storage; misses evict unprotected LRU entries as
    /// needed, read through the reusable staging buffer, and insert atomically.
    pub fn ensure_resident(
        &mut self,
        id: &WeightUnitId,
        source: &GgufDataSource,
        budget: &mut MemoryBudget,
    ) -> Result<WeightLoadReport, WeightStreamingError> {
        let started = Instant::now();
        if let Some(report) = self.resident_hit_report(id) {
            return Ok(report);
        }
        if self.reserved_units.contains_key(id) {
            return Err(WeightStreamingError::UnitInFlight(id.to_string()));
        }

        let plan = resolve_weight_unit(source.model(), id)?;
        self.stats.misses = self.stats.misses.saturating_add(1);
        if plan.total_bytes > self.config.resident_capacity_bytes {
            self.stats.load_failures = self.stats.load_failures.saturating_add(1);
            return Err(WeightStreamingError::UnitTooLarge {
                unit: id.to_string(),
                required_bytes: plan.total_bytes,
                capacity_bytes: self.config.resident_capacity_bytes,
            });
        }
        let staging_bytes_used = plan
            .read_plan
            .ranges
            .iter()
            .map(|range| range.bytes)
            .max()
            .unwrap_or(0);
        if staging_bytes_used > self.config.staging_bytes {
            self.stats.load_failures = self.stats.load_failures.saturating_add(1);
            return Err(WeightStreamingError::StagingTooSmall {
                unit: id.to_string(),
                required_bytes: staging_bytes_used,
                staging_bytes: self.config.staging_bytes,
            });
        }

        let new_staging_charge = if self.staging.is_none() {
            self.config.staging_bytes
        } else {
            0
        };
        let required_budget = plan
            .total_bytes
            .checked_add(new_staging_charge)
            .ok_or_else(|| {
                WeightStreamingError::InvalidDescriptor(
                    "required budget arithmetic overflow".to_string(),
                )
            })?;
        let evictable_bytes = self
            .entries
            .values()
            .filter(|entry| !entry.unit.pinned)
            .try_fold(0u64, |total, entry| {
                total.checked_add(entry.unit.plan.total_bytes)
            })
            .ok_or_else(|| {
                WeightStreamingError::InvalidDescriptor(
                    "evictable byte arithmetic overflow".to_string(),
                )
            })?;
        let occupied_bytes = self
            .stats
            .current_bytes
            .saturating_add(self.stats.reserved_bytes);
        let needed_capacity = occupied_bytes
            .saturating_add(plan.total_bytes)
            .saturating_sub(self.config.resident_capacity_bytes);
        let available_including_reclaimable =
            budget.available_bytes().saturating_add(evictable_bytes);
        if evictable_bytes < needed_capacity {
            self.stats.load_failures = self.stats.load_failures.saturating_add(1);
            return Err(WeightStreamingError::CapacityExhausted {
                unit: id.to_string(),
                unit_bytes: plan.total_bytes,
                resident_bytes: occupied_bytes,
                capacity_bytes: self.config.resident_capacity_bytes,
            });
        }
        if available_including_reclaimable < required_budget {
            self.stats.load_failures = self.stats.load_failures.saturating_add(1);
            return Err(WeightStreamingError::InsufficientMemory {
                unit: id.to_string(),
                required_bytes: required_budget,
                available_bytes: available_including_reclaimable,
            });
        }

        let mut evicted_units = Vec::new();
        let mut evicted_bytes = 0u64;
        while self
            .stats
            .current_bytes
            .saturating_add(self.stats.reserved_bytes)
            .saturating_add(plan.total_bytes)
            > self.config.resident_capacity_bytes
            || !budget.can_allocate(required_budget)
        {
            let Some(evict_id) = self.least_recent_unpinned() else {
                self.stats.load_failures = self.stats.load_failures.saturating_add(1);
                return Err(WeightStreamingError::InsufficientMemory {
                    unit: id.to_string(),
                    required_bytes: required_budget,
                    available_bytes: budget
                        .available_bytes()
                        .saturating_add(self.unpinned_bytes()),
                });
            };
            let bytes = self.evict_entry(&evict_id, budget)?;
            evicted_units.push(evict_id);
            evicted_bytes = evicted_bytes.saturating_add(bytes);
        }

        let staging_preexisting = self.staging.is_some();
        if let Err(error) = self.ensure_staging(budget) {
            self.stats.load_failures = self.stats.load_failures.saturating_add(1);
            return Err(error);
        }

        let loaded = {
            let staging = match self.staging.as_mut() {
                Some(staging) => staging,
                None => {
                    self.stats.load_failures = self.stats.load_failures.saturating_add(1);
                    return Err(WeightStreamingError::Accounting(
                        "staging buffer missing before load".to_string(),
                    ));
                }
            };
            load_plan_into_memory(id, &plan, source, budget, &self.charge_prefix, staging)
        };
        let (unit, charge_names, io) = match loaded {
            Ok(loaded) => loaded,
            Err(error) => {
                self.stats.load_failures = self.stats.load_failures.saturating_add(1);
                return Err(error);
            }
        };
        let bytes = plan.total_bytes;
        self.stats.loads = self.stats.loads.saturating_add(1);
        self.stats.bytes_loaded = self.stats.bytes_loaded.saturating_add(bytes);
        self.stats.read_ranges = self.stats.read_ranges.saturating_add(io.read_ranges);
        self.stats.coalesced_ranges = self
            .stats
            .coalesced_ranges
            .saturating_add(io.coalesced_ranges);
        self.stats.physical_bytes_read = self
            .stats
            .physical_bytes_read
            .saturating_add(plan.physical_bytes);
        self.stats.gap_bytes_read = self.stats.gap_bytes_read.saturating_add(plan.gap_bytes);
        self.stats.bytes_copied = self.stats.bytes_copied.saturating_add(io.bytes_copied);
        self.stats.read_ns = self.stats.read_ns.saturating_add(io.read_ns);
        if staging_preexisting {
            self.stats.staging_reuses = self.stats.staging_reuses.saturating_add(1);
        }
        self.stats.current_entries = self.stats.current_entries.saturating_add(1);
        self.stats.current_bytes = self.stats.current_bytes.saturating_add(bytes);
        self.stats.peak_entries = self.stats.peak_entries.max(self.stats.current_entries);
        self.stats.peak_bytes = self.stats.peak_bytes.max(self.stats.current_bytes);
        let resident_entries_after = self.stats.current_entries;
        let resident_bytes_after = self.stats.current_bytes;
        self.lru.push_front(id.clone());
        self.entries.insert(
            id.clone(),
            CachedResidentUnit {
                unit,
                charge_names,
                pin_count: 0,
            },
        );
        Ok(WeightLoadReport {
            schema_version: WEIGHT_STREAMING_SCHEMA_VERSION,
            unit: id.clone(),
            hit: false,
            state_before: WeightResidencyState::StorageBacked,
            state_after: WeightResidencyState::HostResident,
            unit_bytes: bytes,
            segments: plan.segments.len(),
            read_ranges: plan.read_plan.ranges.len(),
            coalesced_ranges: plan.read_plan.coalesced_ranges,
            physical_bytes_read: plan.physical_bytes,
            gap_bytes_read: plan.gap_bytes,
            evicted_units,
            evicted_bytes,
            staging_bytes_used,
            staging_reused: staging_preexisting,
            resident_entries_after,
            resident_bytes_after,
            load_ns: elapsed_ns(started),
        })
    }

    /// Reserve cache capacity, destination buffers and budget charges for an
    /// asynchronous load. No storage I/O happens here. The caller must later
    /// call `publish_async_reserved` or `abort_async_reserved` with the exact
    /// same reservation.
    pub(crate) fn reserve_async_unit(
        &mut self,
        id: &WeightUnitId,
        plan: &WeightUnitPlan,
        budget: &mut MemoryBudget,
        admission_limit: Option<u64>,
    ) -> Result<AsyncReservationOutcome, WeightStreamingError> {
        if let Some(report) = self.resident_hit_report(id) {
            return Ok(AsyncReservationOutcome::Resident(report));
        }
        if self.reserved_units.contains_key(id) {
            return Err(WeightStreamingError::UnitInFlight(id.to_string()));
        }
        if plan.total_bytes == 0 || plan.total_bytes > self.config.resident_capacity_bytes {
            self.stats.load_failures = self.stats.load_failures.saturating_add(1);
            return Err(WeightStreamingError::UnitTooLarge {
                unit: id.to_string(),
                required_bytes: plan.total_bytes,
                capacity_bytes: self.config.resident_capacity_bytes,
            });
        }
        let staging_bytes_used = plan
            .read_plan
            .ranges
            .iter()
            .map(|range| range.bytes)
            .max()
            .unwrap_or(0);
        if staging_bytes_used > self.config.staging_bytes {
            self.stats.load_failures = self.stats.load_failures.saturating_add(1);
            return Err(WeightStreamingError::StagingTooSmall {
                unit: id.to_string(),
                required_bytes: staging_bytes_used,
                staging_bytes: self.config.staging_bytes,
            });
        }

        let occupied = self
            .stats
            .current_bytes
            .saturating_add(self.stats.reserved_bytes);
        let mut evicted_units = Vec::new();
        let mut evicted_bytes = 0u64;
        match admission_limit {
            Some(limit) => {
                let limit = limit.min(self.config.resident_capacity_bytes);
                if occupied.saturating_add(plan.total_bytes) > limit {
                    self.stats.load_failures = self.stats.load_failures.saturating_add(1);
                    return Err(WeightStreamingError::CapacityExhausted {
                        unit: id.to_string(),
                        unit_bytes: plan.total_bytes,
                        resident_bytes: occupied,
                        capacity_bytes: limit,
                    });
                }
                if budget.available_bytes() < plan.total_bytes {
                    self.stats.load_failures = self.stats.load_failures.saturating_add(1);
                    return Err(WeightStreamingError::InsufficientMemory {
                        unit: id.to_string(),
                        required_bytes: plan.total_bytes,
                        available_bytes: budget.available_bytes(),
                    });
                }
            }
            None => {
                let evictable_bytes = self
                    .entries
                    .values()
                    .filter(|entry| !entry.unit.pinned)
                    .try_fold(0u64, |total, entry| {
                        total.checked_add(entry.unit.plan.total_bytes)
                    })
                    .ok_or_else(|| {
                        WeightStreamingError::InvalidDescriptor(
                            "evictable byte arithmetic overflow".to_string(),
                        )
                    })?;
                let needed_capacity = occupied
                    .saturating_add(plan.total_bytes)
                    .saturating_sub(self.config.resident_capacity_bytes);
                let available_including_reclaimable =
                    budget.available_bytes().saturating_add(evictable_bytes);
                if evictable_bytes < needed_capacity {
                    self.stats.load_failures = self.stats.load_failures.saturating_add(1);
                    return Err(WeightStreamingError::CapacityExhausted {
                        unit: id.to_string(),
                        unit_bytes: plan.total_bytes,
                        resident_bytes: occupied,
                        capacity_bytes: self.config.resident_capacity_bytes,
                    });
                }
                if available_including_reclaimable < plan.total_bytes {
                    self.stats.load_failures = self.stats.load_failures.saturating_add(1);
                    return Err(WeightStreamingError::InsufficientMemory {
                        unit: id.to_string(),
                        required_bytes: plan.total_bytes,
                        available_bytes: available_including_reclaimable,
                    });
                }
                while occupied
                    .saturating_add(plan.total_bytes)
                    .saturating_sub(evicted_bytes)
                    > self.config.resident_capacity_bytes
                    || !budget.can_allocate(plan.total_bytes)
                {
                    let Some(evict_id) = self.least_recent_unpinned() else {
                        self.stats.load_failures = self.stats.load_failures.saturating_add(1);
                        return Err(WeightStreamingError::InsufficientMemory {
                            unit: id.to_string(),
                            required_bytes: plan.total_bytes,
                            available_bytes: budget
                                .available_bytes()
                                .saturating_add(self.unpinned_bytes()),
                        });
                    };
                    let bytes = self.evict_entry(&evict_id, budget)?;
                    evicted_units.push(evict_id);
                    evicted_bytes = evicted_bytes.saturating_add(bytes);
                }
            }
        }

        self.stats.misses = self.stats.misses.saturating_add(1);
        let mut charge_names = Vec::with_capacity(plan.segments.len());
        for (segment_index, segment) in plan.segments.iter().enumerate() {
            let name = format!("{}:unit:{}:{}", self.charge_prefix, id, segment_index);
            if let Err(error) = budget.allocate(name.clone(), segment.bytes) {
                release_charge_names_or_panic(budget, &charge_names);
                self.stats.load_failures = self.stats.load_failures.saturating_add(1);
                return Err(WeightStreamingError::Budget(error.to_string()));
            }
            charge_names.push(name);
        }
        let data = match allocate_unit_buffers(plan) {
            Ok(data) => data,
            Err(error) => {
                release_charge_names_or_panic(budget, &charge_names);
                self.stats.load_failures = self.stats.load_failures.saturating_add(1);
                return Err(error);
            }
        };
        let bytes = plan.total_bytes;
        self.reserved_units.insert(
            id.clone(),
            ReservedUnitCharge {
                bytes,
                charge_names,
            },
        );
        self.stats.reserved_bytes = self.stats.reserved_bytes.saturating_add(bytes);
        Ok(AsyncReservationOutcome::Reserved(ReservedWeightUnit {
            id: id.clone(),
            plan: plan.clone(),
            data,
            evicted_units,
            evicted_bytes,
        }))
    }

    pub(crate) fn publish_async_reserved(
        &mut self,
        reserved: ReservedWeightUnit,
        io: LoadIoStats,
        load_ns: u64,
        budget: &mut MemoryBudget,
        pin_on_publish: u32,
        staging_reused: bool,
    ) -> Result<WeightLoadReport, WeightStreamingError> {
        let ReservedWeightUnit {
            id,
            plan,
            data,
            evicted_units,
            evicted_bytes,
        } = reserved;
        let bytes = plan.total_bytes;
        let record = self.reserved_units.get(&id).ok_or_else(|| {
            WeightStreamingError::Accounting(format!(
                "reserved weight unit '{id}' missing before publish"
            ))
        })?;
        let charge_bytes = record
            .charge_names
            .iter()
            .try_fold(0u64, |total, name| {
                let charge = budget.get(name).ok_or_else(|| {
                    WeightStreamingError::Accounting(format!(
                        "reserved weight unit '{id}' charge '{name}' missing before publish"
                    ))
                })?;
                total.checked_add(charge).ok_or_else(|| {
                    WeightStreamingError::Accounting(format!(
                        "reserved weight unit '{id}' charge total overflow"
                    ))
                })
            })?;
        if record.bytes != bytes || charge_bytes != bytes {
            return Err(WeightStreamingError::Accounting(format!(
                "reserved weight unit '{id}' accounting mismatch: reserved {}, charges {charge_bytes}, plan {bytes}",
                record.bytes
            )));
        }
        if data.len() != plan.segments.len()
            || data
                .iter()
                .zip(plan.segments.iter())
                .any(|(buffer, segment)| buffer.len() as u64 != segment.bytes)
        {
            let record = self
                .reserved_units
                .remove(&id)
                .expect("reserved record validated above");
            self.stats.reserved_bytes = self.stats.reserved_bytes.saturating_sub(record.bytes);
            drop(data);
            release_charge_names_or_panic(budget, &record.charge_names);
            return Err(WeightStreamingError::Accounting(format!(
                "reserved weight unit '{id}' buffer sizes do not match plan"
            )));
        }
        let record = self
            .reserved_units
            .remove(&id)
            .expect("reserved record validated above");
        let mut segments = Vec::with_capacity(plan.segments.len());
        for (segment, buffer) in plan.segments.iter().zip(data) {
            segments.push(ResidentWeightSegment {
                descriptor_index: segment.descriptor_index,
                tensor_name: segment.tensor_name.clone(),
                tensor_offset: segment.tensor_offset,
                file_offset: segment.file_offset,
                bytes: segment.bytes,
                data: buffer,
            });
        }
        let mut unit = ResidentWeightUnit {
            plan: plan.clone(),
            segments,
            pinned: false,
            access_count: 1,
        };
        if pin_on_publish > 0 {
            unit.pinned = true;
        }
        self.stats.reserved_bytes = self.stats.reserved_bytes.saturating_sub(bytes);
        self.stats.loads = self.stats.loads.saturating_add(1);
        self.stats.bytes_loaded = self.stats.bytes_loaded.saturating_add(bytes);
        self.stats.read_ranges = self.stats.read_ranges.saturating_add(io.read_ranges);
        self.stats.coalesced_ranges = self
            .stats
            .coalesced_ranges
            .saturating_add(io.coalesced_ranges);
        self.stats.physical_bytes_read = self
            .stats
            .physical_bytes_read
            .saturating_add(plan.physical_bytes);
        self.stats.gap_bytes_read = self.stats.gap_bytes_read.saturating_add(plan.gap_bytes);
        self.stats.bytes_copied = self.stats.bytes_copied.saturating_add(io.bytes_copied);
        self.stats.read_ns = self.stats.read_ns.saturating_add(io.read_ns);
        if staging_reused {
            self.stats.staging_reuses = self.stats.staging_reuses.saturating_add(1);
        }
        self.stats.current_entries = self.stats.current_entries.saturating_add(1);
        self.stats.current_bytes = self.stats.current_bytes.saturating_add(bytes);
        self.stats.peak_entries = self.stats.peak_entries.max(self.stats.current_entries);
        self.stats.peak_bytes = self.stats.peak_bytes.max(self.stats.current_bytes);
        if pin_on_publish > 0 {
            self.stats.pinned_entries = self.stats.pinned_entries.saturating_add(1);
        }
        let resident_entries_after = self.stats.current_entries;
        let resident_bytes_after = self.stats.current_bytes;
        self.lru.push_front(id.clone());
        self.entries.insert(
            id.clone(),
            CachedResidentUnit {
                unit,
                charge_names: record.charge_names,
                pin_count: pin_on_publish,
            },
        );
        let staging_bytes_used = plan
            .read_plan
            .ranges
            .iter()
            .map(|range| range.bytes)
            .max()
            .unwrap_or(0);
        Ok(WeightLoadReport {
            schema_version: WEIGHT_STREAMING_SCHEMA_VERSION,
            unit: id,
            hit: false,
            state_before: WeightResidencyState::StorageBacked,
            state_after: WeightResidencyState::HostResident,
            unit_bytes: bytes,
            segments: plan.segments.len(),
            read_ranges: plan.read_plan.ranges.len(),
            coalesced_ranges: plan.read_plan.coalesced_ranges,
            physical_bytes_read: plan.physical_bytes,
            gap_bytes_read: plan.gap_bytes,
            evicted_units,
            evicted_bytes,
            staging_bytes_used,
            staging_reused,
            resident_entries_after,
            resident_bytes_after,
            load_ns,
        })
    }

    pub(crate) fn abort_async_reserved(
        &mut self,
        reserved: ReservedWeightUnit,
        budget: &mut MemoryBudget,
    ) -> Result<u64, WeightStreamingError> {
        let id = reserved.id.clone();
        let bytes = reserved.plan.total_bytes;
        let record = self.reserved_units.get(&id).ok_or_else(|| {
            WeightStreamingError::Accounting(format!(
                "reserved weight unit '{id}' missing before abort"
            ))
        })?;
        let charge_bytes = record
            .charge_names
            .iter()
            .try_fold(0u64, |total, name| {
                let charge = budget.get(name).ok_or_else(|| {
                    WeightStreamingError::Accounting(format!(
                        "reserved weight unit '{id}' charge '{name}' missing before abort"
                    ))
                })?;
                total.checked_add(charge).ok_or_else(|| {
                    WeightStreamingError::Accounting(format!(
                        "reserved weight unit '{id}' charge total overflow"
                    ))
                })
            })?;
        if record.bytes != bytes || charge_bytes != bytes {
            return Err(WeightStreamingError::Accounting(format!(
                "reserved weight unit '{id}' accounting mismatch before abort"
            )));
        }
        let record = self
            .reserved_units
            .remove(&id)
            .expect("reserved record validated above");
        drop(reserved.data);
        drop(reserved.plan);
        release_charge_names_or_panic(budget, &record.charge_names);
        self.stats.reserved_bytes = self
            .stats
            .reserved_bytes
            .checked_sub(bytes)
            .ok_or_else(|| {
                WeightStreamingError::Accounting(
                    "reserved async byte accounting underflow".to_string(),
                )
            })?;
        Ok(bytes)
    }

    fn ensure_staging(&mut self, budget: &mut MemoryBudget) -> Result<(), WeightStreamingError> {
        if self.staging.is_some() {
            return Ok(());
        }
        let bytes = self.config.staging_bytes;
        let charge_name = format!("{}:staging", self.charge_prefix);
        budget
            .allocate(charge_name.clone(), bytes)
            .map_err(|error| WeightStreamingError::Budget(error.to_string()))?;
        let capacity = match usize::try_from(bytes) {
            Ok(capacity) => capacity,
            Err(_) => {
                release_charge_or_panic(budget, &charge_name);
                return Err(WeightStreamingError::Allocation(format!(
                    "staging capacity {bytes} does not fit this platform"
                )));
            }
        };
        let mut buffer = Vec::new();
        if let Err(error) = buffer.try_reserve_exact(capacity) {
            release_charge_or_panic(budget, &charge_name);
            return Err(WeightStreamingError::Allocation(format!(
                "failed to reserve {capacity}-byte staging buffer: {error}"
            )));
        }
        self.staging = Some(buffer);
        self.stats.staging_allocations = self.stats.staging_allocations.saturating_add(1);
        self.stats.staging_charge_bytes = bytes;
        Ok(())
    }

    fn least_recent_unpinned(&self) -> Option<WeightUnitId> {
        self.lru.iter().rev().find_map(|id| {
            self.entries
                .get(id)
                .filter(|entry| !entry.unit.pinned)
                .map(|_| id.clone())
        })
    }

    fn unpinned_bytes(&self) -> u64 {
        self.entries
            .values()
            .filter(|entry| !entry.unit.pinned)
            .fold(0u64, |total, entry| {
                total.saturating_add(entry.unit.plan.total_bytes)
            })
    }

    fn touch_lru(&mut self, id: &WeightUnitId) {
        self.lru.retain(|candidate| candidate != id);
        self.lru.push_front(id.clone());
    }

    /// Increment the logical protection count. The first pin protects the unit
    /// from eviction; additional pins accumulate so independent request owners
    /// can hold the same unit without releasing each other's protection.
    pub fn pin(&mut self, id: &WeightUnitId) -> Result<(), WeightStreamingError> {
        let entry = self
            .entries
            .get_mut(id)
            .ok_or_else(|| WeightStreamingError::UnitNotResident(id.to_string()))?;
        if entry.pin_count == 0 {
            entry.unit.pinned = true;
            self.stats.pinned_entries = self.stats.pinned_entries.saturating_add(1);
        }
        entry.pin_count = entry.pin_count.saturating_add(1);
        Ok(())
    }

    /// Decrement the logical protection count. Unpin is idempotent at zero.
    pub fn unpin(&mut self, id: &WeightUnitId) -> Result<(), WeightStreamingError> {
        let entry = self
            .entries
            .get_mut(id)
            .ok_or_else(|| WeightStreamingError::UnitNotResident(id.to_string()))?;
        if entry.pin_count > 0 {
            entry.pin_count -= 1;
            if entry.pin_count == 0 {
                entry.unit.pinned = false;
                self.stats.pinned_entries = self.stats.pinned_entries.saturating_sub(1);
            }
        }
        Ok(())
    }

    /// Explicitly evict one resident unit if it is not logically pinned.
    pub fn evict(
        &mut self,
        id: &WeightUnitId,
        budget: &mut MemoryBudget,
    ) -> Result<bool, WeightStreamingError> {
        let Some(entry) = self.entries.get(id) else {
            return Ok(false);
        };
        if entry.unit.pinned {
            return Err(WeightStreamingError::ProtectedUnit(id.to_string()));
        }
        self.evict_entry(id, budget)?;
        Ok(true)
    }

    /// Evict every resident unit, including pinned units, while retaining the
    /// allocated staging buffer for later loads.
    pub fn clear(&mut self, budget: &mut MemoryBudget) -> Result<usize, WeightStreamingError> {
        let ids: Vec<WeightUnitId> = self.entries.keys().cloned().collect();
        for id in &ids {
            self.evict_entry(id, budget)?;
        }
        Ok(ids.len())
    }

    /// Release all resident units and the reusable staging buffer. Idempotent.
    pub fn close(&mut self, budget: &mut MemoryBudget) -> Result<(), WeightStreamingError> {
        if !self.reserved_units.is_empty() || self.stats.reserved_bytes != 0 {
            return Err(WeightStreamingError::ActiveAsyncReservations(format!(
                "{} reserved unit(s), {} bytes",
                self.reserved_units.len(),
                self.stats.reserved_bytes
            )));
        }
        self.clear(budget)?;
        if self.staging.is_some() {
            let charge_name = format!("{}:staging", self.charge_prefix);
            let expected = self.config.staging_bytes;
            match budget.get(&charge_name) {
                Some(bytes) if bytes == expected => {
                    let buffer = self.staging.take().expect("staging buffer validated above");
                    drop(buffer);
                    budget.release(&charge_name).map_err(|error| {
                        WeightStreamingError::Accounting(format!(
                            "failed to release staging charge '{charge_name}': {error}"
                        ))
                    })?;
                    self.stats.staging_charge_bytes = 0;
                }
                Some(bytes) => {
                    return Err(WeightStreamingError::Accounting(format!(
                        "staging charge '{charge_name}' is {bytes} bytes, expected {expected}"
                    )));
                }
                None => {
                    return Err(WeightStreamingError::Accounting(format!(
                        "staging charge '{charge_name}' missing at close"
                    )));
                }
            }
        }
        Ok(())
    }

    fn evict_entry(
        &mut self,
        id: &WeightUnitId,
        budget: &mut MemoryBudget,
    ) -> Result<u64, WeightStreamingError> {
        let entry = self
            .entries
            .get(id)
            .ok_or_else(|| WeightStreamingError::UnitNotResident(id.to_string()))?;
        let bytes = entry.unit.plan.total_bytes;
        let charge_bytes = entry.charge_names.iter().try_fold(0u64, |total, name| {
            let charge = budget.get(name).ok_or_else(|| {
                WeightStreamingError::Accounting(format!(
                    "weight unit '{id}' charge '{name}' missing before eviction"
                ))
            })?;
            total.checked_add(charge).ok_or_else(|| {
                WeightStreamingError::Accounting(format!(
                    "weight unit '{id}' charge total overflow"
                ))
            })
        })?;
        if charge_bytes != bytes {
            return Err(WeightStreamingError::Accounting(format!(
                "weight unit '{id}' charges total {charge_bytes}, expected {bytes}"
            )));
        }
        let entry = self
            .entries
            .remove(id)
            .expect("weight unit validated above");
        self.lru.retain(|candidate| candidate != id);
        let new_current_bytes = self.stats.current_bytes.checked_sub(bytes).ok_or_else(|| {
            WeightStreamingError::Accounting(
                "resident weight byte accounting underflow".to_string(),
            )
        })?;
        self.stats.current_bytes = new_current_bytes;
        self.stats.current_entries = self.stats.current_entries.saturating_sub(1);
        if entry.unit.pinned {
            self.stats.pinned_entries = self.stats.pinned_entries.saturating_sub(1);
        }
        self.stats.evictions = self.stats.evictions.saturating_add(1);
        self.stats.evicted_bytes = self.stats.evicted_bytes.saturating_add(bytes);
        let CachedResidentUnit {
            unit,
            charge_names,
            ..
        } = entry;
        drop(unit);
        for charge_name in &charge_names {
            release_charge_or_panic(budget, charge_name);
        }
        Ok(bytes)
    }

    pub fn snapshot(&self) -> WeightStreamingSnapshot {
        let mut entries: Vec<WeightResidencyEntry> = self
            .entries
            .iter()
            .map(|(id, entry)| WeightResidencyEntry {
                unit: id.clone(),
                state: WeightResidencyState::HostResident,
                bytes: entry.unit.plan.total_bytes,
                segments: entry.unit.plan.segments.len(),
                pinned: entry.unit.pinned,
                access_count: entry.unit.access_count,
            })
            .collect();
        entries.sort_by(|left, right| left.unit.cmp(&right.unit));
        WeightStreamingSnapshot {
            schema_version: WEIGHT_STREAMING_SCHEMA_VERSION,
            config: self.config,
            stats: self.stats.clone(),
            entries,
        }
    }
}

pub(crate) fn allocate_unit_buffers(
    plan: &WeightUnitPlan,
) -> Result<Vec<Vec<u8>>, WeightStreamingError> {
    let mut loaded_data: Vec<Vec<u8>> = Vec::with_capacity(plan.segments.len());
    for segment in &plan.segments {
        let length = usize::try_from(segment.bytes).map_err(|_| {
            WeightStreamingError::Allocation(format!(
                "weight segment '{}' length {} does not fit this platform",
                segment.tensor_name, segment.bytes
            ))
        })?;
        let mut data = Vec::new();
        data.try_reserve_exact(length).map_err(|error| {
            WeightStreamingError::Allocation(format!(
                "failed to reserve {length}-byte resident segment '{}': {error}",
                segment.tensor_name
            ))
        })?;
        data.resize(length, 0);
        loaded_data.push(data);
    }
    Ok(loaded_data)
}

/// Read a resolved unit plan through a caller-owned staging buffer into
/// preallocated destination buffers. This function never holds cache or budget
/// locks; cancellation is checked before every range/member read.
pub(crate) fn read_plan_into_buffers(
    plan: &WeightUnitPlan,
    source: &GgufDataSource,
    staging: &mut Vec<u8>,
    loaded_data: &mut [Vec<u8>],
    cancel: Option<&AtomicBool>,
) -> Result<LoadIoStats, WeightStreamingError> {
    if loaded_data.len() != plan.segments.len() {
        return Err(WeightStreamingError::Accounting(format!(
            "unit {} has {} destination buffers for {} plan segments",
            plan.id,
            loaded_data.len(),
            plan.segments.len()
        )));
    }
    for (segment, destination) in plan.segments.iter().zip(loaded_data.iter()) {
        if destination.len() as u64 != segment.bytes {
            return Err(WeightStreamingError::Accounting(format!(
                "resident segment '{}' length {} does not match plan {}",
                segment.tensor_name,
                destination.len(),
                segment.bytes
            )));
        }
    }
    let check_cancel = |stage: &str| -> Result<(), WeightStreamingError> {
        if cancel.is_some_and(|token| token.load(Ordering::SeqCst)) {
            Err(WeightStreamingError::Cancelled(format!(
                "weight unit {} cancelled during {stage}",
                plan.id
            )))
        } else {
            Ok(())
        }
    };

    check_cancel("read start")?;
    let read_started = Instant::now();
    let mut read_ranges = 0u64;
    let mut coalesced_ranges = 0u64;
    let mut bytes_copied = 0u64;
    for range in &plan.read_plan.ranges {
        check_cancel("read range")?;
        if range.full_tensor_group && range.members.len() > 1 {
            let mut descriptors: Vec<&TensorDescriptor> =
                Vec::with_capacity(range.members.len());
            for member in &range.members {
                let segment = &plan.segments[member.segment_index];
                let descriptor = source
                    .model()
                    .tensors
                    .get(segment.descriptor_index)
                    .ok_or_else(|| {
                        WeightStreamingError::InvalidDescriptor(format!(
                            "descriptor index {} out of bounds",
                            segment.descriptor_index
                        ))
                    })?;
                descriptors.push(descriptor);
            }
            source.read_coalesced_tensor_range_into_positional(
                &descriptors,
                range.file_offset,
                range.bytes,
                staging,
            )?;
            for member in &range.members {
                check_cancel("coalesced copy")?;
                let segment = &plan.segments[member.segment_index];
                let length = usize::try_from(segment.bytes).map_err(|_| {
                    WeightStreamingError::Allocation(format!(
                        "weight segment '{}' length does not fit this platform",
                        segment.tensor_name
                    ))
                })?;
                let start = usize::try_from(member.offset_in_range).map_err(|_| {
                    WeightStreamingError::Accounting(
                        "coalesced read offset does not fit this platform".to_string(),
                    )
                })?;
                let end = start.checked_add(length).ok_or_else(|| {
                    WeightStreamingError::Accounting("coalesced read slice overflow".to_string())
                })?;
                let source_slice = staging.get(start..end).ok_or_else(|| {
                    WeightStreamingError::Accounting(format!(
                        "coalesced staging read length {} is smaller than slice {}..{}",
                        staging.len(),
                        start,
                        end
                    ))
                })?;
                let destination = &mut loaded_data[member.segment_index];
                if destination.len() != length {
                    return Err(WeightStreamingError::Accounting(format!(
                        "resident segment '{}' length {} does not match plan {}",
                        segment.tensor_name,
                        destination.len(),
                        length
                    )));
                }
                destination.copy_from_slice(source_slice);
                bytes_copied = bytes_copied.saturating_add(segment.bytes);
            }
            coalesced_ranges = coalesced_ranges.saturating_add(1);
        } else {
            for member in &range.members {
                check_cancel("member read")?;
                let segment = &plan.segments[member.segment_index];
                let descriptor = source
                    .model()
                    .tensors
                    .get(segment.descriptor_index)
                    .ok_or_else(|| {
                        WeightStreamingError::InvalidDescriptor(format!(
                            "descriptor index {} out of bounds",
                            segment.descriptor_index
                        ))
                    })?;
                source.read_tensor_range_into_positional(
                    descriptor,
                    segment.tensor_offset,
                    segment.bytes,
                    staging,
                )?;
                check_cancel("member copy")?;
                let length = usize::try_from(segment.bytes).map_err(|_| {
                    WeightStreamingError::Allocation(format!(
                        "weight segment '{}' length does not fit this platform",
                        segment.tensor_name
                    ))
                })?;
                if staging.len() < length {
                    return Err(WeightStreamingError::Accounting(format!(
                        "staging read length {} is smaller than segment '{}' length {}",
                        staging.len(),
                        segment.tensor_name,
                        length
                    )));
                }
                let destination = &mut loaded_data[member.segment_index];
                if destination.len() != length {
                    return Err(WeightStreamingError::Accounting(format!(
                        "resident segment '{}' length {} does not match plan {}",
                        segment.tensor_name,
                        destination.len(),
                        length
                    )));
                }
                destination.copy_from_slice(&staging[..length]);
                bytes_copied = bytes_copied.saturating_add(segment.bytes);
            }
        }
        read_ranges = read_ranges.saturating_add(1);
    }
    Ok(LoadIoStats {
        read_ranges,
        coalesced_ranges,
        bytes_copied,
        read_ns: elapsed_ns(read_started),
    })
}

fn load_plan_into_memory(
    id: &WeightUnitId,
    plan: &WeightUnitPlan,
    source: &GgufDataSource,
    budget: &mut MemoryBudget,
    charge_prefix: &str,
    staging: &mut Vec<u8>,
) -> Result<(ResidentWeightUnit, Vec<String>, LoadIoStats), WeightStreamingError> {
    let mut charge_names = Vec::with_capacity(plan.segments.len());
    for (segment_index, segment) in plan.segments.iter().enumerate() {
        let name = format!("{charge_prefix}:unit:{id}:{segment_index}");
        if let Err(error) = budget.allocate(name.clone(), segment.bytes) {
            release_charge_names_or_panic(budget, &charge_names);
            return Err(WeightStreamingError::Budget(error.to_string()));
        }
        charge_names.push(name);
    }

    let mut loaded_data = match allocate_unit_buffers(plan) {
        Ok(data) => data,
        Err(error) => {
            release_charge_names_or_panic(budget, &charge_names);
            return Err(error);
        }
    };
    let io = match read_plan_into_buffers(plan, source, staging, &mut loaded_data, None) {
        Ok(io) => io,
        Err(error) => {
            drop(loaded_data);
            release_charge_names_or_panic(budget, &charge_names);
            return Err(error);
        }
    };

    let mut segments = Vec::with_capacity(plan.segments.len());
    for (segment, data) in plan.segments.iter().zip(loaded_data) {
        segments.push(ResidentWeightSegment {
            descriptor_index: segment.descriptor_index,
            tensor_name: segment.tensor_name.clone(),
            tensor_offset: segment.tensor_offset,
            file_offset: segment.file_offset,
            bytes: segment.bytes,
            data,
        });
    }
    let unit = ResidentWeightUnit {
        plan: plan.clone(),
        segments,
        pinned: false,
        access_count: 1,
    };
    Ok((unit, charge_names, io))
}

fn release_charge_or_panic(budget: &mut MemoryBudget, name: &str) {
    if budget.get(name).is_none() {
        panic!("weight streaming charge '{name}' missing during cleanup");
    }
    budget.release(name).unwrap_or_else(|error| {
        panic!("failed to release weight streaming charge '{name}': {error}")
    });
}

fn release_charge_names_or_panic(budget: &mut MemoryBudget, names: &[String]) {
    for name in names {
        if budget.get(name).is_none() {
            panic!("weight streaming charge '{name}' disappeared during cleanup");
        }
    }
    for name in names {
        budget.release(name).unwrap_or_else(|error| {
            panic!("failed to release weight streaming charge '{name}': {error}")
        });
    }
}

fn elapsed_ns(started: Instant) -> u64 {
    started.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

#[cfg(test)]
mod tests {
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
        write_u32(buffer, 8); // string
        write_string(buffer, value);
    }

    fn write_kv_u32(buffer: &mut Vec<u8>, key: &str, value: u32) {
        write_string(buffer, key);
        write_u32(buffer, 4); // uint32
        write_u32(buffer, value);
    }

    struct TestModel {
        file: NamedTempFile,
    }

    fn make_test_model(with_experts: bool) -> TestModel {
        let mut tensors: Vec<(&str, Vec<u64>, u64)> = vec![
            ("token_embd.weight", vec![4], 0),
            ("blk.0.attn_q.weight", vec![4], 16),
            ("blk.1.attn_q.weight", vec![4], 96),
        ];
        if with_experts {
            tensors.push(("blk.0.ffn_gate_exps.weight", vec![2, 2, 2], 32));
            tensors.push(("blk.0.ffn_down_exps.weight", vec![2, 2, 2], 64));
        }
        tensors.sort_by_key(|(_, _, offset)| *offset);
        let payload: Vec<u8> = (0..112u32)
            .map(|index| ((index * 3 + 1) & 0xff) as u8)
            .collect();
        let mut buffer = Vec::new();
        buffer.extend_from_slice(b"GGUF");
        write_u32(&mut buffer, 3);
        write_u64(&mut buffer, tensors.len() as u64);
        let kv_count = if with_experts { 3 } else { 1 };
        write_u64(&mut buffer, kv_count);
        write_kv_string(&mut buffer, "general.architecture", "llama");
        if with_experts {
            write_kv_u32(&mut buffer, "llama.expert_count", 2);
            write_kv_u32(&mut buffer, "llama.block_count", 2);
        }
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

    fn expected_slice(source: &GgufDataSource, name: &str, offset: u64, length: u64) -> Vec<u8> {
        let descriptor = source
            .model()
            .tensors
            .iter()
            .find(|descriptor| descriptor.name == name)
            .unwrap();
        let start = usize::try_from(descriptor.file_offset + offset).unwrap();
        let end = start + usize::try_from(length).unwrap();
        let file_bytes = std::fs::read(source.model().path.as_path()).unwrap();
        file_bytes.get(start..end).unwrap().to_vec()
    }

    fn make_manager(
        capacity: u64,
        staging: u64,
        budget_bytes: u64,
    ) -> (WeightStreamingManager, MemoryBudget) {
        let manager = WeightStreamingManager::new(WeightStreamingConfig {
            resident_capacity_bytes: capacity,
            staging_bytes: staging,
        })
        .unwrap();
        let budget = MemoryBudget::new(budget_bytes).unwrap();
        (manager, budget)
    }

    #[test]
    fn tier_boundaries_separate_ramforge_from_forgecore_vram() {
        let boundaries = weight_tier_boundaries();
        assert_eq!(boundaries.len(), 3);
        let storage = boundaries
            .iter()
            .find(|boundary| boundary.tier == WeightTier::Storage)
            .unwrap();
        let host = boundaries
            .iter()
            .find(|boundary| boundary.tier == WeightTier::HostRam)
            .unwrap();
        let device = boundaries
            .iter()
            .find(|boundary| boundary.tier == WeightTier::DeviceVram)
            .unwrap();
        assert!(storage.live_streaming_supported);
        assert!(host.live_streaming_supported);
        assert!(!device.live_streaming_supported);
        assert!(device.owner.contains("forgeCORE"));
        assert!(device
            .notes
            .iter()
            .any(|note| note.contains("no controlled SSD-to-VRAM streaming")));
    }

    #[test]
    fn unit_ids_round_trip_through_text_form() {
        for unit in [
            WeightUnitId::Tensor {
                name: "blk.0.attn_q.weight".to_string(),
            },
            WeightUnitId::Layer { layer: 12 },
            WeightUnitId::Expert {
                layer: 3,
                expert: 17,
            },
        ] {
            let text = unit.to_string();
            assert_eq!(text.parse::<WeightUnitId>().unwrap(), unit);
        }
        assert!("unknown:1".parse::<WeightUnitId>().is_err());
        assert!("expert:1".parse::<WeightUnitId>().is_err());
    }

    #[test]
    fn layer_load_coalesces_real_reads_and_hits_do_not_reread() {
        let model = make_test_model(true);
        let source = GgufDataSource::open(model.file.path()).unwrap();
        source.set_profiling(true);
        let (mut manager, mut budget) = make_manager(128, 128, 1024);
        let unit = WeightUnitId::Layer { layer: 0 };

        let first = manager
            .ensure_resident(&unit, &source, &mut budget)
            .unwrap();
        assert!(!first.hit);
        assert_eq!(first.segments, 3);
        assert_eq!(first.unit_bytes, 16 + 32 + 32);
        assert_eq!(first.read_ranges, 1);
        assert_eq!(first.coalesced_ranges, 1);
        assert_eq!(first.physical_bytes_read, 80);
        assert_eq!(first.gap_bytes_read, 0);
        assert_eq!(first.state_before, WeightResidencyState::StorageBacked);
        assert_eq!(first.state_after, WeightResidencyState::HostResident);
        assert_eq!(first.evicted_bytes, 0);
        assert_eq!(budget.used_bytes(), 128 + 80);
        assert_eq!(source.io_profile().logical_tensor_reads, 3);
        assert_eq!(source.io_profile().coalesced_ranges, 1);

        manager
            .with_resident(&unit, |resident| {
                assert_eq!(resident.segments.len(), 3);
                for segment in &resident.segments {
                    let expected = expected_slice(
                        &source,
                        &segment.tensor_name,
                        segment.tensor_offset,
                        segment.bytes,
                    );
                    assert_eq!(segment.data, expected);
                }
            })
            .unwrap();

        let second = manager
            .ensure_resident(&unit, &source, &mut budget)
            .unwrap();
        assert!(second.hit);
        assert_eq!(second.read_ranges, 0);
        assert_eq!(second.physical_bytes_read, 0);
        assert_eq!(second.unit_bytes, 80);
        let stats = manager.stats();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.loads, 1);
        assert_eq!(stats.current_bytes, 80);
        assert_eq!(stats.peak_bytes, 80);
        assert_eq!(stats.staging_allocations, 1);
        assert_eq!(stats.bytes_copied, 80);
        assert_eq!(source.io_profile().logical_tensor_reads, 3);
        manager
            .with_resident(&unit, |resident| assert_eq!(resident.access_count, 2))
            .unwrap();

        let snapshot = manager.snapshot();
        assert_eq!(snapshot.entries.len(), 1);
        assert_eq!(
            snapshot.entries[0].state,
            WeightResidencyState::HostResident
        );
        assert_eq!(snapshot.stats.current_bytes, 80);

        manager.close(&mut budget).unwrap();
        assert_eq!(budget.used_bytes(), 0);
        assert_eq!(manager.stats().current_entries, 0);
        assert_eq!(manager.stats().current_bytes, 0);
        manager.close(&mut budget).unwrap();
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn lru_eviction_skips_pinned_units_and_budget_returns_to_zero() {
        let model = make_test_model(true);
        let source = GgufDataSource::open(model.file.path()).unwrap();
        let (mut manager, mut budget) = make_manager(48, 32, 1024);
        let token = WeightUnitId::Tensor {
            name: "token_embd.weight".to_string(),
        };
        let attn = WeightUnitId::Tensor {
            name: "blk.0.attn_q.weight".to_string(),
        };
        let gate = WeightUnitId::Tensor {
            name: "blk.0.ffn_gate_exps.weight".to_string(),
        };
        let down = WeightUnitId::Tensor {
            name: "blk.0.ffn_down_exps.weight".to_string(),
        };

        manager
            .ensure_resident(&token, &source, &mut budget)
            .unwrap();
        manager
            .ensure_resident(&attn, &source, &mut budget)
            .unwrap();
        manager.pin(&token).unwrap();
        assert_eq!(manager.stats().pinned_entries, 1);

        let report = manager
            .ensure_resident(&gate, &source, &mut budget)
            .unwrap();
        assert!(!report.hit);
        assert_eq!(report.evicted_units, vec![attn.clone()]);
        assert_eq!(report.evicted_bytes, 16);
        assert!(manager.is_resident(&token));
        assert!(!manager.is_resident(&attn));
        assert!(manager.is_resident(&gate));
        assert_eq!(manager.stats().current_bytes, 16 + 32);
        assert_eq!(budget.used_bytes(), 32 + 48);

        assert!(matches!(
            manager.evict(&token, &mut budget),
            Err(WeightStreamingError::ProtectedUnit(_))
        ));
        manager.unpin(&token).unwrap();
        assert_eq!(manager.stats().pinned_entries, 0);

        let report = manager
            .ensure_resident(&down, &source, &mut budget)
            .unwrap();
        assert_eq!(report.unit_bytes, 32);
        assert!(manager.is_resident(&down));
        assert!(!manager.is_resident(&token));
        assert!(!manager.is_resident(&gate));
        assert_eq!(report.evicted_bytes, 48);
        assert_eq!(report.evicted_units.len(), 2);
        assert_eq!(manager.stats().current_bytes, 32);
        assert_eq!(budget.used_bytes(), 32 + 32);

        assert!(manager.evict(&down, &mut budget).unwrap());
        assert!(!manager.evict(&down, &mut budget).unwrap());
        assert_eq!(manager.stats().current_bytes, 0);
        manager.close(&mut budget).unwrap();
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn expert_units_slice_exact_bytes_and_reuse_staging() {
        let model = make_test_model(true);
        let source = GgufDataSource::open(model.file.path()).unwrap();
        let (mut manager, mut budget) = make_manager(64, 16, 1024);
        let expert_zero = WeightUnitId::Expert {
            layer: 0,
            expert: 0,
        };
        let expert_one = WeightUnitId::Expert {
            layer: 0,
            expert: 1,
        };

        let first = manager
            .ensure_resident(&expert_zero, &source, &mut budget)
            .unwrap();
        assert!(!first.hit);
        assert_eq!(first.segments, 2);
        assert_eq!(first.read_ranges, 2);
        assert_eq!(first.coalesced_ranges, 0);
        assert_eq!(first.unit_bytes, 32);
        assert_eq!(first.physical_bytes_read, 32);
        assert!(!first.staging_reused);
        manager
            .with_resident(&expert_zero, |resident| {
                for segment in &resident.segments {
                    let expected = expected_slice(
                        &source,
                        &segment.tensor_name,
                        segment.tensor_offset,
                        segment.bytes,
                    );
                    assert_eq!(segment.data, expected);
                    assert_eq!(segment.tensor_offset, 0);
                }
            })
            .unwrap();

        let second = manager
            .ensure_resident(&expert_one, &source, &mut budget)
            .unwrap();
        assert!(second.staging_reused);
        assert_eq!(second.unit_bytes, 32);
        manager
            .with_resident(&expert_one, |resident| {
                for segment in &resident.segments {
                    let expected = expected_slice(
                        &source,
                        &segment.tensor_name,
                        segment.tensor_offset,
                        segment.bytes,
                    );
                    assert_eq!(segment.data, expected);
                    assert_eq!(segment.tensor_offset, 16);
                }
            })
            .unwrap();
        let stats = manager.stats();
        assert_eq!(stats.staging_allocations, 1);
        assert_eq!(stats.staging_reuses, 1);
        assert_eq!(stats.current_entries, 2);
        assert_eq!(stats.current_bytes, 64);
        assert_eq!(stats.peak_bytes, 64);
        assert_eq!(budget.used_bytes(), 16 + 64);

        assert!(matches!(
            manager.ensure_resident(
                &WeightUnitId::Expert {
                    layer: 0,
                    expert: 2
                },
                &source,
                &mut budget
            ),
            Err(WeightStreamingError::ExpertOutOfRange { .. })
        ));
        manager.close(&mut budget).unwrap();
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn oversized_units_and_small_staging_fail_without_mutating_cache() {
        let model = make_test_model(true);
        let source = GgufDataSource::open(model.file.path()).unwrap();
        let (mut manager, mut budget) = make_manager(16, 16, 1024);
        let token = WeightUnitId::Tensor {
            name: "token_embd.weight".to_string(),
        };
        manager
            .ensure_resident(&token, &source, &mut budget)
            .unwrap();
        let budget_used_before = budget.used_bytes();
        let allocations_before: Vec<String> = budget.allocations().keys().cloned().collect();

        let too_large = WeightUnitId::Tensor {
            name: "blk.0.ffn_gate_exps.weight".to_string(),
        };
        assert!(matches!(
            manager.ensure_resident(&too_large, &source, &mut budget),
            Err(WeightStreamingError::UnitTooLarge { .. })
        ));
        let too_large_range = WeightUnitId::Layer { layer: 0 };
        assert!(matches!(
            manager.ensure_resident(&too_large_range, &source, &mut budget),
            Err(WeightStreamingError::UnitTooLarge { .. })
        ));
        assert_eq!(budget.used_bytes(), budget_used_before);
        assert_eq!(
            budget.allocations().keys().cloned().collect::<Vec<_>>(),
            allocations_before
        );
        assert!(manager.is_resident(&token));
        assert_eq!(manager.stats().load_failures, 2);

        let (mut small_stage_manager, mut small_budget) = make_manager(128, 16, 1024);
        assert!(matches!(
            small_stage_manager.ensure_resident(
                &WeightUnitId::Layer { layer: 0 },
                &source,
                &mut small_budget
            ),
            Err(WeightStreamingError::StagingTooSmall { .. })
        ));
        assert_eq!(small_budget.used_bytes(), 0);
        assert!(!small_stage_manager.is_resident(&WeightUnitId::Layer { layer: 0 }));

        let (mut tight_manager, mut tight_budget) = make_manager(32, 128, 64);
        assert!(matches!(
            tight_manager.ensure_resident(&token, &source, &mut tight_budget),
            Err(WeightStreamingError::InsufficientMemory { .. })
        ));
        assert_eq!(tight_budget.used_bytes(), 0);
        assert_eq!(tight_manager.stats().load_failures, 1);

        manager.close(&mut budget).unwrap();
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn read_failure_releases_unit_charges_and_keeps_existing_entries() {
        let model = make_test_model(true);
        let source = GgufDataSource::open(model.file.path()).unwrap();
        let (mut manager, mut budget) = make_manager(64, 16, 1024);
        let token = WeightUnitId::Tensor {
            name: "token_embd.weight".to_string(),
        };
        manager
            .ensure_resident(&token, &source, &mut budget)
            .unwrap();
        let used_before = budget.used_bytes();
        let failed_unit = WeightUnitId::Tensor {
            name: "blk.1.attn_q.weight".to_string(),
        };
        let data_start = source.model().data_start_offset;
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(model.file.path())
            .unwrap();
        file.set_len(data_start + 40).unwrap();
        drop(file);

        assert!(matches!(
            manager.ensure_resident(&failed_unit, &source, &mut budget),
            Err(WeightStreamingError::DataSource(_))
        ));
        assert_eq!(budget.used_bytes(), used_before);
        assert!(manager.is_resident(&token));
        assert!(!manager.is_resident(&failed_unit));
        let stats = manager.stats();
        assert_eq!(stats.load_failures, 1);
        assert_eq!(stats.current_entries, 1);
        assert_eq!(stats.current_bytes, 16);
        assert!(manager
            .resident_bytes(&token)
            .is_some_and(|bytes| bytes == 16));
        manager.close(&mut budget).unwrap();
        assert_eq!(budget.used_bytes(), 0);
        assert_eq!(manager.snapshot().entries.len(), 0);
    }
}
