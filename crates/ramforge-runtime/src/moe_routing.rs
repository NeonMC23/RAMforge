//! MoE expert layout, routing aggregation, and residency simulation.
//!
//! Routing observations come from ForgeCore's read-only `ffn_moe_topk` capture.
//! They describe which experts the native router selected; they do not prove
//! which expert pages were resident or which tensors the backend read.
//!
//! Cache simulations are theoretical. They never move data and must not be
//! reported as measured inference improvements.

use std::collections::{BTreeMap, HashMap, VecDeque};

use serde::{Deserialize, Serialize};

use ramforge_core::{GgufModel, TensorDescriptor};

use crate::ExpertRoutingObservation;

pub const MOE_ROUTING_SCHEMA_VERSION: u32 = 1;

/// Validated expert-axis and byte-slice geometry for one routed tensor.
///
/// Native routed-expert tensors use `ne[2] == expert_count` with any trailing
/// dimensions (for example `ne[3]`) equal to 1, so each expert occupies a
/// contiguous `bytes / expert_count` slice. Other layouts are rejected rather
/// than sliced as if contiguous.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertTensorGeometry {
    pub expert_axis: usize,
    pub expert_count: u64,
    pub trailing_singleton_dimensions: usize,
    pub non_expert_dimensions: Vec<u64>,
    pub per_expert_bytes: u64,
}

/// Resolve and validate a routed expert tensor's layout from GGUF dimensions
/// and byte length. This is metadata-only and does not claim native allocation.
///
/// The pinned native convention is `ne[2] == expert_count` with `ne[3] == 1`
/// (3D or 4D tensors; any dimensions after `ne[2]` must be singleton).
pub fn expert_tensor_geometry(
    tensor: &TensorDescriptor,
    expert_count: u64,
) -> Result<ExpertTensorGeometry, String> {
    if expert_count == 0 {
        return Err(format!(
            "tensor '{}' cannot be sliced with expert_count 0",
            tensor.name
        ));
    }
    if tensor.dimensions.len() < 3 {
        return Err(format!(
            "tensor '{}' dimensions {:?} have fewer than 3 dimensions; native MoE expert layout requires expert axis ne[2] == expert_count and trailing singleton dimensions; per-expert slicing is unsupported for this layout",
            tensor.name, tensor.dimensions
        ));
    }
    let trailing = &tensor.dimensions[3..];
    if trailing.iter().any(|dimension| *dimension != 1) {
        return Err(format!(
            "tensor '{}' dimensions {:?} have a non-singleton dimension after expert axis ne[2]; native MoE expert layout requires trailing dimensions equal to 1; per-expert slicing is unsupported for this layout",
            tensor.name, tensor.dimensions
        ));
    }
    let axis = 2usize;
    if tensor.dimensions[axis] != expert_count {
        if let Some(other_axis) = tensor.dimensions[..axis]
            .iter()
            .position(|dimension| *dimension == expert_count)
        {
            return Err(format!(
                "tensor '{}' has expert_count {} at dimension {} but native MoE expert convention requires contiguous expert axis ne[2] (dimensions {:?}); per-expert slicing is unsupported for this layout",
                tensor.name, expert_count, other_axis, tensor.dimensions
            ));
        }
        return Err(format!(
            "tensor '{}' dimensions {:?} have ne[2]={} which disagrees with expert_count {}; native MoE expert convention requires ne[2] == expert_count; per-expert slicing is unsupported for this layout",
            tensor.name, tensor.dimensions, tensor.dimensions[axis], expert_count
        ));
    }
    let bytes = tensor.byte_length.ok_or_else(|| {
        format!(
            "tensor '{}' byte length is unknown; expert slice size cannot be determined",
            tensor.name
        )
    })?;
    if bytes == 0 {
        return Err(format!("tensor '{}' has zero byte length", tensor.name));
    }
    if bytes % expert_count != 0 {
        return Err(format!(
            "tensor '{}' byte length {} is not divisible by {} experts",
            tensor.name, bytes, expert_count
        ));
    }
    Ok(ExpertTensorGeometry {
        expert_axis: axis,
        expert_count,
        trailing_singleton_dimensions: trailing.len(),
        non_expert_dimensions: tensor.dimensions[..axis].to_vec(),
        per_expert_bytes: bytes / expert_count,
    })
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertLayerLayout {
    pub layer: u32,
    pub expert_count: u64,
    pub expert_used_count: Option<u64>,
    /// Sum of `*_exps` tensors in this layer.
    pub routed_tensor_bytes: u64,
    /// Sum of validated per-expert slice sizes across routed tensors in this
    /// layer. Metadata arithmetic, not a native allocation. `None` when routed
    /// layout/byte-length validation did not succeed.
    pub per_expert_bytes: Option<u64>,
    pub shared_expert_bytes: u64,
    pub other_tensor_bytes: u64,
    pub tensor_names: Vec<String>,
    #[serde(default)]
    pub limitations: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertLayout {
    pub architecture: Option<String>,
    pub expert_count: Option<u64>,
    pub expert_used_count: Option<u64>,
    pub layers: Vec<ExpertLayerLayout>,
    pub total_routed_expert_bytes: u64,
    pub total_shared_expert_bytes: u64,
    pub total_other_bytes: u64,
    pub note: String,
    #[serde(default)]
    pub limitations: Vec<String>,
}

/// Build per-layer expert layout from GGUF tensor names and byte lengths.
pub fn expert_layout(model: &GgufModel) -> ExpertLayout {
    let info = model.info();
    let expert_count = info.expert_count;
    let mut layers: BTreeMap<u32, ExpertLayerLayout> = BTreeMap::new();
    let mut per_expert_accumulators: BTreeMap<u32, Option<u64>> = BTreeMap::new();
    for tensor in &model.tensors {
        let Some(layer) = layer_from_tensor_name(&tensor.name) else {
            continue;
        };
        let bytes = tensor.byte_length;
        let entry = layers.entry(layer).or_insert_with(|| ExpertLayerLayout {
            layer,
            expert_count: expert_count.unwrap_or(0),
            expert_used_count: info.expert_used_count,
            routed_tensor_bytes: 0,
            per_expert_bytes: None,
            shared_expert_bytes: 0,
            other_tensor_bytes: 0,
            tensor_names: Vec::new(),
            limitations: Vec::new(),
        });
        entry.tensor_names.push(tensor.name.clone());
        if tensor.name.contains("_shexp") || tensor.name.contains("shared_expert") {
            match bytes {
                Some(bytes) => {
                    entry.shared_expert_bytes = entry.shared_expert_bytes.saturating_add(bytes);
                }
                None => entry.limitations.push(format!(
                    "shared/other tensor '{}' has unknown byte length",
                    tensor.name
                )),
            }
        } else if tensor.name.contains("_exps") || tensor.name.contains(".expert") {
            let accumulator = per_expert_accumulators.entry(layer).or_insert(Some(0));
            match (bytes, expert_count) {
                (Some(bytes), Some(expert_count)) if expert_count > 0 => {
                    entry.routed_tensor_bytes = entry.routed_tensor_bytes.saturating_add(bytes);
                    match expert_tensor_geometry(tensor, expert_count) {
                        Ok(geometry) => {
                            let mut overflow = false;
                            if let Some(total) = accumulator.as_mut() {
                                match total.checked_add(geometry.per_expert_bytes) {
                                    Some(sum) => *total = sum,
                                    None => {
                                        entry.limitations.push(format!(
                                            "per-expert byte sum overflow in layer {}",
                                            layer
                                        ));
                                        overflow = true;
                                    }
                                }
                            }
                            if overflow {
                                *accumulator = None;
                            }
                        }
                        Err(message) => {
                            entry.limitations.push(message);
                            *accumulator = None;
                        }
                    }
                }
                (Some(bytes), _) => {
                    entry.routed_tensor_bytes = entry.routed_tensor_bytes.saturating_add(bytes);
                    let message = if expert_count.is_none() {
                        format!(
                            "tensor '{}' is a routed expert tensor but expert_count metadata is unavailable",
                            tensor.name
                        )
                    } else {
                        format!(
                            "tensor '{}' is a routed expert tensor but expert_count is zero",
                            tensor.name
                        )
                    };
                    entry.limitations.push(message);
                    *accumulator = None;
                }
                (None, _) => {
                    entry.limitations.push(format!(
                        "routed tensor '{}' has unknown byte length",
                        tensor.name
                    ));
                    *accumulator = None;
                }
            }
        } else {
            match bytes {
                Some(bytes) => {
                    entry.other_tensor_bytes = entry.other_tensor_bytes.saturating_add(bytes);
                }
                None => entry.limitations.push(format!(
                    "layer tensor '{}' has unknown byte length",
                    tensor.name
                )),
            }
        }
    }
    let mut layers: Vec<_> = layers.into_values().collect();
    for layer in &mut layers {
        layer.per_expert_bytes = per_expert_accumulators
            .remove(&layer.layer)
            .flatten()
            .filter(|_| layer.routed_tensor_bytes > 0);
    }
    let limitations: Vec<String> = layers
        .iter()
        .flat_map(|layer| {
            layer
                .limitations
                .iter()
                .map(move |note| format!("layer {}: {}", layer.layer, note))
        })
        .collect();
    let total_routed_expert_bytes = layers.iter().map(|layer| layer.routed_tensor_bytes).sum();
    let total_shared_expert_bytes = layers.iter().map(|layer| layer.shared_expert_bytes).sum();
    let total_other_bytes = layers.iter().map(|layer| layer.other_tensor_bytes).sum();
    ExpertLayout {
        architecture: info.architecture.clone(),
        expert_count,
        expert_used_count: info.expert_used_count,
        layers,
        total_routed_expert_bytes,
        total_shared_expert_bytes,
        total_other_bytes,
        note: "GGUF tensor-name/byte arithmetic; per-expert sizes require validated native ne[2] expert-axis geometry and are not native allocations"
            .to_string(),
        limitations,
    }
}

fn layer_from_tensor_name(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("blk.")?;
    let (layer, _) = rest.split_once('.')?;
    layer.parse::<u32>().ok()
}

/// One expert's byte range inside a file-backed expert tensor.
///
/// This is read-only metadata. The pinned native API accepts tensor indices
/// and whole-tensor page prefetch/release, not sub-tensor expert ranges, so
/// this range can describe a future capability but cannot currently be moved
/// independently.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertByteRange {
    pub layer: u32,
    pub tensor_name: String,
    pub expert: u32,
    pub file_path: Option<String>,
    pub file_offset: u64,
    pub bytes: u64,
    pub page_start: u64,
    pub page_end: u64,
    pub mapping_id: Option<u64>,
    pub mapping_generation: Option<u64>,
}

/// Compute per-expert byte ranges for the selected experts in one layer.
///
/// The native MoE layout requires the expert axis at `ne[2]` (`dimensions[2]`)
/// with trailing singleton dimensions and a tensor byte length divisible by
/// `expert_count`. Other layouts are rejected instead of being sliced as if
/// contiguous. The result is file-backed metadata only; the pinned native API
/// still operates on whole tensor indices.
pub fn expert_byte_ranges(
    model: &GgufModel,
    mappings: &[crate::TensorMappingInfo],
    layer: u32,
    experts: &[u32],
) -> Result<Vec<ExpertByteRange>, String> {
    let info = model.info();
    let expert_count = info
        .expert_count
        .ok_or_else(|| "expert_count metadata is unavailable".to_string())?;
    if expert_count == 0 {
        return Err("expert_count is zero".to_string());
    }
    let mut output = Vec::new();
    for tensor in &model.tensors {
        if layer_from_tensor_name(&tensor.name) != Some(layer) {
            continue;
        }
        if !(tensor.name.contains("_exps") || tensor.name.contains(".expert")) {
            continue;
        }
        let geometry = expert_tensor_geometry(tensor, expert_count)?;
        let Some(mapping) = mappings.iter().find(|mapping| mapping.name == tensor.name) else {
            return Err(format!("mapping metadata missing for {}", tensor.name));
        };
        if !mapping.file_backed || mapping.page_size == 0 {
            return Err(format!("{} is not file-backed", tensor.name));
        }
        let per_expert = geometry.per_expert_bytes;
        for expert in experts {
            if u64::from(*expert) >= expert_count {
                return Err(format!(
                    "expert {} is outside 0..{} for {}",
                    expert, expert_count, tensor.name
                ));
            }
            let file_offset = mapping
                .offset
                .checked_add(u64::from(*expert).saturating_mul(per_expert))
                .ok_or_else(|| format!("byte offset overflow for {}", tensor.name))?;
            let end = file_offset
                .checked_add(per_expert)
                .ok_or_else(|| format!("byte range overflow for {}", tensor.name))?;
            output.push(ExpertByteRange {
                layer,
                tensor_name: tensor.name.clone(),
                expert: *expert,
                file_path: mapping.file_path.clone(),
                file_offset,
                bytes: per_expert,
                page_start: file_offset / mapping.page_size * mapping.page_size,
                page_end: end.div_ceil(mapping.page_size) * mapping.page_size,
                mapping_id: mapping.mapping_id,
                mapping_generation: mapping.mapping_generation,
            });
        }
    }
    if output.is_empty() {
        return Err(format!("no routed expert tensors found for layer {layer}"));
    }
    Ok(output)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutingObservationRecord {
    pub execution_id: u64,
    pub sequence: u64,
    pub layer: Option<i32>,
    pub selected_experts: Vec<u32>,
    pub tokens_in_graph: Option<u32>,
    pub complete_for_token: bool,
    pub invalid_indices: u32,
}

impl From<&ExpertRoutingObservation> for RoutingObservationRecord {
    fn from(observation: &ExpertRoutingObservation) -> Self {
        Self {
            execution_id: observation.execution_id,
            sequence: observation.sequence,
            layer: observation.layer,
            selected_experts: observation.selected_experts.clone(),
            tokens_in_graph: observation.tokens_in_graph,
            complete_for_token: observation.complete_for_token,
            invalid_indices: observation.invalid_indices,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerRoutingReport {
    pub layer: u32,
    pub observations: u64,
    pub unique_experts: u32,
    /// Selection count indexed by expert id.
    pub selection_counts: Vec<u64>,
    /// Highest-frequency experts, descending, with counts.
    pub top_experts: Vec<(u32, u64)>,
    /// Mean intersection of consecutive token selections, basis points of k.
    pub consecutive_overlap_bps: Option<u32>,
    /// Mean distance (in layer observations) between repeated selections of the
    /// same expert, excluding the first occurrence.
    pub mean_reuse_distance: Option<f64>,
    pub per_expert_bytes: Option<u64>,
    pub unique_expert_bytes: Option<u64>,
    pub mean_active_bytes_per_token: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SimulationPolicy {
    /// Online least-recently-used cache.
    Lru,
    /// Offline static frequency cache: the most frequently selected experts
    /// across the trace. This is an upper bound, not an implementable online
    /// policy unless selection frequencies are stable and known in advance.
    OfflineFrequency,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidencySimulation {
    pub policy: SimulationPolicy,
    /// Global expert slots across all layers.
    pub capacity_slots: u32,
    pub requests: u64,
    pub hits: u64,
    pub misses: u64,
    pub hit_rate_bps: u32,
    /// Sum of per-expert bytes for hits; theoretical avoided transfer volume.
    pub avoided_transfer_bytes: u64,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefetchAssessment {
    /// Bytes in the previous token's active expert set across all layers.
    pub previous_token_active_set_bytes: u64,
    /// Measured consecutive-token overlap, used as the expected reuse.
    pub expected_reuse_bps: Option<u32>,
    pub expected_used_bytes: Option<u64>,
    pub expected_wasted_bytes: Option<u64>,
    /// False when the current graph/API cannot use this prefetch safely or
    /// profitably. The note states the concrete reason.
    pub feasible: bool,
    pub note: String,
}

/// Advisory expert-residency policy derived from measured routing.
///
/// This is a planning artifact. Expert-granular movement is not executable at
/// the pinned native revision: the native page API accepts whole tensor
/// indices, and routing is only known after the top-k tensor is produced.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertResidencyPolicy {
    pub schema_version: u32,
    pub capacity_slots: u32,
    pub unique_experts: u32,
    pub total_selections: u64,
    /// Highest-frequency `(layer, expert)` entries that fit the capacity.
    pub hot_experts: Vec<HotExpert>,
    pub cold_expert_slots: u32,
    pub predicted_lru_hit_rate_bps: Option<u32>,
    pub predicted_frequency_hit_rate_bps: Option<u32>,
    pub predicted_avoided_transfer_bytes: Option<u64>,
    /// Always false at this revision. Reserved for a future safe execution path.
    pub executable: bool,
    pub blocker: String,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HotExpert {
    pub layer: u32,
    pub expert: u32,
    pub selections: u64,
    pub share_bps: u32,
}

pub const EXPERT_POLICY_SCHEMA_VERSION: u32 = 1;

/// Choose a hot-expert working set from measured selection counts.
///
/// The policy is stable-frequency based. It does not account for recency
/// beyond what the LRU simulation reports; both simulated hit rates are
/// included so the caller can see whether recency matters.
pub fn plan_expert_residency(
    aggregate: &RoutingAggregate,
    capacity_slots: u32,
) -> ExpertResidencyPolicy {
    let mut ranked: Vec<(u32, u32, u64)> = Vec::new();
    for layer in &aggregate.layers {
        for (expert, count) in layer.selection_counts.iter().enumerate() {
            if *count > 0 {
                ranked.push((layer.layer, expert as u32, *count));
            }
        }
    }
    ranked.sort_by(|left, right| {
        right
            .2
            .cmp(&left.2)
            .then(left.0.cmp(&right.0))
            .then(left.1.cmp(&right.1))
    });
    let total_selections = ranked.iter().map(|(_, _, count)| *count).sum::<u64>();
    let capacity = capacity_slots.max(1);
    let hot_experts: Vec<HotExpert> = ranked
        .iter()
        .take(capacity as usize)
        .map(|(layer, expert, count)| HotExpert {
            layer: *layer,
            expert: *expert,
            selections: *count,
            share_bps: count
                .checked_mul(10_000)
                .and_then(|value| value.checked_div(total_selections.max(1)))
                .and_then(|value| u32::try_from(value).ok())
                .unwrap_or(0),
        })
        .collect();
    let unique = ranked.len() as u32;
    let simulated = |policy: SimulationPolicy| {
        aggregate
            .simulations
            .iter()
            .find(|simulation| simulation.capacity_slots == capacity && simulation.policy == policy)
    };
    let lru = simulated(SimulationPolicy::Lru);
    let frequency = simulated(SimulationPolicy::OfflineFrequency);
    let mut notes = vec![
        "Precision note: routing observations cover decode tokens on CPU only.".to_string(),
        "This policy is a planning artifact; no expert data is moved, pinned, or evicted."
            .to_string(),
    ];
    if lru.is_none() || frequency.is_none() {
        notes.push(
            "Requested capacity was not present in the routing simulation set; hit rates are unknown."
                .to_string(),
        );
    }
    ExpertResidencyPolicy {
        schema_version: EXPERT_POLICY_SCHEMA_VERSION,
        capacity_slots: capacity,
        unique_experts: unique,
        total_selections,
        hot_experts,
        cold_expert_slots: unique.saturating_sub(capacity),
        predicted_lru_hit_rate_bps: lru.map(|simulation| simulation.hit_rate_bps),
        predicted_frequency_hit_rate_bps: frequency.map(|simulation| simulation.hit_rate_bps),
        predicted_avoided_transfer_bytes: frequency
            .or(lru)
            .map(|simulation| simulation.avoided_transfer_bytes),
        executable: false,
        blocker: "the pinned native page API operates on whole tensor indices; routing is only observed after the top-k tensor is produced, so expert-granular prefetch or eviction cannot be issued safely"
            .to_string(),
        notes,
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoutingAggregate {
    pub schema_version: u32,
    pub expert_count: u32,
    pub expert_used_count: u32,
    pub total_observations: usize,
    pub complete_decode_observations: u64,
    pub partial_observations: u64,
    pub invalid_indices: u64,
    pub executions: u64,
    pub selected_expert_slots: u64,
    pub unique_experts: u32,
    /// Aggregate selection count by expert id across all layers.
    pub selection_counts: Vec<u64>,
    pub layers: Vec<LayerRoutingReport>,
    pub consecutive_overlap_bps: Option<u32>,
    pub mean_reuse_distance: Option<f64>,
    pub simulations: Vec<ResidencySimulation>,
    pub prefetch: Option<PrefetchAssessment>,
    pub notes: Vec<String>,
}

/// Aggregate observations. Only complete single-token observations contribute
/// to locality and cache-simulation statistics; prefill observations are
/// counted separately because the prototype copies only the first token row.
pub fn aggregate_routing(
    observations: &[ExpertRoutingObservation],
    layout: Option<&ExpertLayout>,
    capacities: &[u32],
) -> Option<RoutingAggregate> {
    let first = observations.first()?;
    let expert_count = first.expert_count;
    let expert_used_count = first.expert_used_count;
    if expert_count == 0 || expert_used_count == 0 {
        return None;
    }
    let mut records: Vec<RoutingObservationRecord> = observations
        .iter()
        .map(RoutingObservationRecord::from)
        .collect();
    records.sort_by_key(|record| (record.execution_id, record.sequence));

    let decode: Vec<&RoutingObservationRecord> = records
        .iter()
        .filter(|record| record.complete_for_token && record.invalid_indices == 0)
        .collect();
    let partial = records
        .iter()
        .filter(|record| !record.complete_for_token)
        .count() as u64;
    let invalid_indices = records
        .iter()
        .map(|record| u64::from(record.invalid_indices))
        .sum();

    let mut selection_counts = vec![0u64; expert_count as usize];
    for record in &records {
        for expert in &record.selected_experts {
            if let Some(count) = selection_counts.get_mut(*expert as usize) {
                *count += 1;
            }
        }
    }

    let mut by_layer: BTreeMap<u32, Vec<&RoutingObservationRecord>> = BTreeMap::new();
    for record in &decode {
        if let Some(layer) = record.layer.and_then(|layer| u32::try_from(layer).ok()) {
            by_layer.entry(layer).or_default().push(record);
        }
    }

    let mut layers = Vec::new();
    let mut all_overlaps = Vec::new();
    let mut all_distances = Vec::new();
    let mut layer_unique = 0u32;
    for (layer, records) in &by_layer {
        let per_expert_bytes = layout
            .and_then(|layout| layout.layers.iter().find(|entry| entry.layer == *layer))
            .and_then(|entry| entry.per_expert_bytes);
        let mut counts = vec![0u64; expert_count as usize];
        let mut last_seen: HashMap<u32, usize> = HashMap::new();
        let mut distances = Vec::new();
        let mut overlaps = Vec::new();
        let mut previous: Option<Vec<u32>> = None;
        for (position, record) in records.iter().enumerate() {
            let mut unique = record.selected_experts.clone();
            unique.sort_unstable();
            unique.dedup();
            for expert in &unique {
                if let Some(count) = counts.get_mut(*expert as usize) {
                    *count += 1;
                }
                if let Some(previous_position) = last_seen.insert(*expert, position) {
                    distances.push((position - previous_position) as f64);
                }
            }
            if let Some(previous) = previous.as_ref() {
                let intersection = unique
                    .iter()
                    .filter(|expert| previous.binary_search(expert).is_ok())
                    .count();
                overlaps.push((intersection * 10_000 / unique.len().max(1)) as u32);
            }
            previous = Some(unique);
        }
        let unique_count = counts.iter().filter(|count| **count > 0).count() as u32;
        layer_unique += unique_count;
        let mut top: Vec<(u32, u64)> = counts
            .iter()
            .enumerate()
            .filter(|(_, count)| **count > 0)
            .map(|(expert, count)| (expert as u32, *count))
            .collect();
        top.sort_by(|left, right| right.1.cmp(&left.1).then(left.0.cmp(&right.0)));
        top.truncate(10);
        let overlap = mean_u32(&overlaps);
        let distance = mean_f64(&distances);
        all_overlaps.extend(overlaps);
        all_distances.extend(distances);
        layers.push(LayerRoutingReport {
            layer: *layer,
            observations: records.len() as u64,
            unique_experts: unique_count,
            selection_counts: counts,
            top_experts: top,
            consecutive_overlap_bps: overlap,
            mean_reuse_distance: distance,
            per_expert_bytes,
            unique_expert_bytes: per_expert_bytes
                .and_then(|bytes| bytes.checked_mul(u64::from(unique_count))),
            mean_active_bytes_per_token: per_expert_bytes
                .and_then(|bytes| bytes.checked_mul(u64::from(expert_used_count))),
        });
    }

    let simulations = capacities
        .iter()
        .flat_map(|capacity| {
            [
                simulate(&decode, layout, *capacity, SimulationPolicy::Lru),
                simulate(
                    &decode,
                    layout,
                    *capacity,
                    SimulationPolicy::OfflineFrequency,
                ),
            ]
        })
        .collect();

    let overlap = mean_u32(&all_overlaps);
    let previous_token_active_set_bytes = layers.iter().fold(0u64, |total, layer| {
        total.saturating_add(
            layer
                .per_expert_bytes
                .and_then(|bytes| bytes.checked_mul(u64::from(expert_used_count)))
                .unwrap_or(0),
        )
    });
    let prefetch = (previous_token_active_set_bytes > 0).then(|| {
        let expected_used = overlap
            .map(|bps| previous_token_active_set_bytes.saturating_mul(u64::from(bps)) / 10_000);
        let expected_wasted = expected_used
            .map(|used| previous_token_active_set_bytes.saturating_sub(used));
        PrefetchAssessment {
            previous_token_active_set_bytes,
            expected_reuse_bps: overlap,
            expected_used_bytes: expected_used,
            expected_wasted_bytes: expected_wasted,
            feasible: false,
            note: "The native top-k tensor is produced immediately before MUL_MAT_ID, so there is no lead time within a layer; cross-token prefetch would move the previous token's active set, whose measured reuse is only the reported overlap. The pinned API also accepts whole-tensor page prefetch, not expert-row ranges."
                .to_string(),
        }
    });

    Some(RoutingAggregate {
        schema_version: MOE_ROUTING_SCHEMA_VERSION,
        expert_count,
        expert_used_count,
        total_observations: records.len(),
        complete_decode_observations: decode.len() as u64,
        partial_observations: partial,
        invalid_indices,
        executions: records
            .iter()
            .map(|record| record.execution_id)
            .max()
            .unwrap_or(0),
        selected_expert_slots: decode
            .iter()
            .map(|record| record.selected_experts.len() as u64)
            .sum(),
        unique_experts: layer_unique,
        selection_counts,
        layers,
        consecutive_overlap_bps: overlap,
        mean_reuse_distance: mean_f64(&all_distances),
        simulations,
        prefetch,
        notes: vec![
            "Routing is copied read-only from the native ffn_moe_topk tensor after CPU node completion."
                .to_string(),
            "Only single-token decode observations are complete; prefill copies the first token row only."
                .to_string(),
            "Cache simulations are theoretical and do not move data or prove residency."
                .to_string(),
        ],
    })
}

fn simulate(
    records: &[&RoutingObservationRecord],
    layout: Option<&ExpertLayout>,
    capacity_slots: u32,
    policy: SimulationPolicy,
) -> ResidencySimulation {
    if capacity_slots == 0 || records.is_empty() {
        return ResidencySimulation {
            policy,
            capacity_slots,
            requests: 0,
            hits: 0,
            misses: 0,
            hit_rate_bps: 0,
            avoided_transfer_bytes: 0,
            note: "no complete decode observations or zero capacity".to_string(),
        };
    }
    let mut frequency: HashMap<(i32, u32), u64> = HashMap::new();
    for record in records {
        let layer = record.layer.unwrap_or(-1);
        for expert in &record.selected_experts {
            *frequency.entry((layer, *expert)).or_default() += 1;
        }
    }
    let mut fixed = Vec::new();
    if policy == SimulationPolicy::OfflineFrequency {
        let mut ranked: Vec<((i32, u32), u64)> = frequency.into_iter().collect();
        ranked.sort_by(|left, right| right.1.cmp(&left.1).then(left.0.cmp(&right.0)));
        fixed = ranked
            .into_iter()
            .take(capacity_slots as usize)
            .map(|(key, _)| key)
            .collect();
    }
    let fixed: std::collections::HashSet<(i32, u32)> = fixed.into_iter().collect();

    let mut lru: VecDeque<(i32, u32)> = VecDeque::new();
    let mut hits = 0u64;
    let mut misses = 0u64;
    let mut avoided = 0u64;
    for record in records {
        let layer = record.layer.unwrap_or(-1);
        for expert in &record.selected_experts {
            let key = (layer, *expert);
            let hit = if policy == SimulationPolicy::OfflineFrequency {
                fixed.contains(&key)
            } else {
                if let Some(position) = lru.iter().position(|entry| *entry == key) {
                    lru.remove(position);
                    true
                } else {
                    false
                }
            };
            if hit {
                hits += 1;
                if let Some(bytes) = layout
                    .and_then(|layout| {
                        u32::try_from(layer).ok().and_then(|layer| {
                            layout.layers.iter().find(|entry| entry.layer == layer)
                        })
                    })
                    .and_then(|entry| entry.per_expert_bytes)
                {
                    avoided = avoided.saturating_add(bytes);
                }
            } else {
                misses += 1;
            }
            if policy == SimulationPolicy::Lru {
                if let Some(position) = lru.iter().position(|entry| *entry == key) {
                    lru.remove(position);
                }
                lru.push_back(key);
                while lru.len() > capacity_slots as usize {
                    lru.pop_front();
                }
            }
        }
    }
    let requests = hits + misses;
    ResidencySimulation {
        policy,
        capacity_slots,
        requests,
        hits,
        misses,
        hit_rate_bps: hits
            .checked_mul(10_000)
            .and_then(|value| value.checked_div(requests))
            .and_then(|value| u32::try_from(value).ok())
            .unwrap_or(0),
        avoided_transfer_bytes: avoided,
        note: match policy {
            SimulationPolicy::Lru => {
                "online LRU over (layer, expert) slots; theoretical transfer avoidance".to_string()
            }
            SimulationPolicy::OfflineFrequency => {
                "offline top-frequency set; upper bound that uses the whole trace".to_string()
            }
        },
    }
}

fn mean_u32(values: &[u32]) -> Option<u32> {
    if values.is_empty() {
        None
    } else {
        let sum: u64 = values.iter().map(|value| u64::from(*value)).sum();
        u32::try_from(sum / values.len() as u64).ok()
    }
}

fn mean_f64(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        None
    } else {
        Some(values.iter().sum::<f64>() / values.len() as f64)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use ramforge_core::{GgmlType, MetadataValue, TensorDescriptor};

    use super::*;

    fn model(names: &[(&str, u64)]) -> GgufModel {
        let mut metadata = BTreeMap::new();
        metadata.insert(
            "general.architecture".to_string(),
            MetadataValue::String("deepseek2".to_string()),
        );
        metadata.insert(
            "deepseek2.expert_count".to_string(),
            MetadataValue::UInt64(4),
        );
        metadata.insert(
            "deepseek2.expert_used_count".to_string(),
            MetadataValue::UInt64(2),
        );
        GgufModel {
            path: std::path::PathBuf::from("/m"),
            file_size: names.iter().map(|(_, bytes)| *bytes).sum(),
            version: 3,
            metadata,
            tensors: names
                .iter()
                .map(|(name, bytes)| TensorDescriptor {
                    name: (*name).to_string(),
                    dimensions: vec![16, 16, 4],
                    ggml_type: GgmlType::Q4_K,
                    offset: 0,
                    file_offset: 0,
                    byte_length: Some(*bytes),
                    num_elements: 16 * 16 * 4,
                })
                .collect(),
            alignment: 32,
            data_start_offset: 0,
        }
    }

    fn observation(
        execution: u64,
        sequence: u64,
        layer: i32,
        experts: &[u32],
        complete: bool,
    ) -> ExpertRoutingObservation {
        ExpertRoutingObservation {
            execution_id: execution,
            sequence,
            layer: Some(layer),
            node_name: format!("ffn_moe_topk-{layer}"),
            expert_count: 4,
            expert_used_count: 2,
            topk_bytes: 8,
            selected_experts: experts.to_vec(),
            invalid_indices: 0,
            token_index: 0,
            tokens_in_graph: Some(if complete { 1 } else { 2 }),
            complete_for_token: complete,
        }
    }

    #[test]
    fn layout_separates_expert_kinds_and_sizes() {
        let layout = expert_layout(&model(&[
            ("blk.0.ffn_gate_exps.weight", 400),
            ("blk.0.ffn_up_exps.weight", 400),
            ("blk.0.ffn_down_shexp.weight", 100),
            ("blk.0.attn_q.weight", 50),
            ("blk.1.ffn_gate_exps.weight", 800),
        ]));
        assert_eq!(layout.layers.len(), 2);
        let layer0 = &layout.layers[0];
        assert_eq!(layer0.routed_tensor_bytes, 800);
        assert_eq!(layer0.per_expert_bytes, Some(200));
        assert_eq!(layer0.shared_expert_bytes, 100);
        assert_eq!(layer0.other_tensor_bytes, 50);
        assert_eq!(layout.layers[1].per_expert_bytes, Some(200));
    }

    #[test]
    fn aggregate_measures_overlap_and_lru_hits() {
        let observations = vec![
            observation(1, 0, 1, &[0, 1], false),
            observation(2, 0, 1, &[0, 1], true),
            observation(2, 1, 1, &[1, 2], true),
            observation(2, 2, 1, &[0, 1], true),
        ];
        let layout = expert_layout(&model(&[("blk.1.ffn_gate_exps.weight", 400)]));
        let aggregate = aggregate_routing(&observations, Some(&layout), &[1, 2, 4]).expect("agg");
        assert_eq!(aggregate.complete_decode_observations, 3);
        assert_eq!(aggregate.partial_observations, 1);
        // 0/1 -> 1/2 = 50%; 1/2 -> 0/1 = 50%.
        assert_eq!(aggregate.layers[0].consecutive_overlap_bps, Some(5000));
        let lru1 = aggregate
            .simulations
            .iter()
            .find(|sim| sim.capacity_slots == 1 && sim.policy == SimulationPolicy::Lru)
            .unwrap();
        // Slot 1: 0 miss, 1 miss/evict 0, 1 hit, 2 miss/evict 1, 0 miss, 1 miss.
        assert_eq!(lru1.requests, 6);
        assert_eq!(lru1.hits, 1);
    }

    #[test]
    fn expert_byte_ranges_are_contiguous_and_bounded() {
        let model = model(&[("blk.3.ffn_gate_exps.weight", 4 * 100)]);
        let mappings = vec![crate::TensorMappingInfo {
            name: "blk.3.ffn_gate_exps.weight".to_string(),
            file_backed: true,
            mapping_index: Some(0),
            mapping_size: 1000,
            offset: 200,
            size: 400,
            page_size: 64,
            page_start: 192,
            page_end: 640,
            mapping_id: Some(7),
            mapping_generation: Some(3),
            file_path: Some("/tmp/model.gguf".to_string()),
            file_size: Some(1000),
        }];
        let ranges = expert_byte_ranges(&model, &mappings, 3, &[0, 3]).expect("ranges");
        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges[0].file_offset, 200);
        assert_eq!(ranges[1].file_offset, 500);
        assert_eq!(ranges[0].bytes, 100);
        assert_eq!(ranges[0].page_start, 192);
        assert_eq!(ranges[0].page_end, 320);
        assert!(expert_byte_ranges(&model, &mappings, 3, &[4]).is_err());
    }

    #[test]
    fn incomplete_and_invalid_observations_do_not_enter_simulation() {
        let mut invalid = observation(2, 0, 1, &[9, 1], true);
        invalid.invalid_indices = 1;
        let observations = vec![observation(1, 0, 1, &[0, 1], false), invalid];
        let aggregate = aggregate_routing(&observations, None, &[4]).expect("agg");
        assert_eq!(aggregate.complete_decode_observations, 0);
        assert_eq!(aggregate.invalid_indices, 1);
        assert!(aggregate.simulations.iter().all(|sim| sim.requests == 0));
    }

    fn policy_aggregate() -> RoutingAggregate {
        RoutingAggregate {
            schema_version: MOE_ROUTING_SCHEMA_VERSION,
            expert_count: 8,
            expert_used_count: 2,
            total_observations: 10,
            complete_decode_observations: 10,
            partial_observations: 0,
            invalid_indices: 0,
            executions: 10,
            selected_expert_slots: 20,
            unique_experts: 4,
            selection_counts: vec![0; 8],
            layers: vec![LayerRoutingReport {
                layer: 0,
                observations: 10,
                unique_experts: 4,
                selection_counts: vec![10, 6, 3, 1, 0, 0, 0, 0],
                top_experts: vec![(0, 10), (1, 6), (2, 3), (3, 1)],
                consecutive_overlap_bps: Some(5_000),
                mean_reuse_distance: None,
                per_expert_bytes: Some(1 << 20),
                unique_expert_bytes: None,
                mean_active_bytes_per_token: None,
            }],
            consecutive_overlap_bps: Some(5_000),
            mean_reuse_distance: None,
            simulations: vec![
                ResidencySimulation {
                    policy: SimulationPolicy::Lru,
                    capacity_slots: 2,
                    requests: 20,
                    hits: 10,
                    misses: 10,
                    hit_rate_bps: 5_000,
                    avoided_transfer_bytes: 10 << 20,
                    note: String::new(),
                },
                ResidencySimulation {
                    policy: SimulationPolicy::OfflineFrequency,
                    capacity_slots: 2,
                    requests: 20,
                    hits: 16,
                    misses: 4,
                    hit_rate_bps: 8_000,
                    avoided_transfer_bytes: 16 << 20,
                    note: String::new(),
                },
            ],
            prefetch: None,
            notes: Vec::new(),
        }
    }

    #[test]
    fn expert_policy_ranks_hot_experts_and_stays_non_executable() {
        let aggregate = policy_aggregate();
        let policy = plan_expert_residency(&aggregate, 2);
        assert_eq!(policy.schema_version, EXPERT_POLICY_SCHEMA_VERSION);
        assert_eq!(policy.hot_experts.len(), 2);
        assert_eq!(policy.hot_experts[0].expert, 0);
        assert_eq!(policy.hot_experts[1].expert, 1);
        assert_eq!(policy.cold_expert_slots, 2);
        assert!(!policy.executable);
        assert!(policy.blocker.contains("whole tensor"));
        assert_eq!(policy.predicted_lru_hit_rate_bps, Some(5_000));
        assert_eq!(policy.predicted_frequency_hit_rate_bps, Some(8_000));
    }

    #[test]
    fn expert_geometry_accepts_trailing_singleton_and_rejects_noncontiguous_axis() {
        use ramforge_core::{GgmlType, TensorDescriptor};
        let trailing = TensorDescriptor {
            name: "blk.0.ffn_down_exps.weight".to_string(),
            dimensions: vec![32, 4, 4, 1],
            ggml_type: GgmlType::MXFP4,
            offset: 0,
            file_offset: 0,
            byte_length: Some(272),
            num_elements: 512,
        };
        let geometry = expert_tensor_geometry(&trailing, 4).unwrap();
        assert_eq!(geometry.expert_axis, 2);
        assert_eq!(geometry.trailing_singleton_dimensions, 1);
        assert_eq!(geometry.non_expert_dimensions, vec![32, 4]);
        assert_eq!(geometry.per_expert_bytes, 68);
        // Three-dimensional native layout with ne[2] == experts is also valid.
        let three_d = TensorDescriptor {
            dimensions: vec![32, 8, 4],
            ..trailing.clone()
        };
        let geometry = expert_tensor_geometry(&three_d, 4).unwrap();
        assert_eq!(geometry.expert_axis, 2);
        assert_eq!(geometry.trailing_singleton_dimensions, 0);
        assert_eq!(geometry.non_expert_dimensions, vec![32, 8]);

        let noncontiguous = TensorDescriptor {
            dimensions: vec![4, 32, 8, 1],
            ..trailing.clone()
        };
        let error = expert_tensor_geometry(&noncontiguous, 4).unwrap_err();
        assert!(error.contains("ne[2]"));
        assert!(error.contains("unsupported"));

        let non_singleton_trailing = TensorDescriptor {
            dimensions: vec![4, 32, 4, 2],
            ..trailing.clone()
        };
        let error = expert_tensor_geometry(&non_singleton_trailing, 4).unwrap_err();
        assert!(error.contains("trailing dimensions equal to 1"));

        let two_dimensional = TensorDescriptor {
            dimensions: vec![32, 4],
            ..trailing.clone()
        };
        let error = expert_tensor_geometry(&two_dimensional, 4).unwrap_err();
        assert!(error.contains("fewer than 3 dimensions"));

        let missing_axis = TensorDescriptor {
            dimensions: vec![32, 8, 2, 1],
            ..trailing.clone()
        };
        let error = expert_tensor_geometry(&missing_axis, 4).unwrap_err();
        assert!(error.contains("ne[2]=2"));
        assert!(error.contains("disagrees with expert_count 4"));

        let unknown_length = TensorDescriptor {
            byte_length: None,
            ..trailing
        };
        let error = expert_tensor_geometry(&unknown_length, 4).unwrap_err();
        assert!(error.contains("byte length is unknown"));
    }

    #[test]
    fn expert_layout_reports_unsupported_layout_without_fabricating_sizes() {
        let mut model = model(&[("blk.0.ffn_gate_exps.weight", 400)]);
        model.tensors[0].dimensions = vec![4, 32, 8, 1];
        let layout = expert_layout(&model);
        assert_eq!(layout.layers.len(), 1);
        assert_eq!(layout.layers[0].per_expert_bytes, None);
        assert!(layout
            .limitations
            .iter()
            .any(|note| note.contains("unsupported")));
    }

    #[test]
    fn expert_byte_ranges_reject_noncontiguous_layout() {
        let mut model = model(&[("blk.3.ffn_gate_exps.weight", 4 * 100)]);
        model.tensors[0].dimensions = vec![4, 32, 8, 1];
        let mappings = vec![crate::TensorMappingInfo {
            name: "blk.3.ffn_gate_exps.weight".to_string(),
            file_backed: true,
            mapping_index: Some(0),
            mapping_size: 1000,
            offset: 200,
            size: 400,
            page_size: 64,
            page_start: 192,
            page_end: 640,
            mapping_id: Some(7),
            mapping_generation: Some(3),
            file_path: Some("/tmp/model.gguf".to_string()),
            file_size: Some(1000),
        }];
        let error = expert_byte_ranges(&model, &mappings, 3, &[0]).unwrap_err();
        assert!(error.contains("ne[2]"));
        assert!(error.contains("unsupported"));
    }

    #[test]
    fn expert_policy_handles_empty_trace() {
        let mut aggregate = policy_aggregate();
        aggregate.layers.clear();
        let policy = plan_expert_residency(&aggregate, 64);
        assert_eq!(policy.unique_experts, 0);
        assert!(policy.hot_experts.is_empty());
        assert_eq!(policy.total_selections, 0);
        assert!(!policy.executable);
    }
}
