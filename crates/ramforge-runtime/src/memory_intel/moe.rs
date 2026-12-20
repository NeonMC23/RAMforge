//! MoE working-set intelligence built on existing layout/routing analysis.
//!
//! This is advisory. Expert-granular movement is not executable at the pinned
//! native revision; the existing `plan_expert_residency` blocker is preserved.

use serde::{Deserialize, Serialize};

use ramforge_core::GgufModel;

use crate::moe_routing::{
    expert_layout, plan_expert_residency, ExpertLayout, HotExpert, RoutingAggregate,
};

pub const MOE_MEMORY_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoeLayerMemory {
    pub layer: u32,
    pub experts: u64,
    pub experts_used: Option<u64>,
    pub routed_bytes: u64,
    pub per_expert_bytes: Option<u64>,
    pub shared_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoeWorkingSet {
    pub schema_version: u32,
    pub architecture: Option<String>,
    pub expert_count: Option<u64>,
    pub expert_used_count: Option<u64>,
    pub layer_count: u32,
    pub total_routed_bytes: u64,
    pub total_shared_bytes: u64,
    pub per_expert_min_bytes: Option<u64>,
    pub per_expert_max_bytes: Option<u64>,
    pub active_fraction_bps: Option<u32>,
    pub layers: Vec<MoeLayerMemory>,
    pub capacity_slots: u32,
    pub working_set_bytes: Option<u64>,
    pub hot_experts: Vec<HotExpert>,
    pub lru_hit_rate_bps: Option<u32>,
    pub frequency_hit_rate_bps: Option<u32>,
    pub observations: u64,
    pub executable: bool,
    pub blocker: String,
    pub notes: Vec<String>,
    pub limitations: Vec<String>,
}

/// Analyze structural MoE memory and, when routing observations exist, the hot
/// expert working set. Structural values are metadata arithmetic.
pub fn analyze_moe(
    model: &GgufModel,
    aggregate: Option<&RoutingAggregate>,
    capacity_slots: u32,
) -> MoeWorkingSet {
    let layout: ExpertLayout = expert_layout(model);
    let layers: Vec<MoeLayerMemory> = layout
        .layers
        .iter()
        .map(|layer| MoeLayerMemory {
            layer: layer.layer,
            experts: layer.expert_count,
            experts_used: layer.expert_used_count,
            routed_bytes: layer.routed_tensor_bytes,
            per_expert_bytes: layer.per_expert_bytes,
            shared_bytes: layer.shared_expert_bytes,
        })
        .collect();
    let per_expert: Vec<u64> = layers
        .iter()
        .filter_map(|layer| layer.per_expert_bytes)
        .collect();
    let (hot_experts, lru_hit_rate_bps, frequency_hit_rate_bps, observations) =
        if let Some(aggregate) = aggregate {
            let policy = plan_expert_residency(aggregate, capacity_slots);
            (
                policy.hot_experts,
                policy.predicted_lru_hit_rate_bps,
                policy.predicted_frequency_hit_rate_bps,
                aggregate.complete_decode_observations,
            )
        } else {
            (Vec::new(), None, None, 0)
        };
    let working_set_bytes = if hot_experts.is_empty() {
        None
    } else {
        Some(
            hot_experts
                .iter()
                .filter_map(|expert| {
                    layers
                        .iter()
                        .find(|layer| layer.layer == expert.layer)
                        .and_then(|layer| layer.per_expert_bytes)
                        .filter(|bytes| *bytes > 0)
                        .or_else(|| {
                            aggregate.and_then(|aggregate| {
                                aggregate
                                    .layers
                                    .iter()
                                    .find(|layer| layer.layer == expert.layer)
                                    .and_then(|layer| layer.per_expert_bytes)
                            })
                        })
                })
                .fold(0u64, |total, bytes| total.saturating_add(bytes)),
        )
    };
    let active_fraction_bps = layout
        .expert_count
        .filter(|count| *count > 0)
        .zip(layout.expert_used_count)
        .map(|(count, used)| {
            u32::try_from(used.saturating_mul(10_000) / count).unwrap_or(u32::MAX)
        });
    let mut notes = vec![
        "expert bytes are per-layer metadata arithmetic, not native allocation".to_string(),
        "routing observations are decode-only and CPU-observed where available".to_string(),
    ];
    if aggregate.is_none() {
        notes.push("no routing aggregate supplied; hot/cold policy is unavailable".to_string());
    }
    let mut limitations = vec![
        "no expert data is moved, pinned or evicted".to_string(),
        "expert popularity is workload-dependent".to_string(),
    ];
    limitations.extend(layout.limitations.iter().cloned());
    MoeWorkingSet {
        schema_version: MOE_MEMORY_SCHEMA_VERSION,
        architecture: layout.architecture,
        expert_count: layout.expert_count,
        expert_used_count: layout.expert_used_count,
        layer_count: layers.len() as u32,
        total_routed_bytes: layout.total_routed_expert_bytes,
        total_shared_bytes: layout.total_shared_expert_bytes,
        per_expert_min_bytes: per_expert.iter().copied().min(),
        per_expert_max_bytes: per_expert.iter().copied().max(),
        active_fraction_bps,
        layers,
        capacity_slots,
        working_set_bytes,
        hot_experts,
        lru_hit_rate_bps,
        frequency_hit_rate_bps,
        observations,
        executable: false,
        blocker: "the pinned native page API operates on whole tensor indices; routing is observable only after top-k, so expert-granular prefetch or eviction cannot be issued safely"
            .to_string(),
        notes: {
            let mut notes = notes;
            notes.push(layout.note);
            notes
        },
        limitations,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ramforge_core::{GgmlType, MetadataValue, TensorDescriptor};
    use std::collections::BTreeMap;

    fn moe_model() -> GgufModel {
        let mut metadata = BTreeMap::new();
        metadata.insert(
            "general.architecture".to_string(),
            MetadataValue::String("deepseek2".to_string()),
        );
        metadata.insert(
            "deepseek2.expert_count".to_string(),
            MetadataValue::UInt32(8),
        );
        metadata.insert(
            "deepseek2.expert_used_count".to_string(),
            MetadataValue::UInt32(2),
        );
        let mut tensors = Vec::new();
        for layer in 0..2 {
            tensors.push(TensorDescriptor {
                name: format!("blk.{layer}.ffn_gate_exps.weight"),
                dimensions: vec![8, 8, 8],
                ggml_type: GgmlType::F32,
                offset: 0,
                file_offset: 0,
                byte_length: Some(1_600),
                num_elements: 512,
            });
            tensors.push(TensorDescriptor {
                name: format!("blk.{layer}.ffn_up_exps.weight"),
                dimensions: vec![8, 8, 8],
                ggml_type: GgmlType::F32,
                offset: 0,
                file_offset: 0,
                byte_length: Some(1_600),
                num_elements: 512,
            });
        }
        GgufModel {
            path: std::path::PathBuf::from("/tmp/moe.gguf"),
            file_size: 6_400,
            version: 3,
            metadata,
            tensors,
            alignment: 32,
            data_start_offset: 0,
        }
    }

    #[test]
    fn routing_aggregate_produces_working_set_and_hot_experts() {
        use crate::moe_routing::{LayerRoutingReport, RoutingAggregate};
        let aggregate = RoutingAggregate {
            schema_version: 1,
            expert_count: 8,
            expert_used_count: 2,
            total_observations: 4,
            complete_decode_observations: 4,
            partial_observations: 0,
            invalid_indices: 0,
            executions: 2,
            selected_expert_slots: 16,
            unique_experts: 4,
            selection_counts: vec![5, 4, 3, 4, 0, 0, 0, 0],
            layers: vec![LayerRoutingReport {
                layer: 0,
                observations: 4,
                unique_experts: 4,
                selection_counts: vec![5, 4, 3, 4, 0, 0, 0, 0],
                top_experts: vec![(0, 5), (1, 4), (3, 4), (2, 3)],
                consecutive_overlap_bps: Some(5_000),
                mean_reuse_distance: Some(1.5),
                per_expert_bytes: Some(200),
                unique_expert_bytes: Some(800),
                mean_active_bytes_per_token: Some(400),
            }],
            consecutive_overlap_bps: Some(5_000),
            mean_reuse_distance: Some(1.5),
            simulations: Vec::new(),
            prefetch: None,
            notes: Vec::new(),
        };
        let analysis = analyze_moe(&moe_model(), Some(&aggregate), 2);
        assert_eq!(analysis.observations, 4);
        assert!(!analysis.hot_experts.is_empty());
        assert_eq!(analysis.working_set_bytes, Some(800));
        assert!(!analysis.executable);
    }

    #[test]
    fn structural_analysis_reports_expert_bytes() {
        let analysis = analyze_moe(&moe_model(), None, 4);
        assert_eq!(analysis.layer_count, 2);
        assert_eq!(analysis.expert_count, Some(8));
        assert!(analysis.total_routed_bytes > 0);
        assert!(!analysis.executable);
        assert!(analysis.working_set_bytes.is_none());
    }
}
