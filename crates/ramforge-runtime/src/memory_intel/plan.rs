//! Residency capabilities and explainable memory placement planning.

use super::types::{
    Capability, MemoryConstraints, MemoryObjective, MemoryPlan, PlacementCandidate,
    PredictedPerformance, ResidencyCapability, ResidencyOperation, MEMORY_INTEL_SCHEMA_VERSION,
};

pub fn residency_capabilities() -> Vec<ResidencyCapability> {
    vec![
        ResidencyCapability {
            operation: ResidencyOperation::GpuLayerPlacement,
            capability: Capability::Supported,
            requires_restart: true,
            note: "GPU layer count is selected at model load; changing it requires a reload"
                .to_string(),
        },
        ResidencyCapability {
            operation: ResidencyOperation::MultiDeviceLayerSplit,
            capability: Capability::Restricted,
            requires_restart: true,
            note: "layer split is supported; tensor split depends on backend and model".to_string(),
        },
        ResidencyCapability {
            operation: ResidencyOperation::KvOffload,
            capability: Capability::Supported,
            requires_restart: true,
            note: "KQV/op offload is resolved when the context is created".to_string(),
        },
        ResidencyCapability {
            operation: ResidencyOperation::PagePrefetch,
            capability: Capability::Supported,
            requires_restart: false,
            note: "forgeCORE exposes bounded tensor page prefetch".to_string(),
        },
        ResidencyCapability {
            operation: ResidencyOperation::PageRelease,
            capability: Capability::Supported,
            requires_restart: false,
            note: "forgeCORE can release clean file-backed tensor pages; the OS may re-fault"
                .to_string(),
        },
        ResidencyCapability {
            operation: ResidencyOperation::HostPinnedStaging,
            capability: Capability::Supported,
            requires_restart: false,
            note: "host staging and pinned pools exist in the execution path".to_string(),
        },
        ResidencyCapability {
            operation: ResidencyOperation::TensorTransferBenchmark,
            capability: Capability::Supported,
            requires_restart: false,
            note: "forgeCORE Tensor upload/download/readback supports measured H2D/D2H transfers"
                .to_string(),
        },
        ResidencyCapability {
            operation: ResidencyOperation::StorageBackedMmap,
            capability: Capability::Supported,
            requires_restart: true,
            note: "GGUF can be memory-mapped; mapped pages are not guaranteed resident".to_string(),
        },
        ResidencyCapability {
            operation: ResidencyOperation::DynamicWeightMove,
            capability: Capability::Unsupported,
            requires_restart: true,
            note: "no safe tensor/layer relocation API exists at the pinned revision".to_string(),
        },
        ResidencyCapability {
            operation: ResidencyOperation::DynamicKvMove,
            capability: Capability::Unsupported,
            requires_restart: true,
            note: "KV placement is fixed at context creation; no supported relocation API"
                .to_string(),
        },
        ResidencyCapability {
            operation: ResidencyOperation::ExpertGranularMove,
            capability: Capability::Unsupported,
            requires_restart: false,
            note: "native page operations are tensor-granular; routing is known after top-k"
                .to_string(),
        },
    ]
}

fn estimate_total(candidate: &PlacementCandidate) -> u64 {
    candidate
        .estimate
        .host_required_bytes
        .saturating_add(candidate.estimate.vram_required_bytes)
}

fn evaluate(
    candidate: &mut PlacementCandidate,
    constraints: &MemoryConstraints,
    hardware_fingerprint: &str,
) {
    let _ = hardware_fingerprint;
    if let Some(max) = constraints.max_ram_bytes {
        if candidate.estimate.host_required_bytes > max {
            candidate.feasible = false;
            candidate.rejection_reasons.push(format!(
                "host requirement {} exceeds limit {}",
                candidate.estimate.host_required_bytes, max
            ));
        }
    }
    if let Some(max) = constraints.max_vram_bytes {
        if candidate.estimate.vram_required_bytes > max {
            candidate.feasible = false;
            candidate.rejection_reasons.push(format!(
                "VRAM requirement {} exceeds limit {}",
                candidate.estimate.vram_required_bytes, max
            ));
        }
    }
    if let Some(max) = constraints.max_context_tokens {
        if candidate.context_tokens > max {
            candidate.feasible = false;
            candidate.rejection_reasons.push(format!(
                "context {} exceeds limit {}",
                candidate.context_tokens, max
            ));
        }
    }
}

fn score(candidate: &PlacementCandidate, objective: MemoryObjective) -> Option<f64> {
    let predicted = candidate.predicted.as_ref();
    match objective {
        MemoryObjective::MaxThroughput => predicted.and_then(|p| p.decode_tokens_per_second),
        MemoryObjective::MinTtft => predicted
            .and_then(|p| p.time_to_first_token_ns)
            .map(|value| -(value as f64)),
        MemoryObjective::MinMemory => Some(-(estimate_total(candidate) as f64)),
        MemoryObjective::MaxContext => Some(candidate.context_tokens as f64),
        MemoryObjective::Balanced => {
            let memory = estimate_total(candidate) as f64;
            let throughput = predicted.and_then(|p| p.decode_tokens_per_second);
            match throughput {
                Some(tps) => Some(tps / 100.0 - memory / 1e10),
                None => Some(-memory),
            }
        }
        MemoryObjective::UserConstrained => predicted
            .and_then(|p| p.decode_tokens_per_second)
            .or(Some(-(estimate_total(candidate) as f64))),
    }
}

/// Rank placement candidates and produce an explainable plan. This never
/// applies the plan.
pub fn plan_memory(
    model_fingerprint: Option<String>,
    hardware_fingerprint: &str,
    mut candidates: Vec<PlacementCandidate>,
    constraints: &MemoryConstraints,
) -> MemoryPlan {
    for candidate in &mut candidates {
        evaluate(candidate, constraints, hardware_fingerprint);
    }
    let mut feasible: Vec<usize> = candidates
        .iter()
        .enumerate()
        .filter(|(_, candidate)| candidate.feasible)
        .map(|(index, _)| index)
        .collect();
    feasible.sort_by(|left, right| {
        let left_score = score(&candidates[*left], constraints.objective);
        let right_score = score(&candidates[*right], constraints.objective);
        match (left_score, right_score) {
            (Some(left_score), Some(right_score)) => {
                right_score.total_cmp(&left_score).then_with(|| {
                    candidates[*left]
                        .predicted
                        .as_ref()
                        .map(|p| p.confidence_bps)
                        .unwrap_or(0)
                        .cmp(
                            &candidates[*right]
                                .predicted
                                .as_ref()
                                .map(|p| p.confidence_bps)
                                .unwrap_or(0),
                        )
                })
            }
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => std::cmp::Ordering::Equal,
        }
        .then_with(|| candidates[*left].id.cmp(&candidates[*right].id))
    });

    let selected = feasible.first().map(|index| candidates[*index].id.clone());
    let alternatives = feasible
        .iter()
        .skip(1)
        .map(|index| candidates[*index].id.clone())
        .collect::<Vec<_>>();
    let capabilities = residency_capabilities();
    let unsupported_operations: Vec<String> = capabilities
        .iter()
        .filter(|capability| capability.capability == Capability::Unsupported)
        .map(|capability| capability.operation.label().to_string())
        .collect();
    let mut explanations = Vec::new();
    if let Some(selected) = &selected {
        let candidate = candidates
            .iter()
            .find(|candidate| &candidate.id == selected)
            .expect("selected candidate exists");
        explanations.push(format!(
            "selected {} for {} with estimated host={} bytes vram={} bytes",
            selected,
            constraints.objective.label(),
            candidate.estimate.host_required_bytes,
            candidate.estimate.vram_required_bytes
        ));
        if candidate.predicted.is_none() {
            explanations.push(
                "no compatible measured performance evidence; selection is feasibility/memory based, not a measured speed claim"
                    .to_string(),
            );
        }
        explanations.extend(candidate.explanation.clone());
        for other in &candidates {
            if !other.feasible {
                explanations.push(format!(
                    "{} rejected: {}",
                    other.id,
                    other.rejection_reasons.join("; ")
                ));
            }
        }
    } else {
        explanations.push("no candidate satisfies the hard memory constraints".to_string());
    }
    let confidence = selected
        .as_ref()
        .and_then(|id| candidates.iter().find(|candidate| &candidate.id == id))
        .map(|candidate| {
            candidate
                .predicted
                .as_ref()
                .map(|prediction| prediction.confidence_bps)
                .unwrap_or(candidate.estimate.confidence_bps)
        })
        .unwrap_or(0);
    let calibration_recommendation = if selected.is_none() {
        Some("no feasible placement; reduce context/GPU layers or calibrate memory".to_string())
    } else if selected
        .as_ref()
        .and_then(|id| candidates.iter().find(|candidate| &candidate.id == id))
        .is_some_and(|candidate| candidate.predicted.is_none())
    {
        Some("performance evidence is missing; calibrate the selected placement".to_string())
    } else {
        None
    };
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in format!(
        "{:?}|{}|{}|{:?}|{:?}|{:?}",
        model_fingerprint,
        hardware_fingerprint,
        constraints.objective.label(),
        constraints.max_ram_bytes,
        constraints.max_vram_bytes,
        constraints.max_context_tokens
    )
    .as_bytes()
    {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    MemoryPlan {
        schema_version: MEMORY_INTEL_SCHEMA_VERSION,
        plan_id: format!("mplan-{hash:016x}"),
        model_fingerprint,
        hardware_fingerprint: hardware_fingerprint.to_string(),
        constraints: constraints.clone(),
        candidates,
        selected,
        alternatives,
        capabilities,
        explanations,
        unsupported_operations,
        calibration_recommendation,
        confidence_bps: confidence,
        created_at_unix_ms: crate::profiling::now_unix_ms(),
        limitations: vec![
            "plan is advisory; it does not apply placement".to_string(),
            "host/VRAM estimates are not measured allocations".to_string(),
            "compute buffer estimate is not a native allocation".to_string(),
        ],
    }
}

pub fn prediction(
    decode_tokens_per_second: Option<f64>,
    time_to_first_token_ns: Option<u64>,
    confidence_bps: u16,
    evidence_count: u32,
    basis: impl Into<String>,
) -> PredictedPerformance {
    PredictedPerformance {
        decode_tokens_per_second,
        time_to_first_token_ns,
        confidence_bps,
        evidence_count,
        basis: basis.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory_intel::types::MemoryEstimate;

    fn estimate(host: u64, vram: u64) -> MemoryEstimate {
        MemoryEstimate {
            schema_version: 1,
            model_fingerprint: Some("m".to_string()),
            context_tokens: 256,
            batch_tokens: 64,
            sequences: 1,
            kv_type_k: "f16".to_string(),
            kv_type_v: "f16".to_string(),
            gpu_layers: 0,
            total_layers: 10,
            weights_bytes: host,
            kv_cache_bytes: 0,
            compute_bytes: 0,
            runtime_overhead_bytes: 0,
            repack_overhead_bytes: 0,
            staging_bytes: 0,
            host_required_bytes: host,
            vram_required_bytes: vram,
            per_layer_weight_bytes: host / 10,
            confidence_bps: 7_000,
            assumptions: Vec::new(),
            unknowns: Vec::new(),
        }
    }

    fn candidate(id: &str, host: u64, vram: u64) -> PlacementCandidate {
        PlacementCandidate {
            id: id.to_string(),
            gpu_layers: 0,
            context_tokens: 256,
            kv_type_k: "f16".to_string(),
            kv_type_v: "f16".to_string(),
            estimate: estimate(host, vram),
            feasible: true,
            rejection_reasons: Vec::new(),
            predicted: None,
            residency: crate::memory_intel::types::ResidencyState::HostResident,
            explanation: Vec::new(),
        }
    }

    #[test]
    fn min_memory_selects_smaller_placement() {
        let plan = plan_memory(
            Some("m".to_string()),
            "hw",
            vec![candidate("big", 1_000, 500), candidate("small", 400, 100)],
            &MemoryConstraints {
                objective: MemoryObjective::MinMemory,
                ..MemoryConstraints::default()
            },
        );
        assert_eq!(plan.selected.as_deref(), Some("small"));
    }

    #[test]
    fn budget_rejects_candidate() {
        let plan = plan_memory(
            Some("m".to_string()),
            "hw",
            vec![candidate("big", 1_000, 500)],
            &MemoryConstraints {
                max_ram_bytes: Some(100),
                ..MemoryConstraints::default()
            },
        );
        assert!(plan.selected.is_none());
        assert!(!plan.candidates[0].feasible);
    }

    #[test]
    fn unsupported_dynamic_operations_are_reported() {
        let capabilities = residency_capabilities();
        assert!(capabilities.iter().any(|capability| {
            capability.operation == ResidencyOperation::DynamicWeightMove
                && capability.capability == Capability::Unsupported
        }));
        assert!(capabilities.iter().any(|capability| {
            capability.operation == ResidencyOperation::ExpertGranularMove
                && capability.capability == Capability::Unsupported
        }));
    }

    #[test]
    fn no_evidence_plan_is_not_a_speed_claim() {
        let plan = plan_memory(
            Some("m".to_string()),
            "hw",
            vec![candidate("a", 100, 100)],
            &MemoryConstraints::default(),
        );
        assert!(plan.selected.is_some());
        assert!(plan.calibration_recommendation.is_some());
    }
}
