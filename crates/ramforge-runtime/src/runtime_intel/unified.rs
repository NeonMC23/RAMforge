//! Cross-campaign decision surface: one explainable plan for admission,
//! residency and I/O readiness.

use serde::{Deserialize, Serialize};

use super::io::{
    plan_io_pipeline, IoObjective, IoPipelinePlan, ModelWorkingSet, ResidencyStrategy,
    StorageDescriptor,
};
use super::residency::{
    CapabilityMatrix, ResidencyObjective, ResidencyPlan, ResidencyPlanner, TierState,
};
use super::scheduler::{AdmissionSnapshot, BatchPlan, DualAdmission, Scheduler};

pub const UNIFIED_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnifiedPlan {
    pub schema_version: u32,
    pub batch: Option<BatchPlan>,
    pub admission: AdmissionSnapshot,
    pub residency: ResidencyPlan,
    pub io: Option<IoPipelinePlan>,
    pub quality_ready: bool,
    /// R10.7 first-class optimization arbitration result. `None` when the
    /// caller did not supply optimization proposals.
    #[serde(default)]
    pub optimization: Option<super::optimization::OptimizationArbitration>,
    pub explanations: Vec<String>,
    pub limitations: Vec<String>,
}

pub struct UnifiedPlanner {
    capabilities: CapabilityMatrix,
}

impl UnifiedPlanner {
    pub fn new(capabilities: CapabilityMatrix) -> Self {
        Self { capabilities }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn plan(
        &self,
        scheduler: &mut Scheduler,
        admission: &mut DualAdmission,
        resources: &[super::residency::ResourceDescriptor],
        tiers: &[TierState],
        working_set: &ModelWorkingSet,
        storage: Option<&StorageDescriptor>,
        residency_objective: ResidencyObjective,
        io_objective: IoObjective,
        selected_strategy: ResidencyStrategy,
        chunk_bytes: u64,
        queue_depth: u32,
        now_ms: u64,
        quality_ready: bool,
    ) -> Result<UnifiedPlan, String> {
        let residency = ResidencyPlanner::new(self.capabilities.clone()).plan(
            resources,
            tiers,
            residency_objective,
        );
        if !residency.feasible {
            return Ok(UnifiedPlan {
                schema_version: UNIFIED_SCHEMA_VERSION,
                batch: None,
                admission: admission.snapshot(),
                residency,
                io: None,
                quality_ready,
                optimization: None,
                explanations: vec![
                    "residency projection is infeasible under the supplied host/VRAM budgets"
                        .to_string(),
                ],
                limitations: vec![
                    "no batch was admitted because the projected residency exceeds capacity"
                        .to_string(),
                ],
            });
        }
        if !quality_ready {
            return Ok(UnifiedPlan {
                schema_version: UNIFIED_SCHEMA_VERSION,
                batch: None,
                admission: admission.snapshot(),
                residency,
                io: None,
                quality_ready,
                optimization: None,
                explanations: vec![
                    "quality gate is not satisfied; no batch was admitted".to_string()
                ],
                limitations: vec![
                    "R6.1 reduced-precision quality evidence must pass before execution"
                        .to_string(),
                ],
            });
        }
        let batch = scheduler.form_batch(now_ms, admission);
        let io = match storage {
            Some(storage) => Some(plan_io_pipeline(
                selected_strategy,
                io_objective,
                storage.clone(),
                working_set,
                chunk_bytes,
                queue_depth,
            )?),
            None => None,
        };
        let mut explanations = vec![format!(
            "unified plan evaluated {} resource(s) and {} tier(s)",
            resources.len(),
            tiers.len()
        )];
        if let Some(batch) = &batch {
            explanations.extend(batch.explanation.clone());
        } else {
            explanations.push(
                "no request was selected; queue, policy or admission constraints deferred work"
                    .to_string(),
            );
        }
        explanations.extend(residency.explanations.clone());
        if let Some(io) = &io {
            explanations.extend(io.explanations.clone());
        }
        let mut limitations = residency.limitations.clone();
        if let Some(io) = &io {
            limitations.extend(io.limitations.clone());
        }
        limitations.push(
            "admission uses supplied host/VRAM estimates; native allocation remains authoritative"
                .to_string(),
        );
        Ok(UnifiedPlan {
            schema_version: UNIFIED_SCHEMA_VERSION,
            batch,
            admission: admission.snapshot(),
            residency,
            io,
            quality_ready,
            optimization: None,
            explanations,
            limitations,
        })
    }
}

impl UnifiedPlanner {
    /// First-class R10.7 optimization arbitration at a safe boundary.
    ///
    /// This is a GEP decision, not an executor: it selects or rejects a
    /// proposal and records feasibility, conflicts and abstention. A selected
    /// proposal is still not an applied configuration.
    pub fn arbitrate_optimization(
        &self,
        proposals: &[super::optimization::OptimizationProposal],
        snapshot: &super::optimization::OptimizationArbitrationSnapshot,
    ) -> super::optimization::OptimizationArbitration {
        super::optimization::arbitrate_optimization_proposals(proposals, snapshot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_intel::io::{
        LayerWorkingSet, ModelWorkingSet, StorageClass, StorageDescriptor,
    };
    use crate::runtime_intel::residency::{
        MemoryTier, ResidencyPlanner, ResidencyState, ResourceDescriptor, ResourceKind, TierState,
    };
    use crate::runtime_intel::scheduler::{
        DualBudgetLimits, RequestSpec, SamplingSpec, SchedulerConfig, SchedulerPolicy,
    };

    fn request(id: u64) -> RequestSpec {
        RequestSpec {
            request_id: id,
            prompt: "p".to_string(),
            prompt_tokens: 8,
            max_tokens: 4,
            priority: 1,
            deadline_ms: None,
            sampling: SamplingSpec::greedy(id),
            stop_tokens: Vec::new(),
            estimated_host_bytes: 1024,
            estimated_vram_bytes: 0,
        }
    }

    fn working_set() -> ModelWorkingSet {
        ModelWorkingSet {
            model_path: "m".to_string(),
            model_bytes: 1 << 20,
            tensor_payload_bytes: 1 << 20,
            persistent_bytes: 1 << 16,
            layers: vec![LayerWorkingSet {
                layer: 0,
                tensor_bytes: 1 << 16,
                tensor_count: 4,
            }],
            kv_bytes: 1 << 15,
            scratch_bytes: 1 << 14,
            total_required_bytes: (1 << 20) + (1 << 15),
            notes: Vec::new(),
        }
    }

    fn resources() -> Vec<ResourceDescriptor> {
        vec![ResourceDescriptor {
            id: "kv0".to_string(),
            kind: ResourceKind::KvSequence,
            model_fingerprint: Some("m".to_string()),
            bytes: 1 << 15,
            current_tier: MemoryTier::HostRam,
            allowed_tiers: vec![MemoryTier::HostRam],
            state: ResidencyState::Resident,
            priority: 10,
            access_count: 2,
            last_access_ms: Some(0),
            estimated_transfer_ns: None,
            estimated_reload_ns: None,
            immutable: false,
            pinned: false,
            active_requests: 1,
            reconstructable: false,
            dependencies: Vec::new(),
            provenance: "test".to_string(),
        }]
    }

    fn tiers() -> Vec<TierState> {
        vec![
            TierState {
                tier: MemoryTier::HostRam,
                capacity_bytes: Some(1 << 30),
                free_bytes: Some(1 << 30),
                reserved_bytes: 0,
                pressure_bps: Some(100),
                measured_read_bytes_per_second: None,
                measured_write_bytes_per_second: None,
            },
            TierState {
                tier: MemoryTier::Vram,
                capacity_bytes: Some(1 << 30),
                free_bytes: Some(1 << 30),
                reserved_bytes: 0,
                pressure_bps: Some(100),
                measured_read_bytes_per_second: None,
                measured_write_bytes_per_second: None,
            },
        ]
    }

    fn storage() -> StorageDescriptor {
        StorageDescriptor {
            path: "m".to_string(),
            filesystem: None,
            class: StorageClass::Nvme,
            capacity_bytes: None,
            available_bytes: None,
            measured_read_bytes_per_second: Some(1_000_000_000),
            measured_write_bytes_per_second: None,
            measured_latency_ns: None,
            queue_depth: Some(4),
            confidence_bps: 5000,
        }
    }

    #[test]
    fn quality_failure_blocks_batch() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default()).unwrap();
        scheduler.submit(request(1), 0).unwrap();
        let mut admission = DualAdmission::new(DualBudgetLimits::new(Some(1 << 30), Some(0)));
        let planner = UnifiedPlanner::new(CapabilityMatrix::pinned());
        let plan = planner
            .plan(
                &mut scheduler,
                &mut admission,
                &resources(),
                &tiers(),
                &working_set(),
                Some(&storage()),
                ResidencyObjective::MinLatency,
                IoObjective::Balanced,
                ResidencyStrategy::MmapDemandPaging,
                4096,
                4,
                0,
                false,
            )
            .unwrap();
        assert!(plan.batch.is_none());
        assert!(!plan.quality_ready);
        assert_eq!(plan.admission.active_sequences, 0);
    }

    #[test]
    fn infeasible_residency_blocks_batch() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default()).unwrap();
        scheduler.submit(request(1), 0).unwrap();
        let mut admission = DualAdmission::new(DualBudgetLimits::new(Some(1 << 30), Some(0)));
        let mut constrained = tiers();
        constrained[0].capacity_bytes = Some(1);
        constrained[0].free_bytes = Some(1);
        let planner = UnifiedPlanner::new(CapabilityMatrix::pinned());
        let plan = planner
            .plan(
                &mut scheduler,
                &mut admission,
                &resources(),
                &constrained,
                &working_set(),
                Some(&storage()),
                ResidencyObjective::MaxFeasibility,
                IoObjective::Balanced,
                ResidencyStrategy::MmapDemandPaging,
                4096,
                4,
                0,
                true,
            )
            .unwrap();
        assert!(plan.batch.is_none());
        assert!(!plan.residency.feasible);
        assert_eq!(plan.admission.active_sequences, 0);
    }

    #[test]
    fn unified_plan_connects_batch_residency_and_io() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            policy: SchedulerPolicy::Balanced,
            max_batch_requests: 2,
            ..SchedulerConfig::default()
        })
        .unwrap();
        scheduler.submit(request(1), 0).unwrap();
        let mut admission =
            DualAdmission::new(DualBudgetLimits::new(Some(1 << 30), Some(0)).with_headroom(0, 0));
        let planner = UnifiedPlanner::new(CapabilityMatrix::pinned());
        let plan = planner
            .plan(
                &mut scheduler,
                &mut admission,
                &resources(),
                &tiers(),
                &working_set(),
                Some(&storage()),
                ResidencyObjective::MinLatency,
                IoObjective::Balanced,
                ResidencyStrategy::MmapDemandPaging,
                4096,
                4,
                0,
                true,
            )
            .unwrap();
        assert!(plan.batch.is_some());
        assert!(plan.io.is_some());
        assert_eq!(plan.admission.active_sequences, 1);
        assert!(!plan.residency.decisions.is_empty());
        let _ = ResidencyPlanner::new(CapabilityMatrix::pinned());
    }
}
