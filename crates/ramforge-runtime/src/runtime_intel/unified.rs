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
    #[test]
    fn supervision_arbitration_respects_fairness_and_budget() {
        let planner = UnifiedPlanner::new(CapabilityMatrix::pinned());
        let proposals = vec![
            SupervisionProposal {
                workload_id: "low".to_string(),
                priority: 0,
                weight: 1,
                served_tokens: 100,
                estimated_host_bytes: 1_000,
                estimated_vram_bytes: 0,
                quality_ready: true,
            },
            SupervisionProposal {
                workload_id: "high".to_string(),
                priority: 0,
                weight: 4,
                served_tokens: 100,
                estimated_host_bytes: 1_000,
                estimated_vram_bytes: 0,
                quality_ready: true,
            },
        ];
        let snapshot = SupervisionSnapshot {
            host_budget_bytes: 10_000,
            host_used_bytes: 0,
            vram_budget_bytes: 0,
            vram_used_bytes: 0,
            max_active: 1,
            active: 0,
            safe_boundary: true,
            rollback_pending: false,
        };
        let arbitration = planner.arbitrate_supervision(&proposals, &snapshot);
        assert_eq!(arbitration.selected, vec!["high".to_string()]);
        let mut pending = snapshot.clone();
        pending.rollback_pending = true;
        let arbitration = planner.arbitrate_supervision(&proposals, &pending);
        assert!(arbitration.abstained);
        assert!(arbitration.selected.is_empty());
        assert!(arbitration.committed_operations_unchanged);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SupervisionVerdict {
    Admit,
    Defer,
    Reject,
    Abstain,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupervisionProposal {
    pub workload_id: String,
    pub priority: u8,
    pub weight: u32,
    pub served_tokens: u64,
    pub estimated_host_bytes: u64,
    pub estimated_vram_bytes: u64,
    pub quality_ready: bool,
}

impl SupervisionProposal {
    pub fn fair_score(&self) -> u128 {
        u128::from(self.served_tokens) / u128::from(self.weight.max(1))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupervisionSnapshot {
    pub host_budget_bytes: u64,
    pub host_used_bytes: u64,
    pub vram_budget_bytes: u64,
    pub vram_used_bytes: u64,
    pub max_active: usize,
    pub active: usize,
    pub safe_boundary: bool,
    pub rollback_pending: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupervisionDecision {
    pub workload_id: String,
    pub verdict: SupervisionVerdict,
    pub reason: String,
    pub fair_score: u128,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupervisionArbitration {
    pub schema_version: u32,
    pub arbitration_id: String,
    pub selected: Vec<String>,
    pub decisions: Vec<SupervisionDecision>,
    pub feasible: bool,
    pub abstained: bool,
    pub explanation: String,
    pub planning_ns: u64,
    pub committed_operations_unchanged: bool,
}

impl UnifiedPlanner {
    /// GEP arbitration for workload admission at a supervisor safe boundary.
    /// It selects at most the available slots and feasible resource budget; it
    /// does not execute the workloads.
    pub fn arbitrate_supervision(
        &self,
        proposals: &[SupervisionProposal],
        snapshot: &SupervisionSnapshot,
    ) -> SupervisionArbitration {
        let started = std::time::Instant::now();
        let arbitration_id = format!(
            "supervision-arb-{}",
            crate::profiling::now_unix_ms().unwrap_or(0)
        );
        if !snapshot.safe_boundary || snapshot.rollback_pending {
            let reason = if snapshot.rollback_pending {
                "rollback is pending"
            } else {
                "not at a safe supervision boundary"
            };
            return SupervisionArbitration {
                schema_version: UNIFIED_SCHEMA_VERSION,
                arbitration_id,
                selected: Vec::new(),
                decisions: proposals
                    .iter()
                    .map(|proposal| SupervisionDecision {
                        workload_id: proposal.workload_id.clone(),
                        verdict: SupervisionVerdict::Abstain,
                        reason: reason.to_string(),
                        fair_score: proposal.fair_score(),
                    })
                    .collect(),
                feasible: false,
                abstained: true,
                explanation: reason.to_string(),
                planning_ns: started.elapsed().as_nanos() as u64,
                committed_operations_unchanged: true,
            };
        }
        let mut ordered = proposals.to_vec();
        ordered.sort_by(|left, right| {
            left.fair_score()
                .cmp(&right.fair_score())
                .then_with(|| right.priority.cmp(&left.priority))
                .then_with(|| left.workload_id.cmp(&right.workload_id))
        });
        let mut slots = snapshot.max_active.saturating_sub(snapshot.active);
        let mut used_host = snapshot.host_used_bytes;
        let mut used_vram = snapshot.vram_used_bytes;
        let mut selected = Vec::new();
        let mut decisions = Vec::new();
        for proposal in ordered {
            let fair_score = proposal.fair_score();
            let workload_id = proposal.workload_id.clone();
            if !proposal.quality_ready {
                decisions.push(SupervisionDecision {
                    workload_id,
                    verdict: SupervisionVerdict::Reject,
                    reason: "quality evidence is not ready".to_string(),
                    fair_score,
                });
                continue;
            }
            let host_ok = used_host.saturating_add(proposal.estimated_host_bytes)
                <= snapshot.host_budget_bytes;
            let vram_ok = used_vram.saturating_add(proposal.estimated_vram_bytes)
                <= snapshot.vram_budget_bytes;
            if slots > 0 && host_ok && vram_ok {
                used_host = used_host.saturating_add(proposal.estimated_host_bytes);
                used_vram = used_vram.saturating_add(proposal.estimated_vram_bytes);
                slots = slots.saturating_sub(1);
                selected.push(workload_id.clone());
                decisions.push(SupervisionDecision {
                    workload_id,
                    verdict: SupervisionVerdict::Admit,
                    reason: "fits current slots and resource budget".to_string(),
                    fair_score,
                });
            } else {
                decisions.push(SupervisionDecision {
                    workload_id,
                    verdict: SupervisionVerdict::Defer,
                    reason: if slots == 0 {
                        "no active workload slot available".to_string()
                    } else {
                        "resource budget would be exceeded".to_string()
                    },
                    fair_score,
                });
            }
        }
        let feasible = !decisions.is_empty();
        let abstained = selected.is_empty() && feasible;
        let explanation = if selected.is_empty() {
            "no workload was admitted at this supervision boundary".to_string()
        } else {
            format!(
                "admitted {} workload(s) at the supervision boundary",
                selected.len()
            )
        };
        SupervisionArbitration {
            schema_version: UNIFIED_SCHEMA_VERSION,
            arbitration_id,
            selected,
            decisions,
            feasible,
            abstained,
            explanation,
            planning_ns: started.elapsed().as_nanos() as u64,
            committed_operations_unchanged: true,
        }
    }


}
