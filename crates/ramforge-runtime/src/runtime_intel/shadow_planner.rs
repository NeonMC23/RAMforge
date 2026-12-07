//! R10.1 global execution planner in shadow mode.
//!
//! The planner composes bounded proposals from specialized planners, detects
//! cross-domain conflicts, checks aggregate feasibility, compares candidates
//! with explicit objective rules and returns an explainable plan or an
//! abstention. It never applies a plan or performs a native operation.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Instant;

use super::capability_model::{
    CapabilityCheck, CapabilityOperation, CapabilityRegistry, CapabilityScope, CapabilityStatus,
};
use super::proposal::{
    requirement, ActionKind, AutonomyClass, AutonomyPolicy, CapabilityRequirement, PlannerKind,
    PlannerProposal, PredictionRef, ProposalMetrics, ProposalStatus, ProposedAction,
    QualityRequirement, QualityStatus, Reversibility, PROPOSAL_SCHEMA_VERSION,
};
use super::resource_model::{
    aggregate_requirements, check_capacity, AccountingMode, AggregatedRequirements, MemoryDomain,
    ObservationIdentity, ResourceId, ResourceKind, ResourceRequirement, ResourceSnapshot,
    ShadowReservation, ShadowReservationId,
};

pub const SHADOW_PLANNER_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanningObjective {
    MaxThroughput,
    MinTtft,
    MinLatency,
    MinMemory,
    MaxCapacity,
    Balanced,
    QualityConstrained,
}

impl PlanningObjective {
    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().replace('_', "-").as_str() {
            "max-throughput" | "throughput" => Some(Self::MaxThroughput),
            "min-ttft" | "ttft" => Some(Self::MinTtft),
            "min-latency" | "latency" => Some(Self::MinLatency),
            "min-memory" | "memory" => Some(Self::MinMemory),
            "max-capacity" | "capacity" => Some(Self::MaxCapacity),
            "balanced" => Some(Self::Balanced),
            "quality-constrained" | "quality" => Some(Self::QualityConstrained),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::MaxThroughput => "max-throughput",
            Self::MinTtft => "min-ttft",
            Self::MinLatency => "min-latency",
            Self::MinMemory => "min-memory",
            Self::MaxCapacity => "max-capacity",
            Self::Balanced => "balanced",
            Self::QualityConstrained => "quality-constrained",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionMode {
    LegacyCpu,
    ForgeCoreCpu,
    ForgeCoreHybrid,
    ForgeCoreDevice,
}

impl ExecutionMode {
    pub fn backend(self) -> &'static str {
        match self {
            Self::LegacyCpu => "legacy-cpu",
            Self::ForgeCoreCpu | Self::ForgeCoreHybrid | Self::ForgeCoreDevice => "forgecore",
        }
    }

    pub fn device(self, device: Option<&str>) -> Option<String> {
        match self {
            Self::LegacyCpu | Self::ForgeCoreCpu => Some("cpu".to_string()),
            Self::ForgeCoreHybrid | Self::ForgeCoreDevice => device.map(str::to_string),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkloadDescriptor {
    pub schema_version: u32,
    pub workload_id: String,
    pub model_fingerprint: Option<String>,
    pub architecture: Option<String>,
    pub mode: ExecutionMode,
    pub device: Option<String>,
    pub model_bytes: u64,
    pub tensor_payload_bytes: u64,
    pub persistent_bytes: u64,
    pub average_layer_bytes: u64,
    pub largest_layer_bytes: u64,
    pub layer_count: u32,
    /// True when the host plan uses one-layer-at-a-time legacy streaming
    /// rather than requiring every non-offloaded layer to be resident.
    pub host_streaming: bool,
    pub context_tokens: u64,
    pub prompt_tokens: u64,
    pub max_output_tokens: u64,
    pub max_sequences: u32,
    pub kv_bytes_per_sequence: u64,
    pub kv_domain: MemoryDomain,
    pub scratch_bytes: u64,
    pub activation_bytes_per_sequence: u64,
    pub host_budget_bytes: u64,
    pub vram_budget_bytes: u64,
    pub storage_budget_bytes: u64,
    pub objective: PlanningObjective,
    pub policy: AutonomyPolicy,
}

impl WorkloadDescriptor {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != SHADOW_PLANNER_SCHEMA_VERSION {
            return Err(format!(
                "unsupported workload schema {}",
                self.schema_version
            ));
        }
        if self.workload_id.trim().is_empty() {
            return Err("workload id is empty".to_string());
        }
        if self.model_bytes == 0 || self.layer_count == 0 {
            return Err("workload model/layer identity is empty".to_string());
        }
        if self.host_budget_bytes == 0 {
            return Err("workload host budget must be positive".to_string());
        }
        if self.context_tokens == 0 || self.max_output_tokens == 0 {
            return Err("workload context/output must be positive".to_string());
        }
        if self.prompt_tokens > self.context_tokens {
            return Err("workload prompt exceeds context".to_string());
        }
        if self.max_sequences == 0 {
            return Err("workload max sequences must be positive".to_string());
        }
        self.policy.validate()?;
        if self.persistent_bytes > self.tensor_payload_bytes {
            return Err("workload persistent bytes exceed tensor payload".to_string());
        }
        Ok(())
    }

    pub fn backend(&self) -> &'static str {
        self.mode.backend()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanningSnapshot {
    pub schema_version: u32,
    pub captured_at_unix_ms: Option<u64>,
    pub resources: ResourceSnapshot,
    pub capabilities: CapabilityRegistry,
    pub quality: QualityRequirement,
    pub prediction: Option<PredictionRef>,
    pub provenance: Vec<String>,
}

impl PlanningSnapshot {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != SHADOW_PLANNER_SCHEMA_VERSION {
            return Err(format!(
                "unsupported planning snapshot schema {}",
                self.schema_version
            ));
        }
        self.resources.validate()?;
        self.capabilities.validate()?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShadowPlannerConfig {
    pub max_proposals_per_planner: usize,
    pub max_proposals: usize,
    pub max_candidates: usize,
    pub max_diagnostics: usize,
    pub max_planning_ns: u64,
}

impl Default for ShadowPlannerConfig {
    fn default() -> Self {
        Self {
            max_proposals_per_planner: 8,
            max_proposals: 48,
            max_candidates: 64,
            max_diagnostics: 256,
            max_planning_ns: 2_000_000_000,
        }
    }
}

impl ShadowPlannerConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_proposals_per_planner == 0
            || self.max_proposals == 0
            || self.max_candidates == 0
            || self.max_diagnostics == 0
            || self.max_planning_ns == 0
        {
            return Err("shadow planner bounds must be positive".to_string());
        }
        if self.max_candidates > 4096 {
            return Err("shadow planner candidate bound is too large".to_string());
        }
        Ok(())
    }
}

pub struct PlanningContext<'a> {
    pub workload: &'a WorkloadDescriptor,
    pub snapshot: &'a PlanningSnapshot,
    pub config: &'a ShadowPlannerConfig,
}

pub trait SpecializedPlanner {
    fn kind(&self) -> PlannerKind;
    fn propose(&self, ctx: &PlanningContext<'_>) -> Result<Vec<PlannerProposal>, String>;
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlannerDiagnostic {
    pub planner: PlannerKind,
    pub severity: String,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConflictKind {
    ResourceDoubleClaim,
    DomainIncompatibility,
    CapabilityUnsupported,
    CapabilityUnknown,
    QualityFailure,
    QualityUnknown,
    PredictionUnknown,
    BudgetExceeded,
    CapacityUnknown,
    AutonomyForbidden,
    DependencyMissing,
    Exclusion,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateConflict {
    pub kind: ConflictKind,
    pub message: String,
    pub proposals: Vec<String>,
    pub resources: Vec<ResourceId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Feasibility {
    Feasible,
    Infeasible,
    Unknown,
    Incomplete,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CandidateMetrics {
    pub batch_tokens: u64,
    pub sequences: u32,
    pub context_tokens: u64,
    pub gpu_layers: u32,
    pub total_layers: u32,
    pub prefill_tokens: u64,
    pub predicted_decode_tokens_per_second: Option<f64>,
    pub predicted_ttft_ns: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidatePlan {
    pub candidate_id: String,
    pub proposals: Vec<String>,
    #[serde(default)]
    pub actions: Vec<ProposedAction>,
    pub requirements: Vec<ResourceRequirement>,
    pub aggregate: AggregatedRequirements,
    pub reservations: Vec<ShadowReservation>,
    pub conflicts: Vec<CandidateConflict>,
    pub feasibility: Feasibility,
    pub feasibility_reasons: Vec<String>,
    pub metrics: CandidateMetrics,
    pub autonomy: AutonomyClass,
    pub requires_authorization: bool,
    pub quality: QualityRequirement,
    pub confidence_bps: Option<u16>,
    pub explanations: Vec<String>,
    pub limitations: Vec<String>,
}

impl CandidatePlan {
    pub fn total_bytes(&self) -> u64 {
        self.aggregate
            .domains
            .values()
            .map(|usage| usage.total_bytes)
            .fold(0u64, u64::saturating_add)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.candidate_id.trim().is_empty() {
            return Err("candidate id is empty".to_string());
        }
        if self.feasibility == Feasibility::Feasible && !self.conflicts.is_empty() {
            return Err("feasible candidate has conflicts".to_string());
        }
        for action in &self.actions {
            action.validate()?;
        }
        for reservation in &self.reservations {
            reservation.validate()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanningBounds {
    pub max_proposals_per_planner: usize,
    pub max_proposals: usize,
    pub max_candidates: usize,
    pub proposals_seen: usize,
    pub candidates_generated: usize,
    pub candidates_evaluated: usize,
    pub truncated: bool,
    pub complete: bool,
    pub planning_ns: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShadowPlan {
    pub schema_version: u32,
    pub plan_id: String,
    pub workload_id: String,
    pub objective: PlanningObjective,
    pub policy: AutonomyPolicy,
    pub selected: Option<CandidatePlan>,
    pub candidates: Vec<CandidatePlan>,
    pub abstained: bool,
    pub abstention_reason: Option<String>,
    pub diagnostics: Vec<PlannerDiagnostic>,
    pub bounds: PlanningBounds,
    pub observation: ObservationIdentity,
    pub executed: bool,
    pub created_at_unix_ms: Option<u64>,
    pub limitations: Vec<String>,
}

impl ShadowPlan {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != SHADOW_PLANNER_SCHEMA_VERSION {
            return Err(format!(
                "unsupported shadow plan schema {}",
                self.schema_version
            ));
        }
        if self.plan_id.trim().is_empty() || self.workload_id.trim().is_empty() {
            return Err("shadow plan identity is empty".to_string());
        }
        self.policy.validate()?;
        if self.executed {
            return Err("shadow plan must not claim execution".to_string());
        }
        if self.abstained && self.selected.is_some() {
            return Err("abstained shadow plan must not select a candidate".to_string());
        }
        if !self.abstained && self.selected.is_none() {
            return Err("non-abstained shadow plan must select a candidate".to_string());
        }
        if let Some(selected) = &self.selected {
            selected.validate()?;
            if selected.feasibility != Feasibility::Feasible {
                return Err("selected candidate is not feasible".to_string());
            }
            if !self
                .candidates
                .iter()
                .any(|candidate| candidate.candidate_id == selected.candidate_id)
            {
                return Err("selected candidate is not in the candidate list".to_string());
            }
        }
        self.bounds.validate()?;
        self.observation.validate()?;
        for candidate in &self.candidates {
            candidate.validate()?;
        }
        Ok(())
    }

    pub fn selected_candidate(&self) -> Option<&CandidatePlan> {
        self.selected.as_ref()
    }
}

impl PlanningBounds {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_proposals == 0
            || self.max_candidates == 0
            || self.proposals_seen > self.max_proposals.saturating_mul(8)
            || self.candidates_generated > self.max_candidates.saturating_mul(8)
            || self.candidates_evaluated > self.max_candidates.saturating_mul(8)
        {
            return Err("planning bounds are inconsistent".to_string());
        }
        Ok(())
    }
}

pub struct ShadowPlanner {
    planners: Vec<Box<dyn SpecializedPlanner>>,
    config: ShadowPlannerConfig,
}

impl ShadowPlanner {
    pub fn new(
        planners: Vec<Box<dyn SpecializedPlanner>>,
        config: ShadowPlannerConfig,
    ) -> Result<Self, String> {
        config.validate()?;
        Ok(Self { planners, config })
    }

    pub fn config(&self) -> &ShadowPlannerConfig {
        &self.config
    }

    pub fn plan(
        &self,
        workload: &WorkloadDescriptor,
        snapshot: &PlanningSnapshot,
    ) -> Result<ShadowPlan, String> {
        workload.validate()?;
        snapshot.validate()?;
        let started = Instant::now();
        let deadline = started + std::time::Duration::from_nanos(self.config.max_planning_ns);
        let ctx = PlanningContext {
            workload,
            snapshot,
            config: &self.config,
        };
        let mut diagnostics = Vec::new();
        let mut proposal_sets: Vec<Vec<PlannerProposal>> = Vec::new();
        let mut proposals_seen = 0usize;
        let mut truncated = false;
        for planner in &self.planners {
            let kind = planner.kind();
            let mut proposals = match planner.propose(&ctx) {
                Ok(proposals) => proposals,
                Err(error) => {
                    push_diagnostic(
                        &mut diagnostics,
                        &self.config,
                        PlannerDiagnostic {
                            planner: kind,
                            severity: "error".to_string(),
                            message: error,
                        },
                    );
                    Vec::new()
                }
            };
            if proposals.is_empty() {
                proposals.push(abstained_proposal(kind, "planner returned no proposal"));
            }
            if proposals.len() > self.config.max_proposals_per_planner {
                proposals.truncate(self.config.max_proposals_per_planner);
                truncated = true;
                push_diagnostic(
                    &mut diagnostics,
                    &self.config,
                    PlannerDiagnostic {
                        planner: kind,
                        severity: "bounded".to_string(),
                        message: "proposal count was truncated".to_string(),
                    },
                );
            }
            proposals_seen = proposals_seen.saturating_add(proposals.len());
            if proposals_seen > self.config.max_proposals {
                truncated = true;
                push_diagnostic(
                    &mut diagnostics,
                    &self.config,
                    PlannerDiagnostic {
                        planner: kind,
                        severity: "bounded".to_string(),
                        message: "global proposal bound reached".to_string(),
                    },
                );
                break;
            }
            proposal_sets.push(proposals);
            if Instant::now() > deadline {
                truncated = true;
                push_diagnostic(
                    &mut diagnostics,
                    &self.config,
                    PlannerDiagnostic {
                        planner: kind,
                        severity: "bounded".to_string(),
                        message: "planning time bound reached".to_string(),
                    },
                );
                break;
            }
        }

        let mut partials: Vec<Vec<PlannerProposal>> = vec![Vec::new()];
        let mut candidates_generated = 0usize;
        for set in &proposal_sets {
            let mut next = Vec::new();
            'outer: for partial in &partials {
                for proposal in set {
                    if next.len() >= self.config.max_candidates {
                        truncated = true;
                        break 'outer;
                    }
                    let mut combined = partial.clone();
                    combined.push(proposal.clone());
                    next.push(combined);
                    candidates_generated = candidates_generated.saturating_add(1);
                }
            }
            // Deterministic order: proposal ids inside the combination order.
            partials = next;
            if partials.is_empty() {
                break;
            }
            if Instant::now() > deadline {
                truncated = true;
                push_diagnostic(
                    &mut diagnostics,
                    &self.config,
                    PlannerDiagnostic {
                        planner: PlannerKind::Quality,
                        severity: "bounded".to_string(),
                        message: "candidate generation time bound reached".to_string(),
                    },
                );
                break;
            }
        }

        let mut candidates = Vec::new();
        for (index, proposals) in partials.into_iter().enumerate() {
            if index >= self.config.max_candidates {
                truncated = true;
                break;
            }
            candidates.push(evaluate_candidate(
                index,
                proposals,
                workload,
                snapshot,
                &self.config,
            ));
        }
        let candidates_evaluated = candidates.len();
        let selected = select_candidate(&candidates, workload.objective);
        let (abstained, abstention_reason) = match &selected {
            Some(_) => (false, None),
            None => (
                true,
                Some(abstention_reason(
                    &candidates,
                    truncated,
                    workload.policy.strict_unknowns,
                )),
            ),
        };
        let plan_id = format!(
            "shadow-{}-{}",
            fnv1a(&format!(
                "{}:{:?}",
                workload.workload_id, workload.objective
            )),
            candidates.len()
        );
        let observation =
            ObservationIdentity::shadow(workload.workload_id.clone(), plan_id.clone());
        let bounds = PlanningBounds {
            max_proposals_per_planner: self.config.max_proposals_per_planner,
            max_proposals: self.config.max_proposals,
            max_candidates: self.config.max_candidates,
            proposals_seen,
            candidates_generated,
            candidates_evaluated,
            truncated,
            complete: !truncated,
            planning_ns: started.elapsed().as_nanos() as u64,
        };
        let plan = ShadowPlan {
            schema_version: SHADOW_PLANNER_SCHEMA_VERSION,
            plan_id,
            workload_id: workload.workload_id.clone(),
            objective: workload.objective,
            policy: workload.policy.clone(),
            selected,
            candidates,
            abstained,
            abstention_reason,
            diagnostics,
            bounds,
            observation,
            executed: false,
            created_at_unix_ms: crate::profiling::now_unix_ms(),
            limitations: vec![
                "shadow planning only; no reservation, authorization or native operation was applied"
                    .to_string(),
                "objective comparison uses explicit planning metrics, not a measured speed claim"
                    .to_string(),
            ],
        };
        plan.validate()?;
        Ok(plan)
    }
}

fn push_diagnostic(
    diagnostics: &mut Vec<PlannerDiagnostic>,
    config: &ShadowPlannerConfig,
    diagnostic: PlannerDiagnostic,
) {
    if diagnostics.len() < config.max_diagnostics {
        diagnostics.push(diagnostic);
    }
}

fn abstained_proposal(kind: PlannerKind, reason: &str) -> PlannerProposal {
    PlannerProposal {
        schema_version: PROPOSAL_SCHEMA_VERSION,
        proposal_id: format!("{}-abstained", kind.label()),
        planner: kind,
        status: ProposalStatus::Abstained,
        actions: Vec::new(),
        metrics: ProposalMetrics::default(),
        quality: QualityRequirement::not_required(),
        prediction: None,
        confidence_bps: None,
        evidence: Vec::new(),
        assumptions: Vec::new(),
        limitations: vec![reason.to_string()],
        explanation: reason.to_string(),
        created_at_unix_ms: None,
        expires_at_unix_ms: None,
    }
}

fn evaluate_candidate(
    index: usize,
    proposals: Vec<PlannerProposal>,
    workload: &WorkloadDescriptor,
    snapshot: &PlanningSnapshot,
    config: &ShadowPlannerConfig,
) -> CandidatePlan {
    let candidate_id = format!("candidate-{index:04}");
    let proposal_ids: Vec<String> = proposals.iter().map(|p| p.proposal_id.clone()).collect();
    let requirements: Vec<ResourceRequirement> = proposals
        .iter()
        .flat_map(|proposal| proposal.requirements())
        .collect();
    let actions: Vec<ProposedAction> = proposals
        .iter()
        .flat_map(|proposal| proposal.actions.iter().cloned())
        .collect();
    let mut conflicts = Vec::new();
    let mut explanations = Vec::new();
    let mut limitations = Vec::new();
    let aggregate = match aggregate_requirements(&requirements) {
        Ok(aggregate) => aggregate,
        Err(error) => {
            conflicts.push(CandidateConflict {
                kind: ConflictKind::ResourceDoubleClaim,
                message: error,
                proposals: proposal_ids.clone(),
                resources: Vec::new(),
            });
            AggregatedRequirements::default()
        }
    };
    detect_claim_conflicts(&proposals, &mut conflicts);
    detect_exclusions(&proposals, &mut conflicts);
    let capacity = check_capacity(&aggregate, &snapshot.resources);
    for failure in &capacity.failures {
        conflicts.push(CandidateConflict {
            kind: ConflictKind::BudgetExceeded,
            message: failure.clone(),
            proposals: proposal_ids.clone(),
            resources: Vec::new(),
        });
    }
    for unknown in &capacity.unknown {
        conflicts.push(CandidateConflict {
            kind: ConflictKind::CapacityUnknown,
            message: unknown.clone(),
            proposals: proposal_ids.clone(),
            resources: Vec::new(),
        });
    }

    let mut metrics = CandidateMetrics {
        total_layers: workload.layer_count,
        ..CandidateMetrics::default()
    };
    let action_ids: std::collections::BTreeSet<String> = proposals
        .iter()
        .flat_map(|proposal| proposal.action_ids())
        .collect();
    for proposal in &proposals {
        for action in &proposal.actions {
            for dependency in &action.dependencies {
                if !action_ids.contains(dependency) {
                    conflicts.push(CandidateConflict {
                        kind: ConflictKind::DependencyMissing,
                        message: format!(
                            "action {} depends on missing action {}",
                            action.action_id, dependency
                        ),
                        proposals: vec![proposal.proposal_id.clone()],
                        resources: Vec::new(),
                    });
                }
            }
        }
    }
    let mut autonomy = AutonomyClass::A;
    let mut requires_authorization = false;
    let mut quality = QualityRequirement::not_required();
    let mut confidence: Option<u16> = Some(10_000);
    for proposal in &proposals {
        metrics.batch_tokens = metrics.batch_tokens.max(proposal.metrics.batch_tokens);
        metrics.sequences = metrics.sequences.max(proposal.metrics.sequences);
        metrics.context_tokens = metrics.context_tokens.max(proposal.metrics.context_tokens);
        metrics.gpu_layers = metrics.gpu_layers.max(proposal.metrics.gpu_layers);
        metrics.prefill_tokens = metrics.prefill_tokens.max(proposal.metrics.prefill_tokens);
        if proposal
            .metrics
            .predicted_decode_tokens_per_second
            .is_some()
        {
            metrics.predicted_decode_tokens_per_second =
                proposal.metrics.predicted_decode_tokens_per_second;
        }
        if proposal.metrics.predicted_ttft_ns.is_some() {
            metrics.predicted_ttft_ns = proposal.metrics.predicted_ttft_ns;
        }
        for action in &proposal.actions {
            autonomy = autonomy.max(action.autonomy);
            if action.autonomy == AutonomyClass::D {
                conflicts.push(CandidateConflict {
                    kind: ConflictKind::AutonomyForbidden,
                    message: format!(
                        "action {} is class D (unsupported/forbidden)",
                        action.action_id
                    ),
                    proposals: vec![proposal.proposal_id.clone()],
                    resources: Vec::new(),
                });
            }
            if action.autonomy == AutonomyClass::C {
                requires_authorization = true;
            }
            if workload.policy.forbidden_actions.contains(&action.kind) {
                conflicts.push(CandidateConflict {
                    kind: ConflictKind::AutonomyForbidden,
                    message: format!(
                        "action {} is forbidden by workload policy",
                        action.action_id
                    ),
                    proposals: vec![proposal.proposal_id.clone()],
                    resources: Vec::new(),
                });
            }
            if !workload.policy.allows(action.kind, action.autonomy) {
                conflicts.push(CandidateConflict {
                    kind: ConflictKind::AutonomyForbidden,
                    message: format!(
                        "autonomy class {} is not allowed for action {}",
                        action.autonomy.label(),
                        action.action_id
                    ),
                    proposals: vec![proposal.proposal_id.clone()],
                    resources: Vec::new(),
                });
            }
        }
        for requirement in proposal.capability_requirements() {
            let check = snapshot
                .capabilities
                .check(requirement.operation, &requirement.scope);
            check_capability(&check, requirement.required, proposal, &mut conflicts);
        }
        if proposal.status == ProposalStatus::Unsupported {
            conflicts.push(CandidateConflict {
                kind: ConflictKind::CapabilityUnsupported,
                message: format!(
                    "planner {} returned an unsupported proposal: {}",
                    proposal.planner.label(),
                    proposal.explanation
                ),
                proposals: vec![proposal.proposal_id.clone()],
                resources: Vec::new(),
            });
        }
        if proposal.status == ProposalStatus::Infeasible {
            conflicts.push(CandidateConflict {
                kind: ConflictKind::DependencyMissing,
                message: format!(
                    "planner {} returned an infeasible proposal: {}",
                    proposal.planner.label(),
                    proposal.explanation
                ),
                proposals: vec![proposal.proposal_id.clone()],
                resources: Vec::new(),
            });
        }
        if proposal.quality.status == QualityStatus::Fail {
            conflicts.push(CandidateConflict {
                kind: ConflictKind::QualityFailure,
                message: format!(
                    "quality gate failed for {}: {}",
                    proposal.planner.label(),
                    proposal.explanation
                ),
                proposals: vec![proposal.proposal_id.clone()],
                resources: Vec::new(),
            });
        }
        if proposal.quality.status == QualityStatus::Unknown && workload.policy.strict_unknowns {
            conflicts.push(CandidateConflict {
                kind: ConflictKind::QualityUnknown,
                message: format!(
                    "quality evidence is unknown for {} under strict policy",
                    proposal.planner.label()
                ),
                proposals: vec![proposal.proposal_id.clone()],
                resources: Vec::new(),
            });
        }
        if proposal.quality.status != QualityStatus::NotRequired {
            quality = proposal.quality.clone();
        }
        confidence = match (confidence, proposal.confidence_bps) {
            (Some(left), Some(right)) => Some(left.min(right)),
            (Some(left), None) => Some(left),
            (None, Some(right)) => Some(right),
            (None, None) => None,
        };
        for limitation in &proposal.limitations {
            limitations.push(format!("{}: {}", proposal.planner.label(), limitation));
        }
        explanations.push(format!(
            "{} proposal {}: {}",
            proposal.planner.label(),
            proposal.proposal_id,
            proposal.explanation
        ));
    }

    if workload.objective == PlanningObjective::MinLatency
        && metrics.predicted_decode_tokens_per_second.is_none()
        && workload.policy.strict_unknowns
    {
        conflicts.push(CandidateConflict {
            kind: ConflictKind::PredictionUnknown,
            message: "min-latency objective lacks compatible decode prediction".to_string(),
            proposals: proposal_ids.clone(),
            resources: Vec::new(),
        });
    }
    if workload.objective == PlanningObjective::QualityConstrained
        && !matches!(
            quality.status,
            QualityStatus::Pass | QualityStatus::NotRequired
        )
    {
        conflicts.push(CandidateConflict {
            kind: ConflictKind::QualityUnknown,
            message: "quality-constrained objective requires passing quality evidence".to_string(),
            proposals: proposal_ids.clone(),
            resources: Vec::new(),
        });
    }
    if let Some(threshold) =
        (workload.policy.min_confidence_bps > 0).then_some(workload.policy.min_confidence_bps)
    {
        if confidence.is_none_or(|value| value < threshold) {
            conflicts.push(CandidateConflict {
                kind: ConflictKind::PredictionUnknown,
                message: format!(
                    "candidate confidence is below the required {} bps",
                    threshold
                ),
                proposals: proposal_ids.clone(),
                resources: Vec::new(),
            });
        }
    }
    let feasibility = if !conflicts.is_empty() {
        if conflicts.iter().any(|conflict| {
            matches!(
                conflict.kind,
                ConflictKind::CapacityUnknown
                    | ConflictKind::CapabilityUnknown
                    | ConflictKind::QualityUnknown
                    | ConflictKind::PredictionUnknown
                    | ConflictKind::DependencyMissing
            )
        }) && !conflicts.iter().any(|conflict| {
            matches!(
                conflict.kind,
                ConflictKind::BudgetExceeded
                    | ConflictKind::CapabilityUnsupported
                    | ConflictKind::QualityFailure
                    | ConflictKind::AutonomyForbidden
                    | ConflictKind::ResourceDoubleClaim
                    | ConflictKind::Exclusion
                    | ConflictKind::DomainIncompatibility
            )
        }) {
            Feasibility::Unknown
        } else {
            Feasibility::Infeasible
        }
    } else if !capacity.unknown.is_empty() {
        Feasibility::Unknown
    } else {
        Feasibility::Feasible
    };
    let mut feasibility_reasons: Vec<String> = conflicts
        .iter()
        .map(|conflict| conflict.message.clone())
        .collect();
    if feasibility_reasons.is_empty() {
        feasibility_reasons.push("all hard constraints passed".to_string());
    }
    let reservations =
        make_shadow_reservations(&candidate_id, &requirements, &mut feasibility_reasons);
    if let Err(error) = validate_planning_quality(&quality, workload, &mut conflicts) {
        feasibility_reasons.push(error);
    }
    if !conflicts.is_empty() && feasibility == Feasibility::Feasible {
        // Quality/conflict checks above may have added a conflict after the
        // first classification.
        return CandidatePlan {
            candidate_id,
            proposals: proposal_ids,
            actions: actions.clone(),
            requirements,
            aggregate,
            reservations,
            feasibility: Feasibility::Infeasible,
            feasibility_reasons,
            metrics,
            autonomy,
            requires_authorization,
            quality,
            confidence_bps: confidence,
            explanations,
            limitations,
            conflicts,
        };
    }
    let _ = config;
    CandidatePlan {
        candidate_id,
        proposals: proposal_ids,
        actions,
        requirements,
        aggregate,
        reservations,
        conflicts,
        feasibility,
        feasibility_reasons,
        metrics,
        autonomy,
        requires_authorization,
        quality,
        confidence_bps: confidence,
        explanations,
        limitations,
    }
}

fn detect_claim_conflicts(proposals: &[PlannerProposal], conflicts: &mut Vec<CandidateConflict>) {
    let mut owners: BTreeMap<ResourceId, (String, AccountingMode, String)> = BTreeMap::new();
    for proposal in proposals {
        for claim in proposal.claims() {
            if let Some((owner, mode, action)) = owners.get(&claim.resource) {
                if *mode == AccountingMode::Exclusive || claim.mode == AccountingMode::Exclusive {
                    conflicts.push(CandidateConflict {
                        kind: ConflictKind::ResourceDoubleClaim,
                        message: format!(
                            "resource {} is claimed exclusively by {} ({}) and {} ({})",
                            claim.resource.label(),
                            owner,
                            action,
                            proposal.proposal_id,
                            claim.reason
                        ),
                        proposals: vec![owner.clone(), proposal.proposal_id.clone()],
                        resources: vec![claim.resource.clone()],
                    });
                }
            } else {
                owners.insert(
                    claim.resource.clone(),
                    (
                        proposal.proposal_id.clone(),
                        claim.mode,
                        claim.reason.clone(),
                    ),
                );
            }
        }
    }
}

fn detect_exclusions(proposals: &[PlannerProposal], conflicts: &mut Vec<CandidateConflict>) {
    let mut actions = Vec::new();
    for proposal in proposals {
        for action in &proposal.actions {
            actions.push((proposal.proposal_id.clone(), action));
        }
    }
    for (index, (proposal_id, action)) in actions.iter().enumerate() {
        for exclusion in &action.exclusions {
            for (other_id, other) in actions.iter().skip(index + 1) {
                if &other.action_id == exclusion || other.kind.label() == exclusion.as_str() {
                    conflicts.push(CandidateConflict {
                        kind: ConflictKind::Exclusion,
                        message: format!(
                            "action {} excludes {}",
                            action.action_id, other.action_id
                        ),
                        proposals: vec![proposal_id.clone(), other_id.clone()],
                        resources: Vec::new(),
                    });
                }
            }
        }
    }
}

fn check_capability(
    check: &CapabilityCheck,
    required: bool,
    proposal: &PlannerProposal,
    conflicts: &mut Vec<CandidateConflict>,
) {
    if !required {
        return;
    }
    match check.status {
        CapabilityStatus::SupportedValidated | CapabilityStatus::SupportedUnvalidated => {}
        CapabilityStatus::PartiallySupported | CapabilityStatus::AdvisoryOnly => {
            conflicts.push(CandidateConflict {
                kind: ConflictKind::CapabilityUnknown,
                message: format!(
                    "capability {} is only {} for {}",
                    check.operation.label(),
                    check.status.label(),
                    proposal.proposal_id
                ),
                proposals: vec![proposal.proposal_id.clone()],
                resources: Vec::new(),
            });
        }
        CapabilityStatus::Unsupported | CapabilityStatus::Unknown => {
            conflicts.push(CandidateConflict {
                kind: if check.status == CapabilityStatus::Unsupported {
                    ConflictKind::CapabilityUnsupported
                } else {
                    ConflictKind::CapabilityUnknown
                },
                message: format!(
                    "capability {} is {} for {}",
                    check.operation.label(),
                    check.status.label(),
                    proposal.proposal_id
                ),
                proposals: vec![proposal.proposal_id.clone()],
                resources: Vec::new(),
            });
        }
    }
}

fn validate_planning_quality(
    quality: &QualityRequirement,
    workload: &WorkloadDescriptor,
    conflicts: &mut Vec<CandidateConflict>,
) -> Result<(), String> {
    if quality.status == QualityStatus::Fail {
        return Err("quality gate is failed".to_string());
    }
    if quality.status == QualityStatus::Unknown && workload.policy.strict_unknowns {
        return Err("quality evidence is unknown under strict policy".to_string());
    }
    let _ = conflicts;
    Ok(())
}

fn make_shadow_reservations(
    candidate_id: &str,
    requirements: &[ResourceRequirement],
    reasons: &mut Vec<String>,
) -> Vec<ShadowReservation> {
    let mut by_resource: BTreeMap<ResourceId, (MemoryDomain, u64, String)> = BTreeMap::new();
    for requirement in requirements {
        let Some(bytes) = requirement.bytes else {
            reasons.push(format!(
                "requirement {} has unknown bytes; no shadow reservation created",
                requirement.resource.label()
            ));
            continue;
        };
        match by_resource.get(&requirement.resource) {
            Some((domain, current, _)) if domain != &requirement.domain => {
                reasons.push(format!(
                    "requirement {} appears in two domains",
                    requirement.resource.label()
                ));
            }
            Some((_, current, _)) => {
                if bytes > *current {
                    by_resource.insert(
                        requirement.resource.clone(),
                        (
                            requirement.domain.clone(),
                            bytes,
                            requirement.provenance.clone(),
                        ),
                    );
                }
            }
            None => {
                by_resource.insert(
                    requirement.resource.clone(),
                    (
                        requirement.domain.clone(),
                        bytes,
                        requirement.provenance.clone(),
                    ),
                );
            }
        }
    }
    by_resource
        .into_iter()
        .enumerate()
        .filter_map(|(index, (resource, (domain, bytes, action_id)))| {
            let reservation = ShadowReservation {
                id: ShadowReservationId(format!("shadow-res-{candidate_id}-{index:04}")),
                plan_id: candidate_id.to_string(),
                action_id,
                resource,
                domain,
                bytes,
                provenance: vec!["hypothetical shadow reservation".to_string()],
            };
            if reservation.validate().is_ok() {
                Some(reservation)
            } else {
                reasons.push("shadow reservation is invalid".to_string());
                None
            }
        })
        .collect()
}

fn select_candidate(
    candidates: &[CandidatePlan],
    objective: PlanningObjective,
) -> Option<CandidatePlan> {
    let mut feasible: Vec<&CandidatePlan> = candidates
        .iter()
        .filter(|candidate| candidate.feasibility == Feasibility::Feasible)
        .collect();
    feasible.sort_by(|left, right| {
        compare_candidates(left, right, objective)
            .then_with(|| left.candidate_id.cmp(&right.candidate_id))
    });
    feasible.first().map(|candidate| (*candidate).clone())
}

fn compare_candidates(
    left: &CandidatePlan,
    right: &CandidatePlan,
    objective: PlanningObjective,
) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let desc = |a: u64, b: u64| b.cmp(&a);
    let asc = |a: u64, b: u64| a.cmp(&b);
    match objective {
        PlanningObjective::MaxThroughput => {
            desc(left.metrics.batch_tokens, right.metrics.batch_tokens)
                .then_with(|| {
                    desc(
                        u64::from(left.metrics.sequences),
                        u64::from(right.metrics.sequences),
                    )
                })
                .then_with(|| asc(left.total_bytes(), right.total_bytes()))
                .then_with(|| {
                    desc(
                        u64::from(left.confidence_bps.unwrap_or(0)),
                        u64::from(right.confidence_bps.unwrap_or(0)),
                    )
                })
        }
        PlanningObjective::MinTtft => {
            asc(left.metrics.prefill_tokens, right.metrics.prefill_tokens)
                .then_with(|| asc(left.total_bytes(), right.total_bytes()))
                .then_with(|| desc(left.metrics.batch_tokens, right.metrics.batch_tokens))
        }
        PlanningObjective::MinLatency => desc(
            u64::from(left.metrics.gpu_layers),
            u64::from(right.metrics.gpu_layers),
        )
        .then_with(|| asc(left.total_bytes(), right.total_bytes()))
        .then_with(|| {
            desc(
                u64::from(left.confidence_bps.unwrap_or(0)),
                u64::from(right.confidence_bps.unwrap_or(0)),
            )
        }),
        PlanningObjective::MinMemory => asc(left.total_bytes(), right.total_bytes())
            .then_with(|| desc(left.metrics.batch_tokens, right.metrics.batch_tokens)),
        PlanningObjective::MaxCapacity => {
            desc(left.metrics.context_tokens, right.metrics.context_tokens)
                .then_with(|| {
                    desc(
                        u64::from(left.metrics.sequences),
                        u64::from(right.metrics.sequences),
                    )
                })
                .then_with(|| asc(left.total_bytes(), right.total_bytes()))
        }
        PlanningObjective::Balanced | PlanningObjective::QualityConstrained => {
            desc(left.metrics.batch_tokens, right.metrics.batch_tokens)
                .then_with(|| asc(left.total_bytes(), right.total_bytes()))
                .then_with(|| {
                    desc(
                        u64::from(left.confidence_bps.unwrap_or(0)),
                        u64::from(right.confidence_bps.unwrap_or(0)),
                    )
                })
        }
    }
    .then(Ordering::Equal)
}

fn abstention_reason(candidates: &[CandidatePlan], truncated: bool, strict: bool) -> String {
    if candidates.is_empty() {
        return "no candidate was generated".to_string();
    }
    if candidates
        .iter()
        .any(|candidate| candidate.feasibility == Feasibility::Unknown)
    {
        return "no candidate is feasible; at least one candidate has unknown evidence".to_string();
    }
    if truncated {
        return "no feasible candidate was found within the planning bound; search is incomplete"
            .to_string();
    }
    if strict {
        return "no candidate satisfies the strict feasibility policy".to_string();
    }
    "no candidate satisfies the hard constraints".to_string()
}

fn fnv1a(value: &str) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in value.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

// ---------------------------------------------------------------------------
// Default adapters. They only convert existing planning facts into proposals.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvFormatOption {
    pub name: String,
    pub bytes_per_sequence: u64,
    pub quality: QualityRequirement,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlannerOptions {
    pub scheduler_batches: Vec<u32>,
    pub kv_contexts: Vec<u64>,
    pub kv_formats: Vec<KvFormatOption>,
    pub residency_gpu_layers: Vec<u32>,
    pub io_chunks: Vec<(u64, u32)>,
    pub device_available: bool,
    pub device_id: Option<String>,
}

impl PlannerOptions {
    pub fn from_workload(workload: &WorkloadDescriptor, snapshot: &PlanningSnapshot) -> Self {
        let mut scheduler_batches = vec![1, workload.max_sequences.max(1)];
        scheduler_batches.sort_unstable();
        scheduler_batches.dedup();
        let mut kv_contexts = vec![workload.context_tokens];
        if workload.context_tokens > 256 {
            kv_contexts.push(workload.context_tokens / 2);
        }
        kv_contexts.sort_unstable();
        kv_contexts.dedup();
        let device_available = match workload.mode {
            ExecutionMode::LegacyCpu | ExecutionMode::ForgeCoreCpu => false,
            ExecutionMode::ForgeCoreHybrid | ExecutionMode::ForgeCoreDevice => {
                workload.device.is_some()
                    && workload.vram_budget_bytes > 0
                    && snapshot
                        .resources
                        .capacities
                        .iter()
                        .any(|capacity| capacity.domain.is_device())
            }
        };
        let device_id = workload.device.clone().or_else(|| {
            snapshot
                .resources
                .capacities
                .iter()
                .find_map(|capacity| match &capacity.domain {
                    MemoryDomain::Device(id) => Some(id.clone()),
                    _ => None,
                })
        });
        let mut residency_gpu_layers = vec![0];
        if device_available {
            residency_gpu_layers.push(workload.layer_count.min(8));
            residency_gpu_layers.push(workload.layer_count / 2);
            residency_gpu_layers.sort_unstable();
            residency_gpu_layers.dedup();
        }
        let mut kv_formats = vec![KvFormatOption {
            name: "f16".to_string(),
            bytes_per_sequence: workload.kv_bytes_per_sequence,
            quality: QualityRequirement::not_required(),
        }];
        kv_formats.push(KvFormatOption {
            name: "q8_0".to_string(),
            bytes_per_sequence: workload.kv_bytes_per_sequence.saturating_mul(1) / 2,
            quality: snapshot.quality.clone(),
        });
        let io_chunks = vec![(4 * 1024 * 1024, 4), (8 * 1024 * 1024, 2)];
        Self {
            scheduler_batches,
            kv_contexts,
            kv_formats,
            residency_gpu_layers,
            io_chunks,
            device_available,
            device_id,
        }
    }
}

pub struct ExecutionPlanner;

impl SpecializedPlanner for ExecutionPlanner {
    fn kind(&self) -> PlannerKind {
        PlannerKind::Execution
    }

    fn propose(&self, ctx: &PlanningContext<'_>) -> Result<Vec<PlannerProposal>, String> {
        let action = ProposedAction {
            action_id: "execute-legacy-inference".to_string(),
            kind: ActionKind::RunInference,
            description: "execute the selected configuration through the controlled controller"
                .to_string(),
            autonomy: AutonomyClass::B,
            reversibility: Reversibility::Compensating,
            requirements: Vec::new(),
            claims: Vec::new(),
            capabilities: Vec::new(),
            dependencies: Vec::new(),
            exclusions: Vec::new(),
        };
        Ok(vec![PlannerProposal {
            schema_version: PROPOSAL_SCHEMA_VERSION,
            proposal_id: "execution-controlled".to_string(),
            planner: PlannerKind::Execution,
            status: if ctx.workload.mode == ExecutionMode::LegacyCpu {
                ProposalStatus::Proposed
            } else {
                ProposalStatus::Unsupported
            },
            actions: if ctx.workload.mode == ExecutionMode::LegacyCpu {
                vec![action]
            } else {
                Vec::new()
            },
            metrics: ProposalMetrics::default(),
            quality: QualityRequirement::not_required(),
            prediction: None,
            confidence_bps: Some(9_000),
            evidence: vec!["legacy CPU execution path".to_string()],
            assumptions: vec!["controller validates and authorizes before execution".to_string()],
            limitations: vec![
                "R10.2 controller supports legacy CPU execution only".to_string(),
            ],
            explanation: "execution proposal for the controlled legacy path".to_string(),
            created_at_unix_ms: None,
            expires_at_unix_ms: None,
        }])
    }
}

pub fn default_planners_for(
    _workload: &WorkloadDescriptor,
    _snapshot: &PlanningSnapshot,
    options: PlannerOptions,
) -> Vec<Box<dyn SpecializedPlanner>> {
    vec![
        Box::new(HardwarePlanner {
            device_available: options.device_available,
            device_id: options.device_id.clone(),
        }),
        Box::new(ResidencyPlanner {
            options: options.residency_gpu_layers.clone(),
        }),
        Box::new(KvPlanner {
            contexts: options.kv_contexts.clone(),
            formats: options.kv_formats.clone(),
        }),
        Box::new(SchedulerPlanner {
            batches: options.scheduler_batches.clone(),
        }),
        Box::new(IoPlanner {
            chunks: options.io_chunks.clone(),
        }),
        Box::new(QualityPlanner),
        Box::new(PredictionPlanner),
        Box::new(ExecutionPlanner),
    ]
}

pub struct HardwarePlanner {
    pub device_available: bool,
    pub device_id: Option<String>,
}

impl SpecializedPlanner for HardwarePlanner {
    fn kind(&self) -> PlannerKind {
        PlannerKind::Hardware
    }

    fn propose(&self, ctx: &PlanningContext<'_>) -> Result<Vec<PlannerProposal>, String> {
        let scope = CapabilityScope {
            architecture: ctx.workload.architecture.clone(),
            backend: Some(ctx.workload.backend().to_string()),
            device: self.device_id.clone(),
            source: None,
            destination: None,
        };
        let action = ProposedAction {
            action_id: "hardware-static-placement".to_string(),
            kind: ActionKind::PlaceDevice,
            description: "validate static device placement".to_string(),
            autonomy: if self.device_available {
                AutonomyClass::C
            } else {
                AutonomyClass::D
            },
            reversibility: Reversibility::Compensating,
            requirements: Vec::new(),
            claims: Vec::new(),
            capabilities: vec![CapabilityRequirement {
                operation: CapabilityOperation::StaticLayerPlacement,
                scope,
                required: self.device_available,
                reason: "static device placement".to_string(),
            }],
            dependencies: Vec::new(),
            exclusions: Vec::new(),
        };
        Ok(vec![PlannerProposal {
            schema_version: PROPOSAL_SCHEMA_VERSION,
            proposal_id: "hardware-static".to_string(),
            planner: PlannerKind::Hardware,
            status: ProposalStatus::Proposed,
            actions: if self.device_available {
                vec![action]
            } else {
                Vec::new()
            },
            metrics: ProposalMetrics::default(),
            quality: QualityRequirement::not_required(),
            prediction: None,
            confidence_bps: Some(8_000),
            evidence: vec!["capability registry".to_string()],
            assumptions: vec!["static placement only".to_string()],
            limitations: if self.device_available {
                vec!["no dynamic re-split".to_string()]
            } else {
                vec!["no device placement available".to_string()]
            },
            explanation: "hardware placement capability gate".to_string(),
            created_at_unix_ms: None,
            expires_at_unix_ms: None,
        }])
    }
}

pub struct ResidencyPlanner {
    pub options: Vec<u32>,
}

impl SpecializedPlanner for ResidencyPlanner {
    fn kind(&self) -> PlannerKind {
        PlannerKind::Residency
    }

    fn propose(&self, ctx: &PlanningContext<'_>) -> Result<Vec<PlannerProposal>, String> {
        let workload = ctx.workload;
        let mut proposals = Vec::new();
        for gpu_layers in &self.options {
            if *gpu_layers > workload.layer_count {
                continue;
            }
            let host_layers = workload.layer_count.saturating_sub(*gpu_layers);
            let host_bytes = if workload.host_streaming && *gpu_layers == 0 {
                workload
                    .persistent_bytes
                    .saturating_add(workload.largest_layer_bytes)
                    .saturating_add(workload.scratch_bytes)
            } else {
                workload
                    .persistent_bytes
                    .saturating_add(
                        u64::from(host_layers).saturating_mul(workload.average_layer_bytes),
                    )
                    .saturating_add(workload.scratch_bytes)
            };
            let device_bytes = if *gpu_layers > 0 {
                u64::from(*gpu_layers).saturating_mul(workload.average_layer_bytes)
            } else {
                0
            };
            let mut actions = Vec::new();
            if *gpu_layers > 0 {
                let device = ctx
                    .workload
                    .device
                    .clone()
                    .unwrap_or_else(|| "device0".to_string());
                actions.push(ProposedAction {
                    action_id: format!("residency-gpu-{gpu_layers}"),
                    kind: ActionKind::PlaceLayer,
                    description: format!("place {gpu_layers} layer(s) on {device}"),
                    autonomy: AutonomyClass::C,
                    reversibility: Reversibility::Compensating,
                    requirements: vec![requirement(
                        ResourceId::new(
                            workload.model_fingerprint.clone(),
                            ResourceKind::DeviceBuffer,
                            format!("gpu-layers-{gpu_layers}"),
                        ),
                        MemoryDomain::Device(device.clone()),
                        Some(device_bytes),
                        AccountingMode::Exclusive,
                        format!("residency-gpu-{gpu_layers}"),
                    )],
                    claims: vec![super::proposal::ResourceClaim {
                        resource: ResourceId::new(
                            workload.model_fingerprint.clone(),
                            ResourceKind::DeviceBuffer,
                            "device-buffer".to_string(),
                        ),
                        mode: AccountingMode::Shared,
                        reason: "device placement".to_string(),
                    }],
                    capabilities: vec![CapabilityRequirement {
                        operation: CapabilityOperation::StaticLayerPlacement,
                        scope: CapabilityScope {
                            architecture: workload.architecture.clone(),
                            backend: Some(workload.backend().to_string()),
                            device: Some(device),
                            source: None,
                            destination: None,
                        },
                        required: true,
                        reason: "static layer placement".to_string(),
                    }],
                    dependencies: Vec::new(),
                    exclusions: Vec::new(),
                });
            }
            let host_requirement = ResourceRequirement {
                resource: ResourceId::new(
                    workload.model_fingerprint.clone(),
                    ResourceKind::ModelWeights,
                    "host-residency".to_string(),
                ),
                domain: MemoryDomain::Host,
                bytes: Some(host_bytes),
                mode: AccountingMode::Shared,
                provenance: format!("residency-host-{gpu_layers}"),
            };
            proposals.push(PlannerProposal {
                schema_version: PROPOSAL_SCHEMA_VERSION,
                proposal_id: format!("residency-{gpu_layers}"),
                planner: PlannerKind::Residency,
                status: ProposalStatus::Proposed,
                actions,
                metrics: ProposalMetrics {
                    gpu_layers: *gpu_layers,
                    total_layers: workload.layer_count,
                    ..ProposalMetrics::default()
                },
                quality: QualityRequirement::not_required(),
                prediction: None,
                confidence_bps: Some(7_000),
                evidence: vec!["working-set derivation".to_string()],
                assumptions: vec!["layer bytes are a GGUF-derived analytical average".to_string()],
                limitations: vec!["static placement only; no runtime migration".to_string()],
                explanation: format!(
                    "{gpu_layers} GPU layer(s), {host_layers} host layer(s), analytical host peak {host_bytes} bytes"
                ),
                created_at_unix_ms: None,
                expires_at_unix_ms: None,
            });
            // Move the requirement into the proposal through a helper action
            // when there is no GPU action. Keep a synthetic host action so the
            // requirement has a stable owner.
            if let Some(last) = proposals.last_mut() {
                last.actions.push(ProposedAction {
                    action_id: format!("residency-host-{gpu_layers}"),
                    kind: ActionKind::NoOp,
                    description: "host residency accounting".to_string(),
                    autonomy: AutonomyClass::A,
                    reversibility: Reversibility::Reversible,
                    requirements: vec![host_requirement],
                    claims: Vec::new(),
                    capabilities: Vec::new(),
                    dependencies: Vec::new(),
                    exclusions: Vec::new(),
                });
            }
        }
        Ok(proposals)
    }
}

pub struct KvPlanner {
    pub contexts: Vec<u64>,
    pub formats: Vec<KvFormatOption>,
}

impl SpecializedPlanner for KvPlanner {
    fn kind(&self) -> PlannerKind {
        PlannerKind::Kv
    }

    fn propose(&self, ctx: &PlanningContext<'_>) -> Result<Vec<PlannerProposal>, String> {
        let workload = ctx.workload;
        let mut proposals = Vec::new();
        for context in &self.contexts {
            for format in &self.formats {
                let scale = context.saturating_mul(format.bytes_per_sequence)
                    / workload.context_tokens.max(1);
                if scale == 0 {
                    continue;
                }
                let resource = ResourceId::new(
                    workload.model_fingerprint.clone(),
                    ResourceKind::KvSequence,
                    "kv-aggregate".to_string(),
                );
                let action = ProposedAction {
                    action_id: format!("kv-{context}-{}", format.name),
                    kind: if format.name == "f16" {
                        ActionKind::AllocateKv
                    } else {
                        ActionKind::ChangeKvFormat
                    },
                    description: format!(
                        "allocate KV context {} with format {}",
                        context, format.name
                    ),
                    autonomy: if format.name == "f16" {
                        AutonomyClass::A
                    } else {
                        AutonomyClass::C
                    },
                    reversibility: Reversibility::Compensating,
                    requirements: vec![requirement(
                        resource.clone(),
                        workload.kv_domain.clone(),
                        Some(scale),
                        AccountingMode::Shared,
                        format!("kv-{context}-{}", format.name),
                    )],
                    claims: vec![super::proposal::ResourceClaim {
                        resource,
                        mode: AccountingMode::Shared,
                        reason: "KV capacity".to_string(),
                    }],
                    capabilities: Vec::new(),
                    dependencies: Vec::new(),
                    exclusions: Vec::new(),
                };
                proposals.push(PlannerProposal {
                    schema_version: PROPOSAL_SCHEMA_VERSION,
                    proposal_id: format!("kv-{context}-{}", format.name),
                    planner: PlannerKind::Kv,
                    status: ProposalStatus::Proposed,
                    actions: vec![action],
                    metrics: ProposalMetrics {
                        context_tokens: *context,
                        ..ProposalMetrics::default()
                    },
                    quality: format.quality.clone(),
                    prediction: None,
                    confidence_bps: Some(if format.name == "f16" { 8_500 } else { 6_000 }),
                    evidence: vec!["KV architecture estimate".to_string()],
                    assumptions: vec!["KV bytes scale linearly with context".to_string()],
                    limitations: vec!["analytical KV estimate, not a native allocation".to_string()],
                    explanation: format!(
                        "KV context {} format {} -> {} bytes",
                        context, format.name, scale
                    ),
                    created_at_unix_ms: None,
                    expires_at_unix_ms: None,
                });
            }
        }
        Ok(proposals)
    }
}

pub struct SchedulerPlanner {
    pub batches: Vec<u32>,
}

impl SpecializedPlanner for SchedulerPlanner {
    fn kind(&self) -> PlannerKind {
        PlannerKind::Scheduler
    }

    fn propose(&self, ctx: &PlanningContext<'_>) -> Result<Vec<PlannerProposal>, String> {
        let workload = ctx.workload;
        let mut proposals = Vec::new();
        for sequences in &self.batches {
            if *sequences == 0 || *sequences > workload.max_sequences {
                continue;
            }
            let kv_bytes = workload
                .kv_bytes_per_sequence
                .saturating_mul(u64::from(*sequences));
            let activation = workload
                .activation_bytes_per_sequence
                .saturating_mul(u64::from(*sequences));
            let mut requirements = Vec::new();
            if kv_bytes > 0 {
                requirements.push(requirement(
                    ResourceId::new(
                        workload.model_fingerprint.clone(),
                        ResourceKind::KvSequence,
                        "kv-aggregate".to_string(),
                    ),
                    workload.kv_domain.clone(),
                    Some(kv_bytes),
                    AccountingMode::Shared,
                    format!("scheduler-batch-{sequences}"),
                ));
            }
            if activation > 0 {
                requirements.push(requirement(
                    ResourceId::new(
                        workload.model_fingerprint.clone(),
                        ResourceKind::Workspace,
                        "activation-workspace".to_string(),
                    ),
                    MemoryDomain::Host,
                    Some(activation),
                    AccountingMode::Exclusive,
                    format!("scheduler-batch-{sequences}"),
                ));
            }
            let action = ProposedAction {
                action_id: format!("scheduler-batch-{sequences}"),
                kind: ActionKind::AdmitRequests,
                description: format!("admit {sequences} sequence(s)"),
                autonomy: AutonomyClass::A,
                reversibility: Reversibility::Reversible,
                requirements,
                claims: vec![super::proposal::ResourceClaim {
                    resource: ResourceId::new(
                        workload.model_fingerprint.clone(),
                        ResourceKind::KvSequence,
                        "kv-aggregate".to_string(),
                    ),
                    mode: AccountingMode::Shared,
                    reason: "batch KV".to_string(),
                }],
                capabilities: Vec::new(),
                dependencies: Vec::new(),
                exclusions: Vec::new(),
            };
            proposals.push(PlannerProposal {
                schema_version: PROPOSAL_SCHEMA_VERSION,
                proposal_id: format!("scheduler-{sequences}"),
                planner: PlannerKind::Scheduler,
                status: ProposalStatus::Proposed,
                actions: vec![action],
                metrics: ProposalMetrics {
                    batch_tokens: u64::from(*sequences).saturating_mul(
                        workload
                            .prompt_tokens
                            .saturating_add(workload.max_output_tokens),
                    ),
                    sequences: *sequences,
                    context_tokens: workload.context_tokens,
                    prefill_tokens: workload.prompt_tokens.saturating_mul(u64::from(*sequences)),
                    ..ProposalMetrics::default()
                },
                quality: QualityRequirement::not_required(),
                prediction: None,
                confidence_bps: Some(9_000),
                evidence: vec!["workload descriptor".to_string()],
                assumptions: vec!["sequence cost is prompt + max output".to_string()],
                limitations: vec!["no measured per-sequence cost".to_string()],
                explanation: format!("admit {sequences} sequence(s), {} KV bytes", kv_bytes),
                created_at_unix_ms: None,
                expires_at_unix_ms: None,
            });
        }
        Ok(proposals)
    }
}

pub struct IoPlanner {
    pub chunks: Vec<(u64, u32)>,
}

impl SpecializedPlanner for IoPlanner {
    fn kind(&self) -> PlannerKind {
        PlannerKind::Io
    }

    fn propose(&self, ctx: &PlanningContext<'_>) -> Result<Vec<PlannerProposal>, String> {
        let workload = ctx.workload;
        let mut proposals = Vec::new();
        for (chunk, queue) in &self.chunks {
            if *chunk == 0 || *queue == 0 {
                continue;
            }
            let bytes = chunk.saturating_mul(u64::from(*queue));
            let action = ProposedAction {
                action_id: format!("io-{chunk}-{queue}"),
                kind: ActionKind::AllocateStaging,
                description: format!("allocate bounded I/O buffers chunk={chunk} queue={queue}"),
                autonomy: AutonomyClass::B,
                reversibility: Reversibility::Reversible,
                requirements: vec![requirement(
                    ResourceId::new(
                        workload.model_fingerprint.clone(),
                        ResourceKind::IoBuffer,
                        format!("io-{chunk}-{queue}"),
                    ),
                    MemoryDomain::Host,
                    Some(bytes),
                    AccountingMode::Exclusive,
                    format!("io-{chunk}-{queue}"),
                )],
                claims: Vec::new(),
                capabilities: Vec::new(),
                dependencies: Vec::new(),
                exclusions: Vec::new(),
            };
            proposals.push(PlannerProposal {
                schema_version: PROPOSAL_SCHEMA_VERSION,
                planner: PlannerKind::Io,
                proposal_id: format!("io-{chunk}-{queue}"),
                status: ProposalStatus::Proposed,
                actions: vec![action],
                metrics: ProposalMetrics::default(),
                quality: QualityRequirement::not_required(),
                prediction: None,
                confidence_bps: Some(8_000),
                evidence: vec!["R9 bounded read pipeline".to_string()],
                assumptions: vec!["one buffer per queued chunk".to_string()],
                limitations: vec!["read throughput is not predicted".to_string()],
                explanation: format!("{bytes} I/O bytes in {} chunk(s)", *queue + 1),
                created_at_unix_ms: None,
                expires_at_unix_ms: None,
            });
        }
        Ok(proposals)
    }
}

pub struct QualityPlanner;

impl SpecializedPlanner for QualityPlanner {
    fn kind(&self) -> PlannerKind {
        PlannerKind::Quality
    }

    fn propose(&self, ctx: &PlanningContext<'_>) -> Result<Vec<PlannerProposal>, String> {
        let observed = ctx.snapshot.quality.clone();
        // The quality planner reports the evidence view without imposing a
        // global gate. Individual format-changing proposals carry the gate
        // that applies to their exact scope.
        Ok(vec![PlannerProposal {
            schema_version: PROPOSAL_SCHEMA_VERSION,
            proposal_id: "quality-gate".to_string(),
            planner: PlannerKind::Quality,
            status: ProposalStatus::Proposed,
            actions: Vec::new(),
            metrics: ProposalMetrics::default(),
            quality: QualityRequirement::not_required(),
            prediction: None,
            confidence_bps: Some(match observed.status {
                QualityStatus::Pass => 9_500,
                QualityStatus::NotRequired => 8_000,
                QualityStatus::Unknown => 2_000,
                QualityStatus::Fail => 0,
            }),
            evidence: observed.evidence.clone(),
            assumptions: Vec::new(),
            limitations: match observed.status {
                QualityStatus::Unknown => vec!["quality evidence is unknown".to_string()],
                QualityStatus::Fail => vec!["quality evidence indicates failure".to_string()],
                _ => Vec::new(),
            },
            explanation: format!("quality evidence: {:?}", observed.status),
            created_at_unix_ms: None,
            expires_at_unix_ms: None,
        }])
    }
}

pub struct PredictionPlanner;

impl SpecializedPlanner for PredictionPlanner {
    fn kind(&self) -> PlannerKind {
        PlannerKind::Prediction
    }

    fn propose(&self, ctx: &PlanningContext<'_>) -> Result<Vec<PlannerProposal>, String> {
        let prediction = ctx.snapshot.prediction.clone();
        Ok(vec![PlannerProposal {
            schema_version: PROPOSAL_SCHEMA_VERSION,
            proposal_id: "prediction-global".to_string(),
            planner: PlannerKind::Prediction,
            status: match &prediction {
                Some(value) if !value.abstained => ProposalStatus::Proposed,
                _ => ProposalStatus::Abstained,
            },
            actions: Vec::new(),
            metrics: ProposalMetrics {
                predicted_decode_tokens_per_second: prediction
                    .as_ref()
                    .and_then(|value| value.value),
                ..ProposalMetrics::default()
            },
            quality: QualityRequirement::not_required(),
            prediction: prediction.clone(),
            confidence_bps: prediction.as_ref().and_then(|value| value.confidence_bps),
            evidence: prediction
                .as_ref()
                .map(|value| value.evidence.clone())
                .unwrap_or_default(),
            assumptions: Vec::new(),
            limitations: match &prediction {
                Some(value) if value.abstained => {
                    vec!["prediction abstained".to_string()]
                }
                None => vec!["no prediction available".to_string()],
                _ => Vec::new(),
            },
            explanation: match &prediction {
                Some(value) if !value.abstained => format!(
                    "prediction {} value={:?} confidence={:?}",
                    value.metric, value.value, value.confidence_bps
                ),
                _ => "prediction unavailable".to_string(),
            },
            created_at_unix_ms: None,
            expires_at_unix_ms: None,
        }])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_intel::capability_model::CapabilityRegistry;
    use crate::runtime_intel::resource_model::{
        DomainCapacity, ResourceSnapshot, RESOURCE_MODEL_SCHEMA_VERSION,
    };

    fn workload() -> WorkloadDescriptor {
        WorkloadDescriptor {
            schema_version: SHADOW_PLANNER_SCHEMA_VERSION,
            workload_id: "w".to_string(),
            model_fingerprint: Some("m".to_string()),
            architecture: Some("qwen2".to_string()),
            mode: ExecutionMode::LegacyCpu,
            device: None,
            model_bytes: 1_000,
            tensor_payload_bytes: 1_000,
            persistent_bytes: 100,
            average_layer_bytes: 100,
            largest_layer_bytes: 150,
            layer_count: 4,
            host_streaming: false,
            context_tokens: 512,
            prompt_tokens: 16,
            max_output_tokens: 8,
            max_sequences: 2,
            kv_bytes_per_sequence: 100,
            kv_domain: MemoryDomain::Host,
            scratch_bytes: 100,
            activation_bytes_per_sequence: 50,
            host_budget_bytes: 1_000,
            vram_budget_bytes: 0,
            storage_budget_bytes: 0,
            objective: PlanningObjective::Balanced,
            policy: AutonomyPolicy::default(),
        }
    }

    fn snapshot(host: u64, used: u64) -> PlanningSnapshot {
        PlanningSnapshot {
            schema_version: SHADOW_PLANNER_SCHEMA_VERSION,
            captured_at_unix_ms: None,
            resources: ResourceSnapshot {
                schema_version: RESOURCE_MODEL_SCHEMA_VERSION,
                captured_at_unix_ms: None,
                resources: Vec::new(),
                capacities: vec![DomainCapacity {
                    domain: MemoryDomain::Host,
                    physical_bytes: Some(host),
                    budget_bytes: Some(host),
                    used_bytes: Some(used),
                    peak_bytes: Some(used),
                    reserved_bytes: 0,
                    headroom_bytes: 0,
                    provenance: vec!["test".to_string()],
                }],
                provenance: vec!["test".to_string()],
            },
            capabilities: CapabilityRegistry::pinned(),
            quality: QualityRequirement::not_required(),
            prediction: None,
            provenance: vec!["test".to_string()],
        }
    }

    #[test]
    fn shadow_plan_never_claims_execution() {
        let w = workload();
        let s = snapshot(1_000, 0);
        let options = PlannerOptions::from_workload(&w, &s);
        let planner = ShadowPlanner::new(
            default_planners_for(&w, &s, options),
            ShadowPlannerConfig::default(),
        )
        .unwrap();
        let plan = planner.plan(&w, &s).unwrap();
        assert!(!plan.executed);
        assert_eq!(
            plan.observation.phase,
            super::super::resource_model::ObservationPhase::Proposed
        );
        assert!(!plan.observation.measured);
        plan.validate().unwrap();
    }

    #[test]
    fn infeasible_budget_is_rejected() {
        let w = workload();
        let s = snapshot(150, 0);
        let options = PlannerOptions::from_workload(&w, &s);
        let planner = ShadowPlanner::new(
            default_planners_for(&w, &s, options),
            ShadowPlannerConfig::default(),
        )
        .unwrap();
        let plan = planner.plan(&w, &s).unwrap();
        assert!(plan.abstained || plan.selected.is_none());
    }

    #[test]
    fn strict_unknown_quality_abstains() {
        let mut w = workload();
        w.policy.strict_unknowns = true;
        let mut s = snapshot(10_000, 0);
        s.quality = QualityRequirement {
            status: QualityStatus::Unknown,
            scope: "kv".to_string(),
            evidence: Vec::new(),
            policy: "strict".to_string(),
        };
        let options = PlannerOptions::from_workload(&w, &s);
        let planner = ShadowPlanner::new(
            default_planners_for(&w, &s, options),
            ShadowPlannerConfig::default(),
        )
        .unwrap();
        let plan = planner.plan(&w, &s).unwrap();
        assert!(plan.abstained);
    }

    #[test]
    fn plan_is_deterministic() {
        let w = workload();
        let s = snapshot(1_000, 0);
        let options = PlannerOptions::from_workload(&w, &s);
        let planner = ShadowPlanner::new(
            default_planners_for(&w, &s, options),
            ShadowPlannerConfig::default(),
        )
        .unwrap();
        let first = planner.plan(&w, &s).unwrap();
        let second = planner.plan(&w, &s).unwrap();
        assert_eq!(
            first.selected.map(|c| c.candidate_id),
            second.selected.map(|c| c.candidate_id)
        );
    }

    #[test]
    fn bounds_are_explicit() {
        let w = workload();
        let s = snapshot(1_000, 0);
        let options = PlannerOptions::from_workload(&w, &s);
        let config = ShadowPlannerConfig {
            max_proposals_per_planner: 1,
            max_candidates: 2,
            ..ShadowPlannerConfig::default()
        };
        let planner = ShadowPlanner::new(default_planners_for(&w, &s, options), config).unwrap();
        let plan = planner.plan(&w, &s).unwrap();
        assert!(plan.bounds.candidates_generated <= 2 * 8);
        plan.validate().unwrap();
    }

    #[test]
    fn custom_exclusive_conflict_is_detected() {
        struct Conflicting;
        impl SpecializedPlanner for Conflicting {
            fn kind(&self) -> PlannerKind {
                PlannerKind::Residency
            }
            fn propose(&self, ctx: &PlanningContext<'_>) -> Result<Vec<PlannerProposal>, String> {
                let resource = ResourceId::new(
                    ctx.workload.model_fingerprint.clone(),
                    ResourceKind::Layer,
                    "same".to_string(),
                );
                let action = |id: &str| ProposedAction {
                    action_id: id.to_string(),
                    kind: ActionKind::PlaceLayer,
                    description: id.to_string(),
                    autonomy: AutonomyClass::A,
                    reversibility: Reversibility::Reversible,
                    requirements: vec![requirement(
                        resource.clone(),
                        MemoryDomain::Host,
                        Some(10),
                        AccountingMode::Exclusive,
                        id,
                    )],
                    claims: vec![super::super::proposal::ResourceClaim {
                        resource: resource.clone(),
                        mode: AccountingMode::Exclusive,
                        reason: id.to_string(),
                    }],
                    capabilities: Vec::new(),
                    dependencies: Vec::new(),
                    exclusions: Vec::new(),
                };
                Ok(vec![PlannerProposal {
                    schema_version: PROPOSAL_SCHEMA_VERSION,
                    proposal_id: "conflicting".to_string(),
                    planner: PlannerKind::Residency,
                    status: ProposalStatus::Proposed,
                    actions: vec![action("a"), action("b")],
                    metrics: ProposalMetrics::default(),
                    quality: QualityRequirement::not_required(),
                    prediction: None,
                    confidence_bps: Some(5000),
                    evidence: vec![],
                    assumptions: vec![],
                    limitations: vec![],
                    explanation: "conflict".to_string(),
                    created_at_unix_ms: None,
                    expires_at_unix_ms: None,
                }])
            }
        }
        let w = workload();
        let s = snapshot(1_000, 0);
        let planner =
            ShadowPlanner::new(vec![Box::new(Conflicting)], ShadowPlannerConfig::default())
                .unwrap();
        let plan = planner.plan(&w, &s).unwrap();
        assert!(plan.abstained);
        assert!(plan.candidates.iter().any(|candidate| candidate
            .conflicts
            .iter()
            .any(|conflict| conflict.kind == ConflictKind::ResourceDoubleClaim)));
    }
}
