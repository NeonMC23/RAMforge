//! R10.0 specialized-planner proposal contracts.
//!
//! A proposal is not a command. It describes candidate actions, their resource
//! requirements, capabilities and evidence so the global planner can compose,
//! validate, compare and explain them.

use serde::{Deserialize, Serialize};

use super::capability_model::{CapabilityOperation, CapabilityScope};
use super::resource_model::{AccountingMode, MemoryDomain, ResourceId, ResourceRequirement};
use super::streaming::EvidenceClass;

pub const PROPOSAL_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlannerKind {
    Hardware,
    Residency,
    Kv,
    Scheduler,
    Io,
    Quality,
    Prediction,
    Execution,
}

impl PlannerKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Hardware => "hardware",
            Self::Residency => "residency",
            Self::Kv => "kv",
            Self::Scheduler => "scheduler",
            Self::Io => "io",
            Self::Quality => "quality",
            Self::Prediction => "prediction",
            Self::Execution => "execution",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutonomyClass {
    /// Automatic within configured bounds.
    A,
    /// Conditional automatic after strict preflight and validation.
    B,
    /// Explicit authorization required.
    C,
    /// Unsupported or forbidden.
    D,
}

impl AutonomyClass {
    pub fn label(self) -> &'static str {
        match self {
            Self::A => "A",
            Self::B => "B",
            Self::C => "C",
            Self::D => "D",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reversibility {
    Reversible,
    Compensating,
    Irreversible,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionKind {
    AdmitRequests,
    AdjustBatchSize,
    ChangeContextAllocation,
    ChangeKvFormat,
    AllocateKv,
    ReleaseKv,
    Prefetch,
    ReadAhead,
    AllocateStaging,
    TransferHostToDevice,
    TransferDeviceToHost,
    PlaceLayer,
    PlaceDevice,
    PlaceExpert,
    MoveResource,
    EvictResource,
    InterruptExecution,
    CancelExecution,
    RunCalibration,
    PromoteStrategy,
    RollbackStrategy,
    RunInference,
    NoOp,
}

impl ActionKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::AdmitRequests => "admit-requests",
            Self::AdjustBatchSize => "adjust-batch-size",
            Self::ChangeContextAllocation => "change-context-allocation",
            Self::ChangeKvFormat => "change-kv-format",
            Self::AllocateKv => "allocate-kv",
            Self::ReleaseKv => "release-kv",
            Self::Prefetch => "prefetch",
            Self::ReadAhead => "read-ahead",
            Self::AllocateStaging => "allocate-staging",
            Self::TransferHostToDevice => "transfer-host-to-device",
            Self::TransferDeviceToHost => "transfer-device-to-host",
            Self::PlaceLayer => "place-layer",
            Self::PlaceDevice => "place-device",
            Self::PlaceExpert => "place-expert",
            Self::MoveResource => "move-resource",
            Self::EvictResource => "evict-resource",
            Self::InterruptExecution => "interrupt-execution",
            Self::CancelExecution => "cancel-execution",
            Self::RunCalibration => "run-calibration",
            Self::PromoteStrategy => "promote-strategy",
            Self::RollbackStrategy => "rollback-strategy",
            Self::RunInference => "run-inference",
            Self::NoOp => "no-op",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutonomyPolicy {
    pub schema_version: u32,
    pub policy_id: String,
    pub version: u32,
    pub allowed_classes: Vec<AutonomyClass>,
    pub forbidden_actions: Vec<ActionKind>,
    pub strict_unknowns: bool,
    pub min_confidence_bps: u16,
    pub max_candidates: Option<usize>,
    pub max_proposals_per_planner: Option<usize>,
}

pub const AUTONOMY_POLICY_SCHEMA_VERSION: u32 = 1;

impl Default for AutonomyPolicy {
    fn default() -> Self {
        Self {
            schema_version: AUTONOMY_POLICY_SCHEMA_VERSION,
            policy_id: "balanced-default".to_string(),
            version: 1,
            allowed_classes: vec![AutonomyClass::A, AutonomyClass::B, AutonomyClass::C],
            forbidden_actions: Vec::new(),
            strict_unknowns: false,
            min_confidence_bps: 0,
            max_candidates: None,
            max_proposals_per_planner: None,
        }
    }
}

impl AutonomyPolicy {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != AUTONOMY_POLICY_SCHEMA_VERSION {
            return Err(format!(
                "unsupported autonomy policy schema {}",
                self.schema_version
            ));
        }
        if self.policy_id.trim().is_empty() || self.version == 0 {
            return Err("autonomy policy identity is empty".to_string());
        }
        if self.allowed_classes.is_empty() {
            return Err("autonomy policy allows no action class".to_string());
        }
        let unique: std::collections::BTreeSet<AutonomyClass> =
            self.allowed_classes.iter().copied().collect();
        if unique.len() != self.allowed_classes.len() {
            return Err("autonomy policy contains duplicate classes".to_string());
        }
        if self.min_confidence_bps > 10_000 {
            return Err("autonomy confidence threshold exceeds 10000 bps".to_string());
        }
        if let Some(value) = self.max_candidates {
            if value == 0 || value > 4096 {
                return Err("autonomy candidate bound is invalid".to_string());
            }
        }
        if let Some(value) = self.max_proposals_per_planner {
            if value == 0 || value > 128 {
                return Err("autonomy proposal bound is invalid".to_string());
            }
        }
        Ok(())
    }

    pub fn allows(&self, action: ActionKind, class: AutonomyClass) -> bool {
        self.allowed_classes.contains(&class) && !self.forbidden_actions.contains(&action)
    }

    /// A derived policy may be stricter, never more permissive. This check is
    /// used when a workload/profile narrows a parent policy.
    pub fn is_stricter_or_equal_than(&self, parent: &AutonomyPolicy) -> bool {
        self.allowed_classes
            .iter()
            .all(|class| parent.allowed_classes.contains(class))
            && parent
                .forbidden_actions
                .iter()
                .all(|action| self.forbidden_actions.contains(action))
            && (!parent.strict_unknowns || self.strict_unknowns)
            && self.min_confidence_bps >= parent.min_confidence_bps
            && self
                .max_candidates
                .is_none_or(|value| parent.max_candidates.is_none_or(|p| value <= p))
            && self
                .max_proposals_per_planner
                .is_none_or(|value| parent.max_proposals_per_planner.is_none_or(|p| value <= p))
    }

    pub fn derive_stricter(
        &self,
        parent: &AutonomyPolicy,
        policy_id: impl Into<String>,
        version: u32,
    ) -> Result<AutonomyPolicy, String> {
        let mut allowed_classes: Vec<AutonomyClass> = self
            .allowed_classes
            .iter()
            .copied()
            .filter(|class| parent.allowed_classes.contains(class))
            .collect();
        allowed_classes.sort();
        allowed_classes.dedup();
        let mut forbidden_actions = parent.forbidden_actions.clone();
        for action in &self.forbidden_actions {
            if !forbidden_actions.contains(action) {
                forbidden_actions.push(*action);
            }
        }
        let policy = AutonomyPolicy {
            schema_version: AUTONOMY_POLICY_SCHEMA_VERSION,
            policy_id: policy_id.into(),
            version,
            allowed_classes,
            forbidden_actions,
            strict_unknowns: parent.strict_unknowns || self.strict_unknowns,
            min_confidence_bps: parent.min_confidence_bps.max(self.min_confidence_bps),
            max_candidates: match (parent.max_candidates, self.max_candidates) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            },
            max_proposals_per_planner: match (
                parent.max_proposals_per_planner,
                self.max_proposals_per_planner,
            ) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            },
        };
        policy.validate()?;
        if !policy.is_stricter_or_equal_than(parent) {
            return Err("derived autonomy policy is more permissive".to_string());
        }
        Ok(policy)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceClaim {
    pub resource: ResourceId,
    pub mode: AccountingMode,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityRequirement {
    pub operation: CapabilityOperation,
    pub scope: CapabilityScope,
    pub required: bool,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProposedAction {
    pub action_id: String,
    pub kind: ActionKind,
    pub description: String,
    pub autonomy: AutonomyClass,
    pub reversibility: Reversibility,
    pub requirements: Vec<ResourceRequirement>,
    pub claims: Vec<ResourceClaim>,
    pub capabilities: Vec<CapabilityRequirement>,
    pub dependencies: Vec<String>,
    pub exclusions: Vec<String>,
}

impl ProposedAction {
    pub fn validate(&self) -> Result<(), String> {
        if self.action_id.trim().is_empty() {
            return Err("proposed action id is empty".to_string());
        }
        for requirement in &self.requirements {
            requirement.validate()?;
        }
        for claim in &self.claims {
            claim.resource.validate()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualityStatus {
    Pass,
    Fail,
    Unknown,
    NotRequired,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QualityRequirement {
    pub status: QualityStatus,
    pub scope: String,
    pub evidence: Vec<String>,
    pub policy: String,
}

impl QualityRequirement {
    pub fn not_required() -> Self {
        Self {
            status: QualityStatus::NotRequired,
            scope: "none".to_string(),
            evidence: Vec::new(),
            policy: "none".to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredictionRef {
    pub metric: String,
    pub value: Option<f64>,
    pub interval_low: Option<f64>,
    pub interval_high: Option<f64>,
    pub confidence_bps: Option<u16>,
    pub evidence_class: EvidenceClass,
    pub evidence: Vec<String>,
    pub abstained: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProposalMetrics {
    pub batch_tokens: u64,
    pub sequences: u32,
    pub context_tokens: u64,
    pub gpu_layers: u32,
    pub total_layers: u32,
    pub prefill_tokens: u64,
    pub predicted_decode_tokens_per_second: Option<f64>,
    pub predicted_ttft_ns: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProposalStatus {
    Proposed,
    Infeasible,
    Unsupported,
    Abstained,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlannerProposal {
    pub schema_version: u32,
    pub proposal_id: String,
    pub planner: PlannerKind,
    pub status: ProposalStatus,
    pub actions: Vec<ProposedAction>,
    pub metrics: ProposalMetrics,
    pub quality: QualityRequirement,
    pub prediction: Option<PredictionRef>,
    pub confidence_bps: Option<u16>,
    pub evidence: Vec<String>,
    pub assumptions: Vec<String>,
    pub limitations: Vec<String>,
    pub explanation: String,
    pub created_at_unix_ms: Option<u64>,
    pub expires_at_unix_ms: Option<u64>,
}

impl PlannerProposal {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != PROPOSAL_SCHEMA_VERSION {
            return Err(format!(
                "unsupported proposal schema {}",
                self.schema_version
            ));
        }
        if self.proposal_id.trim().is_empty() {
            return Err("proposal id is empty".to_string());
        }
        if let Some(confidence) = self.confidence_bps {
            if confidence > 10_000 {
                return Err("proposal confidence exceeds 10000 bps".to_string());
            }
        }
        let mut ids = std::collections::BTreeSet::new();
        for action in &self.actions {
            action.validate()?;
            if !ids.insert(action.action_id.clone()) {
                return Err(format!(
                    "duplicate action id {} in proposal {}",
                    action.action_id, self.proposal_id
                ));
            }
        }
        if self.status == ProposalStatus::Proposed && !self.evidence.is_empty() {
            // Evidence is allowed but not required for a purely structural
            // proposal; an empty list is explicitly unknown.
        }
        Ok(())
    }

    pub fn requirements(&self) -> Vec<ResourceRequirement> {
        self.actions
            .iter()
            .flat_map(|action| action.requirements.iter().cloned())
            .collect()
    }

    pub fn claims(&self) -> Vec<ResourceClaim> {
        self.actions
            .iter()
            .flat_map(|action| action.claims.iter().cloned())
            .collect()
    }

    pub fn capability_requirements(&self) -> Vec<CapabilityRequirement> {
        self.actions
            .iter()
            .flat_map(|action| action.capabilities.iter().cloned())
            .collect()
    }

    pub fn action_ids(&self) -> Vec<String> {
        self.actions
            .iter()
            .map(|action| action.action_id.clone())
            .collect()
    }

    pub fn max_autonomy(&self) -> AutonomyClass {
        self.actions
            .iter()
            .map(|action| action.autonomy)
            .max()
            .unwrap_or(AutonomyClass::A)
    }
}

/// Helper for adapters that need a stable default requirement.
pub fn requirement(
    resource: ResourceId,
    domain: MemoryDomain,
    bytes: Option<u64>,
    mode: AccountingMode,
    provenance: impl Into<String>,
) -> ResourceRequirement {
    ResourceRequirement {
        resource,
        domain,
        bytes,
        mode,
        provenance: provenance.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_intel::resource_model::ResourceKind;

    fn action(id: &str) -> ProposedAction {
        ProposedAction {
            action_id: id.to_string(),
            kind: ActionKind::NoOp,
            description: "no-op".to_string(),
            autonomy: AutonomyClass::A,
            reversibility: Reversibility::Reversible,
            requirements: vec![],
            claims: vec![],
            capabilities: vec![],
            dependencies: vec![],
            exclusions: vec![],
        }
    }

    #[test]
    fn proposal_rejects_duplicate_actions() {
        let proposal = PlannerProposal {
            schema_version: PROPOSAL_SCHEMA_VERSION,
            proposal_id: "p".to_string(),
            planner: PlannerKind::Scheduler,
            status: ProposalStatus::Proposed,
            actions: vec![action("a"), action("a")],
            metrics: ProposalMetrics::default(),
            quality: QualityRequirement::not_required(),
            prediction: None,
            confidence_bps: Some(5000),
            evidence: vec![],
            assumptions: vec![],
            limitations: vec![],
            explanation: "test".to_string(),
            created_at_unix_ms: None,
            expires_at_unix_ms: None,
        };
        assert!(proposal.validate().is_err());
    }

    #[test]
    fn requirements_flatten_actions() {
        let mut first = action("a");
        first.requirements.push(requirement(
            ResourceId::new(None, ResourceKind::KvSequence, "seq"),
            MemoryDomain::Host,
            Some(100),
            AccountingMode::Exclusive,
            "test",
        ));
        let proposal = PlannerProposal {
            schema_version: PROPOSAL_SCHEMA_VERSION,
            proposal_id: "p".to_string(),
            planner: PlannerKind::Kv,
            status: ProposalStatus::Proposed,
            actions: vec![first],
            metrics: ProposalMetrics::default(),
            quality: QualityRequirement::not_required(),
            prediction: None,
            confidence_bps: None,
            evidence: vec![],
            assumptions: vec![],
            limitations: vec![],
            explanation: "test".to_string(),
            created_at_unix_ms: None,
            expires_at_unix_ms: None,
        };
        assert_eq!(proposal.requirements().len(), 1);
    }

    #[test]
    fn derived_policy_cannot_expand_permissions() {
        let parent = AutonomyPolicy::default();
        let mut child = parent.clone();
        child.policy_id = "child".to_string();
        child.version = 2;
        child.allowed_classes = vec![AutonomyClass::A];
        child.forbidden_actions = vec![ActionKind::MoveResource];
        child.strict_unknowns = true;
        child.min_confidence_bps = 8_000;
        let derived = child.derive_stricter(&parent, "derived", 3).unwrap();
        assert!(derived.is_stricter_or_equal_than(&parent));
        assert!(!derived.allows(ActionKind::MoveResource, AutonomyClass::A));

        let mut permissive = parent.clone();
        permissive.allowed_classes = vec![
            AutonomyClass::A,
            AutonomyClass::B,
            AutonomyClass::C,
            AutonomyClass::D,
        ];
        let narrowed = permissive.derive_stricter(&parent, "narrowed", 2).unwrap();
        assert!(!narrowed.allowed_classes.contains(&AutonomyClass::D));
    }
}
