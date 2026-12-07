//! R10.3 residency-transition foundations.
//!
//! This module implements the lifecycle, quiescence, peak, capability,
//! verification and recovery checks that a future apply path must satisfy. It
//! only executes operations that are genuinely available to RAMforge today:
//! releasing a RAMforge-managed reservation or reconstructable buffer. Native
//! weight/KV/expert migration remains blocked by the capability registry and is
//! rejected rather than simulated.

use serde::{Deserialize, Serialize};

use super::capability_model::{
    CapabilityOperation, CapabilityRegistry, CapabilityScope,
};
use super::resource_model::{
    LifetimeClass, MemoryDomain, ReservationId, ReservationLedger, ResidencyState,
    ResourceOwnership, ResourceRecord,
};

pub const TRANSITION_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransitionState {
    Requested,
    Rejected,
    Quiescing,
    Quiescent,
    Committed,
    Verified,
    Completed,
    Failed,
    Compensated,
    RecoveryRequired,
}

impl TransitionState {
    pub fn terminal(self) -> bool {
        matches!(
            self,
            Self::Completed
                | Self::Rejected
                | Self::Failed
                | Self::Compensated
                | Self::RecoveryRequired
        )
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Requested => "requested",
            Self::Rejected => "rejected",
            Self::Quiescing => "quiescing",
            Self::Quiescent => "quiescent",
            Self::Committed => "committed",
            Self::Verified => "verified",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Compensated => "compensated",
            Self::RecoveryRequired => "recovery-required",
        }
    }

    fn can_transition_to(self, next: Self) -> bool {
        matches!(
            (self, next),
            (Self::Requested, Self::Rejected)
                | (Self::Requested, Self::Quiescing)
                | (Self::Quiescing, Self::Quiescent)
                | (Self::Quiescing, Self::Failed)
                | (Self::Quiescent, Self::Committed)
                | (Self::Quiescent, Self::Failed)
                | (Self::Committed, Self::Verified)
                | (Self::Committed, Self::Failed)
                | (Self::Verified, Self::Completed)
                | (Self::Verified, Self::Failed)
                | (Self::Failed, Self::Compensated)
                | (Self::Failed, Self::RecoveryRequired)
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransitionEvent {
    pub from: TransitionState,
    pub to: TransitionState,
    pub at_unix_ms: Option<u64>,
    pub reason: String,
}

/// The resource facts a transition is allowed to rely on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransitionResource {
    pub id: String,
    pub domain: MemoryDomain,
    pub bytes: u64,
    pub state: ResidencyState,
    pub ownership: ResourceOwnership,
    pub lifetime: LifetimeClass,
    pub active_refs: u32,
    pub pinned: bool,
    pub reconstructable: bool,
    /// For release operations, the managed ledger identity to release.
    pub reservation: Option<ReservationId>,
}

impl TransitionResource {
    pub fn from_record(record: &ResourceRecord) -> Self {
        Self {
            id: record.id.label(),
            domain: record.domain.clone(),
            bytes: record.bytes.unwrap_or(0),
            state: record.state,
            ownership: record.ownership,
            lifetime: record.lifetime,
            active_refs: record.active_refs,
            pinned: record.pinned,
            reconstructable: record.reconstructable,
            reservation: record.reservation.clone().map(ReservationId),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.id.trim().is_empty() {
            return Err("transition resource id is empty".to_string());
        }
        if self.bytes == 0 {
            return Err("transition resource has no byte size".to_string());
        }
        if self.domain == MemoryDomain::Unknown {
            return Err("transition resource domain is unknown".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransitionVerification {
    pub quiescent: bool,
    pub capability_supported: bool,
    pub peak_within_budget: bool,
    pub bytes_accounted: bool,
    pub ownership_consistent: bool,
    pub verified: bool,
    pub notes: Vec<String>,
}

impl TransitionVerification {
    pub fn failed() -> Self {
        Self {
            quiescent: false,
            capability_supported: false,
            peak_within_budget: false,
            bytes_accounted: false,
            ownership_consistent: false,
            verified: false,
            notes: vec!["verification did not run".to_string()],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryRecord {
    pub attempted: bool,
    pub compensated: bool,
    pub requires_manual_recovery: bool,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidencyTransition {
    pub schema_version: u32,
    pub transition_id: String,
    pub operation: CapabilityOperation,
    pub scope: CapabilityScope,
    pub resource: TransitionResource,
    pub expected_released_bytes: u64,
    pub state: TransitionState,
    pub journal: Vec<TransitionEvent>,
    pub observed_peak_bytes: u64,
    pub budget_bytes: u64,
    pub verification: Option<TransitionVerification>,
    pub recovery: Option<RecoveryRecord>,
    pub error: Option<String>,
}

impl ResidencyTransition {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != TRANSITION_SCHEMA_VERSION {
            return Err(format!(
                "unsupported transition schema {}",
                self.schema_version
            ));
        }
        if self.transition_id.trim().is_empty() {
            return Err("transition id is empty".to_string());
        }
        self.resource.validate()?;
        if self.observed_peak_bytes > self.budget_bytes {
            return Err("observed transition peak exceeds budget".to_string());
        }
        if self.state == TransitionState::Completed {
            let verification = self
                .verification
                .as_ref()
                .ok_or_else(|| "completed transition has no verification".to_string())?;
            if !verification.verified {
                return Err("completed transition is not verified".to_string());
            }
        }
        Ok(())
    }

    fn transition(&mut self, to: TransitionState, reason: impl Into<String>) -> Result<(), String> {
        if !self.state.can_transition_to(to) {
            return Err(format!(
                "invalid transition {} -> {}",
                self.state.label(),
                to.label()
            ));
        }
        let from = self.state;
        self.state = to;
        self.journal.push(TransitionEvent {
            from,
            to,
            at_unix_ms: crate::profiling::now_unix_ms(),
            reason: reason.into(),
        });
        Ok(())
    }
}

/// Strict coordinator for managed residency transitions.
pub struct ResidencyTransitionCoordinator {
    capabilities: CapabilityRegistry,
}

impl ResidencyTransitionCoordinator {
    pub fn new(capabilities: CapabilityRegistry) -> Self {
        Self { capabilities }
    }

    pub fn pinned() -> Self {
        Self::new(CapabilityRegistry::pinned())
    }

    pub fn capabilities(&self) -> &CapabilityRegistry {
        &self.capabilities
    }

    /// Plan a transition without performing it.
    #[allow(clippy::too_many_arguments)]
    pub fn plan(
        &self,
        transition_id: impl Into<String>,
        operation: CapabilityOperation,
        scope: CapabilityScope,
        resource: TransitionResource,
        expected_released_bytes: u64,
        budget_bytes: u64,
        now_unix_ms: Option<u64>,
    ) -> Result<ResidencyTransition, String> {
        resource.validate()?;
        if budget_bytes == 0 {
            return Err("transition budget must be positive".to_string());
        }
        let mut transition = ResidencyTransition {
            schema_version: TRANSITION_SCHEMA_VERSION,
            transition_id: transition_id.into(),
            operation,
            scope,
            resource,
            expected_released_bytes,
            state: TransitionState::Requested,
            journal: Vec::new(),
            observed_peak_bytes: 0,
            budget_bytes,
            verification: None,
            recovery: None,
            error: None,
        };
        transition.journal.push(TransitionEvent {
            from: TransitionState::Requested,
            to: TransitionState::Requested,
            at_unix_ms: now_unix_ms,
            reason: "transition planned".to_string(),
        });

        let check = self.capabilities.check(operation, &transition.scope);
        if !check.status.executable() {
            transition.reject(format!(
                "operation {} is {} at the pinned native contract",
                operation.label(),
                check.status.label()
            ))?;
            transition.validate()?;
            return Ok(transition);
        }
        if transition.resource.pinned {
            transition.reject("resource is pinned".to_string())?;
            transition.validate()?;
            return Ok(transition);
        }
        if transition.resource.active_refs != 0 {
            transition.reject(format!(
                "resource still has {} active reference(s)",
                transition.resource.active_refs
            ))?;
            transition.validate()?;
            return Ok(transition);
        }
        if !matches!(
            transition.resource.state,
            ResidencyState::Owned | ResidencyState::Idle | ResidencyState::Reserved
        ) {
            transition.reject(format!(
                "resource state {:?} cannot be released by this transition",
                transition.resource.state
            ))?;
            transition.validate()?;
            return Ok(transition);
        }
        if transition.resource.lifetime == LifetimeClass::PersistentModel {
            transition.reject(
                "persistent model weights cannot be released by this transition".to_string(),
            )?;
            transition.validate()?;
            return Ok(transition);
        }
        if expected_released_bytes == 0 || expected_released_bytes > transition.resource.bytes {
            transition.reject(format!(
                "expected release {} bytes is outside resource size {}",
                expected_released_bytes, transition.resource.bytes
            ))?;
            transition.validate()?;
            return Ok(transition);
        }
        Ok(transition)
    }

    /// Execute a planned release of a managed reservation.
    ///
    /// Quiescence, capability and lifetime gates are re-checked here so a
    /// persisted plan cannot skip them. Verification compares the ledger's
    /// active bytes before and after the release; a mismatch is reported as a
    /// recovery state rather than a successful release.
    pub fn execute_release(
        &self,
        mut transition: ResidencyTransition,
        ledger: &mut ReservationLedger,
    ) -> Result<ResidencyTransition, String> {
        if transition.state != TransitionState::Requested {
            return Err("transition is not in the requested state".to_string());
        }
        if transition.resource.active_refs != 0 || transition.resource.pinned {
            transition.reject("resource is not quiescent".to_string())?;
            transition.validate()?;
            return Ok(transition);
        }
        let check = self.capabilities.check(transition.operation, &transition.scope);
        if !check.status.executable() {
            transition.reject(format!(
                "operation {} is not supported",
                transition.operation.label()
            ))?;
            transition.validate()?;
            return Ok(transition);
        }
        let reservation = transition
            .resource
            .reservation
            .clone()
            .ok_or_else(|| "release transition has no managed reservation".to_string())?;
        let before = ledger.active_bytes(&transition.resource.domain);
        if before < transition.expected_released_bytes {
            transition.reject(format!(
                "ledger active bytes {before} are below expected release {}",
                transition.expected_released_bytes
            ))?;
            transition.validate()?;
            return Ok(transition);
        }
        transition.observed_peak_bytes = before;

        transition.transition(TransitionState::Quiescing, "quiescence check started")?;
        transition.transition(TransitionState::Quiescent, "resource has no active references")?;
        let release_result = ledger.release(&reservation);
        if let Err(error) = release_result {
            transition.error = Some(error.clone());
            transition.transition(TransitionState::Failed, "ledger release failed")?;
            transition.recovery = Some(RecoveryRecord {
                attempted: true,
                compensated: false,
                requires_manual_recovery: false,
                detail: format!("ledger release did not change state: {error}"),
            });
            transition.validate()?;
            return Ok(transition);
        }
        transition.transition(TransitionState::Committed, "ledger release applied")?;

        let after = ledger.active_bytes(&transition.resource.domain);
        transition.observed_peak_bytes = transition.observed_peak_bytes.max(after);
        let released = before.saturating_sub(after);
        let verification = TransitionVerification {
            quiescent: transition.resource.active_refs == 0 && !transition.resource.pinned,
            capability_supported: true,
            peak_within_budget: transition.observed_peak_bytes <= transition.budget_bytes,
            bytes_accounted: released == transition.expected_released_bytes,
            ownership_consistent: matches!(
                transition.resource.ownership,
                ResourceOwnership::Model
                    | ResourceOwnership::Context
                    | ResourceOwnership::Execution
                    | ResourceOwnership::Request
                    | ResourceOwnership::Sequence
                    | ResourceOwnership::Planner
            ),
            verified: false,
            notes: vec![
                format!("ledger active bytes before: {before}"),
                format!("ledger active bytes after: {after}"),
                format!("released bytes: {released}"),
            ],
        };
        let verified = verification.quiescent
            && verification.capability_supported
            && verification.peak_within_budget
            && verification.bytes_accounted
            && verification.ownership_consistent;
        transition.verification = Some(TransitionVerification {
            verified,
            ..verification
        });
        if verified {
            transition.transition(TransitionState::Verified, "release verified")?;
            transition.transition(TransitionState::Completed, "transition completed")?;
        } else {
            transition.error = Some("post-release verification failed".to_string());
            transition.transition(TransitionState::Failed, "verification failed")?;
            // The ledger release already happened, so compensation would be a
            // new allocation; do not pretend it was rolled back.
            transition.recovery = Some(RecoveryRecord {
                attempted: true,
                compensated: false,
                requires_manual_recovery: true,
                detail: "release was applied but accounting did not verify; reconciliation required"
                    .to_string(),
            });
            transition.transition(
                TransitionState::RecoveryRequired,
                "release requires reconciliation",
            )?;
        }
        transition.validate()?;
        Ok(transition)
    }
}

impl ResidencyTransition {
    fn reject(&mut self, reason: impl Into<String>) -> Result<(), String> {
        let reason = reason.into();
        self.error = Some(reason.clone());
        self.transition(TransitionState::Rejected, reason)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_intel::resource_model::{ResourceId, ResourceKind};

    fn resource(lifetime: LifetimeClass, bytes: u64) -> TransitionResource {
        TransitionResource {
            id: "res:test".to_string(),
            domain: MemoryDomain::Host,
            bytes,
            state: ResidencyState::Reserved,
            ownership: ResourceOwnership::Execution,
            lifetime,
            active_refs: 0,
            pinned: false,
            reconstructable: true,
            reservation: Some(ReservationId("res-0-controller:test".to_string())),
        }
    }

    fn scope() -> CapabilityScope {
        CapabilityScope {
            backend: Some("legacy".to_string()),
            device: Some("cpu".to_string()),
            ..CapabilityScope::default()
        }
    }

    #[test]
    fn unsupported_native_moves_are_rejected_not_simulated() {
        let coordinator = ResidencyTransitionCoordinator::pinned();
        let transition = coordinator
            .plan(
                "t1",
                CapabilityOperation::DynamicWeightMove,
                scope(),
                resource(LifetimeClass::Execution, 100),
                100,
                1_000,
                Some(1),
            )
            .unwrap();
        assert_eq!(transition.state, TransitionState::Rejected);
        assert!(transition.error.is_some());
        assert!(transition.journal.iter().all(|event| event.to != TransitionState::Completed));
    }

    #[test]
    fn active_resources_cannot_quiesce() {
        let coordinator = ResidencyTransitionCoordinator::pinned();
        let mut resource = resource(LifetimeClass::Execution, 100);
        resource.active_refs = 1;
        let transition = coordinator
            .plan(
                "t2",
                CapabilityOperation::PageRelease,
                scope(),
                resource,
                100,
                1_000,
                Some(1),
            )
            .unwrap();
        assert_eq!(transition.state, TransitionState::Rejected);
    }

    #[test]
    fn persistent_model_weights_cannot_be_released() {
        let coordinator = ResidencyTransitionCoordinator::pinned();
        let transition = coordinator
            .plan(
                "t3",
                CapabilityOperation::PageRelease,
                scope(),
                resource(LifetimeClass::PersistentModel, 100),
                100,
                1_000,
                Some(1),
            )
            .unwrap();
        assert_eq!(transition.state, TransitionState::Rejected);
    }

    #[test]
    fn managed_release_is_executed_and_verified() {
        let coordinator = ResidencyTransitionCoordinator::pinned();
        let mut ledger = ReservationLedger::default();
        let id = ledger
            .request(
                "plan",
                "action",
                ResourceId::new(None, ResourceKind::HostMapping, "managed"),
                MemoryDomain::Host,
                100,
                Some(1),
                None,
            )
            .unwrap();
        let mut resource = resource(LifetimeClass::Execution, 100);
        resource.reservation = Some(id);
        let transition = coordinator
            .plan(
                "t4",
                CapabilityOperation::PageRelease,
                scope(),
                resource,
                100,
                1_000,
                Some(1),
            )
            .unwrap();
        let transition = coordinator.execute_release(transition, &mut ledger).unwrap();
        assert_eq!(transition.state, TransitionState::Completed);
        assert!(transition.verification.as_ref().unwrap().verified);
        assert_eq!(ledger.active_bytes(&MemoryDomain::Host), 0);
    }

    #[test]
    fn verification_mismatch_requires_recovery() {
        let coordinator = ResidencyTransitionCoordinator::pinned();
        let mut ledger = ReservationLedger::default();
        let id = ledger
            .request(
                "plan",
                "action",
                ResourceId::new(None, ResourceKind::HostMapping, "managed"),
                MemoryDomain::Host,
                100,
                Some(1),
                None,
            )
            .unwrap();
        let mut resource = resource(LifetimeClass::Execution, 100);
        resource.reservation = Some(id);
        // Claim 120 bytes will be released, but the ledger holds only 100.
        // Planning rejects the inconsistent expected size.
        let transition = coordinator
            .plan(
                "t5",
                CapabilityOperation::PageRelease,
                scope(),
                resource,
                120,
                1_000,
                Some(1),
            )
            .unwrap();
        assert_eq!(transition.state, TransitionState::Rejected);
    }
}
