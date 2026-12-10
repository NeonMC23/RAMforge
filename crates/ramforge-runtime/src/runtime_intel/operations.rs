//! Durable global-operation lifecycle reconstructed from the existing journal.
//!
//! The journal remains the only durable source of facts. This registry is a
//! deterministic projection of operation records, not a second persistence
//! layer. Every operation record carries its full serialized state in the
//! journal `detail` field so restart reconstruction does not need side tables.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::supervisor::{JournalKind, JournalRecord};
use super::unified::{GlobalOperationKind, SupervisionVerdict};

pub const OPERATION_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlobalOperationState {
    Proposed,
    Selected,
    Rejected,
    Deferred,
    Abstained,
    Authorized,
    Completed,
    Failed,
    Cancelled,
    Expired,
}

impl GlobalOperationState {
    pub fn terminal(self) -> bool {
        matches!(
            self,
            Self::Rejected
                | Self::Deferred
                | Self::Abstained
                | Self::Completed
                | Self::Failed
                | Self::Cancelled
                | Self::Expired
        )
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Proposed => "proposed",
            Self::Selected => "selected",
            Self::Rejected => "rejected",
            Self::Deferred => "deferred",
            Self::Abstained => "abstained",
            Self::Authorized => "authorized",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::Expired => "expired",
        }
    }

    fn can_transition_to(self, next: Self) -> bool {
        if self.terminal() {
            return false;
        }
        matches!(
            (self, next),
            (
                Self::Proposed,
                Self::Selected
                    | Self::Rejected
                    | Self::Deferred
                    | Self::Abstained
                    | Self::Expired
            ) | (
                Self::Selected,
                Self::Authorized | Self::Cancelled | Self::Expired
            ) | (
                Self::Authorized,
                Self::Completed | Self::Failed | Self::Cancelled | Self::Expired
            )
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlobalOperationRecord {
    pub schema_version: u32,
    pub operation_id: String,
    pub proposal_id: String,
    pub workload_id: String,
    pub kind: GlobalOperationKind,
    pub source: String,
    pub state: GlobalOperationState,
    pub decision: Option<SupervisionVerdict>,
    pub authorization: Option<String>,
    pub created_sequence: u64,
    pub updated_sequence: u64,
    pub expiry_unix_ms: Option<u64>,
    pub detail: Option<String>,
}

impl GlobalOperationRecord {
    pub fn proposal(
        operation_id: impl Into<String>,
        proposal_id: impl Into<String>,
        workload_id: impl Into<String>,
        kind: GlobalOperationKind,
        source: impl Into<String>,
        created_sequence: u64,
        expiry_unix_ms: Option<u64>,
    ) -> Self {
        let operation_id = operation_id.into();
        let proposal_id = proposal_id.into();
        Self {
            schema_version: OPERATION_SCHEMA_VERSION,
            operation_id,
            proposal_id,
            workload_id: workload_id.into(),
            kind,
            source: source.into(),
            state: GlobalOperationState::Proposed,
            decision: None,
            authorization: None,
            created_sequence,
            updated_sequence: created_sequence,
            expiry_unix_ms,
            detail: None,
        }
    }

    pub fn transition(
        &mut self,
        state: GlobalOperationState,
        sequence: u64,
        decision: Option<SupervisionVerdict>,
        authorization: Option<String>,
        detail: Option<String>,
    ) -> Result<(), String> {
        if !self.state.can_transition_to(state) {
            return Err(format!(
                "illegal operation transition {} -> {} for {}",
                self.state.label(),
                state.label(),
                self.operation_id
            ));
        }
        if sequence <= self.updated_sequence && self.updated_sequence != 0 {
            return Err(format!(
                "operation {} sequence did not advance ({sequence})",
                self.operation_id
            ));
        }
        self.state = state;
        self.updated_sequence = sequence;
        if decision.is_some() {
            self.decision = decision;
        }
        if authorization.is_some() {
            self.authorization = authorization;
        }
        if detail.is_some() {
            self.detail = detail;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct GlobalOperationRegistry {
    pub operations: BTreeMap<String, GlobalOperationRecord>,
    pub conflicts: Vec<String>,
}

impl GlobalOperationRegistry {
    pub fn from_journal(records: &[JournalRecord]) -> Self {
        let mut registry = Self::default();
        for record in records {
            if !operation_record_kind(record.kind) {
                continue;
            }
            let Some(detail) = record.detail.as_deref() else {
                registry
                    .conflicts
                    .push(format!("operation record {} missing detail", record.sequence));
                continue;
            };
            match serde_json::from_str::<GlobalOperationRecord>(detail) {
                Ok(operation) => {
                    if let Err(error) = registry.ingest(operation) {
                        registry.conflicts.push(error);
                    }
                }
                Err(error) => registry.conflicts.push(format!(
                    "operation record {} is not decodable: {error}",
                    record.sequence
                )),
            }
        }
        registry
    }

    fn ingest(&mut self, operation: GlobalOperationRecord) -> Result<(), String> {
        if operation.schema_version != OPERATION_SCHEMA_VERSION {
            return Err(format!(
                "operation {} has unsupported schema {}",
                operation.operation_id, operation.schema_version
            ));
        }
        match self.operations.get(&operation.operation_id) {
            Some(existing) => {
                if existing.state.terminal() {
                    return Err(format!(
                        "terminal operation {} cannot be modified",
                        operation.operation_id
                    ));
                }
                if operation.updated_sequence <= existing.updated_sequence {
                    return Err(format!(
                        "operation {} sequence regressed",
                        operation.operation_id
                    ));
                }
                if !existing.state.can_transition_to(operation.state) {
                    return Err(format!(
                        "illegal operation transition {} -> {} for {}",
                        existing.state.label(),
                        operation.state.label(),
                        operation.operation_id
                    ));
                }
                self.operations.insert(operation.operation_id.clone(), operation);
            }
            None => {
                if operation.state != GlobalOperationState::Proposed {
                    return Err(format!(
                        "operation {} appeared without a proposal record",
                        operation.operation_id
                    ));
                }
                self.operations
                    .insert(operation.operation_id.clone(), operation);
            }
        }
        Ok(())
    }

    pub fn get(&self, operation_id: &str) -> Option<&GlobalOperationRecord> {
        self.operations.get(operation_id)
    }

    pub fn active(&self) -> Vec<&GlobalOperationRecord> {
        self.operations
            .values()
            .filter(|operation| !operation.state.terminal())
            .collect()
    }

    pub fn verify(&self) -> Vec<String> {
        let mut problems = self.conflicts.clone();
        for operation in self.operations.values() {
            if operation.updated_sequence < operation.created_sequence {
                problems.push(format!(
                    "operation {} updated before creation",
                    operation.operation_id
                ));
            }
            if operation.state == GlobalOperationState::Selected
                && operation.decision != Some(SupervisionVerdict::Admit)
            {
                problems.push(format!(
                    "operation {} selected without admit decision",
                    operation.operation_id
                ));
            }
        }
        problems
    }
}

pub fn operation_record_kind(kind: JournalKind) -> bool {
    matches!(
        kind,
        JournalKind::OperationProposed
            | JournalKind::OperationArbitrated
            | JournalKind::OperationAuthorized
            | JournalKind::OperationCompleted
            | JournalKind::OperationFailed
            | JournalKind::OperationCancelled
            | JournalKind::OperationExpired
    )
}

pub fn state_for_kind(kind: JournalKind) -> Option<GlobalOperationState> {
    match kind {
        JournalKind::OperationProposed => Some(GlobalOperationState::Proposed),
        JournalKind::OperationAuthorized => Some(GlobalOperationState::Authorized),
        JournalKind::OperationCompleted => Some(GlobalOperationState::Completed),
        JournalKind::OperationFailed => Some(GlobalOperationState::Failed),
        JournalKind::OperationCancelled => Some(GlobalOperationState::Cancelled),
        JournalKind::OperationExpired => Some(GlobalOperationState::Expired),
        JournalKind::OperationArbitrated => None,
        _ => None,
    }
}

pub fn verdict_state(verdict: SupervisionVerdict) -> GlobalOperationState {
    match verdict {
        SupervisionVerdict::Admit => GlobalOperationState::Selected,
        SupervisionVerdict::Reject => GlobalOperationState::Rejected,
        SupervisionVerdict::Defer => GlobalOperationState::Deferred,
        SupervisionVerdict::Abstain => GlobalOperationState::Abstained,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_intel::supervisor::JOURNAL_SCHEMA_VERSION;

    fn journal_record(sequence: u64, kind: JournalKind, operation: &GlobalOperationRecord) -> JournalRecord {
        JournalRecord {
            schema_version: JOURNAL_SCHEMA_VERSION,
            record_id: format!("rec-{sequence}"),
            sequence,
            kind,
            at_unix_ms: None,
            supervisor_id: "sup".to_string(),
            workload_id: Some(operation.workload_id.clone()),
            session_id: None,
            plan_id: Some(operation.operation_id.clone()),
            outcome: Some(operation.state.label().to_string()),
            detail: Some(serde_json::to_string(operation).unwrap()),
        }
    }

    fn proposed() -> GlobalOperationRecord {
        GlobalOperationRecord::proposal(
            "w1:restart:1",
            "w1:proposal",
            "w1",
            GlobalOperationKind::RecoveryRestart,
            "test",
            1,
            None,
        )
    }

    #[test]
    fn registry_reconstructs_lifecycle_and_rejects_terminal_rewrites() {
        let mut operation = proposed();
        let mut records = vec![journal_record(1, JournalKind::OperationProposed, &operation)];
        operation
            .transition(
                GlobalOperationState::Selected,
                2,
                Some(SupervisionVerdict::Admit),
                Some("manual".to_string()),
                None,
            )
            .unwrap();
        records.push(journal_record(2, JournalKind::OperationArbitrated, &operation));
        operation
            .transition(
                GlobalOperationState::Authorized,
                3,
                Some(SupervisionVerdict::Admit),
                Some("manual".to_string()),
                None,
            )
            .unwrap();
        records.push(journal_record(3, JournalKind::OperationAuthorized, &operation));
        operation
            .transition(
                GlobalOperationState::Completed,
                4,
                Some(SupervisionVerdict::Admit),
                None,
                None,
            )
            .unwrap();
        records.push(journal_record(4, JournalKind::OperationCompleted, &operation));
        let registry = GlobalOperationRegistry::from_journal(&records);
        assert!(registry.verify().is_empty());
        assert_eq!(
            registry.get("w1:restart:1").unwrap().state,
            GlobalOperationState::Completed
        );
        // A terminal operation cannot be rewritten.
        let mut rewritten = operation.clone();
        rewritten.state = GlobalOperationState::Failed;
        rewritten.updated_sequence = 5;
        records.push(journal_record(5, JournalKind::OperationFailed, &rewritten));
        let registry = GlobalOperationRegistry::from_journal(&records);
        assert!(!registry.verify().is_empty());
    }

    #[test]
    fn registry_rejects_unproposed_and_illegal_transitions() {
        let mut operation = proposed();
        operation.state = GlobalOperationState::Selected;
        operation.updated_sequence = 2;
        let records = vec![journal_record(2, JournalKind::OperationArbitrated, &operation)];
        let registry = GlobalOperationRegistry::from_journal(&records);
        assert!(!registry.verify().is_empty());

        let mut operation = proposed();
        let mut records = vec![journal_record(1, JournalKind::OperationProposed, &operation)];
        operation.state = GlobalOperationState::Completed;
        operation.updated_sequence = 2;
        records.push(journal_record(2, JournalKind::OperationCompleted, &operation));
        let registry = GlobalOperationRegistry::from_journal(&records);
        assert!(!registry.verify().is_empty());
    }

    #[test]
    fn duplicate_sequence_does_not_advance_state() {
        let mut operation = proposed();
        let records = vec![
            journal_record(1, JournalKind::OperationProposed, &operation),
            journal_record(1, JournalKind::OperationProposed, &operation),
        ];
        operation.detail = Some("tampered".to_string());
        let registry = GlobalOperationRegistry::from_journal(&records);
        assert!(!registry.verify().is_empty());
        assert_eq!(
            registry.get("w1:restart:1").unwrap().state,
            GlobalOperationState::Proposed
        );
    }
}
