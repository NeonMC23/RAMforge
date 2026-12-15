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
    /// Opaque durable context (for example the baseline configuration of a
    /// pending adaptation transaction) used for crash recovery.
    #[serde(default)]
    pub context: Option<String>,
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
            context: None,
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OperationRegistrySnapshot {
    pub schema_version: u32,
    #[serde(default)]
    pub generation: u64,
    #[serde(default)]
    pub previous_generation: Option<u64>,
    pub journal_sequence: u64,
    pub checksum: u64,
    pub created_at_unix_ms: u64,
    pub operations: BTreeMap<String, GlobalOperationRecord>,
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn snapshot_files(journal_path: &std::path::Path) -> (std::path::PathBuf, std::path::PathBuf) {
    (
        std::path::PathBuf::from(format!("{}.ops.json", journal_path.to_string_lossy())),
        std::path::PathBuf::from(format!("{}.ops.manifest", journal_path.to_string_lossy())),
    )
}

fn generation_file(journal_path: &std::path::Path, generation: u64) -> std::path::PathBuf {
    std::path::PathBuf::from(format!(
        "{}.ops.gen.{}",
        journal_path.to_string_lossy(),
        generation
    ))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OperationRegistryManifest {
    pub schema_version: u32,
    pub generation: u64,
    pub previous_generation: Option<u64>,
    pub journal_sequence: u64,
    pub checksum: u64,
}

fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        }
    }
    let temp = std::path::PathBuf::from(format!(
        "{}.tmp.{}",
        path.to_string_lossy(),
        std::process::id()
    ));
    use std::io::Write;
    let mut file = std::fs::File::create(&temp).map_err(|error| error.to_string())?;
    file.write_all(bytes)
        .and_then(|_| file.sync_all())
        .map_err(|error| error.to_string())?;
    std::fs::rename(&temp, path).map_err(|error| error.to_string())?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            if let Ok(directory) = std::fs::File::open(parent) {
                let _ = directory.sync_all();
            }
        }
    }
    Ok(())
}

fn snapshot_checksum(snapshot: &OperationRegistrySnapshot) -> Result<u64, String> {
    let mut check = snapshot.clone();
    check.checksum = 0;
    let body = serde_json::to_vec(&check).map_err(|error| error.to_string())?;
    Ok(fnv1a(&body))
}

fn load_manifest(journal_path: &std::path::Path) -> Result<Option<OperationRegistryManifest>, String> {
    let (_, manifest_path) = snapshot_files(journal_path);
    if !manifest_path.exists() {
        return Ok(None);
    }
    let bytes = std::fs::read(&manifest_path).map_err(|error| error.to_string())?;
    let manifest: OperationRegistryManifest =
        serde_json::from_slice(&bytes).map_err(|error| format!("operation manifest: {error}"))?;
    if manifest.schema_version != OPERATION_SCHEMA_VERSION {
        return Err(format!(
            "unsupported operation manifest schema {}",
            manifest.schema_version
        ));
    }
    Ok(Some(manifest))
}

pub fn save_registry_snapshot(
    journal_path: &std::path::Path,
    registry: &GlobalOperationRegistry,
    journal_sequence: u64,
) -> Result<OperationRegistrySnapshot, String> {
    save_registry_snapshot_with_hook(journal_path, registry, journal_sequence, &mut |_| {})
}

pub fn save_registry_snapshot_with_hook(
    journal_path: &std::path::Path,
    registry: &GlobalOperationRegistry,
    journal_sequence: u64,
    hook: &mut dyn FnMut(&str),
) -> Result<OperationRegistrySnapshot, String> {
    let previous = load_manifest(journal_path)?;
    let generation = previous
        .as_ref()
        .map(|manifest| manifest.generation.saturating_add(1))
        .unwrap_or(1);
    let mut snapshot = OperationRegistrySnapshot {
        schema_version: OPERATION_SCHEMA_VERSION,
        generation,
        previous_generation: previous.as_ref().map(|manifest| manifest.generation),
        journal_sequence,
        checksum: 0,
        created_at_unix_ms: crate::profiling::now_unix_ms().unwrap_or(0),
        operations: registry.operations.clone(),
    };
    snapshot.checksum = snapshot_checksum(&snapshot)?;
    let bytes = serde_json::to_vec(&snapshot).map_err(|error| error.to_string())?;
    let generation_path = generation_file(journal_path, generation);
    hook("registry-before-generation");
    write_atomic(&generation_path, &bytes)?;
    hook("registry-after-generation");
    let manifest = OperationRegistryManifest {
        schema_version: OPERATION_SCHEMA_VERSION,
        generation,
        previous_generation: snapshot.previous_generation,
        journal_sequence,
        checksum: snapshot.checksum,
    };
    let manifest_bytes = serde_json::to_vec(&manifest).map_err(|error| error.to_string())?;
    let (_, manifest_path) = snapshot_files(journal_path);
    hook("registry-before-manifest");
    write_atomic(&manifest_path, &manifest_bytes)?;
    hook("registry-after-manifest");
    let (primary, _) = snapshot_files(journal_path);
    hook("registry-before-primary");
    write_atomic(&primary, &bytes)?;
    hook("registry-after-primary");
    cleanup_registry_generations(journal_path, generation);
    hook("registry-after-cleanup");
    Ok(snapshot)
}

fn cleanup_registry_generations(journal_path: &std::path::Path, current: u64) {
    let keep_from = current.saturating_sub(2);
    if let Some(parent) = journal_path.parent() {
        let parent = if parent.as_os_str().is_empty() {
            std::path::Path::new(".")
        } else {
            parent
        };
        let prefix = format!(
            "{}.ops.gen.",
            journal_path
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_default()
        );
        if let Ok(entries) = std::fs::read_dir(parent) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if let Some(suffix) = name.strip_prefix(&prefix) {
                    if let Ok(generation) = suffix.parse::<u64>() {
                        if generation < keep_from {
                            let _ = std::fs::remove_file(entry.path());
                        }
                    }
                }
            }
        }
    }
}

fn read_snapshot_file(path: &std::path::Path) -> Result<OperationRegistrySnapshot, String> {
    let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
    let snapshot: OperationRegistrySnapshot =
        serde_json::from_slice(&bytes).map_err(|error| format!("operation snapshot: {error}"))?;
    if snapshot.schema_version != OPERATION_SCHEMA_VERSION {
        return Err(format!(
            "unsupported operation snapshot schema {}",
            snapshot.schema_version
        ));
    }
    if snapshot_checksum(&snapshot)? != snapshot.checksum {
        return Err("operation snapshot checksum mismatch".to_string());
    }
    Ok(snapshot)
}

pub fn load_registry_snapshot(
    journal_path: &std::path::Path,
) -> Result<Option<OperationRegistrySnapshot>, String> {
    let manifest = load_manifest(journal_path)?;
    if let Some(manifest) = manifest {
        let mut candidates = vec![manifest.generation];
        if let Some(previous) = manifest.previous_generation {
            candidates.push(previous);
        }
        let mut errors = Vec::new();
        for generation in candidates {
            match read_snapshot_file(&generation_file(journal_path, generation)) {
                Ok(snapshot) => {
                    if snapshot.journal_sequence > manifest.journal_sequence
                        && generation == manifest.generation
                    {
                        errors.push(format!(
                            "generation {generation} sequence {} exceeds manifest {}",
                            snapshot.journal_sequence, manifest.journal_sequence
                        ));
                        continue;
                    }
                    return Ok(Some(snapshot));
                }
                Err(error) => errors.push(error),
            }
        }
        let (primary, _) = snapshot_files(journal_path);
        if primary.exists() {
            if let Ok(snapshot) = read_snapshot_file(&primary) {
                return Ok(Some(snapshot));
            }
        }
        return Err(format!(
            "no valid operation registry generation: {}",
            errors.join("; ")
        ));
    }
    let (primary, _) = snapshot_files(journal_path);
    if !primary.exists() {
        return Ok(None);
    }
    read_snapshot_file(&primary).map(Some)
}

impl GlobalOperationRegistry {
    pub fn from_snapshot_and_journal(
        snapshot: Option<&OperationRegistrySnapshot>,
        records: &[JournalRecord],
    ) -> Self {
        let mut registry = match snapshot {
            Some(snapshot) => Self {
                operations: snapshot.operations.clone(),
                conflicts: Vec::new(),
            },
            None => Self::default(),
        };
        let boundary = snapshot.map(|snapshot| snapshot.journal_sequence).unwrap_or(0);
        for record in records.iter().filter(|record| record.sequence > boundary) {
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

    #[test]
    fn snapshot_round_trips_and_replays_journal_tail() {
        let journal_path = std::env::temp_dir().join(format!(
            "ramforge-ops-snapshot-{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&journal_path);
        let _ = std::fs::remove_file(format!("{}.ops.json", journal_path.to_string_lossy()));
        let _ = std::fs::remove_file(format!("{}.ops.manifest", journal_path.to_string_lossy()));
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
        let snapshot = save_registry_snapshot(&journal_path, &registry, 4).unwrap();
        let loaded = load_registry_snapshot(&journal_path).unwrap().unwrap();
        assert_eq!(loaded.journal_sequence, 4);
        assert_eq!(loaded.checksum, snapshot.checksum);
        assert_eq!(
            loaded.operations.get("w1:restart:1").unwrap().state,
            GlobalOperationState::Completed
        );
        // A newer operation after the boundary is replayed from journal facts.
        let mut newer = GlobalOperationRecord::proposal(
            "w1:restart:2",
            "p2",
            "w1",
            GlobalOperationKind::RecoveryRestart,
            "test",
            5,
            None,
        );
        let proposal_tail = journal_record(5, JournalKind::OperationProposed, &newer);
        newer
            .transition(
                GlobalOperationState::Selected,
                6,
                Some(SupervisionVerdict::Admit),
                Some("manual".to_string()),
                None,
            )
            .unwrap();
        let tail = vec![
            proposal_tail,
            journal_record(6, JournalKind::OperationArbitrated, &newer),
        ];
        let rebuilt = GlobalOperationRegistry::from_snapshot_and_journal(Some(&loaded), &tail);
        assert!(rebuilt.verify().is_empty());
        assert_eq!(rebuilt.operations.len(), 2);
        assert_eq!(
            rebuilt.get("w1:restart:2").unwrap().state,
            GlobalOperationState::Selected
        );
        let _ = std::fs::remove_file(&journal_path);
        let _ = std::fs::remove_file(format!("{}.ops.json", journal_path.to_string_lossy()));
        let _ = std::fs::remove_file(format!("{}.ops.manifest", journal_path.to_string_lossy()));
    }

    #[test]
    fn corrupt_snapshot_checksum_is_explicit() {
        let journal_path = std::env::temp_dir().join(format!(
            "ramforge-ops-corrupt-{}.jsonl",
            std::process::id()
        ));
        let registry = GlobalOperationRegistry::from_journal(&[]);
        save_registry_snapshot(&journal_path, &registry, 0).unwrap();
        let path = format!("{}.ops.gen.1", journal_path.to_string_lossy());
        let mut value: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        value["journal_sequence"] = serde_json::json!(99);
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let primary = format!("{}.ops.json", journal_path.to_string_lossy());
        std::fs::write(&primary, b"{corrupt").unwrap();
        assert!(load_registry_snapshot(&journal_path).is_err());
        let _ = std::fs::remove_file(&journal_path);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&primary);
        let _ = std::fs::remove_file(format!("{}.ops.manifest", journal_path.to_string_lossy()));
    }

    #[test]
    fn newest_registry_generation_corruption_falls_back_to_previous() {
        let journal_path = std::env::temp_dir().join(format!(
            "ramforge-ops-fallback-{}.jsonl",
            std::process::id()
        ));
        let registry = GlobalOperationRegistry::from_journal(&[]);
        save_registry_snapshot(&journal_path, &registry, 1).unwrap();
        save_registry_snapshot(&journal_path, &registry, 2).unwrap();
        let manifest = load_manifest(&journal_path).unwrap().unwrap();
        assert_eq!(manifest.generation, 2);
        assert_eq!(manifest.previous_generation, Some(1));
        let newest = format!("{}.ops.gen.2", journal_path.to_string_lossy());
        std::fs::write(&newest, b"truncated").unwrap();
        let loaded = load_registry_snapshot(&journal_path).unwrap().unwrap();
        assert_eq!(loaded.generation, 1);
        assert_eq!(loaded.journal_sequence, 1);
        for generation in 1..=2 {
            let _ = std::fs::remove_file(format!(
                "{}.ops.gen.{}",
                journal_path.to_string_lossy(),
                generation
            ));
        }
        let _ = std::fs::remove_file(format!("{}.ops.json", journal_path.to_string_lossy()));
        let _ = std::fs::remove_file(format!("{}.ops.manifest", journal_path.to_string_lossy()));
    }

    #[test]
    fn registry_snapshot_scales_to_thousands_of_operations() {
        let journal_path = std::env::temp_dir().join(format!(
            "ramforge-ops-growth-{}.jsonl",
            std::process::id()
        ));
        let mut registry = GlobalOperationRegistry::default();
        for index in 0..2_000u64 {
            let mut operation = GlobalOperationRecord::proposal(
                format!("op-{index}"),
                format!("p-{index}"),
                "w1",
                GlobalOperationKind::RecoveryRestart,
                "growth",
                index.saturating_mul(4).saturating_add(1),
                None,
            );
            operation.state = GlobalOperationState::Completed;
            operation.updated_sequence = index.saturating_mul(4).saturating_add(4);
            operation.decision = Some(SupervisionVerdict::Admit);
            registry
                .operations
                .insert(operation.operation_id.clone(), operation);
        }
        let started = std::time::Instant::now();
        let snapshot = save_registry_snapshot(&journal_path, &registry, 8_000).unwrap();
        let saved = started.elapsed();
        let started = std::time::Instant::now();
        let loaded = load_registry_snapshot(&journal_path).unwrap().unwrap();
        let restored = started.elapsed();
        assert_eq!(loaded.operations.len(), 2_000);
        assert_eq!(snapshot.journal_sequence, 8_000);
        assert!(saved.as_secs_f64() < 5.0);
        assert!(restored.as_secs_f64() < 5.0);
        for generation in 1..=snapshot.generation {
            let _ = std::fs::remove_file(format!(
                "{}.ops.gen.{}",
                journal_path.to_string_lossy(),
                generation
            ));
        }
        let _ = std::fs::remove_file(format!("{}.ops.json", journal_path.to_string_lossy()));
        let _ = std::fs::remove_file(format!("{}.ops.manifest", journal_path.to_string_lossy()));
    }
}
