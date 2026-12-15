//! Transactional multi-parameter adaptation over a versioned JSON configuration.
//!
//! The file store is a single authoritative configuration document. Application
//! is one atomic replace with readback; a failed apply attempts a bounded
//! rollback to the captured baseline and verifies it. This is a transactional
//! controller protocol, not a claim of hardware-level atomicity.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::operations::{GlobalOperationRecord, GlobalOperationRegistry, GlobalOperationState};
use super::supervisor::{DurableJournal, JournalKind, JournalLock};
use super::unified::{
    arbitrate_adaptations, AdaptationCandidate, AdaptationParameter, AdaptationSnapshot,
    SupervisionVerdict,
};

pub const ADAPTATION_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdaptationConfig {
    pub max_active: u64,
    pub max_batch_tokens: u64,
    pub max_prefill_tokens: u64,
    pub policy: String,
}

impl Default for AdaptationConfig {
    fn default() -> Self {
        Self {
            max_active: 4,
            max_batch_tokens: 512,
            max_prefill_tokens: 256,
            policy: "balanced".to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VersionedAdaptationConfig {
    pub schema_version: u32,
    pub version: u64,
    pub config: AdaptationConfig,
    pub updated_at_unix_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdaptationChange {
    pub parameter: AdaptationParameter,
    pub from: u64,
    pub to: u64,
    pub min_value: u64,
    pub max_value: u64,
    pub confidence_bps: u16,
    pub evidence_count: u32,
    pub stale: bool,
    pub resource_delta_host_bytes: u64,
    pub resource_delta_vram_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdaptationBundle {
    pub schema_version: u32,
    pub proposal_id: String,
    pub operation_id: String,
    pub base_version: u64,
    pub workload_scope: String,
    pub authorization: String,
    pub reversible: bool,
    pub expiry_unix_ms: Option<u64>,
    pub changes: Vec<AdaptationChange>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdaptationOutcomeState {
    Rejected,
    Applied,
    RolledBack,
    RecoveryRequired,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdaptationOutcome {
    pub schema_version: u32,
    pub operation_id: String,
    pub proposal_id: String,
    pub state: AdaptationOutcomeState,
    pub applied_version: Option<u64>,
    pub baseline_version: Option<u64>,
    pub effective: Option<VersionedAdaptationConfig>,
    pub selected_changes: Vec<String>,
    pub rejected_changes: Vec<(String, String)>,
    pub conflicts: Vec<String>,
    pub verification: String,
    pub detail: String,
    pub planning_ns: u64,
}

pub struct ConfigStore {
    path: PathBuf,
}

impl ConfigStore {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn load(&self) -> Result<VersionedAdaptationConfig, String> {
        if !self.path.exists() {
            return Ok(VersionedAdaptationConfig {
                schema_version: ADAPTATION_SCHEMA_VERSION,
                version: 0,
                config: AdaptationConfig::default(),
                updated_at_unix_ms: crate::profiling::now_unix_ms().unwrap_or(0),
            });
        }
        let bytes = std::fs::read(&self.path).map_err(|error| error.to_string())?;
        let value: VersionedAdaptationConfig =
            serde_json::from_slice(&bytes).map_err(|error| format!("config store: {error}"))?;
        if value.schema_version != ADAPTATION_SCHEMA_VERSION {
            return Err(format!(
                "unsupported adaptation config schema {}",
                value.schema_version
            ));
        }
        Ok(value)
    }

    fn write(&self, value: &VersionedAdaptationConfig) -> Result<(), String> {
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
            }
        }
        let bytes = serde_json::to_vec_pretty(value).map_err(|error| error.to_string())?;
        let temp = PathBuf::from(format!(
            "{}.tmp.{}",
            self.path.to_string_lossy(),
            std::process::id()
        ));
        use std::io::Write;
        let mut file = std::fs::File::create(&temp).map_err(|error| error.to_string())?;
        file.write_all(&bytes)
            .and_then(|_| file.sync_all())
            .map_err(|error| error.to_string())?;
        std::fs::rename(&temp, &self.path).map_err(|error| error.to_string())?;
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                if let Ok(directory) = std::fs::File::open(parent) {
                    let _ = directory.sync_all();
                }
            }
        }
        Ok(())
    }
}

fn change_value(config: &AdaptationConfig, parameter: AdaptationParameter) -> Option<u64> {
    match parameter {
        AdaptationParameter::PrefillBudgetTokens => Some(config.max_prefill_tokens),
        AdaptationParameter::DecodeBatchTokens => Some(config.max_batch_tokens),
        AdaptationParameter::ActiveSequences | AdaptationParameter::AdmissionSlots => {
            Some(config.max_active)
        }
        AdaptationParameter::PipelineConcurrency
        | AdaptationParameter::StagingBytes
        | AdaptationParameter::PrefetchDepth => None,
    }
}

fn set_value(
    config: &mut AdaptationConfig,
    parameter: AdaptationParameter,
    value: u64,
) -> Result<(), String> {
    match parameter {
        AdaptationParameter::PrefillBudgetTokens => {
            if !(1..=4096).contains(&value) {
                return Err("prefill budget outside 1..=4096".to_string());
            }
            config.max_prefill_tokens = value;
        }
        AdaptationParameter::DecodeBatchTokens => {
            if !(1..=8192).contains(&value) {
                return Err("decode batch outside 1..=8192".to_string());
            }
            config.max_batch_tokens = value;
        }
        AdaptationParameter::ActiveSequences | AdaptationParameter::AdmissionSlots => {
            if !(1..=64).contains(&value) {
                return Err("active sequences outside 1..=64".to_string());
            }
            config.max_active = value;
        }
        AdaptationParameter::PipelineConcurrency
        | AdaptationParameter::StagingBytes
        | AdaptationParameter::PrefetchDepth => {
            return Err(format!("{parameter:?} has no observable configuration field"));
        }
    }
    Ok(())
}

fn candidates(
    bundle: &AdaptationBundle,
    baseline: &AdaptationConfig,
) -> Result<Vec<AdaptationCandidate>, String> {
    let mut candidates = Vec::new();
    for change in &bundle.changes {
        let current = change_value(baseline, change.parameter).ok_or_else(|| {
            format!(
                "parameter {:?} has no observable configuration field",
                change.parameter
            )
        })?;
        if current != change.from {
            return Err(format!(
                "bundle base value {} does not match effective value {} for {:?}",
                change.from, current, change.parameter
            ));
        }
        candidates.push(AdaptationCandidate {
            proposal_id: format!("{}-{:?}", bundle.proposal_id, change.parameter),
            parameter: change.parameter,
            current_value: change.from,
            candidate_value: change.to,
            min_value: change.min_value,
            max_value: change.max_value,
            resource_delta_host_bytes: change.resource_delta_host_bytes,
            resource_delta_vram_bytes: change.resource_delta_vram_bytes,
            latency_sensitive: matches!(
                change.parameter,
                AdaptationParameter::PrefillBudgetTokens
                    | AdaptationParameter::DecodeBatchTokens
            ),
            confidence_bps: change.confidence_bps,
            evidence_count: change.evidence_count,
            stale: change.stale,
            workload_scope: bundle.workload_scope.clone(),
        });
    }
    Ok(candidates)
}

pub fn execute_adaptation(
    bundle: &AdaptationBundle,
    store: &ConfigStore,
    snapshot: &AdaptationSnapshot,
    fail_after_apply: bool,
) -> Result<AdaptationOutcome, String> {
    if bundle.schema_version != ADAPTATION_SCHEMA_VERSION {
        return Err("unsupported adaptation bundle schema".to_string());
    }
    if bundle.authorization.trim().is_empty() {
        return Err("adaptation bundle lacks authorization".to_string());
    }
    if let Some(expiry) = bundle.expiry_unix_ms {
        let now = crate::profiling::now_unix_ms().unwrap_or(0);
        if now >= expiry {
            return Err("adaptation bundle expired".to_string());
        }
    }
    let baseline = store.load()?;
    if bundle.base_version != baseline.version {
        return Err(format!(
            "bundle base version {} does not match store version {}",
            bundle.base_version, baseline.version
        ));
    }
    let candidates = candidates(bundle, &baseline.config)?;
    let arbitration = arbitrate_adaptations(&candidates, snapshot);
    if arbitration.selected.len() < candidates.len() || arbitration.selected.is_empty() {
        return Ok(AdaptationOutcome {
            schema_version: ADAPTATION_SCHEMA_VERSION,
            operation_id: bundle.operation_id.clone(),
            proposal_id: bundle.proposal_id.clone(),
            state: AdaptationOutcomeState::Rejected,
            applied_version: None,
            baseline_version: Some(baseline.version),
            effective: Some(baseline),
            selected_changes: Vec::new(),
            rejected_changes: arbitration.rejected.clone(),
            conflicts: arbitration
                .conflicts
                .iter()
                .map(|conflict| conflict.reason.clone())
                .collect(),
            verification: "not applied".to_string(),
            detail: arbitration.explanation,
            planning_ns: arbitration.planning_ns,
        });
    }
    let mut target = baseline.config.clone();
    for change in &bundle.changes {
        if arbitration
            .selected
            .iter()
            .any(|selected| selected == &format!("{}-{:?}", bundle.proposal_id, change.parameter))
        {
            set_value(&mut target, change.parameter, change.to)?;
        }
    }
    let target_version = baseline.version.saturating_add(1);
    let promoted = VersionedAdaptationConfig {
        schema_version: ADAPTATION_SCHEMA_VERSION,
        version: target_version,
        config: target.clone(),
        updated_at_unix_ms: crate::profiling::now_unix_ms().unwrap_or(0),
    };
    store.write(&promoted)?;
    if fail_after_apply {
        store.write(&baseline)?;
        let verified = store.load()?;
        let verified_ok = verified.config == baseline.config;
        return Ok(AdaptationOutcome {
            schema_version: ADAPTATION_SCHEMA_VERSION,
            operation_id: bundle.operation_id.clone(),
            proposal_id: bundle.proposal_id.clone(),
            state: if verified_ok {
                AdaptationOutcomeState::RolledBack
            } else {
                AdaptationOutcomeState::RecoveryRequired
            },
            applied_version: None,
            baseline_version: Some(baseline.version),
            effective: Some(verified),
            selected_changes: arbitration.selected.clone(),
            rejected_changes: arbitration.rejected.clone(),
            conflicts: Vec::new(),
            verification: if verified_ok {
                "rollback readback matched baseline".to_string()
            } else {
                "rollback readback mismatch".to_string()
            },
            detail: "injected failure after apply; baseline restored".to_string(),
            planning_ns: arbitration.planning_ns,
        });
    }
    let effective = store.load()?;
    let effective_ok = effective.config == target && effective.version == target_version;
    if !effective_ok {
        store.write(&baseline)?;
        let rollback = store.load()?;
        let rollback_ok = rollback.config == baseline.config;
        return Ok(AdaptationOutcome {
            schema_version: ADAPTATION_SCHEMA_VERSION,
            operation_id: bundle.operation_id.clone(),
            proposal_id: bundle.proposal_id.clone(),
            state: if rollback_ok {
                AdaptationOutcomeState::RolledBack
            } else {
                AdaptationOutcomeState::RecoveryRequired
            },
            applied_version: None,
            baseline_version: Some(baseline.version),
            effective: Some(rollback),
            selected_changes: arbitration.selected.clone(),
            rejected_changes: arbitration.rejected.clone(),
            conflicts: Vec::new(),
            verification: if rollback_ok {
                "effective mismatch; rollback verified".to_string()
            } else {
                "effective mismatch and rollback mismatch".to_string()
            },
            detail: "configuration readback did not match the requested bundle".to_string(),
            planning_ns: arbitration.planning_ns,
        });
    }
    Ok(AdaptationOutcome {
        schema_version: ADAPTATION_SCHEMA_VERSION,
        operation_id: bundle.operation_id.clone(),
        proposal_id: bundle.proposal_id.clone(),
        state: AdaptationOutcomeState::Applied,
        applied_version: Some(target_version),
        baseline_version: Some(baseline.version),
        effective: Some(effective),
        selected_changes: arbitration.selected.clone(),
        rejected_changes: arbitration.rejected.clone(),
        conflicts: Vec::new(),
        verification: "effective readback matched the applied configuration".to_string(),
        detail: arbitration.explanation,
        planning_ns: arbitration.planning_ns,
    })
}

/// Record the adaptation lifecycle in the existing supervisor journal so the
/// operation registry can reconstruct it. This does not create a second store.
fn outcome_detail(outcome: &AdaptationOutcome) -> String {
    format!(
        "{} applied_version={}",
        outcome.detail,
        outcome
            .applied_version
            .map(|version| version.to_string())
            .unwrap_or_else(|| "none".to_string())
    )
}

fn append_full_operation(
    journal: &mut DurableJournal,
    bundle: &AdaptationBundle,
    outcome: &AdaptationOutcome,
) -> Result<(), String> {
    let supervisor_id = "adaptation-controller";
    let mut operation = GlobalOperationRecord::proposal(
        bundle.operation_id.clone(),
        bundle.proposal_id.clone(),
        bundle.workload_scope.clone(),
        super::unified::GlobalOperationKind::RecoveryIntervene,
        "adaptation.controller",
        journal.last_sequence().saturating_add(1),
        bundle.expiry_unix_ms,
    );
    operation.authorization = Some(bundle.authorization.clone());
    let sequence = journal.last_sequence().saturating_add(1);
    journal.append(
        supervisor_id,
        JournalKind::OperationProposed,
        Some(bundle.workload_scope.clone()),
        None,
        Some(bundle.operation_id.clone()),
        Some("proposed".to_string()),
        Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?),
    )?;
    let verdict = if outcome.state == AdaptationOutcomeState::Rejected {
        SupervisionVerdict::Reject
    } else {
        SupervisionVerdict::Admit
    };
    operation.transition(
        super::operations::verdict_state(verdict),
        sequence.saturating_add(1),
        Some(verdict),
        Some(bundle.authorization.clone()),
        Some(outcome_detail(outcome)),
    )?;
    journal.append(
        supervisor_id,
        JournalKind::OperationArbitrated,
        Some(bundle.workload_scope.clone()),
        None,
        Some(bundle.operation_id.clone()),
        Some(verdict.label().to_string()),
        Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?),
    )?;
    if verdict == SupervisionVerdict::Reject {
        return Ok(());
    }
    operation.transition(
        GlobalOperationState::Authorized,
        journal.last_sequence().saturating_add(1),
        Some(verdict),
        Some(bundle.authorization.clone()),
        Some("controller authorized".to_string()),
    )?;
    journal.append(
        supervisor_id,
        JournalKind::OperationAuthorized,
        Some(bundle.workload_scope.clone()),
        None,
        Some(bundle.operation_id.clone()),
        Some("authorized".to_string()),
        Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?),
    )?;
    let terminal = match outcome.state {
        AdaptationOutcomeState::Rejected => GlobalOperationState::Rejected,
        AdaptationOutcomeState::Applied => GlobalOperationState::Completed,
        AdaptationOutcomeState::RolledBack | AdaptationOutcomeState::RecoveryRequired => {
            GlobalOperationState::Failed
        }
    };
    operation.transition(
        terminal,
        journal.last_sequence().saturating_add(1),
        Some(verdict),
        Some(bundle.authorization.clone()),
        Some(outcome_detail(outcome)),
    )?;
    let kind = match outcome.state {
        AdaptationOutcomeState::Rejected => JournalKind::OperationFailed,
        AdaptationOutcomeState::Applied => JournalKind::OperationCompleted,
        AdaptationOutcomeState::RolledBack | AdaptationOutcomeState::RecoveryRequired => {
            JournalKind::OperationFailed
        }
    };
    journal.append(
        supervisor_id,
        kind,
        Some(bundle.workload_scope.clone()),
        None,
        Some(bundle.operation_id.clone()),
        Some(terminal.label().to_string()),
        Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?),
    )?;
    Ok(())
}

pub fn record_adaptation_operation(
    journal_path: &Path,
    bundle: &AdaptationBundle,
    outcome: &AdaptationOutcome,
) -> Result<(), String> {
    let _lock = JournalLock::acquire(journal_path, 2_000, 600_000)?;
    let mut journal =
        DurableJournal::open(journal_path, crate::runtime_intel::DEFAULT_JOURNAL_CAPACITY)?;
    append_full_operation(&mut journal, bundle, outcome)
}

/// Durably authorize an adaptation before its configuration is applied. The
/// baseline configuration is stored in the operation context so an interrupted
/// transaction can be rolled back from the journal alone.
pub fn begin_adaptation_operation(
    journal_path: &Path,
    bundle: &AdaptationBundle,
    baseline: &VersionedAdaptationConfig,
) -> Result<(), String> {
    let _lock = JournalLock::acquire(journal_path, 2_000, 600_000)?;
    let mut journal =
        DurableJournal::open(journal_path, crate::runtime_intel::DEFAULT_JOURNAL_CAPACITY)?;
    let supervisor_id = "adaptation-controller";
    let mut operation = GlobalOperationRecord::proposal(
        bundle.operation_id.clone(),
        bundle.proposal_id.clone(),
        bundle.workload_scope.clone(),
        super::unified::GlobalOperationKind::RecoveryIntervene,
        "adaptation.controller",
        journal.last_sequence().saturating_add(1),
        bundle.expiry_unix_ms,
    );
    operation.authorization = Some(bundle.authorization.clone());
    operation.context = Some(
        serde_json::to_string(baseline).map_err(|error| error.to_string())?,
    );
    journal.append(
        supervisor_id,
        JournalKind::OperationProposed,
        Some(bundle.workload_scope.clone()),
        None,
        Some(bundle.operation_id.clone()),
        Some("proposed".to_string()),
        Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?),
    )?;
    operation
        .transition(
            GlobalOperationState::Selected,
            journal.last_sequence().saturating_add(1),
            Some(SupervisionVerdict::Admit),
            Some(bundle.authorization.clone()),
            Some(format!(
                "adaptation pending base_version={} target_version={}",
                baseline.version,
                baseline.version.saturating_add(1)
            )),
        )
        .map_err(|error| error.to_string())?;
    journal.append(
        supervisor_id,
        JournalKind::OperationArbitrated,
        Some(bundle.workload_scope.clone()),
        None,
        Some(bundle.operation_id.clone()),
        Some("selected".to_string()),
        Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?),
    )?;
    operation
        .transition(
            GlobalOperationState::Authorized,
            journal.last_sequence().saturating_add(1),
            Some(SupervisionVerdict::Admit),
            Some(bundle.authorization.clone()),
            Some("controller authorized".to_string()),
        )
        .map_err(|error| error.to_string())?;
    journal.append(
        supervisor_id,
        JournalKind::OperationAuthorized,
        Some(bundle.workload_scope.clone()),
        None,
        Some(bundle.operation_id.clone()),
        Some("authorized".to_string()),
        Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?),
    )?;
    Ok(())
}

/// Record the durable terminal outcome for an adaptation transaction started
/// with `begin_adaptation_operation`. If no pending operation exists (for
/// example for legacy callers) the complete lifecycle is appended.
pub fn finish_adaptation_operation(
    journal_path: &Path,
    bundle: &AdaptationBundle,
    outcome: &AdaptationOutcome,
) -> Result<(), String> {
    let _lock = JournalLock::acquire(journal_path, 2_000, 600_000)?;
    let mut journal =
        DurableJournal::open(journal_path, crate::runtime_intel::DEFAULT_JOURNAL_CAPACITY)?;
    let registry = GlobalOperationRegistry::from_journal(journal.records());
    let existing = registry.get(&bundle.operation_id).cloned();
    let Some(mut operation) = existing else {
        return append_full_operation(&mut journal, bundle, outcome);
    };
    if operation.state.terminal() {
        return Ok(());
    }
    let supervisor_id = "adaptation-controller";
    let terminal = match outcome.state {
        AdaptationOutcomeState::Applied => GlobalOperationState::Completed,
        AdaptationOutcomeState::Rejected
        | AdaptationOutcomeState::RolledBack
        | AdaptationOutcomeState::RecoveryRequired => GlobalOperationState::Failed,
    };
    // A pending operation is normally Authorized. If an earlier phase produced
    // Selected, keep the transition legal by cancelling before failure.
    if operation.state != GlobalOperationState::Authorized {
        operation
            .transition(
                GlobalOperationState::Cancelled,
                journal.last_sequence().saturating_add(1),
                Some(SupervisionVerdict::Reject),
                Some(bundle.authorization.clone()),
                Some(format!("interrupted before terminal outcome: {}", outcome.detail)),
            )
            .map_err(|error| error.to_string())?;
        journal.append(
            supervisor_id,
            JournalKind::OperationCancelled,
            Some(bundle.workload_scope.clone()),
            None,
            Some(bundle.operation_id.clone()),
            Some("cancelled".to_string()),
            Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?),
        )?;
        return Ok(());
    }
    operation
        .transition(
            terminal,
            journal.last_sequence().saturating_add(1),
            Some(SupervisionVerdict::Admit),
            Some(bundle.authorization.clone()),
            Some(outcome_detail(outcome)),
        )
        .map_err(|error| error.to_string())?;
    let kind = if terminal == GlobalOperationState::Completed {
        JournalKind::OperationCompleted
    } else {
        JournalKind::OperationFailed
    };
    journal.append(
        supervisor_id,
        kind,
        Some(bundle.workload_scope.clone()),
        None,
        Some(bundle.operation_id.clone()),
        Some(terminal.label().to_string()),
        Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?),
    )?;
    Ok(())
}

/// Atomically write a recovered configuration version with the given content.
pub fn restore_config_version(
    store_path: &Path,
    version: u64,
    config: AdaptationConfig,
) -> Result<VersionedAdaptationConfig, String> {
    let store = ConfigStore::new(store_path);
    let restored = VersionedAdaptationConfig {
        schema_version: ADAPTATION_SCHEMA_VERSION,
        version,
        config,
        updated_at_unix_ms: crate::profiling::now_unix_ms().unwrap_or(0),
    };
    store.write(&restored)?;
    Ok(restored)
}

/// Decode the baseline configuration stored in a pending adaptation operation.
pub fn adaptation_operation_baseline(
    operation: &GlobalOperationRecord,
) -> Option<VersionedAdaptationConfig> {
    let context = operation.context.as_deref()?;
    serde_json::from_str::<VersionedAdaptationConfig>(context).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot() -> AdaptationSnapshot {
        AdaptationSnapshot {
            host_budget_bytes: 10_000,
            host_used_bytes: 0,
            vram_budget_bytes: 0,
            vram_used_bytes: 0,
            decode_latency_ok: true,
            recovery_pending: false,
            min_confidence_bps: 6_000,
            min_evidence_count: 3,
        }
    }

    fn change(parameter: AdaptationParameter, from: u64, to: u64) -> AdaptationChange {
        AdaptationChange {
            parameter,
            from,
            to,
            min_value: 1,
            max_value: 4096,
            confidence_bps: 9_000,
            evidence_count: 6,
            stale: false,
            resource_delta_host_bytes: 0,
            resource_delta_vram_bytes: 0,
        }
    }

    fn bundle(changes: Vec<AdaptationChange>, version: u64) -> AdaptationBundle {
        AdaptationBundle {
            schema_version: ADAPTATION_SCHEMA_VERSION,
            proposal_id: "p1".to_string(),
            operation_id: "op1".to_string(),
            base_version: version,
            workload_scope: "smollm2".to_string(),
            authorization: "test".to_string(),
            reversible: true,
            expiry_unix_ms: None,
            changes,
        }
    }

    fn store(name: &str) -> ConfigStore {
        let path = std::env::temp_dir().join(format!(
            "ramforge-adapt-{name}-{}.json",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        ConfigStore::new(path)
    }

    #[test]
    fn applies_and_reads_back_a_feasible_bundle() {
        let store = store("apply");
        let outcome = execute_adaptation(
            &bundle(vec![change(AdaptationParameter::PrefillBudgetTokens, 256, 128)], 0),
            &store,
            &snapshot(),
            false,
        )
        .unwrap();
        assert_eq!(outcome.state, AdaptationOutcomeState::Applied);
        assert_eq!(outcome.applied_version, Some(1));
        let effective = store.load().unwrap();
        assert_eq!(effective.version, 1);
        assert_eq!(effective.config.max_prefill_tokens, 128);
        let _ = std::fs::remove_file(store.path());
    }

    #[test]
    fn rejects_joint_conflict_before_mutation() {
        let store = store("reject");
        let outcome = execute_adaptation(
            &bundle(
                vec![
                    change(AdaptationParameter::PrefillBudgetTokens, 256, 320),
                    change(AdaptationParameter::DecodeBatchTokens, 512, 640),
                ],
                0,
            ),
            &store,
            &snapshot(),
            false,
        )
        .unwrap();
        assert_eq!(outcome.state, AdaptationOutcomeState::Rejected);
        let effective = store.load().unwrap();
        assert_eq!(effective.version, 0);
        assert_eq!(effective.config.max_prefill_tokens, 256);
        let _ = std::fs::remove_file(store.path());
    }

    #[test]
    fn injected_failure_rolls_back_and_verifies_baseline() {
        let store = store("rollback");
        let outcome = execute_adaptation(
            &bundle(vec![change(AdaptationParameter::ActiveSequences, 4, 2)], 0),
            &store,
            &snapshot(),
            true,
        )
        .unwrap();
        assert_eq!(outcome.state, AdaptationOutcomeState::RolledBack);
        assert!(outcome.verification.contains("matched baseline"));
        let effective = store.load().unwrap();
        assert_eq!(effective.version, 0);
        assert_eq!(effective.config.max_active, 4);
        let _ = std::fs::remove_file(store.path());
    }

    #[test]
    fn unobservable_parameter_is_rejected_before_apply() {
        let store = store("unobservable");
        let error = execute_adaptation(
            &bundle(vec![change(AdaptationParameter::PipelineConcurrency, 1, 2)], 0),
            &store,
            &snapshot(),
            false,
        )
        .unwrap_err();
        assert!(error.contains("no observable configuration field"));
        assert!(!store.path().exists());
    }

    #[test]
    fn durable_operation_records_reconstruct_in_registry() {
        let store = store("journal");
        let journal_path = std::env::temp_dir().join(format!(
            "ramforge-adapt-journal-{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&journal_path);
        let bundle = bundle(vec![change(AdaptationParameter::PrefillBudgetTokens, 256, 128)], 0);
        let outcome = execute_adaptation(&bundle, &store, &snapshot(), false).unwrap();
        record_adaptation_operation(&journal_path, &bundle, &outcome).unwrap();
        let journal =
            DurableJournal::open(&journal_path, crate::runtime_intel::DEFAULT_JOURNAL_CAPACITY)
                .unwrap();
        let registry = crate::runtime_intel::GlobalOperationRegistry::from_journal(
            journal.records(),
        );
        assert!(registry.verify().is_empty());
        let operation = registry.get("op1").unwrap();
        assert_eq!(operation.state, GlobalOperationState::Completed);
        let detail = operation.detail.as_deref().unwrap();
        assert!(detail.contains("applied_version=1"), "{detail}");
        assert!(!detail.contains("Some("), "{detail}");
        let _ = std::fs::remove_file(store.path());
        let _ = std::fs::remove_file(&journal_path);
        let _ = std::fs::remove_file(journal_path.with_extension("lock"));
    }

    #[test]
    fn pending_adaptation_round_trips_baseline_context_for_recovery() {
        let store = store("pending");
        let journal_path = std::env::temp_dir().join(format!(
            "ramforge-adapt-pending-{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&journal_path);
        let baseline = store.load().unwrap();
        let bundle = bundle(vec![change(AdaptationParameter::PrefillBudgetTokens, 256, 128)], 0);
        begin_adaptation_operation(&journal_path, &bundle, &baseline).unwrap();
        let journal =
            DurableJournal::open(&journal_path, crate::runtime_intel::DEFAULT_JOURNAL_CAPACITY)
                .unwrap();
        let registry = crate::runtime_intel::GlobalOperationRegistry::from_journal(
            journal.records(),
        );
        assert!(registry.verify().is_empty());
        let pending = registry.get("op1").unwrap();
        assert_eq!(pending.state, GlobalOperationState::Authorized);
        assert!(!pending.state.terminal());
        assert_eq!(
            adaptation_operation_baseline(pending).unwrap().config,
            baseline.config
        );
        let outcome = execute_adaptation(&bundle, &store, &snapshot(), false).unwrap();
        finish_adaptation_operation(&journal_path, &bundle, &outcome).unwrap();
        let journal =
            DurableJournal::open(&journal_path, crate::runtime_intel::DEFAULT_JOURNAL_CAPACITY)
                .unwrap();
        let registry = crate::runtime_intel::GlobalOperationRegistry::from_journal(
            journal.records(),
        );
        assert!(registry.verify().is_empty());
        let finished = registry.get("op1").unwrap();
        assert_eq!(finished.state, GlobalOperationState::Completed);
        assert!(finished
            .detail
            .as_deref()
            .unwrap()
            .contains("applied_version=1"));
        let _ = std::fs::remove_file(store.path());
        let _ = std::fs::remove_file(&journal_path);
        let _ = std::fs::remove_file(journal_path.with_extension("lock"));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfigMutability {
    ExecutionStartMutable,
    SafeBoundaryMutable,
    PerRequestMutable,
    ContextCreationOnly,
    ModelLoadOnly,
    Immutable,
    Unobservable,
    Unsupported,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParameterMutability {
    pub parameter: AdaptationParameter,
    pub mutability: ConfigMutability,
    pub owner: String,
    pub live_mutation_supported: bool,
    pub reason: String,
}

/// Conservative mutability inventory grounded in the current scheduler/native
/// contract. No parameter is claimed safe-boundary mutable until the runtime
/// implements an explicit transition protocol for it.
pub fn parameter_mutability_inventory() -> Vec<ParameterMutability> {
    use AdaptationParameter::*;
    vec![
        ParameterMutability {
            parameter: PrefillBudgetTokens,
            mutability: ConfigMutability::ExecutionStartMutable,
            owner: "continuous scheduler".to_string(),
            live_mutation_supported: false,
            reason: "read from the session config each iteration but no live transition protocol exists; applies at execution start".to_string(),
        },
        ParameterMutability {
            parameter: DecodeBatchTokens,
            mutability: ConfigMutability::ExecutionStartMutable,
            owner: "continuous scheduler / native batch".to_string(),
            live_mutation_supported: false,
            reason: "session config bounds native batch; changes require a new session config".to_string(),
        },
        ParameterMutability {
            parameter: ActiveSequences,
            mutability: ConfigMutability::ExecutionStartMutable,
            owner: "continuous scheduler / native context".to_string(),
            live_mutation_supported: false,
            reason: "bounded by native context sequence capacity; not safely resized in flight".to_string(),
        },
        ParameterMutability {
            parameter: AdmissionSlots,
            mutability: ConfigMutability::ExecutionStartMutable,
            owner: "continuous scheduler".to_string(),
            live_mutation_supported: false,
            reason: "session admission bound; applies at execution start".to_string(),
        },
        ParameterMutability {
            parameter: PipelineConcurrency,
            mutability: ConfigMutability::Unsupported,
            owner: "none (no shared native pipeline)".to_string(),
            live_mutation_supported: false,
            reason: "no verified shared asynchronous pipeline exists".to_string(),
        },
        ParameterMutability {
            parameter: StagingBytes,
            mutability: ConfigMutability::Unsupported,
            owner: "none (streaming path is process-level)".to_string(),
            live_mutation_supported: false,
            reason: "staging is not owned by the continuous scheduler".to_string(),
        },
        ParameterMutability {
            parameter: PrefetchDepth,
            mutability: ConfigMutability::Unsupported,
            owner: "none (streaming path is process-level)".to_string(),
            live_mutation_supported: false,
            reason: "no continuous-runtime prefetch depth control".to_string(),
        },
    ]
}

pub fn validate_live_transition(parameter: AdaptationParameter) -> Result<(), String> {
    let entry = parameter_mutability_inventory()
        .into_iter()
        .find(|entry| entry.parameter == parameter)
        .ok_or_else(|| format!("{parameter:?} has no mutability record"))?;
    if entry.live_mutation_supported {
        Ok(())
    } else {
        Err(format!(
            "{parameter:?} is {:?}; live transition rejected: {}",
            entry.mutability, entry.reason
        ))
    }
}

#[cfg(test)]
mod mutability_tests {
    use super::*;

    #[test]
    fn live_transition_is_rejected_without_protocol() {
        use crate::runtime_intel::unified::AdaptationParameter;
        let error =
            validate_live_transition(AdaptationParameter::PrefillBudgetTokens).unwrap_err();
        assert!(error.contains("live transition rejected"));
        let error =
            validate_live_transition(AdaptationParameter::PipelineConcurrency).unwrap_err();
        assert!(error.contains("Unsupported"));
        assert!(parameter_mutability_inventory()
            .iter()
            .all(|entry| !entry.live_mutation_supported));
    }
}
