//! Cross-subsystem runtime reconciliation over existing durable stores.
//!
//! This module does not introduce a second registry, journal, or repair store.
//! It inspects the existing versioned configuration document, the existing
//! supervisor journal/operation registry and the existing adaptation baseline
//! context. Safe repairs are recorded through the existing global-operation
//! lifecycle in the journal; anything that cannot be repaired without guessing
//! fails closed with durable, actionable reasons.

use std::path::Path;

use serde::{Deserialize, Serialize};

use super::adaptation::{
    adaptation_operation_baseline, restore_config_version, ConfigStore, VersionedAdaptationConfig,
    ADAPTATION_SCHEMA_VERSION,
};
use super::operations::{
    GlobalOperationRecord, GlobalOperationRegistry, GlobalOperationState,
};
use super::supervisor::{
    DurableJournal, JournalHealth, JournalKind, JournalLock, DEFAULT_JOURNAL_CAPACITY,
};
use super::unified::{GlobalOperationKind, SupervisionVerdict};

pub const RECONCILIATION_SCHEMA_VERSION: u32 = 1;
pub const RECONCILIATION_AUTHORIZATION: &str = "reconcile";
pub const STARTUP_RECONCILIATION_AUTHORIZATION: &str = "startup-reconcile";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReconciliationAction {
    pub operation_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_version: Option<u64>,
    pub effective_version: u64,
    pub restored: bool,
    pub recovery_operation: Option<String>,
    pub action: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReconciliationReport {
    pub schema_version: u32,
    pub checked_at_unix_ms: u64,
    pub config_checked: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config_path: Option<String>,
    pub active_configuration_version: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supervisor_configuration_version: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub configuration_version_matches: Option<bool>,
    pub effective_configuration: Option<VersionedAdaptationConfig>,
    pub recorded_operation_versions: Vec<u64>,
    pub missing_operation_versions: Vec<u64>,
    pub pending_adaptations: Vec<String>,
    pub incomplete_operations: Vec<String>,
    pub registry_problems: Vec<String>,
    pub journal_degraded: bool,
    pub failure_reasons: Vec<String>,
    pub recovery_actions: Vec<ReconciliationAction>,
    pub repaired: bool,
    pub repair_operation_ids: Vec<String>,
    pub consistent: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RepairContext {
    kind: String,
    #[serde(default)]
    original_operation_id: Option<String>,
    #[serde(default)]
    baseline: Option<VersionedAdaptationConfig>,
    #[serde(default)]
    target_version: Option<u64>,
}

const REPAIR_KIND_ADAPTATION: &str = "adaptation-rollback";
const REPAIR_KIND_CONFIG_VERSION: &str = "config-version-reconcile";

fn now_ms() -> u64 {
    crate::profiling::now_unix_ms().unwrap_or(0)
}

fn journal_degraded_reason(health: JournalHealth) -> Option<String> {
    if !health.degraded() {
        return None;
    }
    Some(format!(
        "journal is degraded: corrupt={} trailing_incomplete={} duplicate={} out_of_order={}",
        health.corrupt_records,
        health.trailing_incomplete,
        health.duplicate_records,
        health.out_of_order_records
    ))
}

fn recorded_operation_versions(registry: &GlobalOperationRegistry) -> Vec<u64> {
    let mut versions = Vec::new();
    for operation in registry.operations.values() {
        if let Some(detail) = operation.detail.as_deref() {
            if let Some(value) = detail.split("applied_version=").nth(1) {
                if let Some(token) = value.split_whitespace().next() {
                    if let Ok(version) = token.parse::<u64>() {
                        versions.push(version);
                    }
                }
            }
        }
    }
    versions.sort_unstable();
    versions.dedup();
    versions
}

fn missing_operation_versions(active_version: u64, recorded: &[u64]) -> Vec<u64> {
    if active_version == 0 {
        return Vec::new();
    }
    if recorded.is_empty() {
        return vec![active_version];
    }
    let first = recorded
        .iter()
        .copied()
        .min()
        .unwrap_or(active_version)
        .min(active_version);
    (first..=active_version)
        .filter(|version| !recorded.contains(version))
        .collect()
}

fn is_pending_adaptation(operation: &GlobalOperationRecord) -> bool {
    operation.kind == GlobalOperationKind::RecoveryIntervene
        && !operation.state.terminal()
        && operation.source == "adaptation.controller"
        && operation.context.is_some()
}

fn is_reconcile_operation(operation: &GlobalOperationRecord) -> bool {
    operation.kind == GlobalOperationKind::RecoveryIntervene
        && operation.source == "reconcile"
}

fn decode_repair_context(operation: &GlobalOperationRecord) -> Result<RepairContext, String> {
    let Some(context) = operation.context.as_deref() else {
        return Err(format!(
            "reconcile operation {} has no repair context",
            operation.operation_id
        ));
    };
    let decoded: RepairContext = serde_json::from_str(context)
        .map_err(|error| format!("reconcile operation {} context: {error}", operation.operation_id))?;
    match decoded.kind.as_str() {
        REPAIR_KIND_ADAPTATION => {
            if decoded.original_operation_id.is_none() || decoded.baseline.is_none() {
                return Err(format!(
                    "reconcile operation {} adaptation context is incomplete",
                    operation.operation_id
                ));
            }
            if let Some(baseline) = decoded.baseline.as_ref() {
                if baseline.schema_version != ADAPTATION_SCHEMA_VERSION {
                    return Err(format!(
                        "reconcile operation {} baseline schema {} is unsupported",
                        operation.operation_id, baseline.schema_version
                    ));
                }
            }
        }
        REPAIR_KIND_CONFIG_VERSION => {
            if decoded.target_version.is_none() {
                return Err(format!(
                    "reconcile operation {} config-version context lacks target_version",
                    operation.operation_id
                ));
            }
        }
        other => {
            return Err(format!(
                "reconcile operation {} has unsupported repair kind {other:?}",
                operation.operation_id
            ));
        }
    }
    Ok(decoded)
}

fn pending_adaptation_ids(registry: &GlobalOperationRegistry) -> Vec<String> {
    let mut operations: Vec<_> = registry
        .operations
        .values()
        .filter(|operation| is_pending_adaptation(operation))
        .collect();
    operations.sort_by_key(|operation| operation.created_sequence);
    operations
        .into_iter()
        .map(|operation| operation.operation_id.clone())
        .collect()
}

fn incomplete_operation_ids(registry: &GlobalOperationRegistry) -> Vec<String> {
    let mut operations: Vec<_> = registry
        .operations
        .values()
        .filter(|operation| {
            !operation.state.terminal()
                && !is_pending_adaptation(operation)
                && !is_reconcile_operation(operation)
        })
        .collect();
    operations.sort_by_key(|operation| operation.created_sequence);
    operations
        .into_iter()
        .map(|operation| operation.operation_id.clone())
        .collect()
}

fn reload_registry(journal: &DurableJournal) -> Result<GlobalOperationRegistry, String> {
    let snapshot = load_registry_snapshot_for_journal(journal)?;
    Ok(GlobalOperationRegistry::from_snapshot_and_journal(
        snapshot.as_ref(),
        journal.records(),
    ))
}

fn load_registry_snapshot_for_journal(
    journal: &DurableJournal,
) -> Result<Option<super::operations::OperationRegistrySnapshot>, String> {
    super::operations::load_registry_snapshot(journal.path())
}

fn append_operation_record(
    journal: &mut DurableJournal,
    supervisor_id: &str,
    kind: JournalKind,
    operation: &GlobalOperationRecord,
) -> Result<u64, String> {
    let outcome = operation.state.label().to_string();
    let record = journal.append(
        supervisor_id,
        kind,
        Some(operation.workload_id.clone()),
        None,
        Some(operation.operation_id.clone()),
        Some(outcome),
        Some(serde_json::to_string(operation).map_err(|error| error.to_string())?),
    )?;
    Ok(record.sequence)
}

fn propose_repair_operation(
    journal: &mut DurableJournal,
    supervisor_id: &str,
    operation_id: String,
    context: RepairContext,
    authorization: &str,
    hook: &mut dyn FnMut(&str),
) -> Result<GlobalOperationRecord, String> {
    let sequence = journal.last_sequence().saturating_add(1);
    let mut operation = GlobalOperationRecord::proposal(
        operation_id.clone(),
        format!("{operation_id}:proposal"),
        "runtime-config",
        GlobalOperationKind::RecoveryIntervene,
        "reconcile",
        sequence,
        None,
    );
    operation.authorization = Some(authorization.to_string());
    operation.context = Some(serde_json::to_string(&context).map_err(|error| error.to_string())?);
    append_operation_record(
        journal,
        supervisor_id,
        JournalKind::OperationProposed,
        &operation,
    )?;
    hook("reconcile-after-repair-proposed");
    resume_repair_authorization(journal, supervisor_id, operation, authorization, hook)
}

fn resume_repair_authorization(
    journal: &mut DurableJournal,
    supervisor_id: &str,
    mut operation: GlobalOperationRecord,
    authorization: &str,
    hook: &mut dyn FnMut(&str),
) -> Result<GlobalOperationRecord, String> {
    if operation.state == GlobalOperationState::Proposed {
        let sequence = journal.last_sequence().saturating_add(1);
        operation.transition(
            GlobalOperationState::Selected,
            sequence,
            Some(SupervisionVerdict::Admit),
            Some(authorization.to_string()),
            Some("reconciliation repair selected at safe boundary".to_string()),
        )?;
        append_operation_record(
            journal,
            supervisor_id,
            JournalKind::OperationArbitrated,
            &operation,
        )?;
        hook("reconcile-after-repair-arbitrated");
    }
    if operation.state == GlobalOperationState::Selected {
        let sequence = journal.last_sequence().saturating_add(1);
        operation.transition(
            GlobalOperationState::Authorized,
            sequence,
            Some(SupervisionVerdict::Admit),
            Some(authorization.to_string()),
            Some("reconciliation repair authorized".to_string()),
        )?;
        append_operation_record(
            journal,
            supervisor_id,
            JournalKind::OperationAuthorized,
            &operation,
        )?;
        hook("reconcile-after-repair-authorized");
    }
    if operation.state != GlobalOperationState::Authorized {
        return Err(format!(
            "repair operation {} is in non-resumable state {}",
            operation.operation_id,
            operation.state.label()
        ));
    }
    Ok(operation)
}

fn complete_repair_operation(
    journal: &mut DurableJournal,
    supervisor_id: &str,
    mut operation: GlobalOperationRecord,
    detail: String,
    hook: &mut dyn FnMut(&str),
) -> Result<GlobalOperationRecord, String> {
    let sequence = journal.last_sequence().saturating_add(1);
    operation.transition(
        GlobalOperationState::Completed,
        sequence,
        Some(SupervisionVerdict::Admit),
        None,
        Some(detail),
    )?;
    append_operation_record(
        journal,
        supervisor_id,
        JournalKind::OperationCompleted,
        &operation,
    )?;
    hook("reconcile-after-repair-completed");
    Ok(operation)
}

fn fail_repair_operation(
    journal: &mut DurableJournal,
    supervisor_id: &str,
    mut operation: GlobalOperationRecord,
    detail: String,
) -> Result<GlobalOperationRecord, String> {
    if operation.state.terminal() {
        return Ok(operation);
    }
    let next = if operation.state == GlobalOperationState::Authorized {
        GlobalOperationState::Failed
    } else if operation.state == GlobalOperationState::Selected {
        GlobalOperationState::Cancelled
    } else {
        GlobalOperationState::Rejected
    };
    let sequence = journal.last_sequence().saturating_add(1);
    operation.transition(
        next,
        sequence,
        Some(SupervisionVerdict::Reject),
        None,
        Some(detail),
    )?;
    let kind = match next {
        GlobalOperationState::Cancelled => JournalKind::OperationCancelled,
        _ => JournalKind::OperationFailed,
    };
    append_operation_record(journal, supervisor_id, kind, &operation)?;
    Ok(operation)
}

fn terminate_pending_adaptation(
    journal: &mut DurableJournal,
    supervisor_id: &str,
    operation: GlobalOperationRecord,
    detail: String,
) -> Result<(), String> {
    if operation.state.terminal() {
        return Ok(());
    }
    fail_repair_operation(journal, supervisor_id, operation, detail)?;
    Ok(())
}

fn restore_baseline_if_needed(
    config_path: &Path,
    active: &mut VersionedAdaptationConfig,
    baseline: &VersionedAdaptationConfig,
) -> Result<(bool, Result<(), String>), String> {
    if active.schema_version != ADAPTATION_SCHEMA_VERSION {
        return Err(format!(
            "active configuration schema {} is unsupported",
            active.schema_version
        ));
    }
    if baseline.schema_version != ADAPTATION_SCHEMA_VERSION {
        return Err(format!(
            "baseline configuration schema {} is unsupported",
            baseline.schema_version
        ));
    }
    if active.config == baseline.config {
        return Ok((false, Ok(())));
    }
    let target_version = active
        .version
        .checked_add(1)
        .ok_or_else(|| "configuration version overflow during repair".to_string())?
        .max(
            baseline
                .version
                .checked_add(1)
                .ok_or_else(|| "baseline version overflow during repair".to_string())?,
        );
    let restored = match restore_config_version(
        config_path,
        target_version,
        baseline.config.clone(),
    ) {
        Ok(value) => value,
        Err(error) => return Ok((false, Err(error))),
    };
    let verified = match ConfigStore::new(config_path).load() {
        Ok(value) => value,
        Err(error) => return Ok((true, Err(format!("readback failed: {error}")))),
    };
    if verified.schema_version != ADAPTATION_SCHEMA_VERSION
        || verified.version != restored.version
        || verified.config != baseline.config
    {
        return Ok((
            true,
            Err(format!(
                "readback mismatch after restoring baseline version {} (effective version {})",
                baseline.version, verified.version
            )),
        ));
    }
    *active = verified;
    Ok((true, Ok(())))
}

fn complete_config_version_repair(
    journal: &mut DurableJournal,
    supervisor_id: &str,
    operation: GlobalOperationRecord,
    target_version: u64,
    authorization: &str,
    hook: &mut dyn FnMut(&str),
) -> Result<(GlobalOperationRecord, ReconciliationAction), String> {
    let operation =
        resume_repair_authorization(journal, supervisor_id, operation, authorization, hook)?;
    let detail = format!(
        "reconciled configuration version {target_version} applied_version={target_version}"
    );
    let completed = complete_repair_operation(
        journal,
        supervisor_id,
        operation,
        detail.clone(),
        hook,
    )?;
    let action = ReconciliationAction {
        operation_id: completed.operation_id.clone(),
        baseline_version: None,
        effective_version: target_version,
        restored: false,
        recovery_operation: Some(completed.operation_id.clone()),
        action: detail,
    };
    Ok((completed, action))
}

/// Inspect and optionally repair the existing configuration store, journal and
/// operation registry. When `repair` is true the caller must hold the journal
/// lock or be the supervisor process that already owns it.
pub fn reconcile_runtime_state_locked(
    config_path: Option<&Path>,
    journal: &mut DurableJournal,
    supervisor_id: &str,
    supervisor_configuration_version: Option<u64>,
    repair: bool,
    authorization: &str,
    hook: &mut dyn FnMut(&str),
) -> Result<ReconciliationReport, String> {
    if repair && authorization.trim().is_empty() {
        return Err("reconciliation repair requires explicit authorization".to_string());
    }
    let checked_at_unix_ms = now_ms();
    let health = journal.health();
    let journal_degraded = health.degraded();
    let mut failure_reasons = Vec::new();
    if let Some(reason) = journal_degraded_reason(health) {
        failure_reasons.push(reason);
    }

    let registry_snapshot = match load_registry_snapshot_for_journal(journal) {
        Ok(snapshot) => snapshot,
        Err(error) => {
            failure_reasons.push(format!("operation registry snapshot error: {error}"));
            None
        }
    };
    let mut registry = GlobalOperationRegistry::from_snapshot_and_journal(
        registry_snapshot.as_ref(),
        journal.records(),
    );
    let mut registry_problems = registry.verify();
    if !registry_problems.is_empty() {
        failure_reasons.push(format!(
            "operation registry consistency problems: {registry_problems:?}"
        ));
    }

    let mut active = match config_path {
        Some(path) => match ConfigStore::new(path).load() {
            Ok(value) => Some(value),
            Err(error) => {
                failure_reasons.push(format!("configuration store load failed: {error}"));
                None
            }
        },
        None => None,
    };
    let config_checked = active.is_some();
    let mut configuration_version_matches = None;
    if let (Some(active_config), Some(version)) = (active.as_ref(), supervisor_configuration_version) {
        if version != 0 {
            let matches = active_config.version == version;
            configuration_version_matches = Some(matches);
            if !matches {
                failure_reasons.push(format!(
                    "supervisor configuration version {version} does not match active configuration version {}",
                    active_config.version
                ));
            }
        }
    }

    let pending_before = pending_adaptation_ids(&registry);
    let active_reconcile_before: Vec<_> = registry
        .operations
        .values()
        .filter(|operation| is_reconcile_operation(operation) && !operation.state.terminal())
        .cloned()
        .collect();
    for operation in &active_reconcile_before {
        if let Err(error) = decode_repair_context(operation) {
            failure_reasons.push(error);
        }
    }
    if config_path.is_none() && !pending_before.is_empty() {
        failure_reasons.push(
            "configuration store path is unavailable; pending adaptation cannot be reconciled"
                .to_string(),
        );
    }
    for operation in registry.operations.values().filter(|operation| is_pending_adaptation(operation)) {
        if let Some(baseline) = adaptation_operation_baseline(operation) {
            if baseline.schema_version != ADAPTATION_SCHEMA_VERSION {
                failure_reasons.push(format!(
                    "pending adaptation {} baseline schema {} is unsupported",
                    operation.operation_id, baseline.schema_version
                ));
            }
        } else if operation.context.is_some() {
            failure_reasons.push(format!(
                "pending adaptation {} has an undecodable baseline context",
                operation.operation_id
            ));
        }
    }
    let pre_incomplete = incomplete_operation_ids(&registry);
    if !pre_incomplete.is_empty() {
        failure_reasons.push(format!(
            "incomplete non-reconciliation operations require manual intervention: {pre_incomplete:?}"
        ));
    }

    let mut recovery_actions = Vec::new();
    let mut repair_operation_ids = Vec::new();
    let mut repaired = false;

    let can_repair = repair
        && failure_reasons.is_empty()
        && !journal_degraded
        && registry_problems.is_empty()
        && active.is_some()
        && config_path.is_some();

    if can_repair {
        let config_path = config_path.expect("checked above");
        // 1. Resume interrupted reconciliation repair operations before looking
        // for new inconsistencies. Their durable authorization is the repair
        // intent; configuration changes never happen before this point.
        let mut active_repairs: Vec<_> = active_reconcile_before
            .iter()
            .filter(|operation| !operation.state.terminal())
            .cloned()
            .collect();
        active_repairs.sort_by_key(|operation| operation.created_sequence);
        for operation in active_repairs {
            let context = match decode_repair_context(&operation) {
                Ok(context) => context,
                Err(error) => {
                    failure_reasons.push(error);
                    break;
                }
            };
            match context.kind.as_str() {
                REPAIR_KIND_CONFIG_VERSION => {
                    let Some(target_version) = context.target_version else {
                        failure_reasons.push(format!(
                            "reconcile operation {} lacks target_version",
                            operation.operation_id
                        ));
                        continue;
                    };
                    if active.as_ref().map(|value| value.version).unwrap_or(0) < target_version {
                        failure_reasons.push(format!(
                            "reconcile operation {} targets version {} beyond active configuration version {}",
                            operation.operation_id,
                            target_version,
                            active.as_ref().map(|value| value.version).unwrap_or(0)
                        ));
                        continue;
                    }
                    match complete_config_version_repair(
                        journal,
                        supervisor_id,
                        operation,
                        target_version,
                        authorization,
                        hook,
                    ) {
                        Ok((completed, action)) => {
                            repaired = true;
                            repair_operation_ids.push(completed.operation_id);
                            recovery_actions.push(action);
                        }
                        Err(error) => failure_reasons.push(format!(
                            "failed to resume configuration-version repair: {error}"
                        )),
                    }
                }
                REPAIR_KIND_ADAPTATION => {
                    let Some(original_id) = context.original_operation_id.as_deref() else {
                        failure_reasons.push(format!(
                            "reconcile operation {} lacks original_operation_id",
                            operation.operation_id
                        ));
                        continue;
                    };
                    let Some(baseline) = context.baseline.as_ref() else {
                        failure_reasons.push(format!(
                            "reconcile operation {} lacks baseline configuration",
                            operation.operation_id
                        ));
                        continue;
                    };
                    match resume_repair_authorization(
                        journal,
                        supervisor_id,
                        operation.clone(),
                        authorization,
                        hook,
                    ) {
                        Ok(authorized) => {
                            let (restored, restore_result) = restore_baseline_if_needed(
                                config_path,
                                active.as_mut().expect("active checked"),
                                baseline,
                            )
                            .map_err(|error| format!("repair failed: {error}"))?;
                            match restore_result {
                                Ok(()) => {
                                    hook("reconcile-after-config-restore");
                                    let current = reload_registry(journal)?;
                                    if let Some(original) = current.operations.get(original_id).cloned() {
                                        let detail = if restored {
                                            format!(
                                                "interrupted adaptation transaction rolled back; baseline_version={} restored below",
                                                baseline.version
                                            )
                                        } else {
                                            format!(
                                                "interrupted adaptation transaction abandoned; baseline_version={} remains effective",
                                                baseline.version
                                            )
                                        };
                                        terminate_pending_adaptation(
                                            journal,
                                            supervisor_id,
                                            original,
                                            detail,
                                        )
                                        .map_err(|error| format!("repair failed: {error}"))?;
                                        hook("reconcile-after-original-failed");
                                    }
                                    let effective = active.as_ref().expect("active checked");
                                    let restored_version = restored.then_some(effective.version);
                                    let recorded_applied = restored_version.or_else(|| {
                                        (effective.version > baseline.version)
                                            .then_some(effective.version)
                                    });
                                    let detail = match restored_version {
                                        Some(version) => format!(
                                            "interrupted adaptation transaction rolled back; baseline_version={} restored_version={version}",
                                            baseline.version
                                        ),
                                        None => format!(
                                            "interrupted adaptation transaction abandoned; baseline_version={} remains effective at version {}",
                                            baseline.version, effective.version
                                        ),
                                    };
                                    let completion_detail = format!(
                                        "{} applied_version={}",
                                        detail,
                                        recorded_applied
                                            .map(|version| version.to_string())
                                            .unwrap_or_else(|| "none".to_string())
                                    );
                                    let completed = complete_repair_operation(
                                        journal,
                                        supervisor_id,
                                        authorized.clone(),
                                        completion_detail,
                                        hook,
                                    )
                                    .map_err(|error| format!("repair failed: {error}"))?;
                                    repaired = true;
                                    repair_operation_ids.push(completed.operation_id.clone());
                                    recovery_actions.push(ReconciliationAction {
                                        operation_id: original_id.to_string(),
                                        baseline_version: Some(baseline.version),
                                        effective_version: effective.version,
                                        restored,
                                        recovery_operation: Some(completed.operation_id),
                                        action: detail,
                                    });
                                }
                                Err(error) => {
                                    let _ = fail_repair_operation(
                                        journal,
                                        supervisor_id,
                                        authorized.clone(),
                                        format!("reconciliation repair failed: {error}"),
                                    );
                                    failure_reasons.push(format!(
                                        "configuration rollback repair failed for {original_id}: {error}"
                                    ));
                                }
                            }
                        }
                        Err(error) => failure_reasons.push(format!(
                            "failed to resume adaptation repair {}: {error}",
                            operation.operation_id
                        )),
                    }
                }
                _ => {}
            }
        }

        if failure_reasons.is_empty() {
            // 2. Start safe rollback repairs for pending adaptation operations
            // not already covered by an interrupted repair operation.
            let current = reload_registry(journal)?;
            let pending_ops: Vec<_> = current
                .operations
                .values()
                .filter(|operation| is_pending_adaptation(operation))
                .cloned()
                .collect();
            let mut pending_ops = pending_ops;
            pending_ops.sort_by_key(|operation| operation.created_sequence);
            for original in pending_ops {
                let baseline = match adaptation_operation_baseline(&original) {
                    Some(baseline) if baseline.schema_version == ADAPTATION_SCHEMA_VERSION => {
                        baseline
                    }
                    _ => {
                        failure_reasons.push(format!(
                            "pending adaptation {} has an undecodable baseline context",
                            original.operation_id
                        ));
                        continue;
                    }
                };
                let repair_id = format!("reconcile-adaptation-{}", original.operation_id);
                let current = reload_registry(journal)?;
                if let Some(existing) = current.operations.get(&repair_id).cloned() {
                    if existing.state.terminal() {
                        failure_reasons.push(format!(
                            "prior adaptation repair operation {repair_id} is terminal in state {}; manual intervention required",
                            existing.state.label()
                        ));
                        continue;
                    }
                    continue;
                }
                let context = RepairContext {
                    kind: REPAIR_KIND_ADAPTATION.to_string(),
                    original_operation_id: Some(original.operation_id.clone()),
                    baseline: Some(baseline.clone()),
                    target_version: None,
                };
                let authorized = match propose_repair_operation(
                    journal,
                    supervisor_id,
                    repair_id.clone(),
                    context,
                    authorization,
                    hook,
                ) {
                    Ok(operation) => operation,
                    Err(error) => {
                        failure_reasons.push(format!(
                            "failed to authorize adaptation repair for {}: {error}",
                            original.operation_id
                        ));
                        continue;
                    }
                };
                let (restored, restore_result) = restore_baseline_if_needed(
                    config_path,
                    active.as_mut().expect("active checked"),
                    &baseline,
                )
                .map_err(|error| format!("repair failed: {error}"))?;
                match restore_result {
                    Ok(()) => {
                        hook("reconcile-after-config-restore");
                        let current = reload_registry(journal)?;
                        if let Some(still_pending) = current
                            .operations
                            .get(&original.operation_id)
                            .cloned()
                            .filter(|operation| !operation.state.terminal())
                        {
                            let detail = if restored {
                                format!(
                                    "interrupted adaptation transaction rolled back; baseline_version={}",
                                    baseline.version
                                )
                            } else {
                                format!(
                                    "interrupted adaptation transaction abandoned; baseline_version={} remains effective",
                                    baseline.version
                                )
                            };
                            terminate_pending_adaptation(
                                journal,
                                supervisor_id,
                                still_pending,
                                detail,
                            )
                            .map_err(|error| format!("repair failed: {error}"))?;
                            hook("reconcile-after-original-failed");
                        }
                        let effective = active.as_ref().expect("active checked");
                        let restored_version = restored.then_some(effective.version);
                        let recorded_applied = restored_version.or_else(|| {
                            (effective.version > baseline.version).then_some(effective.version)
                        });
                        let detail = match restored_version {
                            Some(version) => format!(
                                "interrupted adaptation transaction rolled back; baseline_version={} restored_version={version}",
                                baseline.version
                            ),
                            None => format!(
                                "interrupted adaptation transaction abandoned; baseline_version={} remains effective at version {}",
                                baseline.version, effective.version
                            ),
                        };
                        let completion_detail = format!(
                            "{} applied_version={}",
                            detail,
                            recorded_applied
                                .map(|version| version.to_string())
                                .unwrap_or_else(|| "none".to_string())
                        );
                        match complete_repair_operation(
                            journal,
                            supervisor_id,
                            authorized.clone(),
                            completion_detail,
                            hook,
                        ) {
                            Ok(completed) => {
                                repaired = true;
                                repair_operation_ids.push(completed.operation_id.clone());
                                recovery_actions.push(ReconciliationAction {
                                    operation_id: original.operation_id.clone(),
                                    baseline_version: Some(baseline.version),
                                    effective_version: effective.version,
                                    restored,
                                    recovery_operation: Some(completed.operation_id),
                                    action: detail,
                                });
                            }
                            Err(error) => failure_reasons.push(format!(
                                "failed to complete adaptation repair for {}: {error}",
                                original.operation_id
                            )),
                        }
                    }
                    Err(error) => {
                        let _ = fail_repair_operation(
                            journal,
                            supervisor_id,
                            authorized.clone(),
                            format!("reconciliation repair failed: {error}"),
                        );
                        failure_reasons.push(format!(
                            "configuration rollback repair failed for {}: {error}",
                            original.operation_id
                        ));
                    }
                }
            }
        }

        if failure_reasons.is_empty() {
            // 3. Reconcile configuration versions with no durable operation
            // record. The repair operation lifecycle is the durable audit
            // trail; no configuration content is guessed or rewritten.
            let current = reload_registry(journal)?;
            let recorded = recorded_operation_versions(&current);
            let active_version = active.as_ref().map(|value| value.version).unwrap_or(0);
            let missing = missing_operation_versions(active_version, &recorded);
            for version in missing {
                let repair_id = format!("reconcile-config-version-v{version}");
                let current = reload_registry(journal)?;
                if let Some(existing) = current.operations.get(&repair_id).cloned() {
                    if existing.state.terminal() {
                        failure_reasons.push(format!(
                            "prior configuration-version repair operation {repair_id} is terminal in state {}; manual intervention required",
                            existing.state.label()
                        ));
                    }
                    continue;
                }
                let context = RepairContext {
                    kind: REPAIR_KIND_CONFIG_VERSION.to_string(),
                    original_operation_id: None,
                    baseline: None,
                    target_version: Some(version),
                };
                let operation = match propose_repair_operation(
                    journal,
                    supervisor_id,
                    repair_id.clone(),
                    context,
                    authorization,
                    hook,
                ) {
                    Ok(operation) => operation,
                    Err(error) => {
                        failure_reasons.push(format!(
                            "failed to authorize configuration-version repair v{version}: {error}"
                        ));
                        continue;
                    }
                };
                match complete_config_version_repair(
                    journal,
                    supervisor_id,
                    operation,
                    version,
                    authorization,
                    hook,
                ) {
                    Ok((completed, action)) => {
                        repaired = true;
                        repair_operation_ids.push(completed.operation_id);
                        recovery_actions.push(action);
                    }
                    Err(error) => failure_reasons.push(format!(
                        "failed to complete configuration-version repair v{version}: {error}"
                    )),
                }
            }
        }
    }

    // Recompute the report from durable state.
    if repair && !can_repair && !active_reconcile_before.is_empty() {
        let ids: Vec<_> = active_reconcile_before
            .iter()
            .map(|operation| operation.operation_id.clone())
            .collect();
        let reason = format!(
            "reconciliation repair operations remain incomplete and were not resumed: {ids:?}"
        );
        if !failure_reasons.contains(&reason) {
            failure_reasons.push(reason);
        }
    }
    if !repair && !active_reconcile_before.is_empty() {
        let mut ids: Vec<_> = active_reconcile_before
            .iter()
            .map(|operation| operation.operation_id.clone())
            .collect();
        ids.sort();
        // An active reconciliation operation is a real incomplete repair that a
        // read-only inspection must not report as consistent.
        let mut reason = format!("reconciliation repair operations are incomplete: {ids:?}");
        if config_path.is_none() {
            reason.push_str("; configuration store path unavailable");
        }
        failure_reasons.push(reason);
    }
    // Repair attempts that failed are terminal failures and must not be hidden
    // behind a fresh recorded version.
    registry = match reload_registry(journal) {
        Ok(registry) => registry,
        Err(error) => {
            failure_reasons.push(format!("operation registry reload failed: {error}"));
            GlobalOperationRegistry::from_snapshot_and_journal(None, journal.records())
        }
    };
    registry_problems = registry.verify();
    if !registry_problems.is_empty() {
        let reason = format!("operation registry consistency problems: {registry_problems:?}");
        if !failure_reasons.contains(&reason) {
            failure_reasons.push(reason);
        }
    }
    let pending_after = pending_adaptation_ids(&registry);
    let incomplete_after = incomplete_operation_ids(&registry);
    if !incomplete_after.is_empty() {
        let reason = format!(
            "incomplete non-reconciliation operations require manual intervention: {incomplete_after:?}"
        );
        if !failure_reasons.contains(&reason) {
            failure_reasons.push(reason);
        }
    }
    let recorded_after = recorded_operation_versions(&registry);
    let active_version = active.as_ref().map(|value| value.version).unwrap_or(0);
    let missing_after = missing_operation_versions(active_version, &recorded_after);
    let final_health = journal.health();
    let final_journal_degraded = final_health.degraded();
    if let Some(reason) = journal_degraded_reason(final_health) {
        if !failure_reasons.iter().any(|item| item.starts_with("journal is degraded")) {
            failure_reasons.push(reason);
        }
    }
    if !failure_reasons.is_empty() && repaired {
        // A partially applied repair must stay explicit; completed repair
        // operations remain auditable but the report is not consistent.
        failure_reasons.push("reconciliation completed with unresolved failures".to_string());
    }

    if !pending_after.is_empty() {
        let reason = format!("pending adaptation transactions remain: {pending_after:?}");
        if !failure_reasons.iter().any(|item| item.starts_with("pending adaptation transactions remain")) {
            failure_reasons.push(reason);
        }
    }
    if !missing_after.is_empty() {
        let reason = format!("missing operation versions remain: {missing_after:?}");
        if !failure_reasons.iter().any(|item| item.starts_with("missing operation versions remain")) {
            failure_reasons.push(reason);
        }
    }
    if config_path.is_some() && active.is_none() {
        let reason = "configuration store could not be read; effective configuration unknown".to_string();
        if !failure_reasons.contains(&reason) {
            failure_reasons.push(reason);
        }
    }

    let consistent = !final_journal_degraded
        && failure_reasons.is_empty()
        && registry_problems.is_empty()
        && pending_after.is_empty()
        && incomplete_after.is_empty()
        && missing_after.is_empty()
        && (config_path.is_none() || active.is_some());

    Ok(ReconciliationReport {
        schema_version: RECONCILIATION_SCHEMA_VERSION,
        checked_at_unix_ms,
        config_checked,
        config_path: config_path.map(|path| path.to_string_lossy().to_string()),
        active_configuration_version: active_version,
        supervisor_configuration_version,
        configuration_version_matches,
        effective_configuration: active,
        recorded_operation_versions: recorded_after,
        missing_operation_versions: missing_after,
        pending_adaptations: pending_after,
        incomplete_operations: incomplete_after,
        registry_problems,
        journal_degraded: final_journal_degraded,
        failure_reasons,
        recovery_actions,
        repaired,
        repair_operation_ids,
        consistent,
    })
}

/// Manual CLI entry point. Read-only inspection opens the journal without
/// mutation; repair acquires the existing single-writer journal lock.
pub fn reconcile_runtime_state(
    config_path: &Path,
    journal_path: &Path,
    repair: bool,
    authorization: &str,
) -> Result<ReconciliationReport, String> {
    if repair {
        let _lock = JournalLock::acquire(journal_path, 2_000, 600_000)?;
        let mut journal = DurableJournal::open(journal_path, DEFAULT_JOURNAL_CAPACITY)?;
        reconcile_runtime_state_locked(
            Some(config_path),
            &mut journal,
            "reconcile",
            None,
            true,
            authorization,
            &mut |_| {},
        )
    } else {
        let mut journal = DurableJournal::open(journal_path, DEFAULT_JOURNAL_CAPACITY)?;
        reconcile_runtime_state_locked(
            Some(config_path),
            &mut journal,
            "reconcile",
            None,
            false,
            authorization,
            &mut |_| {},
        )
    }
}

/// CLI helper allowing deterministic child-process crash injection at durable
/// repair phases. It is only used by tests and diagnostics; normal callers use
/// `reconcile_runtime_state`.
pub fn reconcile_runtime_state_with_hook(
    config_path: &Path,
    journal_path: &Path,
    repair: bool,
    authorization: &str,
    hook: &mut dyn FnMut(&str),
) -> Result<ReconciliationReport, String> {
    if repair {
        let _lock = JournalLock::acquire(journal_path, 2_000, 600_000)?;
        let mut journal = DurableJournal::open(journal_path, DEFAULT_JOURNAL_CAPACITY)?;
        reconcile_runtime_state_locked(
            Some(config_path),
            &mut journal,
            "reconcile",
            None,
            true,
            authorization,
            hook,
        )
    } else {
        let mut journal = DurableJournal::open(journal_path, DEFAULT_JOURNAL_CAPACITY)?;
        reconcile_runtime_state_locked(
            Some(config_path),
            &mut journal,
            "reconcile",
            None,
            false,
            authorization,
            hook,
        )
    }
}

/// Build an explicit fail-closed startup report when reconciliation could not
/// even inspect durable state (for example an unreadable configuration file).
pub fn failed_reconciliation_report(
    config_path: Option<&str>,
    supervisor_configuration_version: Option<u64>,
    journal_degraded: bool,
    error: String,
) -> ReconciliationReport {
    ReconciliationReport {
        schema_version: RECONCILIATION_SCHEMA_VERSION,
        checked_at_unix_ms: now_ms(),
        config_checked: false,
        config_path: config_path.map(str::to_string),
        active_configuration_version: 0,
        supervisor_configuration_version,
        configuration_version_matches: None,
        effective_configuration: None,
        recorded_operation_versions: Vec::new(),
        missing_operation_versions: Vec::new(),
        pending_adaptations: Vec::new(),
        incomplete_operations: Vec::new(),
        registry_problems: Vec::new(),
        journal_degraded,
        failure_reasons: vec![error],
        recovery_actions: Vec::new(),
        repaired: false,
        repair_operation_ids: Vec::new(),
        consistent: false,
    }
}
