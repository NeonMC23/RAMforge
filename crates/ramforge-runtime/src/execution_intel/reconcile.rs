//! Requested-versus-effective runtime reconciliation.

use serde::{Deserialize, Serialize};

use crate::benchmark_runner::BenchmarkReport;

use super::config::{ExecutableConfiguration, FieldStatus};

pub const RECONCILE_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReconcileStatus {
    Exact,
    Partial,
    DefaultSubstitution,
    RuntimeOverride,
    Rejected,
    Unknown,
    Unverifiable,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldReconciliation {
    pub name: String,
    pub requested: Option<String>,
    pub effective: Option<String>,
    pub status: ReconcileStatus,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReconciliationReport {
    pub schema_version: u32,
    pub overall: ReconcileStatus,
    pub fields: Vec<FieldReconciliation>,
    pub warnings: Vec<String>,
}

fn exact_or_override(requested: &str, effective: &str) -> (ReconcileStatus, Option<String>) {
    if requested == effective {
        (ReconcileStatus::Exact, None)
    } else if requested.eq_ignore_ascii_case("auto") {
        (
            ReconcileStatus::RuntimeOverride,
            Some(format!("auto resolved to {effective}")),
        )
    } else {
        (
            ReconcileStatus::RuntimeOverride,
            Some(format!("requested {requested}, effective {effective}")),
        )
    }
}

fn compare_field(
    config: &mut ExecutableConfiguration,
    fields: &mut Vec<FieldReconciliation>,
    warnings: &mut Vec<String>,
    name: &str,
    requested: String,
    effective: Option<String>,
) {
    match effective {
        Some(effective) => {
            let (status, note) = exact_or_override(&requested, &effective);
            fields.push(FieldReconciliation {
                name: name.to_string(),
                requested: Some(requested),
                effective: Some(effective.clone()),
                status,
                note: note.unwrap_or_else(|| "matched".to_string()),
            });
            config.set_effective(name, Some(effective), FieldStatus::Verified);
        }
        None => {
            fields.push(FieldReconciliation {
                name: name.to_string(),
                requested: Some(requested),
                effective: None,
                status: ReconcileStatus::Unknown,
                note: "runtime did not expose an effective value".to_string(),
            });
            config.set_effective(name, None, FieldStatus::Unknown);
            warnings.push(format!("{name}: effective value is unobservable"));
        }
    }
}

/// Reconcile a compiled configuration with a real benchmark/runtime report.
/// Only values actually exposed by the report are reconciled.
pub fn reconcile(
    config: &mut ExecutableConfiguration,
    report: &BenchmarkReport,
) -> ReconciliationReport {
    let mut fields = Vec::new();
    let mut warnings = Vec::new();
    compare_field(
        config,
        &mut fields,
        &mut warnings,
        "device_id",
        config.device_id.clone(),
        Some(report.device_id.clone()),
    );
    let requested_gpu_layers = config.gpu_layers.to_string();
    compare_field(
        config,
        &mut fields,
        &mut warnings,
        "gpu_layers",
        requested_gpu_layers,
        report.effective_gpu_layers.map(|value| value.to_string()),
    );
    let requested_context = config.context_tokens.to_string();
    compare_field(
        config,
        &mut fields,
        &mut warnings,
        "context_tokens",
        requested_context,
        report
            .effective_context_tokens
            .map(|value| value.to_string()),
    );
    let requested_batch = config.batch_tokens.to_string();
    compare_field(
        config,
        &mut fields,
        &mut warnings,
        "batch_tokens",
        requested_batch,
        report.effective_batch_tokens.map(|value| value.to_string()),
    );
    let requested_ubatch = config.ubatch_tokens.to_string();
    compare_field(
        config,
        &mut fields,
        &mut warnings,
        "ubatch_tokens",
        requested_ubatch,
        report
            .effective_ubatch_tokens
            .map(|value| value.to_string()),
    );
    let requested_threads = config.threads.to_string();
    compare_field(
        config,
        &mut fields,
        &mut warnings,
        "threads",
        requested_threads,
        report.effective_threads.map(|value| value.to_string()),
    );
    let requested_sequence = config.sequence_max.to_string();
    compare_field(
        config,
        &mut fields,
        &mut warnings,
        "sequence_max",
        requested_sequence,
        report.effective_sequence_max.map(|value| value.to_string()),
    );
    compare_field(
        config,
        &mut fields,
        &mut warnings,
        "threads_batch",
        report.plan.effective.threads_batch.to_string(),
        report
            .effective_threads_batch
            .map(|value| value.to_string()),
    );

    for (name, requested) in [
        ("kv_type_k", config.kv_type_k.clone()),
        ("kv_type_v", config.kv_type_v.clone()),
    ] {
        if report.kv_types_native_readback == Some(true) {
            warnings.push(format!(
                "{name}: native getter reported available but values are not exposed in the report"
            ));
        }
        fields.push(FieldReconciliation {
            name: name.to_string(),
            requested: Some(requested),
            effective: None,
            status: ReconcileStatus::Unverifiable,
            note: "no native KV dtype value in the runtime report".to_string(),
        });
        config.set_effective(&name, None, FieldStatus::Unknown);
    }
    for name in [
        "flash_attn",
        "load_mode",
        "no_repack",
        "offload_kqv",
        "op_offload",
    ] {
        fields.push(FieldReconciliation {
            name: name.to_string(),
            requested: config.requested(name).map(str::to_string),
            effective: None,
            status: ReconcileStatus::Unverifiable,
            note: "requested setting has no native readback".to_string(),
        });
        config.set_effective(name, None, FieldStatus::Unknown);
    }

    if !report.kv_options_forwarded {
        warnings.push(
            "KV/flash options were not forwarded to the native context; requested values are unverified"
                .to_string(),
        );
    }
    let overall = if fields
        .iter()
        .any(|field| field.status == ReconcileStatus::Rejected)
    {
        ReconcileStatus::Rejected
    } else if fields
        .iter()
        .any(|field| field.status == ReconcileStatus::RuntimeOverride)
    {
        ReconcileStatus::RuntimeOverride
    } else if fields.iter().any(|field| {
        matches!(
            field.status,
            ReconcileStatus::Unknown | ReconcileStatus::Unverifiable
        )
    }) {
        ReconcileStatus::Partial
    } else {
        ReconcileStatus::Exact
    };
    ReconciliationReport {
        schema_version: RECONCILE_SCHEMA_VERSION,
        overall,
        fields,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_and_override_are_distinct() {
        assert_eq!(exact_or_override("cpu", "cpu").0, ReconcileStatus::Exact);
        assert_eq!(
            exact_or_override("auto", "cuda0").0,
            ReconcileStatus::RuntimeOverride
        );
        assert_eq!(
            exact_or_override("24", "28").0,
            ReconcileStatus::RuntimeOverride
        );
    }
}
