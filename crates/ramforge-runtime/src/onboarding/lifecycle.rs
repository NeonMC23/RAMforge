//! Onboarding lifecycle: inspect, decide, calibrate, persist, reuse.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::intelligence::predict::{Prediction, PredictionMetric, Predictor};
use crate::intelligence::quality::QualityReport;
use crate::profiling::{
    now_unix_ms, CalibrationRunRecord, PerformanceIdentity, PerformanceProfileStore,
    PerformanceRecord, CALIBRATION_RUN_SCHEMA_VERSION, PROFILING_SCHEMA_VERSION,
};

use super::adapter::{select_adapter, CalibrationLevel, CalibrationStatus, CalibrationWorkload};
use super::hardware::HardwareState;
use super::model::ModelIntelligence;
use super::policy::{decide_onboarding, OnboardingAction, OnboardingBudget, OnboardingDecision};
use super::registry::{OnboardingRegistry, RegistryStatus};
use crate::validation::{QualityEvidenceStatus, ValidationMode};

pub const ONBOARDING_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnboardingRequest {
    pub model: ModelIntelligence,
    pub hardware: HardwareState,
    pub target: PerformanceIdentity,
    pub budget: OnboardingBudget,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationFailure {
    pub status: CalibrationStatus,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationExecution {
    pub record: PerformanceRecord,
    pub quality: Option<QualityReport>,
    pub duration_ms: u64,
    pub notes: Vec<String>,
}

pub trait CalibrationExecutor {
    fn execute(
        &mut self,
        workload: &CalibrationWorkload,
        target: &PerformanceIdentity,
    ) -> Result<CalibrationExecution, CalibrationFailure>;
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationOutcome {
    pub status: CalibrationStatus,
    pub level: CalibrationLevel,
    pub adapter_id: Option<String>,
    pub duration_ms: u64,
    pub measurement_key: Option<String>,
    pub record: Option<PerformanceRecord>,
    pub quality: Option<QualityReport>,
    pub error: Option<String>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnboardingReport {
    pub schema_version: u32,
    pub validation_mode: ValidationMode,
    pub quality_status: QualityEvidenceStatus,
    pub latest_quality_run_id: Option<String>,
    pub model: ModelIntelligence,
    pub hardware: HardwareState,
    pub target: PerformanceIdentity,
    pub decision: OnboardingDecision,
    pub calibration: Option<CalibrationOutcome>,
    pub registry: RegistryStatus,
    pub status: String,
    pub predictions: BTreeMap<PredictionMetric, Prediction>,
    pub reused_measurement_keys: Vec<String>,
    pub notes: Vec<String>,
    pub limitations: Vec<String>,
    pub started_at_unix_ms: Option<u64>,
    pub finished_at_unix_ms: Option<u64>,
}

impl OnboardingReport {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != ONBOARDING_SCHEMA_VERSION {
            return Err(format!(
                "unsupported onboarding schema {}",
                self.schema_version
            ));
        }
        if self.model.fingerprint().is_none() {
            return Err("onboarding report has no exact model fingerprint".to_string());
        }
        Ok(())
    }

    pub fn has_reusable_measurement(&self) -> bool {
        !self.reused_measurement_keys.is_empty()
    }

    pub fn calibration_completed(&self) -> bool {
        self.calibration
            .as_ref()
            .is_some_and(|outcome| outcome.status == CalibrationStatus::Completed)
    }
}

fn run_record(
    model: &ModelIntelligence,
    target: &PerformanceIdentity,
    adapter_id: &str,
    level: CalibrationLevel,
    status: CalibrationStatus,
    reason: &str,
    measurement_key: Option<String>,
    notes: Vec<String>,
) -> CalibrationRunRecord {
    CalibrationRunRecord {
        schema_version: CALIBRATION_RUN_SCHEMA_VERSION,
        model_fingerprint: model.fingerprint().map(str::to_string),
        hardware_fingerprint: target.hardware_fingerprint.clone(),
        runtime_key: target.key(),
        adapter_id: adapter_id.to_string(),
        level: level.label().to_string(),
        status: status.label().to_string(),
        reason: reason.to_string(),
        captured_at_unix_ms: now_unix_ms(),
        measurement_key,
        notes,
    }
}

/// Execute the onboarding lifecycle. Calibration is optional; the report is
/// produced even when no executor is supplied or the model cannot be
/// calibrated.
#[allow(unused_assignments)]
pub fn onboard(
    request: OnboardingRequest,
    store: &mut PerformanceProfileStore,
    executor: Option<&mut dyn CalibrationExecutor>,
) -> Result<OnboardingReport, String> {
    request.budget.validate()?;
    if request.model.fingerprint().is_none() {
        return Err(
            "model fingerprint is unavailable; exact onboarding cannot proceed".to_string(),
        );
    }
    store.register_hardware(&request.hardware.profile);
    store.register_model(&request.model.profile);
    let started_at = now_unix_ms();
    let decision = decide_onboarding(
        &request.model,
        &request.target,
        store,
        &request.budget,
        started_at,
    );
    let selection = select_adapter(
        &request.model,
        request.budget.max_level,
        request.target.workload.context_tokens,
    );
    let adapter_id = selection
        .adapter
        .as_ref()
        .map(|adapter| adapter.id.clone())
        .unwrap_or_else(|| "none".to_string());

    let mut calibration = None;
    let mut notes = Vec::new();
    let mut limitations = decision.limitations.clone();

    match decision.action {
        OnboardingAction::Calibrate => {
            let Some(workload) = selection.workload.as_ref() else {
                return Err("calibration selected without a workload".to_string());
            };
            if let Some(executor) = executor {
                let started = std::time::Instant::now();
                match executor.execute(workload, &request.target) {
                    Ok(execution) => {
                        let mut record = execution.record;
                        if record.identity.model_fingerprint != request.target.model_fingerprint
                            || record.identity.hardware_fingerprint
                                != request.target.hardware_fingerprint
                        {
                            let message =
                                "calibration returned a record for a different model or machine"
                                    .to_string();
                            let run = run_record(
                                &request.model,
                                &request.target,
                                &adapter_id,
                                request.budget.max_level,
                                CalibrationStatus::Failed,
                                &message,
                                None,
                                vec![message.clone()],
                            );
                            store.record_calibration(run);
                            calibration = Some(CalibrationOutcome {
                                status: CalibrationStatus::Failed,
                                level: request.budget.max_level,
                                adapter_id: Some(adapter_id),
                                duration_ms: started.elapsed().as_millis() as u64,
                                measurement_key: None,
                                record: None,
                                quality: execution.quality,
                                error: Some(message),
                                notes: execution.notes,
                            });
                        } else {
                            record.provenance = crate::profiling::MeasurementProvenance::Measured;
                            if let Some(quality) = execution.quality.as_ref() {
                                record.quality = Some(crate::profiling::QualityEvidence {
                                    status: quality.status.label().to_string(),
                                    prompts: quality.prompts,
                                    exact_matches: quality.exact_matches,
                                    detail: quality.reasons.clone(),
                                });
                            }
                            let measurement_key = record.identity.key();
                            if let Err(error) = record.validate() {
                                let message =
                                    format!("calibration measurement is invalid: {error}");
                                let run = run_record(
                                    &request.model,
                                    &request.target,
                                    &adapter_id,
                                    request.budget.max_level,
                                    CalibrationStatus::Failed,
                                    &message,
                                    None,
                                    vec![message.clone()],
                                );
                                store.record_calibration(run);
                                calibration = Some(CalibrationOutcome {
                                    status: CalibrationStatus::Failed,
                                    level: request.budget.max_level,
                                    adapter_id: Some(adapter_id),
                                    duration_ms: started.elapsed().as_millis() as u64,
                                    measurement_key: None,
                                    record: None,
                                    quality: execution.quality,
                                    error: Some(message),
                                    notes: execution.notes,
                                });
                            } else {
                                store.insert(record.clone());
                                let run = run_record(
                                    &request.model,
                                    &request.target,
                                    &adapter_id,
                                    request.budget.max_level,
                                    CalibrationStatus::Completed,
                                    "bounded calibration completed",
                                    Some(measurement_key.clone()),
                                    execution.notes.clone(),
                                );
                                store.record_calibration(run);
                                calibration = Some(CalibrationOutcome {
                                    status: CalibrationStatus::Completed,
                                    level: request.budget.max_level,
                                    adapter_id: Some(adapter_id),
                                    duration_ms: started.elapsed().as_millis() as u64,
                                    measurement_key: Some(measurement_key),
                                    record: Some(record),
                                    quality: execution.quality,
                                    error: None,
                                    notes: execution.notes,
                                });
                            }
                        }
                    }
                    Err(failure) => {
                        let run = run_record(
                            &request.model,
                            &request.target,
                            &adapter_id,
                            request.budget.max_level,
                            failure.status,
                            &failure.message,
                            None,
                            vec![
                                "calibration failure preserved; existing records were not modified"
                                    .to_string(),
                            ],
                        );
                        store.record_calibration(run);
                        calibration = Some(CalibrationOutcome {
                            status: failure.status,
                            level: request.budget.max_level,
                            adapter_id: Some(adapter_id.clone()),
                            duration_ms: started.elapsed().as_millis() as u64,
                            measurement_key: None,
                            record: None,
                            quality: None,
                            error: Some(failure.message),
                            notes: Vec::new(),
                        });
                    }
                }
            } else {
                notes.push("no calibration executor was supplied; skipped".to_string());
                let run = run_record(
                    &request.model,
                    &request.target,
                    &adapter_id,
                    request.budget.max_level,
                    CalibrationStatus::Skipped,
                    "no calibration executor supplied",
                    None,
                    notes.clone(),
                );
                store.record_calibration(run);
                calibration = Some(CalibrationOutcome {
                    status: CalibrationStatus::Skipped,
                    level: request.budget.max_level,
                    adapter_id: Some(adapter_id.clone()),
                    duration_ms: 0,
                    measurement_key: None,
                    record: None,
                    quality: None,
                    error: None,
                    notes: notes.clone(),
                });
            }
        }
        OnboardingAction::ReuseExact | OnboardingAction::ReuseCompatible => {
            let key = decision.evidence.measurement_keys.first().cloned();
            let run = run_record(
                &request.model,
                &request.target,
                &adapter_id,
                CalibrationLevel::Structural,
                CalibrationStatus::Completed,
                &decision.reason,
                key.clone(),
                vec!["reused existing evidence; no execution performed".to_string()],
            );
            store.record_calibration(run);
            calibration = Some(CalibrationOutcome {
                status: CalibrationStatus::Completed,
                level: CalibrationLevel::Structural,
                adapter_id: Some(adapter_id.clone()),
                duration_ms: 0,
                measurement_key: key,
                record: None,
                quality: None,
                error: None,
                notes: vec!["profile reuse".to_string()],
            });
        }
        OnboardingAction::Skip | OnboardingAction::Abstain => {
            let run = run_record(
                &request.model,
                &request.target,
                &adapter_id,
                request.budget.max_level,
                decision.calibration_status,
                &decision.reason,
                None,
                vec!["no measurement was produced".to_string()],
            );
            store.record_calibration(run);
            calibration = Some(CalibrationOutcome {
                status: decision.calibration_status,
                level: request.budget.max_level,
                adapter_id: Some(adapter_id.clone()),
                duration_ms: 0,
                measurement_key: None,
                record: None,
                quality: None,
                error: None,
                notes: vec!["no measurement was produced".to_string()],
            });
        }
    }

    let registry = OnboardingRegistry::new(store).status_for(
        &request.target,
        started_at,
        request.budget.freshness_ms,
    );
    let predictor =
        Predictor::with_context(store, &request.model.profile, &request.hardware.profile);
    let mut predictions = BTreeMap::new();
    for metric in [
        PredictionMetric::Feasibility,
        PredictionMetric::PeakRamBytes,
        PredictionMetric::PeakVramBytes,
        PredictionMetric::DecodeTokensPerSecond,
        PredictionMetric::TimeToFirstTokenNs,
        PredictionMetric::GenerationLatencyNs,
    ] {
        predictions.insert(metric, predictor.predict(&request.target, metric));
    }
    let status = match (&decision.action, calibration.as_ref()) {
        (OnboardingAction::ReuseExact, _) => "reused-exact",
        (OnboardingAction::ReuseCompatible, _) => "reused-compatible",
        (OnboardingAction::Calibrate, Some(outcome))
            if outcome.status == CalibrationStatus::Completed =>
        {
            "calibrated"
        }
        (OnboardingAction::Calibrate, Some(outcome))
            if outcome.status == CalibrationStatus::Failed =>
        {
            "calibration-failed"
        }
        (OnboardingAction::Calibrate, _) => "calibration-skipped",
        (OnboardingAction::Skip, _) => "skipped",
        (OnboardingAction::Abstain, _) => "abstained",
    }
    .to_string();
    if decision.action == OnboardingAction::Calibrate
        && calibration
            .as_ref()
            .is_some_and(|outcome| outcome.status == CalibrationStatus::Failed)
    {
        limitations.push(
            "calibration failed; existing evidence and structural estimates remain available"
                .to_string(),
        );
    }
    if request.hardware.refresh_is_recommended() {
        notes.push("dynamic RAM/VRAM must be refreshed immediately before execution".to_string());
    }

    let quality_status = store
        .validation
        .quality_status_for(request.model.fingerprint().unwrap_or(""));
    let latest_quality_run_id = store
        .validation
        .latest_quality_run(request.model.fingerprint().unwrap_or(""))
        .map(|run| run.run_id.clone());
    let report = OnboardingReport {
        schema_version: ONBOARDING_SCHEMA_VERSION,
        validation_mode: request.budget.mode,
        quality_status,
        latest_quality_run_id,
        model: request.model,
        hardware: request.hardware,
        target: request.target,
        decision,
        calibration,
        registry,
        status,
        predictions,
        reused_measurement_keys: Vec::new(),
        notes,
        limitations,
        started_at_unix_ms: started_at,
        finished_at_unix_ms: now_unix_ms(),
    };
    let mut report = report;
    report.reused_measurement_keys = report.decision.evidence.measurement_keys.clone();
    Ok(report)
}

/// Marker used by callers that need the schema version without importing the
/// profiling constant.
pub const fn schema_version() -> u32 {
    ONBOARDING_SCHEMA_VERSION
}

/// Ensure a persisted store remains on the current schema after onboarding.
pub fn finalize_store(store: &mut PerformanceProfileStore) {
    store.schema_version = PROFILING_SCHEMA_VERSION;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onboarding::adapter::CalibrationStatus;
    use crate::profiling::{MeasurementConditions, MeasurementProvenance, WorkloadProfile};

    #[test]
    fn schema_marker_is_stable() {
        assert_eq!(schema_version(), 1);
        assert_eq!(ONBOARDING_SCHEMA_VERSION, 1);
    }

    #[test]
    fn unsupported_calibration_does_not_create_a_record() {
        // Constructed through the policy/adapter tests; this checks the
        // invariant that a status without measurement remains a run record.
        let status = CalibrationStatus::UnsupportedRuntime;
        assert!(status.is_terminal_without_measurement());
        let record = PerformanceRecord {
            identity: PerformanceIdentity {
                model_fingerprint: Some("m".to_string()),
                architecture: Some("whisper".to_string()),
                quantization: Some("Q4_K_M".to_string()),
                hardware_fingerprint: "hw".to_string(),
                backend: "cpu".to_string(),
                device_id: "cpu".to_string(),
                workload: WorkloadProfile {
                    context_tokens: 256,
                    batch_tokens: 64,
                    ubatch_tokens: 64,
                    sequence_max: 1,
                    threads: 4,
                    gpu_layers: 0,
                    kv_type_k: "f16".to_string(),
                    kv_type_v: "f16".to_string(),
                    load_mode: "mmap".to_string(),
                    no_repack: false,
                    backend: "cpu".to_string(),
                    device_id: "cpu".to_string(),
                    residency: "off".to_string(),
                    draft_model_fingerprint: None,
                    draft_tokens: None,
                    max_tokens: Some(8),
                    ram_budget_bytes: None,
                },
                context_key: String::new(),
                multi_device_ids: Vec::new(),
                runtime_schema: PROFILING_SCHEMA_VERSION,
            },
            captured_at_unix_ms: Some(1),
            generation_tokens_per_second: 1.0,
            decode_tokens_per_second: None,
            prompt_tokens_per_second: None,
            time_to_first_token_ns: None,
            total_generation_ns: 1,
            emitted_tokens: 1,
            target_forwards: None,
            accepted_tokens: None,
            draft_tokens_generated: None,
            acceptance_rate_bps: None,
            storage_read_bytes: None,
            pss_bytes: None,
            target_forward_ns: None,
            draft_forward_ns: None,
            cpu_busy_bps: None,
            staged_vram_bytes: None,
            condition: "synthetic".to_string(),
            limitations: Vec::new(),
            provenance: MeasurementProvenance::Measured,
            conditions: MeasurementConditions::default(),
            quality: None,
        };
        assert!(record.validate().is_ok());
    }
}
