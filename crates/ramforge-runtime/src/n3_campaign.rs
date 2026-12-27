//! Target-scoped N3.1 bounded-generation campaign orchestration.
//!
//! This is the experimental campaign harness for the real NemoChonk target.
//! Reusable limits, resource guards, observations, stop reasons and context
//! dispositions live in `bounded_generation`; the execution method lives on
//! `InferenceService`. This module only plans/sequences authorized target
//! requests, records comparisons, and produces evidence reports.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::bounded_generation::capture_generation_resource_snapshot;
use crate::bounded_generation::{
    check_generation_resource_limits, BoundedGenerationReport, BoundedGenerationRequest,
    GenerationContextDisposition, GenerationOutcome, GenerationPeakMetrics,
    GenerationResourceLimits, GenerationResourceObservation, GenerationStopReason,
};
use crate::forgecore::ForgeCoreTokenizerInfo;
use crate::inference_service::{
    BoundedCpuServiceContract, InferenceService, ServiceCapabilities, ServiceState, ServiceStatus,
    ServiceUnloadReport,
};
use crate::n3_experiment::{
    validate_n3_activation, N3ExperimentAuthorization, N3ExperimentInputMode,
    N3_EXPERIMENT_SCHEMA_VERSION,
};

pub const N3_CAMPAIGN_SCHEMA_VERSION: u32 = 1;
pub const N3_CAMPAIGN_MAX_REQUESTS: usize = 64;
/// Stricter host-availability stop for sustained N3.1 campaign runs.
pub const N3_CAMPAIGN_MIN_HOST_AVAILABLE_BYTES: u64 = 1024 * 1024 * 1024;
/// Explicit observation guard for file-backed mapped model pages. This is
/// tracked separately from anonymous memory and only applies to explicit
/// campaign/request limits; mapped pages are reclaimable by the kernel.
pub const N3_CAMPAIGN_DEFAULT_MAX_FILE_BACKED_RESIDENT_BYTES: u64 = 12 * 1024 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum N3CampaignExpectation {
    Completed,
    Cancelled,
    TimedOut,
    ResourceLimit,
    SinkError,
    Rejected,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct N3CampaignRequestSpec {
    pub id: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub prompt_tokens: Option<Vec<u32>>,
    pub max_generated_tokens: u32,
    #[serde(default)]
    pub max_prompt_tokens: Option<u32>,
    pub timeout_ms: u64,
    #[serde(default)]
    pub stop_tokens: Vec<u32>,
    pub min_host_available_bytes: u64,
    pub max_anonymous_bytes: u64,
    #[serde(default)]
    pub max_anonymous_growth_bytes: Option<u64>,
    pub max_file_backed_resident_bytes: u64,
    #[serde(default)]
    pub max_file_backed_growth_bytes: Option<u64>,
    #[serde(default)]
    pub fresh_context: bool,
    #[serde(default)]
    pub recover_failed_context: bool,
    #[serde(default)]
    pub pre_cancel: bool,
    #[serde(default)]
    pub cancel_after_ms: Option<u64>,
    #[serde(default)]
    pub cancel_after_stream_pieces: Option<u32>,
    #[serde(default)]
    pub sink_fail_after_stream_pieces: Option<u32>,
    #[serde(default)]
    pub compare_to: Option<String>,
    pub expectation: N3CampaignExpectation,
    #[serde(default)]
    pub expected_stop_reason: Option<GenerationStopReason>,
    #[serde(default)]
    pub expected_generated_tokens: Option<u64>,
    #[serde(default)]
    pub require_partial_prompt_decode: bool,
}

impl N3CampaignRequestSpec {
    pub fn validate(&self, plan: &N3CampaignPlan) -> Result<(), String> {
        if self.id.trim().is_empty() || self.id.len() > 96 {
            return Err("campaign request id must be non-empty and at most 96 bytes".to_string());
        }
        match plan.input_mode {
            N3ExperimentInputMode::ExplicitTokens => {
                if self.prompt.is_some() {
                    return Err(format!(
                        "request '{}' in explicit_tokens campaign must not set prompt",
                        self.id
                    ));
                }
                let tokens = self.prompt_tokens.as_ref().ok_or_else(|| {
                    format!(
                        "request '{}' in explicit_tokens campaign requires prompt_tokens",
                        self.id
                    )
                })?;
                if tokens.is_empty() {
                    return Err(format!("request '{}' prompt_tokens is empty", self.id));
                }
                if let Some(limit) = self.max_prompt_tokens {
                    if tokens.len() > limit as usize {
                        return Err(format!(
                            "request '{}' prompt has {} tokens, exceeding max_prompt_tokens {limit}",
                            self.id,
                            tokens.len()
                        ));
                    }
                }
            }
            N3ExperimentInputMode::TextPromptStreaming => {
                if self.prompt_tokens.is_some() {
                    return Err(format!(
                        "request '{}' in text_prompt_streaming campaign must not set prompt_tokens",
                        self.id
                    ));
                }
                let prompt = self.prompt.as_deref().ok_or_else(|| {
                    format!(
                        "request '{}' in text_prompt_streaming campaign requires prompt",
                        self.id
                    )
                })?;
                if prompt.is_empty() {
                    return Err(format!("request '{}' prompt is empty", self.id));
                }
            }
        }
        if self.max_generated_tokens == 0 || self.max_generated_tokens > plan.max_generated_tokens {
            return Err(format!(
                "request '{}' max_generated_tokens must be in 1..={}, got {}",
                self.id, plan.max_generated_tokens, self.max_generated_tokens
            ));
        }
        if let Some(limit) = self.max_prompt_tokens {
            if limit == 0 || limit > plan.max_prompt_tokens {
                return Err(format!(
                    "request '{}' max_prompt_tokens must be in 1..={}, got {}",
                    self.id, plan.max_prompt_tokens, limit
                ));
            }
        }
        if self.timeout_ms == 0 {
            return Err(format!("request '{}' timeout_ms must be > 0", self.id));
        }
        if self.min_host_available_bytes == 0 {
            return Err(format!(
                "request '{}' min_host_available_bytes must be > 0",
                self.id
            ));
        }
        if self.max_anonymous_bytes == 0 {
            return Err(format!(
                "request '{}' max_anonymous_bytes must be > 0",
                self.id
            ));
        }
        if self.max_file_backed_resident_bytes == 0 {
            return Err(format!(
                "request '{}' max_file_backed_resident_bytes must be > 0",
                self.id
            ));
        }
        let controls = [
            self.pre_cancel,
            self.cancel_after_ms.is_some(),
            self.cancel_after_stream_pieces.is_some(),
            self.sink_fail_after_stream_pieces.is_some(),
        ]
        .into_iter()
        .filter(|active| *active)
        .count();
        if controls > 1 {
            return Err(format!(
                "request '{}' must set at most one of pre_cancel/cancel_after_ms/cancel_after_stream_pieces/sink_fail_after_stream_pieces",
                self.id
            ));
        }
        if self.cancel_after_ms == Some(0) {
            return Err(format!("request '{}' cancel_after_ms must be > 0", self.id));
        }
        if self.cancel_after_stream_pieces == Some(0) {
            return Err(format!(
                "request '{}' cancel_after_stream_pieces must be > 0",
                self.id
            ));
        }
        if self.sink_fail_after_stream_pieces == Some(0) {
            return Err(format!(
                "request '{}' sink_fail_after_stream_pieces must be > 0",
                self.id
            ));
        }
        if (self.pre_cancel
            || self.cancel_after_ms.is_some()
            || self.cancel_after_stream_pieces.is_some())
            && self.expectation != N3CampaignExpectation::Cancelled
        {
            return Err(format!(
                "request '{}' has a cancellation control but expectation is not cancelled",
                self.id
            ));
        }
        if self.sink_fail_after_stream_pieces.is_some()
            && self.expectation != N3CampaignExpectation::SinkError
        {
            return Err(format!(
                "request '{}' has sink failure control but expectation is not sink_error",
                self.id
            ));
        }
        if let Some(compare) = self.compare_to.as_deref() {
            if compare == self.id {
                return Err(format!(
                    "request '{}' compare_to references itself",
                    self.id
                ));
            }
            if self.expectation != N3CampaignExpectation::Completed {
                return Err(format!(
                    "request '{}' compare_to requires completed expectation",
                    self.id
                ));
            }
        }
        if let Some(expected) = self.expected_stop_reason {
            if self.expectation == N3CampaignExpectation::Completed && !expected.is_completed() {
                return Err(format!(
                    "request '{}' completed expectation cannot expect stop reason {}",
                    self.id,
                    expected.label()
                ));
            }
        }
        if let (Some(expected), Some(limit)) = (
            self.expected_generated_tokens,
            Some(self.max_generated_tokens),
        ) {
            if expected > limit as u64 {
                return Err(format!(
                    "request '{}' expected_generated_tokens {expected} exceeds max_generated_tokens {limit}",
                    self.id
                ));
            }
        }
        let resource_limits = self.resource_limits();
        resource_limits.validate()?;
        Ok(())
    }

    pub fn resource_limits(&self) -> GenerationResourceLimits {
        GenerationResourceLimits {
            min_host_available_bytes: Some(self.min_host_available_bytes),
            max_anonymous_bytes: Some(self.max_anonymous_bytes),
            max_anonymous_growth_bytes: self.max_anonymous_growth_bytes,
            max_file_backed_resident_bytes: Some(self.max_file_backed_resident_bytes),
            max_file_backed_growth_bytes: self.max_file_backed_growth_bytes,
        }
    }

    pub fn bounded_request(&self) -> BoundedGenerationRequest {
        BoundedGenerationRequest {
            prompt: self.prompt.clone(),
            prompt_tokens: self.prompt_tokens.clone(),
            max_generated_tokens: self.max_generated_tokens,
            max_prompt_tokens: self.max_prompt_tokens,
            temperature: 0.0,
            top_k: None,
            top_p: None,
            seed: None,
            stop_tokens: self.stop_tokens.clone(),
            timeout_ms: Some(self.timeout_ms),
            resource_limits: self.resource_limits(),
            context_reuse: crate::bounded_generation::ContextReusePolicy::ServiceDefault,
            observation_profile: crate::performance::ObservationProfile::Full,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct N3CampaignPlan {
    pub schema_version: u32,
    pub experiment_id: String,
    pub target_model_fingerprint: String,
    pub input_mode: N3ExperimentInputMode,
    pub max_generated_tokens: u32,
    pub max_prompt_tokens: u32,
    #[serde(default)]
    pub prefix_reuse: bool,
    pub requests: Vec<N3CampaignRequestSpec>,
}

impl N3CampaignPlan {
    pub fn authorization(&self) -> N3ExperimentAuthorization {
        N3ExperimentAuthorization {
            schema_version: N3_EXPERIMENT_SCHEMA_VERSION,
            experiment_id: self.experiment_id.clone(),
            target_model_fingerprint: self.target_model_fingerprint.clone(),
            input_mode: self.input_mode,
            max_generated_tokens: self.max_generated_tokens,
            max_prompt_tokens: self.max_prompt_tokens,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != N3_CAMPAIGN_SCHEMA_VERSION {
            return Err(format!(
                "unsupported N3 campaign schema {} (expected {})",
                self.schema_version, N3_CAMPAIGN_SCHEMA_VERSION
            ));
        }
        self.authorization().validate()?;
        if self.requests.is_empty() || self.requests.len() > N3_CAMPAIGN_MAX_REQUESTS {
            return Err(format!(
                "campaign must contain 1..={N3_CAMPAIGN_MAX_REQUESTS} requests"
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        for (index, request) in self.requests.iter().enumerate() {
            if !seen.insert(request.id.clone()) {
                return Err(format!("duplicate campaign request id '{}'", request.id));
            }
            request.validate(self)?;
            if let Some(compare) = request.compare_to.as_deref() {
                // Reference must be an earlier request in the same plan.
                let reference_index = self
                    .requests
                    .iter()
                    .position(|candidate| candidate.id == compare)
                    .ok_or_else(|| {
                        format!(
                            "request '{}' compare_to references unknown id '{compare}'",
                            request.id
                        )
                    })?;
                if reference_index >= index {
                    return Err(format!(
                        "request '{}' compare_to '{compare}' must reference an earlier request",
                        request.id
                    ));
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct N3CampaignComparison {
    pub reference_id: String,
    pub token_ids_equal: bool,
    pub text_equal: bool,
    pub reference_observation_count: usize,
    pub current_observation_count: usize,
    pub full_observation_checksums_equal: bool,
    pub tail_observation_checksums_equal: bool,
    pub reference_prompt_reused_tokens: Option<u64>,
    pub current_prompt_reused_tokens: Option<u64>,
    pub reference_stop_reason: Option<GenerationStopReason>,
    pub current_stop_reason: GenerationStopReason,
    pub comparison_ok: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct N3CampaignRequestResult {
    pub spec: N3CampaignRequestSpec,
    pub fresh_context_prepared: bool,
    pub context_prepare_error: Option<String>,
    pub bounded: Option<BoundedGenerationReport>,
    pub streamed_text: String,
    pub stream_pieces: Vec<String>,
    pub streaming_matches_report_text: Option<bool>,
    pub non_streaming_text: Option<String>,
    pub non_streaming_text_error: Option<String>,
    pub non_streaming_matches_report_text: Option<bool>,
    pub prompt_tokens_match_generation: Option<bool>,
    pub comparison: Option<N3CampaignComparison>,
    pub elapsed_ms: u64,
    pub expectation_met: bool,
    pub expectation_detail: Option<String>,
    pub success: bool,
    pub state_after: ServiceState,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct N3CampaignReport {
    pub schema_version: u32,
    pub authorization: N3ExperimentAuthorization,
    pub plan: N3CampaignPlan,
    pub service_capabilities_before: Option<ServiceCapabilities>,
    pub bounded_cpu_contract: Option<BoundedCpuServiceContract>,
    pub provider_tokenizer: Option<ForgeCoreTokenizerInfo>,
    pub admission_load: Option<crate::bounded_cpu::BoundedCpuAdmissionDecision>,
    pub admission_context: Option<crate::bounded_cpu::BoundedCpuAdmissionDecision>,
    pub bounded_residency: Option<crate::bounded_cpu::BoundedCpuResidencyReport>,
    pub service_status_after_context: Option<ServiceStatus>,
    pub stages: Vec<GenerationResourceObservation>,
    pub requests: Vec<N3CampaignRequestResult>,
    pub unload_report: Option<ServiceUnloadReport>,
    pub service_status_after_unload: Option<ServiceStatus>,
    pub total_generated_tokens: u64,
    pub completed_requests: u64,
    pub total_requests: u64,
    pub elapsed_ms: u64,
    pub success: bool,
    pub error: Option<String>,
    pub stop_reason: Option<String>,
    pub global_peak: GenerationPeakMetrics,
}

fn campaign_global_limits(admitted_anonymous_bytes: Option<u64>) -> GenerationResourceLimits {
    GenerationResourceLimits {
        min_host_available_bytes: Some(N3_CAMPAIGN_MIN_HOST_AVAILABLE_BYTES),
        max_anonymous_bytes: admitted_anonymous_bytes.map(|limit| limit.saturating_mul(9) / 10),
        max_anonymous_growth_bytes: None,
        max_file_backed_resident_bytes: None,
        max_file_backed_growth_bytes: None,
    }
}

fn check_campaign_global_guard(
    stage: &str,
    admitted_anonymous_bytes: Option<u64>,
) -> Result<GenerationResourceObservation, String> {
    let observation = crate::bounded_generation::capture_generation_resource_snapshot();
    let staging = GenerationResourceObservation {
        stage: stage.to_string(),
        resource: observation,
        mapping_residency: None,
        native_memory: None,
        observation_kind: crate::bounded_generation::ResourceObservationKind::FullSample,
        guard_evaluated: false,
        mapping_reused: false,
        mapping_sample_age_ns: None,
    };
    let limits = campaign_global_limits(admitted_anonymous_bytes);
    check_generation_resource_limits(
        &crate::bounded_generation::GenerationResourceSnapshot::default(),
        None,
        &staging.resource,
        None,
        &limits,
        stage,
    )
    .map_err(|breach| breach.detail)?;
    Ok(staging)
}

fn finish_campaign_report(
    mut service: InferenceService,
    mut report: N3CampaignReport,
    error: Option<String>,
) -> N3CampaignReport {
    if let Some(message) = error {
        report.error = Some(message);
    }
    report.unload_report = Some(service.unload_with_report());
    report.service_status_after_unload = Some(service.status());
    report
        .stages
        .push(service.generation_resource_observation("after_unload", false));
    let unload_ok = report.unload_report.as_ref().is_some_and(|unload| {
        unload.state_after == ServiceState::Terminated
            && unload.errors.is_empty()
            && unload
                .mapping_after
                .as_ref()
                .is_some_and(|mapping| mapping.mapping_count == 0 && mapping.mapped_bytes == 0)
    });
    drop(service);
    let after_drop = capture_generation_resource_snapshot();
    report.stages.push(GenerationResourceObservation {
        stage: "after_drop".to_string(),
        resource: after_drop,
        mapping_residency: None,
        native_memory: None,
        observation_kind: crate::bounded_generation::ResourceObservationKind::FullSample,
        guard_evaluated: false,
        mapping_reused: false,
        mapping_sample_age_ns: None,
    });
    report.total_requests = report.requests.len() as u64;
    report.completed_requests = report
        .requests
        .iter()
        .filter(|result| {
            result
                .bounded
                .as_ref()
                .is_some_and(|bounded| bounded.outcome == GenerationOutcome::Completed)
        })
        .count() as u64;
    report.total_generated_tokens = report
        .requests
        .iter()
        .filter_map(|result| result.bounded.as_ref())
        .map(|bounded| {
            bounded
                .generation
                .as_ref()
                .map(|generation| generation.stats.generated_tokens)
                .unwrap_or(bounded.partial_token_ids.len() as u64)
        })
        .sum();
    if !unload_ok && report.error.is_none() {
        report.error = Some(format!(
            "N3.1 campaign unload verification failed: state={:?} mapping_after={:?} errors={:?}",
            report
                .unload_report
                .as_ref()
                .map(|unload| unload.state_after),
            report
                .unload_report
                .as_ref()
                .and_then(|unload| unload.mapping_after.as_ref()),
            report
                .unload_report
                .as_ref()
                .map(|unload| unload.errors.clone())
        ));
    }
    report.success = report.error.is_none()
        && report.requests.len() == report.plan.requests.len()
        && report.requests.iter().all(|result| result.success)
        && unload_ok;
    report
}

struct StreamCapture {
    text: String,
    pieces: Vec<String>,
}

fn run_request_with_controls(
    service: &mut InferenceService,
    request: &BoundedGenerationRequest,
    spec: &N3CampaignRequestSpec,
) -> (BoundedGenerationReport, StreamCapture) {
    let cancel = AtomicBool::new(spec.pre_cancel);
    let mut capture = StreamCapture {
        text: String::new(),
        pieces: Vec::new(),
    };
    let mut emitted = 0u32;
    let mut sink = |piece: &str| -> Result<(), String> {
        capture.text.push_str(piece);
        capture.pieces.push(piece.to_string());
        emitted = emitted.saturating_add(1);
        if let Some(limit) = spec.cancel_after_stream_pieces {
            if emitted >= limit {
                cancel.store(true, Ordering::Relaxed);
            }
        }
        if let Some(limit) = spec.sink_fail_after_stream_pieces {
            if emitted >= limit {
                return Err(format!(
                    "simulated campaign sink failure after piece {emitted}"
                ));
            }
        }
        Ok(())
    };
    let report = if let Some(delay_ms) = spec.cancel_after_ms {
        std::thread::scope(|scope| {
            let cancel_ref = &cancel;
            scope.spawn(move || {
                std::thread::sleep(Duration::from_millis(delay_ms));
                cancel_ref.store(true, Ordering::Relaxed);
            });
            service.generate_bounded(request, &cancel, &mut sink)
        })
    } else {
        service.generate_bounded(request, &cancel, &mut sink)
    };
    (report, capture)
}

fn report_tokens_and_text(report: &BoundedGenerationReport) -> (Vec<u32>, String) {
    if let Some(generation) = report.generation.as_ref() {
        (generation.token_ids.clone(), generation.text.clone())
    } else {
        (
            report.partial_token_ids.clone(),
            report.partial_text.clone().unwrap_or_default(),
        )
    }
}

fn comparison_ok(comparison: &N3CampaignComparison) -> bool {
    comparison.token_ids_equal
        && comparison.text_equal
        && comparison.tail_observation_checksums_equal
        && (comparison.reference_observation_count != comparison.current_observation_count
            || comparison.full_observation_checksums_equal)
}

/// Execute one authorized N3.1 bounded-generation campaign against the loaded
/// target service. The service must be constructed with the validated bounded
/// CPU plan and default bounded policy; authorization is revalidated before
/// load. Every request is bounded by explicit limits; unexpected results stop
/// the campaign before unload evidence is recorded.
pub fn run_n3_bounded_generation_campaign(
    mut service: InferenceService,
    plan: N3CampaignPlan,
) -> N3CampaignReport {
    let started = Instant::now();
    let authorization = plan.authorization();
    let mut report = N3CampaignReport {
        schema_version: N3_CAMPAIGN_SCHEMA_VERSION,
        authorization: authorization.clone(),
        plan: plan.clone(),
        service_capabilities_before: None,
        bounded_cpu_contract: None,
        provider_tokenizer: None,
        admission_load: None,
        admission_context: None,
        bounded_residency: None,
        service_status_after_context: None,
        stages: Vec::new(),
        requests: Vec::new(),
        unload_report: None,
        service_status_after_unload: None,
        total_generated_tokens: 0,
        completed_requests: 0,
        total_requests: 0,
        elapsed_ms: 0,
        success: false,
        error: None,
        stop_reason: None,
        global_peak: GenerationPeakMetrics::default(),
    };
    report
        .stages
        .push(service.generation_resource_observation("before_load", true));
    if let Err(error) = plan.validate() {
        return finish_campaign_report(service, report, Some(error));
    }
    if let Err(error) =
        validate_n3_activation(service.plan(), service.bounded_cpu_policy(), &authorization)
    {
        return finish_campaign_report(service, report, Some(error));
    }
    if let Err(error) = service.authorize_n3_bounded_cpu_experiment(authorization.clone()) {
        return finish_campaign_report(service, report, Some(error.to_string()));
    }
    report.service_capabilities_before = Some(service.capabilities());
    report.bounded_cpu_contract = Some(service.bounded_cpu_service_contract());

    if let Err(error) = service.load() {
        report.admission_load = service.bounded_cpu_admission().cloned();
        report
            .stages
            .push(service.generation_resource_observation("after_load_error", false));
        return finish_campaign_report(
            service,
            report,
            Some(format!("model load failed: {error}")),
        );
    }
    report.admission_load = service.bounded_cpu_admission().cloned();
    report.provider_tokenizer = service.provider_tokenizer_info().cloned();
    report
        .stages
        .push(service.generation_resource_observation("after_load", true));
    let load_admitted = report
        .admission_load
        .as_ref()
        .and_then(|decision| decision.host_anonymous_required_bytes);
    if let Err(reason) = check_campaign_global_guard("after_load", load_admitted) {
        report.stop_reason = Some(reason.clone());
        return finish_campaign_report(service, report, Some(reason));
    }
    if let Err(error) = service.create_session() {
        report.admission_context = service.bounded_cpu_admission().cloned();
        report.bounded_residency = service.bounded_cpu_residency().cloned();
        report
            .stages
            .push(service.generation_resource_observation("after_context_error", false));
        return finish_campaign_report(
            service,
            report,
            Some(format!("context construction failed: {error}")),
        );
    }
    report.admission_context = service.bounded_cpu_admission().cloned();
    report.bounded_residency = service.bounded_cpu_residency().cloned();
    report.service_status_after_context = Some(service.status());
    report.provider_tokenizer = service.provider_tokenizer_info().cloned();
    report
        .stages
        .push(service.generation_resource_observation("after_context", true));
    let admitted_anonymous = report
        .admission_context
        .as_ref()
        .and_then(|decision| decision.host_anonymous_required_bytes);
    if let Err(reason) = check_campaign_global_guard("after_context", admitted_anonymous) {
        report.stop_reason = Some(reason.clone());
        return finish_campaign_report(service, report, Some(reason));
    }

    let mut campaign_error: Option<String> = None;
    for spec in &plan.requests {
        let request_started = Instant::now();
        let mut fresh_context_prepared = false;
        let mut context_prepare_error = None;
        if spec.recover_failed_context {
            if let Err(error) = service.recover_failed_context() {
                context_prepare_error = Some(format!("failed context recovery: {error}"));
            }
        }
        if context_prepare_error.is_none() && spec.fresh_context {
            match service.create_session() {
                Ok(()) => {
                    fresh_context_prepared = true;
                    report.stages.push(service.generation_resource_observation(
                        &format!("after_fresh_context_{}", spec.id),
                        false,
                    ));
                }
                Err(error) => {
                    context_prepare_error =
                        Some(format!("fresh context preparation failed: {error}"));
                }
            }
        }
        if let Some(error) = context_prepare_error {
            report.requests.push(N3CampaignRequestResult {
                spec: spec.clone(),
                fresh_context_prepared,
                context_prepare_error: Some(error.clone()),
                bounded: None,
                streamed_text: String::new(),
                stream_pieces: Vec::new(),
                streaming_matches_report_text: None,
                non_streaming_text: None,
                non_streaming_text_error: None,
                non_streaming_matches_report_text: None,
                prompt_tokens_match_generation: None,
                comparison: None,
                elapsed_ms: u64::try_from(request_started.elapsed().as_millis())
                    .unwrap_or(u64::MAX),
                expectation_met: false,
                expectation_detail: Some(error.clone()),
                success: false,
                state_after: service.state(),
            });
            campaign_error = Some(format!("request '{}': {error}", spec.id));
            break;
        }
        let request = spec.bounded_request();
        let (bounded, capture) = run_request_with_controls(&mut service, &request, spec);
        let (tokens, text) = report_tokens_and_text(&bounded);
        let streaming_matches_report_text = bounded
            .generation
            .as_ref()
            .map(|generation| capture.text == generation.text)
            .or_else(|| {
                bounded
                    .partial_text
                    .as_ref()
                    .map(|partial| capture.text == *partial)
            });
        let (non_streaming_text, non_streaming_text_error) = if tokens.is_empty() {
            (None, None)
        } else {
            match service.decode_token_ids_with_provider_tokenizer(&tokens) {
                Ok(decoded) => (Some(decoded), None),
                Err(error) => (None, Some(error.to_string())),
            }
        };
        let non_streaming_matches_report_text =
            non_streaming_text.as_ref().map(|decoded| *decoded == text);
        let prompt_tokens_match_generation = bounded
            .prompt_tokens
            .as_ref()
            .zip(bounded.generation.as_ref())
            .map(|(prompt_tokens, generation)| {
                generation.stats.prompt_tokens == prompt_tokens.len() as u64
            });
        let comparison = spec.compare_to.as_deref().and_then(|reference_id| {
            let reference = report
                .requests
                .iter()
                .find(|result| result.spec.id == reference_id)?;
            let reference_bounded = reference.bounded.as_ref()?;
            let (reference_tokens, reference_text) = report_tokens_and_text(reference_bounded);
            let reference_checksums: Vec<String> = reference_bounded
                .observations
                .iter()
                .map(|observation| observation.logits_checksum_fnv1a64.clone())
                .collect();
            let current_checksums: Vec<String> = bounded
                .observations
                .iter()
                .map(|observation| observation.logits_checksum_fnv1a64.clone())
                .collect();
            let full_equal = reference_checksums == current_checksums;
            let tail = reference_checksums.len().min(current_checksums.len());
            let tail_equal = tail > 0
                && reference_checksums[reference_checksums.len() - tail..]
                    == current_checksums[current_checksums.len() - tail..];
            let reference_prompt_reused_tokens = reference_bounded
                .generation
                .as_ref()
                .map(|generation| generation.stats.prompt_reused_tokens);
            let current_prompt_reused_tokens = bounded
                .generation
                .as_ref()
                .map(|generation| generation.stats.prompt_reused_tokens);
            let mut comparison = N3CampaignComparison {
                reference_id: reference_id.to_string(),
                token_ids_equal: reference_tokens == tokens,
                text_equal: reference_text == text,
                reference_observation_count: reference_checksums.len(),
                current_observation_count: current_checksums.len(),
                full_observation_checksums_equal: full_equal,
                tail_observation_checksums_equal: tail_equal,
                reference_prompt_reused_tokens,
                current_prompt_reused_tokens,
                reference_stop_reason: Some(reference_bounded.stop_reason),
                current_stop_reason: bounded.stop_reason,
                comparison_ok: false,
            };
            comparison.comparison_ok = comparison_ok(&comparison);
            Some(comparison)
        });

        let mut expectation_failures = Vec::new();
        match spec.expectation {
            N3CampaignExpectation::Completed => {
                if bounded.outcome != GenerationOutcome::Completed {
                    expectation_failures
                        .push(format!("expected completed, got {:?}", bounded.outcome));
                }
                if bounded.generation.is_none() {
                    expectation_failures.push("missing completed GenerationReport".to_string());
                }
                if streaming_matches_report_text != Some(true) {
                    expectation_failures.push(format!(
                        "stream/report mismatch: {streaming_matches_report_text:?}"
                    ));
                }
                if non_streaming_matches_report_text != Some(true) {
                    expectation_failures.push(format!(
                        "non-streaming/report mismatch: {non_streaming_matches_report_text:?}, error={non_streaming_text_error:?}"
                    ));
                }
                if prompt_tokens_match_generation != Some(true) {
                    expectation_failures.push(format!(
                        "prompt accounting mismatch: {prompt_tokens_match_generation:?}"
                    ));
                }
                if !bounded.observation_errors.is_empty() {
                    expectation_failures.push(format!(
                        "observation errors: {:?}",
                        bounded.observation_errors
                    ));
                }
                if bounded.context_disposition != GenerationContextDisposition::Reusable
                    || bounded.state_after != ServiceState::Ready
                {
                    expectation_failures.push(format!(
                        "unexpected state/disposition after completion: {:?}/{:?}",
                        bounded.state_after, bounded.context_disposition
                    ));
                }
            }
            N3CampaignExpectation::Cancelled => {
                if bounded.outcome != GenerationOutcome::Cancelled
                    || bounded.stop_reason != GenerationStopReason::Cancelled
                {
                    expectation_failures.push(format!(
                        "expected cancelled, got {:?}/{}",
                        bounded.outcome,
                        bounded.stop_reason.label()
                    ));
                }
                if bounded.state_after != ServiceState::Ready {
                    expectation_failures.push(format!(
                        "cancelled request left state {:?}",
                        bounded.state_after
                    ));
                }
            }
            N3CampaignExpectation::TimedOut => {
                if bounded.outcome != GenerationOutcome::TimedOut
                    || bounded.stop_reason != GenerationStopReason::Timeout
                {
                    expectation_failures.push(format!(
                        "expected timeout, got {:?}/{}",
                        bounded.outcome,
                        bounded.stop_reason.label()
                    ));
                }
                if bounded.state_after != ServiceState::Ready {
                    expectation_failures.push(format!(
                        "timed-out request left state {:?}",
                        bounded.state_after
                    ));
                }
            }
            N3CampaignExpectation::ResourceLimit => {
                if bounded.outcome != GenerationOutcome::ResourceLimit
                    || bounded.stop_reason != GenerationStopReason::ResourceLimit
                {
                    expectation_failures.push(format!(
                        "expected resource_limit, got {:?}/{}",
                        bounded.outcome,
                        bounded.stop_reason.label()
                    ));
                }
                if bounded.state_after != ServiceState::Ready {
                    expectation_failures.push(format!(
                        "resource-limited request left state {:?}",
                        bounded.state_after
                    ));
                }
            }
            N3CampaignExpectation::SinkError => {
                if bounded.stop_reason != GenerationStopReason::SinkError {
                    expectation_failures.push(format!(
                        "expected sink_error, got {}",
                        bounded.stop_reason.label()
                    ));
                }
                if bounded.state_after != ServiceState::Ready {
                    expectation_failures.push(format!(
                        "sink-failed request left state {:?}",
                        bounded.state_after
                    ));
                }
            }
            N3CampaignExpectation::Rejected => {
                if bounded.state_after != ServiceState::Ready {
                    expectation_failures.push(format!(
                        "rejected request left state {:?}",
                        bounded.state_after
                    ));
                }
                if bounded.outcome == GenerationOutcome::Completed {
                    expectation_failures.push("expected rejection, got completed".to_string());
                }
            }
        };
        if let Some(expected) = spec.expected_stop_reason {
            if bounded.stop_reason != expected {
                expectation_failures.push(format!(
                    "expected stop reason {}, got {}",
                    expected.label(),
                    bounded.stop_reason.label()
                ));
            }
        }
        if let Some(expected) = spec.expected_generated_tokens {
            let observed = bounded
                .generation
                .as_ref()
                .map(|generation| generation.stats.generated_tokens)
                .unwrap_or(bounded.partial_token_ids.len() as u64);
            if observed != expected {
                expectation_failures.push(format!(
                    "expected generated tokens {expected}, got {observed}"
                ));
            }
        }
        if spec.require_partial_prompt_decode {
            let prompt_len = bounded.prompt_tokens.as_ref().map(Vec::len).unwrap_or(0) as u32;
            if bounded.prompt_tokens_decoded == 0 || bounded.prompt_tokens_decoded >= prompt_len {
                expectation_failures.push(format!(
                    "expected partial prompt decode, decoded {} of {prompt_len}",
                    bounded.prompt_tokens_decoded
                ));
            }
        }
        if let Some(comparison) = comparison.as_ref() {
            if !comparison.comparison_ok {
                expectation_failures.push(format!(
                    "comparison with '{}' failed: tokens_equal={} text_equal={} tail_checksums_equal={} full_checksums_equal={}",
                    comparison.reference_id,
                    comparison.token_ids_equal,
                    comparison.text_equal,
                    comparison.tail_observation_checksums_equal,
                    comparison.full_observation_checksums_equal
                ));
            }
        }
        let expectation_ok = expectation_failures.is_empty();
        let expectation_detail = if expectation_failures.is_empty() {
            None
        } else {
            Some(expectation_failures.join("; "))
        };
        let state_after = service.state();
        report.stages.push(
            service.generation_resource_observation(&format!("after_request_{}", spec.id), true),
        );
        let result = N3CampaignRequestResult {
            spec: spec.clone(),
            fresh_context_prepared,
            context_prepare_error: None,
            bounded: Some(bounded),
            streamed_text: capture.text,
            stream_pieces: capture.pieces,
            streaming_matches_report_text,
            non_streaming_text,
            non_streaming_text_error,
            non_streaming_matches_report_text,
            prompt_tokens_match_generation,
            comparison,
            elapsed_ms: u64::try_from(request_started.elapsed().as_millis()).unwrap_or(u64::MAX),
            expectation_met: expectation_ok,
            expectation_detail: expectation_detail.clone(),
            success: expectation_ok && state_after == ServiceState::Ready,
            state_after,
        };
        report.requests.push(result);
        if let Err(reason) =
            check_campaign_global_guard(&format!("after_request_{}", spec.id), admitted_anonymous)
        {
            report.stop_reason = Some(reason.clone());
            campaign_error = Some(format!("campaign resource guard: {reason}"));
            break;
        }
        if let Some(detail) = expectation_detail {
            campaign_error = Some(format!(
                "request '{}' expectation failed ({} ms): {detail}",
                spec.id,
                request_started.elapsed().as_millis()
            ));
            break;
        }
    }
    report.elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let mut all_stage_resources: Vec<GenerationResourceObservation> = report.stages.clone();
    for result in &report.requests {
        if let Some(bounded) = result.bounded.as_ref() {
            all_stage_resources.extend(bounded.resource_observations.iter().cloned());
        }
    }
    let baseline = report
        .stages
        .first()
        .map(|stage| stage.resource.clone())
        .unwrap_or_default();
    let baseline_mapping = report
        .stages
        .first()
        .and_then(|stage| stage.mapping_residency.as_ref())
        .map(|mapping| mapping.rss_bytes);
    let decode_observations: Vec<_> = report
        .requests
        .iter()
        .filter_map(|result| result.bounded.as_ref())
        .flat_map(|bounded| bounded.observations.iter().cloned())
        .collect();
    report.global_peak = GenerationPeakMetrics::from_execution(
        &baseline,
        baseline_mapping,
        &all_stage_resources,
        &decode_observations,
    );
    finish_campaign_report(service, report, campaign_error)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_plan() -> N3CampaignPlan {
        N3CampaignPlan {
            schema_version: N3_CAMPAIGN_SCHEMA_VERSION,
            experiment_id: "n3-1-unit".to_string(),
            target_model_fingerprint: crate::n3_experiment::N3_TARGET_MODEL_FINGERPRINT.to_string(),
            input_mode: N3ExperimentInputMode::ExplicitTokens,
            max_generated_tokens: 8,
            max_prompt_tokens: 8,
            prefix_reuse: false,
            requests: vec![N3CampaignRequestSpec {
                id: "req1".to_string(),
                description: String::new(),
                prompt: None,
                prompt_tokens: Some(vec![1]),
                max_generated_tokens: 4,
                max_prompt_tokens: Some(8),
                timeout_ms: 1000,
                stop_tokens: Vec::new(),
                min_host_available_bytes: 1,
                max_anonymous_bytes: 2,
                max_anonymous_growth_bytes: None,
                max_file_backed_resident_bytes: 3,
                max_file_backed_growth_bytes: None,
                fresh_context: false,
                recover_failed_context: false,
                pre_cancel: false,
                cancel_after_ms: None,
                cancel_after_stream_pieces: None,
                sink_fail_after_stream_pieces: None,
                compare_to: None,
                expectation: N3CampaignExpectation::Completed,
                expected_stop_reason: Some(GenerationStopReason::MaxTokens),
                expected_generated_tokens: Some(4),
                require_partial_prompt_decode: false,
            }],
        }
    }

    #[test]
    fn campaign_plan_validation_enforces_bounds_and_comparisons() {
        let plan = base_plan();
        assert!(plan.validate().is_ok());
        let mut bad = plan.clone();
        bad.requests[0].id = " ".to_string();
        assert!(bad.validate().is_err());
        let mut bad = plan.clone();
        bad.requests[0].max_generated_tokens = 9;
        assert!(bad.validate().is_err());
        let mut bad = plan.clone();
        bad.requests[0].timeout_ms = 0;
        assert!(bad.validate().is_err());
        let mut bad = plan.clone();
        bad.requests[0].min_host_available_bytes = 0;
        assert!(bad.validate().is_err());
        let mut bad = plan.clone();
        bad.requests[0].max_file_backed_resident_bytes = 0;
        assert!(bad.validate().is_err());
        let mut bad = plan.clone();
        bad.requests[0].pre_cancel = true;
        assert!(bad.validate().is_err());
        let mut bad = plan.clone();
        bad.requests[0].pre_cancel = true;
        bad.requests[0].expectation = N3CampaignExpectation::Cancelled;
        assert!(bad.validate().is_ok());
        let mut bad = plan.clone();
        bad.requests[0].cancel_after_ms = Some(1);
        assert!(bad.validate().is_err());
        let mut bad = plan.clone();
        bad.requests[0].compare_to = Some("missing".to_string());
        assert!(bad.validate().is_err());
        let mut bad = plan;
        let mut copy = bad.requests[0].clone();
        copy.id = "req2".to_string();
        copy.compare_to = Some("req1".to_string());
        bad.requests.push(copy);
        assert!(bad.validate().is_ok());
    }
}
