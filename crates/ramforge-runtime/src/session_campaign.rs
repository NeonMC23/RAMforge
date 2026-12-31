//! Generic outward facing campaign runner over `ExecutionSession`.
//!
//! This is a production-path harness for sustained multi-request validation:
//! it drives one loaded model/context session through a bounded request plan,
//! records expectations/comparisons/resource/emission/session snapshots and
//! unloads at the end. Target-specific request plans (for example NemoChonk)
//! live in data; this runner contains no target-name or fingerprint logic.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::bounded_generation::{
    BoundedGenerationRequest, ContextReusePolicy, GenerationContextDisposition, GenerationOutcome,
    GenerationResourceLimits, GenerationStopReason,
};
use crate::execution_session::{
    ExecutionSession, ExecutionSessionPolicy, ExecutionSessionSnapshot, ExecutionSessionState,
    SessionContextResetReport, SessionMappingReleaseReport, SessionRequestOutcome,
    SessionRequestRejectionCode,
};
use crate::inference_service::{InferenceService, ServiceState, ServiceUnloadReport};
use crate::performance::ObservationProfile;

pub const SESSION_CAMPAIGN_SCHEMA_VERSION: u32 = 1;
pub const SESSION_CAMPAIGN_MAX_REQUESTS: usize = 128;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionCampaignBoundedCpu {
    pub context_tokens: u32,
    pub batch_tokens: u32,
    pub ubatch_tokens: u32,
    pub threads: u32,
    pub kv_type_k: String,
    pub kv_type_v: String,
    #[serde(default)]
    pub prefix_reuse: bool,
}

impl SessionCampaignBoundedCpu {
    pub fn validate(&self) -> Result<(), String> {
        if self.context_tokens == 0
            || self.batch_tokens == 0
            || self.ubatch_tokens == 0
            || self.threads == 0
        {
            return Err("bounded CPU context/batch/ubatch/threads must be > 0".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionCampaignExpectation {
    Completed,
    Cancelled,
    TimedOut,
    ResourceLimit,
    SinkError,
    InvalidRequest,
    RejectedUnsupportedContextReuse,
    RejectedExhausted,
    RejectedTokenBudget,
    RejectedResourceLimit,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionCampaignRequestSpec {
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
    /// Optional explicit sampling seed for this request (default `None`
    /// preserves existing session campaign behavior).
    #[serde(default)]
    pub seed: Option<u64>,
    pub min_host_available_bytes: u64,
    pub max_anonymous_bytes: u64,
    #[serde(default)]
    pub max_anonymous_growth_bytes: Option<u64>,
    pub max_file_backed_resident_bytes: u64,
    #[serde(default)]
    pub max_file_backed_growth_bytes: Option<u64>,
    #[serde(default)]
    pub context_reuse: ContextReusePolicy,
    /// Per-decode observation profile (`full` preserves complete per-decode
    /// memory observations; `performance` omits redundant per-decode memory
    /// sampling while keeping logits correctness and resource guards).
    #[serde(default)]
    pub observation_profile: ObservationProfile,
    #[serde(default)]
    pub fresh_context_before: bool,
    #[serde(default)]
    pub release_mapping_pages_before: bool,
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
    #[serde(default)]
    pub compare_prefix_only: bool,
    pub expectation: SessionCampaignExpectation,
    #[serde(default)]
    pub expected_stop_reason: Option<GenerationStopReason>,
    #[serde(default)]
    pub expected_generated_tokens: Option<u64>,
    #[serde(default)]
    pub require_partial_prompt_decode: bool,
}

impl SessionCampaignRequestSpec {
    pub fn validate(&self) -> Result<(), String> {
        if self.id.trim().is_empty() || self.id.len() > 96 {
            return Err(
                "session campaign request id must be non-empty and <= 96 bytes".to_string(),
            );
        }
        match (&self.prompt, &self.prompt_tokens) {
            (Some(text), None) => {
                if text.is_empty() {
                    return Err(format!("request '{}' prompt is empty", self.id));
                }
            }
            (None, Some(tokens)) => {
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
            _ => {
                return Err(format!(
                    "request '{}' requires exactly one of prompt or prompt_tokens",
                    self.id
                ))
            }
        }
        if self.max_generated_tokens == 0 {
            return Err(format!(
                "request '{}' max_generated_tokens must be > 0",
                self.id
            ));
        }
        if self.max_prompt_tokens == Some(0) {
            return Err(format!(
                "request '{}' max_prompt_tokens must be > 0",
                self.id
            ));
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
                "request '{}' sets more than one cancellation/sink control",
                self.id
            ));
        }
        if self.cancel_after_ms == Some(0)
            || self.cancel_after_stream_pieces == Some(0)
            || self.sink_fail_after_stream_pieces == Some(0)
        {
            return Err(format!(
                "request '{}' cancellation/sink timing/magnitude must be > 0",
                self.id
            ));
        }
        if (self.pre_cancel
            || self.cancel_after_ms.is_some()
            || self.cancel_after_stream_pieces.is_some())
            && self.expectation != SessionCampaignExpectation::Cancelled
        {
            return Err(format!(
                "request '{}' has cancellation control but expectation is not cancelled",
                self.id
            ));
        }
        if self.sink_fail_after_stream_pieces.is_some()
            && self.expectation != SessionCampaignExpectation::SinkError
        {
            return Err(format!(
                "request '{}' has sink-failure control but expectation is not sink_error",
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
            if self.expectation != SessionCampaignExpectation::Completed {
                return Err(format!(
                    "request '{}' compare_to requires completed expectation",
                    self.id
                ));
            }
        }
        let limits = self.resource_limits();
        limits.validate()?;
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
            seed: self.seed,
            stop_tokens: self.stop_tokens.clone(),
            timeout_ms: Some(self.timeout_ms),
            resource_limits: self.resource_limits(),
            context_reuse: self.context_reuse,
            observation_profile: self.observation_profile,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionCampaignPlan {
    pub schema_version: u32,
    pub experiment_id: String,
    pub bounded_cpu: SessionCampaignBoundedCpu,
    pub policy: ExecutionSessionPolicy,
    pub requests: Vec<SessionCampaignRequestSpec>,
}

impl SessionCampaignPlan {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != SESSION_CAMPAIGN_SCHEMA_VERSION {
            return Err(format!(
                "unsupported session campaign schema {} (expected {})",
                self.schema_version, SESSION_CAMPAIGN_SCHEMA_VERSION
            ));
        }
        if self.experiment_id.trim().is_empty() || self.experiment_id.len() > 128 {
            return Err(
                "session campaign experiment_id must be non-empty and <= 128 bytes".to_string(),
            );
        }
        self.bounded_cpu.validate()?;
        self.policy.validate()?;
        if self.requests.is_empty() || self.requests.len() > SESSION_CAMPAIGN_MAX_REQUESTS {
            return Err(format!(
                "session campaign must contain 1..={SESSION_CAMPAIGN_MAX_REQUESTS} requests"
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        for (index, request) in self.requests.iter().enumerate() {
            if !seen.insert(request.id.clone()) {
                return Err(format!(
                    "duplicate session campaign request id '{}'",
                    request.id
                ));
            }
            request.validate()?;
            if let Some(compare) = request.compare_to.as_deref() {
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
pub struct SessionCampaignComparison {
    pub reference_id: String,
    pub compare_prefix_only: bool,
    pub token_ids_equal: bool,
    pub text_equal: bool,
    pub prefix_token_ids_equal: bool,
    pub prefix_text_equal: bool,
    pub full_observation_checksums_equal: bool,
    pub common_observation_checksums_equal: bool,
    pub reference_token_count: usize,
    pub current_token_count: usize,
    pub reference_observation_count: usize,
    pub current_observation_count: usize,
    pub reference_prompt_reused_tokens: Option<u64>,
    pub current_prompt_reused_tokens: Option<u64>,
    pub reference_stop_reason: Option<GenerationStopReason>,
    pub current_stop_reason: Option<GenerationStopReason>,
    pub comparison_ok: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionCampaignRequestResult {
    pub spec: SessionCampaignRequestSpec,
    pub context_reset_before: Option<SessionContextResetReport>,
    pub mapping_release_before: Option<SessionMappingReleaseReport>,
    pub outcome: SessionRequestOutcome,
    pub streamed_text: String,
    pub stream_pieces: Vec<String>,
    pub streaming_matches_report_text: Option<bool>,
    pub non_streaming_text: Option<String>,
    pub non_streaming_text_error: Option<String>,
    pub non_streaming_matches_report_text: Option<bool>,
    pub prompt_tokens_match_generation: Option<bool>,
    pub comparison: Option<SessionCampaignComparison>,
    pub expectation_met: bool,
    pub expectation_detail: Option<String>,
    pub success: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionCampaignResetEvent {
    pub before_request_id: String,
    pub report: SessionContextResetReport,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionCampaignMappingReleaseEvent {
    pub before_request_id: String,
    pub report: SessionMappingReleaseReport,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionCampaignReport {
    pub schema_version: u32,
    pub plan: SessionCampaignPlan,
    pub open_snapshot: Option<ExecutionSessionSnapshot>,
    pub session_snapshot: Option<ExecutionSessionSnapshot>,
    pub context_resets: Vec<SessionCampaignResetEvent>,
    pub mapping_releases: Vec<SessionCampaignMappingReleaseEvent>,
    pub requests: Vec<SessionCampaignRequestResult>,
    pub unload_report: Option<ServiceUnloadReport>,
    pub total_requests: u64,
    pub completed_requests: u64,
    pub total_generated_tokens: u64,
    pub elapsed_ms: u64,
    pub success: bool,
    pub error: Option<String>,
    pub stop_reason: Option<String>,
}

struct StreamCapture {
    text: String,
    pieces: Vec<String>,
}

fn run_request_with_controls(
    session: &mut ExecutionSession,
    request: BoundedGenerationRequest,
    spec: &SessionCampaignRequestSpec,
) -> (SessionRequestOutcome, StreamCapture) {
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
                    "simulated session campaign sink failure after piece {emitted}"
                ));
            }
        }
        Ok(())
    };
    let outcome = if let Some(delay_ms) = spec.cancel_after_ms {
        std::thread::scope(|scope| {
            let cancel_ref = &cancel;
            scope.spawn(move || {
                std::thread::sleep(Duration::from_millis(delay_ms));
                cancel_ref.store(true, Ordering::Relaxed);
            });
            session.execute_bounded(request, &cancel, &mut sink)
        })
    } else {
        session.execute_bounded(request, &cancel, &mut sink)
    };
    (outcome, capture)
}

fn record_tokens_text(outcome: &SessionRequestOutcome) -> (Vec<u32>, String) {
    (
        outcome.record.token_ids.clone(),
        outcome.record.text.clone(),
    )
}

fn record_observation_checksums(outcome: &SessionRequestOutcome) -> Vec<String> {
    outcome
        .bounded
        .as_ref()
        .map(|bounded| {
            bounded
                .observations
                .iter()
                .map(|observation| observation.logits_checksum_fnv1a64.clone())
                .collect()
        })
        .unwrap_or_default()
}

fn build_comparison(
    spec: &SessionCampaignRequestSpec,
    reference_id: &str,
    reference: &SessionCampaignRequestResult,
    outcome: &SessionRequestOutcome,
) -> SessionCampaignComparison {
    let (reference_tokens, reference_text) = record_tokens_text(&reference.outcome);
    let (current_tokens, current_text) = record_tokens_text(outcome);
    let reference_checksums = record_observation_checksums(&reference.outcome);
    let current_checksums = record_observation_checksums(outcome);
    let common_tokens = reference_tokens.len().min(current_tokens.len());
    let prefix_token_ids_equal =
        common_tokens > 0 && reference_tokens[..common_tokens] == current_tokens[..common_tokens];
    let prefix_text_equal = common_tokens > 0
        && if reference_text.len() <= current_text.len() {
            current_text.starts_with(&reference_text)
        } else {
            reference_text.starts_with(&current_text)
        };
    let common_observations = reference_checksums.len().min(current_checksums.len());
    let common_observation_checksums_equal = common_observations > 0
        && reference_checksums[..common_observations] == current_checksums[..common_observations];
    let full_observation_checksums_equal = reference_checksums == current_checksums;
    let token_ids_equal = reference_tokens == current_tokens;
    let text_equal = reference_text == current_text;
    let comparison_ok = if spec.compare_prefix_only {
        prefix_token_ids_equal && prefix_text_equal && common_observation_checksums_equal
    } else {
        token_ids_equal && text_equal && full_observation_checksums_equal
    };
    SessionCampaignComparison {
        reference_id: reference_id.to_string(),
        compare_prefix_only: spec.compare_prefix_only,
        token_ids_equal,
        text_equal,
        prefix_token_ids_equal,
        prefix_text_equal,
        full_observation_checksums_equal,
        common_observation_checksums_equal,
        reference_token_count: reference_tokens.len(),
        current_token_count: current_tokens.len(),
        reference_observation_count: reference_checksums.len(),
        current_observation_count: current_checksums.len(),
        reference_prompt_reused_tokens: Some(reference.outcome.record.prefix_reused_tokens),
        current_prompt_reused_tokens: Some(outcome.record.prefix_reused_tokens),
        reference_stop_reason: reference.outcome.record.stop_reason,
        current_stop_reason: outcome.record.stop_reason,
        comparison_ok,
    }
}

fn evaluate_expectation(
    spec: &SessionCampaignRequestSpec,
    outcome: &SessionRequestOutcome,
    streaming_matches_report_text: Option<bool>,
    non_streaming_matches_report_text: Option<bool>,
    prompt_tokens_match_generation: Option<bool>,
    comparison: Option<&SessionCampaignComparison>,
) -> (bool, Option<String>) {
    let mut failures = Vec::new();
    let bounded = outcome.bounded.as_ref();
    match spec.expectation {
        SessionCampaignExpectation::Completed => {
            if !outcome.accepted {
                failures.push("request rejected by session".to_string());
            }
            match bounded {
                Some(report) => {
                    if report.outcome != GenerationOutcome::Completed {
                        failures.push(format!("expected completed, got {:?}", report.outcome));
                    }
                    if report.generation.is_none() {
                        failures.push("missing completed GenerationReport".to_string());
                    }
                    if report.context_disposition != GenerationContextDisposition::Reusable {
                        failures.push(format!(
                            "unexpected context disposition {:?}",
                            report.context_disposition
                        ));
                    }
                    if !report.observation_errors.is_empty() {
                        failures.push(format!(
                            "observation errors: {:?}",
                            report.observation_errors
                        ));
                    }
                }
                None => failures.push("missing bounded report".to_string()),
            }
            if !matches!(
                outcome.state_after,
                ExecutionSessionState::Ready | ExecutionSessionState::Exhausted
            ) {
                failures.push(format!(
                    "session state after completion is {:?}",
                    outcome.state_after
                ));
            }
            if streaming_matches_report_text != Some(true) {
                failures.push(format!(
                    "stream/report mismatch: {streaming_matches_report_text:?}"
                ));
            }
            if non_streaming_matches_report_text != Some(true) {
                failures.push(format!(
                    "non-streaming/report mismatch: {non_streaming_matches_report_text:?}"
                ));
            }
            if prompt_tokens_match_generation != Some(true) {
                failures.push(format!(
                    "prompt accounting mismatch: {prompt_tokens_match_generation:?}"
                ));
            }
        }
        SessionCampaignExpectation::Cancelled => {
            if !outcome.accepted
                || bounded.is_none_or(|report| {
                    report.outcome != GenerationOutcome::Cancelled
                        || report.stop_reason != GenerationStopReason::Cancelled
                })
            {
                failures.push(format!(
                    "expected cancelled, got accepted={} outcome={:?}",
                    outcome.accepted,
                    bounded.map(|report| report.outcome)
                ));
            }
            if outcome.state_after != ExecutionSessionState::Ready {
                failures.push(format!(
                    "session state after cancellation is {:?}",
                    outcome.state_after
                ));
            }
            if spec.require_partial_prompt_decode {
                let prompt_len = outcome
                    .record
                    .prompt_tokens
                    .as_ref()
                    .map(Vec::len)
                    .unwrap_or(0) as u32;
                if outcome.record.prompt_tokens_decoded == 0
                    || outcome.record.prompt_tokens_decoded >= prompt_len
                {
                    failures.push(format!(
                        "expected partial prompt decode, decoded {} of {prompt_len}",
                        outcome.record.prompt_tokens_decoded
                    ));
                }
            }
        }
        SessionCampaignExpectation::TimedOut => {
            if !outcome.accepted
                || bounded.is_none_or(|report| {
                    report.outcome != GenerationOutcome::TimedOut
                        || report.stop_reason != GenerationStopReason::Timeout
                })
            {
                failures.push(format!(
                    "expected timed_out, got accepted={} outcome={:?}",
                    outcome.accepted,
                    bounded.map(|report| report.outcome)
                ));
            }
            if outcome.state_after != ExecutionSessionState::Ready {
                failures.push(format!(
                    "session state after timeout is {:?}",
                    outcome.state_after
                ));
            }
            if spec.require_partial_prompt_decode {
                let prompt_len = outcome
                    .record
                    .prompt_tokens
                    .as_ref()
                    .map(Vec::len)
                    .unwrap_or(0) as u32;
                if outcome.record.prompt_tokens_decoded == 0
                    || outcome.record.prompt_tokens_decoded >= prompt_len
                {
                    failures.push(format!(
                        "expected partial prompt decode, decoded {} of {prompt_len}",
                        outcome.record.prompt_tokens_decoded
                    ));
                }
            }
        }
        SessionCampaignExpectation::ResourceLimit => {
            if !outcome.accepted
                || bounded.is_none_or(|report| {
                    report.outcome != GenerationOutcome::ResourceLimit
                        || report.stop_reason != GenerationStopReason::ResourceLimit
                })
            {
                failures.push(format!(
                    "expected request resource_limit, got accepted={} outcome={:?}",
                    outcome.accepted,
                    bounded.map(|report| report.outcome)
                ));
            }
            if outcome.state_after != ExecutionSessionState::Ready {
                failures.push(format!(
                    "session state after request resource limit is {:?}",
                    outcome.state_after
                ));
            }
        }
        SessionCampaignExpectation::SinkError => {
            if !outcome.accepted
                || bounded
                    .is_none_or(|report| report.stop_reason != GenerationStopReason::SinkError)
            {
                failures.push(format!(
                    "expected sink_error, got accepted={} stop={:?}",
                    outcome.accepted,
                    bounded.map(|report| report.stop_reason)
                ));
            }
            if outcome.state_after != ExecutionSessionState::Ready {
                failures.push(format!(
                    "session state after sink failure is {:?}",
                    outcome.state_after
                ));
            }
        }
        SessionCampaignExpectation::InvalidRequest => {
            if !outcome.accepted
                || bounded
                    .is_none_or(|report| report.stop_reason != GenerationStopReason::InvalidRequest)
            {
                failures.push(format!(
                    "expected invalid_request, got accepted={} stop={:?}",
                    outcome.accepted,
                    bounded.map(|report| report.stop_reason)
                ));
            }
            if outcome.state_after != ExecutionSessionState::Ready {
                failures.push(format!(
                    "session state after invalid request is {:?}",
                    outcome.state_after
                ));
            }
        }
        SessionCampaignExpectation::RejectedUnsupportedContextReuse => {
            if outcome.accepted
                || outcome.rejection.as_ref().map(|rejection| rejection.code)
                    != Some(SessionRequestRejectionCode::UnsupportedContextReuse)
            {
                failures.push(format!(
                    "expected unsupported_context_reuse rejection, got accepted={} rejection={:?}",
                    outcome.accepted, outcome.rejection
                ));
            }
        }
        SessionCampaignExpectation::RejectedExhausted => {
            if outcome.accepted
                || outcome.rejection.as_ref().map(|rejection| rejection.code)
                    != Some(SessionRequestRejectionCode::Exhausted)
            {
                failures.push(format!(
                    "expected exhausted rejection, got accepted={} rejection={:?}",
                    outcome.accepted, outcome.rejection
                ));
            }
            if !matches!(
                outcome.state_after,
                ExecutionSessionState::Exhausted
                    | ExecutionSessionState::NeedsContextReset
                    | ExecutionSessionState::Failed
                    | ExecutionSessionState::Terminated
            ) {
                failures.push(format!(
                    "expected terminal/exhausted session state, got {:?}",
                    outcome.state_after
                ));
            }
        }
        SessionCampaignExpectation::RejectedTokenBudget => {
            if outcome.accepted
                || outcome.rejection.as_ref().map(|rejection| rejection.code)
                    != Some(SessionRequestRejectionCode::TokenBudget)
            {
                failures.push(format!(
                    "expected token_budget rejection, got accepted={} rejection={:?}",
                    outcome.accepted, outcome.rejection
                ));
            }
        }
        SessionCampaignExpectation::RejectedResourceLimit => {
            if outcome.accepted
                || outcome.rejection.as_ref().map(|rejection| rejection.code)
                    != Some(SessionRequestRejectionCode::ResourceLimit)
            {
                failures.push(format!(
                    "expected resource_limit rejection, got accepted={} rejection={:?}",
                    outcome.accepted, outcome.rejection
                ));
            }
            if outcome.state_after != ExecutionSessionState::Exhausted {
                failures.push(format!(
                    "expected exhausted session after resource rejection, got {:?}",
                    outcome.state_after
                ));
            }
        }
    }
    if let Some(expected) = spec.expected_stop_reason {
        let observed = bounded.map(|report| report.stop_reason);
        if observed != Some(expected) {
            failures.push(format!(
                "expected stop reason {}, got {:?}",
                expected.label(),
                observed.map(GenerationStopReason::label)
            ));
        }
    }
    if let Some(expected) = spec.expected_generated_tokens {
        let observed = if let Some(report) = bounded {
            report
                .generation
                .as_ref()
                .map(|generation| generation.stats.generated_tokens)
                .unwrap_or(report.partial_token_ids.len() as u64)
        } else {
            0
        };
        if observed != expected {
            failures.push(format!(
                "expected generated tokens {expected}, got {observed}"
            ));
        }
    }
    if let Some(comparison) = comparison {
        if !comparison.comparison_ok {
            failures.push(format!(
                "comparison with '{}' failed: prefix_only={} tokens_equal={} text_equal={} prefix_tokens={} prefix_text={} full_checksums={} common_checksums={}",
                comparison.reference_id,
                comparison.compare_prefix_only,
                comparison.token_ids_equal,
                comparison.text_equal,
                comparison.prefix_token_ids_equal,
                comparison.prefix_text_equal,
                comparison.full_observation_checksums_equal,
                comparison.common_observation_checksums_equal
            ));
        }
    }
    if failures.is_empty() {
        (true, None)
    } else {
        (false, Some(failures.join("; ")))
    }
}

/// Execute a bounded session campaign against a service constructed from the
/// plan's bounded CPU configuration. The service is always unloaded before
/// returning, including on expectation failure.
pub fn run_bounded_session_campaign(
    service: InferenceService,
    plan: SessionCampaignPlan,
) -> SessionCampaignReport {
    let started = Instant::now();
    let mut report = SessionCampaignReport {
        schema_version: SESSION_CAMPAIGN_SCHEMA_VERSION,
        plan: plan.clone(),
        open_snapshot: None,
        session_snapshot: None,
        context_resets: Vec::new(),
        mapping_releases: Vec::new(),
        requests: Vec::new(),
        unload_report: None,
        total_requests: 0,
        completed_requests: 0,
        total_generated_tokens: 0,
        elapsed_ms: 0,
        success: false,
        error: None,
        stop_reason: None,
    };
    if let Err(error) = plan.validate() {
        let mut service = service;
        report.unload_report = Some(service.unload_with_report());
        report.error = Some(format!("invalid session campaign plan: {error}"));
        report.elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        return report;
    }
    let mut session = ExecutionSession::open(service, plan.policy.clone());
    let open_snapshot = session.snapshot();
    report.open_snapshot = Some(open_snapshot.clone());
    let mut campaign_error: Option<String> = None;
    if open_snapshot.state != ExecutionSessionState::Ready {
        campaign_error = Some(format!(
            "session open failed in state {:?}: {}",
            open_snapshot.state,
            open_snapshot
                .last_error
                .clone()
                .unwrap_or_else(|| "unknown error".to_string())
        ));
    } else {
        for spec in &plan.requests {
            let mut context_reset_before = None;
            if spec.fresh_context_before {
                let reset = session.reset_context();
                let success = reset.success;
                report.context_resets.push(SessionCampaignResetEvent {
                    before_request_id: spec.id.clone(),
                    report: reset.clone(),
                });
                context_reset_before = Some(reset);
                if !success {
                    campaign_error =
                        Some(format!("request '{}' fresh context reset failed", spec.id));
                    break;
                }
                if session.state() != ExecutionSessionState::Ready {
                    campaign_error = Some(format!(
                        "request '{}' fresh context reset left session {:?}",
                        spec.id,
                        session.state()
                    ));
                    break;
                }
            }
            let mut mapping_release_before = None;
            if spec.release_mapping_pages_before {
                if session.state() != ExecutionSessionState::Ready {
                    campaign_error = Some(format!(
                        "request '{}' mapping release requires ready session, got {:?}",
                        spec.id,
                        session.state()
                    ));
                    break;
                }
                let release = session.release_resident_mapping_pages();
                let success = release.success;
                report
                    .mapping_releases
                    .push(SessionCampaignMappingReleaseEvent {
                        before_request_id: spec.id.clone(),
                        report: release.clone(),
                    });
                mapping_release_before = Some(release);
                if !success {
                    campaign_error =
                        Some(format!("request '{}' mapping page release failed", spec.id));
                    break;
                }
            }
            let request = spec.bounded_request();
            let (outcome, capture) = run_request_with_controls(&mut session, request, spec);
            let (tokens, text) = record_tokens_text(&outcome);
            let streaming_matches_report_text = outcome
                .bounded
                .as_ref()
                .and_then(|bounded| bounded.generation.as_ref())
                .map(|generation| capture.text == generation.text)
                .or_else(|| {
                    outcome
                        .bounded
                        .as_ref()
                        .and_then(|bounded| bounded.partial_text.as_ref())
                        .map(|partial| capture.text == *partial)
                });
            let (non_streaming_text, non_streaming_text_error) = if tokens.is_empty() {
                (None, None)
            } else {
                match session.decode_token_ids_with_provider_tokenizer(&tokens) {
                    Ok(decoded) => (Some(decoded), None),
                    Err(error) => (None, Some(error.to_string())),
                }
            };
            let non_streaming_matches_report_text =
                non_streaming_text.as_ref().map(|decoded| *decoded == text);
            let prompt_tokens_match_generation = outcome.bounded.as_ref().and_then(|bounded| {
                bounded
                    .prompt_tokens
                    .as_ref()
                    .zip(bounded.generation.as_ref())
                    .map(|(prompt_tokens, generation)| {
                        generation.stats.prompt_tokens == prompt_tokens.len() as u64
                    })
            });
            let comparison = spec.compare_to.as_deref().and_then(|reference_id| {
                let reference = report
                    .requests
                    .iter()
                    .find(|result| result.spec.id == reference_id)?;
                Some(build_comparison(spec, reference_id, reference, &outcome))
            });
            let (expectation_met, expectation_detail) = evaluate_expectation(
                spec,
                &outcome,
                streaming_matches_report_text,
                non_streaming_matches_report_text,
                prompt_tokens_match_generation,
                comparison.as_ref(),
            );
            let success = expectation_met;
            let failure_detail = expectation_detail.clone();
            report.requests.push(SessionCampaignRequestResult {
                spec: spec.clone(),
                context_reset_before,
                mapping_release_before,
                outcome,
                streamed_text: capture.text,
                stream_pieces: capture.pieces,
                streaming_matches_report_text,
                non_streaming_text,
                non_streaming_text_error,
                non_streaming_matches_report_text,
                prompt_tokens_match_generation,
                comparison,
                expectation_met,
                expectation_detail,
                success,
            });
            if let Some(detail) = failure_detail {
                campaign_error = Some(format!(
                    "request '{}' expectation failed: {detail}",
                    spec.id
                ));
                break;
            }
        }
    }
    let unload_report = session.unload();
    let snapshot = session.snapshot();
    report.session_snapshot = Some(snapshot.clone());
    report.unload_report = Some(unload_report.clone());
    report.total_requests = report.requests.len() as u64;
    report.completed_requests = report
        .requests
        .iter()
        .filter(|result| {
            result
                .outcome
                .bounded
                .as_ref()
                .is_some_and(|bounded| bounded.outcome == GenerationOutcome::Completed)
        })
        .count() as u64;
    report.total_generated_tokens = report
        .requests
        .iter()
        .map(|result| result.outcome.record.sampled_tokens)
        .sum();
    report.elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let unload_ok = unload_report.state_after == ServiceState::Terminated
        && unload_report.errors.is_empty()
        && unload_report
            .mapping_after
            .as_ref()
            .is_none_or(|mapping| mapping.mapping_count == 0 && mapping.mapped_bytes == 0);
    if !unload_ok && campaign_error.is_none() {
        campaign_error = Some(format!(
            "session unload verification failed: state={:?} mapping_after={:?} errors={:?}",
            unload_report.state_after, unload_report.mapping_after, unload_report.errors
        ));
    }
    report.error = campaign_error;
    report.stop_reason = snapshot
        .exhaustion
        .as_ref()
        .map(|exhaustion| format!("{:?}", exhaustion.reason));
    report.success = report.error.is_none()
        && report.requests.len() == plan.requests.len()
        && report.requests.iter().all(|result| result.success)
        && unload_ok;
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_plan() -> SessionCampaignPlan {
        SessionCampaignPlan {
            schema_version: SESSION_CAMPAIGN_SCHEMA_VERSION,
            experiment_id: "session-unit".to_string(),
            bounded_cpu: SessionCampaignBoundedCpu {
                context_tokens: 64,
                batch_tokens: 1,
                ubatch_tokens: 1,
                threads: 2,
                kv_type_k: "f16".to_string(),
                kv_type_v: "f16".to_string(),
                prefix_reuse: false,
            },
            policy: ExecutionSessionPolicy {
                max_requests: 4,
                max_total_generated_tokens: Some(8),
                max_session_duration_ms: Some(1000),
                resource_limits: GenerationResourceLimits {
                    min_host_available_bytes: Some(1),
                    max_anonymous_bytes: Some(2),
                    max_anonymous_growth_bytes: Some(3),
                    max_file_backed_resident_bytes: Some(4),
                    max_file_backed_growth_bytes: None,
                },
                context_reuse:
                    crate::execution_session::SessionContextReusePolicy::FullKvResetPerRequest,
                checkpoint_cache: None,
            },
            requests: vec![SessionCampaignRequestSpec {
                id: "r1".to_string(),
                description: String::new(),
                prompt: None,
                prompt_tokens: Some(vec![1]),
                max_generated_tokens: 2,
                max_prompt_tokens: Some(8),
                timeout_ms: 1000,
                stop_tokens: Vec::new(),
                seed: None,
                min_host_available_bytes: 1,
                max_anonymous_bytes: 2,
                max_anonymous_growth_bytes: None,
                max_file_backed_resident_bytes: 3,
                max_file_backed_growth_bytes: None,
                context_reuse: ContextReusePolicy::FullKvReset,
                observation_profile: ObservationProfile::Full,
                fresh_context_before: false,
                release_mapping_pages_before: false,
                pre_cancel: false,
                cancel_after_ms: None,
                cancel_after_stream_pieces: None,
                sink_fail_after_stream_pieces: None,
                compare_to: None,
                compare_prefix_only: false,
                expectation: SessionCampaignExpectation::Completed,
                expected_stop_reason: Some(GenerationStopReason::MaxTokens),
                expected_generated_tokens: Some(2),
                require_partial_prompt_decode: false,
            }],
        }
    }

    #[test]
    fn session_campaign_plan_round_trips_observation_profile() {
        let mut value = serde_json::to_value(base_plan()).expect("serialize plan");
        value["requests"][0]["observation_profile"] = serde_json::json!("performance");
        let plan: SessionCampaignPlan = serde_json::from_value(value).expect("parse plan");
        assert_eq!(
            plan.requests[0].observation_profile,
            ObservationProfile::Performance
        );
        assert_eq!(
            plan.requests[0].bounded_request().observation_profile,
            ObservationProfile::Performance
        );
        assert!(plan.validate().is_ok());
        let defaulted: SessionCampaignPlan =
            serde_json::from_str(&serde_json::to_string(&base_plan()).expect("serialize"))
                .expect("parse without explicit profile");
        assert_eq!(
            defaulted.requests[0].observation_profile,
            ObservationProfile::Full
        );
    }

    #[test]
    fn session_campaign_plan_validation_rejects_invalid_shapes() {
        let plan = base_plan();
        assert!(plan.validate().is_ok());
        let mut bad = plan.clone();
        bad.bounded_cpu.context_tokens = 0;
        assert!(bad.validate().is_err());
        let mut bad = plan.clone();
        bad.requests[0].timeout_ms = 0;
        assert!(bad.validate().is_err());
        let mut bad = plan.clone();
        bad.requests[0].pre_cancel = true;
        assert!(bad.validate().is_err());
        let mut bad = plan.clone();
        bad.requests[0].pre_cancel = true;
        bad.requests[0].expectation = SessionCampaignExpectation::Cancelled;
        assert!(bad.validate().is_ok());
        let mut bad = plan;
        let mut copy = bad.requests[0].clone();
        copy.id = "r2".to_string();
        copy.compare_to = Some("missing".to_string());
        bad.requests.push(copy);
        assert!(bad.validate().is_err());
    }
}
