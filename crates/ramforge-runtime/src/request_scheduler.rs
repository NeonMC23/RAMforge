//! Bounded scheduling and lifecycle state for queued single-context requests.
//!
//! The scheduler owns only logical queue state, admission, deadlines, request
//! identity and deterministic selection. Execution remains on the existing
//! `InferenceService::generate_bounded` / `ExecutionSession::execute_bounded`
//! paths so budgets, guards and provider ownership are not duplicated.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::bounded_generation::{BoundedGenerationReport, BoundedGenerationRequest};
use crate::execution_session::{SessionRequestRecord, SessionRequestRejection};

pub const REQUEST_SCHEDULER_SCHEMA_VERSION: u32 = 1;
pub const DEFAULT_SCHEDULER_MAX_QUEUE: usize = 16;
pub const DEFAULT_SCHEDULER_MAX_HISTORY: usize = 64;
pub const MAX_SCHEDULER_MAX_QUEUE: usize = 4096;
pub const MAX_SCHEDULER_MAX_HISTORY: usize = 4096;
pub const MAX_SCHEDULER_FAIRNESS_KEY_BYTES: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestSchedulerPolicy {
    Fifo,
    #[default]
    FairShare,
}

impl RequestSchedulerPolicy {
    pub fn label(self) -> &'static str {
        match self {
            Self::Fifo => "fifo",
            Self::FairShare => "fair_share",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestSchedulerConfig {
    pub policy: RequestSchedulerPolicy,
    pub max_queue: usize,
    pub max_history: usize,
}

impl Default for RequestSchedulerConfig {
    fn default() -> Self {
        Self {
            policy: RequestSchedulerPolicy::FairShare,
            max_queue: DEFAULT_SCHEDULER_MAX_QUEUE,
            max_history: DEFAULT_SCHEDULER_MAX_HISTORY,
        }
    }
}

impl RequestSchedulerConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_queue == 0 || self.max_queue > MAX_SCHEDULER_MAX_QUEUE {
            return Err(format!(
                "scheduler max_queue must be in 1..={MAX_SCHEDULER_MAX_QUEUE}"
            ));
        }
        if self.max_history == 0 || self.max_history > MAX_SCHEDULER_MAX_HISTORY {
            return Err(format!(
                "scheduler max_history must be in 1..={MAX_SCHEDULER_MAX_HISTORY}"
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScheduledRequestState {
    Queued,
    Running,
    Cancelling,
    Completed,
    Cancelled,
    Expired,
    TimedOut,
    Rejected,
    Failed,
}

impl ScheduledRequestState {
    pub fn terminal(self) -> bool {
        matches!(
            self,
            Self::Completed
                | Self::Cancelled
                | Self::Expired
                | Self::TimedOut
                | Self::Rejected
                | Self::Failed
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScheduledRequestRecord {
    pub schema_version: u32,
    pub request_id: u64,
    pub session_id: Option<u64>,
    pub fairness_key: Option<String>,
    pub fairness_group: String,
    pub state: ScheduledRequestState,
    pub input_mode: String,
    pub max_generated_tokens: u32,
    pub max_prompt_tokens: Option<u32>,
    pub timeout_ms: Option<u64>,
    pub max_queue_wait_ms: Option<u64>,
    pub queue_deadline_at_ms: Option<u64>,
    pub submitted_at_ms: u64,
    pub started_at_ms: Option<u64>,
    pub finished_at_ms: Option<u64>,
    pub queue_wait_ms: Option<u64>,
    pub execution_elapsed_ms: Option<u64>,
    pub cancel_requested: bool,
    pub cancel_requested_at_ms: Option<u64>,
    pub terminal_reason: Option<String>,
    pub stop_reason: Option<String>,
    pub error: Option<String>,
    pub rejection: Option<SessionRequestRejection>,
    pub session_record: Option<SessionRequestRecord>,
    pub bounded: Option<BoundedGenerationReport>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScheduledRequestSummary {
    pub request_id: u64,
    pub session_id: Option<u64>,
    pub fairness_key: Option<String>,
    pub fairness_group: String,
    pub state: ScheduledRequestState,
    pub submitted_at_ms: u64,
    pub started_at_ms: Option<u64>,
    pub finished_at_ms: Option<u64>,
    pub queue_wait_ms: Option<u64>,
    pub execution_elapsed_ms: Option<u64>,
    pub max_queue_wait_ms: Option<u64>,
    pub queue_deadline_at_ms: Option<u64>,
    pub timeout_ms: Option<u64>,
    pub cancel_requested: bool,
}

impl From<&ScheduledRequestRecord> for ScheduledRequestSummary {
    fn from(record: &ScheduledRequestRecord) -> Self {
        Self {
            request_id: record.request_id,
            session_id: record.session_id,
            fairness_key: record.fairness_key.clone(),
            fairness_group: record.fairness_group.clone(),
            state: record.state,
            submitted_at_ms: record.submitted_at_ms,
            started_at_ms: record.started_at_ms,
            finished_at_ms: record.finished_at_ms,
            queue_wait_ms: record.queue_wait_ms,
            execution_elapsed_ms: record.execution_elapsed_ms,
            max_queue_wait_ms: record.max_queue_wait_ms,
            queue_deadline_at_ms: record.queue_deadline_at_ms,
            timeout_ms: record.timeout_ms,
            cancel_requested: record.cancel_requested,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RequestSchedulerCounters {
    pub accepted: u64,
    pub admission_rejected: u64,
    pub completed: u64,
    pub cancelled: u64,
    pub expired: u64,
    pub timed_out: u64,
    pub rejected: u64,
    pub failed: u64,
    pub history_evicted: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerFairnessGroupSummary {
    pub fairness_group: String,
    pub served_work_units: u64,
    pub queued_requests: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestSchedulerStatus {
    pub schema_version: u32,
    pub config: RequestSchedulerConfig,
    pub queued_count: usize,
    pub active_request_id: Option<u64>,
    pub retained_terminal_records: usize,
    pub active: Option<ScheduledRequestSummary>,
    pub queued: Vec<ScheduledRequestSummary>,
    pub fairness_groups: Vec<SchedulerFairnessGroupSummary>,
    pub counters: RequestSchedulerCounters,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchedulerSubmitError {
    InvalidRequest(String),
    InvalidFairnessKey(String),
    QueueFull {
        max_queue: usize,
        queue_depth: usize,
    },
    RequestIdExhausted,
}

impl std::fmt::Display for SchedulerSubmitError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidRequest(message) => formatter.write_str(message),
            Self::InvalidFairnessKey(message) => formatter.write_str(message),
            Self::QueueFull {
                max_queue,
                queue_depth,
            } => write!(
                formatter,
                "scheduler queue is full: {queue_depth}/{max_queue} waiting request(s)"
            ),
            Self::RequestIdExhausted => formatter.write_str("scheduler request id space exhausted"),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum SchedulerCancelOutcome {
    QueuedCancelled(ScheduledRequestRecord),
    ActiveCancelRequested(ScheduledRequestRecord),
}

#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum SchedulerCancelError {
    RequestNotFound(u64),
    RequestAlreadyTerminal(ScheduledRequestRecord),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchedulerConfigureError {
    Busy {
        queued_count: usize,
        active_request_id: Option<u64>,
    },
    Invalid(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScheduledExecutionResult {
    pub state: ScheduledRequestState,
    pub terminal_reason: Option<String>,
    pub stop_reason: Option<String>,
    pub error: Option<String>,
    pub rejection: Option<SessionRequestRejection>,
    pub session_record: Option<SessionRequestRecord>,
    pub bounded: Option<BoundedGenerationReport>,
    pub work_units: u64,
}

pub fn bounded_execution_work_units(report: &BoundedGenerationReport) -> u64 {
    let prompt_tokens = report
        .prompt_tokens
        .as_ref()
        .map_or(0, |tokens| tokens.len() as u64);
    let generated_tokens = report
        .generation
        .as_ref()
        .map(|generation| generation.stats.generated_tokens)
        .unwrap_or_else(|| report.partial_token_ids.len() as u64);
    1u64.saturating_add(prompt_tokens)
        .saturating_add(generated_tokens)
}

pub struct RequestScheduler {
    config: RequestSchedulerConfig,
    next_request_id: u64,
    records: BTreeMap<u64, ScheduledRequestRecord>,
    pending_requests: BTreeMap<u64, BoundedGenerationRequest>,
    active_request_id: Option<u64>,
    fairness_served_work: BTreeMap<String, u64>,
    counters: RequestSchedulerCounters,
}

impl RequestScheduler {
    pub fn new(config: RequestSchedulerConfig) -> Result<Self, String> {
        config.validate()?;
        Ok(Self {
            config,
            next_request_id: 1,
            records: BTreeMap::new(),
            pending_requests: BTreeMap::new(),
            active_request_id: None,
            fairness_served_work: BTreeMap::new(),
            counters: RequestSchedulerCounters::default(),
        })
    }

    pub fn config(&self) -> &RequestSchedulerConfig {
        &self.config
    }

    pub fn queued_count(&self) -> usize {
        self.records
            .values()
            .filter(|record| record.state == ScheduledRequestState::Queued)
            .count()
    }

    pub fn active_request_id(&self) -> Option<u64> {
        self.active_request_id
    }

    pub fn is_idle(&self) -> bool {
        self.active_request_id.is_none() && self.queued_count() == 0
    }

    pub fn has_pending_work(&self) -> bool {
        self.active_request_id.is_some() || self.queued_count() > 0
    }

    fn fairness_group(session_id: Option<u64>, fairness_key: Option<&str>) -> String {
        let key = fairness_key.unwrap_or("default");
        match session_id {
            Some(session_id) => format!("session:{session_id}:{key}"),
            None => format!("direct:{key}"),
        }
    }

    pub fn submit_at(
        &mut self,
        now_ms: u64,
        session_id: Option<u64>,
        fairness_key: Option<String>,
        request: BoundedGenerationRequest,
        max_queue_wait_ms: Option<u64>,
    ) -> Result<ScheduledRequestRecord, SchedulerSubmitError> {
        request
            .validate()
            .map_err(SchedulerSubmitError::InvalidRequest)?;
        if max_queue_wait_ms == Some(0) {
            return Err(SchedulerSubmitError::InvalidRequest(
                "max_queue_wait_ms must be greater than zero when set".to_string(),
            ));
        }
        if let Some(key) = fairness_key.as_deref() {
            if key.is_empty()
                || key.len() > MAX_SCHEDULER_FAIRNESS_KEY_BYTES
                || key.chars().any(char::is_control)
            {
                return Err(SchedulerSubmitError::InvalidFairnessKey(format!(
                    "fairness_key must be 1..={MAX_SCHEDULER_FAIRNESS_KEY_BYTES} bytes without control characters"
                )));
            }
        }
        let queue_depth = self.queued_count();
        if queue_depth >= self.config.max_queue {
            self.counters.admission_rejected = self.counters.admission_rejected.saturating_add(1);
            return Err(SchedulerSubmitError::QueueFull {
                max_queue: self.config.max_queue,
                queue_depth,
            });
        }
        let next_request_id = self
            .next_request_id
            .checked_add(1)
            .ok_or(SchedulerSubmitError::RequestIdExhausted)?;
        let request_id = self.next_request_id;
        self.next_request_id = next_request_id;
        let fairness_group = Self::fairness_group(session_id, fairness_key.as_deref());
        let queue_deadline_at_ms = max_queue_wait_ms.map(|wait_ms| now_ms.saturating_add(wait_ms));
        let record = ScheduledRequestRecord {
            schema_version: REQUEST_SCHEDULER_SCHEMA_VERSION,
            request_id,
            session_id,
            fairness_key,
            fairness_group,
            state: ScheduledRequestState::Queued,
            input_mode: if request.is_text_prompt() {
                "text_prompt_streaming".to_string()
            } else {
                "explicit_tokens".to_string()
            },
            max_generated_tokens: request.max_generated_tokens,
            max_prompt_tokens: request.max_prompt_tokens,
            timeout_ms: request.timeout_ms,
            max_queue_wait_ms,
            queue_deadline_at_ms,
            submitted_at_ms: now_ms,
            started_at_ms: None,
            finished_at_ms: None,
            queue_wait_ms: None,
            execution_elapsed_ms: None,
            cancel_requested: false,
            cancel_requested_at_ms: None,
            terminal_reason: None,
            stop_reason: None,
            error: None,
            rejection: None,
            session_record: None,
            bounded: None,
        };
        self.pending_requests.insert(request_id, request);
        self.records.insert(request_id, record.clone());
        self.counters.accepted = self.counters.accepted.saturating_add(1);
        self.prune_history();
        Ok(record)
    }

    pub fn record(&self, request_id: u64) -> Option<&ScheduledRequestRecord> {
        self.records.get(&request_id)
    }

    pub fn expire_queued(&mut self, now_ms: u64) -> Vec<ScheduledRequestRecord> {
        let expired_ids = self
            .records
            .values()
            .filter(|record| {
                record.state == ScheduledRequestState::Queued
                    && record
                        .queue_deadline_at_ms
                        .is_some_and(|deadline| now_ms >= deadline)
            })
            .map(|record| record.request_id)
            .collect::<Vec<_>>();
        let mut expired = Vec::new();
        for request_id in expired_ids {
            if let Some(record) = self.records.get_mut(&request_id) {
                record.state = ScheduledRequestState::Expired;
                record.finished_at_ms = Some(now_ms);
                record.queue_wait_ms = Some(now_ms.saturating_sub(record.submitted_at_ms));
                record.terminal_reason = Some("queue_wait_timeout".to_string());
                record.error = Some(format!(
                    "request waited longer than max_queue_wait_ms {:?} before execution",
                    record.max_queue_wait_ms
                ));
                self.pending_requests.remove(&request_id);
                self.counters.expired = self.counters.expired.saturating_add(1);
                expired.push(record.clone());
            }
        }
        self.prune_history();
        expired
    }

    fn select_next_id(&self) -> Option<u64> {
        let queued = self
            .records
            .values()
            .filter(|record| record.state == ScheduledRequestState::Queued);
        match self.config.policy {
            RequestSchedulerPolicy::Fifo => queued
                .min_by_key(|record| (record.submitted_at_ms, record.request_id))
                .map(|record| record.request_id),
            RequestSchedulerPolicy::FairShare => queued
                .min_by_key(|record| {
                    (
                        self.fairness_served_work
                            .get(&record.fairness_group)
                            .copied()
                            .unwrap_or(0),
                        record.submitted_at_ms,
                        record.request_id,
                    )
                })
                .map(|record| record.request_id),
        }
    }

    pub fn select_next(
        &mut self,
        now_ms: u64,
    ) -> Option<(ScheduledRequestRecord, BoundedGenerationRequest)> {
        if self.active_request_id.is_some() {
            return None;
        }
        let request_id = self.select_next_id()?;
        let request = self.pending_requests.remove(&request_id)?;
        let record = self.records.get_mut(&request_id)?;
        record.state = ScheduledRequestState::Running;
        record.started_at_ms = Some(now_ms);
        record.queue_wait_ms = Some(now_ms.saturating_sub(record.submitted_at_ms));
        self.active_request_id = Some(request_id);
        Some((record.clone(), request))
    }

    #[allow(clippy::result_large_err)]
    pub fn cancel(
        &mut self,
        request_id: u64,
        now_ms: u64,
    ) -> Result<SchedulerCancelOutcome, SchedulerCancelError> {
        let Some(record) = self.records.get_mut(&request_id) else {
            return Err(SchedulerCancelError::RequestNotFound(request_id));
        };
        if record.state.terminal() {
            return Err(SchedulerCancelError::RequestAlreadyTerminal(record.clone()));
        }
        match record.state {
            ScheduledRequestState::Queued => {
                record.state = ScheduledRequestState::Cancelled;
                record.finished_at_ms = Some(now_ms);
                record.queue_wait_ms = Some(now_ms.saturating_sub(record.submitted_at_ms));
                record.terminal_reason = Some("cancelled_while_queued".to_string());
                record.error = Some("request cancelled while queued".to_string());
                self.pending_requests.remove(&request_id);
                self.counters.cancelled = self.counters.cancelled.saturating_add(1);
                let updated = record.clone();
                self.prune_history();
                Ok(SchedulerCancelOutcome::QueuedCancelled(updated))
            }
            ScheduledRequestState::Running | ScheduledRequestState::Cancelling => {
                if !record.cancel_requested {
                    record.cancel_requested_at_ms = Some(now_ms);
                }
                record.cancel_requested = true;
                record.state = ScheduledRequestState::Cancelling;
                Ok(SchedulerCancelOutcome::ActiveCancelRequested(
                    record.clone(),
                ))
            }
            _ => Err(SchedulerCancelError::RequestAlreadyTerminal(record.clone())),
        }
    }

    pub fn finish_active(
        &mut self,
        request_id: u64,
        now_ms: u64,
        result: ScheduledExecutionResult,
    ) -> Result<ScheduledRequestRecord, String> {
        if self.active_request_id != Some(request_id) {
            return Err(format!(
                "request {request_id} is not the active scheduler request"
            ));
        }
        if !result.state.terminal() {
            return Err(format!(
                "scheduler completion state {:?} is not terminal",
                result.state
            ));
        }
        let Some(record) = self.records.get_mut(&request_id) else {
            return Err(format!("active request {request_id} record missing"));
        };
        record.state = result.state;
        record.finished_at_ms = Some(now_ms);
        if let Some(started_at_ms) = record.started_at_ms {
            record.execution_elapsed_ms = Some(now_ms.saturating_sub(started_at_ms));
        } else {
            record.queue_wait_ms = Some(now_ms.saturating_sub(record.submitted_at_ms));
        }
        record.terminal_reason = if result.state == ScheduledRequestState::Cancelled
            && record.cancel_requested
            && result.terminal_reason.as_deref() != Some("service_shutdown")
        {
            Some("cancel_requested".to_string())
        } else {
            result.terminal_reason.or_else(|| {
                if result.state == ScheduledRequestState::Cancelled && record.cancel_requested {
                    Some("service_shutdown".to_string())
                } else {
                    None
                }
            })
        };
        record.stop_reason = result.stop_reason;
        record.error = result.error;
        record.rejection = result.rejection;
        record.session_record = result.session_record;
        record.bounded = result.bounded;
        match result.state {
            ScheduledRequestState::Completed => {
                self.counters.completed = self.counters.completed.saturating_add(1)
            }
            ScheduledRequestState::Cancelled => {
                self.counters.cancelled = self.counters.cancelled.saturating_add(1)
            }
            ScheduledRequestState::Expired => {
                self.counters.expired = self.counters.expired.saturating_add(1)
            }
            ScheduledRequestState::TimedOut => {
                self.counters.timed_out = self.counters.timed_out.saturating_add(1)
            }
            ScheduledRequestState::Rejected => {
                self.counters.rejected = self.counters.rejected.saturating_add(1)
            }
            ScheduledRequestState::Failed => {
                self.counters.failed = self.counters.failed.saturating_add(1)
            }
            ScheduledRequestState::Queued
            | ScheduledRequestState::Running
            | ScheduledRequestState::Cancelling => {}
        }
        let fairness_group = record.fairness_group.clone();
        let updated = record.clone();
        let served = self.fairness_served_work.entry(fairness_group).or_insert(0);
        *served = served.saturating_add(result.work_units.max(1));
        self.active_request_id = None;
        self.prune_history();
        Ok(updated)
    }

    pub fn shutdown_pending(&mut self, now_ms: u64, reason: &str) -> Vec<ScheduledRequestRecord> {
        let queued_ids = self
            .records
            .values()
            .filter(|record| record.state == ScheduledRequestState::Queued)
            .map(|record| record.request_id)
            .collect::<Vec<_>>();
        let mut cancelled = Vec::new();
        for request_id in queued_ids {
            if let Some(record) = self.records.get_mut(&request_id) {
                record.state = ScheduledRequestState::Cancelled;
                record.finished_at_ms = Some(now_ms);
                record.queue_wait_ms = Some(now_ms.saturating_sub(record.submitted_at_ms));
                record.terminal_reason = Some(reason.to_string());
                record.error = Some(format!("request cancelled: {reason}"));
                self.pending_requests.remove(&request_id);
                self.counters.cancelled = self.counters.cancelled.saturating_add(1);
                cancelled.push(record.clone());
            }
        }
        self.prune_history();
        cancelled
    }

    pub fn configure(
        &mut self,
        config: RequestSchedulerConfig,
    ) -> Result<RequestSchedulerConfig, SchedulerConfigureError> {
        if !self.is_idle() {
            return Err(SchedulerConfigureError::Busy {
                queued_count: self.queued_count(),
                active_request_id: self.active_request_id,
            });
        }
        config
            .validate()
            .map_err(SchedulerConfigureError::Invalid)?;
        self.config = config;
        self.prune_history();
        Ok(self.config.clone())
    }

    pub fn status(&self) -> RequestSchedulerStatus {
        let queued = self
            .records
            .values()
            .filter(|record| record.state == ScheduledRequestState::Queued)
            .map(ScheduledRequestSummary::from)
            .collect::<Vec<_>>();
        let active = self
            .active_request_id
            .and_then(|request_id| self.records.get(&request_id))
            .map(ScheduledRequestSummary::from);
        let retained_terminal_records = self
            .records
            .values()
            .filter(|record| record.state.terminal())
            .count();
        let mut fairness_groups = self
            .fairness_served_work
            .iter()
            .map(|(fairness_group, served_work_units)| {
                let queued_requests = self
                    .records
                    .values()
                    .filter(|record| {
                        record.state == ScheduledRequestState::Queued
                            && record.fairness_group == *fairness_group
                    })
                    .count();
                SchedulerFairnessGroupSummary {
                    fairness_group: fairness_group.clone(),
                    served_work_units: *served_work_units,
                    queued_requests,
                }
            })
            .collect::<Vec<_>>();
        for record in self
            .records
            .values()
            .filter(|record| record.state == ScheduledRequestState::Queued)
        {
            if !fairness_groups
                .iter()
                .any(|group| group.fairness_group == record.fairness_group)
            {
                fairness_groups.push(SchedulerFairnessGroupSummary {
                    fairness_group: record.fairness_group.clone(),
                    served_work_units: self
                        .fairness_served_work
                        .get(&record.fairness_group)
                        .copied()
                        .unwrap_or(0),
                    queued_requests: self
                        .records
                        .values()
                        .filter(|candidate| {
                            candidate.state == ScheduledRequestState::Queued
                                && candidate.fairness_group == record.fairness_group
                        })
                        .count(),
                });
            }
        }
        fairness_groups.sort_by(|left, right| left.fairness_group.cmp(&right.fairness_group));
        RequestSchedulerStatus {
            schema_version: REQUEST_SCHEDULER_SCHEMA_VERSION,
            config: self.config.clone(),
            queued_count: queued.len(),
            active_request_id: self.active_request_id,
            retained_terminal_records,
            active,
            queued,
            fairness_groups,
            counters: self.counters.clone(),
        }
    }

    fn prune_history(&mut self) {
        let mut terminal = self
            .records
            .values()
            .filter(|record| record.state.terminal())
            .map(|record| (record.finished_at_ms.unwrap_or(u64::MAX), record.request_id))
            .collect::<Vec<_>>();
        let overflow = terminal.len().saturating_sub(self.config.max_history);
        if overflow == 0 {
            return;
        }
        terminal.sort_unstable();
        for (_, request_id) in terminal.into_iter().take(overflow) {
            self.records.remove(&request_id);
            self.pending_requests.remove(&request_id);
            self.counters.history_evicted = self.counters.history_evicted.saturating_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bounded_generation::{ContextReusePolicy, GenerationResourceLimits};
    use crate::performance::ObservationProfile;

    fn request(max_tokens: u32) -> BoundedGenerationRequest {
        BoundedGenerationRequest {
            prompt: None,
            prompt_tokens: Some(vec![1, 2]),
            max_generated_tokens: max_tokens,
            max_prompt_tokens: Some(16),
            temperature: 0.0,
            top_k: None,
            top_p: None,
            seed: None,
            stop_tokens: Vec::new(),
            timeout_ms: Some(1000),
            resource_limits: GenerationResourceLimits::default(),
            context_reuse: ContextReusePolicy::ServiceDefault,
            observation_profile: ObservationProfile::Performance,
        }
    }

    fn completed(work_units: u64) -> ScheduledExecutionResult {
        ScheduledExecutionResult {
            state: ScheduledRequestState::Completed,
            terminal_reason: Some("completed".to_string()),
            stop_reason: Some("max_tokens".to_string()),
            error: None,
            rejection: None,
            session_record: None,
            bounded: None,
            work_units,
        }
    }

    #[test]
    fn config_validation_rejects_bad_bounds() {
        let mut config = RequestSchedulerConfig::default();
        assert!(config.validate().is_ok());
        config.max_queue = 0;
        assert!(config.validate().is_err());
        config.max_queue = MAX_SCHEDULER_MAX_QUEUE + 1;
        assert!(config.validate().is_err());
        config.max_queue = 4;
        config.max_history = 0;
        assert!(config.validate().is_err());
        config.max_history = MAX_SCHEDULER_MAX_HISTORY + 1;
        assert!(config.validate().is_err());
    }

    #[test]
    fn queue_capacity_rejects_and_assigns_monotonic_ids() {
        let config = RequestSchedulerConfig {
            max_queue: 2,
            ..RequestSchedulerConfig::default()
        };
        let mut scheduler = RequestScheduler::new(config).expect("scheduler");
        let first = scheduler
            .submit_at(0, None, None, request(2), Some(100))
            .expect("first");
        let second = scheduler
            .submit_at(1, None, None, request(2), None)
            .expect("second");
        assert_eq!(first.request_id, 1);
        assert_eq!(second.request_id, 2);
        assert_eq!(scheduler.queued_count(), 2);
        let full = scheduler
            .submit_at(2, None, None, request(1), None)
            .expect_err("queue full");
        assert!(matches!(
            full,
            SchedulerSubmitError::QueueFull {
                max_queue: 2,
                queue_depth: 2
            }
        ));
        assert_eq!(scheduler.status().counters.admission_rejected, 1);
        let (active, _) = scheduler.select_next(3).expect("select");
        assert_eq!(active.request_id, 1);
        assert_eq!(active.state, ScheduledRequestState::Running);
        assert_eq!(active.queue_wait_ms, Some(3));
        assert_eq!(scheduler.queued_count(), 1);
        let third = scheduler
            .submit_at(4, None, None, request(1), None)
            .expect("slot available after selection");
        assert_eq!(third.request_id, 3);
    }

    #[test]
    fn fifo_selection_preserves_submission_order() {
        let config = RequestSchedulerConfig {
            policy: RequestSchedulerPolicy::Fifo,
            max_queue: 8,
            ..RequestSchedulerConfig::default()
        };
        let mut scheduler = RequestScheduler::new(config).expect("scheduler");
        for index in 0..4 {
            scheduler
                .submit_at(index, None, None, request(1), None)
                .expect("submit");
        }
        for expected_id in 1..=4 {
            let (record, _) = scheduler.select_next(10).expect("select");
            assert_eq!(record.request_id, expected_id);
            let finished = scheduler
                .finish_active(expected_id, 11, completed(1))
                .expect("finish");
            assert_eq!(finished.state, ScheduledRequestState::Completed);
        }
        assert!(scheduler.is_idle());
    }

    #[test]
    fn fair_share_rotates_groups_and_avoids_group_starvation() {
        let config = RequestSchedulerConfig {
            policy: RequestSchedulerPolicy::FairShare,
            max_queue: 8,
            ..RequestSchedulerConfig::default()
        };
        let mut scheduler = RequestScheduler::new(config).expect("scheduler");
        scheduler
            .submit_at(0, Some(1), Some("a".to_string()), request(1), None)
            .expect("a1");
        scheduler
            .submit_at(1, Some(1), Some("a".to_string()), request(1), None)
            .expect("a2");
        scheduler
            .submit_at(2, Some(1), Some("b".to_string()), request(1), None)
            .expect("b1");
        scheduler
            .submit_at(3, Some(1), Some("b".to_string()), request(1), None)
            .expect("b2");
        let mut order = Vec::new();
        for _ in 0..4 {
            let (record, _) = scheduler.select_next(10).expect("select");
            order.push(record.request_id);
            scheduler
                .finish_active(record.request_id, 11, completed(10))
                .expect("finish");
        }
        assert_eq!(order, vec![1, 3, 2, 4]);
    }

    #[test]
    fn fair_share_treats_sessions_as_isolated_fairness_groups() {
        let config = RequestSchedulerConfig {
            policy: RequestSchedulerPolicy::FairShare,
            max_queue: 8,
            ..RequestSchedulerConfig::default()
        };
        let mut scheduler = RequestScheduler::new(config).expect("scheduler");
        let first = scheduler
            .submit_at(0, Some(1), None, request(1), None)
            .expect("session1");
        let second = scheduler
            .submit_at(1, Some(2), None, request(1), None)
            .expect("session2");
        assert_ne!(first.fairness_group, second.fairness_group);
        assert_eq!(first.fairness_group, "session:1:default");
        assert_eq!(second.fairness_group, "session:2:default");
        let (active, _) = scheduler.select_next(10).expect("select");
        assert_eq!(active.request_id, first.request_id);
        scheduler
            .finish_active(first.request_id, 11, completed(50))
            .expect("finish");
        let (next, _) = scheduler.select_next(12).expect("select");
        assert_eq!(next.request_id, second.request_id);
    }

    #[test]
    fn queue_wait_deadline_expires_queued_request_before_execution() {
        let mut scheduler =
            RequestScheduler::new(RequestSchedulerConfig::default()).expect("scheduler");
        let record = scheduler
            .submit_at(100, None, None, request(1), Some(25))
            .expect("submit");
        assert_eq!(record.queue_deadline_at_ms, Some(125));
        assert!(scheduler.expire_queued(124).is_empty());
        let expired = scheduler.expire_queued(125);
        assert_eq!(expired.len(), 1);
        assert_eq!(expired[0].state, ScheduledRequestState::Expired);
        assert_eq!(
            expired[0].terminal_reason.as_deref(),
            Some("queue_wait_timeout")
        );
        assert_eq!(expired[0].queue_wait_ms, Some(25));
        assert!(scheduler.select_next(126).is_none());
        assert_eq!(scheduler.status().counters.expired, 1);
    }

    #[test]
    fn cancel_queued_and_active_requests_with_terminal_guards() {
        let config = RequestSchedulerConfig {
            max_queue: 4,
            ..RequestSchedulerConfig::default()
        };
        let mut scheduler = RequestScheduler::new(config).expect("scheduler");
        scheduler
            .submit_at(0, None, None, request(1), None)
            .expect("active");
        scheduler
            .submit_at(1, None, None, request(1), None)
            .expect("queued");
        let (active, _) = scheduler.select_next(2).expect("select");
        assert_eq!(active.request_id, 1);
        let queued_cancel = scheduler.cancel(2, 3).expect("cancel queued");
        match queued_cancel {
            SchedulerCancelOutcome::QueuedCancelled(record) => {
                assert_eq!(record.state, ScheduledRequestState::Cancelled);
                assert_eq!(
                    record.terminal_reason.as_deref(),
                    Some("cancelled_while_queued")
                );
            }
            _ => panic!("expected queued cancellation"),
        }
        let active_cancel = scheduler.cancel(1, 4).expect("cancel active");
        match active_cancel {
            SchedulerCancelOutcome::ActiveCancelRequested(record) => {
                assert_eq!(record.state, ScheduledRequestState::Cancelling);
                assert!(record.cancel_requested);
                assert_eq!(record.cancel_requested_at_ms, Some(4));
            }
            _ => panic!("expected active cancellation request"),
        }
        let mut cancelled = completed(1);
        cancelled.state = ScheduledRequestState::Cancelled;
        cancelled.terminal_reason = None;
        let finished = scheduler
            .finish_active(1, 5, cancelled)
            .expect("finish cancelled");
        assert_eq!(finished.state, ScheduledRequestState::Cancelled);
        assert_eq!(
            finished.terminal_reason.as_deref(),
            Some("cancel_requested")
        );
        let err = scheduler.cancel(1, 6).expect_err("terminal");
        assert!(matches!(
            err,
            SchedulerCancelError::RequestAlreadyTerminal(_)
        ));
        assert!(matches!(
            scheduler.cancel(99, 7).expect_err("unknown"),
            SchedulerCancelError::RequestNotFound(99)
        ));
    }

    #[test]
    fn history_retention_is_bounded_and_configure_requires_idle() {
        let config = RequestSchedulerConfig {
            max_history: 2,
            max_queue: 4,
            ..RequestSchedulerConfig::default()
        };
        let mut scheduler = RequestScheduler::new(config).expect("scheduler");
        for index in 0..5 {
            let submitted = scheduler
                .submit_at(index * 10, None, None, request(1), None)
                .expect("submit");
            scheduler
                .submit_at(index * 10 + 1, None, None, request(1), None)
                .ok();
            let (active, _) = scheduler.select_next(index * 10 + 2).expect("select");
            assert_eq!(active.request_id, submitted.request_id);
            scheduler
                .finish_active(active.request_id, index * 10 + 3, completed(1))
                .expect("finish");
            if index < 4 {
                // remove any extra queued request from this loop iteration
                let queued = scheduler
                    .status()
                    .queued
                    .into_iter()
                    .map(|summary| summary.request_id)
                    .collect::<Vec<_>>();
                for id in queued {
                    let _ = scheduler.cancel(id, index * 10 + 4);
                }
            }
        }
        let status = scheduler.status();
        assert!(status.retained_terminal_records <= 2);
        assert!(status.counters.history_evicted >= 3);
        let busy_config = RequestSchedulerConfig {
            max_queue: 1,
            ..RequestSchedulerConfig::default()
        };
        let mut busy = RequestScheduler::new(busy_config).expect("scheduler");
        busy.submit_at(0, None, None, request(1), None)
            .expect("submit");
        let err = busy
            .configure(RequestSchedulerConfig::default())
            .expect_err("busy configure");
        assert!(matches!(err, SchedulerConfigureError::Busy { .. }));
        let invalid = RequestSchedulerConfig {
            max_queue: 0,
            ..RequestSchedulerConfig::default()
        };
        assert!(matches!(
            busy.configure(invalid).expect_err("invalid or busy"),
            SchedulerConfigureError::Busy { .. }
        ));
    }

    #[test]
    fn shutdown_cancels_only_queued_requests() {
        let config = RequestSchedulerConfig {
            max_queue: 4,
            ..RequestSchedulerConfig::default()
        };
        let mut scheduler = RequestScheduler::new(config).expect("scheduler");
        scheduler
            .submit_at(0, None, None, request(1), None)
            .expect("active");
        scheduler
            .submit_at(1, None, None, request(1), None)
            .expect("queued");
        let (active, _) = scheduler.select_next(2).expect("select");
        assert_eq!(active.request_id, 1);
        let cancelled = scheduler.shutdown_pending(3, "service_shutdown");
        assert_eq!(cancelled.len(), 1);
        assert_eq!(cancelled[0].request_id, 2);
        assert_eq!(cancelled[0].state, ScheduledRequestState::Cancelled);
        assert_eq!(
            cancelled[0].terminal_reason.as_deref(),
            Some("service_shutdown")
        );
        assert_eq!(scheduler.active_request_id(), Some(1));
    }

    #[test]
    fn invalid_submissions_are_rejected_without_queueing() {
        let mut scheduler =
            RequestScheduler::new(RequestSchedulerConfig::default()).expect("scheduler");
        let err = scheduler
            .submit_at(0, None, Some(String::new()), request(1), None)
            .expect_err("empty fairness key");
        assert!(matches!(err, SchedulerSubmitError::InvalidFairnessKey(_)));
        let err = scheduler
            .submit_at(0, None, None, request(1), Some(0))
            .expect_err("zero queue wait");
        assert!(matches!(err, SchedulerSubmitError::InvalidRequest(_)));
        let mut invalid = request(1);
        invalid.max_generated_tokens = 0;
        let err = scheduler
            .submit_at(0, None, None, invalid, None)
            .expect_err("invalid request");
        assert!(matches!(err, SchedulerSubmitError::InvalidRequest(_)));
        assert_eq!(scheduler.queued_count(), 0);
        assert_eq!(scheduler.status().counters.accepted, 0);
    }
}
