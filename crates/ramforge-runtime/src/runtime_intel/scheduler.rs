//! Explicit multi-request scheduling, admission and observability.
//!
//! The scheduler is deterministic for a fixed policy, clock and request set. It
//! owns no native resources; the runtime supplies memory estimates, executes a
//! batch through forgeCORE, and returns per-request outcomes.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

pub const SCHEDULER_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestState {
    Created,
    Validated,
    Queued,
    Eligible,
    Selected,
    Preparing,
    Prefilling,
    Decoding,
    Completed,
    Cancelled,
    Failed,
    Expired,
}

impl RequestState {
    pub fn terminal(self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Cancelled | Self::Failed | Self::Expired
        )
    }

    pub fn can_transition_to(self, next: Self) -> bool {
        use RequestState::*;
        matches!(
            (self, next),
            (Created, Validated)
                | (Created, Failed)
                | (Validated, Queued)
                | (Validated, Failed)
                | (Queued, Eligible)
                | (Queued, Selected)
                | (Queued, Cancelled)
                | (Queued, Expired)
                | (Queued, Failed)
                | (Eligible, Selected)
                | (Eligible, Cancelled)
                | (Eligible, Expired)
                | (Eligible, Failed)
                | (Selected, Preparing)
                | (Selected, Cancelled)
                | (Selected, Failed)
                | (Preparing, Prefilling)
                | (Preparing, Completed)
                | (Preparing, Cancelled)
                | (Preparing, Failed)
                | (Prefilling, Decoding)
                | (Prefilling, Completed)
                | (Prefilling, Cancelled)
                | (Prefilling, Failed)
                | (Decoding, Decoding)
                | (Decoding, Completed)
                | (Decoding, Cancelled)
                | (Decoding, Failed)
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingSpec {
    pub temperature: f32,
    pub top_k: Option<u32>,
    pub top_p: Option<f32>,
    pub seed: u64,
}

impl SamplingSpec {
    pub fn greedy(seed: u64) -> Self {
        Self {
            temperature: 0.0,
            top_k: None,
            top_p: None,
            seed,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err("temperature must be finite and non-negative".to_string());
        }
        if let Some(top_p) = self.top_p {
            if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) {
                return Err("top_p must be in 0..=1".to_string());
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestSpec {
    pub request_id: u64,
    pub prompt: String,
    pub prompt_tokens: u32,
    pub max_tokens: u32,
    pub priority: u8,
    pub deadline_ms: Option<u64>,
    pub sampling: SamplingSpec,
    pub stop_tokens: Vec<u32>,
    pub estimated_host_bytes: u64,
    pub estimated_vram_bytes: u64,
}

impl RequestSpec {
    pub fn validate(&self) -> Result<(), String> {
        if self.request_id == 0 {
            return Err("request id must be greater than zero".to_string());
        }
        if self.prompt.is_empty() {
            return Err("prompt must not be empty".to_string());
        }
        if self.prompt_tokens == 0 || self.max_tokens == 0 {
            return Err("prompt tokens and max tokens must be positive".to_string());
        }
        if self.stop_tokens.len() > 256 {
            return Err("too many stop tokens".to_string());
        }
        self.sampling.validate()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateChange {
    pub state: RequestState,
    pub at_ms: u64,
    pub reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestRecord {
    pub spec: RequestSpec,
    pub state: RequestState,
    pub submitted_at_ms: u64,
    pub deadline_at_ms: Option<u64>,
    pub selected_at_ms: Option<u64>,
    pub prefill_started_ms: Option<u64>,
    pub first_token_ms: Option<u64>,
    pub completed_at_ms: Option<u64>,
    pub batch_id: Option<u64>,
    /// True while this request's admission reservation is held.
    pub reserved: bool,
    pub output_tokens: Vec<u32>,
    pub output_text: Option<String>,
    pub stop_reason: Option<String>,
    pub error: Option<String>,
    pub history: Vec<StateChange>,
}

impl RequestRecord {
    pub fn queue_wait_ms(&self, now_ms: u64) -> u64 {
        self.selected_at_ms
            .unwrap_or(now_ms)
            .saturating_sub(self.submitted_at_ms)
    }

    pub fn first_token_latency_ms(&self) -> Option<u64> {
        Some(self.first_token_ms?.saturating_sub(self.submitted_at_ms))
    }

    pub fn completion_latency_ms(&self) -> Option<u64> {
        Some(self.completed_at_ms?.saturating_sub(self.submitted_at_ms))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchedulerPolicy {
    Fifo,
    Priority,
    FairShare,
    ShortestFirst,
    Deadline,
    Throughput,
    Latency,
    Balanced,
}

impl SchedulerPolicy {
    pub fn parse(value: &str) -> Option<Self> {
        Some(match value.trim().to_ascii_lowercase().as_str() {
            "fifo" => Self::Fifo,
            "priority" => Self::Priority,
            "fair-share" | "fair_share" | "fairshare" => Self::FairShare,
            "shortest" | "shortest-first" | "shortest_first" => Self::ShortestFirst,
            "deadline" => Self::Deadline,
            "throughput" => Self::Throughput,
            "latency" => Self::Latency,
            "balanced" => Self::Balanced,
            _ => return None,
        })
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Fifo => "fifo",
            Self::Priority => "priority",
            Self::FairShare => "fair-share",
            Self::ShortestFirst => "shortest-first",
            Self::Deadline => "deadline",
            Self::Throughput => "throughput",
            Self::Latency => "latency",
            Self::Balanced => "balanced",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerConfig {
    pub policy: SchedulerPolicy,
    pub max_queue: usize,
    pub max_batch_requests: usize,
    pub max_batch_tokens: u32,
    pub aging_ms: u64,
    pub max_aging_bonus: u32,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            policy: SchedulerPolicy::Balanced,
            max_queue: 64,
            max_batch_requests: 4,
            max_batch_tokens: 2048,
            aging_ms: 500,
            max_aging_bonus: 32,
        }
    }
}

impl SchedulerConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_queue == 0 || self.max_batch_requests == 0 || self.max_batch_tokens == 0 {
            return Err("scheduler queue and batch limits must be positive".to_string());
        }
        if self.aging_ms == 0 {
            return Err("scheduler aging interval must be positive".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DualBudgetLimits {
    pub host_limit_bytes: Option<u64>,
    pub vram_limit_bytes: Option<u64>,
    pub host_headroom_bytes: u64,
    pub vram_headroom_bytes: u64,
    pub max_active_sequences: u32,
}

impl DualBudgetLimits {
    pub fn new(host: Option<u64>, vram: Option<u64>) -> Self {
        Self {
            host_limit_bytes: host,
            vram_limit_bytes: vram,
            host_headroom_bytes: 0,
            vram_headroom_bytes: 0,
            max_active_sequences: 256,
        }
    }

    pub fn with_headroom(mut self, host: u64, vram: u64) -> Self {
        self.host_headroom_bytes = host;
        self.vram_headroom_bytes = vram;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdmissionDecision {
    pub admitted: bool,
    pub host_required_bytes: u64,
    pub vram_required_bytes: u64,
    pub host_reserved_after_bytes: Option<u64>,
    pub vram_reserved_after_bytes: Option<u64>,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdmissionSnapshot {
    pub host_limit_bytes: Option<u64>,
    pub vram_limit_bytes: Option<u64>,
    pub host_reserved_bytes: u64,
    pub vram_reserved_bytes: u64,
    pub host_peak_bytes: u64,
    pub vram_peak_bytes: u64,
    pub active_sequences: u32,
    pub peak_active_sequences: u32,
    pub admitted: u64,
    pub rejected: u64,
    pub released: u64,
}

#[derive(Debug, Clone)]
pub struct DualAdmission {
    limits: DualBudgetLimits,
    host_reserved_bytes: u64,
    vram_reserved_bytes: u64,
    host_peak_bytes: u64,
    vram_peak_bytes: u64,
    active_sequences: u32,
    peak_active_sequences: u32,
    admitted: u64,
    rejected: u64,
    released: u64,
    allow_unknown: bool,
}

impl DualAdmission {
    pub fn new(limits: DualBudgetLimits) -> Self {
        Self {
            limits,
            host_reserved_bytes: 0,
            vram_reserved_bytes: 0,
            host_peak_bytes: 0,
            vram_peak_bytes: 0,
            active_sequences: 0,
            peak_active_sequences: 0,
            admitted: 0,
            rejected: 0,
            released: 0,
            allow_unknown: false,
        }
    }

    pub fn allow_unknown(mut self, allow: bool) -> Self {
        self.allow_unknown = allow;
        self
    }

    pub fn limits(&self) -> &DualBudgetLimits {
        &self.limits
    }

    pub fn try_admit(
        &mut self,
        host_bytes: u64,
        vram_bytes: u64,
        sequences: u32,
    ) -> AdmissionDecision {
        let mut reasons = Vec::new();
        let host_after = self.host_reserved_bytes.checked_add(host_bytes);
        let vram_after = self.vram_reserved_bytes.checked_add(vram_bytes);
        match (self.limits.host_limit_bytes, host_after) {
            (Some(limit), Some(after)) => {
                let usable = limit.saturating_sub(self.limits.host_headroom_bytes);
                if after > usable {
                    reasons.push(format!(
                        "host reservation {after} would exceed usable {}",
                        usable
                    ));
                }
            }
            (Some(_), None) => reasons.push("host reservation overflowed".to_string()),
            (None, _) => {
                if !self.allow_unknown {
                    reasons.push("host capacity is unknown".to_string());
                }
            }
        }
        match (self.limits.vram_limit_bytes, vram_after) {
            (Some(limit), Some(after)) => {
                let usable = limit.saturating_sub(self.limits.vram_headroom_bytes);
                if after > usable {
                    reasons.push(format!(
                        "VRAM reservation {after} would exceed usable {}",
                        usable
                    ));
                }
            }
            (Some(_), None) => reasons.push("VRAM reservation overflowed".to_string()),
            (None, _) => {
                if !self.allow_unknown && vram_bytes > 0 {
                    reasons.push("VRAM capacity is unknown".to_string());
                }
            }
        }
        let sequences_after = self.active_sequences.saturating_add(sequences);
        if sequences_after > self.limits.max_active_sequences {
            reasons.push(format!(
                "active sequences {sequences_after} exceed limit {}",
                self.limits.max_active_sequences
            ));
        }
        if !reasons.is_empty() {
            self.rejected = self.rejected.saturating_add(1);
            return AdmissionDecision {
                admitted: false,
                host_required_bytes: host_bytes,
                vram_required_bytes: vram_bytes,
                host_reserved_after_bytes: host_after,
                vram_reserved_after_bytes: vram_after,
                reasons,
            };
        }
        self.host_reserved_bytes = host_after.unwrap_or(self.host_reserved_bytes);
        self.vram_reserved_bytes = vram_after.unwrap_or(self.vram_reserved_bytes);
        self.host_peak_bytes = self.host_peak_bytes.max(self.host_reserved_bytes);
        self.vram_peak_bytes = self.vram_peak_bytes.max(self.vram_reserved_bytes);
        self.active_sequences = sequences_after;
        self.peak_active_sequences = self.peak_active_sequences.max(sequences_after);
        self.admitted = self.admitted.saturating_add(1);
        AdmissionDecision {
            admitted: true,
            host_required_bytes: host_bytes,
            vram_required_bytes: vram_bytes,
            host_reserved_after_bytes: host_after,
            vram_reserved_after_bytes: vram_after,
            reasons,
        }
    }

    pub fn release(&mut self, host_bytes: u64, vram_bytes: u64, sequences: u32) {
        self.host_reserved_bytes = self.host_reserved_bytes.saturating_sub(host_bytes);
        self.vram_reserved_bytes = self.vram_reserved_bytes.saturating_sub(vram_bytes);
        self.active_sequences = self.active_sequences.saturating_sub(sequences);
        self.released = self.released.saturating_add(1);
    }

    pub fn snapshot(&self) -> AdmissionSnapshot {
        AdmissionSnapshot {
            host_limit_bytes: self.limits.host_limit_bytes,
            vram_limit_bytes: self.limits.vram_limit_bytes,
            host_reserved_bytes: self.host_reserved_bytes,
            vram_reserved_bytes: self.vram_reserved_bytes,
            host_peak_bytes: self.host_peak_bytes,
            vram_peak_bytes: self.vram_peak_bytes,
            active_sequences: self.active_sequences,
            peak_active_sequences: self.peak_active_sequences,
            admitted: self.admitted,
            rejected: self.rejected,
            released: self.released,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchPlan {
    pub batch_id: u64,
    pub requests: Vec<RequestSpec>,
    pub prompt_tokens: u32,
    pub requested_output_tokens: u32,
    pub policy: SchedulerPolicy,
    pub explanation: Vec<String>,
    pub deferred: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchOutcome {
    pub request_id: u64,
    pub tokens: Vec<u32>,
    pub text: Option<String>,
    pub stop_reason: Option<String>,
    pub error: Option<String>,
    pub first_token_ms: Option<u64>,
}

pub struct Scheduler {
    config: SchedulerConfig,
    records: BTreeMap<u64, RequestRecord>,
    next_request_id: u64,
    next_batch_id: u64,
    served_by_priority: BTreeMap<u8, u64>,
}

impl Scheduler {
    pub fn new(config: SchedulerConfig) -> Result<Self, String> {
        config.validate()?;
        Ok(Self {
            config,
            records: BTreeMap::new(),
            next_request_id: 1,
            next_batch_id: 1,
            served_by_priority: BTreeMap::new(),
        })
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    pub fn next_request_id(&mut self) -> u64 {
        let id = self.next_request_id;
        self.next_request_id = self.next_request_id.saturating_add(1);
        id
    }

    pub fn records(&self) -> impl Iterator<Item = &RequestRecord> {
        self.records.values()
    }

    pub fn record(&self, id: u64) -> Option<&RequestRecord> {
        self.records.get(&id)
    }

    pub fn queued_count(&self) -> usize {
        self.records
            .values()
            .filter(|record| matches!(record.state, RequestState::Queued | RequestState::Eligible))
            .count()
    }

    pub fn submit(&mut self, spec: RequestSpec, now_ms: u64) -> Result<u64, String> {
        spec.validate()?;
        if self.records.contains_key(&spec.request_id) {
            return Err(format!("request {} already exists", spec.request_id));
        }
        if self.queued_count() >= self.config.max_queue {
            return Err(format!(
                "scheduler queue is full ({} requests)",
                self.config.max_queue
            ));
        }
        let deadline_at_ms = spec.deadline_ms.map(|ms| now_ms.saturating_add(ms));
        let id = spec.request_id;
        let mut record = RequestRecord {
            spec,
            state: RequestState::Created,
            submitted_at_ms: now_ms,
            deadline_at_ms,
            selected_at_ms: None,
            prefill_started_ms: None,
            first_token_ms: None,
            completed_at_ms: None,
            batch_id: None,
            reserved: false,
            output_tokens: Vec::new(),
            output_text: None,
            stop_reason: None,
            error: None,
            history: vec![StateChange {
                state: RequestState::Created,
                at_ms: now_ms,
                reason: None,
            }],
        };
        transition(&mut record, RequestState::Validated, now_ms, None)?;
        transition(&mut record, RequestState::Queued, now_ms, None)?;
        self.records.insert(id, record);
        Ok(id)
    }

    /// Record a request that failed validation. It is visible as a failed
    /// request but never admitted or reserved.
    pub fn reject_unvalidated(
        &mut self,
        spec: RequestSpec,
        now_ms: u64,
        reason: &str,
    ) -> Result<u64, String> {
        if spec.request_id == 0 {
            return Err("request id must be greater than zero".to_string());
        }
        if self.records.contains_key(&spec.request_id) {
            return Err(format!("request {} already exists", spec.request_id));
        }
        let id = spec.request_id;
        let mut record = RequestRecord {
            spec,
            state: RequestState::Created,
            submitted_at_ms: now_ms,
            deadline_at_ms: None,
            selected_at_ms: None,
            prefill_started_ms: None,
            first_token_ms: None,
            completed_at_ms: Some(now_ms),
            batch_id: None,
            reserved: false,
            output_tokens: Vec::new(),
            output_text: None,
            stop_reason: None,
            error: Some(reason.to_string()),
            history: vec![StateChange {
                state: RequestState::Created,
                at_ms: now_ms,
                reason: None,
            }],
        };
        let _ = transition(
            &mut record,
            RequestState::Failed,
            now_ms,
            Some(reason.to_string()),
        );
        self.records.insert(id, record);
        Ok(id)
    }

    /// Record a request that was rejected before queueing. This keeps partial
    /// failures visible without admitting or reserving resources for them.
    pub fn reject(&mut self, spec: RequestSpec, now_ms: u64, reason: &str) -> Result<u64, String> {
        spec.validate()?;
        if self.records.contains_key(&spec.request_id) {
            return Err(format!("request {} already exists", spec.request_id));
        }
        let id = spec.request_id;
        let mut record = RequestRecord {
            spec,
            state: RequestState::Created,
            submitted_at_ms: now_ms,
            deadline_at_ms: None,
            selected_at_ms: None,
            prefill_started_ms: None,
            first_token_ms: None,
            completed_at_ms: Some(now_ms),
            batch_id: None,
            reserved: false,
            output_tokens: Vec::new(),
            output_text: None,
            stop_reason: None,
            error: Some(reason.to_string()),
            history: vec![StateChange {
                state: RequestState::Created,
                at_ms: now_ms,
                reason: None,
            }],
        };
        let _ = transition(
            &mut record,
            RequestState::Failed,
            now_ms,
            Some(reason.to_string()),
        );
        self.records.insert(id, record);
        Ok(id)
    }

    /// Fail every non-terminal queued/eligible request. Used when admission
    /// cannot make progress; it never affects active batches.
    pub fn fail_pending(&mut self, now_ms: u64, reason: &str) -> Vec<u64> {
        let mut failed = Vec::new();
        for record in self.records.values_mut() {
            if matches!(
                record.state,
                RequestState::Created
                    | RequestState::Validated
                    | RequestState::Queued
                    | RequestState::Eligible
            ) {
                if transition(
                    record,
                    RequestState::Failed,
                    now_ms,
                    Some(reason.to_string()),
                )
                .is_ok()
                {
                    record.error = Some(reason.to_string());
                    record.completed_at_ms = Some(now_ms);
                    failed.push(record.spec.request_id);
                }
            }
        }
        failed
    }

    /// Cancel a request only while it holds no admission reservation. For an
    /// admitted request use [`Self::cancel_with_admission`].
    pub fn cancel(&mut self, id: u64, now_ms: u64, reason: &str) -> bool {
        self.cancel_internal(id, now_ms, reason, None)
    }

    /// Cancel a request and release its admission reservation atomically.
    /// Safe at scheduler boundaries; it never interrupts native decode.
    pub fn cancel_with_admission(
        &mut self,
        id: u64,
        now_ms: u64,
        reason: &str,
        admission: &mut DualAdmission,
    ) -> bool {
        self.cancel_internal(id, now_ms, reason, Some(admission))
    }

    fn cancel_internal(
        &mut self,
        id: u64,
        now_ms: u64,
        reason: &str,
        mut admission: Option<&mut DualAdmission>,
    ) -> bool {
        let Some(record) = self.records.get_mut(&id) else {
            return false;
        };
        if record.state.terminal()
            || matches!(
                record.state,
                RequestState::Prefilling | RequestState::Decoding
            )
        {
            return false;
        }
        if record.reserved && admission.is_none() {
            return false;
        }
        let reserved = record.reserved;
        let host = record.spec.estimated_host_bytes;
        let vram = record.spec.estimated_vram_bytes;
        if transition(
            record,
            RequestState::Cancelled,
            now_ms,
            Some(reason.to_string()),
        )
        .is_ok()
        {
            record.completed_at_ms = Some(now_ms);
            record.error = Some(reason.to_string());
            record.reserved = false;
            if reserved {
                if let Some(admission) = admission.as_mut() {
                    admission.release(host, vram, 1);
                }
            }
            true
        } else {
            false
        }
    }

    pub fn expire(&mut self, now_ms: u64) -> Vec<u64> {
        let mut expired = Vec::new();
        for record in self.records.values_mut() {
            if matches!(record.state, RequestState::Queued | RequestState::Eligible)
                && record
                    .deadline_at_ms
                    .is_some_and(|deadline| now_ms >= deadline)
            {
                if transition(
                    record,
                    RequestState::Expired,
                    now_ms,
                    Some("deadline elapsed before admission".to_string()),
                )
                .is_ok()
                {
                    record.completed_at_ms = Some(now_ms);
                    expired.push(record.spec.request_id);
                }
            }
        }
        expired
    }

    fn effective_priority(&self, record: &RequestRecord, now_ms: u64) -> u32 {
        let waited = now_ms.saturating_sub(record.submitted_at_ms);
        let bonus = self
            .config
            .max_aging_bonus
            .min((waited / self.config.aging_ms) as u32);
        u32::from(record.spec.priority).saturating_add(bonus)
    }

    fn served(&self, priority: u8) -> u64 {
        self.served_by_priority.get(&priority).copied().unwrap_or(0)
    }

    fn ordered_candidates(&self, now_ms: u64) -> Vec<u64> {
        let mut ids = self
            .records
            .values()
            .filter(|record| matches!(record.state, RequestState::Queued | RequestState::Eligible))
            .map(|record| record.spec.request_id)
            .collect::<Vec<_>>();
        ids.sort_by(|left, right| {
            let left = &self.records[left];
            let right = &self.records[right];
            let left_total = u64::from(left.spec.prompt_tokens) + u64::from(left.spec.max_tokens);
            let right_total =
                u64::from(right.spec.prompt_tokens) + u64::from(right.spec.max_tokens);
            let key = match self.config.policy {
                SchedulerPolicy::Fifo => (0u64, 0u64),
                SchedulerPolicy::Priority => (
                    u64::from(u32::MAX - self.effective_priority(left, now_ms)),
                    0,
                ),
                SchedulerPolicy::FairShare => (
                    self.served(left.spec.priority),
                    u64::from(u32::MAX - self.effective_priority(left, now_ms)),
                ),
                SchedulerPolicy::ShortestFirst | SchedulerPolicy::Latency => (left_total, 0),
                SchedulerPolicy::Deadline => (
                    left.deadline_at_ms.unwrap_or(u64::MAX),
                    u64::from(u32::MAX - self.effective_priority(left, now_ms)),
                ),
                SchedulerPolicy::Throughput => (
                    u64::from(left.spec.prompt_tokens),
                    u64::from(u32::MAX - left.spec.max_tokens),
                ),
                SchedulerPolicy::Balanced => (
                    u64::from(u32::MAX - self.effective_priority(left, now_ms)),
                    left_total,
                ),
            };
            let other_key = match self.config.policy {
                SchedulerPolicy::Fifo => (0u64, 0u64),
                SchedulerPolicy::Priority => (
                    u64::from(u32::MAX - self.effective_priority(right, now_ms)),
                    0,
                ),
                SchedulerPolicy::FairShare => (
                    self.served(right.spec.priority),
                    u64::from(u32::MAX - self.effective_priority(right, now_ms)),
                ),
                SchedulerPolicy::ShortestFirst | SchedulerPolicy::Latency => (right_total, 0),
                SchedulerPolicy::Deadline => (
                    right.deadline_at_ms.unwrap_or(u64::MAX),
                    u64::from(u32::MAX - self.effective_priority(right, now_ms)),
                ),
                SchedulerPolicy::Throughput => (
                    u64::from(right.spec.prompt_tokens),
                    u64::from(u32::MAX - right.spec.max_tokens),
                ),
                SchedulerPolicy::Balanced => (
                    u64::from(u32::MAX - self.effective_priority(right, now_ms)),
                    right_total,
                ),
            };
            key.cmp(&other_key)
                .then_with(|| left.submitted_at_ms.cmp(&right.submitted_at_ms))
                .then_with(|| left.spec.request_id.cmp(&right.spec.request_id))
        });
        ids
    }

    pub fn form_batch(&mut self, now_ms: u64, admission: &mut DualAdmission) -> Option<BatchPlan> {
        let max_requests = self.config.max_batch_requests;
        let max_prompt_tokens = self.config.max_batch_tokens;
        self.form_batch_with_limits(now_ms, admission, max_requests, max_prompt_tokens)
    }

    /// Admit only as many queued requests as the continuous runtime has free
    /// sequence slots and prompt-token budget for. Existing active requests
    /// stay untouched.
    pub fn form_continuous_admission(
        &mut self,
        now_ms: u64,
        admission: &mut DualAdmission,
        max_requests: usize,
        max_prompt_tokens: u32,
    ) -> Option<BatchPlan> {
        self.form_batch_with_limits(
            now_ms,
            admission,
            max_requests.min(self.config.max_batch_requests),
            max_prompt_tokens.min(self.config.max_batch_tokens),
        )
    }

    fn form_batch_with_limits(
        &mut self,
        now_ms: u64,
        admission: &mut DualAdmission,
        max_requests: usize,
        max_prompt_tokens: u32,
    ) -> Option<BatchPlan> {
        if max_requests == 0 || max_prompt_tokens == 0 {
            return None;
        }
        self.expire(now_ms);
        let candidates = self.ordered_candidates(now_ms);
        let mut selected = Vec::new();
        let mut deferred = Vec::new();
        let mut prompt_tokens = 0u32;
        for id in candidates {
            if selected.len() >= max_requests {
                deferred.push(format!("batch request limit reached before request {id}"));
                break;
            }
            let prompt = self.records[&id].spec.prompt_tokens;
            if prompt > max_prompt_tokens {
                if let Some(record) = self.records.get_mut(&id) {
                    let reason = format!(
                        "prompt {} tokens exceeds scheduler batch limit {}",
                        prompt, max_prompt_tokens
                    );
                    let _ = transition(
                        record,
                        RequestState::Failed,
                        now_ms,
                        Some(reason.clone()),
                    );
                    record.error = Some(reason.clone());
                    record.completed_at_ms = Some(now_ms);
                    deferred.push(reason);
                }
                continue;
            }
            let record = &self.records[&id];
            if !selected.is_empty()
                && prompt_tokens.saturating_add(prompt) > max_prompt_tokens
            {
                deferred.push(format!(
                    "request {id} would exceed batch token limit {max_prompt_tokens}"
                ));
                continue;
            }
            let decision = admission.try_admit(
                record.spec.estimated_host_bytes,
                record.spec.estimated_vram_bytes,
                1,
            );
            if !decision.admitted {
                deferred.push(format!(
                    "request {id} deferred by admission: {}",
                    decision.reasons.join("; ")
                ));
                continue;
            }
            selected.push(record.spec.clone());
            prompt_tokens = prompt_tokens.saturating_add(prompt);
        }
        if selected.is_empty() {
            return None;
        }
        let batch_id = self.next_batch_id;
        self.next_batch_id = self.next_batch_id.saturating_add(1);
        let mut explanation = vec![format!(
            "policy {} selected {} request(s) within {} prompt tokens",
            self.config.policy.label(),
            selected.len(),
            prompt_tokens
        )];
        for spec in &selected {
            let record = self
                .records
                .get_mut(&spec.request_id)
                .expect("selected record");
            let _ = transition(
                record,
                if record.state == RequestState::Queued {
                    RequestState::Selected
                } else {
                    RequestState::Selected
                },
                now_ms,
                None,
            );
            record.selected_at_ms = Some(now_ms);
            record.batch_id = Some(batch_id);
            record.reserved = true;
            let _ = transition(record, RequestState::Preparing, now_ms, None);
            *self
                .served_by_priority
                .entry(record.spec.priority)
                .or_insert(0) += 1;
            explanation.push(format!(
                "request {} priority={} waited={}ms tokens={}+{}",
                spec.request_id,
                spec.priority,
                record.queue_wait_ms(now_ms),
                spec.prompt_tokens,
                spec.max_tokens
            ));
        }
        Some(BatchPlan {
            batch_id,
            prompt_tokens,
            requested_output_tokens: selected
                .iter()
                .map(|spec| spec.max_tokens)
                .fold(0u32, u32::saturating_add),
            policy: self.config.policy,
            requests: selected,
            explanation,
            deferred,
        })
    }

    /// Commit a formed batch to native execution. Cancellation is safe before
    /// this call; after it, the synchronous executor cannot be interrupted.
    pub fn start_batch(&mut self, plan: &BatchPlan, now_ms: u64) -> Result<(), String> {
        for spec in &plan.requests {
            let record = self
                .records
                .get_mut(&spec.request_id)
                .ok_or_else(|| format!("batch request {} disappeared", spec.request_id))?;
            if record.state != RequestState::Preparing {
                return Err(format!(
                    "request {} is not preparing ({:?})",
                    spec.request_id, record.state
                ));
            }
            transition(record, RequestState::Prefilling, now_ms, None)?;
            record.prefill_started_ms = Some(now_ms);
        }
        Ok(())
    }

    pub fn mark_decoding(&mut self, request_id: u64, now_ms: u64) {
        if let Some(record) = self.records.get_mut(&request_id) {
            let _ = transition(record, RequestState::Decoding, now_ms, None);
        }
    }

    /// Complete exactly one request inside a continuous session, leaving all
    /// other active requests untouched. Terminal records are immutable.
    pub fn complete_request(
        &mut self,
        outcome: &BatchOutcome,
        now_ms: u64,
        admission: &mut DualAdmission,
    ) -> bool {
        let Some(record) = self.records.get_mut(&outcome.request_id) else {
            return false;
        };
        if record.state.terminal() {
            return false;
        }
        let host = record.spec.estimated_host_bytes;
        let vram = record.spec.estimated_vram_bytes;
        if let Some(error) = &outcome.error {
            if transition(record, RequestState::Failed, now_ms, Some(error.clone())).is_err() {
                return false;
            }
            record.error = Some(error.clone());
        } else {
            record.output_tokens = outcome.tokens.clone();
            record.output_text = outcome.text.clone();
            record.stop_reason = outcome.stop_reason.clone();
            record.first_token_ms = outcome
                .first_token_ms
                .map(|first| spec_first_token_at(record, first));
            if transition(
                record,
                RequestState::Completed,
                now_ms,
                outcome.stop_reason.clone(),
            )
            .is_err()
            {
                return false;
            }
        }
        record.completed_at_ms = Some(now_ms);
        if record.reserved {
            record.reserved = false;
            admission.release(host, vram, 1);
        }
        true
    }

    /// Cancel a queued or active request at a safe scheduler boundary. Native
    /// sequence removal is the caller's responsibility; this only owns logical
    /// state and admission accounting.
    pub fn cancel_active(
        &mut self,
        id: u64,
        now_ms: u64,
        reason: &str,
        admission: &mut DualAdmission,
    ) -> bool {
        let Some(record) = self.records.get_mut(&id) else {
            return false;
        };
        if record.state.terminal() {
            return false;
        }
        let host = record.spec.estimated_host_bytes;
        let vram = record.spec.estimated_vram_bytes;
        if transition(record, RequestState::Cancelled, now_ms, Some(reason.to_string())).is_err() {
            return false;
        }
        record.completed_at_ms = Some(now_ms);
        record.error = Some(reason.to_string());
        if record.reserved {
            record.reserved = false;
            admission.release(host, vram, 1);
        }
        true
    }

    /// Fail exactly one active request, leaving siblings untouched.
    pub fn fail_active(
        &mut self,
        id: u64,
        now_ms: u64,
        reason: &str,
        admission: &mut DualAdmission,
    ) -> bool {
        let Some(record) = self.records.get_mut(&id) else {
            return false;
        };
        if record.state.terminal() {
            return false;
        }
        let host = record.spec.estimated_host_bytes;
        let vram = record.spec.estimated_vram_bytes;
        if transition(record, RequestState::Failed, now_ms, Some(reason.to_string())).is_err() {
            return false;
        }
        record.completed_at_ms = Some(now_ms);
        record.error = Some(reason.to_string());
        if record.reserved {
            record.reserved = false;
            admission.release(host, vram, 1);
        }
        true
    }

    pub fn active_request_ids(&self) -> Vec<u64> {
        self.records
            .values()
            .filter(|record| {
                matches!(
                    record.state,
                    RequestState::Preparing
                        | RequestState::Prefilling
                        | RequestState::Decoding
                )
            })
            .map(|record| record.spec.request_id)
            .collect()
    }

    pub fn complete_batch(
        &mut self,
        plan: &BatchPlan,
        outcomes: &[BatchOutcome],
        now_ms: u64,
        admission: &mut DualAdmission,
    ) {
        for spec in &plan.requests {
            let outcome = outcomes
                .iter()
                .find(|outcome| outcome.request_id == spec.request_id);
            if let Some(record) = self.records.get_mut(&spec.request_id) {
                if record.state.terminal() {
                    // A duplicate completion must not overwrite a terminal outcome.
                } else if let Some(outcome) = outcome {
                    if let Some(error) = &outcome.error {
                        let _ =
                            transition(record, RequestState::Failed, now_ms, Some(error.clone()));
                        record.error = Some(error.clone());
                    } else {
                        record.output_tokens = outcome.tokens.clone();
                        record.output_text = outcome.text.clone();
                        record.stop_reason = outcome.stop_reason.clone();
                        record.first_token_ms = outcome
                            .first_token_ms
                            .map(|first| spec_first_token_at(record, first));
                        let _ = transition(
                            record,
                            RequestState::Completed,
                            now_ms,
                            outcome.stop_reason.clone(),
                        );
                    }
                    record.completed_at_ms = Some(now_ms);
                } else {
                    let _ = transition(
                        record,
                        RequestState::Failed,
                        now_ms,
                        Some("batch returned no outcome".to_string()),
                    );
                    record.error = Some("batch returned no outcome".to_string());
                    record.completed_at_ms = Some(now_ms);
                }
            }
            if self
                .records
                .get(&spec.request_id)
                .map(|record| record.reserved)
                .unwrap_or(false)
            {
                if let Some(record) = self.records.get_mut(&spec.request_id) {
                    record.reserved = false;
                }
                admission.release(spec.estimated_host_bytes, spec.estimated_vram_bytes, 1);
            }
        }
    }
}

fn spec_first_token_at(record: &RequestRecord, relative_ms: u64) -> u64 {
    record.submitted_at_ms.saturating_add(relative_ms)
}

fn transition(
    record: &mut RequestRecord,
    next: RequestState,
    now_ms: u64,
    reason: Option<String>,
) -> Result<(), String> {
    if record.state == next && next == RequestState::Decoding {
        return Ok(());
    }
    if !record.state.can_transition_to(next) {
        return Err(format!(
            "invalid scheduler transition {:?} -> {:?}",
            record.state, next
        ));
    }
    record.state = next;
    record.history.push(StateChange {
        state: next,
        at_ms: now_ms,
        reason,
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(id: u64, prompt_tokens: u32, max_tokens: u32, priority: u8) -> RequestSpec {
        RequestSpec {
            request_id: id,
            prompt: format!("prompt-{id}"),
            prompt_tokens,
            max_tokens,
            priority,
            deadline_ms: None,
            sampling: SamplingSpec::greedy(id),
            stop_tokens: Vec::new(),
            estimated_host_bytes: 1024,
            estimated_vram_bytes: 0,
        }
    }

    fn budget() -> DualAdmission {
        DualAdmission::new(
            DualBudgetLimits::new(Some(64 * 1024), Some(64 * 1024)).with_headroom(1024, 1024),
        )
    }

    #[test]
    fn state_machine_rejects_invalid_transitions() {
        assert!(RequestState::Created.can_transition_to(RequestState::Validated));
        assert!(!RequestState::Completed.can_transition_to(RequestState::Queued));
        assert!(!RequestState::Created.can_transition_to(RequestState::Decoding));
    }

    #[test]
    fn fifo_and_priority_order_are_deterministic() {
        let mut fifo = Scheduler::new(SchedulerConfig {
            policy: SchedulerPolicy::Fifo,
            max_batch_requests: 2,
            ..SchedulerConfig::default()
        })
        .unwrap();
        for id in 1..=3 {
            fifo.submit(spec(id, 10, 4, 0), 0).unwrap();
        }
        let plan = fifo.form_batch(0, &mut budget()).unwrap();
        assert_eq!(
            plan.requests
                .iter()
                .map(|s| s.request_id)
                .collect::<Vec<_>>(),
            vec![1, 2]
        );

        let mut priority = Scheduler::new(SchedulerConfig {
            policy: SchedulerPolicy::Priority,
            max_batch_requests: 2,
            ..SchedulerConfig::default()
        })
        .unwrap();
        priority.submit(spec(1, 10, 4, 1), 0).unwrap();
        priority.submit(spec(2, 10, 4, 9), 0).unwrap();
        priority.submit(spec(3, 10, 4, 5), 0).unwrap();
        let plan = priority.form_batch(0, &mut budget()).unwrap();
        assert_eq!(
            plan.requests
                .iter()
                .map(|s| s.request_id)
                .collect::<Vec<_>>(),
            vec![2, 3]
        );
    }

    #[test]
    fn aging_prevents_priority_starvation() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            policy: SchedulerPolicy::Priority,
            max_batch_requests: 1,
            aging_ms: 10,
            max_aging_bonus: 10,
            ..SchedulerConfig::default()
        })
        .unwrap();
        scheduler.submit(spec(1, 10, 4, 0), 0).unwrap();
        scheduler.submit(spec(2, 10, 4, 9), 0).unwrap();
        let plan = scheduler.form_batch(0, &mut budget()).unwrap();
        assert_eq!(plan.requests[0].request_id, 2);
        // Second request remains queued; after aging the low priority wins.
        let mut fresh_budget = budget();
        scheduler.complete_batch(
            &plan,
            &[BatchOutcome {
                request_id: 2,
                tokens: vec![1],
                text: None,
                stop_reason: Some("length".to_string()),
                error: None,
                first_token_ms: Some(1),
            }],
            0,
            &mut fresh_budget,
        );
        let plan = scheduler.form_batch(100, &mut budget()).unwrap();
        assert_eq!(plan.requests[0].request_id, 1);
    }

    #[test]
    fn admission_checks_host_and_vram_independently() {
        let mut admission =
            DualAdmission::new(DualBudgetLimits::new(Some(2048), Some(1024)).with_headroom(0, 0));
        assert!(admission.try_admit(1024, 512, 1).admitted);
        assert!(!admission.try_admit(1025, 0, 1).admitted);
        assert!(!admission.try_admit(0, 513, 1).admitted);
        admission.release(1024, 512, 1);
        assert!(admission.try_admit(1024, 1024, 1).admitted);
    }

    #[test]
    fn admission_overflow_is_rejected() {
        let mut admission = DualAdmission::new(
            DualBudgetLimits::new(Some(u64::MAX), Some(u64::MAX)).with_headroom(0, 0),
        );
        let decision = admission.try_admit(u64::MAX, u64::MAX, 1);
        assert!(decision.admitted);
        let overflow = admission.try_admit(1, 0, 1);
        assert!(!overflow.admitted);
        assert!(overflow
            .reasons
            .iter()
            .any(|reason| reason.contains("overflow")));
    }

    #[test]
    fn expiration_and_cancellation_are_isolated() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default()).unwrap();
        let mut one = spec(1, 10, 4, 0);
        one.deadline_ms = Some(5);
        scheduler.submit(one, 0).unwrap();
        scheduler.submit(spec(2, 10, 4, 0), 0).unwrap();
        assert_eq!(scheduler.expire(10), vec![1]);
        assert!(scheduler.cancel(2, 11, "user cancelled"));
        assert_eq!(scheduler.record(2).unwrap().state, RequestState::Cancelled);
    }

    #[test]
    fn cancellation_after_selection_releases_reservation() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default()).unwrap();
        scheduler.submit(spec(1, 10, 4, 0), 0).unwrap();
        let mut admission = budget();
        let _plan = scheduler.form_batch(0, &mut admission).unwrap();
        assert_eq!(admission.snapshot().active_sequences, 1);
        assert!(!scheduler.cancel(1, 1, "queued-only cancel"));
        assert!(scheduler.cancel_with_admission(1, 1, "cancel admitted", &mut admission));
        assert_eq!(scheduler.record(1).unwrap().state, RequestState::Cancelled);
        assert_eq!(admission.snapshot().active_sequences, 0);
        assert_eq!(admission.snapshot().host_reserved_bytes, 0);
    }

    #[test]
    fn cancellation_is_refused_after_native_execution_starts() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default()).unwrap();
        scheduler.submit(spec(1, 10, 4, 0), 0).unwrap();
        let mut admission = budget();
        let plan = scheduler.form_batch(0, &mut admission).unwrap();
        scheduler.start_batch(&plan, 1).unwrap();
        assert_eq!(scheduler.record(1).unwrap().state, RequestState::Prefilling);
        assert!(!scheduler.cancel_with_admission(1, 2, "too late", &mut admission));
        scheduler.complete_batch(
            &plan,
            &[BatchOutcome {
                request_id: 1,
                tokens: vec![1],
                text: None,
                stop_reason: Some("length".to_string()),
                error: None,
                first_token_ms: Some(1),
            }],
            3,
            &mut admission,
        );
        assert_eq!(scheduler.record(1).unwrap().state, RequestState::Completed);
        assert_eq!(admission.snapshot().active_sequences, 0);
    }

    #[test]
    fn batch_completion_isolates_partial_failure() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_requests: 2,
            ..SchedulerConfig::default()
        })
        .unwrap();
        scheduler.submit(spec(1, 10, 4, 0), 0).unwrap();
        scheduler.submit(spec(2, 10, 4, 0), 0).unwrap();
        let mut admission = budget();
        let plan = scheduler.form_batch(0, &mut admission).unwrap();
        scheduler.complete_batch(
            &plan,
            &[
                BatchOutcome {
                    request_id: 1,
                    tokens: vec![1, 2],
                    text: Some("ok".to_string()),
                    stop_reason: Some("length".to_string()),
                    error: None,
                    first_token_ms: Some(2),
                },
                BatchOutcome {
                    request_id: 2,
                    tokens: Vec::new(),
                    text: None,
                    stop_reason: None,
                    error: Some("decode failed".to_string()),
                    first_token_ms: None,
                },
            ],
            10,
            &mut admission,
        );
        assert_eq!(scheduler.record(1).unwrap().state, RequestState::Completed);
        assert_eq!(scheduler.record(2).unwrap().state, RequestState::Failed);
        assert_eq!(admission.snapshot().active_sequences, 0);
        assert_eq!(admission.snapshot().host_reserved_bytes, 0);
    }

    #[test]
    fn rejected_requests_are_visible_without_admission() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default()).unwrap();
        let mut admission = budget();
        scheduler
            .reject(spec(1, 10, 4, 0), 0, "context too small")
            .unwrap();
        assert_eq!(scheduler.record(1).unwrap().state, RequestState::Failed);
        assert!(scheduler.form_batch(0, &mut admission).is_none());
        assert_eq!(admission.snapshot().active_sequences, 0);
    }

    #[test]
    fn oversized_prompt_fails_explicitly_instead_of_blocking_queue() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_tokens: 8,
            ..SchedulerConfig::default()
        })
        .unwrap();
        scheduler.submit(spec(1, 9, 4, 0), 0).unwrap();
        let plan = scheduler.form_batch(0, &mut budget());
        assert!(plan.is_none());
        let record = scheduler.record(1).unwrap();
        assert_eq!(record.state, RequestState::Failed);
        assert!(record.error.as_deref().unwrap().contains("batch limit"));
    }

    #[test]
    fn fair_share_alternates_priority_classes() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            policy: SchedulerPolicy::FairShare,
            max_batch_requests: 1,
            ..SchedulerConfig::default()
        })
        .unwrap();
        for id in 1..=3 {
            scheduler.submit(spec(id, 10, 4, 10), 0).unwrap();
        }
        for id in 4..=6 {
            scheduler.submit(spec(id, 10, 4, 0), 0).unwrap();
        }
        let mut order = Vec::new();
        for tick in 0..6 {
            let mut admission = budget();
            let plan = scheduler.form_batch(tick, &mut admission).unwrap();
            let id = plan.requests[0].request_id;
            order.push(id);
            scheduler.complete_batch(
                &plan,
                &[BatchOutcome {
                    request_id: id,
                    tokens: vec![1],
                    text: None,
                    stop_reason: Some("length".to_string()),
                    error: None,
                    first_token_ms: Some(1),
                }],
                tick,
                &mut admission,
            );
        }
        let high = order.iter().filter(|id| **id <= 3).count();
        let low = order.iter().filter(|id| **id >= 4).count();
        assert_eq!(high, 3);
        assert_eq!(low, 3);
        assert_eq!(order, vec![1, 4, 2, 5, 3, 6]);
    }

    #[test]
    fn deadline_policy_orders_earliest_deadline_first() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            policy: SchedulerPolicy::Deadline,
            max_batch_requests: 1,
            ..SchedulerConfig::default()
        })
        .unwrap();
        let mut late = spec(1, 10, 4, 0);
        late.deadline_ms = Some(100);
        let mut early = spec(2, 10, 4, 0);
        early.deadline_ms = Some(10);
        scheduler.submit(late, 0).unwrap();
        scheduler.submit(early, 0).unwrap();
        let plan = scheduler.form_batch(0, &mut budget()).unwrap();
        assert_eq!(plan.requests[0].request_id, 2);
    }

    #[test]
    fn throughput_and_latency_order_short_work_first() {
        for policy in [SchedulerPolicy::Throughput, SchedulerPolicy::Latency] {
            let mut scheduler = Scheduler::new(SchedulerConfig {
                policy,
                max_batch_requests: 1,
                ..SchedulerConfig::default()
            })
            .unwrap();
            scheduler.submit(spec(1, 100, 8, 0), 0).unwrap();
            scheduler.submit(spec(2, 10, 2, 0), 0).unwrap();
            let plan = scheduler.form_batch(0, &mut budget()).unwrap();
            assert_eq!(plan.requests[0].request_id, 2);
        }
    }

    #[test]
    fn invalid_request_does_not_block_valid_requests() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default()).unwrap();
        let mut invalid = spec(1, 10, 4, 0);
        invalid.prompt.clear();
        scheduler
            .reject_unvalidated(invalid, 0, "prompt must not be empty")
            .unwrap();
        scheduler.submit(spec(2, 10, 4, 0), 0).unwrap();
        let plan = scheduler.form_batch(0, &mut budget()).unwrap();
        assert_eq!(plan.requests[0].request_id, 2);
        assert_eq!(scheduler.record(1).unwrap().state, RequestState::Failed);
    }

    #[test]
    fn duplicate_completion_does_not_overwrite_terminal_state() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default()).unwrap();
        scheduler.submit(spec(1, 10, 4, 0), 0).unwrap();
        let mut admission = budget();
        let plan = scheduler.form_batch(0, &mut admission).unwrap();
        scheduler.start_batch(&plan, 1).unwrap();
        let first = [BatchOutcome {
            request_id: 1,
            tokens: vec![1, 2],
            text: Some("first".to_string()),
            stop_reason: Some("length".to_string()),
            error: None,
            first_token_ms: Some(1),
        }];
        scheduler.complete_batch(&plan, &first, 2, &mut admission);
        let second = [BatchOutcome {
            request_id: 1,
            tokens: vec![9, 9, 9],
            text: Some("second".to_string()),
            stop_reason: Some("eos".to_string()),
            error: None,
            first_token_ms: Some(1),
        }];
        scheduler.complete_batch(&plan, &second, 3, &mut admission);
        let record = scheduler.record(1).unwrap();
        assert_eq!(record.output_tokens, vec![1, 2]);
        assert_eq!(record.output_text.as_deref(), Some("first"));
        assert_eq!(record.completed_at_ms, Some(2));
        assert_eq!(admission.snapshot().active_sequences, 0);
    }

    #[test]
    fn queue_is_bounded() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_queue: 1,
            ..SchedulerConfig::default()
        })
        .unwrap();
        scheduler.submit(spec(1, 10, 4, 0), 0).unwrap();
        assert!(scheduler.submit(spec(2, 10, 4, 0), 0).is_err());
    }
}
