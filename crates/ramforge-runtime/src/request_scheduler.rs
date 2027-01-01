//! Bounded scheduling and lifecycle state for queued single-context requests.
//!
//! The scheduler owns only logical queue state, admission, deadlines, request
//! identity and deterministic selection. Execution remains on the existing
//! `InferenceService::generate_bounded` / `ExecutionSession::execute_bounded`
//! paths so budgets, guards and provider ownership are not duplicated.
//!
//! N7.0 adds resource-aware admission and selection. The scheduler does not
//! allocate or own native memory and does not create a second physical budget:
//! it consumes snapshots of RAMforge's existing host/device availability and
//! records one logical reservation envelope on each request record. Outstanding
//! reservation totals are always derived from those records, so there is a
//! single source of truth for release and diagnostics.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::bounded_generation::{
    capture_generation_guard_snapshot, BoundedGenerationReport, BoundedGenerationRequest,
    GenerationResourceLimits,
};
use crate::execution_session::{SessionRequestRecord, SessionRequestRejection};
use crate::runtime_intel::resource_model::MemoryDomain;

pub const REQUEST_SCHEDULER_SCHEMA_VERSION: u32 = 1;
pub const SCHEDULER_RESOURCE_SCHEMA_VERSION: u32 = 1;
pub const DEFAULT_SCHEDULER_MAX_QUEUE: usize = 16;
pub const DEFAULT_SCHEDULER_MAX_HISTORY: usize = 64;
pub const MAX_SCHEDULER_MAX_QUEUE: usize = 4096;
pub const MAX_SCHEDULER_MAX_HISTORY: usize = 4096;
pub const MAX_SCHEDULER_FAIRNESS_KEY_BYTES: usize = 64;
pub const DEFAULT_SCHEDULER_RESOURCE_OBSERVATION_MAX_AGE_MS: u64 = 5_000;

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
pub struct RequestSchedulerResourcePolicy {
    /// Resource-aware admission is enabled by default. The legacy
    /// `submit_at`/`select_next` API remains the resource-unaware compatibility
    /// path used by existing callers and N5 unit tests.
    pub enabled: bool,
    /// Queue requests that do not fit current availability as
    /// `waiting_for_resources` instead of rejecting them immediately. A
    /// request larger than known total usable capacity is still rejected.
    pub allow_deferred_admission: bool,
    /// A resource observation older than this is rejected fail-closed.
    pub max_observation_age_ms: u64,
}

impl Default for RequestSchedulerResourcePolicy {
    fn default() -> Self {
        Self {
            enabled: true,
            allow_deferred_admission: true,
            max_observation_age_ms: DEFAULT_SCHEDULER_RESOURCE_OBSERVATION_MAX_AGE_MS,
        }
    }
}

impl RequestSchedulerResourcePolicy {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_observation_age_ms == 0 {
            return Err(
                "scheduler resource max_observation_age_ms must be greater than zero".to_string(),
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestSchedulerConfig {
    pub policy: RequestSchedulerPolicy,
    pub max_queue: usize,
    pub max_history: usize,
    #[serde(default)]
    pub resource: RequestSchedulerResourcePolicy,
}

impl Default for RequestSchedulerConfig {
    fn default() -> Self {
        Self {
            policy: RequestSchedulerPolicy::FairShare,
            max_queue: DEFAULT_SCHEDULER_MAX_QUEUE,
            max_history: DEFAULT_SCHEDULER_MAX_HISTORY,
            resource: RequestSchedulerResourcePolicy::default(),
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
        self.resource.validate()?;
        Ok(())
    }
}

/// One observed RAMforge resource domain. Host and device capacity are kept
/// separate; bytes are never moved between them by this module.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerResourceDomainObservation {
    pub domain: MemoryDomain,
    pub capacity_bytes: Option<u64>,
    pub used_bytes: Option<u64>,
    /// Availability observed from the existing runtime authority (OS host
    /// availability or native/device admission residual). Never fabricated.
    pub available_bytes: Option<u64>,
    /// Safety/guard floor that must remain free in this domain.
    pub floor_bytes: u64,
    pub source: String,
    #[serde(default)]
    pub notes: Vec<String>,
}

impl SchedulerResourceDomainObservation {
    fn validate(&self, host: bool) -> Result<(), String> {
        match (&self.domain, host) {
            (MemoryDomain::Host, true) => {}
            (MemoryDomain::Device(id), false) if !id.trim().is_empty() => {}
            _ => {
                return Err(if host {
                    "scheduler host resource observation must use domain host".to_string()
                } else {
                    "scheduler device resource observation must use a non-empty device domain"
                        .to_string()
                })
            }
        }
        if let (Some(capacity), Some(available)) = (self.capacity_bytes, self.available_bytes) {
            if available > capacity {
                return Err(format!(
                    "scheduler {} available_bytes {available} exceeds capacity_bytes {capacity}",
                    self.domain.label()
                ));
            }
        }
        if let (Some(capacity), Some(used)) = (self.capacity_bytes, self.used_bytes) {
            if used > capacity {
                return Err(format!(
                    "scheduler {} used_bytes {used} exceeds capacity_bytes {capacity}",
                    self.domain.label()
                ));
            }
        }
        Ok(())
    }
}

/// Point-in-time resource observation consumed by scheduler admission and
/// scheduling. It carries no ownership or native allocation authority.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerResourceObservation {
    pub schema_version: u32,
    pub observed_at_ms: u64,
    pub host: SchedulerResourceDomainObservation,
    pub device: Option<SchedulerResourceDomainObservation>,
    #[serde(default)]
    pub host_anonymous_used_bytes: Option<u64>,
    #[serde(default)]
    pub host_file_backed_used_bytes: Option<u64>,
    #[serde(default)]
    pub notes: Vec<String>,
}

impl SchedulerResourceObservation {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != SCHEDULER_RESOURCE_SCHEMA_VERSION {
            return Err(format!(
                "unsupported scheduler resource observation schema {}",
                self.schema_version
            ));
        }
        self.host.validate(true)?;
        if let Some(device) = self.device.as_ref() {
            device.validate(false)?;
        }
        Ok(())
    }
}

/// Copied service-side facts used to observe resources and derive a request's
/// declared reservation envelope without borrowing the service/context while a
/// scheduled request is executing.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SchedulerResourceContext {
    pub host_floor_bytes: u64,
    pub bounded_cpu_anonymous_cap_bytes: Option<u64>,
    pub bounded_cpu_min_host_available_bytes: Option<u64>,
    pub device: Option<SchedulerResourceDeviceContext>,
    pub source_notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerResourceDeviceContext {
    pub domain: MemoryDomain,
    pub capacity_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
    pub floor_bytes: u64,
    pub source: String,
    #[serde(default)]
    pub notes: Vec<String>,
}

impl SchedulerResourceContext {
    /// Capture a fresh host observation from `/proc/meminfo` plus the copied
    /// service/device facts. The device value is intentionally limited to the
    /// source recorded in `device.source`; it never claims a live external GPU
    /// probe when one was not performed.
    pub fn observe(&self, observed_at_ms: u64) -> SchedulerResourceObservation {
        let snapshot = capture_generation_guard_snapshot();
        let used_bytes = snapshot
            .host_mem_total_bytes
            .zip(snapshot.host_mem_available_bytes)
            .map(|(total, available)| total.saturating_sub(available));
        let host = SchedulerResourceDomainObservation {
            domain: MemoryDomain::Host,
            capacity_bytes: snapshot.host_mem_total_bytes,
            used_bytes,
            available_bytes: snapshot.host_mem_available_bytes,
            floor_bytes: self.host_floor_bytes,
            source: "live /proc/meminfo snapshot plus existing bounded-CPU host guard floor"
                .to_string(),
            notes: vec![
                "host available bytes are an observation, not a native allocation guarantee"
                    .to_string(),
                "process anonymous and file-backed usage are observed separately for absolute request caps"
                    .to_string(),
            ],
        };
        let device = self
            .device
            .as_ref()
            .map(|device| SchedulerResourceDomainObservation {
                domain: device.domain.clone(),
                capacity_bytes: device.capacity_bytes,
                used_bytes: device
                    .capacity_bytes
                    .zip(device.available_bytes)
                    .map(|(capacity, available)| capacity.saturating_sub(available)),
                available_bytes: device.available_bytes,
                floor_bytes: device.floor_bytes,
                source: device.source.clone(),
                notes: device.notes.clone(),
            });
        SchedulerResourceObservation {
            schema_version: SCHEDULER_RESOURCE_SCHEMA_VERSION,
            observed_at_ms,
            host,
            device,
            host_anonymous_used_bytes: snapshot.anonymous_footprint_bytes(),
            host_file_backed_used_bytes: snapshot.process_rss_file_bytes,
            notes: self.source_notes.clone(),
        }
    }

    /// Compute the request's reservation demand from its existing
    /// `GenerationResourceLimits` plus the service's effective bounded-CPU
    /// limits. No hidden coefficient is invented: only request-declared bounds
    /// and existing policy bounds produce reserved bytes.
    pub fn demand_for(
        &self,
        request: &BoundedGenerationRequest,
        observation: &SchedulerResourceObservation,
    ) -> RequestResourceDemand {
        let mut limits = request.resource_limits.clone();
        if let Some(cap) = self.bounded_cpu_anonymous_cap_bytes {
            limits.max_anonymous_bytes = Some(match limits.max_anonymous_bytes {
                Some(value) => value.min(cap),
                None => cap,
            });
        }
        if let Some(floor) = self.bounded_cpu_min_host_available_bytes {
            limits.min_host_available_bytes = Some(match limits.min_host_available_bytes {
                Some(value) => value.max(floor),
                None => floor,
            });
        }
        RequestResourceDemand::from_limits(&limits, observation)
    }
}

/// Per-request reservation envelope. Bytes are the request's declared upper
/// bound derived from existing resource guards; they are not a native
/// allocation or a claim that the request will consume all of them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct RequestResourceDemand {
    #[serde(default)]
    pub host_anonymous_bytes: u64,
    #[serde(default)]
    pub host_file_backed_bytes: u64,
    #[serde(default)]
    pub device_bytes: u64,
    #[serde(default)]
    pub min_host_available_bytes: u64,
    #[serde(default)]
    pub source: String,
}

impl RequestResourceDemand {
    pub fn from_limits(
        limits: &GenerationResourceLimits,
        observation: &SchedulerResourceObservation,
    ) -> Self {
        let host_anonymous_bytes = match (
            limits.max_anonymous_growth_bytes,
            limits.max_anonymous_bytes,
            observation.host_anonymous_used_bytes,
        ) {
            (Some(growth), _, _) => growth,
            (None, Some(cap), Some(used)) => cap.saturating_sub(used),
            // An absolute cap with unavailable current usage is reserved in
            // full rather than silently treated as zero.
            (None, Some(cap), None) => cap,
            (None, None, _) => 0,
        };
        let host_file_backed_bytes = match (
            limits.max_file_backed_growth_bytes,
            limits.max_file_backed_resident_bytes,
            observation.host_file_backed_used_bytes,
        ) {
            (Some(growth), _, _) => growth,
            (None, Some(cap), Some(used)) => cap.saturating_sub(used),
            (None, Some(cap), None) => cap,
            (None, None, _) => 0,
        };
        let source = if limits.max_anonymous_growth_bytes.is_some()
            || limits.max_anonymous_bytes.is_some()
            || limits.max_file_backed_growth_bytes.is_some()
            || limits.max_file_backed_resident_bytes.is_some()
        {
            "request GenerationResourceLimits upper-bound envelope".to_string()
        } else {
            "no request byte-growth/absolute envelope declared; host guard floor still applies"
                .to_string()
        };
        Self {
            host_anonymous_bytes,
            host_file_backed_bytes,
            device_bytes: 0,
            min_host_available_bytes: limits.min_host_available_bytes.unwrap_or(0),
            source,
        }
    }

    pub fn host_bytes(&self) -> u64 {
        self.host_anonymous_bytes
            .saturating_add(self.host_file_backed_bytes)
    }

    pub fn with_device_bytes(mut self, device_bytes: u64) -> Self {
        self.device_bytes = device_bytes;
        self
    }

    pub fn is_zero(&self) -> bool {
        self.host_bytes() == 0 && self.device_bytes == 0 && self.min_host_available_bytes == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchedulerResourceReservationState {
    #[default]
    NotEvaluated,
    WaitingForResources,
    Reserved,
    Active,
    Released,
}

impl SchedulerResourceReservationState {
    pub fn label(self) -> &'static str {
        match self {
            Self::NotEvaluated => "not_evaluated",
            Self::WaitingForResources => "waiting_for_resources",
            Self::Reserved => "reserved",
            Self::Active => "active",
            Self::Released => "released",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchedulerResourceDecisionCode {
    AdmittedReserved,
    QueuedWaitingForResources,
    ReservedForCandidate,
    SelectionDeferredInsufficient,
    SelectionDeferredUnavailable,
    SelectionDeferredStaleObservation,
    SelectionDeferredReservationsExceedAvailability,
    SelectionDeferredNoReservableRequest,
    ReleasedOnTerminal,
}

impl SchedulerResourceDecisionCode {
    pub fn label(self) -> &'static str {
        match self {
            Self::AdmittedReserved => "admitted_reserved",
            Self::QueuedWaitingForResources => "queued_waiting_for_resources",
            Self::ReservedForCandidate => "reserved_for_candidate",
            Self::SelectionDeferredInsufficient => "selection_deferred_insufficient",
            Self::SelectionDeferredUnavailable => "selection_deferred_unavailable",
            Self::SelectionDeferredStaleObservation => "selection_deferred_stale_observation",
            Self::SelectionDeferredReservationsExceedAvailability => {
                "selection_deferred_reservations_exceed_availability"
            }
            Self::SelectionDeferredNoReservableRequest => {
                "selection_deferred_no_reservable_request"
            }
            Self::ReleasedOnTerminal => "released_on_terminal",
        }
    }
}

/// Explanation of one resource admission/selection/release decision. It is
/// diagnostic output, not a resource ledger.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerResourceDecision {
    pub at_ms: u64,
    pub code: SchedulerResourceDecisionCode,
    pub request_id: Option<u64>,
    pub host_available_bytes: Option<u64>,
    pub host_floor_bytes: u64,
    pub host_reserved_before_bytes: u64,
    pub host_reserved_after_bytes: Option<u64>,
    pub host_required_bytes: u64,
    pub device_available_bytes: Option<u64>,
    pub device_floor_bytes: u64,
    pub device_reserved_before_bytes: u64,
    pub device_reserved_after_bytes: Option<u64>,
    pub device_required_bytes: u64,
    pub observation_at_ms: Option<u64>,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduledRequestResource {
    #[serde(default)]
    pub demand: RequestResourceDemand,
    #[serde(default)]
    pub reservation_state: SchedulerResourceReservationState,
    #[serde(default)]
    pub reservation_acquired_at_ms: Option<u64>,
    #[serde(default)]
    pub reservation_released_at_ms: Option<u64>,
    #[serde(default)]
    pub reservation_observation_at_ms: Option<u64>,
    #[serde(default)]
    pub last_decision: Option<SchedulerResourceDecision>,
    #[serde(default)]
    pub deferred_attempts: u64,
    #[serde(default)]
    pub release_reason: Option<String>,
}

impl Default for ScheduledRequestResource {
    fn default() -> Self {
        Self {
            demand: RequestResourceDemand::default(),
            reservation_state: SchedulerResourceReservationState::NotEvaluated,
            reservation_acquired_at_ms: None,
            reservation_released_at_ms: None,
            reservation_observation_at_ms: None,
            last_decision: None,
            deferred_attempts: 0,
            release_reason: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SchedulerResourceCounters {
    pub observations_accepted: u64,
    pub observations_rejected_stale: u64,
    pub reservations_granted: u64,
    pub reservations_released: u64,
    pub deferred_admissions: u64,
    pub resource_admission_rejected: u64,
    pub selection_deferred: u64,
    pub candidates_skipped_insufficient: u64,
    pub host_bytes_reserved_total: u64,
    pub host_bytes_released_total: u64,
    pub device_bytes_reserved_total: u64,
    pub device_bytes_released_total: u64,
    pub peak_outstanding_host_bytes: u64,
    pub peak_outstanding_device_bytes: u64,
    pub terminal_reservations_released: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerResourceSummary {
    pub policy: RequestSchedulerResourcePolicy,
    pub last_observation: Option<SchedulerResourceObservation>,
    pub outstanding_host_anonymous_bytes: u64,
    pub outstanding_host_file_backed_bytes: u64,
    pub outstanding_host_bytes: u64,
    pub outstanding_device_bytes: u64,
    pub queued_reserved_host_bytes: u64,
    pub active_host_bytes: u64,
    pub queued_reserved_device_bytes: u64,
    pub active_device_bytes: u64,
    pub reserved_queued_requests: usize,
    pub active_reservations: usize,
    pub waiting_for_resources: usize,
    pub terminal_records_with_unreleased_reservation: usize,
    pub accounting_consistent: bool,
    pub last_decision: Option<SchedulerResourceDecision>,
    pub counters: SchedulerResourceCounters,
    pub notes: Vec<String>,
}

impl Default for SchedulerResourceSummary {
    fn default() -> Self {
        Self {
            policy: RequestSchedulerResourcePolicy::default(),
            last_observation: None,
            outstanding_host_anonymous_bytes: 0,
            outstanding_host_file_backed_bytes: 0,
            outstanding_host_bytes: 0,
            outstanding_device_bytes: 0,
            queued_reserved_host_bytes: 0,
            active_host_bytes: 0,
            queued_reserved_device_bytes: 0,
            active_device_bytes: 0,
            reserved_queued_requests: 0,
            active_reservations: 0,
            waiting_for_resources: 0,
            terminal_records_with_unreleased_reservation: 0,
            accounting_consistent: true,
            last_decision: None,
            counters: SchedulerResourceCounters::default(),
            notes: Vec::new(),
        }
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
    #[serde(default)]
    pub resource: ScheduledRequestResource,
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
    #[serde(default)]
    pub resource_state: SchedulerResourceReservationState,
    #[serde(default)]
    pub resource_waiting_for_resources: bool,
    #[serde(default)]
    pub resource_host_bytes: u64,
    #[serde(default)]
    pub resource_device_bytes: u64,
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
            resource_state: record.resource.reservation_state,
            resource_waiting_for_resources: record.resource.reservation_state
                == SchedulerResourceReservationState::WaitingForResources,
            resource_host_bytes: record.resource.demand.host_bytes(),
            resource_device_bytes: record.resource.demand.device_bytes,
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
    #[serde(default)]
    pub resource: SchedulerResourceSummary,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchedulerSubmitError {
    InvalidRequest(String),
    InvalidFairnessKey(String),
    QueueFull {
        max_queue: usize,
        queue_depth: usize,
    },
    ResourceObservationStale {
        age_ms: u64,
        max_age_ms: u64,
    },
    InvalidResourceObservation {
        detail: String,
    },
    ResourceUnavailable {
        detail: String,
    },
    ResourceCapacityExceeded {
        detail: String,
    },
    ResourceInsufficient {
        detail: String,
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
            Self::ResourceObservationStale {
                age_ms,
                max_age_ms,
            } => write!(
                formatter,
                "scheduler resource observation is stale: age {age_ms} ms exceeds maximum {max_age_ms} ms"
            ),
            Self::InvalidResourceObservation { detail } => {
                write!(formatter, "invalid scheduler resource observation: {detail}")
            }
            Self::ResourceUnavailable { detail } => {
                write!(formatter, "scheduler resource availability is unavailable: {detail}")
            }
            Self::ResourceCapacityExceeded { detail } => {
                write!(formatter, "scheduler request exceeds known resource capacity: {detail}")
            }
            Self::ResourceInsufficient { detail } => {
                write!(formatter, "scheduler resource capacity is insufficient: {detail}")
            }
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

#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum SchedulerSelectionOutcome {
    Idle,
    Selected {
        record: ScheduledRequestRecord,
        request: BoundedGenerationRequest,
    },
    ResourceDeferred(SchedulerResourceDecision),
}

#[derive(Debug, Clone, Copy, Default)]
struct ResourceTotals {
    outstanding_host_anonymous_bytes: u64,
    outstanding_host_file_backed_bytes: u64,
    outstanding_device_bytes: u64,
    queued_reserved_host_bytes: u64,
    active_host_bytes: u64,
    queued_reserved_device_bytes: u64,
    active_device_bytes: u64,
    host_floor_bytes: u64,
    reserved_queued_requests: usize,
    active_reservations: usize,
}

impl ResourceTotals {
    fn outstanding_host_bytes(&self) -> u64 {
        self.outstanding_host_anonymous_bytes
            .saturating_add(self.outstanding_host_file_backed_bytes)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ResourceEvaluation {
    Fits(SchedulerResourceDecision),
    Insufficient(SchedulerResourceDecision),
    Unavailable(SchedulerResourceDecision),
    Stale(SchedulerResourceDecision),
    ExceedsCapacity(SchedulerResourceDecision),
    InvalidObservation(SchedulerResourceDecision),
}

impl ResourceEvaluation {
    fn decision(self) -> SchedulerResourceDecision {
        match self {
            Self::Fits(decision)
            | Self::Insufficient(decision)
            | Self::Unavailable(decision)
            | Self::Stale(decision)
            | Self::ExceedsCapacity(decision)
            | Self::InvalidObservation(decision) => decision,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn resource_decision(
    code: SchedulerResourceDecisionCode,
    at_ms: u64,
    request_id: Option<u64>,
    observation: Option<&SchedulerResourceObservation>,
    totals: &ResourceTotals,
    host_required_bytes: u64,
    device_required_bytes: u64,
    host_reserved_after_bytes: Option<u64>,
    device_reserved_after_bytes: Option<u64>,
    detail: impl Into<String>,
) -> SchedulerResourceDecision {
    SchedulerResourceDecision {
        at_ms,
        code,
        request_id,
        host_available_bytes: observation.and_then(|obs| obs.host.available_bytes),
        host_floor_bytes: observation.map_or(0, |obs| obs.host.floor_bytes),
        host_reserved_before_bytes: totals.outstanding_host_bytes(),
        host_reserved_after_bytes,
        host_required_bytes,
        device_available_bytes: observation
            .and_then(|obs| obs.device.as_ref())
            .and_then(|device| device.available_bytes),
        device_floor_bytes: observation
            .and_then(|obs| obs.device.as_ref())
            .map_or(0, |device| device.floor_bytes),
        device_reserved_before_bytes: totals.outstanding_device_bytes,
        device_reserved_after_bytes,
        device_required_bytes,
        observation_at_ms: observation.map(|obs| obs.observed_at_ms),
        detail: detail.into(),
    }
}

#[allow(clippy::result_large_err)]
fn evaluate_observation_header(
    observation: &SchedulerResourceObservation,
    now_ms: u64,
    max_age_ms: u64,
    request_id: Option<u64>,
    totals: &ResourceTotals,
    host_required_bytes: u64,
    device_required_bytes: u64,
) -> Result<(), ResourceEvaluation> {
    let after_host = totals
        .outstanding_host_bytes()
        .saturating_add(host_required_bytes);
    let after_device = totals
        .outstanding_device_bytes
        .saturating_add(device_required_bytes);
    if let Err(detail) = observation.validate() {
        return Err(ResourceEvaluation::InvalidObservation(resource_decision(
            SchedulerResourceDecisionCode::SelectionDeferredUnavailable,
            now_ms,
            request_id,
            Some(observation),
            totals,
            host_required_bytes,
            device_required_bytes,
            Some(after_host),
            Some(after_device),
            detail,
        )));
    }
    if observation.observed_at_ms > now_ms {
        return Err(ResourceEvaluation::Stale(resource_decision(
            SchedulerResourceDecisionCode::SelectionDeferredStaleObservation,
            now_ms,
            request_id,
            Some(observation),
            totals,
            host_required_bytes,
            device_required_bytes,
            Some(after_host),
            Some(after_device),
            format!(
                "resource observation timestamp {} is ahead of scheduler clock {}",
                observation.observed_at_ms, now_ms
            ),
        )));
    }
    let age_ms = now_ms.saturating_sub(observation.observed_at_ms);
    if age_ms > max_age_ms {
        return Err(ResourceEvaluation::Stale(resource_decision(
            SchedulerResourceDecisionCode::SelectionDeferredStaleObservation,
            now_ms,
            request_id,
            Some(observation),
            totals,
            host_required_bytes,
            device_required_bytes,
            Some(after_host),
            Some(after_device),
            format!("resource observation age {age_ms} ms exceeds maximum {max_age_ms} ms"),
        )));
    }
    Ok(())
}

fn evaluate_resource_fit(
    demand: &RequestResourceDemand,
    observation: &SchedulerResourceObservation,
    totals: &ResourceTotals,
    now_ms: u64,
    max_age_ms: u64,
    request_id: Option<u64>,
) -> ResourceEvaluation {
    let host_required = demand.host_bytes();
    let device_required = demand.device_bytes;
    if let Err(decision) = evaluate_observation_header(
        observation,
        now_ms,
        max_age_ms,
        request_id,
        totals,
        host_required,
        device_required,
    ) {
        return decision;
    }
    let host_before = totals.outstanding_host_bytes();
    let device_before = totals.outstanding_device_bytes;
    let host_after = host_before.saturating_add(host_required);
    let device_after = device_before.saturating_add(device_required);
    let Some(host_available) = observation.host.available_bytes else {
        return ResourceEvaluation::Unavailable(resource_decision(
            SchedulerResourceDecisionCode::SelectionDeferredUnavailable,
            now_ms,
            request_id,
            Some(observation),
            totals,
            host_required,
            device_required,
            Some(host_after),
            Some(device_after),
            "host available bytes are unknown; resource admission fails closed".to_string(),
        ));
    };
    let effective_host_floor = observation
        .host
        .floor_bytes
        .max(totals.host_floor_bytes)
        .max(demand.min_host_available_bytes);
    if let Some(capacity) = observation.host.capacity_bytes {
        if host_required.saturating_add(effective_host_floor) > capacity {
            return ResourceEvaluation::ExceedsCapacity(resource_decision(
                SchedulerResourceDecisionCode::SelectionDeferredInsufficient,
                now_ms,
                request_id,
                Some(observation),
                totals,
                host_required,
                device_required,
                Some(host_after),
                Some(device_after),
                format!(
                    "host request envelope {host_required} bytes plus floor {effective_host_floor} bytes exceeds total host capacity {capacity} bytes"
                ),
            ));
        }
    }
    if host_available < effective_host_floor {
        return ResourceEvaluation::Insufficient(resource_decision(
            SchedulerResourceDecisionCode::SelectionDeferredInsufficient,
            now_ms,
            request_id,
            Some(observation),
            totals,
            host_required,
            device_required,
            Some(host_after),
            Some(device_after),
            format!(
                "host available {host_available} bytes is below effective floor {effective_host_floor} bytes"
            ),
        ));
    }
    let host_usable = host_available.saturating_sub(effective_host_floor);
    if host_after > host_usable {
        return ResourceEvaluation::Insufficient(resource_decision(
            SchedulerResourceDecisionCode::SelectionDeferredInsufficient,
            now_ms,
            request_id,
            Some(observation),
            totals,
            host_required,
            device_required,
            Some(host_after),
            Some(device_after),
            format!(
                "host available {host_available} bytes minus floor {effective_host_floor} bytes leaves {host_usable} usable; outstanding {host_before} + request {host_required} = {host_after} bytes"
            ),
        ));
    }
    if device_required > 0 {
        let Some(device) = observation.device.as_ref() else {
            return ResourceEvaluation::Unavailable(resource_decision(
                SchedulerResourceDecisionCode::SelectionDeferredUnavailable,
                now_ms,
                request_id,
                Some(observation),
                totals,
                host_required,
                device_required,
                Some(host_after),
                Some(device_after),
                "request requires device bytes but no device resource observation is present"
                    .to_string(),
            ));
        };
        let Some(device_available) = device.available_bytes else {
            return ResourceEvaluation::Unavailable(resource_decision(
                SchedulerResourceDecisionCode::SelectionDeferredUnavailable,
                now_ms,
                request_id,
                Some(observation),
                totals,
                host_required,
                device_required,
                Some(host_after),
                Some(device_after),
                format!(
                    "{} available bytes are unknown; device admission fails closed",
                    device.domain.label()
                ),
            ));
        };
        if let Some(capacity) = device.capacity_bytes {
            if device_required.saturating_add(device.floor_bytes) > capacity {
                return ResourceEvaluation::ExceedsCapacity(resource_decision(
                    SchedulerResourceDecisionCode::SelectionDeferredInsufficient,
                    now_ms,
                    request_id,
                    Some(observation),
                    totals,
                    host_required,
                    device_required,
                    Some(host_after),
                    Some(device_after),
                    format!(
                        "device request envelope {device_required} bytes plus floor {} bytes exceeds {} capacity {capacity} bytes",
                        device.floor_bytes,
                        device.domain.label()
                    ),
                ));
            }
        }
        if device_available < device.floor_bytes {
            return ResourceEvaluation::Insufficient(resource_decision(
                SchedulerResourceDecisionCode::SelectionDeferredInsufficient,
                now_ms,
                request_id,
                Some(observation),
                totals,
                host_required,
                device_required,
                Some(host_after),
                Some(device_after),
                format!(
                    "{} available {device_available} bytes is below floor {} bytes",
                    device.domain.label(),
                    device.floor_bytes
                ),
            ));
        }
        let device_usable = device_available.saturating_sub(device.floor_bytes);
        if device_after > device_usable {
            return ResourceEvaluation::Insufficient(resource_decision(
                SchedulerResourceDecisionCode::SelectionDeferredInsufficient,
                now_ms,
                request_id,
                Some(observation),
                totals,
                host_required,
                device_required,
                Some(host_after),
                Some(device_after),
                format!(
                    "{} available {device_available} bytes minus floor {} bytes leaves {device_usable} usable; outstanding {device_before} + request {device_required} = {device_after} bytes",
                    device.domain.label(),
                    device.floor_bytes
                ),
            ));
        }
    }
    ResourceEvaluation::Fits(resource_decision(
        SchedulerResourceDecisionCode::AdmittedReserved,
        now_ms,
        request_id,
        Some(observation),
        totals,
        host_required,
        device_required,
        Some(host_after),
        Some(device_after),
        format!(
            "host {host_required} bytes and device {device_required} bytes fit observed availability with floors applied"
        ),
    ))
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
    last_resource_observation: Option<SchedulerResourceObservation>,
    last_resource_decision: Option<SchedulerResourceDecision>,
    resource_counters: SchedulerResourceCounters,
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
            last_resource_observation: None,
            last_resource_decision: None,
            resource_counters: SchedulerResourceCounters::default(),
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

    fn validate_submission_inputs(
        &mut self,
        request: &BoundedGenerationRequest,
        fairness_key: Option<&str>,
        max_queue_wait_ms: Option<u64>,
    ) -> Result<(), SchedulerSubmitError> {
        request
            .validate()
            .map_err(SchedulerSubmitError::InvalidRequest)?;
        if max_queue_wait_ms == Some(0) {
            return Err(SchedulerSubmitError::InvalidRequest(
                "max_queue_wait_ms must be greater than zero when set".to_string(),
            ));
        }
        if let Some(key) = fairness_key {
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
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_scheduled_record(
        &self,
        request_id: u64,
        now_ms: u64,
        session_id: Option<u64>,
        fairness_key: Option<String>,
        request: &BoundedGenerationRequest,
        max_queue_wait_ms: Option<u64>,
        resource: ScheduledRequestResource,
    ) -> ScheduledRequestRecord {
        let fairness_group = Self::fairness_group(session_id, fairness_key.as_deref());
        let queue_deadline_at_ms = max_queue_wait_ms.map(|wait_ms| now_ms.saturating_add(wait_ms));
        ScheduledRequestRecord {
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
            resource,
        }
    }

    fn commit_submission(
        &mut self,
        record: ScheduledRequestRecord,
        request: BoundedGenerationRequest,
    ) -> ScheduledRequestRecord {
        let request_id = record.request_id;
        self.next_request_id = request_id.saturating_add(1);
        self.pending_requests.insert(request_id, request);
        self.records.insert(request_id, record.clone());
        self.counters.accepted = self.counters.accepted.saturating_add(1);
        self.prune_history();
        record
    }

    pub fn submit_at(
        &mut self,
        now_ms: u64,
        session_id: Option<u64>,
        fairness_key: Option<String>,
        request: BoundedGenerationRequest,
        max_queue_wait_ms: Option<u64>,
    ) -> Result<ScheduledRequestRecord, SchedulerSubmitError> {
        self.validate_submission_inputs(&request, fairness_key.as_deref(), max_queue_wait_ms)?;
        if self.next_request_id.checked_add(1).is_none() {
            return Err(SchedulerSubmitError::RequestIdExhausted);
        }
        let request_id = self.next_request_id;
        let record = self.build_scheduled_record(
            request_id,
            now_ms,
            session_id,
            fairness_key,
            &request,
            max_queue_wait_ms,
            ScheduledRequestResource::default(),
        );
        Ok(self.commit_submission(record, request))
    }

    /// Resource-aware submission using an observed runtime availability
    /// snapshot and a request reservation envelope. Admission, reservation and
    /// queue insertion happen in this one `&mut self` transition, so a
    /// concurrent/stale observation cannot be replayed between check and claim.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_at_with_resources(
        &mut self,
        now_ms: u64,
        session_id: Option<u64>,
        fairness_key: Option<String>,
        request: BoundedGenerationRequest,
        max_queue_wait_ms: Option<u64>,
        observation: SchedulerResourceObservation,
        demand: RequestResourceDemand,
    ) -> Result<ScheduledRequestRecord, SchedulerSubmitError> {
        if !self.config.resource.enabled {
            return self.submit_at(now_ms, session_id, fairness_key, request, max_queue_wait_ms);
        }
        self.validate_submission_inputs(&request, fairness_key.as_deref(), max_queue_wait_ms)?;
        if self.next_request_id.checked_add(1).is_none() {
            return Err(SchedulerSubmitError::RequestIdExhausted);
        }
        let request_id = self.next_request_id;
        let totals = self.resource_totals();
        let max_age_ms = self.config.resource.max_observation_age_ms;
        let evaluation = evaluate_resource_fit(
            &demand,
            &observation,
            &totals,
            now_ms,
            max_age_ms,
            Some(request_id),
        );
        let observed_at_ms = observation.observed_at_ms;
        let make_resource = |state: SchedulerResourceReservationState,
                             decision: SchedulerResourceDecision,
                             acquired: bool|
         -> ScheduledRequestResource {
            ScheduledRequestResource {
                demand: demand.clone(),
                reservation_state: state,
                reservation_acquired_at_ms: acquired.then_some(now_ms),
                reservation_released_at_ms: None,
                reservation_observation_at_ms: Some(observed_at_ms),
                last_decision: Some(decision),
                deferred_attempts: 0,
                release_reason: None,
            }
        };
        match evaluation {
            ResourceEvaluation::Fits(mut decision) => {
                decision.code = SchedulerResourceDecisionCode::AdmittedReserved;
                let resource = make_resource(
                    SchedulerResourceReservationState::Reserved,
                    decision.clone(),
                    true,
                );
                let record = self.build_scheduled_record(
                    request_id,
                    now_ms,
                    session_id,
                    fairness_key,
                    &request,
                    max_queue_wait_ms,
                    resource,
                );
                self.last_resource_observation = Some(observation);
                self.last_resource_decision = Some(decision);
                self.resource_counters.observations_accepted = self
                    .resource_counters
                    .observations_accepted
                    .saturating_add(1);
                self.resource_counters.reservations_granted = self
                    .resource_counters
                    .reservations_granted
                    .saturating_add(1);
                self.resource_counters.host_bytes_reserved_total = self
                    .resource_counters
                    .host_bytes_reserved_total
                    .saturating_add(demand.host_bytes());
                self.resource_counters.device_bytes_reserved_total = self
                    .resource_counters
                    .device_bytes_reserved_total
                    .saturating_add(demand.device_bytes);
                let after_host = totals
                    .outstanding_host_bytes()
                    .saturating_add(demand.host_bytes());
                let after_device = totals
                    .outstanding_device_bytes
                    .saturating_add(demand.device_bytes);
                self.resource_counters.peak_outstanding_host_bytes = self
                    .resource_counters
                    .peak_outstanding_host_bytes
                    .max(after_host);
                self.resource_counters.peak_outstanding_device_bytes = self
                    .resource_counters
                    .peak_outstanding_device_bytes
                    .max(after_device);
                Ok(self.commit_submission(record, request))
            }
            ResourceEvaluation::Insufficient(mut decision) => {
                if self.config.resource.allow_deferred_admission {
                    decision.code = SchedulerResourceDecisionCode::QueuedWaitingForResources;
                    let resource = make_resource(
                        SchedulerResourceReservationState::WaitingForResources,
                        decision.clone(),
                        false,
                    );
                    let record = self.build_scheduled_record(
                        request_id,
                        now_ms,
                        session_id,
                        fairness_key,
                        &request,
                        max_queue_wait_ms,
                        resource,
                    );
                    self.last_resource_observation = Some(observation);
                    self.last_resource_decision = Some(decision);
                    self.resource_counters.observations_accepted = self
                        .resource_counters
                        .observations_accepted
                        .saturating_add(1);
                    self.resource_counters.deferred_admissions =
                        self.resource_counters.deferred_admissions.saturating_add(1);
                    Ok(self.commit_submission(record, request))
                } else {
                    self.last_resource_observation = Some(observation);
                    self.last_resource_decision = Some(decision.clone());
                    self.resource_counters.observations_accepted = self
                        .resource_counters
                        .observations_accepted
                        .saturating_add(1);
                    self.resource_counters.resource_admission_rejected = self
                        .resource_counters
                        .resource_admission_rejected
                        .saturating_add(1);
                    Err(SchedulerSubmitError::ResourceInsufficient {
                        detail: decision.detail,
                    })
                }
            }
            ResourceEvaluation::Unavailable(decision) => {
                self.last_resource_decision = Some(decision.clone());
                self.resource_counters.resource_admission_rejected = self
                    .resource_counters
                    .resource_admission_rejected
                    .saturating_add(1);
                Err(SchedulerSubmitError::ResourceUnavailable {
                    detail: decision.detail,
                })
            }
            ResourceEvaluation::Stale(decision) => {
                self.last_resource_decision = Some(decision.clone());
                self.resource_counters.observations_rejected_stale = self
                    .resource_counters
                    .observations_rejected_stale
                    .saturating_add(1);
                self.resource_counters.resource_admission_rejected = self
                    .resource_counters
                    .resource_admission_rejected
                    .saturating_add(1);
                Err(SchedulerSubmitError::ResourceObservationStale {
                    age_ms: now_ms.saturating_sub(observation.observed_at_ms),
                    max_age_ms,
                })
            }
            ResourceEvaluation::ExceedsCapacity(decision) => {
                self.last_resource_decision = Some(decision.clone());
                self.resource_counters.resource_admission_rejected = self
                    .resource_counters
                    .resource_admission_rejected
                    .saturating_add(1);
                Err(SchedulerSubmitError::ResourceCapacityExceeded {
                    detail: decision.detail,
                })
            }
            ResourceEvaluation::InvalidObservation(decision) => {
                self.last_resource_decision = Some(decision.clone());
                self.resource_counters.resource_admission_rejected = self
                    .resource_counters
                    .resource_admission_rejected
                    .saturating_add(1);
                Err(SchedulerSubmitError::InvalidResourceObservation {
                    detail: decision.detail,
                })
            }
        }
    }

    pub fn record(&self, request_id: u64) -> Option<&ScheduledRequestRecord> {
        self.records.get(&request_id)
    }

    fn resource_totals(&self) -> ResourceTotals {
        let mut totals = ResourceTotals::default();
        for record in self.records.values() {
            let reservation = &record.resource;
            if !matches!(
                reservation.reservation_state,
                SchedulerResourceReservationState::Reserved
                    | SchedulerResourceReservationState::Active
            ) {
                continue;
            }
            let demand = &reservation.demand;
            totals.outstanding_host_anonymous_bytes = totals
                .outstanding_host_anonymous_bytes
                .saturating_add(demand.host_anonymous_bytes);
            totals.outstanding_host_file_backed_bytes = totals
                .outstanding_host_file_backed_bytes
                .saturating_add(demand.host_file_backed_bytes);
            totals.outstanding_device_bytes = totals
                .outstanding_device_bytes
                .saturating_add(demand.device_bytes);
            totals.host_floor_bytes = totals.host_floor_bytes.max(demand.min_host_available_bytes);
            match reservation.reservation_state {
                SchedulerResourceReservationState::Reserved => {
                    totals.queued_reserved_host_bytes = totals
                        .queued_reserved_host_bytes
                        .saturating_add(demand.host_bytes());
                    totals.queued_reserved_device_bytes = totals
                        .queued_reserved_device_bytes
                        .saturating_add(demand.device_bytes);
                    totals.reserved_queued_requests =
                        totals.reserved_queued_requests.saturating_add(1);
                }
                SchedulerResourceReservationState::Active => {
                    totals.active_host_bytes =
                        totals.active_host_bytes.saturating_add(demand.host_bytes());
                    totals.active_device_bytes = totals
                        .active_device_bytes
                        .saturating_add(demand.device_bytes);
                    totals.active_reservations = totals.active_reservations.saturating_add(1);
                }
                _ => {}
            }
        }
        totals
    }

    fn queued_ids_in_policy_order(&self) -> Vec<u64> {
        let mut queued = self
            .records
            .values()
            .filter(|record| record.state == ScheduledRequestState::Queued)
            .collect::<Vec<_>>();
        queued.sort_by(|left, right| match self.config.policy {
            RequestSchedulerPolicy::Fifo => (left.submitted_at_ms, left.request_id)
                .cmp(&(right.submitted_at_ms, right.request_id)),
            RequestSchedulerPolicy::FairShare => {
                let left_served = self
                    .fairness_served_work
                    .get(&left.fairness_group)
                    .copied()
                    .unwrap_or(0);
                let right_served = self
                    .fairness_served_work
                    .get(&right.fairness_group)
                    .copied()
                    .unwrap_or(0);
                (left_served, left.submitted_at_ms, left.request_id).cmp(&(
                    right_served,
                    right.submitted_at_ms,
                    right.request_id,
                ))
            }
        });
        queued.into_iter().map(|record| record.request_id).collect()
    }

    fn release_reservation_for_id(
        &mut self,
        request_id: u64,
        now_ms: u64,
        reason: &str,
    ) -> Option<SchedulerResourceDecision> {
        let observation = self.last_resource_observation.clone();
        let totals = self.resource_totals();
        let (demand, decision) = {
            let record = self.records.get_mut(&request_id)?;
            if !matches!(
                record.resource.reservation_state,
                SchedulerResourceReservationState::Reserved
                    | SchedulerResourceReservationState::Active
            ) {
                return None;
            }
            let demand = record.resource.demand.clone();
            let decision = resource_decision(
                SchedulerResourceDecisionCode::ReleasedOnTerminal,
                now_ms,
                Some(request_id),
                observation.as_ref(),
                &totals,
                demand.host_bytes(),
                demand.device_bytes,
                None,
                None,
                format!(
                    "reservation released on terminal path: {reason} (host={} bytes, device={} bytes)",
                    demand.host_bytes(),
                    demand.device_bytes
                ),
            );
            record.resource.reservation_state = SchedulerResourceReservationState::Released;
            record.resource.reservation_released_at_ms = Some(now_ms);
            record.resource.release_reason = Some(reason.to_string());
            record.resource.last_decision = Some(decision.clone());
            (demand, decision)
        };
        self.resource_counters.reservations_released = self
            .resource_counters
            .reservations_released
            .saturating_add(1);
        self.resource_counters.terminal_reservations_released = self
            .resource_counters
            .terminal_reservations_released
            .saturating_add(1);
        self.resource_counters.host_bytes_released_total = self
            .resource_counters
            .host_bytes_released_total
            .saturating_add(demand.host_bytes());
        self.resource_counters.device_bytes_released_total = self
            .resource_counters
            .device_bytes_released_total
            .saturating_add(demand.device_bytes);
        self.last_resource_decision = Some(decision.clone());
        Some(decision)
    }

    fn reconcile_waiting_reservations_with(
        &mut self,
        now_ms: u64,
        observation: &SchedulerResourceObservation,
    ) {
        if !self.config.resource.enabled {
            return;
        }
        loop {
            let waiting_ids = self
                .queued_ids_in_policy_order()
                .into_iter()
                .filter(|request_id| {
                    self.records.get(request_id).is_some_and(|record| {
                        record.resource.reservation_state
                            == SchedulerResourceReservationState::WaitingForResources
                    })
                })
                .collect::<Vec<_>>();
            if waiting_ids.is_empty() {
                break;
            }
            let mut granted = false;
            for request_id in waiting_ids {
                let Some(demand) = self
                    .records
                    .get(&request_id)
                    .map(|record| record.resource.demand.clone())
                else {
                    continue;
                };
                let totals = self.resource_totals();
                let evaluation = evaluate_resource_fit(
                    &demand,
                    observation,
                    &totals,
                    now_ms,
                    self.config.resource.max_observation_age_ms,
                    Some(request_id),
                );
                let decision = match evaluation {
                    ResourceEvaluation::Fits(mut decision) => {
                        decision.code = SchedulerResourceDecisionCode::ReservedForCandidate;
                        if let Some(record) = self.records.get_mut(&request_id) {
                            record.resource.reservation_state =
                                SchedulerResourceReservationState::Reserved;
                            record.resource.reservation_acquired_at_ms = Some(now_ms);
                            record.resource.reservation_observation_at_ms =
                                Some(observation.observed_at_ms);
                            record.resource.last_decision = Some(decision.clone());
                        }
                        self.resource_counters.reservations_granted = self
                            .resource_counters
                            .reservations_granted
                            .saturating_add(1);
                        self.resource_counters.host_bytes_reserved_total = self
                            .resource_counters
                            .host_bytes_reserved_total
                            .saturating_add(demand.host_bytes());
                        self.resource_counters.device_bytes_reserved_total = self
                            .resource_counters
                            .device_bytes_reserved_total
                            .saturating_add(demand.device_bytes);
                        self.resource_counters.peak_outstanding_host_bytes =
                            self.resource_counters.peak_outstanding_host_bytes.max(
                                totals
                                    .outstanding_host_bytes()
                                    .saturating_add(demand.host_bytes()),
                            );
                        self.resource_counters.peak_outstanding_device_bytes =
                            self.resource_counters.peak_outstanding_device_bytes.max(
                                totals
                                    .outstanding_device_bytes
                                    .saturating_add(demand.device_bytes),
                            );
                        self.last_resource_decision = Some(decision);
                        granted = true;
                        break;
                    }
                    other => {
                        if matches!(
                            &other,
                            ResourceEvaluation::Insufficient(_)
                                | ResourceEvaluation::ExceedsCapacity(_)
                        ) {
                            self.resource_counters.candidates_skipped_insufficient = self
                                .resource_counters
                                .candidates_skipped_insufficient
                                .saturating_add(1);
                        }
                        other.decision()
                    }
                };
                if let Some(record) = self.records.get_mut(&request_id) {
                    record.resource.deferred_attempts =
                        record.resource.deferred_attempts.saturating_add(1);
                    record.resource.last_decision = Some(decision.clone());
                }
                self.last_resource_decision = Some(decision);
            }
            if !granted {
                break;
            }
        }
    }

    /// Refresh resource availability and re-evaluate waiting reservations.
    /// Callers pass a fresh observation; stale/invalid observations fail
    /// closed and never grant new reservations.
    pub fn refresh_resources(
        &mut self,
        now_ms: u64,
        observation: SchedulerResourceObservation,
    ) -> Option<SchedulerResourceDecision> {
        if !self.config.resource.enabled {
            return None;
        }
        let totals = self.resource_totals();
        if let Err(evaluation) = evaluate_observation_header(
            &observation,
            now_ms,
            self.config.resource.max_observation_age_ms,
            None,
            &totals,
            0,
            0,
        ) {
            let stale = matches!(&evaluation, ResourceEvaluation::Stale(_));
            if stale {
                self.resource_counters.observations_rejected_stale = self
                    .resource_counters
                    .observations_rejected_stale
                    .saturating_add(1);
            }
            let decision = evaluation.decision();
            self.last_resource_decision = Some(decision.clone());
            return Some(decision);
        }
        self.last_resource_observation = Some(observation.clone());
        self.resource_counters.observations_accepted = self
            .resource_counters
            .observations_accepted
            .saturating_add(1);
        self.reconcile_waiting_reservations_with(now_ms, &observation);
        if let Err(decision) = self.validate_outstanding_resources(&observation, now_ms) {
            self.last_resource_decision = Some(decision);
        }
        self.last_resource_decision.clone()
    }

    #[allow(clippy::result_large_err)]
    fn validate_outstanding_resources(
        &self,
        observation: &SchedulerResourceObservation,
        now_ms: u64,
    ) -> Result<(), SchedulerResourceDecision> {
        let totals = self.resource_totals();
        if let Err(evaluation) = evaluate_observation_header(
            observation,
            now_ms,
            self.config.resource.max_observation_age_ms,
            None,
            &totals,
            totals.outstanding_host_bytes(),
            totals.outstanding_device_bytes,
        ) {
            return Err(evaluation.decision());
        }
        let host_required = totals.outstanding_host_bytes();
        let Some(host_available) = observation.host.available_bytes else {
            return Err(resource_decision(
                SchedulerResourceDecisionCode::SelectionDeferredUnavailable,
                now_ms,
                None,
                Some(observation),
                &totals,
                host_required,
                totals.outstanding_device_bytes,
                Some(host_required),
                Some(totals.outstanding_device_bytes),
                "host available bytes are unknown; selection fails closed".to_string(),
            ));
        };
        let effective_floor = observation.host.floor_bytes.max(totals.host_floor_bytes);
        if host_required.saturating_add(effective_floor) > host_available {
            return Err(resource_decision(
                SchedulerResourceDecisionCode::SelectionDeferredReservationsExceedAvailability,
                now_ms,
                None,
                Some(observation),
                &totals,
                host_required,
                totals.outstanding_device_bytes,
                Some(host_required),
                Some(totals.outstanding_device_bytes),
                format!(
                    "outstanding host reservations {host_required} plus floor {effective_floor} exceed observed available {host_available} bytes"
                ),
            ));
        }
        if totals.outstanding_device_bytes > 0 {
            let Some(device) = observation.device.as_ref() else {
                return Err(resource_decision(
                    SchedulerResourceDecisionCode::SelectionDeferredUnavailable,
                    now_ms,
                    None,
                    Some(observation),
                    &totals,
                    host_required,
                    totals.outstanding_device_bytes,
                    Some(host_required),
                    Some(totals.outstanding_device_bytes),
                    "outstanding device reservations exist but no device observation is present"
                        .to_string(),
                ));
            };
            let Some(device_available) = device.available_bytes else {
                return Err(resource_decision(
                    SchedulerResourceDecisionCode::SelectionDeferredUnavailable,
                    now_ms,
                    None,
                    Some(observation),
                    &totals,
                    host_required,
                    totals.outstanding_device_bytes,
                    Some(host_required),
                    Some(totals.outstanding_device_bytes),
                    format!(
                        "{} available bytes are unknown; selection fails closed",
                        device.domain.label()
                    ),
                ));
            };
            if totals
                .outstanding_device_bytes
                .saturating_add(device.floor_bytes)
                > device_available
            {
                return Err(resource_decision(
                    SchedulerResourceDecisionCode::SelectionDeferredReservationsExceedAvailability,
                    now_ms,
                    None,
                    Some(observation),
                    &totals,
                    host_required,
                    totals.outstanding_device_bytes,
                    Some(host_required),
                    Some(totals.outstanding_device_bytes),
                    format!(
                        "outstanding device reservations {} plus floor {} exceed {} observed available {device_available} bytes",
                        totals.outstanding_device_bytes,
                        device.floor_bytes,
                        device.domain.label()
                    ),
                ));
            }
        }
        Ok(())
    }

    pub fn resource_summary(&self) -> SchedulerResourceSummary {
        let totals = self.resource_totals();
        let queued_waiting = self
            .records
            .values()
            .filter(|record| {
                record.state == ScheduledRequestState::Queued
                    && record.resource.reservation_state
                        == SchedulerResourceReservationState::WaitingForResources
            })
            .count();
        let terminal_unreleased = self
            .records
            .values()
            .filter(|record| {
                record.state.terminal()
                    && matches!(
                        record.resource.reservation_state,
                        SchedulerResourceReservationState::Reserved
                            | SchedulerResourceReservationState::Active
                    )
            })
            .count();
        SchedulerResourceSummary {
            policy: self.config.resource.clone(),
            last_observation: self.last_resource_observation.clone(),
            outstanding_host_anonymous_bytes: totals.outstanding_host_anonymous_bytes,
            outstanding_host_file_backed_bytes: totals.outstanding_host_file_backed_bytes,
            outstanding_host_bytes: totals.outstanding_host_bytes(),
            outstanding_device_bytes: totals.outstanding_device_bytes,
            queued_reserved_host_bytes: totals.queued_reserved_host_bytes,
            active_host_bytes: totals.active_host_bytes,
            queued_reserved_device_bytes: totals.queued_reserved_device_bytes,
            active_device_bytes: totals.active_device_bytes,
            reserved_queued_requests: totals.reserved_queued_requests,
            active_reservations: totals.active_reservations,
            waiting_for_resources: queued_waiting,
            terminal_records_with_unreleased_reservation: terminal_unreleased,
            accounting_consistent: terminal_unreleased == 0,
            last_decision: self.last_resource_decision.clone(),
            counters: self.resource_counters.clone(),
            notes: vec![
                "outstanding reservations are derived from request records, not a second resource ledger"
                    .to_string(),
                "reservations are logical scheduler claims against observed availability; native allocation remains forgeCORE-owned"
                    .to_string(),
                "host and device bytes are accounted separately and are never transferred or merged"
                    .to_string(),
            ],
        }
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
            {
                let Some(record) = self.records.get_mut(&request_id) else {
                    continue;
                };
                record.state = ScheduledRequestState::Expired;
                record.finished_at_ms = Some(now_ms);
                record.queue_wait_ms = Some(now_ms.saturating_sub(record.submitted_at_ms));
                record.terminal_reason = Some("queue_wait_timeout".to_string());
                record.error = Some(format!(
                    "request waited longer than max_queue_wait_ms {:?} before execution",
                    record.max_queue_wait_ms
                ));
            }
            self.pending_requests.remove(&request_id);
            self.counters.expired = self.counters.expired.saturating_add(1);
            self.release_reservation_for_id(request_id, now_ms, "queue_wait_timeout");
            if let Some(record) = self.records.get(&request_id) {
                expired.push(record.clone());
            }
        }
        self.reconcile_waiting_reservations(now_ms);
        self.prune_history();
        expired
    }

    fn reconcile_waiting_reservations(&mut self, now_ms: u64) {
        let observation = self.last_resource_observation.clone();
        if let Some(observation) = observation {
            self.reconcile_waiting_reservations_with(now_ms, &observation);
        }
    }

    pub fn select_next(
        &mut self,
        now_ms: u64,
    ) -> Option<(ScheduledRequestRecord, BoundedGenerationRequest)> {
        if self.active_request_id.is_some() {
            return None;
        }
        let request_id = self
            .queued_ids_in_policy_order()
            .into_iter()
            .find(|request_id| {
                self.records.get(request_id).is_some_and(|record| {
                    record.resource.reservation_state
                        != SchedulerResourceReservationState::WaitingForResources
                })
            })?;
        let request = self.pending_requests.remove(&request_id)?;
        let record = self.records.get_mut(&request_id)?;
        record.state = ScheduledRequestState::Running;
        record.started_at_ms = Some(now_ms);
        record.queue_wait_ms = Some(now_ms.saturating_sub(record.submitted_at_ms));
        if record.resource.reservation_state == SchedulerResourceReservationState::Reserved {
            record.resource.reservation_state = SchedulerResourceReservationState::Active;
        }
        self.active_request_id = Some(request_id);
        Some((record.clone(), request))
    }

    /// Resource-aware selection. New reservations and selection occur in the
    /// same scheduler transition; stale, unavailable, or exceeded observations
    /// fail closed without selecting a queued request.
    pub fn select_next_with_resources(
        &mut self,
        now_ms: u64,
        observation: SchedulerResourceObservation,
    ) -> SchedulerSelectionOutcome {
        if self.active_request_id.is_some() {
            return SchedulerSelectionOutcome::Idle;
        }
        if !self.config.resource.enabled {
            return match self.select_next(now_ms) {
                Some((record, request)) => SchedulerSelectionOutcome::Selected { record, request },
                None => SchedulerSelectionOutcome::Idle,
            };
        }
        if self.queued_count() == 0 {
            return SchedulerSelectionOutcome::Idle;
        }
        let totals = self.resource_totals();
        if let Err(evaluation) = evaluate_observation_header(
            &observation,
            now_ms,
            self.config.resource.max_observation_age_ms,
            None,
            &totals,
            0,
            0,
        ) {
            let stale = matches!(&evaluation, ResourceEvaluation::Stale(_));
            if stale {
                self.resource_counters.observations_rejected_stale = self
                    .resource_counters
                    .observations_rejected_stale
                    .saturating_add(1);
            }
            let decision = evaluation.decision();
            self.resource_counters.selection_deferred =
                self.resource_counters.selection_deferred.saturating_add(1);
            self.last_resource_decision = Some(decision.clone());
            return SchedulerSelectionOutcome::ResourceDeferred(decision);
        }
        self.last_resource_observation = Some(observation.clone());
        self.resource_counters.observations_accepted = self
            .resource_counters
            .observations_accepted
            .saturating_add(1);
        self.reconcile_waiting_reservations_with(now_ms, &observation);
        if let Err(decision) = self.validate_outstanding_resources(&observation, now_ms) {
            self.resource_counters.selection_deferred =
                self.resource_counters.selection_deferred.saturating_add(1);
            self.last_resource_decision = Some(decision.clone());
            return SchedulerSelectionOutcome::ResourceDeferred(decision);
        }
        let request_id = self
            .queued_ids_in_policy_order()
            .into_iter()
            .find(|request_id| {
                self.records.get(request_id).is_some_and(|record| {
                    record.resource.reservation_state == SchedulerResourceReservationState::Reserved
                })
            });
        let Some(request_id) = request_id else {
            self.resource_counters.selection_deferred =
                self.resource_counters.selection_deferred.saturating_add(1);
            let decision = self
                .last_resource_decision
                .clone()
                .filter(|decision| {
                    matches!(
                        decision.code,
                        SchedulerResourceDecisionCode::SelectionDeferredInsufficient
                            | SchedulerResourceDecisionCode::SelectionDeferredUnavailable
                            | SchedulerResourceDecisionCode::SelectionDeferredStaleObservation
                            | SchedulerResourceDecisionCode::SelectionDeferredReservationsExceedAvailability
                    )
                })
                .unwrap_or_else(|| {
                    let totals = self.resource_totals();
                    resource_decision(
                        SchedulerResourceDecisionCode::SelectionDeferredNoReservableRequest,
                        now_ms,
                        None,
                        Some(&observation),
                        &totals,
                        0,
                        0,
                        Some(totals.outstanding_host_bytes()),
                        Some(totals.outstanding_device_bytes),
                        "no queued request currently holds a resource reservation".to_string(),
                    )
                });
            self.last_resource_decision = Some(decision.clone());
            return SchedulerSelectionOutcome::ResourceDeferred(decision);
        };
        let Some(request) = self.pending_requests.remove(&request_id) else {
            let totals = self.resource_totals();
            let decision = resource_decision(
                SchedulerResourceDecisionCode::SelectionDeferredUnavailable,
                now_ms,
                Some(request_id),
                Some(&observation),
                &totals,
                0,
                0,
                Some(totals.outstanding_host_bytes()),
                Some(totals.outstanding_device_bytes),
                format!("queued request {request_id} has no pending bounded request payload"),
            );
            self.last_resource_decision = Some(decision.clone());
            return SchedulerSelectionOutcome::ResourceDeferred(decision);
        };
        let Some(record) = self.records.get_mut(&request_id) else {
            self.pending_requests.insert(request_id, request);
            return SchedulerSelectionOutcome::Idle;
        };
        record.state = ScheduledRequestState::Running;
        record.started_at_ms = Some(now_ms);
        record.queue_wait_ms = Some(now_ms.saturating_sub(record.submitted_at_ms));
        record.resource.reservation_state = SchedulerResourceReservationState::Active;
        self.active_request_id = Some(request_id);
        SchedulerSelectionOutcome::Selected {
            record: record.clone(),
            request,
        }
    }

    #[allow(clippy::result_large_err)]
    pub fn cancel(
        &mut self,
        request_id: u64,
        now_ms: u64,
    ) -> Result<SchedulerCancelOutcome, SchedulerCancelError> {
        let queued_cancel = {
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
                    true
                }
                ScheduledRequestState::Running | ScheduledRequestState::Cancelling => {
                    if !record.cancel_requested {
                        record.cancel_requested_at_ms = Some(now_ms);
                    }
                    record.cancel_requested = true;
                    record.state = ScheduledRequestState::Cancelling;
                    false
                }
                _ => return Err(SchedulerCancelError::RequestAlreadyTerminal(record.clone())),
            }
        };
        if queued_cancel {
            self.pending_requests.remove(&request_id);
            self.counters.cancelled = self.counters.cancelled.saturating_add(1);
            self.release_reservation_for_id(request_id, now_ms, "cancelled_while_queued");
            self.reconcile_waiting_reservations(now_ms);
            let updated = self.records.get(&request_id).cloned().unwrap_or_else(|| {
                unreachable!("queued request record exists during cancellation")
            });
            self.prune_history();
            Ok(SchedulerCancelOutcome::QueuedCancelled(updated))
        } else {
            let Some(record) = self.records.get(&request_id) else {
                return Err(SchedulerCancelError::RequestNotFound(request_id));
            };
            Ok(SchedulerCancelOutcome::ActiveCancelRequested(
                record.clone(),
            ))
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
        let (fairness_group, release_reason) = {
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
            (
                record.fairness_group.clone(),
                record
                    .terminal_reason
                    .clone()
                    .unwrap_or_else(|| format!("terminal_{:?}", result.state).to_lowercase()),
            )
        };
        self.active_request_id = None;
        self.release_reservation_for_id(request_id, now_ms, &release_reason);
        let served = self.fairness_served_work.entry(fairness_group).or_insert(0);
        *served = served.saturating_add(result.work_units.max(1));
        self.reconcile_waiting_reservations(now_ms);
        let updated =
            self.records.get(&request_id).cloned().ok_or_else(|| {
                format!("active request {request_id} record missing after release")
            })?;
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
            {
                let Some(record) = self.records.get_mut(&request_id) else {
                    continue;
                };
                record.state = ScheduledRequestState::Cancelled;
                record.finished_at_ms = Some(now_ms);
                record.queue_wait_ms = Some(now_ms.saturating_sub(record.submitted_at_ms));
                record.terminal_reason = Some(reason.to_string());
                record.error = Some(format!("request cancelled: {reason}"));
            }
            self.pending_requests.remove(&request_id);
            self.counters.cancelled = self.counters.cancelled.saturating_add(1);
            self.release_reservation_for_id(request_id, now_ms, reason);
            if let Some(record) = self.records.get(&request_id) {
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
            resource: self.resource_summary(),
        }
    }

    fn prune_history(&mut self) {
        let mut terminal = self
            .records
            .values()
            .filter(|record| {
                record.state.terminal()
                    && !matches!(
                        record.resource.reservation_state,
                        SchedulerResourceReservationState::Reserved
                            | SchedulerResourceReservationState::Active
                    )
            })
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

    fn resource_observation(
        observed_at_ms: u64,
        available_bytes: Option<u64>,
        capacity_bytes: Option<u64>,
        floor_bytes: u64,
    ) -> SchedulerResourceObservation {
        SchedulerResourceObservation {
            schema_version: SCHEDULER_RESOURCE_SCHEMA_VERSION,
            observed_at_ms,
            host: SchedulerResourceDomainObservation {
                domain: MemoryDomain::Host,
                capacity_bytes,
                used_bytes: capacity_bytes
                    .zip(available_bytes)
                    .map(|(total, free)| total.saturating_sub(free)),
                available_bytes,
                floor_bytes,
                source: "unit-test observation".to_string(),
                notes: Vec::new(),
            },
            device: None,
            host_anonymous_used_bytes: Some(0),
            host_file_backed_used_bytes: Some(0),
            notes: Vec::new(),
        }
    }

    fn resource_demand(host_anonymous_bytes: u64, device_bytes: u64) -> RequestResourceDemand {
        RequestResourceDemand {
            host_anonymous_bytes,
            host_file_backed_bytes: 0,
            device_bytes,
            min_host_available_bytes: 0,
            source: "unit-test demand".to_string(),
        }
    }

    #[test]
    fn resource_aware_admission_reserves_against_outstanding_availability() {
        let config = RequestSchedulerConfig {
            max_queue: 4,
            ..RequestSchedulerConfig::default()
        };
        let mut scheduler = RequestScheduler::new(config).expect("scheduler");
        let observation = resource_observation(10, Some(100), Some(200), 10);
        let first = scheduler
            .submit_at_with_resources(
                10,
                None,
                None,
                request(1),
                None,
                observation.clone(),
                resource_demand(60, 0),
            )
            .expect("first reserved");
        assert_eq!(
            first.resource.reservation_state,
            SchedulerResourceReservationState::Reserved
        );
        let second = scheduler
            .submit_at_with_resources(
                10,
                None,
                None,
                request(1),
                None,
                observation.clone(),
                resource_demand(50, 0),
            )
            .expect("second deferred");
        assert_eq!(
            second.resource.reservation_state,
            SchedulerResourceReservationState::WaitingForResources
        );
        let summary = scheduler.resource_summary();
        assert_eq!(summary.outstanding_host_bytes, 60);
        assert_eq!(summary.reserved_queued_requests, 1);
        assert_eq!(summary.waiting_for_resources, 1);
        assert!(summary.accounting_consistent);

        let selected = scheduler.select_next_with_resources(10, observation.clone());
        let SchedulerSelectionOutcome::Selected { record, .. } = selected else {
            panic!("expected first reserved request selection");
        };
        assert_eq!(record.request_id, first.request_id);
        assert_eq!(
            record.resource.reservation_state,
            SchedulerResourceReservationState::Active
        );
        assert!(scheduler
            .finish_active(first.request_id, 11, completed(2))
            .is_ok());
        let summary = scheduler.resource_summary();
        assert_eq!(summary.outstanding_host_bytes, 50);
        assert_eq!(summary.active_host_bytes, 0);
        assert_eq!(summary.reserved_queued_requests, 1);
        assert_eq!(summary.waiting_for_resources, 0);

        let selected = scheduler.select_next_with_resources(11, observation);
        let SchedulerSelectionOutcome::Selected { record, .. } = selected else {
            panic!("expected waiting request to become reserved and selected");
        };
        assert_eq!(record.request_id, second.request_id);
        assert!(scheduler
            .finish_active(second.request_id, 12, completed(1))
            .is_ok());
        let summary = scheduler.resource_summary();
        assert_eq!(summary.outstanding_host_bytes, 0);
        assert_eq!(summary.outstanding_device_bytes, 0);
        assert_eq!(summary.terminal_records_with_unreleased_reservation, 0);
        assert!(summary.accounting_consistent);
        assert_eq!(summary.counters.reservations_granted, 2);
        assert_eq!(summary.counters.reservations_released, 2);
    }

    #[test]
    fn resource_observation_stale_unavailable_and_over_capacity_fail_closed() {
        let mut scheduler =
            RequestScheduler::new(RequestSchedulerConfig::default()).expect("scheduler");
        let stale = resource_observation(0, Some(100), Some(200), 0);
        let error = scheduler
            .submit_at_with_resources(
                6000,
                None,
                None,
                request(1),
                None,
                stale,
                resource_demand(10, 0),
            )
            .expect_err("stale observation");
        assert!(matches!(
            error,
            SchedulerSubmitError::ResourceObservationStale {
                age_ms: 6000,
                max_age_ms: 5000
            }
        ));
        assert_eq!(scheduler.queued_count(), 0);
        assert_eq!(scheduler.status().counters.accepted, 0);

        let unavailable = resource_observation(6000, None, Some(200), 0);
        let error = scheduler
            .submit_at_with_resources(
                6000,
                None,
                None,
                request(1),
                None,
                unavailable,
                resource_demand(10, 0),
            )
            .expect_err("unavailable host observation");
        assert!(matches!(
            error,
            SchedulerSubmitError::ResourceUnavailable { .. }
        ));
        assert_eq!(scheduler.queued_count(), 0);
        assert_eq!(scheduler.status().counters.accepted, 0);

        let tiny = resource_observation(6000, Some(20), Some(20), 5);
        let error = scheduler
            .submit_at_with_resources(
                6000,
                None,
                None,
                request(1),
                None,
                tiny,
                resource_demand(20, 0),
            )
            .expect_err("request exceeds total capacity");
        assert!(matches!(
            error,
            SchedulerSubmitError::ResourceCapacityExceeded { .. }
        ));
        assert_eq!(scheduler.status().counters.accepted, 0);

        let valid = resource_observation(6000, Some(100), Some(200), 0);
        let record = scheduler
            .submit_at_with_resources(
                6000,
                None,
                None,
                request(1),
                None,
                valid,
                resource_demand(10, 0),
            )
            .expect("valid observation admits");
        assert_eq!(record.request_id, 1);
        assert_eq!(
            scheduler
                .status()
                .resource
                .last_decision
                .map(|decision| decision.code),
            Some(SchedulerResourceDecisionCode::AdmittedReserved)
        );
    }

    #[test]
    fn resource_deferred_request_waits_for_observation_recovery() {
        let config = RequestSchedulerConfig {
            max_queue: 4,
            ..RequestSchedulerConfig::default()
        };
        let mut scheduler = RequestScheduler::new(config).expect("scheduler");
        let constrained = resource_observation(10, Some(40), Some(100), 0);
        let large = scheduler
            .submit_at_with_resources(
                10,
                None,
                Some("a".to_string()),
                request(1),
                None,
                constrained.clone(),
                resource_demand(90, 0),
            )
            .expect("large request queued");
        assert_eq!(
            large.resource.reservation_state,
            SchedulerResourceReservationState::WaitingForResources
        );
        let small = scheduler
            .submit_at_with_resources(
                10,
                None,
                Some("b".to_string()),
                request(1),
                None,
                constrained,
                resource_demand(30, 0),
            )
            .expect("small request reserved");
        assert_eq!(
            small.resource.reservation_state,
            SchedulerResourceReservationState::Reserved
        );
        let selected = scheduler
            .select_next_with_resources(10, resource_observation(10, Some(40), Some(100), 0));
        let SchedulerSelectionOutcome::Selected { record, .. } = selected else {
            panic!("small request should run while large request is resource-waiting");
        };
        assert_eq!(record.request_id, small.request_id);
        assert!(scheduler
            .finish_active(small.request_id, 11, completed(1))
            .is_ok());
        assert_eq!(scheduler.queued_count(), 1);
        assert_eq!(
            scheduler
                .record(large.request_id)
                .unwrap()
                .resource
                .reservation_state,
            SchedulerResourceReservationState::WaitingForResources
        );

        let recovered = resource_observation(12, Some(100), Some(100), 0);
        let selected = scheduler.select_next_with_resources(12, recovered);
        let SchedulerSelectionOutcome::Selected { record, .. } = selected else {
            panic!("large request should reserve after availability recovers");
        };
        assert_eq!(record.request_id, large.request_id);
        assert!(
            scheduler
                .record(large.request_id)
                .unwrap()
                .resource
                .deferred_attempts
                >= 1
        );
        assert!(scheduler
            .finish_active(large.request_id, 13, completed(1))
            .is_ok());
        assert!(scheduler.status().resource.accounting_consistent);
    }

    #[test]
    fn resource_reservations_release_on_cancel_expire_failure_and_shutdown() {
        let config = RequestSchedulerConfig {
            max_queue: 8,
            max_history: 16,
            ..RequestSchedulerConfig::default()
        };
        let mut scheduler = RequestScheduler::new(config).expect("scheduler");
        let observation = resource_observation(0, Some(100), Some(200), 0);
        for (index, max_queue_wait_ms) in [(0u64, None), (0, Some(1)), (0, None), (0, None)] {
            scheduler
                .submit_at_with_resources(
                    index,
                    None,
                    None,
                    request(1),
                    max_queue_wait_ms,
                    observation.clone(),
                    resource_demand(30, 0),
                )
                .expect("submit");
        }
        assert_eq!(scheduler.status().resource.waiting_for_resources, 1);
        assert_eq!(scheduler.status().resource.outstanding_host_bytes, 90);
        let first_cancel = scheduler.cancel(1, 1).expect("cancel reserved queued");
        match first_cancel {
            SchedulerCancelOutcome::QueuedCancelled(record) => assert_eq!(
                record.resource.reservation_state,
                SchedulerResourceReservationState::Released
            ),
            other => panic!("expected queued cancellation, got {other:?}"),
        }
        assert_eq!(scheduler.status().resource.outstanding_host_bytes, 90);
        assert_eq!(scheduler.status().resource.waiting_for_resources, 0);

        let expired = scheduler.expire_queued(2);
        assert_eq!(expired.len(), 1);
        assert_eq!(expired[0].request_id, 2);
        assert_eq!(
            expired[0].resource.reservation_state,
            SchedulerResourceReservationState::Released
        );
        assert_eq!(scheduler.status().resource.outstanding_host_bytes, 60);

        let selected = scheduler
            .select_next_with_resources(2, resource_observation(2, Some(100), Some(200), 0));
        let SchedulerSelectionOutcome::Selected { record, .. } = selected else {
            panic!("expected reserved request selection");
        };
        assert_eq!(record.request_id, 3);
        let mut failed = completed(1);
        failed.state = ScheduledRequestState::Failed;
        failed.terminal_reason = Some("resource_limit".to_string());
        let finished = scheduler
            .finish_active(3, 3, failed)
            .expect("finish failed request");
        assert_eq!(finished.state, ScheduledRequestState::Failed);
        assert_eq!(
            finished.resource.reservation_state,
            SchedulerResourceReservationState::Released
        );
        assert_eq!(scheduler.status().resource.outstanding_host_bytes, 30);

        let shutdown = scheduler.shutdown_pending(4, "service_shutdown");
        assert_eq!(shutdown.len(), 1);
        assert_eq!(shutdown[0].request_id, 4);
        assert_eq!(
            shutdown[0].resource.reservation_state,
            SchedulerResourceReservationState::Released
        );
        let summary = scheduler.status().resource;
        assert_eq!(summary.outstanding_host_bytes, 0);
        assert_eq!(summary.terminal_records_with_unreleased_reservation, 0);
        assert!(summary.accounting_consistent);
        assert_eq!(summary.waiting_for_resources, 0);
    }

    #[test]
    fn device_demand_fails_closed_without_device_observation_and_releases() {
        let mut scheduler =
            RequestScheduler::new(RequestSchedulerConfig::default()).expect("scheduler");
        let host_only = resource_observation(10, Some(100), Some(200), 0);
        let error = scheduler
            .submit_at_with_resources(
                10,
                None,
                None,
                request(1),
                None,
                host_only.clone(),
                resource_demand(0, 10),
            )
            .expect_err("device demand without device observation");
        assert!(matches!(
            error,
            SchedulerSubmitError::ResourceUnavailable { .. }
        ));
        assert_eq!(scheduler.status().counters.accepted, 0);

        let mut with_device = host_only;
        with_device.device = Some(SchedulerResourceDomainObservation {
            domain: MemoryDomain::Device("cuda:0".to_string()),
            capacity_bytes: Some(100),
            used_bytes: Some(50),
            available_bytes: Some(50),
            floor_bytes: 5,
            source: "unit-test device observation".to_string(),
            notes: Vec::new(),
        });
        let record = scheduler
            .submit_at_with_resources(
                10,
                None,
                None,
                request(1),
                None,
                with_device.clone(),
                resource_demand(0, 40),
            )
            .expect("device reservation");
        assert_eq!(
            record.resource.reservation_state,
            SchedulerResourceReservationState::Reserved
        );
        assert_eq!(scheduler.status().resource.outstanding_device_bytes, 40);
        let selected = scheduler.select_next_with_resources(10, with_device);
        let SchedulerSelectionOutcome::Selected { record, .. } = selected else {
            panic!("expected device-reserved request selection");
        };
        assert!(scheduler
            .finish_active(record.request_id, 11, completed(1))
            .is_ok());
        assert_eq!(scheduler.status().resource.outstanding_device_bytes, 0);
        assert!(scheduler.status().resource.accounting_consistent);
    }

    #[test]
    fn resource_context_demand_uses_effective_caps_and_unknown_absolute_cap_is_conservative() {
        let context = SchedulerResourceContext {
            host_floor_bytes: 20,
            bounded_cpu_anonymous_cap_bytes: Some(80),
            bounded_cpu_min_host_available_bytes: Some(50),
            device: None,
            source_notes: Vec::new(),
        };
        let observation = SchedulerResourceObservation {
            schema_version: SCHEDULER_RESOURCE_SCHEMA_VERSION,
            observed_at_ms: 1,
            host: SchedulerResourceDomainObservation {
                domain: MemoryDomain::Host,
                capacity_bytes: Some(200),
                used_bytes: Some(50),
                available_bytes: Some(150),
                floor_bytes: 20,
                source: "unit-test".to_string(),
                notes: Vec::new(),
            },
            device: None,
            host_anonymous_used_bytes: Some(40),
            host_file_backed_used_bytes: Some(10),
            notes: Vec::new(),
        };
        let mut bounded = request(1);
        bounded.resource_limits.max_anonymous_bytes = Some(100);
        bounded.resource_limits.max_file_backed_resident_bytes = Some(30);
        bounded.resource_limits.min_host_available_bytes = Some(10);
        let demand = context.demand_for(&bounded, &observation);
        assert_eq!(demand.host_anonymous_bytes, 40);
        assert_eq!(demand.host_file_backed_bytes, 20);
        assert_eq!(demand.host_bytes(), 60);
        assert_eq!(demand.min_host_available_bytes, 50);

        let mut unknown_usage = observation;
        unknown_usage.host_anonymous_used_bytes = None;
        let demand = context.demand_for(&bounded, &unknown_usage);
        assert_eq!(demand.host_anonymous_bytes, 80);
    }

    #[test]
    fn resource_refresh_defers_selection_when_availability_drops_below_reservations() {
        let mut scheduler =
            RequestScheduler::new(RequestSchedulerConfig::default()).expect("scheduler");
        scheduler
            .submit_at_with_resources(
                10,
                None,
                None,
                request(1),
                None,
                resource_observation(10, Some(100), Some(200), 0),
                resource_demand(60, 0),
            )
            .expect("reserve");
        let dropped = resource_observation(11, Some(50), Some(200), 0);
        let decision = scheduler
            .refresh_resources(11, dropped.clone())
            .expect("decision");
        assert_eq!(
            decision.code,
            SchedulerResourceDecisionCode::SelectionDeferredReservationsExceedAvailability
        );
        match scheduler.select_next_with_resources(11, dropped) {
            SchedulerSelectionOutcome::ResourceDeferred(decision) => {
                assert_eq!(
                    decision.code,
                    SchedulerResourceDecisionCode::SelectionDeferredReservationsExceedAvailability
                );
            }
            other => panic!("expected resource deferral, got {other:?}"),
        }
        assert!(scheduler.active_request_id().is_none());
        assert_eq!(scheduler.status().resource.outstanding_host_bytes, 60);
        scheduler.cancel(1, 12).expect("cancel releases");
        assert_eq!(scheduler.status().resource.outstanding_host_bytes, 0);
        assert!(scheduler.status().resource.accounting_consistent);
    }

    #[test]
    fn resource_malformed_observation_fails_closed() {
        let mut scheduler =
            RequestScheduler::new(RequestSchedulerConfig::default()).expect("scheduler");
        let mut wrong_schema = resource_observation(10, Some(100), Some(200), 0);
        wrong_schema.schema_version = SCHEDULER_RESOURCE_SCHEMA_VERSION + 1;
        let error = scheduler
            .submit_at_with_resources(
                10,
                None,
                None,
                request(1),
                None,
                wrong_schema,
                resource_demand(10, 0),
            )
            .expect_err("wrong schema");
        assert!(matches!(
            error,
            SchedulerSubmitError::InvalidResourceObservation { .. }
        ));

        let mut wrong_domain = resource_observation(10, Some(100), Some(200), 0);
        wrong_domain.host.domain = MemoryDomain::Device("cuda:0".to_string());
        let error = scheduler
            .submit_at_with_resources(
                10,
                None,
                None,
                request(1),
                None,
                wrong_domain,
                resource_demand(10, 0),
            )
            .expect_err("wrong host domain");
        assert!(matches!(
            error,
            SchedulerSubmitError::InvalidResourceObservation { .. }
        ));

        let mut over_capacity = resource_observation(10, Some(100), Some(200), 0);
        over_capacity.host.available_bytes = Some(201);
        let error = scheduler
            .submit_at_with_resources(
                10,
                None,
                None,
                request(1),
                None,
                over_capacity,
                resource_demand(10, 0),
            )
            .expect_err("available exceeds capacity");
        assert!(matches!(
            error,
            SchedulerSubmitError::InvalidResourceObservation { .. }
        ));
        assert_eq!(scheduler.queued_count(), 0);
        assert_eq!(scheduler.status().counters.accepted, 0);
    }

    #[test]
    fn resource_device_drop_cancel_and_shutdown_release_device_reservations() {
        let mut scheduler =
            RequestScheduler::new(RequestSchedulerConfig::default()).expect("scheduler");
        let mut observation = resource_observation(10, Some(100), Some(200), 0);
        observation.device = Some(SchedulerResourceDomainObservation {
            domain: MemoryDomain::Device("cuda:0".to_string()),
            capacity_bytes: Some(100),
            used_bytes: Some(20),
            available_bytes: Some(80),
            floor_bytes: 5,
            source: "unit-test device observation".to_string(),
            notes: Vec::new(),
        });
        let reserved = scheduler
            .submit_at_with_resources(
                10,
                None,
                None,
                request(1),
                None,
                observation.clone(),
                resource_demand(0, 40),
            )
            .expect("device reservation");
        assert_eq!(
            reserved.resource.reservation_state,
            SchedulerResourceReservationState::Reserved
        );
        let mut dropped = observation;
        let device = dropped.device.as_mut().expect("device observation");
        device.used_bytes = Some(70);
        device.available_bytes = Some(30);
        let decision = scheduler
            .refresh_resources(11, dropped.clone())
            .expect("resource decision");
        assert_eq!(
            decision.code,
            SchedulerResourceDecisionCode::SelectionDeferredReservationsExceedAvailability
        );
        match scheduler.select_next_with_resources(11, dropped.clone()) {
            SchedulerSelectionOutcome::ResourceDeferred(decision) => assert_eq!(
                decision.code,
                SchedulerResourceDecisionCode::SelectionDeferredReservationsExceedAvailability
            ),
            other => panic!("expected device reservation deferral, got {other:?}"),
        }
        scheduler.cancel(1, 12).expect("cancel device reservation");
        let summary = scheduler.status().resource;
        assert_eq!(summary.outstanding_device_bytes, 0);
        assert_eq!(summary.terminal_records_with_unreleased_reservation, 0);
        assert!(summary.accounting_consistent);

        let second = scheduler
            .submit_at_with_resources(
                12,
                None,
                None,
                request(1),
                None,
                dropped.clone(),
                resource_demand(0, 20),
            )
            .expect("second device reservation");
        assert_eq!(second.request_id, 2);
        let shutdown = scheduler.shutdown_pending(13, "service_shutdown");
        assert_eq!(shutdown.len(), 1);
        assert_eq!(
            shutdown[0].resource.reservation_state,
            SchedulerResourceReservationState::Released
        );
        let summary = scheduler.status().resource;
        assert_eq!(summary.outstanding_device_bytes, 0);
        assert_eq!(summary.terminal_records_with_unreleased_reservation, 0);
        assert!(summary.accounting_consistent);
    }

    #[test]
    fn resource_policy_validation_rejects_zero_observation_age() {
        let mut config = RequestSchedulerConfig::default();
        config.resource.max_observation_age_ms = 0;
        assert!(config.validate().is_err());
    }
}
