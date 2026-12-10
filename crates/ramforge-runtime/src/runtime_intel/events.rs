//! Bounded runtime events and safe-boundary replanning records.
//!
//! Events describe what happened. A replan record describes the decision that
//! may be taken at a safe boundary. Neither type mutates a committed native
//! operation; the continuous/scheduler loop applies future decisions only.

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

pub const EVENT_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeEventKind {
    RequestArrival,
    RequestAdmission,
    RequestCompletion,
    RequestCancellation,
    QueuePressure,
    MemoryPressure,
    PerformanceDeviation,
    PredictionConfidenceDegraded,
    Adaptation,
    ReservationRelease,
    ExperimentCompleted,
    CandidatePromoted,
    RegressionDetected,
    RollbackCompleted,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeEvent {
    pub schema_version: u32,
    pub event_id: String,
    pub kind: RuntimeEventKind,
    pub at_unix_ms: Option<u64>,
    pub session_id: String,
    pub request_id: Option<u64>,
    pub plan_id: Option<String>,
    pub source: String,
    pub dedup_key: String,
    pub safe_boundary: bool,
    #[serde(default)]
    pub priority: u8,
    pub observed: BTreeMap<String, String>,
    pub confidence_bps: Option<u16>,
    pub provenance: Vec<String>,
    pub occurrences: u32,
    pub first_at_unix_ms: Option<u64>,
    pub last_at_unix_ms: Option<u64>,
}

impl RuntimeEvent {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != EVENT_SCHEMA_VERSION {
            return Err(format!(
                "unsupported runtime event schema {}",
                self.schema_version
            ));
        }
        if self.event_id.trim().is_empty()
            || self.dedup_key.trim().is_empty()
            || self.session_id.trim().is_empty()
        {
            return Err("runtime event identity is empty".to_string());
        }
        if self.occurrences == 0 {
            return Err("runtime event has zero occurrences".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct EventQueueStats {
    pub emitted: u64,
    pub accepted: u64,
    pub coalesced: u64,
    pub dropped: u64,
    pub retained: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventPushOutcome {
    Accepted,
    Coalesced,
    Dropped,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeEventQueue {
    pub capacity: usize,
    pub min_interval_ms: u64,
    events: VecDeque<RuntimeEvent>,
    index: BTreeMap<String, usize>,
    stats: EventQueueStats,
}

impl RuntimeEventQueue {
    pub fn new(capacity: usize, min_interval_ms: u64) -> Self {
        Self {
            capacity: capacity.max(1),
            min_interval_ms,
            events: VecDeque::new(),
            index: BTreeMap::new(),
            stats: EventQueueStats::default(),
        }
    }

    pub fn push(&mut self, mut event: RuntimeEvent) -> EventPushOutcome {
        self.stats.emitted = self.stats.emitted.saturating_add(1);
        if event.validate().is_err() {
            self.stats.dropped = self.stats.dropped.saturating_add(1);
            return EventPushOutcome::Dropped;
        }
        if let Some(position) = self.index.get(&event.dedup_key).copied() {
            if let Some(existing) = self.events.get_mut(position) {
                let within_interval = event
                    .at_unix_ms
                    .zip(existing.last_at_unix_ms)
                    .map(|(now, last)| now.saturating_sub(last) < self.min_interval_ms)
                    .unwrap_or(true);
                if within_interval {
                    existing.occurrences = existing.occurrences.saturating_add(1);
                    existing.last_at_unix_ms = event.at_unix_ms;
                    for (key, value) in std::mem::take(&mut event.observed) {
                        existing.observed.insert(key, value);
                    }
                    self.stats.coalesced = self.stats.coalesced.saturating_add(1);
                    self.stats.retained = self.events.len() as u64;
                    return EventPushOutcome::Coalesced;
                }
            }
        }
        while self.events.len() >= self.capacity {
            let lowest = self
                .events
                .iter()
                .enumerate()
                .min_by_key(|(_, existing)| existing.priority)
                .map(|(index, _)| index)
                .unwrap_or(0);
            let lowest_priority = self
                .events
                .get(lowest)
                .map(|existing| existing.priority)
                .unwrap_or(0);
            if event.priority < lowest_priority {
                self.stats.dropped = self.stats.dropped.saturating_add(1);
                return EventPushOutcome::Dropped;
            }
            if let Some(dropped) = self.events.remove(lowest) {
                self.index.remove(&dropped.dedup_key);
                self.stats.dropped = self.stats.dropped.saturating_add(1);
            }
        }
        event.occurrences = 1;
        event.first_at_unix_ms = event.at_unix_ms;
        event.last_at_unix_ms = event.at_unix_ms;
        self.index
            .insert(event.dedup_key.clone(), self.events.len());
        self.events.push_back(event);
        self.stats.accepted = self.stats.accepted.saturating_add(1);
        self.stats.retained = self.events.len() as u64;
        EventPushOutcome::Accepted
    }

    pub fn events(&self) -> &VecDeque<RuntimeEvent> {
        &self.events
    }

    pub fn stats(&self) -> EventQueueStats {
        self.stats
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplanBoundary {
    BeforeAdmission,
    BetweenDecodeIterations,
    AfterCompletion,
    AfterReservationRelease,
    AfterExperiment,
    NotSafe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplanAction {
    NoOp,
    AdmitAtBoundary,
    ReleaseReservation,
    AdjustPrefillBudget,
    RejectExpansion,
    ReplanOptimization,
    RollbackCandidate,
    Abstain,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplanRecord {
    pub schema_version: u32,
    pub event_id: String,
    pub kind: RuntimeEventKind,
    pub boundary: ReplanBoundary,
    pub action: ReplanAction,
    pub rationale: String,
    pub committed_operations_unchanged: bool,
    pub at_unix_ms: Option<u64>,
}

/// Decide a bounded next action from one event. This never mutates committed
/// native work; it only states what the next safe boundary may do.
pub fn decide_replan(event: &RuntimeEvent, admission_possible: bool) -> ReplanRecord {
    let boundary = if !event.safe_boundary {
        ReplanBoundary::NotSafe
    } else {
        match event.kind {
            RuntimeEventKind::RequestArrival | RuntimeEventKind::QueuePressure => {
                ReplanBoundary::BeforeAdmission
            }
            RuntimeEventKind::RequestCompletion | RuntimeEventKind::RequestCancellation => {
                ReplanBoundary::AfterCompletion
            }
            RuntimeEventKind::ReservationRelease => ReplanBoundary::AfterReservationRelease,
            RuntimeEventKind::ExperimentCompleted
            | RuntimeEventKind::CandidatePromoted
            | RuntimeEventKind::RegressionDetected
            | RuntimeEventKind::RollbackCompleted => ReplanBoundary::AfterExperiment,
            _ => ReplanBoundary::BetweenDecodeIterations,
        }
    };
    let (action, rationale) = match boundary {
        ReplanBoundary::NotSafe => (
            ReplanAction::Abstain,
            "event is not at a safe replanning boundary".to_string(),
        ),
        _ => match event.kind {
            RuntimeEventKind::RequestArrival | RuntimeEventKind::QueuePressure => {
                if admission_possible {
                    (
                        ReplanAction::AdmitAtBoundary,
                        "admit eligible work at the next admission boundary".to_string(),
                    )
                } else {
                    (
                        ReplanAction::Abstain,
                        "admission is currently blocked by a hard limit".to_string(),
                    )
                }
            }
            RuntimeEventKind::RequestCompletion => (
                ReplanAction::ReleaseReservation,
                "release the completed request's reservation and reuse the slot".to_string(),
            ),
            RuntimeEventKind::RequestCancellation => (
                ReplanAction::ReleaseReservation,
                "cancellation releases only the affected sequence at the boundary".to_string(),
            ),
            RuntimeEventKind::ReservationRelease => (
                ReplanAction::AdmitAtBoundary,
                "a released reservation may allow pending work at the next boundary".to_string(),
            ),
            RuntimeEventKind::PerformanceDeviation => (
                ReplanAction::AdjustPrefillBudget,
                "measured deviation may adjust the bounded prefill budget".to_string(),
            ),
            RuntimeEventKind::MemoryPressure => (
                ReplanAction::RejectExpansion,
                "memory pressure forbids admitting more work".to_string(),
            ),
            RuntimeEventKind::PredictionConfidenceDegraded => (
                ReplanAction::Abstain,
                "prediction confidence is insufficient for an automatic change".to_string(),
            ),
            RuntimeEventKind::ExperimentCompleted => (
                ReplanAction::ReplanOptimization,
                "experiment evidence is ready for post-experiment GEP arbitration".to_string(),
            ),
            RuntimeEventKind::CandidatePromoted => (
                ReplanAction::NoOp,
                "the candidate was already applied at this boundary".to_string(),
            ),
            RuntimeEventKind::RegressionDetected => (
                ReplanAction::RollbackCandidate,
                "regression evidence may trigger policy-controlled recovery".to_string(),
            ),
            RuntimeEventKind::RollbackCompleted => (
                ReplanAction::NoOp,
                "the recovery outcome is already applied".to_string(),
            ),
            RuntimeEventKind::Adaptation | RuntimeEventKind::RequestAdmission => (
                ReplanAction::NoOp,
                "the decision is already applied at this boundary".to_string(),
            ),
        },
    };
    ReplanRecord {
        schema_version: EVENT_SCHEMA_VERSION,
        event_id: event.event_id.clone(),
        kind: event.kind,
        boundary,
        action,
        rationale,
        committed_operations_unchanged: true,
        at_unix_ms: event.at_unix_ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(kind: RuntimeEventKind, key: &str, at: u64, safe: bool) -> RuntimeEvent {
        RuntimeEvent {
            schema_version: EVENT_SCHEMA_VERSION,
            event_id: format!("evt-{key}-{at}"),
            kind,
            at_unix_ms: Some(at),
            session_id: "session".to_string(),
            request_id: Some(1),
            plan_id: Some("plan".to_string()),
            source: "test".to_string(),
            dedup_key: key.to_string(),
            safe_boundary: safe,
            priority: 100,
            observed: BTreeMap::new(),
            confidence_bps: Some(9_000),
            provenance: vec!["test".to_string()],
            occurrences: 1,
            first_at_unix_ms: Some(at),
            last_at_unix_ms: Some(at),
        }
    }

    #[test]
    fn equivalent_events_coalesce_within_the_interval() {
        let mut queue = RuntimeEventQueue::new(4, 100);
        assert_eq!(
            queue.push(event(RuntimeEventKind::RequestArrival, "arrival:1", 0, true)),
            EventPushOutcome::Accepted
        );
        assert_eq!(
            queue.push(event(RuntimeEventKind::RequestArrival, "arrival:1", 10, true)),
            EventPushOutcome::Coalesced
        );
        assert_eq!(queue.events().len(), 1);
        assert_eq!(queue.events()[0].occurrences, 2);
    }

    #[test]
    fn event_queue_is_bounded_and_drops_oldest() {
        let mut queue = RuntimeEventQueue::new(2, 0);
        queue.push(event(RuntimeEventKind::RequestArrival, "a", 0, true));
        queue.push(event(RuntimeEventKind::RequestCompletion, "b", 1, true));
        queue.push(event(RuntimeEventKind::QueuePressure, "c", 2, true));
        assert_eq!(queue.events().len(), 2);
        assert_eq!(queue.stats().dropped, 1);
    }

    #[test]
    fn unsafe_event_abstains_without_mutating_committed_state() {
        let record = decide_replan(
            &event(RuntimeEventKind::RequestArrival, "a", 0, false),
            true,
        );
        assert_eq!(record.boundary, ReplanBoundary::NotSafe);
        assert_eq!(record.action, ReplanAction::Abstain);
        assert!(record.committed_operations_unchanged);
    }

    #[test]
    fn memory_pressure_rejects_expansion() {
        let record = decide_replan(
            &event(RuntimeEventKind::MemoryPressure, "mem", 0, true),
            true,
        );
        assert_eq!(record.action, ReplanAction::RejectExpansion);
    }

    #[test]
    fn arrival_without_admission_capacity_abstains() {
        let record = decide_replan(
            &event(RuntimeEventKind::RequestArrival, "a", 0, true),
            false,
        );
        assert_eq!(record.action, ReplanAction::Abstain);
    }

    #[test]
    fn high_priority_events_survive_queue_saturation() {
        let mut queue = RuntimeEventQueue::new(1, 0);
        let mut low = event(RuntimeEventKind::RequestArrival, "low", 0, true);
        low.priority = 10;
        queue.push(low);
        let mut high = event(RuntimeEventKind::MemoryPressure, "high", 1, true);
        high.priority = 200;
        assert_eq!(queue.push(high), EventPushOutcome::Accepted);
        assert_eq!(queue.events().len(), 1);
        assert_eq!(queue.events()[0].dedup_key, "high");
        let mut lower = event(RuntimeEventKind::Adaptation, "lower", 2, true);
        lower.priority = 5;
        assert_eq!(queue.push(lower), EventPushOutcome::Dropped);
    }
}
