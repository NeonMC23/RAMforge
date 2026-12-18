//! Per-device VRAM reservation ledger for RAMforge-owned GPU resources.
//!
//! This is deliberately separate from the host `MemoryBudget` /
//! `SharedMemoryBudget` ledger. VRAM capacity and host RAM capacity are
//! different physical domains and must not be merged into one numeric total.
//! The ledger tracks only allocations owned by RAMforge through public
//! forgeCORE GPU APIs (for example external paged-KV blocks); native model,
//! context and compute allocations remain native-owned and are reported
//! separately.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Mutex, MutexGuard};

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const DEVICE_BUDGET_SCHEMA_VERSION: u32 = 1;
pub const DEVICE_BUDGET_AUDIT_CAPACITY: usize = 1024;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum DeviceBudgetError {
    #[error("device budget capacity must be greater than zero")]
    InvalidCapacity,
    #[error("device budget headroom {headroom} exceeds capacity {capacity}")]
    HeadroomExceedsCapacity { capacity: u64, headroom: u64 },
    #[error(
        "device budget reservation {requested} bytes for '{name}' exceeds available {available} bytes (used={used}, capacity={capacity}, headroom={headroom})"
    )]
    InsufficientCapacity {
        name: String,
        requested: u64,
        available: u64,
        used: u64,
        capacity: u64,
        headroom: u64,
    },
    #[error("device budget reservation size must be greater than zero")]
    ZeroBytes,
    #[error("device budget reservation {0} does not exist")]
    UnknownReservation(u64),
    #[error("device budget reservation {id} is in state {state:?}, expected {expected}")]
    InvalidTransition {
        id: u64,
        state: DeviceReservationState,
        expected: &'static str,
    },
    #[error("device budget lock poisoned")]
    LockPoisoned,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceReservationState {
    Reserved,
    Committed,
    PendingRelease,
}

impl DeviceReservationState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Reserved => "reserved",
            Self::Committed => "committed",
            Self::PendingRelease => "pending-release",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceBudgetTransitionKind {
    Reserve,
    Commit,
    CancelReservation,
    MarkPendingRelease,
    FinalizeRelease,
}

impl DeviceBudgetTransitionKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Reserve => "reserve",
            Self::Commit => "commit",
            Self::CancelReservation => "cancel-reservation",
            Self::MarkPendingRelease => "mark-pending-release",
            Self::FinalizeRelease => "finalize-release",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceBudgetAuditEvent {
    pub event_id: u64,
    pub reservation_id: u64,
    pub name: String,
    pub bytes: u64,
    pub kind: DeviceBudgetTransitionKind,
    pub from_state: Option<DeviceReservationState>,
    pub to_state: Option<DeviceReservationState>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceBudgetEntry {
    pub reservation_id: u64,
    pub name: String,
    pub bytes: u64,
    pub state: DeviceReservationState,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceBudgetSnapshot {
    pub schema_version: u32,
    pub device: String,
    pub capacity_bytes: u64,
    pub headroom_bytes: u64,
    pub effective_limit_bytes: u64,
    pub reserved_bytes: u64,
    pub committed_bytes: u64,
    pub pending_release_bytes: u64,
    pub used_bytes: u64,
    pub available_bytes: u64,
    pub peak_used_bytes: u64,
    pub reservation_count: u64,
    pub committed_count: u64,
    pub pending_release_count: u64,
    pub allocation_count: u64,
    pub commit_count: u64,
    pub pending_release_transitions: u64,
    pub release_count: u64,
    pub rejection_count: u64,
    #[serde(default)]
    pub audit_events_total: u64,
    #[serde(default)]
    pub recent_transitions: Vec<DeviceBudgetAuditEvent>,
    pub entries: Vec<DeviceBudgetEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceBudgetAccountingCheck {
    pub schema_version: u32,
    pub ok: bool,
    pub expected_used_bytes: u64,
    pub tracked_used_bytes: u64,
    pub expected_entries: u64,
    pub tracked_entries: u64,
    pub issues: Vec<String>,
}

#[derive(Debug, Clone)]
struct Reservation {
    name: String,
    bytes: u64,
    state: DeviceReservationState,
}

struct Inner {
    device: String,
    capacity_bytes: u64,
    headroom_bytes: u64,
    effective_limit_bytes: u64,
    entries: BTreeMap<u64, Reservation>,
    next_id: u64,
    peak_used_bytes: u64,
    allocation_count: u64,
    commit_count: u64,
    pending_release_transitions: u64,
    release_count: u64,
    rejection_count: u64,
    audit: VecDeque<DeviceBudgetAuditEvent>,
    next_event_id: u64,
    audit_events_total: u64,
}

impl Inner {
    fn record_audit(
        &mut self,
        reservation_id: u64,
        name: &str,
        bytes: u64,
        kind: DeviceBudgetTransitionKind,
        from_state: Option<DeviceReservationState>,
        to_state: Option<DeviceReservationState>,
    ) {
        let event_id = self.next_event_id;
        self.next_event_id = self.next_event_id.saturating_add(1);
        self.audit_events_total = self.audit_events_total.saturating_add(1);
        if self.audit.len() >= DEVICE_BUDGET_AUDIT_CAPACITY {
            self.audit.pop_front();
        }
        self.audit.push_back(DeviceBudgetAuditEvent {
            event_id,
            reservation_id,
            name: name.to_string(),
            bytes,
            kind,
            from_state,
            to_state,
        });
    }

    fn totals(&self) -> (u64, u64, u64, u64) {
        let mut reserved = 0u64;
        let mut committed = 0u64;
        let mut pending = 0u64;
        for entry in self.entries.values() {
            match entry.state {
                DeviceReservationState::Reserved => reserved = reserved.saturating_add(entry.bytes),
                DeviceReservationState::Committed => {
                    committed = committed.saturating_add(entry.bytes)
                }
                DeviceReservationState::PendingRelease => {
                    pending = pending.saturating_add(entry.bytes)
                }
            }
        }
        let used = reserved.saturating_add(committed).saturating_add(pending);
        (reserved, committed, pending, used)
    }
}

/// Thread-safe owner of one device's RAMforge-owned VRAM reservations.
pub struct DeviceMemoryBudget {
    inner: Mutex<Inner>,
}

impl DeviceMemoryBudget {
    pub fn new(
        device: impl Into<String>,
        capacity_bytes: u64,
        headroom_bytes: u64,
    ) -> Result<Self, DeviceBudgetError> {
        if capacity_bytes == 0 {
            return Err(DeviceBudgetError::InvalidCapacity);
        }
        if headroom_bytes > capacity_bytes {
            return Err(DeviceBudgetError::HeadroomExceedsCapacity {
                capacity: capacity_bytes,
                headroom: headroom_bytes,
            });
        }
        Ok(Self {
            inner: Mutex::new(Inner {
                device: device.into(),
                capacity_bytes,
                headroom_bytes,
                effective_limit_bytes: capacity_bytes.saturating_sub(headroom_bytes),
                entries: BTreeMap::new(),
                next_id: 1,
                peak_used_bytes: 0,
                allocation_count: 0,
                commit_count: 0,
                pending_release_transitions: 0,
                release_count: 0,
                rejection_count: 0,
                audit: VecDeque::new(),
                next_event_id: 1,
                audit_events_total: 0,
            }),
        })
    }

    fn lock(&self) -> Result<MutexGuard<'_, Inner>, DeviceBudgetError> {
        self.inner
            .lock()
            .map_err(|_| DeviceBudgetError::LockPoisoned)
    }

    /// Reserve bytes before allocating the corresponding device buffers.
    pub fn reserve(&self, name: impl Into<String>, bytes: u64) -> Result<u64, DeviceBudgetError> {
        if bytes == 0 {
            return Err(DeviceBudgetError::ZeroBytes);
        }
        let name = name.into();
        let mut inner = self.lock()?;
        let (_, _, _, used) = inner.totals();
        let available = inner.effective_limit_bytes.saturating_sub(used);
        if bytes > available {
            inner.rejection_count = inner.rejection_count.saturating_add(1);
            return Err(DeviceBudgetError::InsufficientCapacity {
                name,
                requested: bytes,
                available,
                used,
                capacity: inner.capacity_bytes,
                headroom: inner.headroom_bytes,
            });
        }
        let id = inner.next_id;
        inner.next_id = inner.next_id.saturating_add(1);
        inner.entries.insert(
            id,
            Reservation {
                name: name.clone(),
                bytes,
                state: DeviceReservationState::Reserved,
            },
        );
        inner.record_audit(
            id,
            &name,
            bytes,
            DeviceBudgetTransitionKind::Reserve,
            None,
            Some(DeviceReservationState::Reserved),
        );
        inner.allocation_count = inner.allocation_count.saturating_add(1);
        inner.peak_used_bytes = inner.peak_used_bytes.max(used.saturating_add(bytes));
        Ok(id)
    }

    /// Mark a reserved entry as backed by committed device allocations.
    pub fn commit(&self, id: u64) -> Result<(), DeviceBudgetError> {
        let mut inner = self.lock()?;
        let entry = inner
            .entries
            .get_mut(&id)
            .ok_or(DeviceBudgetError::UnknownReservation(id))?;
        if entry.state != DeviceReservationState::Reserved {
            return Err(DeviceBudgetError::InvalidTransition {
                id,
                state: entry.state,
                expected: "reserved",
            });
        }
        entry.state = DeviceReservationState::Committed;
        let name = entry.name.clone();
        let bytes = entry.bytes;
        inner.commit_count = inner.commit_count.saturating_add(1);
        inner.record_audit(
            id,
            &name,
            bytes,
            DeviceBudgetTransitionKind::Commit,
            Some(DeviceReservationState::Reserved),
            Some(DeviceReservationState::Committed),
        );
        Ok(())
    }

    /// Roll back an uncommitted reservation (allocation/registration failed).
    pub fn cancel_reservation(&self, id: u64) -> Result<u64, DeviceBudgetError> {
        let mut inner = self.lock()?;
        let entry = inner
            .entries
            .get(&id)
            .ok_or(DeviceBudgetError::UnknownReservation(id))?;
        if entry.state != DeviceReservationState::Reserved {
            return Err(DeviceBudgetError::InvalidTransition {
                id,
                state: entry.state,
                expected: "reserved",
            });
        }
        let removed = inner
            .entries
            .remove(&id)
            .expect("entry existence checked above");
        let bytes = removed.bytes;
        inner.release_count = inner.release_count.saturating_add(1);
        inner.record_audit(
            id,
            &removed.name,
            bytes,
            DeviceBudgetTransitionKind::CancelReservation,
            Some(DeviceReservationState::Reserved),
            None,
        );
        Ok(bytes)
    }

    /// Mark a committed entry as release-requested; bytes remain charged until
    /// the native resource and owner allocations are actually gone.
    pub fn mark_pending_release(&self, id: u64) -> Result<(), DeviceBudgetError> {
        let mut inner = self.lock()?;
        let entry = inner
            .entries
            .get_mut(&id)
            .ok_or(DeviceBudgetError::UnknownReservation(id))?;
        if entry.state != DeviceReservationState::Committed {
            return Err(DeviceBudgetError::InvalidTransition {
                id,
                state: entry.state,
                expected: "committed",
            });
        }
        entry.state = DeviceReservationState::PendingRelease;
        let name = entry.name.clone();
        let bytes = entry.bytes;
        inner.pending_release_transitions = inner.pending_release_transitions.saturating_add(1);
        inner.record_audit(
            id,
            &name,
            bytes,
            DeviceBudgetTransitionKind::MarkPendingRelease,
            Some(DeviceReservationState::Committed),
            Some(DeviceReservationState::PendingRelease),
        );
        Ok(())
    }

    /// Finalize an entry whose native resource and owner buffers are gone.
    /// Accepts committed entries directly for rollback/cleanup symmetry, and
    /// pending-release entries after deferred destruction completes.
    pub fn finalize_release(&self, id: u64) -> Result<u64, DeviceBudgetError> {
        let mut inner = self.lock()?;
        let state = inner
            .entries
            .get(&id)
            .map(|entry| entry.state)
            .ok_or(DeviceBudgetError::UnknownReservation(id))?;
        if state == DeviceReservationState::Reserved {
            return Err(DeviceBudgetError::InvalidTransition {
                id,
                state,
                expected: "committed or pending-release",
            });
        }
        let removed = inner
            .entries
            .remove(&id)
            .expect("entry existence checked above");
        let bytes = removed.bytes;
        inner.release_count = inner.release_count.saturating_add(1);
        inner.record_audit(
            id,
            &removed.name,
            bytes,
            DeviceBudgetTransitionKind::FinalizeRelease,
            Some(state),
            None,
        );
        Ok(bytes)
    }

    pub fn snapshot(&self) -> Result<DeviceBudgetSnapshot, DeviceBudgetError> {
        let inner = self.lock()?;
        let (reserved, committed, pending, used) = inner.totals();
        let available = inner.effective_limit_bytes.saturating_sub(used);
        let entries = inner
            .entries
            .iter()
            .map(|(id, entry)| DeviceBudgetEntry {
                reservation_id: *id,
                name: entry.name.clone(),
                bytes: entry.bytes,
                state: entry.state,
            })
            .collect::<Vec<_>>();
        Ok(DeviceBudgetSnapshot {
            schema_version: DEVICE_BUDGET_SCHEMA_VERSION,
            device: inner.device.clone(),
            capacity_bytes: inner.capacity_bytes,
            headroom_bytes: inner.headroom_bytes,
            effective_limit_bytes: inner.effective_limit_bytes,
            reserved_bytes: reserved,
            committed_bytes: committed,
            pending_release_bytes: pending,
            used_bytes: used,
            available_bytes: available,
            peak_used_bytes: inner.peak_used_bytes,
            reservation_count: inner.entries.len() as u64,
            committed_count: inner
                .entries
                .values()
                .filter(|entry| entry.state == DeviceReservationState::Committed)
                .count() as u64,
            pending_release_count: inner
                .entries
                .values()
                .filter(|entry| entry.state == DeviceReservationState::PendingRelease)
                .count() as u64,
            allocation_count: inner.allocation_count,
            commit_count: inner.commit_count,
            pending_release_transitions: inner.pending_release_transitions,
            release_count: inner.release_count,
            rejection_count: inner.rejection_count,
            audit_events_total: inner.audit_events_total,
            recent_transitions: inner.audit.iter().cloned().collect(),
            entries,
        })
    }

    pub fn verify_accounting(&self) -> Result<DeviceBudgetAccountingCheck, DeviceBudgetError> {
        let snapshot = self.snapshot()?;
        let entry_sum = snapshot
            .entries
            .iter()
            .fold(0u64, |total, entry| total.saturating_add(entry.bytes));
        let mut issues = Vec::new();
        if entry_sum != snapshot.used_bytes {
            issues.push(format!(
                "entry byte sum {entry_sum} differs from tracked used bytes {}",
                snapshot.used_bytes
            ));
        }
        let state_sum = snapshot
            .reserved_bytes
            .saturating_add(snapshot.committed_bytes)
            .saturating_add(snapshot.pending_release_bytes);
        if state_sum != snapshot.used_bytes {
            issues.push(format!(
                "state byte sum {state_sum} differs from tracked used bytes {}",
                snapshot.used_bytes
            ));
        }
        if snapshot.entries.len() as u64 != snapshot.reservation_count {
            issues.push(format!(
                "entry count {} differs from reported count {}",
                snapshot.entries.len(),
                snapshot.reservation_count
            ));
        }
        if snapshot.used_bytes > snapshot.effective_limit_bytes {
            issues.push(format!(
                "used bytes {} exceed effective limit {}",
                snapshot.used_bytes, snapshot.effective_limit_bytes
            ));
        }
        Ok(DeviceBudgetAccountingCheck {
            schema_version: DEVICE_BUDGET_SCHEMA_VERSION,
            ok: issues.is_empty(),
            expected_used_bytes: entry_sum,
            tracked_used_bytes: snapshot.used_bytes,
            expected_entries: snapshot.entries.len() as u64,
            tracked_entries: snapshot.reservation_count,
            issues,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserves_commits_and_rejects_over_limit() {
        let budget = DeviceMemoryBudget::new("cuda:0", 1000, 200).unwrap();
        let id = budget.reserve("block:1", 600).unwrap();
        assert_eq!(budget.snapshot().unwrap().reserved_bytes, 600);
        budget.commit(id).unwrap();
        let snapshot = budget.snapshot().unwrap();
        assert_eq!(snapshot.committed_bytes, 600);
        assert_eq!(snapshot.reserved_bytes, 0);
        assert_eq!(snapshot.available_bytes, 200);
        let error = budget.reserve("block:2", 201).unwrap_err();
        assert!(matches!(
            error,
            DeviceBudgetError::InsufficientCapacity { .. }
        ));
        assert_eq!(budget.snapshot().unwrap().used_bytes, 600);
    }

    #[test]
    fn pending_release_stays_charged_until_finalized() {
        let budget = DeviceMemoryBudget::new("cuda:0", 1024, 0).unwrap();
        let id = budget.reserve("block:1", 512).unwrap();
        budget.commit(id).unwrap();
        budget.mark_pending_release(id).unwrap();
        let pending = budget.snapshot().unwrap();
        assert_eq!(pending.pending_release_bytes, 512);
        assert_eq!(pending.used_bytes, 512);
        assert_eq!(pending.available_bytes, 512);
        assert!(pending.release_count == 0);
        assert_eq!(budget.finalize_release(id).unwrap(), 512);
        let final_snapshot = budget.snapshot().unwrap();
        assert_eq!(final_snapshot.used_bytes, 0);
        assert_eq!(final_snapshot.release_count, 1);
        assert!(budget.verify_accounting().unwrap().ok);
    }

    #[test]
    fn cancel_and_accounting_recover_to_zero() {
        let budget = DeviceMemoryBudget::new("cuda:0", 4096, 1024).unwrap();
        let first = budget.reserve("block:1", 1024).unwrap();
        budget.commit(first).unwrap();
        let second = budget.reserve("block:2", 1024).unwrap();
        budget.cancel_reservation(second).unwrap();
        budget.mark_pending_release(first).unwrap();
        budget.finalize_release(first).unwrap();
        let snapshot = budget.snapshot().unwrap();
        assert_eq!(snapshot.used_bytes, 0);
        assert_eq!(snapshot.peak_used_bytes, 2048);
        assert_eq!(snapshot.available_bytes, 3072);
        let check = budget.verify_accounting().unwrap();
        assert!(check.ok, "{:?}", check.issues);
    }

    #[test]
    fn transitions_are_auditable_and_rollbacks_are_clean() {
        let budget = DeviceMemoryBudget::new("cuda:0", 4096, 512).unwrap();
        let committed = budget.reserve("block:1", 1024).unwrap();
        budget.commit(committed).unwrap();
        budget.mark_pending_release(committed).unwrap();
        budget.finalize_release(committed).unwrap();
        let cancelled = budget.reserve("block:2", 512).unwrap();
        budget.cancel_reservation(cancelled).unwrap();
        let snapshot = budget.snapshot().unwrap();
        assert_eq!(snapshot.used_bytes, 0);
        assert_eq!(snapshot.audit_events_total, 6);
        let kinds = snapshot
            .recent_transitions
            .iter()
            .map(|event| event.kind)
            .collect::<Vec<_>>();
        assert_eq!(
            kinds,
            vec![
                DeviceBudgetTransitionKind::Reserve,
                DeviceBudgetTransitionKind::Commit,
                DeviceBudgetTransitionKind::MarkPendingRelease,
                DeviceBudgetTransitionKind::FinalizeRelease,
                DeviceBudgetTransitionKind::Reserve,
                DeviceBudgetTransitionKind::CancelReservation,
            ]
        );
        assert!(snapshot
            .recent_transitions
            .windows(2)
            .all(|pair| pair[0].event_id < pair[1].event_id));
        assert!(budget.verify_accounting().unwrap().ok);
    }

    #[test]
    fn invalid_transitions_and_configuration_are_typed() {
        assert!(matches!(
            DeviceMemoryBudget::new("cuda:0", 0, 0),
            Err(DeviceBudgetError::InvalidCapacity)
        ));
        assert!(matches!(
            DeviceMemoryBudget::new("cuda:0", 100, 101),
            Err(DeviceBudgetError::HeadroomExceedsCapacity { .. })
        ));
        let budget = DeviceMemoryBudget::new("cuda:0", 100, 0).unwrap();
        let id = budget.reserve("block:1", 10).unwrap();
        assert!(matches!(
            budget.finalize_release(id),
            Err(DeviceBudgetError::InvalidTransition { .. })
        ));
        assert!(matches!(
            budget.reserve("zero", 0),
            Err(DeviceBudgetError::ZeroBytes)
        ));
    }
}
