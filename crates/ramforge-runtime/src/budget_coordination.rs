//! Combined diagnostic coordination over host RAM and per-device VRAM budgets.
//!
//! The underlying ledgers remain separate authorities:
//! - [`SharedMemoryBudget`] / [`MemoryBudget`] own host-memory charges.
//! - [`DeviceMemoryBudget`] owns RAMforge-owned GPU allocations.
//!
//! This module only snapshots and coordinates those ledgers. It never moves
//! bytes between host and device capacity, never fabricates host charges for a
//! GPU-only path, and never claims that native model/context/compute
//! allocations are included in either RAMforge ledger.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::device_budget::{
    DeviceBudgetAccountingCheck, DeviceBudgetError, DeviceBudgetSnapshot, DeviceMemoryBudget,
};
use crate::shared_budget::{
    classify_charge_name, BudgetCategory, SharedBudgetError, SharedBudgetSnapshot,
    SharedMemoryBudget,
};

pub const BUDGET_COORDINATION_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Error)]
pub enum BudgetCoordinationError {
    #[error("host budget error: {0}")]
    Host(#[from] SharedBudgetError),
    #[error("device budget error: {0}")]
    Device(#[from] DeviceBudgetError),
    #[error("budget coordination lock poisoned")]
    LockPoisoned,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostBudgetMetricSupport {
    pub total_bytes: bool,
    pub used_bytes: bool,
    pub peak_used_bytes: bool,
    pub available_bytes: bool,
    pub allocation_entries: bool,
    pub reserved_state: bool,
    pub committed_state: bool,
    pub pending_release_state: bool,
    pub notes: Vec<String>,
}

impl HostBudgetMetricSupport {
    pub fn current() -> Self {
        Self {
            total_bytes: true,
            used_bytes: true,
            peak_used_bytes: true,
            available_bytes: true,
            allocation_entries: true,
            reserved_state: false,
            committed_state: false,
            pending_release_state: false,
            notes: vec![
                "SharedMemoryBudget exposes total/used/peak/available and named charges; reserved is an alias for used and there are no separate reserved/committed/pending-release host lifecycle states"
                    .to_string(),
            ],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostBudgetEntry {
    pub name: String,
    pub bytes: u64,
    pub category: BudgetCategory,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostBudgetView {
    pub attached: bool,
    pub snapshot: Option<SharedBudgetSnapshot>,
    pub entries: Vec<HostBudgetEntry>,
    pub supported_metrics: HostBudgetMetricSupport,
    pub limitation: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceBudgetView {
    pub device: String,
    pub snapshot: DeviceBudgetSnapshot,
    pub accounting: DeviceBudgetAccountingCheck,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostDeviceBudgetSnapshot {
    pub schema_version: u32,
    pub host: HostBudgetView,
    pub devices: Vec<DeviceBudgetView>,
    /// Native model/context/compute allocations are owned by forgeCORE and
    /// are outside both RAMforge ledgers.
    pub native_model_context_allocations_included: bool,
    pub native_allocations_note: String,
    pub coordination_notes: Vec<String>,
}

struct CoordinatorInner {
    host: Option<Arc<SharedMemoryBudget>>,
    devices: BTreeMap<String, Arc<DeviceMemoryBudget>>,
}

/// Thread-safe coordination view over one optional host ledger and zero or
/// more per-device VRAM ledgers.
pub struct BudgetCoordinator {
    inner: Mutex<CoordinatorInner>,
}

impl BudgetCoordinator {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(CoordinatorInner {
                host: None,
                devices: BTreeMap::new(),
            }),
        }
    }

    pub fn with_host_budget(host: Arc<SharedMemoryBudget>) -> Self {
        let coordinator = Self::new();
        let _ = coordinator.attach_host_budget(host);
        coordinator
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, CoordinatorInner>, BudgetCoordinationError> {
        self.inner
            .lock()
            .map_err(|_| BudgetCoordinationError::LockPoisoned)
    }

    /// Attach or replace the host ledger. Returns any previous host ledger.
    pub fn attach_host_budget(
        &self,
        host: Arc<SharedMemoryBudget>,
    ) -> Result<Option<Arc<SharedMemoryBudget>>, BudgetCoordinationError> {
        let mut inner = self.lock()?;
        Ok(inner.host.replace(host))
    }

    pub fn detach_host_budget(
        &self,
    ) -> Result<Option<Arc<SharedMemoryBudget>>, BudgetCoordinationError> {
        let mut inner = self.lock()?;
        Ok(inner.host.take())
    }

    pub fn host_budget(&self) -> Result<Option<Arc<SharedMemoryBudget>>, BudgetCoordinationError> {
        Ok(self.lock()?.host.clone())
    }

    /// Attach or replace one per-device VRAM ledger. Returns any previous
    /// ledger registered under the same device label.
    pub fn attach_device_budget(
        &self,
        device: impl Into<String>,
        budget: Arc<DeviceMemoryBudget>,
    ) -> Result<Option<Arc<DeviceMemoryBudget>>, BudgetCoordinationError> {
        let mut inner = self.lock()?;
        Ok(inner
            .devices
            .insert(device.into(), budget))
    }

    pub fn detach_device_budget(
        &self,
        device: &str,
    ) -> Result<Option<Arc<DeviceMemoryBudget>>, BudgetCoordinationError> {
        let mut inner = self.lock()?;
        Ok(inner.devices.remove(device))
    }

    pub fn device_budget(
        &self,
        device: &str,
    ) -> Result<Option<Arc<DeviceMemoryBudget>>, BudgetCoordinationError> {
        Ok(self.lock()?.devices.get(device).cloned())
    }

    pub fn device_names(&self) -> Result<Vec<String>, BudgetCoordinationError> {
        Ok(self.lock()?.devices.keys().cloned().collect())
    }

    pub fn snapshot(&self) -> Result<HostDeviceBudgetSnapshot, BudgetCoordinationError> {
        // Clone ledger Arcs while holding the short coordinator lock, then
        // query each ledger without nesting coordinator and ledger locks.
        let (host, devices) = {
            let inner = self.lock()?;
            (inner.host.clone(), inner.devices.clone())
        };
        let host_view = match host {
            Some(host) => {
                let snapshot = host.snapshot()?;
                let entries = host.with_budget(|budget| {
                    budget
                        .allocations()
                        .iter()
                        .map(|(name, bytes)| HostBudgetEntry {
                            name: name.clone(),
                            bytes: *bytes,
                            category: classify_charge_name(name),
                        })
                        .collect::<Vec<_>>()
                })?;
                HostBudgetView {
                    attached: true,
                    snapshot: Some(snapshot),
                    entries,
                    supported_metrics: HostBudgetMetricSupport::current(),
                    limitation: None,
                }
            }
            None => HostBudgetView {
                attached: false,
                snapshot: None,
                entries: Vec::new(),
                supported_metrics: HostBudgetMetricSupport::current(),
                limitation: Some(
                    "no host SharedMemoryBudget is attached to this service/path; host ledger values are absent rather than fabricated"
                        .to_string(),
                ),
            },
        };
        let mut device_views = Vec::with_capacity(devices.len());
        for (label, budget) in devices {
            let snapshot = budget.snapshot()?;
            let accounting = budget.verify_accounting()?;
            device_views.push(DeviceBudgetView {
                device: label,
                snapshot,
                accounting,
            });
        }
        Ok(HostDeviceBudgetSnapshot {
            schema_version: BUDGET_COORDINATION_SCHEMA_VERSION,
            host: host_view,
            devices: device_views,
            native_model_context_allocations_included: false,
            native_allocations_note:
                "forgeCORE native model/context/compute allocations remain native-owned and are outside both RAMforge ledgers"
                    .to_string(),
            coordination_notes: vec![
                "host MemoryBudget/SharedMemoryBudget and device DeviceMemoryBudget remain separate accounting authorities"
                    .to_string(),
                "no bytes are transferred between host and device capacity, and GPU-only operations create no host charges"
                    .to_string(),
                "device reservations remain charged through reserved, committed and pending-release states until finalized"
                    .to_string(),
            ],
        })
    }

    pub fn verify_accounting(
        &self,
    ) -> Result<HostDeviceBudgetSnapshot, BudgetCoordinationError> {
        self.snapshot()
    }
}

impl Default for BudgetCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device_budget::{DeviceBudgetTransitionKind, DeviceReservationState};

    #[test]
    fn combined_snapshot_preserves_separate_host_and_device_ledgers() {
        let host = Arc::new(SharedMemoryBudget::new(1000).unwrap());
        host.allocate("weight_stream:1:unit:expert:0:0", 300)
            .unwrap();
        let device = Arc::new(DeviceMemoryBudget::new("cuda:0", 2048, 128).unwrap());
        let reservation = device.reserve("kv:gpu:0:block:1", 1024).unwrap();
        device.commit(reservation).unwrap();
        let coordinator = BudgetCoordinator::with_host_budget(host.clone());
        coordinator
            .attach_device_budget("cuda:0", device.clone())
            .unwrap();
        let snapshot = coordinator.snapshot().unwrap();
        let host_snapshot = snapshot.host.snapshot.as_ref().unwrap();
        assert!(snapshot.host.attached);
        assert_eq!(host_snapshot.used_bytes, 300);
        assert_eq!(host_snapshot.available_bytes, 700);
        assert_eq!(snapshot.host.entries.len(), 1);
        assert_eq!(snapshot.host.entries[0].category, BudgetCategory::Experts);
        assert!(!snapshot.host.supported_metrics.reserved_state);
        assert_eq!(snapshot.devices.len(), 1);
        assert_eq!(snapshot.devices[0].device, "cuda:0");
        assert_eq!(snapshot.devices[0].snapshot.committed_bytes, 1024);
        assert_eq!(snapshot.devices[0].snapshot.used_bytes, 1024);
        assert_eq!(snapshot.devices[0].snapshot.available_bytes, 896);
        assert!(snapshot.devices[0].accounting.ok);
        assert!(!snapshot.native_model_context_allocations_included);
        // Host ledger is unaffected by device activity.
        assert_eq!(host.used_bytes().unwrap(), 300);
        // Failed device reservation does not alter either ledger.
        assert!(device.reserve("too-large", 1000).is_err());
        let after = coordinator.snapshot().unwrap();
        assert_eq!(after.devices[0].snapshot.used_bytes, 1024);
        assert_eq!(after.host.snapshot.unwrap().used_bytes, 300);
        assert_eq!(after.devices[0].snapshot.rejection_count, 1);
    }

    #[test]
    fn absent_host_and_pending_release_are_explicit_and_audited() {
        let device = Arc::new(DeviceMemoryBudget::new("cuda:0", 1024, 0).unwrap());
        let id = device.reserve("kv:gpu:0:block:2", 512).unwrap();
        device.commit(id).unwrap();
        device.mark_pending_release(id).unwrap();
        let coordinator = BudgetCoordinator::new();
        coordinator
            .attach_device_budget("cuda:0", device.clone())
            .unwrap();
        let snapshot = coordinator.snapshot().unwrap();
        assert!(!snapshot.host.attached);
        assert!(snapshot.host.snapshot.is_none());
        assert!(snapshot.host.entries.is_empty());
        assert!(snapshot.host.limitation.is_some());
        let view = &snapshot.devices[0];
        assert_eq!(view.snapshot.pending_release_bytes, 512);
        assert_eq!(view.snapshot.used_bytes, 512);
        assert_eq!(view.snapshot.available_bytes, 512);
        let kinds = view
            .snapshot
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
            ]
        );
        assert_eq!(
            view.snapshot.recent_transitions[2].to_state,
            Some(DeviceReservationState::PendingRelease)
        );
        device.finalize_release(id).unwrap();
        let after = coordinator.snapshot().unwrap();
        assert_eq!(after.devices[0].snapshot.used_bytes, 0);
        assert_eq!(after.devices[0].snapshot.pending_release_bytes, 0);
    }

    #[test]
    fn multiple_devices_are_sorted_and_removable() {
        let first = Arc::new(DeviceMemoryBudget::new("cuda:0", 1024, 0).unwrap());
        let second = Arc::new(DeviceMemoryBudget::new("cuda:1", 2048, 0).unwrap());
        let coordinator = BudgetCoordinator::new();
        coordinator.attach_device_budget("cuda:1", second).unwrap();
        coordinator.attach_device_budget("cuda:0", first).unwrap();
        assert_eq!(
            coordinator.device_names().unwrap(),
            vec!["cuda:0".to_string(), "cuda:1".to_string()]
        );
        assert!(coordinator
            .detach_device_budget("cuda:0")
            .unwrap()
            .is_some());
        let snapshot = coordinator.snapshot().unwrap();
        assert_eq!(snapshot.devices.len(), 1);
        assert_eq!(snapshot.devices[0].device, "cuda:1");
    }
}
