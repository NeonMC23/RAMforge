//! Persistent memory snapshots, plans, calibration runs, MoE profiles and
//! measured transfer primitives.

use serde::{Deserialize, Serialize};

use super::moe::MoeWorkingSet;
use super::transfer::TransferMeasurement;
use super::types::{MemoryPlan, MemorySnapshot, MEMORY_INTEL_SCHEMA_VERSION};

pub const MEMORY_REGISTRY_SCHEMA_VERSION: u32 = 1;
pub const MAX_MEMORY_SNAPSHOTS: usize = 10_000;
pub const MAX_MEMORY_PLANS: usize = 2_000;
pub const MAX_MEMORY_CALIBRATIONS: usize = 5_000;
pub const MAX_MOE_PROFILES: usize = 1_000;
pub const MAX_TRANSFER_MEASUREMENTS: usize = 1_000;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryCalibrationRun {
    pub schema_version: u32,
    pub run_id: String,
    pub model_fingerprint: Option<String>,
    pub hardware_fingerprint: String,
    pub mode: String,
    pub contexts: Vec<u32>,
    pub snapshot_ids: Vec<String>,
    pub status: String,
    pub reason: String,
    pub started_at_unix_ms: Option<u64>,
    pub finished_at_unix_ms: Option<u64>,
    pub notes: Vec<String>,
}

impl MemoryCalibrationRun {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != MEMORY_REGISTRY_SCHEMA_VERSION {
            return Err(format!(
                "unsupported memory calibration schema {}",
                self.schema_version
            ));
        }
        if self.run_id.is_empty() || self.status.is_empty() {
            return Err("memory calibration identity is empty".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryRegistry {
    pub schema_version: u32,
    pub snapshots: Vec<MemorySnapshot>,
    pub plans: Vec<MemoryPlan>,
    pub calibrations: Vec<MemoryCalibrationRun>,
    pub moe_profiles: Vec<MoeWorkingSet>,
    pub transfers: Vec<TransferMeasurement>,
}

impl Default for MemoryRegistry {
    fn default() -> Self {
        Self {
            schema_version: MEMORY_REGISTRY_SCHEMA_VERSION,
            snapshots: Vec::new(),
            plans: Vec::new(),
            calibrations: Vec::new(),
            moe_profiles: Vec::new(),
            transfers: Vec::new(),
        }
    }
}

impl MemoryRegistry {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != MEMORY_REGISTRY_SCHEMA_VERSION {
            return Err(format!(
                "unsupported memory registry schema {}",
                self.schema_version
            ));
        }
        if self.snapshots.len() > MAX_MEMORY_SNAPSHOTS
            || self.plans.len() > MAX_MEMORY_PLANS
            || self.calibrations.len() > MAX_MEMORY_CALIBRATIONS
            || self.moe_profiles.len() > MAX_MOE_PROFILES
            || self.transfers.len() > MAX_TRANSFER_MEASUREMENTS
        {
            return Err("memory registry exceeds a bounded collection".to_string());
        }
        for snapshot in &self.snapshots {
            snapshot.validate()?;
        }
        for plan in &self.plans {
            plan.validate()?;
        }
        for run in &self.calibrations {
            run.validate()?;
        }
        Ok(())
    }

    pub fn record_snapshot(&mut self, snapshot: MemorySnapshot) -> Result<(), String> {
        snapshot.validate()?;
        if let Some(existing) = self
            .snapshots
            .iter_mut()
            .find(|existing| existing.snapshot_id == snapshot.snapshot_id)
        {
            *existing = snapshot;
        } else {
            self.snapshots.push(snapshot);
        }
        if self.snapshots.len() > MAX_MEMORY_SNAPSHOTS {
            let excess = self.snapshots.len() - MAX_MEMORY_SNAPSHOTS;
            self.snapshots.drain(0..excess);
        }
        Ok(())
    }

    pub fn record_plan(&mut self, plan: MemoryPlan) -> Result<(), String> {
        plan.validate()?;
        self.plans.push(plan);
        if self.plans.len() > MAX_MEMORY_PLANS {
            let excess = self.plans.len() - MAX_MEMORY_PLANS;
            self.plans.drain(0..excess);
        }
        Ok(())
    }

    pub fn record_calibration(&mut self, run: MemoryCalibrationRun) -> Result<(), String> {
        run.validate()?;
        self.calibrations.push(run);
        if self.calibrations.len() > MAX_MEMORY_CALIBRATIONS {
            let excess = self.calibrations.len() - MAX_MEMORY_CALIBRATIONS;
            self.calibrations.drain(0..excess);
        }
        Ok(())
    }

    pub fn record_moe_profile(&mut self, profile: MoeWorkingSet) {
        self.moe_profiles.push(profile);
        if self.moe_profiles.len() > MAX_MOE_PROFILES {
            let excess = self.moe_profiles.len() - MAX_MOE_PROFILES;
            self.moe_profiles.drain(0..excess);
        }
    }

    pub fn record_transfer(&mut self, measurement: TransferMeasurement) {
        self.transfers.push(measurement);
        if self.transfers.len() > MAX_TRANSFER_MEASUREMENTS {
            let excess = self.transfers.len() - MAX_TRANSFER_MEASUREMENTS;
            self.transfers.drain(0..excess);
        }
    }

    pub fn latest_snapshot_for(&self, model_fingerprint: &str) -> Option<&MemorySnapshot> {
        self.snapshots
            .iter()
            .filter(|snapshot| snapshot.model_fingerprint.as_deref() == Some(model_fingerprint))
            .max_by_key(|snapshot| snapshot.captured_at_unix_ms)
    }

    /// Bound historical memory evidence. Newest records are retained.
    pub fn prune(&mut self, max_snapshots: usize, max_plans: usize) -> usize {
        let before = self.snapshots.len();
        if self.snapshots.len() > max_snapshots {
            self.snapshots
                .sort_by(|left, right| left.captured_at_unix_ms.cmp(&right.captured_at_unix_ms));
            let excess = self.snapshots.len() - max_snapshots;
            self.snapshots.drain(0..excess);
        }
        if self.plans.len() > max_plans {
            let excess = self.plans.len() - max_plans;
            self.plans.drain(0..excess);
        }
        before.saturating_sub(self.snapshots.len())
    }

    pub fn merge(&mut self, other: &MemoryRegistry) -> Result<(), String> {
        for snapshot in &other.snapshots {
            self.record_snapshot(snapshot.clone())?;
        }
        for plan in &other.plans {
            if !self.plans.contains(plan) {
                self.record_plan(plan.clone())?;
            }
        }
        for run in &other.calibrations {
            if !self.calibrations.contains(run) {
                self.record_calibration(run.clone())?;
            }
        }
        for profile in &other.moe_profiles {
            if !self.moe_profiles.contains(profile) {
                self.record_moe_profile(profile.clone());
            }
        }
        for transfer in &other.transfers {
            if !self.transfers.contains(transfer) {
                self.record_transfer(transfer.clone());
            }
        }
        self.validate()
    }
}

/// Marker ensuring the registry schema stays linked to memory types.
pub const fn schema_version() -> u32 {
    MEMORY_INTEL_SCHEMA_VERSION
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_registry_validates() {
        assert!(MemoryRegistry::default().validate().is_ok());
    }
}
