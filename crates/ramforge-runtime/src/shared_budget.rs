//! Thread-safe shared memory budget wrapper for runtime tiers.
//!
//! `MemoryBudget` remains the single accounting authority. This wrapper only
//! provides synchronized access and a pressure/category snapshot so weights,
//! experts, staging buffers and future KV allocations can share one budget
//! without creating parallel ledgers.

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};

use ramforge_core::{MemoryBudget, MemoryError};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::memory_intel::MemoryPressureState;

pub const SHARED_BUDGET_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Error)]
pub enum SharedBudgetError {
    #[error("memory budget error: {0}")]
    Memory(#[from] MemoryError),
    #[error("shared memory budget lock poisoned")]
    LockPoisoned,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetCategory {
    ModelWeights,
    Experts,
    Staging,
    KvCache,
    Other,
}

impl BudgetCategory {
    pub fn label(self) -> &'static str {
        match self {
            Self::ModelWeights => "model-weights",
            Self::Experts => "experts",
            Self::Staging => "staging",
            Self::KvCache => "kv-cache",
            Self::Other => "other",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BudgetCategoryUsage {
    pub category: BudgetCategory,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SharedBudgetSnapshot {
    pub schema_version: u32,
    pub total_bytes: u64,
    pub used_bytes: u64,
    pub peak_used_bytes: u64,
    pub available_bytes: u64,
    pub used_bps: u32,
    pub pressure: MemoryPressureState,
    pub allocation_count: u64,
    /// Derived from charge-name conventions (`weight_stream:*:staging`,
    /// `weight_stream:*:unit:expert:*`, `weight_stream:*:unit:*`, `kv:*`).
    /// `MemoryBudget` remains the exact authority for every charge and release.
    pub categories: Vec<BudgetCategoryUsage>,
}

/// Synchronized owner of one `MemoryBudget` shared by runtime tiers.
pub struct SharedMemoryBudget {
    inner: Mutex<MemoryBudget>,
}

impl SharedMemoryBudget {
    pub fn new(total_bytes: u64) -> Result<Self, SharedBudgetError> {
        Ok(Self {
            inner: Mutex::new(MemoryBudget::new(total_bytes)?),
        })
    }

    pub fn from_budget(budget: MemoryBudget) -> Self {
        Self {
            inner: Mutex::new(budget),
        }
    }

    pub(crate) fn lock_budget(&self) -> Result<MutexGuard<'_, MemoryBudget>, SharedBudgetError> {
        // Recover the ledger lock after a panic so cleanup/rollback paths can
        // still release charges instead of permanently leaking reservations
        // behind a one-time poison.
        Ok(self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()))
    }

    pub fn total_bytes(&self) -> Result<u64, SharedBudgetError> {
        Ok(self.lock_budget()?.total_bytes())
    }

    pub fn used_bytes(&self) -> Result<u64, SharedBudgetError> {
        Ok(self.lock_budget()?.used_bytes())
    }

    pub fn available_bytes(&self) -> Result<u64, SharedBudgetError> {
        Ok(self.lock_budget()?.available_bytes())
    }

    pub fn peak_used_bytes(&self) -> Result<u64, SharedBudgetError> {
        Ok(self.lock_budget()?.peak_used_bytes())
    }

    pub fn allocate(&self, name: impl Into<String>, bytes: u64) -> Result<(), SharedBudgetError> {
        self.lock_budget()?.allocate(name, bytes)?;
        Ok(())
    }

    pub fn reserve(&self, name: impl Into<String>, bytes: u64) -> Result<(), SharedBudgetError> {
        self.lock_budget()?.reserve(name, bytes)?;
        Ok(())
    }

    pub fn release(&self, name: &str) -> Result<u64, SharedBudgetError> {
        Ok(self.lock_budget()?.release(name)?)
    }

    pub fn get(&self, name: &str) -> Result<Option<u64>, SharedBudgetError> {
        Ok(self.lock_budget()?.get(name))
    }

    /// Run one short operation against the exact shared budget. Do not call
    /// `ExpertCacheManager` methods inside this closure: those methods acquire
    /// the same budget lock internally.
    pub fn with_budget<R>(
        &self,
        operation: impl FnOnce(&mut MemoryBudget) -> R,
    ) -> Result<R, SharedBudgetError> {
        let mut guard = self.lock_budget()?;
        Ok(operation(&mut guard))
    }

    pub fn snapshot(&self) -> Result<SharedBudgetSnapshot, SharedBudgetError> {
        let guard = self.lock_budget()?;
        let total_bytes = guard.total_bytes();
        let used_bytes = guard.used_bytes();
        let peak_used_bytes = guard.peak_used_bytes();
        let available_bytes = guard.available_bytes();
        let used_bps = if total_bytes == 0 {
            0
        } else {
            (((u128::from(used_bytes) * 10_000) / u128::from(total_bytes)).min(10_000)) as u32
        };
        let pressure = match used_bps {
            9_500..=10_000 => MemoryPressureState::Critical,
            8_500..9_500 => MemoryPressureState::High,
            7_000..8_500 => MemoryPressureState::Elevated,
            _ => MemoryPressureState::Normal,
        };
        let mut by_category = BTreeMap::<BudgetCategory, u64>::new();
        for (name, bytes) in guard.allocations() {
            let category = classify_charge_name(name);
            *by_category.entry(category).or_insert(0) += *bytes;
        }
        let categories = [
            BudgetCategory::ModelWeights,
            BudgetCategory::Experts,
            BudgetCategory::Staging,
            BudgetCategory::KvCache,
            BudgetCategory::Other,
        ]
        .into_iter()
        .map(|category| BudgetCategoryUsage {
            category,
            bytes: by_category.get(&category).copied().unwrap_or(0),
        })
        .collect();
        Ok(SharedBudgetSnapshot {
            schema_version: SHARED_BUDGET_SCHEMA_VERSION,
            total_bytes,
            used_bytes,
            peak_used_bytes,
            available_bytes,
            used_bps,
            pressure,
            allocation_count: guard.allocations().len() as u64,
            categories,
        })
    }
}

pub(crate) fn classify_charge_name(name: &str) -> BudgetCategory {
    if name.starts_with("kv:") || name.contains(":kv:") {
        BudgetCategory::KvCache
    } else if name.ends_with(":staging") || name.contains(":staging:") {
        BudgetCategory::Staging
    } else if name.contains(":unit:expert:") {
        BudgetCategory::Experts
    } else if name.contains(":unit:") {
        BudgetCategory::ModelWeights
    } else {
        BudgetCategory::Other
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_budget_tracks_categories_and_pressure() {
        let budget = SharedMemoryBudget::new(1_000).unwrap();
        budget
            .allocate("weight_stream:1:unit:expert:0:0", 200)
            .unwrap();
        budget.allocate("weight_stream:1:staging", 100).unwrap();
        budget
            .allocate("weight_stream:1:unit:layer:0:0", 50)
            .unwrap();
        budget.allocate("kv:layer:0", 350).unwrap();
        budget.allocate("misc", 100).unwrap();
        let snapshot = budget.snapshot().unwrap();
        assert_eq!(snapshot.used_bytes, 800);
        assert_eq!(snapshot.peak_used_bytes, 800);
        assert_eq!(snapshot.used_bps, 8_000);
        assert_eq!(snapshot.pressure, MemoryPressureState::Elevated);
        let bytes = |category| {
            snapshot
                .categories
                .iter()
                .find(|entry| entry.category == category)
                .unwrap()
                .bytes
        };
        assert_eq!(bytes(BudgetCategory::Experts), 200);
        assert_eq!(bytes(BudgetCategory::Staging), 100);
        assert_eq!(bytes(BudgetCategory::ModelWeights), 50);
        assert_eq!(bytes(BudgetCategory::KvCache), 350);
        assert_eq!(bytes(BudgetCategory::Other), 100);
        assert_eq!(budget.release("kv:layer:0").unwrap(), 350);
        assert_eq!(budget.available_bytes().unwrap(), 550);
    }

    #[test]
    fn shared_budget_recovers_lock_after_closure_panic_for_cleanup() {
        let budget = SharedMemoryBudget::new(100).unwrap();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = budget.with_budget(|ledger| {
                ledger.allocate("cleanup:charge", 40).unwrap();
                panic!("injected closure panic while holding budget");
            });
        }));
        assert!(panicked.is_err());
        assert_eq!(
            budget.get("cleanup:charge").unwrap(),
            Some(40),
            "ledger remains inspectable after poison recovery"
        );
        assert_eq!(budget.release("cleanup:charge").unwrap(), 40);
        assert_eq!(budget.used_bytes().unwrap(), 0);
    }

    #[test]
    fn shared_budget_enforces_total_and_recovers_after_release() {
        let budget = SharedMemoryBudget::new(100).unwrap();
        budget.allocate("a", 80).unwrap();
        assert!(matches!(
            budget.allocate("b", 30),
            Err(SharedBudgetError::Memory(_))
        ));
        assert_eq!(budget.used_bytes().unwrap(), 80);
        budget.release("a").unwrap();
        assert_eq!(budget.used_bytes().unwrap(), 0);
        assert_eq!(budget.snapshot().unwrap().used_bps, 0);
    }
}
