//! Bounded cache of native KV sequence-state snapshots.
//!
//! forgeCORE exposes opaque serialized KV state snapshots through the safe
//! `Context::{seq_state_size, export_seq_state, import_seq_state}` API. This
//! module stores those snapshots in host RAM under the existing
//! [`SharedMemoryBudget`] (`kv:native_state:*` charges, classified as
//! `KvCache`) and restores them into compatible native contexts.
//!
//! Scope truthfulness:
//! - Snapshots are native serialized KV cells, not RAMforge paged KV blocks.
//! - This does not integrate RAMforge's R11.5 host paged KV manager with native
//!   attention; forgeCORE has no paged KV buffer/block-table contract.
//! - Snapshot sizes are serialization sizes, not native allocated/resident
//!   memory; native context allocations remain outside `MemoryBudget`.
//! - No GPU/VRAM KV transfer or long-context inference guarantee is claimed.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use forge_core::SeqState;
use ramforge_core::error::MemoryError;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::forgecore::{ForgeCoreAdapterError, ForgeCoreSession};
use crate::paged_kv::KvEvictionPolicy;
use crate::shared_budget::{SharedBudgetError, SharedBudgetSnapshot, SharedMemoryBudget};

pub const NATIVE_KV_STATE_SCHEMA_VERSION: u32 = 1;
static NEXT_MANAGER_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct NativeKvStateId(pub u64);

impl NativeKvStateId {
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for NativeKvStateId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

#[derive(Debug, Error)]
pub enum NativeKvStateError {
    #[error("invalid native KV state cache configuration: {0}")]
    InvalidConfig(String),
    #[error("native KV state entry {0} not found")]
    UnknownEntry(NativeKvStateId),
    #[error("native KV state entry {entry} is pinned by {leases} active lease(s)")]
    PinnedEntry { entry: NativeKvStateId, leases: u32 },
    #[error(
        "native KV state cache capacity exceeded: entries={entries}/{max_entries}, bytes={charged}/{max_bytes}, requested={requested}"
    )]
    CapacityExceeded {
        entries: u64,
        max_entries: u32,
        charged: u64,
        max_bytes: u64,
        requested: u64,
    },
    #[error(
        "native KV state snapshot is {requested} bytes, above max_snapshot_bytes {max_snapshot_bytes}"
    )]
    SnapshotTooLarge {
        requested: u64,
        max_snapshot_bytes: u64,
    },
    #[error("prefix has {tokens} token(s), below min_prefix_tokens {minimum}")]
    PrefixTooShort { tokens: u64, minimum: u32 },
    #[error("native KV state snapshot is empty or zero bytes")]
    EmptySnapshot,
    #[error(
        "native sequence state length mismatch: reserved {reserved} bytes, exported {actual} bytes"
    )]
    SizeMismatch { reserved: u64, actual: u64 },
    #[error(
        "native KV state cache has {active_leases} active lease(s) and {pending_exports} pending export(s); operation refused"
    )]
    ActiveOperations {
        active_leases: u64,
        pending_exports: u64,
    },
    #[error("native KV state cache is shut down")]
    Shutdown,
    #[error(
        "insufficient host memory for {what}: requested {requested} bytes, available {available} bytes (total {total}, used {used})"
    )]
    InsufficientMemory {
        what: String,
        requested: u64,
        available: u64,
        total: u64,
        used: u64,
    },
    #[error("memory budget error: {0}")]
    Budget(#[from] SharedBudgetError),
    #[error(transparent)]
    ForgeCore(#[from] ForgeCoreAdapterError),
    #[error("native KV state cache lock poisoned")]
    LockPoisoned,
    #[error("native KV state accounting drift: {0}")]
    AccountingDrift(String),
    #[error("injected test failure: {0}")]
    InjectedFailure(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeKvStateConfig {
    pub max_bytes: u64,
    pub max_entries: u32,
    pub max_snapshot_bytes: u64,
    pub min_prefix_tokens: u32,
    pub eviction_policy: KvEvictionPolicy,
}

impl Default for NativeKvStateConfig {
    fn default() -> Self {
        Self {
            max_bytes: 64 * 1024 * 1024,
            max_entries: 8,
            max_snapshot_bytes: 32 * 1024 * 1024,
            min_prefix_tokens: 4,
            eviction_policy: KvEvictionPolicy::EvictUnreferencedLru,
        }
    }
}

impl NativeKvStateConfig {
    pub fn validate(&self) -> Result<(), NativeKvStateError> {
        if self.max_bytes == 0 {
            return Err(NativeKvStateError::InvalidConfig(
                "max_bytes must be positive".to_string(),
            ));
        }
        if self.max_entries == 0 || self.max_entries > 4096 {
            return Err(NativeKvStateError::InvalidConfig(
                "max_entries must be in 1..=4096".to_string(),
            ));
        }
        if self.max_snapshot_bytes == 0 {
            return Err(NativeKvStateError::InvalidConfig(
                "max_snapshot_bytes must be positive".to_string(),
            ));
        }
        if self.max_snapshot_bytes > self.max_bytes {
            return Err(NativeKvStateError::InvalidConfig(
                "max_snapshot_bytes cannot exceed max_bytes".to_string(),
            ));
        }
        if self.min_prefix_tokens == 0 {
            return Err(NativeKvStateError::InvalidConfig(
                "min_prefix_tokens must be positive".to_string(),
            ));
        }
        Ok(())
    }
}

/// Identity required for a native snapshot to be structurally compatible with
/// a context. This is conservative: all fields must match exactly.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NativeKvContextKey {
    pub model_id: String,
    pub model_size_bytes: u64,
    pub n_params: u64,
    pub vocab_size: u32,
    pub layer_count: u32,
    pub embedding_length: u32,
    pub head_count: u32,
    pub kv_head_count: u32,
    pub context_length: u32,
    pub n_seq_max: u32,
    pub kv_type_k: String,
    pub kv_type_v: String,
    pub kv_unified: bool,
    pub flash_attn: String,
}

impl NativeKvContextKey {
    pub fn from_session(session: &ForgeCoreSession) -> Self {
        let model = session.model();
        let metadata = model.metadata();
        let configuration = session.effective_context_configuration();
        let requested = configuration.requested;
        Self {
            model_id: model.path().to_string_lossy().into_owned(),
            model_size_bytes: metadata.size_bytes,
            n_params: metadata.n_params,
            vocab_size: metadata.vocab_size,
            layer_count: metadata.layer_count,
            embedding_length: metadata.embedding_length,
            head_count: metadata.head_count,
            kv_head_count: metadata.kv_head_count,
            context_length: configuration.effective_context_tokens,
            n_seq_max: configuration.effective_sequence_max,
            kv_type_k: requested.kv_type_k.label().to_string(),
            kv_type_v: requested.kv_type_v.label().to_string(),
            kv_unified: requested.kv_unified.unwrap_or(false),
            flash_attn: requested.flash_attn.label().to_string(),
        }
    }

    pub fn compatibility_summary(&self) -> String {
        format!(
            "model={} size={} ctx={} seqs={} kv={}/{} unified={} flash={}",
            self.model_id,
            self.model_size_bytes,
            self.context_length,
            self.n_seq_max,
            self.kv_type_k,
            self.kv_type_v,
            self.kv_unified,
            self.flash_attn
        )
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeKvStateStats {
    pub max_bytes: u64,
    pub max_entries: u32,
    pub max_snapshot_bytes: u64,
    pub entries: u64,
    pub resident_bytes: u64,
    pub reserved_export_bytes: u64,
    pub bytes_charged: u64,
    pub peak_entries: u64,
    pub peak_bytes_charged: u64,
    pub active_leases: u64,
    pub peak_active_leases: u64,
    pub pending_exports: u64,
    pub stores_attempted: u64,
    pub stores_succeeded: u64,
    pub stores_failed: u64,
    pub store_replacements: u64,
    pub store_size_mismatches: u64,
    pub lookups: u64,
    pub lookup_hits: u64,
    pub lookup_misses: u64,
    pub restores_attempted: u64,
    pub restores_succeeded: u64,
    pub restores_failed: u64,
    pub restored_tokens: u64,
    pub evictions: u64,
    pub evicted_bytes: u64,
    pub explicit_releases: u64,
    pub released_bytes: u64,
    pub capacity_rejections: u64,
    pub budget_rejections: u64,
    pub shutdowns: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeKvStateEntryInfo {
    pub entry_id: NativeKvStateId,
    pub context_key: NativeKvContextKey,
    pub tokens: Vec<u32>,
    pub bytes: u64,
    pub pin_count: u32,
    pub last_used_tick: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeKvStateSnapshot {
    pub schema_version: u32,
    pub config: NativeKvStateConfig,
    pub stats: NativeKvStateStats,
    pub entries: Vec<NativeKvStateEntryInfo>,
    pub budget: SharedBudgetSnapshot,
    pub shutdown: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeKvStateAccountingCheck {
    pub schema_version: u32,
    pub ok: bool,
    pub expected_entries: u64,
    pub expected_pending: u64,
    pub expected_bytes: u64,
    pub tracked_bytes: u64,
    pub budget_charge_names: u64,
    pub budget_bytes: u64,
    pub issues: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeKvStateStoreReport {
    pub schema_version: u32,
    pub entry_id: NativeKvStateId,
    pub context_key: NativeKvContextKey,
    pub prefix_tokens: u32,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeKvStateRestoreReport {
    pub schema_version: u32,
    pub entry_id: NativeKvStateId,
    pub context_key: NativeKvContextKey,
    pub restored_tokens: u32,
    pub imported_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeKvStateReleaseReport {
    pub schema_version: u32,
    pub entry_id: NativeKvStateId,
    pub bytes_released: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeKvStateReclaimReport {
    pub schema_version: u32,
    pub entries_evicted: u64,
    pub bytes_released: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeKvStateShutdownReport {
    pub schema_version: u32,
    pub entries_released: u64,
    pub pending_exports_released: u64,
    pub bytes_released: u64,
    pub budget_used_before: u64,
    pub budget_used_after: u64,
    pub shutdown_complete: bool,
    pub repeated: bool,
}

struct Entry {
    id: NativeKvStateId,
    context_key: NativeKvContextKey,
    tokens: Arc<[u32]>,
    snapshot: Arc<SeqState>,
    bytes: u64,
    charge_name: String,
    pin_count: u32,
    last_used_tick: u64,
}

struct PendingExport {
    bytes: u64,
    charge_name: String,
}

struct InternalState {
    entries: BTreeMap<NativeKvStateId, Entry>,
    pending: BTreeMap<NativeKvStateId, PendingExport>,
    next_id: u64,
    tick: u64,
    stats: NativeKvStateStats,
    shutdown: bool,
    last_shutdown: Option<NativeKvStateShutdownReport>,
}

impl InternalState {
    fn new(config: &NativeKvStateConfig) -> Self {
        Self {
            entries: BTreeMap::new(),
            pending: BTreeMap::new(),
            next_id: 1,
            tick: 0,
            stats: NativeKvStateStats {
                max_bytes: config.max_bytes,
                max_entries: config.max_entries,
                max_snapshot_bytes: config.max_snapshot_bytes,
                ..NativeKvStateStats::default()
            },
            shutdown: false,
            last_shutdown: None,
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.saturating_add(1);
        self.tick
    }

    fn refresh(&mut self) {
        let resident_bytes: u64 = self.entries.values().map(|entry| entry.bytes).sum();
        let reserved_export_bytes: u64 = self.pending.values().map(|pending| pending.bytes).sum();
        let active_leases: u64 = self
            .entries
            .values()
            .map(|entry| u64::from(entry.pin_count))
            .sum();
        let stats = &mut self.stats;
        stats.entries = self.entries.len() as u64;
        stats.resident_bytes = resident_bytes;
        stats.reserved_export_bytes = reserved_export_bytes;
        stats.bytes_charged = resident_bytes.saturating_add(reserved_export_bytes);
        stats.active_leases = active_leases;
        stats.pending_exports = self.pending.len() as u64;
        stats.peak_entries = stats.peak_entries.max(stats.entries);
        stats.peak_bytes_charged = stats.peak_bytes_charged.max(stats.bytes_charged);
        stats.peak_active_leases = stats.peak_active_leases.max(stats.active_leases);
    }
}

/// Thread-safe bounded cache of native serialized KV sequence states.
pub struct NativeKvStateCache {
    manager_id: u64,
    config: NativeKvStateConfig,
    budget: Arc<SharedMemoryBudget>,
    state: Mutex<InternalState>,
}

impl NativeKvStateCache {
    pub fn new(
        config: NativeKvStateConfig,
        budget: Arc<SharedMemoryBudget>,
    ) -> Result<Self, NativeKvStateError> {
        config.validate()?;
        let state = InternalState::new(&config);
        Ok(Self {
            manager_id: NEXT_MANAGER_ID.fetch_add(1, Ordering::Relaxed),
            config,
            budget,
            state: Mutex::new(state),
        })
    }

    pub fn config(&self) -> &NativeKvStateConfig {
        &self.config
    }

    pub fn budget(&self) -> &Arc<SharedMemoryBudget> {
        &self.budget
    }

    pub fn charge_prefix(&self) -> String {
        format!("kv:native_state:{}:", self.manager_id)
    }

    fn charge_name(&self, id: NativeKvStateId) -> String {
        format!("kv:native_state:{}:entry:{}", self.manager_id, id.get())
    }

    fn lock_state(&self) -> Result<MutexGuard<'_, InternalState>, NativeKvStateError> {
        self.state
            .lock()
            .map_err(|_| NativeKvStateError::LockPoisoned)
    }

    fn check_running(state: &InternalState) -> Result<(), NativeKvStateError> {
        if state.shutdown {
            Err(NativeKvStateError::Shutdown)
        } else {
            Ok(())
        }
    }

    fn map_memory_error(&self, error: MemoryError, what: &str) -> NativeKvStateError {
        match error {
            MemoryError::Insufficient {
                requested,
                available,
                total,
                used,
                ..
            } => NativeKvStateError::InsufficientMemory {
                what: what.to_string(),
                requested,
                available,
                total,
                used,
            },
            other => NativeKvStateError::Budget(SharedBudgetError::Memory(other)),
        }
    }

    fn remove_entry_locked(
        &self,
        state: &mut InternalState,
        budget: &mut ramforge_core::MemoryBudget,
        entry_id: NativeKvStateId,
        evicted: bool,
    ) -> Result<u64, NativeKvStateError> {
        let Some(entry) = state.entries.remove(&entry_id) else {
            return Err(NativeKvStateError::UnknownEntry(entry_id));
        };
        let bytes = entry.bytes;
        let charge_name = entry.charge_name.clone();
        // Drop snapshot/token ownership before releasing the charge. Leases pin
        // entries, so no external Arc for an evictable entry should remain.
        drop(entry);
        let released = budget.release(&charge_name).map_err(|error| {
            NativeKvStateError::AccountingDrift(format!(
                "failed to release '{charge_name}' for entry {entry_id}: {error}"
            ))
        })?;
        if released != bytes {
            return Err(NativeKvStateError::AccountingDrift(format!(
                "entry {entry_id} released {released} bytes, expected {bytes}"
            )));
        }
        if evicted {
            state.stats.evictions = state.stats.evictions.saturating_add(1);
            state.stats.evicted_bytes = state.stats.evicted_bytes.saturating_add(bytes);
        }
        state.refresh();
        Ok(bytes)
    }

    fn lru_unpinned_entry(state: &InternalState) -> Option<NativeKvStateId> {
        state
            .entries
            .values()
            .filter(|entry| entry.pin_count == 0)
            .min_by_key(|entry| (entry.last_used_tick, entry.id))
            .map(|entry| entry.id)
    }

    fn evict_one_for_pressure_locked(
        &self,
        state: &mut InternalState,
        budget: &mut ramforge_core::MemoryBudget,
    ) -> Result<bool, NativeKvStateError> {
        let Some(entry_id) = Self::lru_unpinned_entry(state) else {
            return Ok(false);
        };
        self.remove_entry_locked(state, budget, entry_id, true)?;
        Ok(true)
    }

    /// Reserve budget for one native sequence snapshot before the native
    /// export allocates/copies its bytes. The returned guard releases its
    /// reservation if dropped without `commit`.
    pub fn reserve_export(
        &self,
        context_key: &NativeKvContextKey,
        tokens: &[u32],
        expected_bytes: u64,
    ) -> Result<NativeKvExportReservation<'_>, NativeKvStateError> {
        if expected_bytes == 0 {
            return Err(NativeKvStateError::EmptySnapshot);
        }
        if tokens.len() < self.config.min_prefix_tokens as usize {
            return Err(NativeKvStateError::PrefixTooShort {
                tokens: tokens.len() as u64,
                minimum: self.config.min_prefix_tokens,
            });
        }
        if expected_bytes > self.config.max_snapshot_bytes {
            return Err(NativeKvStateError::SnapshotTooLarge {
                requested: expected_bytes,
                max_snapshot_bytes: self.config.max_snapshot_bytes,
            });
        }
        let mut state = self.lock_state()?;
        Self::check_running(&state)?;
        state.stats.stores_attempted = state.stats.stores_attempted.saturating_add(1);
        let mut budget = self.budget.lock_budget()?;
        // Replace an exact unpinned duplicate to keep one snapshot per prefix.
        let duplicate = state
            .entries
            .values()
            .find(|entry| entry.context_key == *context_key && entry.tokens.as_ref() == tokens)
            .map(|entry| (entry.id, entry.pin_count));
        if let Some((id, pins)) = duplicate {
            if pins > 0 {
                state.stats.stores_failed = state.stats.stores_failed.saturating_add(1);
                return Err(NativeKvStateError::PinnedEntry {
                    entry: id,
                    leases: pins,
                });
            }
            self.remove_entry_locked(&mut state, &mut budget, id, false)?;
            state.stats.store_replacements = state.stats.store_replacements.saturating_add(1);
        }

        // Make space under explicit entry/byte capacity.
        loop {
            let over_entries = state.entries.len() + 1 > self.config.max_entries as usize;
            let over_bytes = state
                .stats
                .resident_bytes
                .saturating_add(state.stats.reserved_export_bytes)
                .saturating_add(expected_bytes)
                > self.config.max_bytes;
            if !over_entries && !over_bytes {
                break;
            }
            if self.config.eviction_policy == KvEvictionPolicy::EvictUnreferencedLru
                && self.evict_one_for_pressure_locked(&mut state, &mut budget)?
            {
                continue;
            }
            state.stats.capacity_rejections = state.stats.capacity_rejections.saturating_add(1);
            state.refresh();
            return Err(NativeKvStateError::CapacityExceeded {
                entries: state.entries.len() as u64,
                max_entries: self.config.max_entries,
                charged: state
                    .stats
                    .resident_bytes
                    .saturating_add(state.stats.reserved_export_bytes),
                max_bytes: self.config.max_bytes,
                requested: expected_bytes,
            });
        }

        let entry_id = NativeKvStateId::new(state.next_id);
        let charge_name = self.charge_name(entry_id);
        loop {
            match budget.reserve(&charge_name, expected_bytes) {
                Ok(()) => {
                    state.next_id = state.next_id.checked_add(1).ok_or_else(|| {
                        NativeKvStateError::InvalidConfig("entry id overflow".to_string())
                    })?;
                    state.pending.insert(
                        entry_id,
                        PendingExport {
                            bytes: expected_bytes,
                            charge_name: charge_name.clone(),
                        },
                    );
                    state.refresh();
                    drop(budget);
                    return Ok(NativeKvExportReservation {
                        cache: self,
                        entry_id,
                        bytes: expected_bytes,
                        context_key: context_key.clone(),
                        tokens: tokens.to_vec(),
                        active: true,
                    });
                }
                Err(error) => {
                    let mapped = self.map_memory_error(error, &charge_name);
                    if matches!(mapped, NativeKvStateError::InsufficientMemory { .. })
                        && self.config.eviction_policy == KvEvictionPolicy::EvictUnreferencedLru
                        && self.evict_one_for_pressure_locked(&mut state, &mut budget)?
                    {
                        continue;
                    }
                    state.stats.budget_rejections = state.stats.budget_rejections.saturating_add(1);
                    state.refresh();
                    return Err(mapped);
                }
            }
        }
    }

    fn cancel_pending(&self, entry_id: NativeKvStateId) {
        if let Ok(mut state) = self.state.lock() {
            if let Some(pending) = state.pending.remove(&entry_id) {
                if let Ok(mut budget) = self.budget.lock_budget() {
                    let _ = budget.release(&pending.charge_name);
                }
                state.stats.stores_failed = state.stats.stores_failed.saturating_add(1);
                state.refresh();
            }
        }
    }

    /// Return metadata for one retained snapshot without pinning or mutating
    /// LRU state.
    pub fn entry_info(
        &self,
        entry_id: NativeKvStateId,
    ) -> Result<NativeKvStateEntryInfo, NativeKvStateError> {
        let state = self.lock_state()?;
        let Some(entry) = state.entries.get(&entry_id) else {
            return Err(NativeKvStateError::UnknownEntry(entry_id));
        };
        Ok(NativeKvStateEntryInfo {
            entry_id: entry.id,
            context_key: entry.context_key.clone(),
            tokens: entry.tokens.to_vec(),
            bytes: entry.bytes,
            pin_count: entry.pin_count,
            last_used_tick: entry.last_used_tick,
        })
    }

    /// Pin one exact retained snapshot for an explicit restore/branch
    /// operation. The returned lease prevents eviction until dropped and does
    /// not count as an automatic prefix lookup.
    pub fn lease_entry(
        &self,
        entry_id: NativeKvStateId,
    ) -> Result<NativeKvStateLease<'_>, NativeKvStateError> {
        let mut state = self.lock_state()?;
        Self::check_running(&state)?;
        let tick = state.next_tick();
        let (tokens, snapshot, prefix_tokens, snapshot_bytes) = {
            let entry = state
                .entries
                .get_mut(&entry_id)
                .ok_or(NativeKvStateError::UnknownEntry(entry_id))?;
            entry.pin_count = entry.pin_count.checked_add(1).ok_or_else(|| {
                NativeKvStateError::AccountingDrift("lease pin overflow".to_string())
            })?;
            entry.last_used_tick = tick;
            (
                Arc::clone(&entry.tokens),
                Arc::clone(&entry.snapshot),
                entry.tokens.len(),
                entry.bytes,
            )
        };
        state.refresh();
        Ok(NativeKvStateLease {
            cache: self,
            entry_id,
            tokens,
            snapshot,
            prefix_tokens,
            snapshot_bytes,
        })
    }

    pub fn lookup_prefix(
        &self,
        context_key: &NativeKvContextKey,
        prompt_tokens: &[u32],
        max_prefix_tokens: usize,
    ) -> Result<Option<NativeKvStateLease<'_>>, NativeKvStateError> {
        let mut state = self.lock_state()?;
        Self::check_running(&state)?;
        state.stats.lookups = state.stats.lookups.saturating_add(1);
        let max_tokens = max_prefix_tokens.min(prompt_tokens.len());
        let mut best: Option<(NativeKvStateId, usize)> = None;
        for entry in state.entries.values() {
            let length = entry.tokens.len();
            if length == 0 || length > max_tokens || entry.context_key != *context_key {
                continue;
            }
            if prompt_tokens[..length] != entry.tokens[..] {
                continue;
            }
            match best {
                Some((_, best_len)) if best_len >= length => {}
                _ => best = Some((entry.id, length)),
            }
        }
        let Some((entry_id, prefix_tokens)) = best else {
            state.stats.lookup_misses = state.stats.lookup_misses.saturating_add(1);
            state.refresh();
            return Ok(None);
        };
        let tick = state.next_tick();
        let (tokens, snapshot, snapshot_bytes) = {
            let entry = state
                .entries
                .get_mut(&entry_id)
                .ok_or(NativeKvStateError::UnknownEntry(entry_id))?;
            entry.pin_count = entry.pin_count.checked_add(1).ok_or_else(|| {
                NativeKvStateError::AccountingDrift("lease pin overflow".to_string())
            })?;
            entry.last_used_tick = tick;
            (
                Arc::clone(&entry.tokens),
                Arc::clone(&entry.snapshot),
                entry.bytes,
            )
        };
        state.stats.lookup_hits = state.stats.lookup_hits.saturating_add(1);
        state.refresh();
        Ok(Some(NativeKvStateLease {
            cache: self,
            entry_id,
            tokens,
            snapshot,
            prefix_tokens,
            snapshot_bytes,
        }))
    }

    pub fn record_restore(
        &self,
        success: bool,
        restored_tokens: u64,
    ) -> Result<(), NativeKvStateError> {
        let mut state = self.lock_state()?;
        Self::check_running(&state)?;
        state.stats.restores_attempted = state.stats.restores_attempted.saturating_add(1);
        if success {
            state.stats.restores_succeeded = state.stats.restores_succeeded.saturating_add(1);
            state.stats.restored_tokens =
                state.stats.restored_tokens.saturating_add(restored_tokens);
        } else {
            state.stats.restores_failed = state.stats.restores_failed.saturating_add(1);
        }
        state.refresh();
        Ok(())
    }

    fn ensure_native_kv_state_allowed(
        session: &ForgeCoreSession,
        operation: &str,
    ) -> Result<(), NativeKvStateError> {
        if session.provider_owned_paged_kv_active() {
            return Err(NativeKvStateError::ForgeCore(
                ForgeCoreAdapterError::State(format!(
                    "{operation} refused: provider-owned CUDA paged-KV is active; generic state snapshot/export/import and Memory mutations are rejected by forgeCORE"
                )),
            ));
        }
        Ok(())
    }

    /// Native session helper: reserve, export sequence state, and commit.
    pub fn store_from_session(
        &self,
        session: &mut ForgeCoreSession,
        sequence: u32,
        prefix_tokens: &[u32],
    ) -> Result<NativeKvStateStoreReport, NativeKvStateError> {
        Self::ensure_native_kv_state_allowed(session, "native KV state export")?;
        let context_key = NativeKvContextKey::from_session(session);
        let expected_bytes = session.seq_state_size(sequence)?;
        let reservation = self.reserve_export(&context_key, prefix_tokens, expected_bytes)?;
        let snapshot = match session.export_seq_state(sequence) {
            Ok(snapshot) => snapshot,
            Err(error) => {
                drop(reservation);
                return Err(error.into());
            }
        };
        let entry_id = reservation.commit(snapshot)?;
        Ok(NativeKvStateStoreReport {
            schema_version: NATIVE_KV_STATE_SCHEMA_VERSION,
            entry_id,
            context_key,
            prefix_tokens: prefix_tokens.len() as u32,
            bytes: expected_bytes,
        })
    }

    /// Native session helper: look up the longest compatible cached prefix,
    /// clear the context KV, import the snapshot into `sequence`, and record
    /// the restore outcome. On import error the context KV is cleared so the
    /// caller can safely fall back to a full prefill.
    pub fn restore_to_session(
        &self,
        session: &mut ForgeCoreSession,
        sequence: u32,
        prompt_tokens: &[u32],
    ) -> Result<Option<NativeKvStateRestoreReport>, NativeKvStateError> {
        Self::ensure_native_kv_state_allowed(session, "native KV state restore")?;
        let max_prefix_tokens = prompt_tokens.len().saturating_sub(1);
        if max_prefix_tokens == 0 {
            return Ok(None);
        }
        let context_key = NativeKvContextKey::from_session(session);
        let Some(lease) = self.lookup_prefix(&context_key, prompt_tokens, max_prefix_tokens)?
        else {
            return Ok(None);
        };
        let entry_id = lease.entry_id();
        let tokens = lease.prefix_tokens();
        let imported_bytes = lease.snapshot_bytes();
        session.try_clear_kv()?;
        let import_result = session.import_seq_state(sequence, lease.snapshot());
        drop(lease);
        match import_result {
            Ok(()) => {
                self.record_restore(true, tokens as u64)?;
                Ok(Some(NativeKvStateRestoreReport {
                    schema_version: NATIVE_KV_STATE_SCHEMA_VERSION,
                    entry_id,
                    context_key,
                    restored_tokens: tokens as u32,
                    imported_bytes,
                }))
            }
            Err(error) => {
                let clear_result = session.try_clear_kv();
                self.record_restore(false, 0)?;
                match clear_result {
                    Ok(()) => Err(error.into()),
                    Err(clear_error) => Err(NativeKvStateError::ForgeCore(
                        ForgeCoreAdapterError::State(format!(
                            "{error}; KV clear after failed native state restore also failed: {clear_error}"
                        )),
                    )),
                }
            }
        }
    }

    pub fn release_entry(
        &self,
        entry_id: NativeKvStateId,
    ) -> Result<NativeKvStateReleaseReport, NativeKvStateError> {
        let mut state = self.lock_state()?;
        Self::check_running(&state)?;
        let Some(entry) = state.entries.get(&entry_id) else {
            return Err(NativeKvStateError::UnknownEntry(entry_id));
        };
        if entry.pin_count > 0 {
            return Err(NativeKvStateError::PinnedEntry {
                entry: entry_id,
                leases: entry.pin_count,
            });
        }
        let mut budget = self.budget.lock_budget()?;
        let bytes = self.remove_entry_locked(&mut state, &mut budget, entry_id, false)?;
        state.stats.explicit_releases = state.stats.explicit_releases.saturating_add(1);
        state.stats.released_bytes = state.stats.released_bytes.saturating_add(bytes);
        Ok(NativeKvStateReleaseReport {
            schema_version: NATIVE_KV_STATE_SCHEMA_VERSION,
            entry_id,
            bytes_released: bytes,
        })
    }

    pub fn evict_unreferenced_lru(
        &self,
        max_count: Option<u32>,
    ) -> Result<NativeKvStateReclaimReport, NativeKvStateError> {
        let mut state = self.lock_state()?;
        Self::check_running(&state)?;
        let mut budget = self.budget.lock_budget()?;
        let limit = max_count.unwrap_or(u32::MAX);
        let mut entries_evicted = 0u64;
        let mut bytes_released = 0u64;
        while entries_evicted < u64::from(limit) {
            let Some(entry_id) = Self::lru_unpinned_entry(&state) else {
                break;
            };
            bytes_released = bytes_released.saturating_add(self.remove_entry_locked(
                &mut state,
                &mut budget,
                entry_id,
                true,
            )?);
            entries_evicted += 1;
        }
        state.refresh();
        Ok(NativeKvStateReclaimReport {
            schema_version: NATIVE_KV_STATE_SCHEMA_VERSION,
            entries_evicted,
            bytes_released,
        })
    }

    pub fn stats(&self) -> Result<NativeKvStateStats, NativeKvStateError> {
        Ok(self.lock_state()?.stats.clone())
    }

    pub fn snapshot(&self) -> Result<NativeKvStateSnapshot, NativeKvStateError> {
        let state = self.lock_state()?;
        let budget = self.budget.snapshot()?;
        let entries = state
            .entries
            .values()
            .map(|entry| NativeKvStateEntryInfo {
                entry_id: entry.id,
                context_key: entry.context_key.clone(),
                tokens: entry.tokens.to_vec(),
                bytes: entry.bytes,
                pin_count: entry.pin_count,
                last_used_tick: entry.last_used_tick,
            })
            .collect();
        Ok(NativeKvStateSnapshot {
            schema_version: NATIVE_KV_STATE_SCHEMA_VERSION,
            config: self.config.clone(),
            stats: state.stats.clone(),
            entries,
            budget,
            shutdown: state.shutdown,
        })
    }

    pub fn verify_accounting(&self) -> Result<NativeKvStateAccountingCheck, NativeKvStateError> {
        let state = self.lock_state()?;
        let budget = self.budget.lock_budget()?;
        let prefix = self.charge_prefix();
        let mut issues = Vec::new();
        let mut expected_bytes = 0u64;
        let mut expected_charge_names = 0u64;
        for entry in state.entries.values() {
            expected_bytes = expected_bytes.saturating_add(entry.bytes);
            expected_charge_names += 1;
            match budget.get(&entry.charge_name) {
                Some(actual) if actual == entry.bytes => {}
                Some(actual) => issues.push(format!(
                    "charge {} is {actual} bytes, expected {}",
                    entry.charge_name, entry.bytes
                )),
                None => issues.push(format!("missing charge {}", entry.charge_name)),
            }
        }
        for pending in state.pending.values() {
            expected_bytes = expected_bytes.saturating_add(pending.bytes);
            expected_charge_names += 1;
            match budget.get(&pending.charge_name) {
                Some(actual) if actual == pending.bytes => {}
                Some(actual) => issues.push(format!(
                    "pending charge {} is {actual} bytes, expected {}",
                    pending.charge_name, pending.bytes
                )),
                None => issues.push(format!("missing pending charge {}", pending.charge_name)),
            }
        }
        let mut budget_charge_names = 0u64;
        let mut budget_bytes = 0u64;
        for (name, bytes) in budget.allocations() {
            if name.starts_with(&prefix) {
                budget_charge_names += 1;
                budget_bytes = budget_bytes.saturating_add(*bytes);
                let known = state
                    .entries
                    .values()
                    .any(|entry| entry.charge_name == *name)
                    || state
                        .pending
                        .values()
                        .any(|pending| pending.charge_name == *name);
                if !known {
                    issues.push(format!("stale native KV state charge {name}"));
                }
            }
        }
        if budget_charge_names != expected_charge_names {
            issues.push(format!(
                "budget charge count {budget_charge_names} != expected {expected_charge_names}"
            ));
        }
        let tracked_bytes = state.stats.bytes_charged;
        if tracked_bytes != expected_bytes {
            issues.push(format!(
                "tracked bytes {tracked_bytes} != expected {expected_bytes}"
            ));
        }
        if budget_bytes != expected_bytes {
            issues.push(format!(
                "budget bytes {budget_bytes} != expected {expected_bytes}"
            ));
        }
        Ok(NativeKvStateAccountingCheck {
            schema_version: NATIVE_KV_STATE_SCHEMA_VERSION,
            ok: issues.is_empty(),
            expected_entries: state.entries.len() as u64,
            expected_pending: state.pending.len() as u64,
            expected_bytes,
            tracked_bytes,
            budget_charge_names,
            budget_bytes,
            issues,
        })
    }

    pub fn shutdown(&self) -> Result<NativeKvStateShutdownReport, NativeKvStateError> {
        let mut state = self.lock_state()?;
        if state.shutdown {
            let mut repeated = state
                .last_shutdown
                .clone()
                .unwrap_or(NativeKvStateShutdownReport {
                    schema_version: NATIVE_KV_STATE_SCHEMA_VERSION,
                    entries_released: 0,
                    pending_exports_released: 0,
                    bytes_released: 0,
                    budget_used_before: 0,
                    budget_used_after: 0,
                    shutdown_complete: true,
                    repeated: false,
                });
            repeated.repeated = true;
            return Ok(repeated);
        }
        let active_leases = state.stats.active_leases;
        let pending_exports = state.pending.len() as u64;
        if active_leases > 0 || pending_exports > 0 {
            return Err(NativeKvStateError::ActiveOperations {
                active_leases,
                pending_exports,
            });
        }
        let mut budget = self.budget.lock_budget()?;
        let budget_used_before = budget.used_bytes();
        let entry_ids: Vec<NativeKvStateId> = state.entries.keys().copied().collect();
        let entries_released = entry_ids.len() as u64;
        let mut bytes_released = 0u64;
        for entry_id in entry_ids {
            bytes_released = bytes_released.saturating_add(self.remove_entry_locked(
                &mut state,
                &mut budget,
                entry_id,
                false,
            )?);
        }
        let pending_exports_released = state.pending.len() as u64;
        for pending in std::mem::take(&mut state.pending).into_values() {
            let released = budget.release(&pending.charge_name).map_err(|error| {
                NativeKvStateError::AccountingDrift(format!(
                    "failed to release pending '{}': {error}",
                    pending.charge_name
                ))
            })?;
            bytes_released = bytes_released.saturating_add(released);
        }
        let budget_used_after = budget.used_bytes();
        drop(budget);
        state.shutdown = true;
        state.stats.shutdowns = state.stats.shutdowns.saturating_add(1);
        state.refresh();
        let report = NativeKvStateShutdownReport {
            schema_version: NATIVE_KV_STATE_SCHEMA_VERSION,
            entries_released,
            pending_exports_released,
            bytes_released,
            budget_used_before,
            budget_used_after,
            shutdown_complete: true,
            repeated: false,
        };
        state.last_shutdown = Some(report.clone());
        Ok(report)
    }

    pub fn budget_snapshot(&self) -> Result<SharedBudgetSnapshot, NativeKvStateError> {
        Ok(self.budget.snapshot()?)
    }

    pub fn is_shutdown(&self) -> Result<bool, NativeKvStateError> {
        Ok(self.lock_state()?.shutdown)
    }
}

impl Drop for NativeKvStateCache {
    fn drop(&mut self) {
        if let Ok(mut state) = self.state.lock() {
            if state.shutdown {
                return;
            }
            state.shutdown = true;
            let entries = std::mem::take(&mut state.entries);
            let pending = std::mem::take(&mut state.pending);
            if let Ok(mut budget) = self.budget.lock_budget() {
                for (_, entry) in entries {
                    let charge_name = entry.charge_name.clone();
                    drop(entry);
                    let _ = budget.release(&charge_name);
                }
                for (_, pending) in pending {
                    let _ = budget.release(&pending.charge_name);
                }
            }
        }
    }
}

/// Active lease pinning one cached snapshot while native import copies its
/// bytes. Dropping the lease releases the pin; pinned entries cannot be
/// evicted or shut down.
pub struct NativeKvStateLease<'a> {
    cache: &'a NativeKvStateCache,
    entry_id: NativeKvStateId,
    tokens: Arc<[u32]>,
    snapshot: Arc<SeqState>,
    prefix_tokens: usize,
    snapshot_bytes: u64,
}

impl NativeKvStateLease<'_> {
    pub fn entry_id(&self) -> NativeKvStateId {
        self.entry_id
    }

    pub fn prefix_tokens(&self) -> usize {
        self.prefix_tokens
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn snapshot(&self) -> &SeqState {
        &self.snapshot
    }

    pub fn snapshot_bytes(&self) -> u64 {
        self.snapshot_bytes
    }
}

impl Drop for NativeKvStateLease<'_> {
    fn drop(&mut self) {
        if let Ok(mut state) = self.cache.lock_state() {
            if let Some(entry) = state.entries.get_mut(&self.entry_id) {
                entry.pin_count = entry.pin_count.saturating_sub(1);
            }
            state.refresh();
        }
    }
}

/// Guard representing a reserved budget charge for one in-progress native
/// sequence export. Dropping without `commit` releases the reservation.
pub struct NativeKvExportReservation<'a> {
    cache: &'a NativeKvStateCache,
    entry_id: NativeKvStateId,
    bytes: u64,
    context_key: NativeKvContextKey,
    tokens: Vec<u32>,
    active: bool,
}

impl NativeKvExportReservation<'_> {
    pub fn entry_id(&self) -> NativeKvStateId {
        self.entry_id
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Commit the native-exported snapshot under the reserved charge.
    pub fn commit(mut self, snapshot: SeqState) -> Result<NativeKvStateId, NativeKvStateError> {
        if snapshot.len() as u64 != self.bytes {
            let mut state = self.cache.lock_state()?;
            state.stats.store_size_mismatches = state.stats.store_size_mismatches.saturating_add(1);
            return Err(NativeKvStateError::SizeMismatch {
                reserved: self.bytes,
                actual: snapshot.len() as u64,
            });
        }
        let mut state = self.cache.lock_state()?;
        let Some(pending_bytes) = state
            .pending
            .get(&self.entry_id)
            .map(|pending| pending.bytes)
        else {
            return Err(NativeKvStateError::AccountingDrift(format!(
                "pending reservation {} missing at commit",
                self.entry_id
            )));
        };
        if pending_bytes != self.bytes {
            return Err(NativeKvStateError::AccountingDrift(format!(
                "pending reservation {} is {} bytes, expected {}",
                self.entry_id, pending_bytes, self.bytes
            )));
        }
        let pending = state
            .pending
            .remove(&self.entry_id)
            .expect("pending checked above");
        let tick = state.next_tick();
        state.entries.insert(
            self.entry_id,
            Entry {
                id: self.entry_id,
                context_key: self.context_key.clone(),
                tokens: Arc::from(self.tokens.as_slice()),
                snapshot: Arc::new(snapshot),
                bytes: pending.bytes,
                charge_name: pending.charge_name,
                pin_count: 0,
                last_used_tick: tick,
            },
        );
        state.stats.stores_succeeded = state.stats.stores_succeeded.saturating_add(1);
        state.refresh();
        self.active = false;
        Ok(self.entry_id)
    }
}

impl Drop for NativeKvExportReservation<'_> {
    fn drop(&mut self) {
        if self.active {
            self.cache.cancel_pending(self.entry_id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared_budget::BudgetCategory;
    use std::sync::Arc;
    use std::thread;

    fn key(model: &str) -> NativeKvContextKey {
        NativeKvContextKey {
            model_id: model.to_string(),
            model_size_bytes: 1024,
            n_params: 100,
            vocab_size: 32,
            layer_count: 2,
            embedding_length: 64,
            head_count: 4,
            kv_head_count: 2,
            context_length: 64,
            n_seq_max: 1,
            kv_type_k: "f16".to_string(),
            kv_type_v: "f16".to_string(),
            kv_unified: false,
            flash_attn: "auto".to_string(),
        }
    }

    fn snapshot(bytes: &[u8]) -> SeqState {
        SeqState::from_bytes(bytes.to_vec())
    }

    fn new_cache(
        config: NativeKvStateConfig,
        total: u64,
    ) -> (Arc<SharedMemoryBudget>, NativeKvStateCache) {
        let budget = Arc::new(SharedMemoryBudget::new(total).unwrap());
        let cache = NativeKvStateCache::new(config, Arc::clone(&budget)).unwrap();
        (budget, cache)
    }

    fn store(
        cache: &NativeKvStateCache,
        context: &NativeKvContextKey,
        tokens: &[u32],
        bytes: &[u8],
    ) -> Result<NativeKvStateId, NativeKvStateError> {
        let reservation = cache.reserve_export(context, tokens, bytes.len() as u64)?;
        reservation.commit(snapshot(bytes))
    }

    #[test]
    fn config_validation_rejects_invalid_bounds() {
        let mut config = NativeKvStateConfig {
            max_bytes: 1024,
            max_entries: 4,
            max_snapshot_bytes: 512,
            min_prefix_tokens: 1,
            eviction_policy: KvEvictionPolicy::EvictUnreferencedLru,
        };
        config.validate().unwrap();
        config.max_bytes = 0;
        assert!(matches!(
            config.validate(),
            Err(NativeKvStateError::InvalidConfig(_))
        ));
        let config = NativeKvStateConfig {
            max_entries: 0,
            ..Default::default()
        };
        assert!(config.validate().is_err());
        let config = NativeKvStateConfig {
            max_snapshot_bytes: NativeKvStateConfig::default().max_bytes + 1,
            ..Default::default()
        };
        assert!(config.validate().is_err());
        let config = NativeKvStateConfig {
            min_prefix_tokens: 0,
            ..Default::default()
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn entry_info_and_lease_entry_pin_exact_snapshot_without_lookup_accounting() {
        let config = NativeKvStateConfig {
            max_bytes: 1024,
            max_entries: 4,
            max_snapshot_bytes: 512,
            min_prefix_tokens: 1,
            eviction_policy: KvEvictionPolicy::EvictUnreferencedLru,
        };
        let (_budget, cache) = new_cache(config, 1024);
        let context = key("model-a");
        let entry_id = store(&cache, &context, &[1, 2, 3], &[4, 5, 6]).unwrap();
        let info = cache.entry_info(entry_id).unwrap();
        assert_eq!(info.entry_id, entry_id);
        assert_eq!(info.context_key, context);
        assert_eq!(info.tokens, vec![1, 2, 3]);
        assert_eq!(info.bytes, 3);
        let lease = cache.lease_entry(entry_id).unwrap();
        assert_eq!(lease.entry_id(), entry_id);
        assert_eq!(lease.tokens(), &[1, 2, 3]);
        assert_eq!(lease.prefix_tokens(), 3);
        assert_eq!(lease.snapshot_bytes(), 3);
        let stats = cache.stats().unwrap();
        assert_eq!(stats.active_leases, 1);
        assert_eq!(stats.lookups, 0);
        assert!(matches!(
            cache.shutdown(),
            Err(NativeKvStateError::ActiveOperations { .. })
        ));
        drop(lease);
        assert_eq!(cache.stats().unwrap().active_leases, 0);
        assert!(matches!(
            cache.entry_info(NativeKvStateId::new(999)),
            Err(NativeKvStateError::UnknownEntry(_))
        ));
    }

    #[test]
    fn reserve_commit_charges_shared_budget_and_lookup_restores_longest_prefix() {
        let config = NativeKvStateConfig {
            max_bytes: 1024,
            max_entries: 4,
            max_snapshot_bytes: 512,
            min_prefix_tokens: 1,
            eviction_policy: KvEvictionPolicy::EvictUnreferencedLru,
        };
        let (budget, cache) = new_cache(config, 1024);
        let context = key("model-a");
        let short = store(&cache, &context, &[1, 2, 3], &[1, 2, 3, 4]).unwrap();
        let long = store(&cache, &context, &[1, 2, 3, 4, 5], &[9; 7]).unwrap();
        assert_eq!(short.get(), 1);
        assert_eq!(long.get(), 2);
        assert_eq!(budget.used_bytes().unwrap(), 11);
        let snapshot_budget = budget.snapshot().unwrap();
        let kv = snapshot_budget
            .categories
            .iter()
            .find(|entry| entry.category == BudgetCategory::KvCache)
            .unwrap()
            .bytes;
        assert_eq!(kv, 11);
        let lease = cache
            .lookup_prefix(&context, &[1, 2, 3, 4, 5, 6], 5)
            .unwrap()
            .unwrap();
        assert_eq!(lease.entry_id(), long);
        assert_eq!(lease.prefix_tokens(), 5);
        assert_eq!(lease.tokens(), &[1, 2, 3, 4, 5]);
        assert_eq!(lease.snapshot().as_bytes(), &[9; 7]);
        assert_eq!(cache.stats().unwrap().active_leases, 1);
        // A mismatched model key does not hit.
        assert!(cache
            .lookup_prefix(&key("model-b"), &[1, 2, 3, 4, 5, 6], 5)
            .unwrap()
            .is_none());
        drop(lease);
        assert_eq!(cache.stats().unwrap().active_leases, 0);
        // Prefix shorter than cached works too.
        let lease = cache
            .lookup_prefix(&context, &[1, 2, 3, 9], 3)
            .unwrap()
            .unwrap();
        assert_eq!(lease.entry_id(), short);
        assert_eq!(lease.prefix_tokens(), 3);
        drop(lease);
        let check = cache.verify_accounting().unwrap();
        assert!(check.ok, "{:?}", check.issues);
        let shutdown = cache.shutdown().unwrap();
        assert!(shutdown.shutdown_complete);
        assert_eq!(shutdown.entries_released, 2);
        assert_eq!(shutdown.bytes_released, 11);
        assert_eq!(budget.used_bytes().unwrap(), 0);
        let repeated = cache.shutdown().unwrap();
        assert!(repeated.repeated);
        assert_eq!(budget.used_bytes().unwrap(), 0);
    }

    #[test]
    fn dropping_reservation_and_size_mismatch_roll_back_budget() {
        let config = NativeKvStateConfig {
            max_bytes: 1024,
            max_entries: 4,
            max_snapshot_bytes: 512,
            min_prefix_tokens: 1,
            eviction_policy: KvEvictionPolicy::EvictUnreferencedLru,
        };
        let (budget, cache) = new_cache(config, 1024);
        let context = key("model-a");
        {
            let reservation = cache.reserve_export(&context, &[1, 2], 16).unwrap();
            assert_eq!(budget.used_bytes().unwrap(), 16);
            // Dropped without commit: reservation charge must be released.
            drop(reservation);
        }
        assert_eq!(budget.used_bytes().unwrap(), 0);
        assert_eq!(cache.stats().unwrap().pending_exports, 0);
        assert_eq!(cache.stats().unwrap().stores_failed, 1);

        let reservation = cache.reserve_export(&context, &[1, 2], 16).unwrap();
        let error = reservation.commit(snapshot(&[1, 2, 3])).unwrap_err();
        assert!(matches!(error, NativeKvStateError::SizeMismatch { .. }));
        assert_eq!(budget.used_bytes().unwrap(), 0);
        assert_eq!(cache.stats().unwrap().pending_exports, 0);
        assert_eq!(cache.stats().unwrap().store_size_mismatches, 1);
        assert_eq!(cache.stats().unwrap().stores_failed, 2);
        assert!(cache.verify_accounting().unwrap().ok);
        assert!(cache
            .lookup_prefix(&context, &[1, 2, 3], 2)
            .unwrap()
            .is_none());
        cache.shutdown().unwrap();
        assert_eq!(budget.used_bytes().unwrap(), 0);
    }

    #[test]
    fn capacity_eviction_lru_protects_leases_and_reject_policy_refuses() {
        let config = NativeKvStateConfig {
            max_bytes: 20,
            max_entries: 2,
            max_snapshot_bytes: 10,
            min_prefix_tokens: 1,
            eviction_policy: KvEvictionPolicy::EvictUnreferencedLru,
        };
        let (budget, cache) = new_cache(config, 100);
        let context = key("model-a");
        let first = store(&cache, &context, &[1], &[1; 8]).unwrap();
        let _second = store(&cache, &context, &[2], &[2; 8]).unwrap();
        assert_eq!(budget.used_bytes().unwrap(), 16);
        // Lease first so it is pinned.
        let lease = cache.lookup_prefix(&context, &[1, 9], 1).unwrap().unwrap();
        assert_eq!(lease.entry_id(), first);
        // Third entry evicts LRU unpinned entry (second), not the pinned first.
        let third = store(&cache, &context, &[3], &[3; 8]).unwrap();
        assert_eq!(third.get(), 3);
        assert_eq!(cache.stats().unwrap().entries, 2);
        assert_eq!(cache.stats().unwrap().evictions, 1);
        // Pinned entry cannot be explicitly released or shut down.
        assert!(matches!(
            cache.release_entry(first),
            Err(NativeKvStateError::PinnedEntry { .. })
        ));
        assert!(matches!(
            cache.shutdown(),
            Err(NativeKvStateError::ActiveOperations { .. })
        ));
        // Even at capacity, pinned first and third can be replaced/evicted? Third
        // is unpinned; fourth evicts third, still capacity by entries=2 with
        // first pinned and new entry.
        let _fourth = store(&cache, &context, &[4], &[4; 8]).unwrap();
        assert!(cache
            .snapshot()
            .unwrap()
            .entries
            .iter()
            .any(|entry| entry.entry_id == first));
        drop(lease);
        let release = cache.release_entry(first).unwrap();
        assert_eq!(release.bytes_released, 8);
        assert_eq!(cache.stats().unwrap().active_leases, 0);
        assert!(cache.verify_accounting().unwrap().ok);
        cache.shutdown().unwrap();
        assert_eq!(budget.used_bytes().unwrap(), 0);

        // Reject policy refuses capacity pressure.
        let mut reject_config = cache_config_reject();
        reject_config.max_entries = 1;
        let (budget2, cache2) = new_cache(reject_config, 100);
        store(&cache2, &context, &[1], &[1; 8]).unwrap();
        let error = store(&cache2, &context, &[2], &[2; 8]).unwrap_err();
        assert!(matches!(error, NativeKvStateError::CapacityExceeded { .. }));
        assert_eq!(budget2.used_bytes().unwrap(), 8);
        cache2.shutdown().unwrap();
        assert_eq!(budget2.used_bytes().unwrap(), 0);
    }

    fn cache_config_reject() -> NativeKvStateConfig {
        NativeKvStateConfig {
            max_bytes: 20,
            max_entries: 2,
            max_snapshot_bytes: 10,
            min_prefix_tokens: 1,
            eviction_policy: KvEvictionPolicy::Reject,
        }
    }

    #[test]
    fn shared_budget_pressure_from_other_tier_rejects_or_evicts_unreferenced() {
        let config = NativeKvStateConfig {
            max_bytes: 64,
            max_entries: 4,
            max_snapshot_bytes: 32,
            min_prefix_tokens: 1,
            eviction_policy: KvEvictionPolicy::EvictUnreferencedLru,
        };
        let (budget, cache) = new_cache(config, 64);
        // Another runtime tier holds 32 bytes in the same shared budget.
        budget.allocate("weight_stream:1:unit:layer:0", 32).unwrap();
        let context = key("model-a");
        let first = store(&cache, &context, &[1], &[1; 12]).unwrap();
        // Two snapshots fit beside the other tier (32 + 12 + 12 = 56 <= 64).
        let second = store(&cache, &context, &[2], &[2; 12]).unwrap();
        assert_eq!(budget.used_bytes().unwrap(), 56);
        // Third 12 bytes need pressure eviction of LRU first.
        let third = store(&cache, &context, &[3], &[3; 12]).unwrap();
        assert_eq!(cache.stats().unwrap().evictions, 1);
        assert!(cache
            .snapshot()
            .unwrap()
            .entries
            .iter()
            .all(|entry| entry.entry_id != first));
        assert!(cache
            .snapshot()
            .unwrap()
            .entries
            .iter()
            .any(|entry| entry.entry_id == second));
        assert!(cache
            .snapshot()
            .unwrap()
            .entries
            .iter()
            .any(|entry| entry.entry_id == third));
        assert_eq!(budget.used_bytes().unwrap(), 56);
        assert!(cache.verify_accounting().unwrap().ok);
        cache.shutdown().unwrap();
        // Other tier charge remains untouched.
        assert_eq!(budget.used_bytes().unwrap(), 32);
        assert_eq!(
            budget.get("weight_stream:1:unit:layer:0").unwrap(),
            Some(32)
        );
        budget.release("weight_stream:1:unit:layer:0").unwrap();
        assert_eq!(budget.used_bytes().unwrap(), 0);
    }

    #[test]
    fn min_prefix_and_max_snapshot_are_enforced() {
        let config = NativeKvStateConfig {
            max_bytes: 64,
            max_entries: 2,
            max_snapshot_bytes: 8,
            min_prefix_tokens: 3,
            eviction_policy: KvEvictionPolicy::EvictUnreferencedLru,
        };
        let (budget, cache) = new_cache(config, 64);
        let context = key("model-a");
        assert!(matches!(
            cache.reserve_export(&context, &[1, 2], 4),
            Err(NativeKvStateError::PrefixTooShort { .. })
        ));
        assert!(matches!(
            cache.reserve_export(&context, &[1, 2, 3], 9),
            Err(NativeKvStateError::SnapshotTooLarge { .. })
        ));
        assert_eq!(budget.used_bytes().unwrap(), 0);
        store(&cache, &context, &[1, 2, 3], &[1; 8]).unwrap();
        assert_eq!(budget.used_bytes().unwrap(), 8);
        cache.shutdown().unwrap();
        assert_eq!(budget.used_bytes().unwrap(), 0);
    }

    #[test]
    fn concurrent_lookup_store_and_release_are_thread_safe() {
        let config = NativeKvStateConfig {
            max_bytes: 64 * 1024,
            max_entries: 64,
            max_snapshot_bytes: 1024,
            min_prefix_tokens: 1,
            eviction_policy: KvEvictionPolicy::EvictUnreferencedLru,
        };
        let (budget, cache) = new_cache(config, 1024 * 1024);
        let cache = Arc::new(cache);
        let context = key("model-a");
        let mut handles = Vec::new();
        for thread_index in 0..4u32 {
            let cache = Arc::clone(&cache);
            let context = context.clone();
            handles.push(thread::spawn(move || {
                for round in 0..16u32 {
                    let token = thread_index * 100 + round;
                    let tokens = [token, token + 1, token + 2];
                    let id = store(&cache, &context, &tokens, &[round as u8; 8]).unwrap();
                    let lease = cache
                        .lookup_prefix(&context, &[token, token + 1, token + 2, 99], 3)
                        .unwrap()
                        .unwrap();
                    assert_eq!(lease.entry_id(), id);
                    drop(lease);
                    if round % 2 == 0 {
                        let _ = cache.release_entry(id);
                    }
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
        assert!(cache.verify_accounting().unwrap().ok);
        let snapshot = cache.snapshot().unwrap();
        assert!(snapshot.entries.len() <= 64);
        assert_eq!(snapshot.stats.active_leases, 0);
        cache.shutdown().unwrap();
        assert_eq!(budget.used_bytes().unwrap(), 0);
    }

    #[test]
    fn lenient_fit_test_config_can_be_constructed() {
        let config = NativeKvStateConfig::default();
        config.validate().unwrap();
        assert_eq!(
            config.eviction_policy,
            KvEvictionPolicy::EvictUnreferencedLru
        );
    }
}
