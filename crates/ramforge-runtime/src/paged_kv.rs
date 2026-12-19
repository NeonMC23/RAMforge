//! Host-side paged KV cache and context memory manager.
//!
//! This module is a **host-RAM memory-management foundation**, not a native
//! PagedAttention implementation. It provides configurable paged KV storage,
//! explicit sequence/context identity, block tables, prefix sharing with
//! copy-on-write, safe retention/eviction of unreferenced data, and exact
//! accounting through the existing [`SharedMemoryBudget`] (`MemoryBudget`
//! remains the single ledger).
//!
//! Storage layout per physical slot, per side (K and V are separate buffers):
//!
//! ```text
//! [layer][slot_in_block][kv_head][head_dim]
//! ```
//!
//! A slot carries `block_tokens` logical positions for every layer. Logical
//! token position `p` maps to logical block `p / block_tokens` and slot
//! `p % block_tokens`. Blocks only allocate physical storage as sequences
//! grow; no contiguous allocation proportional to a maximum context is made.
//!
//! Truthfulness boundaries:
//! - Only host RAM buffers are managed. No GPU/VRAM residency or transfer is
//!   implemented or claimed.
//! - F32, F16 and BF16 element storage are implemented with explicit
//!   conversion; quantized KV block formats are an explicit extension point
//!   and are rejected with `UnsupportedFormat` rather than silently approximated.
//! - The legacy contiguous [`crate::kv_cache::KvCache`] used by the existing
//!   CPU inference engine is preserved unchanged. Native attention does not
//!   consume this manager yet.

use std::collections::{HashMap, VecDeque};
use std::fmt;
#[cfg(test)]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard};

use ramforge_core::error::MemoryError;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::context_config::KvCacheType;
use crate::shared_budget::{SharedBudgetError, SharedBudgetSnapshot, SharedMemoryBudget};

pub const PAGED_KV_SCHEMA_VERSION: u32 = 1;
static NEXT_MANAGER_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

macro_rules! kv_id_type {
    ($name:ident, $label:expr) => {
        #[derive(
            Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
        )]
        #[serde(transparent)]
        pub struct $name(pub u64);

        impl $name {
            pub const fn new(value: u64) -> Self {
                Self(value)
            }

            pub const fn get(self) -> u64 {
                self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "{}", self.0)
            }
        }

        impl From<u64> for $name {
            fn from(value: u64) -> Self {
                Self(value)
            }
        }
    };
}

kv_id_type!(KvContextId, "context");
kv_id_type!(KvSequenceId, "sequence");
kv_id_type!(KvBlockId, "block");
kv_id_type!(KvPrefixId, "prefix");

#[derive(Debug, Error)]
pub enum KvError {
    #[error("invalid paged KV configuration: {0}")]
    InvalidConfig(String),
    #[error("unsupported paged KV element format: {0}")]
    UnsupportedFormat(String),
    #[error("invalid identifier: {what} must be non-zero")]
    InvalidId { what: &'static str },
    #[error("context id {provided} does not match manager context {expected}")]
    ContextMismatch { provided: u64, expected: u64 },
    #[error("KV sequence {0} not found")]
    UnknownSequence(KvSequenceId),
    #[error("KV sequence {0} already exists")]
    SequenceAlreadyExists(KvSequenceId),
    #[error("KV prefix {0} not found")]
    UnknownPrefix(KvPrefixId),
    #[error("KV block {0} not found")]
    UnknownBlock(KvBlockId),
    #[error("sequence limit reached: {max_sequences} active sequences")]
    TooManySequences { max_sequences: u32 },
    #[error("sequence {sequence_id} token capacity {max_tokens} reached")]
    SequenceCapacityExceeded {
        sequence_id: KvSequenceId,
        max_tokens: u32,
    },
    #[error(
        "paged KV capacity exhausted: {physical_blocks} physical blocks in use (max {max_blocks}), {live_blocks} live blocks"
    )]
    CapacityExceeded {
        physical_blocks: u64,
        live_blocks: u64,
        max_blocks: u32,
    },
    #[error("retained prefix capacity is disabled (max_retained_prefixes = 0)")]
    PrefixRetentionDisabled,
    #[error(
        "retained prefix capacity {max_retained_prefixes} reached with eviction policy Reject"
    )]
    PrefixCapacityExceeded { max_retained_prefixes: u32 },
    #[error("prefix token count {requested} exceeds available sequence tokens {available}")]
    InvalidPrefixLength { requested: u64, available: u64 },
    #[error("cannot seal an empty prefix")]
    EmptyPrefix,
    #[error("invalid layer {layer}; valid range is 0..{n_layers}")]
    InvalidLayer { layer: u32, n_layers: u32 },
    #[error("invalid token position {position} for committed history length {token_count}")]
    InvalidPosition { position: u64, token_count: u64 },
    #[error("invalid KV read range {start}..{end} for committed history length {token_count}")]
    InvalidRange {
        start: u64,
        end: u64,
        token_count: u64,
    },
    #[error("invalid {what} length: expected {expected}, got {actual}")]
    InvalidLength {
        what: &'static str,
        expected: usize,
        actual: usize,
    },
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
    #[error("host allocation failed for {what}: {message}")]
    AllocationFailed { what: String, message: String },
    #[error("KV cache manager is shut down")]
    Shutdown,
    #[error("KV cache manager lock poisoned")]
    LockPoisoned,
    #[error("KV accounting drift: {0}")]
    AccountingDrift(String),
    #[error("injected test failure: {0}")]
    InjectedFailure(String),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvEvictionPolicy {
    /// Refuse allocation when capacity or budget is exhausted. No retained
    /// prefix or free buffer is reclaimed automatically.
    Reject,
    /// Under capacity or budget pressure, evict retained prefix entries in LRU
    /// order when their blocks are not referenced by any active sequence. Active
    /// sequence data is never evicted.
    #[default]
    EvictUnreferencedLru,
}

impl KvEvictionPolicy {
    pub fn label(self) -> &'static str {
        match self {
            Self::Reject => "reject",
            Self::EvictUnreferencedLru => "evict-unreferenced-lru",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "reject" | "none" => Some(Self::Reject),
            "evict-unreferenced-lru" | "evict-lru" | "evict" | "lru" => {
                Some(Self::EvictUnreferencedLru)
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvCacheConfig {
    pub context_id: KvContextId,
    pub block_tokens: u32,
    pub n_layers: u32,
    pub n_kv_heads: u32,
    pub head_dim_k: u32,
    pub head_dim_v: u32,
    pub element_format: KvCacheType,
    /// Maximum physical blocks (slots) allocated/charged, including free retained slots.
    pub max_blocks: u32,
    pub max_tokens_per_sequence: u32,
    pub max_sequences: u32,
    /// Maximum unreferenced physical slots retained (charged) for reuse.
    pub max_free_blocks: u32,
    /// Maximum retained shared prefix handles.
    pub max_retained_prefixes: u32,
    pub eviction_policy: KvEvictionPolicy,
}

impl Default for KvCacheConfig {
    fn default() -> Self {
        Self {
            context_id: KvContextId::new(1),
            block_tokens: 16,
            n_layers: 4,
            n_kv_heads: 4,
            head_dim_k: 64,
            head_dim_v: 64,
            element_format: KvCacheType::F32,
            max_blocks: 64,
            max_tokens_per_sequence: 4096,
            max_sequences: 128,
            max_free_blocks: 0,
            max_retained_prefixes: 8,
            eviction_policy: KvEvictionPolicy::EvictUnreferencedLru,
        }
    }
}

impl KvCacheConfig {
    pub fn validate(&self) -> Result<(), KvError> {
        if self.context_id.get() == 0 {
            return Err(KvError::InvalidId { what: "context_id" });
        }
        if self.block_tokens == 0 {
            return Err(KvError::InvalidConfig(
                "block_tokens must be positive".to_string(),
            ));
        }
        if self.n_layers == 0
            || self.n_kv_heads == 0
            || self.head_dim_k == 0
            || self.head_dim_v == 0
        {
            return Err(KvError::InvalidConfig(
                "n_layers, n_kv_heads, head_dim_k and head_dim_v must be positive".to_string(),
            ));
        }
        if self.max_blocks == 0 {
            return Err(KvError::InvalidConfig(
                "max_blocks must be positive".to_string(),
            ));
        }
        if self.max_tokens_per_sequence == 0 {
            return Err(KvError::InvalidConfig(
                "max_tokens_per_sequence must be positive".to_string(),
            ));
        }
        if self.max_sequences == 0 {
            return Err(KvError::InvalidConfig(
                "max_sequences must be positive".to_string(),
            ));
        }
        if self.max_free_blocks > self.max_blocks {
            return Err(KvError::InvalidConfig(
                "max_free_blocks cannot exceed max_blocks".to_string(),
            ));
        }
        match self.element_format {
            KvCacheType::F32 | KvCacheType::F16 | KvCacheType::BF16 => {}
            other => {
                return Err(KvError::UnsupportedFormat(format!(
                    "{} quantized KV storage is an extension point and is not implemented in this milestone",
                    other.label()
                )))
            }
        }
        let _ = self.layout()?;
        Ok(())
    }

    pub fn layout(&self) -> Result<KvBlockLayout, KvError> {
        let element_bytes = match self.element_format {
            KvCacheType::F32 => 4u64,
            KvCacheType::F16 | KvCacheType::BF16 => 2u64,
            other => {
                return Err(KvError::UnsupportedFormat(format!(
                    "{} quantized KV storage is an extension point and is not implemented in this milestone",
                    other.label()
                )))
            }
        };
        let block_tokens = u64::from(self.block_tokens);
        let n_layers = u64::from(self.n_layers);
        let n_kv_heads = u64::from(self.n_kv_heads);
        let head_dim_k = u64::from(self.head_dim_k);
        let head_dim_v = u64::from(self.head_dim_v);
        let key_elements_per_token = n_layers
            .checked_mul(n_kv_heads)
            .and_then(|v| v.checked_mul(head_dim_k))
            .ok_or_else(|| KvError::InvalidConfig("K element count overflow".to_string()))?;
        let value_elements_per_token = n_layers
            .checked_mul(n_kv_heads)
            .and_then(|v| v.checked_mul(head_dim_v))
            .ok_or_else(|| KvError::InvalidConfig("V element count overflow".to_string()))?;
        let key_bytes_per_block = n_layers
            .checked_mul(block_tokens)
            .and_then(|v| v.checked_mul(n_kv_heads))
            .and_then(|v| v.checked_mul(head_dim_k))
            .and_then(|v| v.checked_mul(element_bytes))
            .ok_or_else(|| KvError::InvalidConfig("K block byte size overflow".to_string()))?;
        let value_bytes_per_block = n_layers
            .checked_mul(block_tokens)
            .and_then(|v| v.checked_mul(n_kv_heads))
            .and_then(|v| v.checked_mul(head_dim_v))
            .and_then(|v| v.checked_mul(element_bytes))
            .ok_or_else(|| KvError::InvalidConfig("V block byte size overflow".to_string()))?;
        let total_bytes_per_block = key_bytes_per_block
            .checked_add(value_bytes_per_block)
            .ok_or_else(|| {
                KvError::InvalidConfig("KV block total byte size overflow".to_string())
            })?;
        for value in [key_bytes_per_block, value_bytes_per_block] {
            if usize::try_from(value).is_err() {
                return Err(KvError::InvalidConfig(
                    "KV block byte size exceeds addressable memory".to_string(),
                ));
            }
        }
        let _ = usize::try_from(key_elements_per_token).map_err(|_| {
            KvError::InvalidConfig("K element count exceeds addressable memory".to_string())
        })?;
        let _ = usize::try_from(value_elements_per_token).map_err(|_| {
            KvError::InvalidConfig("V element count exceeds addressable memory".to_string())
        })?;
        Ok(KvBlockLayout {
            block_tokens: self.block_tokens,
            n_layers: self.n_layers,
            n_kv_heads: self.n_kv_heads,
            head_dim_k: self.head_dim_k,
            head_dim_v: self.head_dim_v,
            element_format: self.element_format,
            element_bytes,
            key_elements_per_token,
            value_elements_per_token,
            key_bytes_per_block,
            value_bytes_per_block,
            total_bytes_per_block,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvBlockLayout {
    pub block_tokens: u32,
    pub n_layers: u32,
    pub n_kv_heads: u32,
    pub head_dim_k: u32,
    pub head_dim_v: u32,
    pub element_format: KvCacheType,
    pub element_bytes: u64,
    pub key_elements_per_token: u64,
    pub value_elements_per_token: u64,
    pub key_bytes_per_block: u64,
    pub value_bytes_per_block: u64,
    pub total_bytes_per_block: u64,
}

impl KvBlockLayout {
    pub fn key_slice_bytes(&self, elements: usize) -> usize {
        elements * self.element_bytes as usize
    }

    fn key_layer_token_offset(&self, layer: u32, slot_in_block: u32) -> usize {
        let block_tokens = self.block_tokens as u64;
        let heads = self.n_kv_heads as u64;
        let dim = self.head_dim_k as u64;
        (((u64::from(layer) * block_tokens + u64::from(slot_in_block)) * heads * dim)
            * self.element_bytes) as usize
    }

    fn value_layer_token_offset(&self, layer: u32, slot_in_block: u32) -> usize {
        let block_tokens = self.block_tokens as u64;
        let heads = self.n_kv_heads as u64;
        let dim = self.head_dim_v as u64;
        (((u64::from(layer) * block_tokens + u64::from(slot_in_block)) * heads * dim)
            * self.element_bytes) as usize
    }

    fn layer_token_elements_k(&self) -> usize {
        (self.n_kv_heads as u64 * self.head_dim_k as u64) as usize
    }

    fn layer_token_elements_v(&self) -> usize {
        (self.n_kv_heads as u64 * self.head_dim_v as u64) as usize
    }
}

/// Public descriptor for one logical KV block. Physical storage is owned by the
/// manager's slot table; block identifiers are never reused.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvBlock {
    pub block_id: KvBlockId,
    pub physical_slot: u64,
    pub ref_count: u32,
    pub immutable: bool,
    pub last_used_tick: u64,
    pub key_bytes: u64,
    pub value_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvBlockTable {
    pub block_tokens: u32,
    blocks: Vec<KvBlockId>,
}

impl KvBlockTable {
    pub fn new(block_tokens: u32) -> Self {
        Self {
            block_tokens,
            blocks: Vec::new(),
        }
    }

    pub fn blocks(&self) -> &[KvBlockId] {
        &self.blocks
    }

    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    pub fn logical_blocks_for_tokens(tokens: u64, block_tokens: u32) -> Result<usize, KvError> {
        if block_tokens == 0 {
            return Err(KvError::InvalidConfig(
                "block_tokens must be positive".to_string(),
            ));
        }
        let block_tokens = u64::from(block_tokens);
        let rounded = tokens
            .checked_add(block_tokens - 1)
            .ok_or(KvError::InvalidRange {
                start: 0,
                end: tokens,
                token_count: tokens,
            })?;
        usize::try_from(rounded / block_tokens)
            .map_err(|_| KvError::InvalidConfig("block count exceeds usize".to_string()))
    }

    pub fn logical_location(&self, position: u64) -> Option<(usize, u32)> {
        let block_tokens = u64::from(self.block_tokens);
        if block_tokens == 0 {
            return None;
        }
        let logical = usize::try_from(position / block_tokens).ok()?;
        if logical >= self.blocks.len() {
            return None;
        }
        Some((logical, (position % block_tokens) as u32))
    }

    pub fn block_for_position(&self, position: u64) -> Option<KvBlockId> {
        let (logical, _) = self.logical_location(position)?;
        self.blocks.get(logical).copied()
    }

    pub(crate) fn blocks_mut(&mut self) -> &mut Vec<KvBlockId> {
        &mut self.blocks
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvSequence {
    pub sequence_id: KvSequenceId,
    pub context_id: KvContextId,
    pub token_count: u64,
    pub block_table: KvBlockTable,
    pub last_used_tick: u64,
}

impl KvSequence {
    pub fn logical_blocks(&self) -> usize {
        self.block_table.len()
    }

    pub fn capacity_tokens(&self, max_tokens_per_sequence: u32) -> u64 {
        u64::from(max_tokens_per_sequence)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvPrefixInfo {
    pub prefix_id: KvPrefixId,
    pub context_id: KvContextId,
    pub token_count: u64,
    pub blocks: Vec<KvBlockId>,
    pub last_used_tick: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvPositionMapping {
    pub sequence_id: KvSequenceId,
    pub position: u64,
    pub logical_block: usize,
    pub slot_in_block: u32,
    pub block_id: KvBlockId,
    pub physical_slot: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvAppendReport {
    pub sequence_id: KvSequenceId,
    pub position: u64,
    pub token_count_after: u64,
    pub block_id: KvBlockId,
    pub physical_slot: u64,
    pub slot_in_block: u32,
    pub allocated_block: bool,
    pub copied_on_write: bool,
    pub copy_bytes: u64,
    pub bytes_written: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvForkReport {
    pub source_sequence: KvSequenceId,
    pub source_prefix: Option<KvPrefixId>,
    pub new_sequence: KvSequenceId,
    pub prefix_tokens: u64,
    pub shared_blocks: Vec<KvBlockId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvTruncateReport {
    pub sequence_id: KvSequenceId,
    pub tokens_before: u64,
    pub tokens_after: u64,
    pub blocks_released: u64,
    pub budget_released_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvReleaseReport {
    pub sequence_id: KvSequenceId,
    pub tokens_released: u64,
    pub blocks_released: u64,
    pub budget_released_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvPrefixReleaseReport {
    pub prefix_id: KvPrefixId,
    pub blocks_unreferenced: u64,
    pub budget_released_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvReclaimReport {
    pub prefixes_evicted: u64,
    pub blocks_released: u64,
    pub free_slots_dropped: u64,
    pub budget_released_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvLayerRange {
    pub sequence_id: KvSequenceId,
    pub layer: u32,
    pub start_position: u64,
    pub end_position: u64,
    pub key: Vec<f32>,
    pub value: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvLayerToken {
    pub layer: u32,
    pub key: Vec<f32>,
    pub value: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvTokenData {
    pub sequence_id: KvSequenceId,
    pub position: u64,
    pub layers: Vec<KvLayerToken>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvShutdownReport {
    pub schema_version: u32,
    pub context_id: KvContextId,
    pub sequences_cancelled: u64,
    pub prefixes_dropped: u64,
    pub blocks_released: u64,
    pub slots_released: u64,
    pub free_slots_released: u64,
    pub budget_bytes_released: u64,
    pub budget_used_before: u64,
    pub budget_used_after: u64,
    pub shutdown_complete: bool,
    pub repeated: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvCacheStats {
    pub max_blocks: u32,
    pub max_free_blocks: u32,
    pub max_sequences: u32,
    pub max_tokens_per_sequence: u32,
    pub active_sequences: u64,
    pub live_blocks: u64,
    pub physical_blocks: u64,
    pub free_blocks: u64,
    pub retained_prefixes: u64,
    pub tokens_stored: u64,
    pub bytes_charged: u64,
    pub bytes_per_block: u64,
    pub peak_physical_blocks: u64,
    pub peak_sequences: u64,
    pub peak_retained_prefixes: u64,
    pub peak_bytes_charged: u64,
    pub tokens_appended: u64,
    pub tokens_read: u64,
    pub blocks_allocated: u64,
    pub blocks_freed: u64,
    pub physical_boundary: u64,
    pub physical_block_reuses: u64,
    pub slots_created: u64,
    pub slots_released: u64,
    pub budget_reservations: u64,
    pub budget_rollbacks: u64,
    pub budget_rejections: u64,
    pub capacity_rejections: u64,
    pub allocation_failures: u64,
    pub append_failures: u64,
    pub copy_on_writes: u64,
    pub copy_on_write_bytes: u64,
    pub sequences_created: u64,
    pub sequences_released: u64,
    pub sequences_cancelled: u64,
    pub sequence_forks: u64,
    pub prefixes_created: u64,
    pub prefixes_released: u64,
    pub prefixes_evicted: u64,
    pub prefixes_attached: u64,
    pub shutdowns: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvCacheSnapshot {
    pub schema_version: u32,
    pub config: KvCacheConfig,
    pub layout: KvBlockLayout,
    pub stats: KvCacheStats,
    pub sequences: Vec<KvSequence>,
    pub blocks: Vec<KvBlock>,
    pub prefixes: Vec<KvPrefixInfo>,
    pub budget: SharedBudgetSnapshot,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvAccountingCheck {
    pub schema_version: u32,
    pub ok: bool,
    pub expected_slots: u64,
    pub expected_bytes: u64,
    pub tracked_bytes: u64,
    pub budget_charge_names: u64,
    pub budget_bytes: u64,
    pub issues: Vec<String>,
}

struct KvSlot {
    key: Vec<u8>,
    value: Vec<u8>,
}

struct InternalState {
    sequences: HashMap<KvSequenceId, KvSequence>,
    prefixes: HashMap<KvPrefixId, KvPrefixInfo>,
    blocks: HashMap<KvBlockId, KvBlock>,
    slots: HashMap<u64, KvSlot>,
    free_slots: VecDeque<u64>,
    stats: KvCacheStats,
    next_block_id: u64,
    next_slot_id: u64,
    next_prefix_id: u64,
    tick: u64,
    shutdown: bool,
    last_shutdown: Option<KvShutdownReport>,
}

impl InternalState {
    fn new(config: &KvCacheConfig, layout: &KvBlockLayout) -> Self {
        Self {
            sequences: HashMap::new(),
            prefixes: HashMap::new(),
            blocks: HashMap::new(),
            slots: HashMap::new(),
            free_slots: VecDeque::new(),
            stats: KvCacheStats {
                max_blocks: config.max_blocks,
                max_free_blocks: config.max_free_blocks,
                max_sequences: config.max_sequences,
                max_tokens_per_sequence: config.max_tokens_per_sequence,
                bytes_per_block: layout.total_bytes_per_block,
                ..KvCacheStats::default()
            },
            next_block_id: 1,
            next_slot_id: 1,
            next_prefix_id: 1,
            tick: 0,
            shutdown: false,
            last_shutdown: None,
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.saturating_add(1);
        self.tick
    }

    fn refresh(&mut self, layout: &KvBlockLayout) {
        let stats = &mut self.stats;
        stats.active_sequences = self.sequences.len() as u64;
        stats.live_blocks = self.blocks.len() as u64;
        stats.physical_blocks = self.slots.len() as u64;
        stats.free_blocks = self.free_slots.len() as u64;
        stats.retained_prefixes = self.prefixes.len() as u64;
        stats.tokens_stored = self
            .sequences
            .values()
            .fold(0u64, |total, seq| total.saturating_add(seq.token_count));
        stats.bytes_charged =
            (self.slots.len() as u64).saturating_mul(layout.total_bytes_per_block);
        stats.peak_physical_blocks = stats.peak_physical_blocks.max(stats.physical_blocks);
        stats.peak_sequences = stats.peak_sequences.max(stats.active_sequences);
        stats.peak_retained_prefixes = stats.peak_retained_prefixes.max(stats.retained_prefixes);
        stats.peak_bytes_charged = stats.peak_bytes_charged.max(stats.bytes_charged);
    }
}

/// Host-side paged KV cache manager integrated with one
/// [`SharedMemoryBudget`]. All methods are thread-safe; a short internal lock
/// protects block/table metadata and the shared budget lock is taken only for
/// charge/reserve/release operations.
pub struct KvCacheManager {
    manager_id: u64,
    config: KvCacheConfig,
    layout: KvBlockLayout,
    budget: Arc<SharedMemoryBudget>,
    state: Mutex<InternalState>,
    #[cfg(test)]
    fail_next_v_write: AtomicBool,
    #[cfg(test)]
    fail_next_slot_after_key: AtomicBool,
}

impl KvCacheManager {
    pub fn new(config: KvCacheConfig, budget: Arc<SharedMemoryBudget>) -> Result<Self, KvError> {
        config.validate()?;
        let layout = config.layout()?;
        let manager_id = NEXT_MANAGER_ID.fetch_add(1, Ordering::Relaxed);
        let state = InternalState::new(&config, &layout);
        Ok(Self {
            manager_id,
            config,
            layout,
            budget,
            state: Mutex::new(state),
            #[cfg(test)]
            fail_next_v_write: AtomicBool::new(false),
            #[cfg(test)]
            fail_next_slot_after_key: AtomicBool::new(false),
        })
    }

    pub fn config(&self) -> &KvCacheConfig {
        &self.config
    }

    pub fn layout(&self) -> &KvBlockLayout {
        &self.layout
    }

    pub fn budget(&self) -> &Arc<SharedMemoryBudget> {
        &self.budget
    }

    pub fn charge_prefix(&self) -> String {
        format!("kv:paged:{}:", self.manager_id)
    }

    fn key_charge_name(&self, slot_id: u64) -> String {
        format!("kv:paged:{}:slot:{slot_id}:key", self.manager_id)
    }

    fn value_charge_name(&self, slot_id: u64) -> String {
        format!("kv:paged:{}:slot:{slot_id}:value", self.manager_id)
    }

    fn slot_charge_prefix(&self) -> String {
        format!("kv:paged:{}:slot:", self.manager_id)
    }

    fn lock_state(&self) -> Result<MutexGuard<'_, InternalState>, KvError> {
        self.state.lock().map_err(|_| KvError::LockPoisoned)
    }

    fn check_running(state: &InternalState) -> Result<(), KvError> {
        if state.shutdown {
            Err(KvError::Shutdown)
        } else {
            Ok(())
        }
    }

    fn map_memory_error(&self, error: MemoryError, what: &str) -> KvError {
        match error {
            MemoryError::Insufficient {
                requested,
                available,
                total,
                used,
                ..
            } => KvError::InsufficientMemory {
                what: what.to_string(),
                requested,
                available,
                total,
                used,
            },
            other => KvError::Budget(SharedBudgetError::Memory(other)),
        }
    }

    fn allocate_empty_buffer(&self, len: usize, what: &str) -> Result<Vec<u8>, KvError> {
        let mut buffer = Vec::new();
        buffer
            .try_reserve_exact(len)
            .map_err(|error| KvError::AllocationFailed {
                what: what.to_string(),
                message: error.to_string(),
            })?;
        buffer.resize(len, 0);
        Ok(buffer)
    }

    fn try_allocate_slot(&self, state: &mut InternalState) -> Result<u64, KvError> {
        let slot_id = state.next_slot_id;
        state.next_slot_id = state
            .next_slot_id
            .checked_add(1)
            .ok_or_else(|| KvError::InvalidConfig("slot id overflow".to_string()))?;
        let key_bytes = usize::try_from(self.layout.key_bytes_per_block).map_err(|_| {
            KvError::InvalidConfig("K block size exceeds addressable memory".to_string())
        })?;
        let value_bytes = usize::try_from(self.layout.value_bytes_per_block).map_err(|_| {
            KvError::InvalidConfig("V block size exceeds addressable memory".to_string())
        })?;
        let key_name = self.key_charge_name(slot_id);
        let value_name = self.value_charge_name(slot_id);
        let mut budget = self.budget.lock_budget()?;
        budget
            .reserve(&key_name, self.layout.key_bytes_per_block)
            .map_err(|error| self.map_memory_error(error, &key_name))?;
        state.stats.budget_reservations = state.stats.budget_reservations.saturating_add(1);
        let key = match self.allocate_empty_buffer(key_bytes, "paged KV K block") {
            Ok(buffer) => buffer,
            Err(error) => {
                let _ = budget.release(&key_name);
                state.stats.budget_rollbacks = state.stats.budget_rollbacks.saturating_add(1);
                state.stats.allocation_failures = state.stats.allocation_failures.saturating_add(1);
                return Err(error);
            }
        };
        #[cfg(test)]
        let fail_after_key = self.fail_next_slot_after_key.swap(false, Ordering::SeqCst);
        #[cfg(not(test))]
        let fail_after_key = false;
        if fail_after_key {
            drop(key);
            let _ = budget.release(&key_name);
            state.stats.budget_rollbacks = state.stats.budget_rollbacks.saturating_add(1);
            state.stats.allocation_failures = state.stats.allocation_failures.saturating_add(1);
            return Err(KvError::AllocationFailed {
                what: "injected slot allocation failure after K charge".to_string(),
                message: "injected test failure".to_string(),
            });
        }
        if let Err(error) = budget.reserve(&value_name, self.layout.value_bytes_per_block) {
            drop(key);
            let _ = budget.release(&key_name);
            state.stats.budget_rollbacks = state.stats.budget_rollbacks.saturating_add(1);
            return Err(self.map_memory_error(error, &value_name));
        }
        state.stats.budget_reservations = state.stats.budget_reservations.saturating_add(1);
        let value = match self.allocate_empty_buffer(value_bytes, "paged KV V block") {
            Ok(buffer) => buffer,
            Err(error) => {
                drop(key);
                let _ = budget.release(&key_name);
                let _ = budget.release(&value_name);
                state.stats.budget_rollbacks = state.stats.budget_rollbacks.saturating_add(1);
                state.stats.allocation_failures = state.stats.allocation_failures.saturating_add(1);
                return Err(error);
            }
        };
        drop(budget);
        state.slots.insert(slot_id, KvSlot { key, value });
        state.stats.slots_created = state.stats.slots_created.saturating_add(1);
        state.refresh(&self.layout);
        Ok(slot_id)
    }

    /// Evict one retained prefix (least recently used) and release its own
    /// block references. Blocks still referenced by active sequences remain
    /// resident and immutable; only unreferenced blocks/slots are freed.
    fn evict_one_prefix(&self, state: &mut InternalState) -> Result<Option<(u64, u64)>, KvError> {
        let Some(prefix_id) = state
            .prefixes
            .iter()
            .min_by_key(|(_, prefix)| prefix.last_used_tick)
            .map(|(id, _)| *id)
        else {
            return Ok(None);
        };
        let report = self.release_prefix_locked(state, prefix_id, true)?;
        Ok(Some((
            report.blocks_unreferenced,
            report.budget_released_bytes,
        )))
    }

    fn acquire_slot(&self, state: &mut InternalState) -> Result<u64, KvError> {
        if let Some(slot_id) = state.free_slots.pop_front() {
            state.stats.physical_block_reuses = state.stats.physical_block_reuses.saturating_add(1);
            state.refresh(&self.layout);
            return Ok(slot_id);
        }
        loop {
            if state.slots.len() < self.config.max_blocks as usize {
                let error = match self.try_allocate_slot(state) {
                    Ok(slot_id) => return Ok(slot_id),
                    Err(error) => error,
                };
                match error {
                    KvError::InsufficientMemory { .. } | KvError::Budget(_) => {
                        if self.config.eviction_policy == KvEvictionPolicy::EvictUnreferencedLru
                            && self.evict_one_prefix(state)?.is_some()
                        {
                            if let Some(slot_id) = state.free_slots.pop_front() {
                                state.stats.physical_block_reuses =
                                    state.stats.physical_block_reuses.saturating_add(1);
                                state.refresh(&self.layout);
                                return Ok(slot_id);
                            }
                            continue;
                        }
                        state.stats.budget_rejections =
                            state.stats.budget_rejections.saturating_add(1);
                        return Err(error);
                    }
                    other => return Err(other),
                }
            }
            if self.config.eviction_policy == KvEvictionPolicy::EvictUnreferencedLru
                && self.evict_one_prefix(state)?.is_some()
            {
                if let Some(slot_id) = state.free_slots.pop_front() {
                    state.stats.physical_block_reuses =
                        state.stats.physical_block_reuses.saturating_add(1);
                    state.refresh(&self.layout);
                    return Ok(slot_id);
                }
                continue;
            }
            state.stats.capacity_rejections = state.stats.capacity_rejections.saturating_add(1);
            return Err(KvError::CapacityExceeded {
                physical_blocks: state.slots.len() as u64,
                live_blocks: state.blocks.len() as u64,
                max_blocks: self.config.max_blocks,
            });
        }
    }

    fn allocate_block(&self, state: &mut InternalState) -> Result<KvBlockId, KvError> {
        let slot_id = self.acquire_slot(state)?;
        let block_id = KvBlockId::new(state.next_block_id);
        state.next_block_id = state
            .next_block_id
            .checked_add(1)
            .ok_or_else(|| KvError::InvalidConfig("block id overflow".to_string()))?;
        let tick = state.next_tick();
        state.blocks.insert(
            block_id,
            KvBlock {
                block_id,
                physical_slot: slot_id,
                ref_count: 1,
                immutable: false,
                last_used_tick: tick,
                key_bytes: self.layout.key_bytes_per_block,
                value_bytes: self.layout.value_bytes_per_block,
            },
        );
        state.stats.blocks_allocated = state.stats.blocks_allocated.saturating_add(1);
        state.refresh(&self.layout);
        Ok(block_id)
    }

    fn drop_slot_and_release(
        &self,
        state: &mut InternalState,
        slot_id: u64,
    ) -> Result<u64, KvError> {
        let Some(slot) = state.slots.remove(&slot_id) else {
            return Err(KvError::AccountingDrift(format!(
                "slot {slot_id} missing while releasing"
            )));
        };
        let bytes = (slot.key.len() as u64).saturating_add(slot.value.len() as u64);
        // Release accounting only after the physical buffers have been dropped.
        drop(slot);
        let key_name = self.key_charge_name(slot_id);
        let value_name = self.value_charge_name(slot_id);
        let mut budget = self.budget.lock_budget()?;
        let key_result = budget.release(&key_name);
        let value_result = budget.release(&value_name);
        drop(budget);
        if let Err(error) = key_result {
            return Err(KvError::AccountingDrift(format!(
                "failed to release K charge '{key_name}' for slot {slot_id}: {error}"
            )));
        }
        if let Err(error) = value_result {
            return Err(KvError::AccountingDrift(format!(
                "failed to release V charge '{value_name}' for slot {slot_id}: {error}"
            )));
        }
        state.stats.slots_released = state.stats.slots_released.saturating_add(1);
        state.refresh(&self.layout);
        Ok(bytes)
    }

    fn release_block_ref(
        &self,
        state: &mut InternalState,
        block_id: KvBlockId,
    ) -> Result<u64, KvError> {
        let Some(block) = state.blocks.get(&block_id) else {
            return Err(KvError::UnknownBlock(block_id));
        };
        if block.ref_count == 0 {
            return Err(KvError::AccountingDrift(format!(
                "block {block_id} had zero references while releasing"
            )));
        }
        if block.ref_count > 1 {
            state
                .blocks
                .get_mut(&block_id)
                .expect("block presence checked")
                .ref_count -= 1;
            state.refresh(&self.layout);
            return Ok(0);
        }
        let block = state
            .blocks
            .remove(&block_id)
            .expect("block presence checked");
        let slot_id = block.physical_slot;
        if !state.slots.contains_key(&slot_id) {
            return Err(KvError::AccountingDrift(format!(
                "block {block_id} references missing physical slot {slot_id}"
            )));
        }
        state.stats.blocks_freed = state.stats.blocks_freed.saturating_add(1);
        if state.free_slots.len() < self.config.max_free_blocks as usize {
            state.free_slots.push_back(slot_id);
            state.refresh(&self.layout);
            Ok(0)
        } else {
            self.drop_slot_and_release(state, slot_id)
        }
    }

    fn shared_block_ref(
        &self,
        state: &mut InternalState,
        block_id: KvBlockId,
    ) -> Result<(), KvError> {
        let tick = state.next_tick();
        let Some(block) = state.blocks.get_mut(&block_id) else {
            return Err(KvError::UnknownBlock(block_id));
        };
        block.ref_count = block.ref_count.checked_add(1).ok_or_else(|| {
            KvError::AccountingDrift("block reference count overflow".to_string())
        })?;
        block.immutable = true;
        block.last_used_tick = tick;
        Ok(())
    }

    pub fn create_sequence(
        &self,
        context_id: KvContextId,
        sequence_id: KvSequenceId,
    ) -> Result<KvSequence, KvError> {
        if sequence_id.get() == 0 {
            return Err(KvError::InvalidId {
                what: "sequence_id",
            });
        }
        if context_id != self.config.context_id {
            return Err(KvError::ContextMismatch {
                provided: context_id.get(),
                expected: self.config.context_id.get(),
            });
        }
        let mut state = self.lock_state()?;
        Self::check_running(&state)?;
        if state.sequences.contains_key(&sequence_id) {
            return Err(KvError::SequenceAlreadyExists(sequence_id));
        }
        if state.sequences.len() >= self.config.max_sequences as usize {
            return Err(KvError::TooManySequences {
                max_sequences: self.config.max_sequences,
            });
        }
        let tick = state.next_tick();
        let sequence = KvSequence {
            sequence_id,
            context_id,
            token_count: 0,
            block_table: KvBlockTable::new(self.config.block_tokens),
            last_used_tick: tick,
        };
        state.sequences.insert(sequence_id, sequence.clone());
        state.stats.sequences_created = state.stats.sequences_created.saturating_add(1);
        state.refresh(&self.layout);
        Ok(sequence)
    }

    fn validate_token_data(&self, k: &[f32], v: &[f32]) -> Result<(), KvError> {
        let expected_k = self.layout.key_elements_per_token as usize;
        let expected_v = self.layout.value_elements_per_token as usize;
        if k.len() != expected_k {
            return Err(KvError::InvalidLength {
                what: "K token data",
                expected: expected_k,
                actual: k.len(),
            });
        }
        if v.len() != expected_v {
            return Err(KvError::InvalidLength {
                what: "V token data",
                expected: expected_v,
                actual: v.len(),
            });
        }
        Ok(())
    }

    fn encode_slice(
        format: KvCacheType,
        values: &[f32],
        destination: &mut [u8],
    ) -> Result<(), KvError> {
        match format {
            KvCacheType::F32 => {
                for (index, value) in values.iter().enumerate() {
                    let start = index * 4;
                    destination[start..start + 4].copy_from_slice(&value.to_le_bytes());
                }
            }
            KvCacheType::F16 => {
                for (index, value) in values.iter().enumerate() {
                    let half = half::f16::from_f32(*value);
                    let start = index * 2;
                    destination[start..start + 2].copy_from_slice(&half.to_bits().to_le_bytes());
                }
            }
            KvCacheType::BF16 => {
                for (index, value) in values.iter().enumerate() {
                    let bits = value.to_bits();
                    // Round-to-nearest-even conversion from f32 to bf16.
                    let rounded = if bits & 0x7fff_ffff > 0x7f80_0000 {
                        0x7fc0u16
                    } else {
                        let bias = 0x7fffu32 + ((bits >> 16) & 1);
                        (bits.wrapping_add(bias) >> 16) as u16
                    };
                    let start = index * 2;
                    destination[start..start + 2].copy_from_slice(&rounded.to_le_bytes());
                }
            }
            other => {
                return Err(KvError::UnsupportedFormat(format!(
                    "{} cannot be encoded into paged KV storage",
                    other.label()
                )))
            }
        }
        Ok(())
    }

    fn decode_slice(format: KvCacheType, source: &[u8], values: &mut [f32]) -> Result<(), KvError> {
        match format {
            KvCacheType::F32 => {
                for (index, value) in values.iter_mut().enumerate() {
                    let start = index * 4;
                    let mut bytes = [0u8; 4];
                    bytes.copy_from_slice(&source[start..start + 4]);
                    *value = f32::from_le_bytes(bytes);
                }
            }
            KvCacheType::F16 => {
                for (index, value) in values.iter_mut().enumerate() {
                    let start = index * 2;
                    let mut bytes = [0u8; 2];
                    bytes.copy_from_slice(&source[start..start + 2]);
                    *value = half::f16::from_bits(u16::from_le_bytes(bytes)).to_f32();
                }
            }
            KvCacheType::BF16 => {
                for (index, value) in values.iter_mut().enumerate() {
                    let start = index * 2;
                    let mut bytes = [0u8; 2];
                    bytes.copy_from_slice(&source[start..start + 2]);
                    *value = f32::from_bits(u32::from(u16::from_le_bytes(bytes)) << 16);
                }
            }
            other => {
                return Err(KvError::UnsupportedFormat(format!(
                    "{} cannot be decoded from paged KV storage",
                    other.label()
                )))
            }
        }
        Ok(())
    }

    fn write_token_to_slot(
        &self,
        state: &mut InternalState,
        slot_id: u64,
        slot_in_block: u32,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), KvError> {
        let Some(slot) = state.slots.get_mut(&slot_id) else {
            return Err(KvError::AccountingDrift(format!(
                "physical slot {slot_id} missing while writing"
            )));
        };
        let k_layer_elems = self.layout.layer_token_elements_k();
        let v_layer_elems = self.layout.layer_token_elements_v();
        let elem_bytes = self.layout.element_bytes as usize;
        for layer in 0..self.config.n_layers {
            let k_start = self.layout.key_layer_token_offset(layer, slot_in_block);
            let k_len = k_layer_elems * elem_bytes;
            let token_offset = layer as usize * k_layer_elems;
            Self::encode_slice(
                self.layout.element_format,
                &k[token_offset..token_offset + k_layer_elems],
                &mut slot.key[k_start..k_start + k_len],
            )?;
            #[cfg(test)]
            let fail_v = self.fail_next_v_write.swap(false, Ordering::SeqCst);
            #[cfg(not(test))]
            let fail_v = false;
            if fail_v {
                return Err(KvError::InjectedFailure(
                    "K wrote before V write failed".to_string(),
                ));
            }
            let v_start = self.layout.value_layer_token_offset(layer, slot_in_block);
            let v_len = v_layer_elems * elem_bytes;
            let token_offset = layer as usize * v_layer_elems;
            Self::encode_slice(
                self.layout.element_format,
                &v[token_offset..token_offset + v_layer_elems],
                &mut slot.value[v_start..v_start + v_len],
            )?;
        }
        Ok(())
    }

    pub fn append_token(
        &self,
        sequence_id: KvSequenceId,
        k: &[f32],
        v: &[f32],
    ) -> Result<KvAppendReport, KvError> {
        self.validate_token_data(k, v)?;
        let mut state = self.lock_state()?;
        Self::check_running(&state)?;
        let (token_count, block_tokens) = {
            let sequence = state
                .sequences
                .get(&sequence_id)
                .ok_or(KvError::UnknownSequence(sequence_id))?;
            (sequence.token_count, sequence.block_table.block_tokens)
        };
        if token_count >= u64::from(self.config.max_tokens_per_sequence) {
            return Err(KvError::SequenceCapacityExceeded {
                sequence_id,
                max_tokens: self.config.max_tokens_per_sequence,
            });
        }
        let position = token_count;
        let logical_block_u64 = position / u64::from(block_tokens);
        let logical_block = usize::try_from(logical_block_u64).map_err(|_| {
            KvError::InvalidConfig("logical block index exceeds addressable memory".to_string())
        })?;
        let slot_in_block = (position % u64::from(block_tokens)) as u32;
        let expected_blocks =
            KvBlockTable::logical_blocks_for_tokens(position.saturating_add(1), block_tokens)?;
        let existing_block_id = {
            let sequence = state
                .sequences
                .get(&sequence_id)
                .ok_or(KvError::UnknownSequence(sequence_id))?;
            sequence.block_table.blocks().get(logical_block).copied()
        };
        let bytes_written = self.layout.total_bytes_per_block;

        // Validate structural consistency before mutating.
        if expected_blocks > logical_block + 1
            || (existing_block_id.is_some()
                && state.sequences[&sequence_id].block_table.len() <= logical_block)
            || (existing_block_id.is_none()
                && state.sequences[&sequence_id].block_table.len() < logical_block)
        {
            return Err(KvError::AccountingDrift(format!(
                "block table for sequence {sequence_id} is inconsistent with token {position}"
            )));
        }

        let (block_id, physical_slot, allocated_block, copied_on_write, copy_bytes): (
            KvBlockId,
            u64,
            bool,
            bool,
            u64,
        ) = if let Some(old_block_id) = existing_block_id {
            let (shared, old_slot_id) = {
                let block = state
                    .blocks
                    .get(&old_block_id)
                    .ok_or(KvError::UnknownBlock(old_block_id))?;
                (block.ref_count != 1 || block.immutable, block.physical_slot)
            };
            if shared {
                let new_block_id = match self.allocate_block(&mut state) {
                    Ok(id) => id,
                    Err(error) => {
                        state.stats.append_failures = state.stats.append_failures.saturating_add(1);
                        state.refresh(&self.layout);
                        return Err(error);
                    }
                };
                let new_slot_id = state.blocks[&new_block_id].physical_slot;
                let copy_bytes = {
                    // Validate the old slot and destination slot geometry before
                    // taking either slot's buffers; after the take, every path
                    // below must restore the destination buffers (no early `?`).
                    let (expected_key_len, expected_value_len) = {
                        let old_slot = state.slots.get(&old_slot_id).ok_or_else(|| {
                            KvError::AccountingDrift(format!(
                                "old slot {old_slot_id} missing during copy-on-write"
                            ))
                        })?;
                        (old_slot.key.len(), old_slot.value.len())
                    };
                    let (mut new_key, mut new_value) = {
                        let new_slot = state.slots.get_mut(&new_slot_id).ok_or_else(|| {
                            KvError::AccountingDrift(format!(
                                "new slot {new_slot_id} missing during copy-on-write"
                            ))
                        })?;
                        if new_slot.key.len() != expected_key_len
                            || new_slot.value.len() != expected_value_len
                        {
                            return Err(KvError::AccountingDrift(format!(
                                "slot size mismatch during copy-on-write from {old_slot_id} to {new_slot_id}"
                            )));
                        }
                        (
                            std::mem::take(&mut new_slot.key),
                            std::mem::take(&mut new_slot.value),
                        )
                    };
                    let bytes = if let Some(old_slot) = state.slots.get(&old_slot_id) {
                        new_key.copy_from_slice(&old_slot.key);
                        new_value.copy_from_slice(&old_slot.value);
                        (old_slot.key.len() + old_slot.value.len()) as u64
                    } else {
                        // Old slot was validated immediately before the take;
                        // restore destination buffers defensively if it vanished.
                        if let Some(new_slot) = state.slots.get_mut(&new_slot_id) {
                            new_slot.key = new_key;
                            new_slot.value = new_value;
                        }
                        return Err(KvError::AccountingDrift(format!(
                            "old slot {old_slot_id} disappeared during copy-on-write"
                        )));
                    };
                    let Some(new_slot) = state.slots.get_mut(&new_slot_id) else {
                        return Err(KvError::AccountingDrift(format!(
                            "new slot {new_slot_id} missing after copy-on-write"
                        )));
                    };
                    new_slot.key = new_key;
                    new_slot.value = new_value;
                    bytes
                };
                // Copying physical buffers is infallible here, but preserve
                // rollback if a future extension can fail.
                if let Err(error) =
                    self.write_token_to_slot(&mut state, new_slot_id, slot_in_block, k, v)
                {
                    let _ = self.release_block_ref(&mut state, new_block_id);
                    state.stats.append_failures = state.stats.append_failures.saturating_add(1);
                    state.refresh(&self.layout);
                    return Err(error);
                }
                // Commit table swap before decrementing the old reference.
                {
                    let sequence = state
                        .sequences
                        .get_mut(&sequence_id)
                        .expect("sequence validated above");
                    sequence.block_table.blocks_mut()[logical_block] = new_block_id;
                }
                let released = self.release_block_ref(&mut state, old_block_id)?;
                let _ = released;
                state.stats.copy_on_writes = state.stats.copy_on_writes.saturating_add(1);
                state.stats.copy_on_write_bytes =
                    state.stats.copy_on_write_bytes.saturating_add(copy_bytes);
                (new_block_id, new_slot_id, false, true, copy_bytes)
            } else {
                if let Err(error) =
                    self.write_token_to_slot(&mut state, old_slot_id, slot_in_block, k, v)
                {
                    state.stats.append_failures = state.stats.append_failures.saturating_add(1);
                    state.refresh(&self.layout);
                    return Err(error);
                }
                (old_block_id, old_slot_id, false, false, 0)
            }
        } else {
            // New logical block at the tail of the sequence.
            let new_block_id = match self.allocate_block(&mut state) {
                Ok(id) => id,
                Err(error) => {
                    state.stats.append_failures = state.stats.append_failures.saturating_add(1);
                    state.refresh(&self.layout);
                    return Err(error);
                }
            };
            let slot_id = state.blocks[&new_block_id].physical_slot;
            if let Err(error) = self.write_token_to_slot(&mut state, slot_id, slot_in_block, k, v) {
                let _ = self.release_block_ref(&mut state, new_block_id);
                state.stats.append_failures = state.stats.append_failures.saturating_add(1);
                state.refresh(&self.layout);
                return Err(error);
            }
            let sequence = state
                .sequences
                .get_mut(&sequence_id)
                .expect("sequence validated above");
            sequence.block_table.blocks_mut().push(new_block_id);
            (new_block_id, slot_id, true, false, 0)
        };

        let tick = state.next_tick();
        {
            let sequence = state
                .sequences
                .get_mut(&sequence_id)
                .expect("sequence validated above");
            sequence.token_count = token_count + 1;
            sequence.last_used_tick = tick;
        }
        if let Some(block) = state.blocks.get_mut(&block_id) {
            block.last_used_tick = tick;
        }
        state.stats.tokens_appended = state.stats.tokens_appended.saturating_add(1);
        state.refresh(&self.layout);
        Ok(KvAppendReport {
            sequence_id,
            position,
            token_count_after: token_count + 1,
            block_id,
            physical_slot,
            slot_in_block,
            allocated_block,
            copied_on_write,
            copy_bytes,
            bytes_written,
        })
    }

    pub fn position_mapping(
        &self,
        sequence_id: KvSequenceId,
        position: u64,
    ) -> Result<KvPositionMapping, KvError> {
        let state = self.lock_state()?;
        let sequence = state
            .sequences
            .get(&sequence_id)
            .ok_or(KvError::UnknownSequence(sequence_id))?;
        if position >= sequence.token_count {
            return Err(KvError::InvalidPosition {
                position,
                token_count: sequence.token_count,
            });
        }
        let (logical_block, slot_in_block) = sequence
            .block_table
            .logical_location(position)
            .ok_or(KvError::AccountingDrift(format!(
                "sequence {sequence_id} has no block mapping for position {position}"
            )))?;
        let block_id = sequence.block_table.blocks()[logical_block];
        let block = state
            .blocks
            .get(&block_id)
            .ok_or(KvError::UnknownBlock(block_id))?;
        Ok(KvPositionMapping {
            sequence_id,
            position,
            logical_block,
            slot_in_block,
            block_id,
            physical_slot: block.physical_slot,
        })
    }

    pub fn read_token(
        &self,
        sequence_id: KvSequenceId,
        position: u64,
    ) -> Result<KvTokenData, KvError> {
        let mut state = self.lock_state()?;
        let (token_count, block_id, slot_in_block) =
            {
                let sequence = state
                    .sequences
                    .get(&sequence_id)
                    .ok_or(KvError::UnknownSequence(sequence_id))?;
                if position >= sequence.token_count {
                    return Err(KvError::InvalidPosition {
                        position,
                        token_count: sequence.token_count,
                    });
                }
                let (logical, slot) = sequence.block_table.logical_location(position).ok_or(
                    KvError::AccountingDrift(format!(
                        "sequence {sequence_id} has no mapping for position {position}"
                    )),
                )?;
                (
                    sequence.token_count,
                    sequence.block_table.blocks()[logical],
                    slot,
                )
            };
        let slot_id = state
            .blocks
            .get(&block_id)
            .ok_or(KvError::UnknownBlock(block_id))?
            .physical_slot;
        let k_layer_elems = self.layout.layer_token_elements_k();
        let v_layer_elems = self.layout.layer_token_elements_v();
        let elem_bytes = self.layout.element_bytes as usize;
        let mut layers = Vec::with_capacity(self.config.n_layers as usize);
        {
            let slot = state.slots.get(&slot_id).ok_or_else(|| {
                KvError::AccountingDrift(format!("physical slot {slot_id} missing for read"))
            })?;
            for layer in 0..self.config.n_layers {
                let k_start = self.layout.key_layer_token_offset(layer, slot_in_block);
                let k_len = k_layer_elems * elem_bytes;
                let v_start = self.layout.value_layer_token_offset(layer, slot_in_block);
                let v_len = v_layer_elems * elem_bytes;
                let mut key = vec![0.0f32; k_layer_elems];
                let mut value = vec![0.0f32; v_layer_elems];
                Self::decode_slice(
                    self.layout.element_format,
                    &slot.key[k_start..k_start + k_len],
                    &mut key,
                )?;
                Self::decode_slice(
                    self.layout.element_format,
                    &slot.value[v_start..v_start + v_len],
                    &mut value,
                )?;
                layers.push(KvLayerToken { layer, key, value });
            }
        }
        let tick = state.next_tick();
        if let Some(sequence) = state.sequences.get_mut(&sequence_id) {
            sequence.last_used_tick = tick;
        }
        if let Some(block) = state.blocks.get_mut(&block_id) {
            block.last_used_tick = tick;
        }
        state.stats.tokens_read = state.stats.tokens_read.saturating_add(1);
        let _ = token_count;
        Ok(KvTokenData {
            sequence_id,
            position,
            layers,
        })
    }

    pub fn read_layer_range(
        &self,
        sequence_id: KvSequenceId,
        layer: u32,
        start_position: u64,
        end_position: u64,
    ) -> Result<KvLayerRange, KvError> {
        if layer >= self.config.n_layers {
            return Err(KvError::InvalidLayer {
                layer,
                n_layers: self.config.n_layers,
            });
        }
        let mut state = self.lock_state()?;
        let (block_tokens, block_ids) = {
            let sequence = state
                .sequences
                .get(&sequence_id)
                .ok_or(KvError::UnknownSequence(sequence_id))?;
            if start_position > end_position || end_position > sequence.token_count {
                return Err(KvError::InvalidRange {
                    start: start_position,
                    end: end_position,
                    token_count: sequence.token_count,
                });
            }
            (
                sequence.block_table.block_tokens,
                sequence.block_table.blocks().to_vec(),
            )
        };
        let k_layer_elems = self.layout.layer_token_elements_k();
        let v_layer_elems = self.layout.layer_token_elements_v();
        let elem_bytes = self.layout.element_bytes as usize;
        let token_count = end_position.saturating_sub(start_position);
        let mut key = Vec::with_capacity(
            usize::try_from(token_count)
                .unwrap_or(0)
                .saturating_mul(k_layer_elems),
        );
        let mut value = Vec::with_capacity(
            usize::try_from(token_count)
                .unwrap_or(0)
                .saturating_mul(v_layer_elems),
        );
        for position in start_position..end_position {
            let logical = (position / u64::from(block_tokens)) as usize;
            let slot_in_block = (position % u64::from(block_tokens)) as u32;
            let block_id = block_ids.get(logical).copied().ok_or_else(|| {
                KvError::AccountingDrift(format!(
                    "sequence {sequence_id} block table missing logical block {logical}"
                ))
            })?;
            let slot_id = state
                .blocks
                .get(&block_id)
                .ok_or(KvError::UnknownBlock(block_id))?
                .physical_slot;
            let slot = state.slots.get(&slot_id).ok_or_else(|| {
                KvError::AccountingDrift(format!(
                    "physical slot {slot_id} missing while reading range"
                ))
            })?;
            let k_start = self.layout.key_layer_token_offset(layer, slot_in_block);
            let k_len = k_layer_elems * elem_bytes;
            let v_start = self.layout.value_layer_token_offset(layer, slot_in_block);
            let v_len = v_layer_elems * elem_bytes;
            let k_offset = key.len();
            key.resize(k_offset + k_layer_elems, 0.0);
            Self::decode_slice(
                self.layout.element_format,
                &slot.key[k_start..k_start + k_len],
                &mut key[k_offset..],
            )?;
            let v_offset = value.len();
            value.resize(v_offset + v_layer_elems, 0.0);
            Self::decode_slice(
                self.layout.element_format,
                &slot.value[v_start..v_start + v_len],
                &mut value[v_offset..],
            )?;
        }
        let tick = state.next_tick();
        if let Some(sequence) = state.sequences.get_mut(&sequence_id) {
            sequence.last_used_tick = tick;
        }
        state.stats.tokens_read = state.stats.tokens_read.saturating_add(token_count);
        Ok(KvLayerRange {
            sequence_id,
            layer,
            start_position,
            end_position,
            key,
            value,
        })
    }

    pub fn truncate_sequence(
        &self,
        sequence_id: KvSequenceId,
        keep_tokens: u64,
    ) -> Result<KvTruncateReport, KvError> {
        let mut state = self.lock_state()?;
        Self::check_running(&state)?;
        let (tokens_before, block_tokens, old_block_ids, max_tokens) = {
            let sequence = state
                .sequences
                .get(&sequence_id)
                .ok_or(KvError::UnknownSequence(sequence_id))?;
            (
                sequence.token_count,
                sequence.block_table.block_tokens,
                sequence.block_table.blocks().to_vec(),
                self.config.max_tokens_per_sequence,
            )
        };
        if keep_tokens > tokens_before {
            return Err(KvError::InvalidPosition {
                position: keep_tokens,
                token_count: tokens_before,
            });
        }
        if keep_tokens > u64::from(max_tokens) {
            return Err(KvError::SequenceCapacityExceeded {
                sequence_id,
                max_tokens,
            });
        }
        let keep_blocks = KvBlockTable::logical_blocks_for_tokens(keep_tokens, block_tokens)?;
        if keep_blocks > old_block_ids.len() {
            return Err(KvError::AccountingDrift(format!(
                "sequence {sequence_id} table has fewer blocks than its token count"
            )));
        }
        let mut blocks_released = 0u64;
        let mut budget_released_bytes = 0u64;
        for block_id in old_block_ids.iter().skip(keep_blocks).rev() {
            blocks_released = blocks_released.saturating_add(1);
            budget_released_bytes = budget_released_bytes
                .saturating_add(self.release_block_ref(&mut state, *block_id)?);
        }
        let tick = state.next_tick();
        let sequence = state
            .sequences
            .get_mut(&sequence_id)
            .expect("sequence validated above");
        sequence.token_count = keep_tokens;
        sequence.block_table.blocks_mut().truncate(keep_blocks);
        sequence.last_used_tick = tick;
        state.refresh(&self.layout);
        Ok(KvTruncateReport {
            sequence_id,
            tokens_before,
            tokens_after: keep_tokens,
            blocks_released,
            budget_released_bytes,
        })
    }

    fn release_sequence_locked(
        &self,
        state: &mut InternalState,
        sequence_id: KvSequenceId,
        cancelled: bool,
    ) -> Result<KvReleaseReport, KvError> {
        let sequence = state
            .sequences
            .remove(&sequence_id)
            .ok_or(KvError::UnknownSequence(sequence_id))?;
        let mut blocks_released = 0u64;
        let mut budget_released_bytes = 0u64;
        for block_id in sequence.block_table.blocks().iter().rev() {
            blocks_released = blocks_released.saturating_add(1);
            budget_released_bytes =
                budget_released_bytes.saturating_add(self.release_block_ref(state, *block_id)?);
        }
        if cancelled {
            state.stats.sequences_cancelled = state.stats.sequences_cancelled.saturating_add(1);
        } else {
            state.stats.sequences_released = state.stats.sequences_released.saturating_add(1);
        }
        state.refresh(&self.layout);
        Ok(KvReleaseReport {
            sequence_id,
            tokens_released: sequence.token_count,
            blocks_released,
            budget_released_bytes,
        })
    }

    pub fn release_sequence(&self, sequence_id: KvSequenceId) -> Result<KvReleaseReport, KvError> {
        let mut state = self.lock_state()?;
        Self::check_running(&state)?;
        self.release_sequence_locked(&mut state, sequence_id, false)
    }

    /// Cancel a sequence: release all of its block references and tokens. This
    /// is identical to release at the storage layer, but counted separately.
    pub fn cancel_sequence(&self, sequence_id: KvSequenceId) -> Result<KvReleaseReport, KvError> {
        let mut state = self.lock_state()?;
        Self::check_running(&state)?;
        self.release_sequence_locked(&mut state, sequence_id, true)
    }

    fn fork_prefix_locked(
        &self,
        state: &mut InternalState,
        source_id: KvSequenceId,
        new_id: KvSequenceId,
        prefix_tokens: u64,
    ) -> Result<KvForkReport, KvError> {
        if new_id.get() == 0 {
            return Err(KvError::InvalidId {
                what: "sequence_id",
            });
        }
        if state.sequences.contains_key(&new_id) {
            return Err(KvError::SequenceAlreadyExists(new_id));
        }
        if state.sequences.len() >= self.config.max_sequences as usize {
            return Err(KvError::TooManySequences {
                max_sequences: self.config.max_sequences,
            });
        }
        let (context_id, block_tokens, source_blocks, source_tokens) = {
            let source = state
                .sequences
                .get(&source_id)
                .ok_or(KvError::UnknownSequence(source_id))?;
            (
                source.context_id,
                source.block_table.block_tokens,
                source.block_table.blocks().to_vec(),
                source.token_count,
            )
        };
        if prefix_tokens > source_tokens {
            return Err(KvError::InvalidPrefixLength {
                requested: prefix_tokens,
                available: source_tokens,
            });
        }
        let shared_count = KvBlockTable::logical_blocks_for_tokens(prefix_tokens, block_tokens)?;
        let shared_blocks = source_blocks
            .get(..shared_count)
            .ok_or_else(|| {
                KvError::AccountingDrift(format!(
                    "sequence {source_id} does not have {shared_count} blocks for prefix"
                ))
            })?
            .to_vec();
        for block_id in &shared_blocks {
            self.shared_block_ref(state, *block_id)?;
        }
        let tick = state.next_tick();
        let mut block_table = KvBlockTable::new(block_tokens);
        block_table.blocks_mut().extend_from_slice(&shared_blocks);
        let sequence = KvSequence {
            sequence_id: new_id,
            context_id,
            token_count: prefix_tokens,
            block_table,
            last_used_tick: tick,
        };
        state.sequences.insert(new_id, sequence);
        state.stats.sequence_forks = state.stats.sequence_forks.saturating_add(1);
        state.refresh(&self.layout);
        Ok(KvForkReport {
            source_sequence: source_id,
            source_prefix: None,
            new_sequence: new_id,
            prefix_tokens,
            shared_blocks,
        })
    }

    pub fn fork_sequence(
        &self,
        source_id: KvSequenceId,
        new_id: KvSequenceId,
    ) -> Result<KvForkReport, KvError> {
        let mut state = self.lock_state()?;
        Self::check_running(&state)?;
        let source_tokens = state
            .sequences
            .get(&source_id)
            .ok_or(KvError::UnknownSequence(source_id))?
            .token_count;
        self.fork_prefix_locked(&mut state, source_id, new_id, source_tokens)
    }

    pub fn fork_prefix(
        &self,
        source_id: KvSequenceId,
        new_id: KvSequenceId,
        prefix_tokens: u64,
    ) -> Result<KvForkReport, KvError> {
        let mut state = self.lock_state()?;
        Self::check_running(&state)?;
        self.fork_prefix_locked(&mut state, source_id, new_id, prefix_tokens)
    }

    pub fn seal_prefix(
        &self,
        source_id: KvSequenceId,
        prefix_tokens: u64,
    ) -> Result<KvPrefixId, KvError> {
        let mut state = self.lock_state()?;
        Self::check_running(&state)?;
        let (context_id, block_tokens, source_blocks, source_tokens) = {
            let source = state
                .sequences
                .get(&source_id)
                .ok_or(KvError::UnknownSequence(source_id))?;
            (
                source.context_id,
                source.block_table.block_tokens,
                source.block_table.blocks().to_vec(),
                source.token_count,
            )
        };
        if prefix_tokens == 0 {
            return Err(KvError::EmptyPrefix);
        }
        if prefix_tokens > source_tokens {
            return Err(KvError::InvalidPrefixLength {
                requested: prefix_tokens,
                available: source_tokens,
            });
        }
        if self.config.max_retained_prefixes == 0 {
            return Err(KvError::PrefixRetentionDisabled);
        }
        if state.prefixes.len() >= self.config.max_retained_prefixes as usize {
            if self.config.eviction_policy == KvEvictionPolicy::Reject {
                return Err(KvError::PrefixCapacityExceeded {
                    max_retained_prefixes: self.config.max_retained_prefixes,
                });
            }
            while state.prefixes.len() >= self.config.max_retained_prefixes as usize {
                if self.evict_one_prefix(&mut state)?.is_none() {
                    break;
                }
            }
        }
        let block_count = KvBlockTable::logical_blocks_for_tokens(prefix_tokens, block_tokens)?;
        let blocks = source_blocks
            .get(..block_count)
            .ok_or_else(|| {
                KvError::AccountingDrift(format!(
                    "sequence {source_id} lacks blocks for sealed prefix"
                ))
            })?
            .to_vec();
        for block_id in &blocks {
            self.shared_block_ref(&mut state, *block_id)?;
        }
        let prefix_id = KvPrefixId::new(state.next_prefix_id);
        state.next_prefix_id = state
            .next_prefix_id
            .checked_add(1)
            .ok_or_else(|| KvError::InvalidConfig("prefix id overflow".to_string()))?;
        let tick = state.next_tick();
        state.prefixes.insert(
            prefix_id,
            KvPrefixInfo {
                prefix_id,
                context_id,
                token_count: prefix_tokens,
                blocks,
                last_used_tick: tick,
            },
        );
        state.stats.prefixes_created = state.stats.prefixes_created.saturating_add(1);
        state.refresh(&self.layout);
        Ok(prefix_id)
    }

    pub fn create_sequence_from_prefix(
        &self,
        context_id: KvContextId,
        sequence_id: KvSequenceId,
        prefix_id: KvPrefixId,
    ) -> Result<KvForkReport, KvError> {
        if sequence_id.get() == 0 {
            return Err(KvError::InvalidId {
                what: "sequence_id",
            });
        }
        if context_id != self.config.context_id {
            return Err(KvError::ContextMismatch {
                provided: context_id.get(),
                expected: self.config.context_id.get(),
            });
        }
        let mut state = self.lock_state()?;
        Self::check_running(&state)?;
        if state.sequences.contains_key(&sequence_id) {
            return Err(KvError::SequenceAlreadyExists(sequence_id));
        }
        if state.sequences.len() >= self.config.max_sequences as usize {
            return Err(KvError::TooManySequences {
                max_sequences: self.config.max_sequences,
            });
        }
        let (prefix_context, prefix_tokens, blocks) = {
            let prefix = state
                .prefixes
                .get(&prefix_id)
                .ok_or(KvError::UnknownPrefix(prefix_id))?;
            (prefix.context_id, prefix.token_count, prefix.blocks.clone())
        };
        if prefix_context != context_id {
            return Err(KvError::ContextMismatch {
                provided: context_id.get(),
                expected: prefix_context.get(),
            });
        }
        for block_id in &blocks {
            self.shared_block_ref(&mut state, *block_id)?;
        }
        let tick = state.next_tick();
        if let Some(prefix) = state.prefixes.get_mut(&prefix_id) {
            prefix.last_used_tick = tick;
        }
        let mut block_table = KvBlockTable::new(self.config.block_tokens);
        block_table.blocks_mut().extend_from_slice(&blocks);
        let sequence = KvSequence {
            sequence_id,
            context_id,
            token_count: prefix_tokens,
            block_table,
            last_used_tick: tick,
        };
        state.sequences.insert(sequence_id, sequence);
        state.stats.prefixes_attached = state.stats.prefixes_attached.saturating_add(1);
        state.stats.sequence_forks = state.stats.sequence_forks.saturating_add(1);
        state.refresh(&self.layout);
        Ok(KvForkReport {
            source_sequence: KvSequenceId::new(0),
            source_prefix: Some(prefix_id),
            new_sequence: sequence_id,
            prefix_tokens,
            shared_blocks: blocks,
        })
    }

    fn release_prefix_locked(
        &self,
        state: &mut InternalState,
        prefix_id: KvPrefixId,
        evicted: bool,
    ) -> Result<KvPrefixReleaseReport, KvError> {
        let prefix = state
            .prefixes
            .remove(&prefix_id)
            .ok_or(KvError::UnknownPrefix(prefix_id))?;
        let mut blocks_unreferenced = 0u64;
        let mut budget_released_bytes = 0u64;
        for block_id in prefix.blocks.iter().rev() {
            let was_live = state
                .blocks
                .get(block_id)
                .is_some_and(|block| block.ref_count == 1);
            budget_released_bytes =
                budget_released_bytes.saturating_add(self.release_block_ref(state, *block_id)?);
            if was_live {
                blocks_unreferenced = blocks_unreferenced.saturating_add(1);
            }
        }
        if evicted {
            state.stats.prefixes_evicted = state.stats.prefixes_evicted.saturating_add(1);
        } else {
            state.stats.prefixes_released = state.stats.prefixes_released.saturating_add(1);
        }
        state.refresh(&self.layout);
        Ok(KvPrefixReleaseReport {
            prefix_id,
            blocks_unreferenced,
            budget_released_bytes,
        })
    }

    pub fn release_prefix(&self, prefix_id: KvPrefixId) -> Result<KvPrefixReleaseReport, KvError> {
        let mut state = self.lock_state()?;
        Self::check_running(&state)?;
        self.release_prefix_locked(&mut state, prefix_id, false)
    }

    /// Drop all retained prefix handles in LRU order when their blocks are not
    /// referenced by any active sequence. Sequence data is never evicted.
    pub fn evict_unreferenced_prefixes(
        &self,
        max_count: Option<u32>,
    ) -> Result<KvReclaimReport, KvError> {
        let mut state = self.lock_state()?;
        Self::check_running(&state)?;
        let mut report = KvReclaimReport {
            prefixes_evicted: 0,
            blocks_released: 0,
            free_slots_dropped: 0,
            budget_released_bytes: 0,
        };
        let limit = max_count.unwrap_or(u32::MAX);
        while report.prefixes_evicted < u64::from(limit) {
            let Some((blocks, released)) = self.evict_one_prefix(&mut state)? else {
                break;
            };
            report.prefixes_evicted += 1;
            report.blocks_released = report.blocks_released.saturating_add(blocks);
            report.budget_released_bytes = report.budget_released_bytes.saturating_add(released);
        }
        state.refresh(&self.layout);
        Ok(report)
    }

    /// Drop retained free physical slots (buffers and budget charges).
    pub fn trim_free_blocks(&self) -> Result<KvReclaimReport, KvError> {
        let mut state = self.lock_state()?;
        Self::check_running(&state)?;
        let mut report = KvReclaimReport {
            prefixes_evicted: 0,
            blocks_released: 0,
            free_slots_dropped: 0,
            budget_released_bytes: 0,
        };
        while let Some(slot_id) = state.free_slots.pop_front() {
            let released = self.drop_slot_and_release(&mut state, slot_id)?;
            report.free_slots_dropped += 1;
            report.budget_released_bytes = report.budget_released_bytes.saturating_add(released);
        }
        state.refresh(&self.layout);
        Ok(report)
    }

    pub fn sequence(&self, sequence_id: KvSequenceId) -> Result<KvSequence, KvError> {
        let state = self.lock_state()?;
        state
            .sequences
            .get(&sequence_id)
            .cloned()
            .ok_or(KvError::UnknownSequence(sequence_id))
    }

    pub fn block(&self, block_id: KvBlockId) -> Result<KvBlock, KvError> {
        let state = self.lock_state()?;
        state
            .blocks
            .get(&block_id)
            .cloned()
            .ok_or(KvError::UnknownBlock(block_id))
    }

    pub fn prefix(&self, prefix_id: KvPrefixId) -> Result<KvPrefixInfo, KvError> {
        let state = self.lock_state()?;
        state
            .prefixes
            .get(&prefix_id)
            .cloned()
            .ok_or(KvError::UnknownPrefix(prefix_id))
    }

    pub fn stats(&self) -> Result<KvCacheStats, KvError> {
        let state = self.lock_state()?;
        Ok(state.stats.clone())
    }

    pub fn snapshot(&self) -> Result<KvCacheSnapshot, KvError> {
        let state = self.lock_state()?;
        let budget = self.budget.snapshot()?;
        let mut sequences: Vec<KvSequence> = state.sequences.values().cloned().collect();
        sequences.sort_by_key(|sequence| sequence.sequence_id);
        let mut blocks: Vec<KvBlock> = state.blocks.values().cloned().collect();
        blocks.sort_by_key(|block| block.block_id);
        let mut prefixes: Vec<KvPrefixInfo> = state.prefixes.values().cloned().collect();
        prefixes.sort_by_key(|prefix| prefix.prefix_id);
        Ok(KvCacheSnapshot {
            schema_version: PAGED_KV_SCHEMA_VERSION,
            config: self.config.clone(),
            layout: self.layout.clone(),
            stats: state.stats.clone(),
            sequences,
            blocks,
            prefixes,
            budget,
        })
    }

    /// Verify that every live physical slot has exactly its two matching budget
    /// charges and that no stale charge with this manager's prefix remains.
    pub fn verify_accounting(&self) -> Result<KvAccountingCheck, KvError> {
        let state = self.lock_state()?;
        let budget = self.budget.lock_budget()?;
        let prefix = self.charge_prefix();
        let slot_prefix = self.slot_charge_prefix();
        let mut issues = Vec::new();
        let mut expected_bytes = 0u64;
        for (slot_id, slot) in &state.slots {
            let key_name = self.key_charge_name(*slot_id);
            let value_name = self.value_charge_name(*slot_id);
            let key_bytes = slot.key.len() as u64;
            let value_bytes = slot.value.len() as u64;
            expected_bytes = expected_bytes.saturating_add(key_bytes + value_bytes);
            match budget.get(&key_name) {
                Some(actual) if actual == key_bytes => {}
                Some(actual) => issues.push(format!(
                    "charge {key_name} is {actual} bytes, expected {key_bytes}"
                )),
                None => issues.push(format!("missing K charge {key_name}")),
            }
            match budget.get(&value_name) {
                Some(actual) if actual == value_bytes => {}
                Some(actual) => issues.push(format!(
                    "charge {value_name} is {actual} bytes, expected {value_bytes}"
                )),
                None => issues.push(format!("missing V charge {value_name}")),
            }
        }
        let mut budget_charge_names = 0u64;
        let mut budget_bytes = 0u64;
        for (name, bytes) in budget.allocations() {
            if name.starts_with(&slot_prefix) {
                budget_charge_names += 1;
                budget_bytes = budget_bytes.saturating_add(*bytes);
                let parts: Vec<&str> = name.split(':').collect();
                let slot_id = parts
                    .get(parts.len().saturating_sub(2))
                    .and_then(|value| value.parse::<u64>().ok());
                if slot_id.is_none_or(|slot_id| !state.slots.contains_key(&slot_id)) {
                    issues.push(format!("stale KV charge {name}"));
                }
            } else if name.starts_with(&prefix) {
                issues.push(format!(
                    "unexpected charge {name} with paged KV manager prefix"
                ));
            }
        }
        let tracked_bytes = state.stats.bytes_charged;
        if tracked_bytes != expected_bytes {
            issues.push(format!(
                "tracked charged bytes {tracked_bytes} != expected slot bytes {expected_bytes}"
            ));
        }
        if budget_bytes != expected_bytes {
            issues.push(format!(
                "budget KV bytes {budget_bytes} != expected slot bytes {expected_bytes}"
            ));
        }
        Ok(KvAccountingCheck {
            schema_version: PAGED_KV_SCHEMA_VERSION,
            ok: issues.is_empty(),
            expected_slots: state.slots.len() as u64,
            expected_bytes,
            tracked_bytes,
            budget_charge_names,
            budget_bytes,
            issues,
        })
    }

    fn clear_all_locked(
        &self,
        state: &mut InternalState,
    ) -> Result<(u64, u64, u64, u64, u64, u64), KvError> {
        let sequences_cancelled = state.sequences.len() as u64;
        let prefixes_dropped = state.prefixes.len() as u64;
        let blocks_released = state.blocks.len() as u64;
        let free_slots_released = state.free_slots.len() as u64;
        state.sequences.clear();
        state.prefixes.clear();
        state.blocks.clear();
        state.free_slots.clear();
        let slots: Vec<(u64, KvSlot)> = state.slots.drain().collect();
        let slots_released = slots.len() as u64;
        let mut budget_bytes_released = 0u64;
        let mut first_error: Option<KvError> = None;
        {
            let mut budget = self.budget.lock_budget()?;
            for (slot_id, slot) in slots {
                drop(slot);
                let key_name = self.key_charge_name(slot_id);
                let value_name = self.value_charge_name(slot_id);
                match budget.release(&key_name) {
                    Ok(bytes) => {
                        budget_bytes_released = budget_bytes_released.saturating_add(bytes)
                    }
                    Err(error) => {
                        if first_error.is_none() {
                            first_error = Some(KvError::AccountingDrift(format!(
                                "failed to release {key_name}: {error}"
                            )));
                        }
                    }
                }
                match budget.release(&value_name) {
                    Ok(bytes) => {
                        budget_bytes_released = budget_bytes_released.saturating_add(bytes)
                    }
                    Err(error) => {
                        if first_error.is_none() {
                            first_error = Some(KvError::AccountingDrift(format!(
                                "failed to release {value_name}: {error}"
                            )));
                        }
                    }
                }
            }
        }
        state.stats.slots_released = state.stats.slots_released.saturating_add(slots_released);
        state.refresh(&self.layout);
        if let Some(error) = first_error {
            return Err(error);
        }
        Ok((
            sequences_cancelled,
            prefixes_dropped,
            blocks_released,
            slots_released,
            free_slots_released,
            budget_bytes_released,
        ))
    }

    pub fn shutdown(&self) -> Result<KvShutdownReport, KvError> {
        let mut state = self.lock_state()?;
        if state.shutdown {
            let mut repeated = state.last_shutdown.clone().unwrap_or(KvShutdownReport {
                schema_version: PAGED_KV_SCHEMA_VERSION,
                context_id: self.config.context_id,
                sequences_cancelled: 0,
                prefixes_dropped: 0,
                blocks_released: 0,
                slots_released: 0,
                free_slots_released: 0,
                budget_bytes_released: 0,
                budget_used_before: 0,
                budget_used_after: 0,
                shutdown_complete: true,
                repeated: false,
            });
            repeated.repeated = true;
            return Ok(repeated);
        }
        let budget_used_before = self.budget.used_bytes()?;
        state.shutdown = true;
        let (
            sequences_cancelled,
            prefixes_dropped,
            blocks_released,
            slots_released,
            free_slots_released,
            budget_bytes_released,
        ) = self.clear_all_locked(&mut state)?;
        let budget_used_after = self.budget.used_bytes()?;
        state.stats.shutdowns = state.stats.shutdowns.saturating_add(1);
        state.refresh(&self.layout);
        let report = KvShutdownReport {
            schema_version: PAGED_KV_SCHEMA_VERSION,
            context_id: self.config.context_id,
            sequences_cancelled,
            prefixes_dropped,
            blocks_released,
            slots_released,
            free_slots_released,
            budget_bytes_released,
            budget_used_before,
            budget_used_after,
            shutdown_complete: true,
            repeated: false,
        };
        state.last_shutdown = Some(report.clone());
        Ok(report)
    }

    pub fn budget_snapshot(&self) -> Result<SharedBudgetSnapshot, KvError> {
        Ok(self.budget.snapshot()?)
    }

    pub fn is_shutdown(&self) -> Result<bool, KvError> {
        Ok(self.lock_state()?.shutdown)
    }

    #[cfg(test)]
    pub(crate) fn fail_next_v_write(&self) {
        self.fail_next_v_write.store(true, Ordering::SeqCst);
    }

    #[cfg(test)]
    pub(crate) fn fail_next_slot_after_key(&self) {
        self.fail_next_slot_after_key.store(true, Ordering::SeqCst);
    }
}

impl Drop for KvCacheManager {
    fn drop(&mut self) {
        if let Ok(mut state) = self.state.lock() {
            if state.shutdown {
                return;
            }
            state.shutdown = true;
            state.sequences.clear();
            state.prefixes.clear();
            state.blocks.clear();
            state.free_slots.clear();
            let slots: Vec<(u64, KvSlot)> = state.slots.drain().collect();
            if let Ok(mut budget) = self.budget.lock_budget() {
                for (slot_id, slot) in slots {
                    drop(slot);
                    let key_name = format!("kv:paged:{}:slot:{slot_id}:key", self.manager_id);
                    let value_name = format!("kv:paged:{}:slot:{slot_id}:value", self.manager_id);
                    let _ = budget.release(&key_name);
                    let _ = budget.release(&value_name);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared_budget::BudgetCategory;
    use std::sync::Arc;
    use std::thread;

    fn config() -> KvCacheConfig {
        KvCacheConfig {
            context_id: KvContextId::new(1),
            block_tokens: 4,
            n_layers: 2,
            n_kv_heads: 2,
            head_dim_k: 2,
            head_dim_v: 2,
            element_format: KvCacheType::F32,
            max_blocks: 16,
            max_tokens_per_sequence: 64,
            max_sequences: 8,
            max_free_blocks: 0,
            max_retained_prefixes: 4,
            eviction_policy: KvEvictionPolicy::EvictUnreferencedLru,
        }
    }

    fn key_token(n_layers: u32, n_kv_heads: u32, head_dim: u32, position: u64) -> Vec<f32> {
        let elems = (n_layers * n_kv_heads * head_dim) as usize;
        (0..elems)
            .map(|index| (position as f32) * 1000.0 + index as f32 + 1.0)
            .collect()
    }

    fn value_token(n_layers: u32, n_kv_heads: u32, head_dim: u32, position: u64) -> Vec<f32> {
        (0..(n_layers * n_kv_heads * head_dim) as usize)
            .map(|index| -((position as f32) * 1000.0 + index as f32 + 1.0))
            .collect()
    }

    fn setup_with_budget(
        cfg: KvCacheConfig,
        budget_bytes: u64,
    ) -> (Arc<SharedMemoryBudget>, KvCacheManager) {
        let budget = Arc::new(SharedMemoryBudget::new(budget_bytes).unwrap());
        let manager = KvCacheManager::new(cfg, Arc::clone(&budget)).unwrap();
        (budget, manager)
    }

    #[test]
    fn config_validation_and_layout_arithmetic() {
        let cfg = config();
        cfg.validate().unwrap();
        let layout = cfg.layout().unwrap();
        assert_eq!(layout.key_bytes_per_block, 2 * 4 * 2 * 2 * 4);
        assert_eq!(layout.value_bytes_per_block, 2 * 4 * 2 * 2 * 4);
        assert_eq!(layout.total_bytes_per_block, 2 * layout.key_bytes_per_block);
        let mut bad = cfg.clone();
        bad.block_tokens = 0;
        assert!(matches!(bad.validate(), Err(KvError::InvalidConfig(_))));
        let mut quantized = cfg.clone();
        quantized.element_format = KvCacheType::Q8_0;
        assert!(matches!(
            quantized.validate(),
            Err(KvError::UnsupportedFormat(_))
        ));
        let mut free = cfg.clone();
        free.max_free_blocks = free.max_blocks + 1;
        assert!(matches!(free.validate(), Err(KvError::InvalidConfig(_))));
    }

    #[test]
    fn block_table_maps_positions_and_grows_with_usage() {
        let cfg = config();
        let (budget, manager) = setup_with_budget(cfg, 1_000_000);
        let seq = KvSequenceId::new(1);
        manager.create_sequence(KvContextId::new(1), seq).unwrap();
        assert_eq!(budget.used_bytes().unwrap(), 0);
        for position in 0..10u64 {
            let report = manager
                .append_token(
                    seq,
                    &key_token(2, 2, 2, position),
                    &value_token(2, 2, 2, position),
                )
                .unwrap();
            assert_eq!(report.position, position);
            assert_eq!(report.token_count_after, position + 1);
            assert_eq!(report.allocated_block, position % 4 == 0);
        }
        let sequence = manager.sequence(seq).unwrap();
        assert_eq!(sequence.token_count, 10);
        assert_eq!(sequence.block_table.len(), 3);
        assert_eq!(budget.used_bytes().unwrap(), 3 * 2 * 2 * 4 * 2 * 4 * 2);
        assert_eq!(
            budget.used_bytes().unwrap(),
            3 * manager.layout().total_bytes_per_block
        );
        let mapping = manager.position_mapping(seq, 9).unwrap();
        assert_eq!(mapping.logical_block, 2);
        assert_eq!(mapping.slot_in_block, 1);
        assert_eq!(
            mapping.block_id,
            sequence.block_table.block_for_position(9).unwrap()
        );
        let check = manager.verify_accounting().unwrap();
        assert!(check.ok, "{:?}", check.issues);
        assert_eq!(check.expected_bytes, budget.used_bytes().unwrap());
        let snapshot = budget.snapshot().unwrap();
        let kv = snapshot
            .categories
            .iter()
            .find(|entry| entry.category == BudgetCategory::KvCache)
            .unwrap()
            .bytes;
        assert_eq!(kv, budget.used_bytes().unwrap());
        let shutdown = manager.shutdown().unwrap();
        assert!(shutdown.shutdown_complete);
        assert_eq!(shutdown.sequences_cancelled, 1);
        assert_eq!(shutdown.slots_released, 3);
        assert_eq!(shutdown.free_slots_released, 0);
        assert_eq!(budget.used_bytes().unwrap(), 0);
        assert_eq!(manager.stats().unwrap().active_sequences, 0);
        assert!(matches!(
            manager.create_sequence(KvContextId::new(1), KvSequenceId::new(2)),
            Err(KvError::Shutdown)
        ));
        let repeated = manager.shutdown().unwrap();
        assert!(repeated.repeated);
        assert_eq!(budget.used_bytes().unwrap(), 0);
    }

    #[test]
    fn incremental_append_and_range_retrieval_preserve_data() {
        let cfg = config();
        let (_budget, manager) = setup_with_budget(cfg, 1_000_000);
        let seq = KvSequenceId::new(7);
        manager.create_sequence(KvContextId::new(1), seq).unwrap();
        let mut expected_k = Vec::new();
        let mut expected_v = Vec::new();
        for position in 0..13u64 {
            let k = key_token(2, 2, 2, position);
            let v = value_token(2, 2, 2, position);
            manager.append_token(seq, &k, &v).unwrap();
            expected_k.extend_from_slice(&k);
            expected_v.extend_from_slice(&v);
        }
        let token = manager.read_token(seq, 11).unwrap();
        assert_eq!(token.layers.len(), 2);
        for (layer, layer_data) in token.layers.iter().enumerate() {
            assert_eq!(layer_data.layer as usize, layer);
            let start = layer * 4;
            assert_eq!(
                &layer_data.key[..],
                &key_token(2, 2, 2, 11)[start..start + 4]
            );
            assert_eq!(
                &layer_data.value[..],
                &value_token(2, 2, 2, 11)[start..start + 4]
            );
        }
        for layer in 0..2u32 {
            let range = manager.read_layer_range(seq, layer, 2, 12).unwrap();
            let per_layer = 4usize;
            let layer_offset = layer as usize * per_layer;
            let mut expected_layer_k = Vec::new();
            let mut expected_layer_v = Vec::new();
            for position in 2..12u64 {
                let k = key_token(2, 2, 2, position);
                let v = value_token(2, 2, 2, position);
                expected_layer_k.extend_from_slice(&k[layer_offset..layer_offset + per_layer]);
                expected_layer_v.extend_from_slice(&v[layer_offset..layer_offset + per_layer]);
            }
            assert_eq!(range.key, expected_layer_k);
            assert_eq!(range.value, expected_layer_v);
        }
        let _ = expected_k;
        let _ = expected_v;
        assert!(matches!(
            manager.read_token(seq, 13),
            Err(KvError::InvalidPosition { .. })
        ));
        assert!(matches!(
            manager.read_layer_range(seq, 2, 0, 1),
            Err(KvError::InvalidLayer { .. })
        ));
        assert!(matches!(
            manager.read_layer_range(seq, 0, 5, 4),
            Err(KvError::InvalidRange { .. })
        ));
    }

    #[test]
    fn f16_and_bf16_storage_roundtrip_approximately() {
        for format in [KvCacheType::F16, KvCacheType::BF16] {
            let mut cfg = config();
            cfg.element_format = format;
            let (_budget, manager) = setup_with_budget(cfg, 1_000_000);
            let seq = KvSequenceId::new(1);
            manager.create_sequence(KvContextId::new(1), seq).unwrap();
            let k: Vec<f32> = (0..8).map(|i| (i as f32 - 3.5) * 0.125).collect();
            let v: Vec<f32> = (0..8).map(|i| (i as f32 + 1.0) * -0.25).collect();
            manager.append_token(seq, &k, &v).unwrap();
            let token = manager.read_token(seq, 0).unwrap();
            for layer in 0..2usize {
                for i in 0..4usize {
                    let actual = token.layers[layer].key[i];
                    let expected = k[layer * 4 + i];
                    let tolerance = if format == KvCacheType::F16 {
                        2e-3
                    } else {
                        2e-2
                    };
                    assert!(
                        (actual - expected).abs() <= tolerance,
                        "{format:?}: {actual} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn invalid_inputs_and_duplicate_release_are_rejected_without_drift() {
        let cfg = config();
        let (budget, manager) = setup_with_budget(cfg, 1_000_000);
        let seq = KvSequenceId::new(1);
        assert!(matches!(
            manager.create_sequence(KvContextId::new(2), seq),
            Err(KvError::ContextMismatch { .. })
        ));
        assert!(matches!(
            manager.create_sequence(KvContextId::new(1), KvSequenceId::new(0)),
            Err(KvError::InvalidId { .. })
        ));
        manager.create_sequence(KvContextId::new(1), seq).unwrap();
        assert!(matches!(
            manager.create_sequence(KvContextId::new(1), seq),
            Err(KvError::SequenceAlreadyExists(_))
        ));
        assert!(matches!(
            manager.release_sequence(KvSequenceId::new(99)),
            Err(KvError::UnknownSequence(_))
        ));
        assert!(matches!(
            manager.append_token(seq, &key_token(2, 2, 2, 0), &[0.0; 7]),
            Err(KvError::InvalidLength { .. })
        ));
        manager
            .append_token(seq, &key_token(2, 2, 2, 0), &value_token(2, 2, 2, 0))
            .unwrap();
        let first = manager.release_sequence(seq).unwrap();
        assert_eq!(first.blocks_released, 1);
        assert_eq!(budget.used_bytes().unwrap(), 0);
        assert!(matches!(
            manager.release_sequence(seq),
            Err(KvError::UnknownSequence(_))
        ));
        assert_eq!(budget.used_bytes().unwrap(), 0);
        assert!(manager.verify_accounting().unwrap().ok);
        manager.shutdown().unwrap();
        assert_eq!(budget.used_bytes().unwrap(), 0);
    }

    #[test]
    fn truncate_partial_release_and_cancel_sequence_release_blocks() {
        let cfg = config();
        let (budget, manager) = setup_with_budget(cfg, 1_000_000);
        let seq = KvSequenceId::new(1);
        manager.create_sequence(KvContextId::new(1), seq).unwrap();
        for position in 0..11u64 {
            manager
                .append_token(
                    seq,
                    &key_token(2, 2, 2, position),
                    &value_token(2, 2, 2, position),
                )
                .unwrap();
        }
        assert_eq!(
            budget.used_bytes().unwrap(),
            3 * manager.layout().total_bytes_per_block
        );
        // Keep 6 tokens: blocks 0 and 1 (partial block 1 is still retained).
        let report = manager.truncate_sequence(seq, 6).unwrap();
        assert_eq!(report.tokens_before, 11);
        assert_eq!(report.tokens_after, 6);
        assert_eq!(report.blocks_released, 1);
        assert_eq!(
            budget.used_bytes().unwrap(),
            2 * manager.layout().total_bytes_per_block
        );
        assert!(matches!(
            manager.read_token(seq, 6),
            Err(KvError::InvalidPosition { .. })
        ));
        let token = manager.read_token(seq, 5).unwrap();
        assert_eq!(token.layers[0].key[0], key_token(2, 2, 2, 5)[0]);
        // Appending after truncation overwrites within the retained partial block.
        manager
            .append_token(seq, &key_token(2, 2, 2, 6), &value_token(2, 2, 2, 6))
            .unwrap();
        assert_eq!(
            manager.read_token(seq, 6).unwrap().layers[0].key[0],
            key_token(2, 2, 2, 6)[0]
        );
        // Cancel releases remaining blocks and accounting exactly once.
        let cancelled = manager.cancel_sequence(seq).unwrap();
        assert_eq!(cancelled.tokens_released, 7);
        assert_eq!(cancelled.blocks_released, 2);
        assert_eq!(budget.used_bytes().unwrap(), 0);
        let stats = manager.stats().unwrap();
        assert_eq!(stats.sequences_cancelled, 1);
        assert_eq!(stats.blocks_freed, 3);
        assert!(manager.verify_accounting().unwrap().ok);
    }

    #[test]
    fn shared_prefix_fork_copy_on_write_and_retention_are_safe() {
        let cfg = config();
        let (budget, manager) = setup_with_budget(cfg, 1_000_000);
        let source = KvSequenceId::new(1);
        manager
            .create_sequence(KvContextId::new(1), source)
            .unwrap();
        for position in 0..9u64 {
            manager
                .append_token(
                    source,
                    &key_token(2, 2, 2, position),
                    &value_token(2, 2, 2, position),
                )
                .unwrap();
        }
        let prefix = manager.seal_prefix(source, 6).unwrap();
        let child = KvSequenceId::new(2);
        let fork_report = manager
            .create_sequence_from_prefix(KvContextId::new(1), child, prefix)
            .unwrap();
        assert_eq!(fork_report.prefix_tokens, 6);
        assert_eq!(manager.sequence(child).unwrap().token_count, 6);
        assert_eq!(
            budget.used_bytes().unwrap(),
            3 * manager.layout().total_bytes_per_block
        );

        // Source appends at position 9 (new block), child appends at position 6
        // inside a shared partial tail block -> copy-on-write.
        manager
            .append_token(child, &key_token(2, 2, 2, 100), &value_token(2, 2, 2, 100))
            .unwrap();
        let stats = manager.stats().unwrap();
        assert_eq!(stats.copy_on_writes, 1);
        // Shared prefix tokens remain unchanged and diverged suffix is separate.
        assert_eq!(
            manager.read_token(child, 0).unwrap().layers[0].key[0],
            key_token(2, 2, 2, 0)[0]
        );
        assert_eq!(
            manager.read_token(child, 6).unwrap().layers[0].key[0],
            key_token(2, 2, 2, 100)[0]
        );
        assert_eq!(
            manager.read_token(source, 8).unwrap().layers[0].key[0],
            key_token(2, 2, 2, 8)[0]
        );
        assert!(budget.used_bytes().unwrap() <= 4 * manager.layout().total_bytes_per_block);

        // Active sequences cannot be evicted; releasing them leaves retained
        // prefix blocks only until the prefix handle is released.
        manager.release_sequence(source).unwrap();
        manager.release_sequence(child).unwrap();
        let after_sequences = budget.used_bytes().unwrap();
        assert!(after_sequences > 0);
        let release = manager.release_prefix(prefix).unwrap();
        assert_eq!(release.blocks_unreferenced, 2);
        assert_eq!(budget.used_bytes().unwrap(), 0);
        assert!(manager.verify_accounting().unwrap().ok);
    }

    #[test]
    fn fork_clone_and_eviction_policy_protect_active_sequences() {
        let mut cfg = config();
        cfg.max_blocks = 16;
        cfg.max_retained_prefixes = 2;
        cfg.eviction_policy = KvEvictionPolicy::EvictUnreferencedLru;
        let (budget, manager) = setup_with_budget(cfg, 1_000_000);
        let source = KvSequenceId::new(1);
        manager
            .create_sequence(KvContextId::new(1), source)
            .unwrap();
        for position in 0..8u64 {
            manager
                .append_token(
                    source,
                    &key_token(2, 2, 2, position),
                    &value_token(2, 2, 2, position),
                )
                .unwrap();
        }
        let fork = manager.fork_sequence(source, KvSequenceId::new(2)).unwrap();
        assert_eq!(fork.shared_blocks.len(), 2);
        assert_eq!(
            budget.used_bytes().unwrap(),
            2 * manager.layout().total_bytes_per_block
        );
        // Append to both forks: both write into shared partial tail -> CoW each.
        manager
            .append_token(source, &key_token(2, 2, 2, 8), &value_token(2, 2, 2, 8))
            .unwrap();
        // Fork has token_count 8; appending position 8 needs a new block (2 is full).
        manager
            .append_token(
                KvSequenceId::new(2),
                &key_token(2, 2, 2, 18),
                &value_token(2, 2, 2, 18),
            )
            .unwrap();
        assert_eq!(
            manager.read_token(source, 8).unwrap().layers[0].key[0],
            key_token(2, 2, 2, 8)[0]
        );
        assert_eq!(
            manager.read_token(KvSequenceId::new(2), 8).unwrap().layers[0].key[0],
            key_token(2, 2, 2, 18)[0]
        );
        // Retained prefix handles are evicted LRU under pressure, but active
        // sequence blocks are never evicted.
        let seq3 = KvSequenceId::new(3);
        manager.create_sequence(KvContextId::new(1), seq3).unwrap();
        for position in 0..8u64 {
            manager
                .append_token(
                    seq3,
                    &key_token(2, 2, 2, 200 + position),
                    &value_token(2, 2, 2, 200 + position),
                )
                .unwrap();
        }
        let prefix1 = manager.seal_prefix(seq3, 8).unwrap();
        let seq4 = KvSequenceId::new(4);
        manager.create_sequence(KvContextId::new(1), seq4).unwrap();
        for position in 0..8u64 {
            manager
                .append_token(
                    seq4,
                    &key_token(2, 2, 2, 300 + position),
                    &value_token(2, 2, 2, 300 + position),
                )
                .unwrap();
        }
        let prefix2 = manager.seal_prefix(seq4, 8).unwrap();
        // Release sequences 3 and 4 so only retained prefixes hold their blocks.
        manager.release_sequence(seq3).unwrap();
        manager.release_sequence(seq4).unwrap();
        assert!(manager.prefix(prefix1).is_ok());
        assert!(manager.prefix(prefix2).is_ok());
        // Force one more retained prefix; capacity evicts the LRU prefix.
        let seq5 = KvSequenceId::new(5);
        manager.create_sequence(KvContextId::new(1), seq5).unwrap();
        for position in 0..4u64 {
            manager
                .append_token(
                    seq5,
                    &key_token(2, 2, 2, 400 + position),
                    &value_token(2, 2, 2, 400 + position),
                )
                .unwrap();
        }
        let prefix3 = manager.seal_prefix(seq5, 4).unwrap();
        assert!(manager.prefix(prefix3).is_ok());
        assert!(matches!(
            manager.prefix(prefix1),
            Err(KvError::UnknownPrefix(_))
        ));
        // Active source/fork data still intact throughout.
        assert_eq!(
            manager.read_token(source, 0).unwrap().layers[0].key[0],
            key_token(2, 2, 2, 0)[0]
        );
        assert_eq!(
            manager.read_token(KvSequenceId::new(2), 0).unwrap().layers[0].key[0],
            key_token(2, 2, 2, 0)[0]
        );
        manager.release_prefix(prefix2).unwrap();
        manager.release_prefix(prefix3).unwrap();
        manager.release_sequence(source).unwrap();
        manager.release_sequence(KvSequenceId::new(2)).unwrap();
        manager.release_sequence(seq5).unwrap();
        assert_eq!(budget.used_bytes().unwrap(), 0);
        assert!(manager.verify_accounting().unwrap().ok);
    }

    #[test]
    fn eviction_policy_reclaims_only_unreferenced_prefixes_and_reject_refuses() {
        let mut cfg = config();
        cfg.block_tokens = 4;
        cfg.max_blocks = 2;
        cfg.max_free_blocks = 0;
        cfg.max_retained_prefixes = 2;
        cfg.eviction_policy = KvEvictionPolicy::EvictUnreferencedLru;
        let (budget, manager) = setup_with_budget(cfg.clone(), 1_000_000);
        let seq1 = KvSequenceId::new(1);
        manager.create_sequence(KvContextId::new(1), seq1).unwrap();
        for position in 0..8u64 {
            manager
                .append_token(
                    seq1,
                    &key_token(2, 2, 2, position),
                    &value_token(2, 2, 2, position),
                )
                .unwrap();
        }
        let prefix = manager.seal_prefix(seq1, 8).unwrap();
        manager.release_sequence(seq1).unwrap();
        assert_eq!(
            budget.used_bytes().unwrap(),
            2 * manager.layout().total_bytes_per_block
        );
        // Active sequence data at the capacity limit cannot be evicted.
        let active = KvSequenceId::new(2);
        manager
            .create_sequence(KvContextId::new(1), active)
            .unwrap();
        for position in 0..8u64 {
            manager
                .append_token(
                    active,
                    &key_token(2, 2, 2, 100 + position),
                    &value_token(2, 2, 2, 100 + position),
                )
                .unwrap();
        }
        assert!(matches!(
            manager.append_token(active, &key_token(2, 2, 2, 300), &value_token(2, 2, 2, 300),),
            Err(KvError::CapacityExceeded { .. })
        ));
        // Releasing the active sequence lets the retired prefix be evicted
        // when a new sequence needs the blocks. Active data is still safe
        // until its explicit release; new allocation can now evict retired
        // prefix storage.
        manager.release_sequence(active).unwrap();
        let seq3 = KvSequenceId::new(3);
        manager.create_sequence(KvContextId::new(1), seq3).unwrap();
        for position in 0..8u64 {
            manager
                .append_token(
                    seq3,
                    &key_token(2, 2, 2, 400 + position),
                    &value_token(2, 2, 2, 400 + position),
                )
                .unwrap();
        }
        assert!(matches!(
            manager.prefix(prefix),
            Err(KvError::UnknownPrefix(_))
        ));
        assert_eq!(
            manager.read_token(seq3, 0).unwrap().layers[0].key[0],
            key_token(2, 2, 2, 400)[0]
        );
        manager.release_sequence(seq3).unwrap();
        manager.shutdown().unwrap();
        assert_eq!(budget.used_bytes().unwrap(), 0);

        // Reject policy refuses at capacity without evicting retained prefix.
        cfg.eviction_policy = KvEvictionPolicy::Reject;
        let (budget2, manager2) = setup_with_budget(cfg, 1_000_000);
        let seq4 = KvSequenceId::new(4);
        manager2.create_sequence(KvContextId::new(1), seq4).unwrap();
        for position in 0..8u64 {
            manager2
                .append_token(
                    seq4,
                    &key_token(2, 2, 2, position),
                    &value_token(2, 2, 2, position),
                )
                .unwrap();
        }
        let prefix2 = manager2.seal_prefix(seq4, 8).unwrap();
        manager2.release_sequence(seq4).unwrap();
        let seq5 = KvSequenceId::new(5);
        manager2.create_sequence(KvContextId::new(1), seq5).unwrap();
        assert!(matches!(
            manager2.append_token(seq5, &key_token(2, 2, 2, 0), &value_token(2, 2, 2, 0),),
            Err(KvError::CapacityExceeded { .. })
        ));
        assert!(manager2.prefix(prefix2).is_ok());
        assert_eq!(
            budget2.used_bytes().unwrap(),
            2 * manager2.layout().total_bytes_per_block
        );
        manager2.release_prefix(prefix2).unwrap();
        manager2.release_sequence(seq5).unwrap();
        manager2.shutdown().unwrap();
        assert_eq!(budget2.used_bytes().unwrap(), 0);
    }

    #[test]
    fn allocation_failure_rolls_back_budget_without_partial_state() {
        let cfg = config();
        let block_bytes = cfg.layout().unwrap().total_bytes_per_block;
        let key_bytes = cfg.layout().unwrap().key_bytes_per_block;
        // Enough for K but not V: K reservation must be rolled back.
        let (budget, manager) = setup_with_budget(cfg.clone(), key_bytes);
        let seq = KvSequenceId::new(1);
        manager.create_sequence(KvContextId::new(1), seq).unwrap();
        let error = manager
            .append_token(seq, &key_token(2, 2, 2, 0), &value_token(2, 2, 2, 0))
            .unwrap_err();
        assert!(matches!(error, KvError::InsufficientMemory { .. }));
        assert_eq!(budget.used_bytes().unwrap(), 0);
        assert_eq!(manager.sequence(seq).unwrap().token_count, 0);
        assert_eq!(manager.stats().unwrap().budget_rollbacks, 1);
        assert!(manager.verify_accounting().unwrap().ok);
        manager.shutdown().unwrap();
        assert_eq!(budget.used_bytes().unwrap(), 0);

        // Injected host allocation failure after K allocation also rolls back.
        let (_budget2, manager2) = setup_with_budget(cfg.clone(), block_bytes * 4);
        let seq2 = KvSequenceId::new(1);
        manager2.create_sequence(KvContextId::new(1), seq2).unwrap();
        manager2.fail_next_slot_after_key();
        let error = manager2
            .append_token(seq2, &key_token(2, 2, 2, 0), &value_token(2, 2, 2, 0))
            .unwrap_err();
        assert!(matches!(error, KvError::AllocationFailed { .. }));
        assert_eq!(_budget2.used_bytes().unwrap(), 0);
        assert_eq!(manager2.stats().unwrap().allocation_failures, 1);
        assert!(manager2.verify_accounting().unwrap().ok);
        // Manager still works after rollback.
        manager2
            .append_token(seq2, &key_token(2, 2, 2, 0), &value_token(2, 2, 2, 0))
            .unwrap();
        assert_eq!(manager2.sequence(seq2).unwrap().token_count, 1);
        manager2.shutdown().unwrap();
        assert_eq!(_budget2.used_bytes().unwrap(), 0);
    }

    #[test]
    fn partial_write_failure_leaves_committed_history_unchanged() {
        let cfg = config();
        let (budget, manager) = setup_with_budget(cfg, 1_000_000);
        let seq = KvSequenceId::new(1);
        manager.create_sequence(KvContextId::new(1), seq).unwrap();
        manager
            .append_token(seq, &key_token(2, 2, 2, 0), &value_token(2, 2, 2, 0))
            .unwrap();
        manager.fail_next_v_write();
        let error = manager
            .append_token(seq, &key_token(2, 2, 2, 1), &value_token(2, 2, 2, 1))
            .unwrap_err();
        assert!(matches!(error, KvError::InjectedFailure(_)));
        assert_eq!(manager.sequence(seq).unwrap().token_count, 1);
        assert_eq!(
            manager.read_token(seq, 0).unwrap().layers[0].key[0],
            key_token(2, 2, 2, 0)[0]
        );
        assert!(manager.read_token(seq, 1).is_err());
        assert_eq!(
            budget.used_bytes().unwrap(),
            manager.layout().total_bytes_per_block
        );
        assert!(manager.verify_accounting().unwrap().ok);
        // Retry succeeds and overwrites the uncommitted slot.
        manager
            .append_token(seq, &key_token(2, 2, 2, 1), &value_token(2, 2, 2, 1))
            .unwrap();
        assert_eq!(
            manager.read_token(seq, 1).unwrap().layers[0].key[0],
            key_token(2, 2, 2, 1)[0]
        );
        manager.shutdown().unwrap();
        assert_eq!(budget.used_bytes().unwrap(), 0);
    }

    #[test]
    fn free_block_reuse_and_trim_release_accounting() {
        let mut cfg = config();
        cfg.max_free_blocks = 2;
        let (budget, manager) = setup_with_budget(cfg, 1_000_000);
        let seq1 = KvSequenceId::new(1);
        manager.create_sequence(KvContextId::new(1), seq1).unwrap();
        for position in 0..8u64 {
            manager
                .append_token(
                    seq1,
                    &key_token(2, 2, 2, position),
                    &value_token(2, 2, 2, position),
                )
                .unwrap();
        }
        let bytes = budget.used_bytes().unwrap();
        assert_eq!(bytes, 2 * manager.layout().total_bytes_per_block);
        manager.release_sequence(seq1).unwrap();
        // Two released slots are retained and still charged.
        assert_eq!(budget.used_bytes().unwrap(), bytes);
        let stats = manager.stats().unwrap();
        assert_eq!(stats.free_blocks, 2);
        assert_eq!(stats.live_blocks, 0);
        let seq2 = KvSequenceId::new(2);
        manager.create_sequence(KvContextId::new(1), seq2).unwrap();
        for position in 0..8u64 {
            manager
                .append_token(
                    seq2,
                    &key_token(2, 2, 2, 10 + position),
                    &value_token(2, 2, 2, 10 + position),
                )
                .unwrap();
        }
        let stats = manager.stats().unwrap();
        assert_eq!(stats.physical_block_reuses, 2);
        assert_eq!(stats.slots_created, 2);
        assert_eq!(budget.used_bytes().unwrap(), bytes);
        manager.release_sequence(seq2).unwrap();
        let trim = manager.trim_free_blocks().unwrap();
        assert_eq!(trim.free_slots_dropped, 2);
        assert_eq!(trim.budget_released_bytes, bytes);
        assert_eq!(budget.used_bytes().unwrap(), 0);
        assert!(manager.verify_accounting().unwrap().ok);
        manager.shutdown().unwrap();
        assert_eq!(budget.used_bytes().unwrap(), 0);
    }

    #[test]
    fn concurrent_sequences_allocate_release_and_read_thread_safely() {
        let mut cfg = config();
        cfg.max_blocks = 128;
        cfg.max_sequences = 64;
        cfg.max_tokens_per_sequence = 512;
        let (budget, manager) = setup_with_budget(cfg, 10_000_000);
        let manager = Arc::new(manager);
        let mut handles = Vec::new();
        for thread_index in 0..8u64 {
            let manager = Arc::clone(&manager);
            handles.push(thread::spawn(move || {
                let seq = KvSequenceId::new(100 + thread_index);
                manager.create_sequence(KvContextId::new(1), seq).unwrap();
                for round in 0..20u64 {
                    let position = round;
                    manager
                        .append_token(
                            seq,
                            &key_token(2, 2, 2, thread_index * 1000 + position),
                            &value_token(2, 2, 2, thread_index * 1000 + position),
                        )
                        .unwrap();
                }
                for position in 0..20u64 {
                    let token = manager.read_token(seq, position).unwrap();
                    assert_eq!(
                        token.layers[0].key[0],
                        key_token(2, 2, 2, thread_index * 1000 + position)[0]
                    );
                }
                manager.release_sequence(seq).unwrap();
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
        assert_eq!(manager.stats().unwrap().active_sequences, 0);
        assert_eq!(budget.used_bytes().unwrap(), 0);
        assert!(manager.verify_accounting().unwrap().ok);
        manager.shutdown().unwrap();
        assert_eq!(budget.used_bytes().unwrap(), 0);
    }

    #[test]
    fn budget_exhaustion_with_active_async_streaming_workers_is_observable() {
        use crate::async_streaming::{AsyncLoadOptions, AsyncStreamingConfig, AsyncWeightRuntime};
        use crate::weight_streaming::{
            WeightStreamingConfig, WeightStreamingManager, WeightUnitId,
        };
        use ramforge_core::datasource::GgufDataSource;
        use ramforge_core::model::align_offset;
        use std::io::Write;
        use tempfile::NamedTempFile;

        fn write_string(buffer: &mut Vec<u8>, value: &str) {
            buffer
                .write_all(&(value.len() as u64).to_le_bytes())
                .unwrap();
            buffer.write_all(value.as_bytes()).unwrap();
        }
        fn write_u32(buffer: &mut Vec<u8>, value: u32) {
            buffer.write_all(&value.to_le_bytes()).unwrap();
        }
        fn write_u64(buffer: &mut Vec<u8>, value: u64) {
            buffer.write_all(&value.to_le_bytes()).unwrap();
        }
        fn write_kv_u32(buffer: &mut Vec<u8>, key: &str, value: u32) {
            write_string(buffer, key);
            write_u32(buffer, 4);
            write_u32(buffer, value);
        }
        let mut tensors: Vec<(String, Vec<u64>, u64)> = Vec::new();
        tensors.push(("token_embd.weight".to_string(), vec![64], 0));
        for layer in 0..4u32 {
            tensors.push((
                format!("blk.{layer}.attn_q.weight"),
                vec![128],
                256 + u64::from(layer) * 512,
            ));
        }
        tensors.push((
            "blk.1.ffn_gate_exps.weight".to_string(),
            vec![2, 2, 4],
            3840,
        ));
        let payload: Vec<u8> = (0..(48 * 1024u32))
            .map(|index| ((index * 11 + 3) & 0xff) as u8)
            .collect();
        let mut buffer = Vec::new();
        buffer.extend_from_slice(b"GGUF");
        write_u32(&mut buffer, 3);
        write_u64(&mut buffer, tensors.len() as u64);
        write_u64(&mut buffer, 4);
        write_string(&mut buffer, "general.architecture");
        write_u32(&mut buffer, 8);
        write_string(&mut buffer, "deepseek2");
        write_kv_u32(&mut buffer, "deepseek2.expert_count", 4);
        write_kv_u32(&mut buffer, "deepseek2.expert_used_count", 2);
        write_kv_u32(&mut buffer, "deepseek2.block_count", 4);
        for (name, dimensions, offset) in &tensors {
            write_string(&mut buffer, name);
            write_u32(&mut buffer, dimensions.len() as u32);
            for dimension in dimensions {
                write_u64(&mut buffer, *dimension);
            }
            write_u32(&mut buffer, 0);
            write_u64(&mut buffer, *offset);
        }
        let position = buffer.len() as u64;
        let aligned = align_offset(position, 32);
        buffer.extend(vec![0u8; (aligned - position) as usize]);
        buffer.extend_from_slice(&payload);
        let mut file = NamedTempFile::new().unwrap();
        file.write_all(&buffer).unwrap();
        file.flush().unwrap();
        let source = Arc::new(GgufDataSource::open(file.path()).unwrap());
        // 5 KiB keeps the KV budget bound below max_blocks (16 * 256 = 4 KiB
        // plus at least one worker's staging/resident charge) regardless of
        // whether one or both workers retain staging buffers, so this test
        // deterministically observes budget exhaustion rather than capacity.
        let budget = Arc::new(SharedMemoryBudget::new(5 * 1024).unwrap());
        let weights = Arc::new(Mutex::new(
            WeightStreamingManager::new(WeightStreamingConfig {
                resident_capacity_bytes: 4 * 1024,
                staging_bytes: 1024,
            })
            .unwrap(),
        ));
        let runtime = AsyncWeightRuntime::new(
            Arc::clone(&weights),
            Arc::clone(&budget),
            Arc::clone(&source),
            AsyncStreamingConfig {
                worker_count: 2,
                queue_capacity: 4,
            },
        )
        .unwrap();
        // Load two weight tensors so resident weights + worker staging occupy
        // part of the shared budget while workers are alive.
        let ticket_one = runtime
            .submit(
                WeightUnitId::Tensor {
                    name: "blk.0.attn_q.weight".to_string(),
                },
                AsyncLoadOptions::demand(),
            )
            .unwrap();
        ticket_one.completion();
        let ticket_two = runtime
            .submit(
                WeightUnitId::Tensor {
                    name: "blk.1.attn_q.weight".to_string(),
                },
                AsyncLoadOptions::demand(),
            )
            .unwrap();
        ticket_two.completion();
        let used_by_streaming = budget.used_bytes().unwrap();
        assert!(used_by_streaming > 0);

        let mut cfg = config();
        cfg.block_tokens = 4;
        cfg.max_blocks = 16;
        let manager = KvCacheManager::new(cfg, Arc::clone(&budget)).unwrap();
        let seq = KvSequenceId::new(1);
        manager.create_sequence(KvContextId::new(1), seq).unwrap();
        // KV shares the same budget and sees the remaining capacity; some
        // block allocations succeed until the budget is exhausted, with no
        // accounting drift.
        let mut appended = 0u64;
        let error = loop {
            match manager.append_token(
                seq,
                &key_token(2, 2, 2, appended),
                &value_token(2, 2, 2, appended),
            ) {
                Ok(_) => appended += 1,
                Err(error) => break error,
            }
        };
        assert!(matches!(error, KvError::InsufficientMemory { .. }));
        let snapshot = budget.snapshot().unwrap();
        let kv_bytes = snapshot
            .categories
            .iter()
            .find(|entry| entry.category == BudgetCategory::KvCache)
            .unwrap()
            .bytes;
        assert_eq!(kv_bytes, manager.stats().unwrap().bytes_charged);
        assert!(manager.verify_accounting().unwrap().ok);
        let before_shutdown = budget.used_bytes().unwrap();
        manager.shutdown().unwrap();
        assert!(budget.used_bytes().unwrap() < before_shutdown);
        assert_eq!(budget.snapshot().unwrap().used_bytes, used_by_streaming);
        runtime.shutdown().unwrap();
        let mut guard = budget.lock_budget().unwrap();
        weights.lock().unwrap().close(&mut guard).unwrap();
        drop(guard);
        assert_eq!(budget.used_bytes().unwrap(), 0);
    }
}
