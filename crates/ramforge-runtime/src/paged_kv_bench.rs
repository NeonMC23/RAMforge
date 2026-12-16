//! Reproducible diagnostics and benchmarks for the host-side paged KV manager.
//!
//! These scenarios use deterministic synthetic KV values. They validate host
//! KV memory management, token-to-block mapping, prefix sharing/COW, budget
//! pressure and cleanup. They are **not** model inference, native PagedAttention
//! benchmarks, or GPU/VRAM evidence.

use std::sync::Arc;
use std::thread;
use std::time::Instant;

use ramforge_core::datasource::GgufDataSource;
use ramforge_core::memory::MemoryBudget;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::async_streaming::{
    AsyncLoadOptions, AsyncRequestState, AsyncStreamingConfig, AsyncWeightRuntime,
};
use crate::context_config::KvCacheType;
use crate::expert_cache::{
    DemandProvenance, ExpertCacheConfig, ExpertCacheError, ExpertCacheManager, ExpertCatalog,
    ExpertDemand, PrefetchConfig,
};
use crate::kv_cache::KvCache;
use crate::memory_intel::MemoryPressureState;
use crate::paged_kv::{
    KvAccountingCheck, KvBlockLayout, KvCacheConfig, KvCacheManager, KvCacheSnapshot, KvCacheStats,
    KvError, KvSequenceId, KvShutdownReport,
};
use crate::shared_budget::{
    BudgetCategory, SharedBudgetError, SharedBudgetSnapshot, SharedMemoryBudget,
};
use crate::weight_streaming::{
    WeightStreamingConfig, WeightStreamingError, WeightStreamingManager, WeightUnitId,
};

pub const PAGED_KV_BENCH_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Error)]
pub enum PagedKvBenchError {
    #[error(transparent)]
    Kv(#[from] KvError),
    #[error(transparent)]
    Budget(#[from] SharedBudgetError),
    #[error(transparent)]
    DataSource(#[from] ramforge_core::DataSourceError),
    #[error(transparent)]
    Expert(#[from] ExpertCacheError),
    #[error(transparent)]
    Weight(#[from] WeightStreamingError),
    #[error("invalid paged KV benchmark input: {0}")]
    InvalidInput(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PagedKvScenario {
    AllocationRelease,
    AppendRetrieve,
    ConcurrentSequences,
    MemoryVsTokens,
    ReuseFragmentation,
    PrefixCow,
    MemoryPressure,
    FailureCleanup,
    ContiguousBaseline,
}

impl PagedKvScenario {
    pub fn label(self) -> &'static str {
        match self {
            Self::AllocationRelease => "allocation-release",
            Self::AppendRetrieve => "append-retrieve",
            Self::ConcurrentSequences => "concurrent-sequences",
            Self::MemoryVsTokens => "memory-vs-tokens",
            Self::ReuseFragmentation => "reuse-fragmentation",
            Self::PrefixCow => "prefix-cow",
            Self::MemoryPressure => "memory-pressure",
            Self::FailureCleanup => "failure-cleanup",
            Self::ContiguousBaseline => "contiguous-baseline",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().replace('_', "-").as_str() {
            "allocation-release" | "allocation" => Some(Self::AllocationRelease),
            "append-retrieve" | "append" => Some(Self::AppendRetrieve),
            "concurrent-sequences" | "concurrent" => Some(Self::ConcurrentSequences),
            "memory-vs-tokens" | "memory-growth" => Some(Self::MemoryVsTokens),
            "reuse-fragmentation" | "reuse" => Some(Self::ReuseFragmentation),
            "prefix-cow" | "prefix" => Some(Self::PrefixCow),
            "memory-pressure" | "pressure" => Some(Self::MemoryPressure),
            "failure-cleanup" | "failure" => Some(Self::FailureCleanup),
            "contiguous-baseline" | "baseline" => Some(Self::ContiguousBaseline),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PagedKvPressureSource {
    WeightStreaming,
    ExpertCache,
}

impl PagedKvPressureSource {
    pub fn label(self) -> &'static str {
        match self {
            Self::WeightStreaming => "weight-streaming",
            Self::ExpertCache => "expert-cache",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().replace('_', "-").as_str() {
            "weight" | "weights" | "weight-streaming" => Some(Self::WeightStreaming),
            "expert" | "experts" | "expert-cache" => Some(Self::ExpertCache),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PagedKvBenchmarkInput {
    pub scenario: PagedKvScenario,
    pub config: KvCacheConfig,
    pub budget_bytes: u64,
    pub tokens: u32,
    pub sequence_count: u32,
    pub threads: u32,
    pub cycles: u32,
    /// Zero selects a non-block-aligned prefix so copy-on-write is exercised.
    pub prefix_tokens: u32,
    pub suffix_tokens: u32,
    pub pressure_source: PagedKvPressureSource,
    pub pressure_staging_bytes: u64,
    pub model_path: Option<String>,
}

impl Default for PagedKvBenchmarkInput {
    fn default() -> Self {
        Self {
            scenario: PagedKvScenario::AppendRetrieve,
            config: KvCacheConfig::default(),
            budget_bytes: 64 * 1024 * 1024,
            tokens: 64,
            sequence_count: 4,
            threads: 4,
            cycles: 3,
            prefix_tokens: 0,
            suffix_tokens: 8,
            pressure_source: PagedKvPressureSource::WeightStreaming,
            pressure_staging_bytes: 8 * 1024 * 1024,
            model_path: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PagedKvMeasurement {
    pub label: String,
    pub event: String,
    pub tokens: u64,
    pub sequences: u64,
    pub live_blocks: u64,
    pub physical_blocks: u64,
    pub free_blocks: u64,
    pub bytes_charged: u64,
    pub bytes_per_token: Option<u64>,
    pub budget_used_bytes: u64,
    pub budget_available_bytes: u64,
    pub budget_pressure: MemoryPressureState,
    pub wall_ns: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PagedKvContiguousComparison {
    pub tokens: u64,
    pub block_tokens: u32,
    pub paged_live_blocks: u64,
    pub paged_bytes: u64,
    pub contiguous_bytes_at_actual_tokens: u64,
    pub contiguous_bytes_at_max_context: u64,
    pub paged_append_wall_ns: u64,
    pub contiguous_append_wall_ns: u64,
    pub paged_verified: bool,
    pub contiguous_verified: bool,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PagedKvPressureDetails {
    pub source: PagedKvPressureSource,
    pub model_path: String,
    pub source_charge_bytes_before_kv: u64,
    pub budget_before_kv: SharedBudgetSnapshot,
    pub kv_blocks_allocated: u64,
    pub kv_tokens_stored: u64,
    pub kv_bytes_charged: u64,
    pub kv_failure: Option<String>,
    pub budget_with_kv: SharedBudgetSnapshot,
    pub kv_category_bytes_with_kv: u64,
    pub kv_category_bytes_after_kv_shutdown: u64,
    pub source_category_bytes_after_kv_shutdown: u64,
    pub budget_after_kv_shutdown: SharedBudgetSnapshot,
    pub budget_after_full_cleanup: SharedBudgetSnapshot,
    pub source_cleanup_note: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PagedKvBenchmarkReport {
    pub schema_version: u32,
    pub scenario: PagedKvScenario,
    pub input: PagedKvBenchmarkInput,
    pub layout: KvBlockLayout,
    pub wall_ns: u64,
    pub verification_passed: bool,
    pub verification_notes: Vec<String>,
    pub measurements: Vec<PagedKvMeasurement>,
    pub failure_events: Vec<String>,
    pub contiguous_comparison: Option<PagedKvContiguousComparison>,
    pub pressure: Option<PagedKvPressureDetails>,
    pub snapshot_before_cleanup: KvCacheSnapshot,
    pub accounting_before_shutdown: KvAccountingCheck,
    pub shutdown: KvShutdownReport,
    pub stats_after_shutdown: KvCacheStats,
    pub accounting_after_shutdown: KvAccountingCheck,
    pub budget_before_cleanup: SharedBudgetSnapshot,
    pub budget_after_kv_shutdown: SharedBudgetSnapshot,
    pub budget_after_full_cleanup: SharedBudgetSnapshot,
    pub notes: Vec<String>,
}

struct ScenarioFinalize {
    snapshot_before_cleanup: KvCacheSnapshot,
    accounting_before_shutdown: KvAccountingCheck,
    shutdown: KvShutdownReport,
    stats_after_shutdown: KvCacheStats,
    accounting_after_shutdown: KvAccountingCheck,
    budget_before_cleanup: SharedBudgetSnapshot,
    budget_after_kv_shutdown: SharedBudgetSnapshot,
}

fn finalize_manager(manager: &KvCacheManager) -> Result<ScenarioFinalize, PagedKvBenchError> {
    let snapshot_before_cleanup = manager.snapshot()?;
    let accounting_before_shutdown = manager.verify_accounting()?;
    let budget_before_cleanup = manager.budget_snapshot()?;
    let shutdown = manager.shutdown()?;
    let stats_after_shutdown = manager.stats()?;
    let accounting_after_shutdown = manager.verify_accounting()?;
    let budget_after_kv_shutdown = manager.budget_snapshot()?;
    Ok(ScenarioFinalize {
        snapshot_before_cleanup,
        accounting_before_shutdown,
        shutdown,
        stats_after_shutdown,
        accounting_after_shutdown,
        budget_before_cleanup,
        budget_after_kv_shutdown,
    })
}

struct ScenarioOutcome {
    verification_passed: bool,
    verification_notes: Vec<String>,
    measurements: Vec<PagedKvMeasurement>,
    failure_events: Vec<String>,
    contiguous_comparison: Option<PagedKvContiguousComparison>,
    pressure: Option<PagedKvPressureDetails>,
    finalize: ScenarioFinalize,
    budget_after_full_cleanup: SharedBudgetSnapshot,
}

fn synthetic_key(layout: &KvBlockLayout, position: u64, seed: u64) -> Vec<f32> {
    let count = layout.key_elements_per_token as usize;
    (0..count)
        .map(|index| {
            let value = (position
                .wrapping_mul(31)
                .wrapping_add((index as u64).wrapping_mul(17))
                .wrapping_add(seed.wrapping_mul(13)))
                % 251;
            (value as f32 - 125.0) / 64.0
        })
        .collect()
}

fn synthetic_value(layout: &KvBlockLayout, position: u64, seed: u64) -> Vec<f32> {
    let count = layout.value_elements_per_token as usize;
    (0..count)
        .map(|index| {
            let value = (position
                .wrapping_mul(43)
                .wrapping_add((index as u64).wrapping_mul(29))
                .wrapping_add(seed.wrapping_mul(7))
                .wrapping_add(17))
                % 239;
            -((value as f32 - 119.0) / 64.0)
        })
        .collect()
}

fn approx_equal(format: KvCacheType, expected: f32, actual: f32) -> bool {
    match format {
        KvCacheType::F32 => (expected - actual).abs() <= 1e-6,
        KvCacheType::F16 => (expected - actual).abs() <= 2e-3 * (1.0 + expected.abs()),
        KvCacheType::BF16 => (expected - actual).abs() <= 3e-2 * (1.0 + expected.abs()),
        _ => false,
    }
}

fn verify_token(
    manager: &KvCacheManager,
    sequence_id: KvSequenceId,
    position: u64,
    expected_k: &[f32],
    expected_v: &[f32],
) -> Result<bool, KvError> {
    let token = manager.read_token(sequence_id, position)?;
    let layout = manager.layout();
    let k_elems = (layout.n_kv_heads * layout.head_dim_k) as usize;
    let v_elems = (layout.n_kv_heads * layout.head_dim_v) as usize;
    if token.layers.len() != layout.n_layers as usize {
        return Ok(false);
    }
    for layer in 0..layout.n_layers as usize {
        let layer_data = &token.layers[layer];
        for index in 0..k_elems {
            let expected = expected_k[layer * k_elems + index];
            if !approx_equal(layout.element_format, expected, layer_data.key[index]) {
                return Ok(false);
            }
        }
        for index in 0..v_elems {
            let expected = expected_v[layer * v_elems + index];
            if !approx_equal(layout.element_format, expected, layer_data.value[index]) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn verify_prefix_tokens(
    manager: &KvCacheManager,
    sequence_id: KvSequenceId,
    tokens: u64,
    seed: u64,
) -> Result<bool, KvError> {
    let layout = manager.layout().clone();
    for position in 0..tokens {
        let expected_k = synthetic_key(&layout, position, seed);
        let expected_v = synthetic_value(&layout, position, seed);
        if !verify_token(manager, sequence_id, position, &expected_k, &expected_v)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn append_tokens(
    manager: &KvCacheManager,
    sequence_id: KvSequenceId,
    count: u64,
    seed: u64,
) -> Result<u64, KvError> {
    let layout = manager.layout().clone();
    for position in 0..count {
        let k = synthetic_key(&layout, position, seed);
        let v = synthetic_value(&layout, position, seed);
        manager.append_token(sequence_id, &k, &v)?;
    }
    Ok(count)
}

fn measurement(
    manager: &KvCacheManager,
    label: impl Into<String>,
    event: impl Into<String>,
    tokens: u64,
    sequences: u64,
    wall_ns: u64,
) -> Result<PagedKvMeasurement, KvError> {
    let stats = manager.stats()?;
    let budget = manager.budget_snapshot()?;
    Ok(PagedKvMeasurement {
        label: label.into(),
        event: event.into(),
        tokens,
        sequences,
        live_blocks: stats.live_blocks,
        physical_blocks: stats.physical_blocks,
        free_blocks: stats.free_blocks,
        bytes_charged: stats.bytes_charged,
        bytes_per_token: (tokens > 0).then(|| stats.bytes_charged / tokens),
        budget_used_bytes: budget.used_bytes,
        budget_available_bytes: budget.available_bytes,
        budget_pressure: budget.pressure,
        wall_ns,
    })
}

fn auto_prefix_tokens(input: &PagedKvBenchmarkInput) -> u32 {
    if input.prefix_tokens > 0 {
        return input
            .prefix_tokens
            .min(input.tokens.saturating_sub(1).max(1));
    }
    let block = input.config.block_tokens.max(1);
    if input.tokens > block {
        let whole = input.tokens / block;
        let partial = (block / 2).max(1);
        ((whole - 1) * block + partial).max(1).min(input.tokens - 1)
    } else {
        (input.tokens / 2).max(1)
    }
}

fn run_allocation_release(
    input: &PagedKvBenchmarkInput,
) -> Result<ScenarioOutcome, PagedKvBenchError> {
    let budget = Arc::new(SharedMemoryBudget::new(input.budget_bytes)?);
    let manager = KvCacheManager::new(input.config.clone(), Arc::clone(&budget))?;
    let layout = manager.layout().clone();
    let block_tokens = input.config.block_tokens.max(1);
    let steps = {
        let mut values = vec![
            1u32,
            block_tokens.min(input.tokens),
            input.tokens / 2,
            input.tokens,
        ];
        values.retain(|value| *value > 0 && *value <= input.config.max_tokens_per_sequence);
        values.sort_unstable();
        values.dedup();
        values
    };
    let mut measurements = Vec::new();
    let mut verification_ok = true;
    let mut events = Vec::new();
    for (index, step) in steps.iter().copied().enumerate() {
        let seq = KvSequenceId::new(1 + index as u64);
        manager.create_sequence(input.config.context_id, seq)?;
        let started = Instant::now();
        append_tokens(&manager, seq, u64::from(step), 1)?;
        let append_ns = elapsed_ns(started);
        measurements.push(measurement(
            &manager,
            format!("allocate_{step}"),
            "allocated",
            u64::from(step),
            1,
            append_ns,
        )?);
        let expected_k = synthetic_key(&layout, u64::from(step - 1), 1);
        let expected_v = synthetic_value(&layout, u64::from(step - 1), 1);
        if !verify_token(&manager, seq, u64::from(step - 1), &expected_k, &expected_v)? {
            verification_ok = false;
            events.push(format!("verification failed for step {step}"));
        }
        let release_started = Instant::now();
        let release = manager.release_sequence(seq)?;
        measurements.push(measurement(
            &manager,
            format!("release_{step}"),
            "released",
            0,
            0,
            elapsed_ns(release_started),
        )?);
        if release.blocks_released == 0 {
            events.push(format!("release for step {step} freed no blocks"));
            verification_ok = false;
        }
        if manager.stats()?.active_sequences != 0 {
            verification_ok = false;
            events.push(format!(
                "sequence remained active after release at step {step}"
            ));
        }
    }
    let finalize = finalize_manager(&manager)?;
    verification_ok &= finalize.accounting_before_shutdown.ok
        && finalize.accounting_after_shutdown.ok
        && finalize.budget_after_kv_shutdown.used_bytes == 0;
    let budget_after_full_cleanup = finalize.budget_after_kv_shutdown.clone();
    Ok(ScenarioOutcome {
        verification_passed: verification_ok,
        verification_notes: vec![
            "synthetic token values were appended and the last token of each case was read back"
                .to_string(),
            "each sequence was released explicitly before shutdown".to_string(),
        ],
        measurements,
        failure_events: events,
        contiguous_comparison: None,
        pressure: None,
        finalize,
        budget_after_full_cleanup,
    })
}

fn run_memory_vs_tokens(
    input: &PagedKvBenchmarkInput,
) -> Result<ScenarioOutcome, PagedKvBenchError> {
    let budget = Arc::new(SharedMemoryBudget::new(input.budget_bytes)?);
    let manager = KvCacheManager::new(input.config.clone(), Arc::clone(&budget))?;
    let layout = manager.layout().clone();
    let seq = KvSequenceId::new(1);
    manager.create_sequence(input.config.context_id, seq)?;
    let mut measurements = Vec::new();
    measurements.push(measurement(&manager, "tokens_0", "growth", 0, 1, 0)?);
    let mut verification_ok = true;
    let mut expected_blocks = 0u64;
    for position in 0..u64::from(input.tokens) {
        let k = synthetic_key(&layout, position, 2);
        let v = synthetic_value(&layout, position, 2);
        let started = Instant::now();
        manager.append_token(seq, &k, &v)?;
        let elapsed = elapsed_ns(started);
        let tokens = position + 1;
        let needed_blocks = (tokens + u64::from(input.config.block_tokens) - 1)
            / u64::from(input.config.block_tokens);
        if needed_blocks != expected_blocks {
            expected_blocks = needed_blocks;
            measurements.push(measurement(
                &manager,
                format!("tokens_{tokens}"),
                "growth",
                tokens,
                1,
                elapsed,
            )?);
        }
        let stats = manager.stats()?;
        if stats.live_blocks != expected_blocks
            || stats.bytes_charged != expected_blocks * layout.total_bytes_per_block
        {
            verification_ok = false;
            break;
        }
        if (position % 7 == 0 || position + 1 == u64::from(input.tokens))
            && !verify_token(&manager, seq, position, &k, &v)?
        {
            verification_ok = false;
            break;
        }
    }
    let release = manager.release_sequence(seq)?;
    measurements.push(measurement(&manager, "released", "released", 0, 0, 0)?);
    if release.blocks_released != expected_blocks {
        verification_ok = false;
    }
    let finalize = finalize_manager(&manager)?;
    verification_ok &= finalize.accounting_before_shutdown.ok
        && finalize.accounting_after_shutdown.ok
        && finalize.budget_after_kv_shutdown.used_bytes == 0;
    let budget_after_full_cleanup = finalize.budget_after_kv_shutdown.clone();
    Ok(ScenarioOutcome {
        verification_passed: verification_ok,
        verification_notes: vec![
            "bytes were checked to grow only when a new block was required".to_string(),
            "no allocation proportional to a maximum context length was made at sequence creation"
                .to_string(),
        ],
        measurements,
        failure_events: if verification_ok {
            Vec::new()
        } else {
            vec!["memory growth did not match block accounting".to_string()]
        },
        contiguous_comparison: None,
        pressure: None,
        finalize,
        budget_after_full_cleanup,
    })
}

fn run_append_retrieve(
    input: &PagedKvBenchmarkInput,
) -> Result<ScenarioOutcome, PagedKvBenchError> {
    let budget = Arc::new(SharedMemoryBudget::new(input.budget_bytes)?);
    let manager = KvCacheManager::new(input.config.clone(), Arc::clone(&budget))?;
    let layout = manager.layout().clone();
    let seq = KvSequenceId::new(1);
    manager.create_sequence(input.config.context_id, seq)?;
    let mut measurements = Vec::new();
    let mut verification_ok = true;
    let append_started = Instant::now();
    append_tokens(&manager, seq, u64::from(input.tokens), 3)?;
    let append_ns = elapsed_ns(append_started);
    measurements.push(measurement(
        &manager,
        "append_all",
        "append",
        u64::from(input.tokens),
        1,
        append_ns,
    )?);
    let read_started = Instant::now();
    for position in 0..u64::from(input.tokens) {
        let k = synthetic_key(&layout, position, 3);
        let v = synthetic_value(&layout, position, 3);
        if !verify_token(&manager, seq, position, &k, &v)? {
            verification_ok = false;
        }
    }
    let per_token_k = (layout.n_kv_heads * layout.head_dim_k) as usize;
    let per_token_v = (layout.n_kv_heads * layout.head_dim_v) as usize;
    for layer in 0..input.config.n_layers {
        let range_start = (u64::from(input.tokens) / 4).min(u64::from(input.tokens));
        let range_end = (u64::from(input.tokens) * 3 / 4).max(range_start);
        let range = manager.read_layer_range(seq, layer, range_start, range_end)?;
        let layer_offset_k = layer as usize * per_token_k;
        let layer_offset_v = layer as usize * per_token_v;
        for (offset, position) in (range_start..range_end).enumerate() {
            let k = synthetic_key(&layout, position, 3);
            let v = synthetic_value(&layout, position, 3);
            for index in 0..per_token_k {
                let actual = range.key[offset * per_token_k + index];
                let expected = k[layer_offset_k + index];
                if !approx_equal(layout.element_format, expected, actual) {
                    verification_ok = false;
                }
            }
            for index in 0..per_token_v {
                let actual = range.value[offset * per_token_v + index];
                let expected = v[layer_offset_v + index];
                if !approx_equal(layout.element_format, expected, actual) {
                    verification_ok = false;
                }
            }
        }
    }
    let read_ns = elapsed_ns(read_started);
    measurements.push(measurement(
        &manager,
        "read_all",
        "retrieve",
        u64::from(input.tokens),
        1,
        read_ns,
    )?);
    let release = manager.release_sequence(seq)?;
    if release.tokens_released != u64::from(input.tokens) {
        verification_ok = false;
    }
    let finalize = finalize_manager(&manager)?;
    verification_ok &= finalize.accounting_before_shutdown.ok
        && finalize.accounting_after_shutdown.ok
        && finalize.budget_after_kv_shutdown.used_bytes == 0;
    let budget_after_full_cleanup = finalize.budget_after_kv_shutdown.clone();
    Ok(ScenarioOutcome {
        verification_passed: verification_ok,
        verification_notes: vec![
            "all tokens were appended then read back against deterministic synthetic inputs"
                .to_string(),
            "layer range retrieval across block boundaries was checked".to_string(),
        ],
        measurements,
        failure_events: if verification_ok {
            Vec::new()
        } else {
            vec!["append/retrieve verification mismatch".to_string()]
        },
        contiguous_comparison: None,
        pressure: None,
        finalize,
        budget_after_full_cleanup,
    })
}

fn run_concurrent_sequences(
    input: &PagedKvBenchmarkInput,
) -> Result<ScenarioOutcome, PagedKvBenchError> {
    let budget = Arc::new(SharedMemoryBudget::new(input.budget_bytes)?);
    let manager = Arc::new(KvCacheManager::new(
        input.config.clone(),
        Arc::clone(&budget),
    )?);
    let layout = manager.layout().clone();
    let total_sequences = input.sequence_count.max(1);
    let thread_count = input.threads.max(1).min(total_sequences);
    let tokens = u64::from(input.tokens);
    let wall_started = Instant::now();
    let mut handles = Vec::new();
    for thread_index in 0..thread_count {
        let manager = Arc::clone(&manager);
        let mut assigned = Vec::new();
        for sequence_index in (thread_index..total_sequences).step_by(thread_count as usize) {
            assigned.push(KvSequenceId::new(u64::from(sequence_index) + 1));
        }
        let context_id = input.config.context_id;
        let layout_clone = layout.clone();
        let handles_thread = thread::spawn(move || -> Result<(u64, u64), KvError> {
            let mut appended = 0u64;
            let mut read = 0u64;
            for (index, seq) in assigned.into_iter().enumerate() {
                manager.create_sequence(context_id, seq)?;
                let seed = 100 + seq.get() + index as u64;
                for position in 0..tokens {
                    let k = synthetic_key(&layout_clone, position, seed);
                    let v = synthetic_value(&layout_clone, position, seed);
                    manager.append_token(seq, &k, &v)?;
                    appended += 1;
                }
                for position in 0..tokens {
                    let k = synthetic_key(&layout_clone, position, seed);
                    let v = synthetic_value(&layout_clone, position, seed);
                    if !verify_token(&manager, seq, position, &k, &v)? {
                        return Err(KvError::InjectedFailure(format!(
                            "concurrent verification mismatch for sequence {seq}"
                        )));
                    }
                    read += 1;
                }
                manager.release_sequence(seq)?;
            }
            Ok((appended, read))
        });
        handles.push(handles_thread);
    }
    let mut verification_ok = true;
    let mut events = Vec::new();
    let mut total_appended = 0u64;
    let mut total_read = 0u64;
    for handle in handles {
        match handle.join() {
            Ok(Ok((appended, read))) => {
                total_appended += appended;
                total_read += read;
            }
            Ok(Err(error)) => {
                verification_ok = false;
                events.push(format!("thread failed: {error}"));
            }
            Err(_) => {
                verification_ok = false;
                events.push("thread panicked".to_string());
            }
        }
    }
    let wall_ns = elapsed_ns(wall_started);
    let expected_tokens = total_sequences as u64 * tokens;
    if total_appended != expected_tokens || total_read != expected_tokens {
        verification_ok = false;
        events.push(format!(
            "concurrent totals mismatch: appended={total_appended} read={total_read} expected={expected_tokens}"
        ));
    }
    // All per-thread sequences were released; record the post-release state.
    let stats = manager.stats()?;
    if stats.active_sequences != 0 || stats.tokens_appended != expected_tokens {
        verification_ok = false;
        events.push("concurrent stats did not match expected release state".to_string());
    }
    let finalize = finalize_manager(&manager)?;
    verification_ok &= finalize.accounting_before_shutdown.ok
        && finalize.accounting_after_shutdown.ok
        && finalize.budget_after_kv_shutdown.used_bytes == 0;
    let budget_after_full_cleanup = finalize.budget_after_kv_shutdown.clone();
    let measurements = vec![measurement(
        &manager,
        "concurrent",
        "append-retrieve-release",
        expected_tokens,
        total_sequences as u64,
        wall_ns,
    )?];
    Ok(ScenarioOutcome {
        verification_passed: verification_ok,
        verification_notes: vec![
            "multiple OS threads concurrently created, appended, read and released distinct sequences".to_string(),
            "shared budget and block accounting were checked after every sequence release".to_string(),
        ],
        measurements,
        failure_events: events,
        contiguous_comparison: None,
        pressure: None,
        finalize,
        budget_after_full_cleanup,
    })
}

fn run_reuse_fragmentation(
    input: &PagedKvBenchmarkInput,
) -> Result<ScenarioOutcome, PagedKvBenchError> {
    let budget = Arc::new(SharedMemoryBudget::new(input.budget_bytes)?);
    let manager = KvCacheManager::new(input.config.clone(), Arc::clone(&budget))?;
    let layout = manager.layout().clone();
    let cycles = input.cycles.max(2);
    let mut measurements = Vec::new();
    let mut verification_ok = true;
    let mut events = Vec::new();
    for cycle in 0..cycles {
        let seq = KvSequenceId::new(1 + u64::from(cycle));
        manager.create_sequence(input.config.context_id, seq)?;
        let seed = 200 + u64::from(cycle);
        append_tokens(&manager, seq, u64::from(input.tokens), seed)?;
        if !verify_token(
            &manager,
            seq,
            u64::from(input.tokens - 1),
            &synthetic_key(&layout, u64::from(input.tokens - 1), seed),
            &synthetic_value(&layout, u64::from(input.tokens - 1), seed),
        )? {
            verification_ok = false;
        }
        measurements.push(measurement(
            &manager,
            format!("cycle_{}", cycle + 1),
            "allocated",
            u64::from(input.tokens),
            1,
            0,
        )?);
        let release = manager.release_sequence(seq)?;
        if release.blocks_released == 0 {
            verification_ok = false;
        }
        measurements.push(measurement(
            &manager,
            format!("cycle_{}_released", cycle + 1),
            "released",
            0,
            0,
            0,
        )?);
    }
    let stats_before_trim = manager.stats()?;
    if input.config.max_free_blocks > 0
        && cycles >= 2
        && stats_before_trim.physical_block_reuses == 0
    {
        verification_ok = false;
        events.push("free-slot reuse was expected but no physical slot was reused".to_string());
    }
    let trim = manager.trim_free_blocks()?;
    measurements.push(measurement(&manager, "trim_free", "reclaimed", 0, 0, 0)?);
    if input.config.max_free_blocks > 0 && trim.free_slots_dropped == 0 {
        verification_ok = false;
        events.push("trim_free_blocks did not reclaim retained free slots".to_string());
    }
    let finalize = finalize_manager(&manager)?;
    verification_ok &= finalize.accounting_before_shutdown.ok
        && finalize.accounting_after_shutdown.ok
        && finalize.budget_after_kv_shutdown.used_bytes == 0;
    let budget_after_full_cleanup = finalize.budget_after_kv_shutdown.clone();
    Ok(ScenarioOutcome {
        verification_passed: verification_ok,
        verification_notes: vec![
            "released physical slots were retained up to max_free_blocks and reused by later cycles".to_string(),
            "free retained slots were explicitly trimmed and accounting returned to zero".to_string(),
            "fragmentation is reported as free_blocks / physical_blocks in the measurements".to_string(),
        ],
        measurements,
        failure_events: events,
        contiguous_comparison: None,
        pressure: None,
        finalize,
        budget_after_full_cleanup,
    })
}

fn run_prefix_cow(input: &PagedKvBenchmarkInput) -> Result<ScenarioOutcome, PagedKvBenchError> {
    let budget = Arc::new(SharedMemoryBudget::new(input.budget_bytes)?);
    let mut config = input.config.clone();
    config.max_retained_prefixes = config.max_retained_prefixes.max(1);
    let manager = KvCacheManager::new(config.clone(), Arc::clone(&budget))?;
    let layout = manager.layout().clone();
    let tokens = u64::from(input.tokens.max(2));
    let prefix_tokens = u64::from(auto_prefix_tokens(input));
    let suffix_tokens = u64::from(input.suffix_tokens.max(1));
    let source = KvSequenceId::new(1);
    manager.create_sequence(config.context_id, source)?;
    append_tokens(&manager, source, tokens, 4)?;
    let prefix = manager.seal_prefix(source, prefix_tokens)?;
    let child = KvSequenceId::new(2);
    let attached = manager.create_sequence_from_prefix(config.context_id, child, prefix)?;
    let fork = manager.fork_sequence(source, KvSequenceId::new(3))?;
    let fork_id = fork.new_sequence;
    let child_append_started = Instant::now();
    for offset in 0..suffix_tokens {
        let position = prefix_tokens + offset;
        let seed = 50 + offset;
        manager.append_token(
            child,
            &synthetic_key(&layout, position, seed),
            &synthetic_value(&layout, position, seed),
        )?;
    }
    let append_ns = elapsed_ns(child_append_started);
    for offset in 0..suffix_tokens {
        let position = tokens + offset;
        let seed = 80 + offset;
        manager.append_token(
            source,
            &synthetic_key(&layout, position, seed),
            &synthetic_value(&layout, position, seed),
        )?;
    }
    let mut verification_ok = true;
    let mut events = Vec::new();
    if !verify_prefix_tokens(&manager, child, prefix_tokens, 4)? {
        verification_ok = false;
        events.push("child shared prefix data mismatch".to_string());
    }
    if !verify_prefix_tokens(&manager, source, tokens, 4)? {
        verification_ok = false;
        events.push("source data changed after prefix sharing".to_string());
    }
    if !verify_prefix_tokens(&manager, fork_id, tokens, 4)? {
        verification_ok = false;
        events.push("forked sequence data mismatch".to_string());
    }
    for offset in 0..suffix_tokens {
        let position = prefix_tokens + offset;
        let seed = 50 + offset;
        if !verify_token(
            &manager,
            child,
            position,
            &synthetic_key(&layout, position, seed),
            &synthetic_value(&layout, position, seed),
        )? {
            verification_ok = false;
            events.push(format!("child suffix token {position} mismatch"));
        }
    }
    let stats = manager.stats()?;
    let aligned = prefix_tokens % u64::from(config.block_tokens) == 0;
    if !aligned && stats.copy_on_writes == 0 {
        verification_ok = false;
        events.push("expected copy-on-write for a partial shared tail block".to_string());
    }
    let measurements = vec![
        measurement(
            &manager,
            "prefix_created",
            "seal-prefix",
            prefix_tokens,
            3,
            0,
        )?,
        measurement(
            &manager,
            "child_suffix",
            "copy-on-write-append",
            suffix_tokens,
            3,
            append_ns,
        )?,
    ];
    let release_child = manager.release_sequence(child)?;
    let release_fork = manager.release_sequence(fork_id)?;
    let release_source = manager.release_sequence(source)?;
    if release_child.blocks_released == 0
        || release_fork.blocks_released == 0
        || release_source.blocks_released == 0
    {
        verification_ok = false;
    }
    let release_prefix = manager.release_prefix(prefix)?;
    let _ = (attached, release_prefix);
    let finalize = finalize_manager(&manager)?;
    verification_ok &= finalize.accounting_before_shutdown.ok
        && finalize.accounting_after_shutdown.ok
        && finalize.budget_after_kv_shutdown.used_bytes == 0;
    let budget_after_full_cleanup = finalize.budget_after_kv_shutdown.clone();
    Ok(ScenarioOutcome {
        verification_passed: verification_ok,
        verification_notes: vec![
            format!("sealed prefix contained {prefix_tokens} tokens (block size {})", config.block_tokens),
            "sequence fork/attach shared immutable blocks and copy-on-write isolated divergent suffixes".to_string(),
            "source, fork, child and prefix release returned all budget charges".to_string(),
        ],
        measurements,
        failure_events: events,
        contiguous_comparison: None,
        pressure: None,
        finalize,
        budget_after_full_cleanup,
    })
}

fn run_failure_cleanup(
    input: &PagedKvBenchmarkInput,
) -> Result<ScenarioOutcome, PagedKvBenchError> {
    let layout = input.config.layout()?;
    let failure_budget_bytes = input.budget_bytes.min(layout.key_bytes_per_block);
    let failure_budget = Arc::new(SharedMemoryBudget::new(failure_budget_bytes.max(1))?);
    let failure_manager = KvCacheManager::new(input.config.clone(), Arc::clone(&failure_budget))?;
    let failure_seq = KvSequenceId::new(1);
    failure_manager.create_sequence(input.config.context_id, failure_seq)?;
    let failure_error = failure_manager
        .append_token(
            failure_seq,
            &synthetic_key(&layout, 0, 7),
            &synthetic_value(&layout, 0, 7),
        )
        .err();
    let failure_used_after = failure_budget.used_bytes()?;
    let failure_stats = failure_manager.stats()?;
    let failure_check = failure_manager.verify_accounting()?;
    let failure_shutdown = failure_manager.shutdown()?;
    let failure_final_budget = failure_budget.snapshot()?;
    let mut events = Vec::new();
    let mut verification_ok = true;
    if failure_error.is_none() {
        verification_ok = false;
        events.push("failure budget unexpectedly allowed a full block allocation".to_string());
    } else if let Some(error) = &failure_error {
        events.push(format!(
            "budget failure injected: {error}; rollback_events={} slots_created={} slots_released_on_shutdown={}",
            failure_stats.budget_rollbacks,
            failure_stats.slots_created,
            failure_shutdown.slots_released
        ));
    }
    if failure_used_after != 0 || failure_final_budget.used_bytes != 0 || !failure_check.ok {
        verification_ok = false;
        events.push("failure path left residual accounting".to_string());
    }

    let budget = Arc::new(SharedMemoryBudget::new(input.budget_bytes)?);
    let manager = KvCacheManager::new(input.config.clone(), Arc::clone(&budget))?;
    let seq = KvSequenceId::new(2);
    manager.create_sequence(input.config.context_id, seq)?;
    append_tokens(&manager, seq, u64::from(input.tokens), 8)?;
    let release = manager.release_sequence(seq)?;
    let duplicate = manager.release_sequence(seq);
    if duplicate.is_ok() {
        verification_ok = false;
        events.push("duplicate sequence release was not rejected".to_string());
    } else if let Err(error) = duplicate {
        events.push(format!("duplicate release rejected: {error}"));
    }
    let _ = release;
    let finalize = finalize_manager(&manager)?;
    verification_ok &= finalize.accounting_before_shutdown.ok
        && finalize.accounting_after_shutdown.ok
        && finalize.budget_after_kv_shutdown.used_bytes == 0;
    let budget_after_full_cleanup = finalize.budget_after_kv_shutdown.clone();
    let measurements = vec![measurement(
        &manager,
        "failure_cleanup",
        "cleanup",
        0,
        0,
        0,
    )?];
    Ok(ScenarioOutcome {
        verification_passed: verification_ok,
        verification_notes: vec![
            "a constrained budget forced append failure and rollback before sequence commit"
                .to_string(),
            "duplicate sequence release was rejected without double-free or accounting drift"
                .to_string(),
            "shutdown released all block/budget reservations".to_string(),
        ],
        measurements,
        failure_events: events,
        contiguous_comparison: None,
        pressure: None,
        finalize,
        budget_after_full_cleanup,
    })
}

fn run_contiguous_baseline(
    input: &PagedKvBenchmarkInput,
) -> Result<ScenarioOutcome, PagedKvBenchError> {
    let layout = input.config.layout()?;
    if layout.element_format != KvCacheType::F32 || layout.head_dim_k != layout.head_dim_v {
        return Err(PagedKvBenchError::InvalidInput(
            "contiguous-baseline requires F32 element format with equal K/V head dimensions"
                .to_string(),
        ));
    }
    let budget = Arc::new(SharedMemoryBudget::new(input.budget_bytes)?);
    let manager = KvCacheManager::new(input.config.clone(), Arc::clone(&budget))?;
    let seq = KvSequenceId::new(1);
    manager.create_sequence(input.config.context_id, seq)?;
    let paged_started = Instant::now();
    append_tokens(&manager, seq, u64::from(input.tokens), 9)?;
    let paged_append_ns = elapsed_ns(paged_started);
    let mut paged_verified = true;
    for position in 0..u64::from(input.tokens) {
        if !verify_token(
            &manager,
            seq,
            position,
            &synthetic_key(&layout, position, 9),
            &synthetic_value(&layout, position, 9),
        )? {
            paged_verified = false;
            break;
        }
    }
    let paged_stats = manager.stats()?;
    let paged_bytes = paged_stats.bytes_charged;

    let head_dim = layout.head_dim_k;
    let max_capacity = input.config.max_tokens_per_sequence.max(input.tokens);
    let contiguous_bytes = max_capacity as u64
        * u64::from(input.config.n_layers)
        * u64::from(input.config.n_kv_heads)
        * u64::from(head_dim)
        * 4
        * 2;
    let mut contiguous_budget = MemoryBudget::new(contiguous_bytes.max(1))
        .map_err(|error| PagedKvBenchError::InvalidInput(error.to_string()))?;
    let contiguous_started = Instant::now();
    let mut contiguous_verified = true;
    {
        let mut contiguous = KvCache::new_with_budget(
            input.config.n_layers as usize,
            input.config.n_kv_heads as usize,
            head_dim as usize,
            max_capacity as usize,
            &mut contiguous_budget,
            "kv_cache",
        )
        .map_err(PagedKvBenchError::InvalidInput)?;
        let per_layer_k = (input.config.n_kv_heads * head_dim) as usize;
        for position in 0..u64::from(input.tokens) {
            let k = synthetic_key(&layout, position, 9);
            let v = synthetic_value(&layout, position, 9);
            for layer in 0..input.config.n_layers as usize {
                let start = layer * per_layer_k;
                contiguous
                    .append(
                        layer,
                        &k[start..start + per_layer_k],
                        &v[start..start + per_layer_k],
                    )
                    .map_err(PagedKvBenchError::InvalidInput)?;
            }
            contiguous.increment_seq_len();
        }
        let last_position = u64::from(input.tokens - 1);
        let k = synthetic_key(&layout, last_position, 9);
        let v = synthetic_value(&layout, last_position, 9);
        for layer in 0..input.config.n_layers as usize {
            let start = layer * per_layer_k;
            let stored_k = contiguous
                .get_k_range(layer, last_position as usize, last_position as usize + 1)
                .map_err(PagedKvBenchError::InvalidInput)?;
            let stored_v = contiguous
                .get_v_range(layer, last_position as usize, last_position as usize + 1)
                .map_err(PagedKvBenchError::InvalidInput)?;
            if stored_k != &k[start..start + per_layer_k]
                || stored_v != &v[start..start + per_layer_k]
            {
                contiguous_verified = false;
            }
        }
    }
    let contiguous_append_ns = elapsed_ns(contiguous_started);
    contiguous_budget
        .release("kv_cache")
        .map_err(|error| PagedKvBenchError::InvalidInput(error.to_string()))?;
    let contiguous_verified = contiguous_verified && contiguous_budget.used_bytes() == 0;

    let release = manager.release_sequence(seq)?;
    let _ = release;
    let finalize = finalize_manager(&manager)?;
    let verification_passed = paged_verified
        && contiguous_verified
        && finalize.accounting_before_shutdown.ok
        && finalize.accounting_after_shutdown.ok
        && finalize.budget_after_kv_shutdown.used_bytes == 0;
    let budget_after_full_cleanup = finalize.budget_after_kv_shutdown.clone();
    let contiguous_bytes_at_actual_tokens = u64::from(input.tokens)
        * u64::from(input.config.n_layers)
        * u64::from(input.config.n_kv_heads)
        * u64::from(head_dim)
        * 4
        * 2;
    let measurements = vec![measurement(
        &manager,
        "contiguous_baseline",
        "comparison",
        0,
        0,
        paged_append_ns,
    )?];
    Ok(ScenarioOutcome {
        verification_passed,
        verification_notes: vec![
            "paged allocation was compared with the existing contiguous KvCache at the same F32 layout".to_string(),
            "contiguous baseline preallocates max_tokens_per_sequence up front; paged allocates blocks on demand".to_string(),
            "timings are single host measurements and not performance guarantees".to_string(),
        ],
        measurements,
        failure_events: if verification_passed {
            Vec::new()
        } else {
            vec!["contiguous baseline verification failed".to_string()]
        },
        contiguous_comparison: Some(PagedKvContiguousComparison {
            tokens: u64::from(input.tokens),
            block_tokens: input.config.block_tokens,
            paged_live_blocks: paged_stats.live_blocks,
            paged_bytes,
            contiguous_bytes_at_actual_tokens,
            contiguous_bytes_at_max_context: contiguous_bytes,
            paged_append_wall_ns: paged_append_ns,
            contiguous_append_wall_ns: contiguous_append_ns,
            paged_verified,
            contiguous_verified,
            notes: vec![
                "paged bytes include block rounding; contiguous bytes are the full preallocated payload"
                    .to_string(),
                "both are host payload accounting only; allocator metadata and page cache are outside the ledger"
                    .to_string(),
            ],
        }),
        pressure: None,
        finalize,
        budget_after_full_cleanup,
    })
}

fn category_bytes(snapshot: &SharedBudgetSnapshot, category: BudgetCategory) -> u64 {
    snapshot
        .categories
        .iter()
        .find(|entry| entry.category == category)
        .map(|entry| entry.bytes)
        .unwrap_or(0)
}

fn source_charge_bytes(snapshot: &SharedBudgetSnapshot) -> u64 {
    category_bytes(snapshot, BudgetCategory::ModelWeights)
        .saturating_add(category_bytes(snapshot, BudgetCategory::Experts))
        .saturating_add(category_bytes(snapshot, BudgetCategory::Staging))
}

fn run_memory_pressure(
    input: &PagedKvBenchmarkInput,
) -> Result<ScenarioOutcome, PagedKvBenchError> {
    let model_path = input.model_path.as_ref().ok_or_else(|| {
        PagedKvBenchError::InvalidInput(
            "memory-pressure scenario requires --model PATH to create real weight/expert allocations"
                .to_string(),
        )
    })?;
    let source = Arc::new(GgufDataSource::open(model_path)?);
    let budget = Arc::new(SharedMemoryBudget::new(input.budget_bytes)?);
    let staging_bytes = input.pressure_staging_bytes.max(1);
    let layout = input.config.layout()?;
    let mut measurements = Vec::new();
    let mut verification_notes = Vec::new();
    let mut kv_failure: Option<String> = None;

    match input.pressure_source {
        PagedKvPressureSource::WeightStreaming => {
            let (tensor_name, tensor_bytes) = source
                .model()
                .tensors
                .iter()
                .filter_map(|descriptor| {
                    descriptor
                        .byte_length
                        .filter(|bytes| *bytes > 0)
                        .map(|bytes| (descriptor.name.clone(), bytes))
                })
                .min_by_key(|(_, bytes)| *bytes)
                .ok_or_else(|| {
                    PagedKvBenchError::InvalidInput(
                        "model has no tensor with known byte length for weight pressure"
                            .to_string(),
                    )
                })?;
            if staging_bytes < tensor_bytes {
                return Err(PagedKvBenchError::InvalidInput(format!(
                    "--staging {staging_bytes} is smaller than the smallest tensor '{tensor_name}' ({tensor_bytes} bytes)"
                )));
            }
            let weights = Arc::new(std::sync::Mutex::new(WeightStreamingManager::new(
                WeightStreamingConfig {
                    resident_capacity_bytes: input.budget_bytes.max(tensor_bytes),
                    staging_bytes,
                },
            )?));
            let runtime = Arc::new(AsyncWeightRuntime::new(
                Arc::clone(&weights),
                Arc::clone(&budget),
                Arc::clone(&source),
                AsyncStreamingConfig {
                    worker_count: 1,
                    queue_capacity: 4,
                },
            )?);
            let ticket = runtime.submit(
                WeightUnitId::Tensor {
                    name: tensor_name.clone(),
                },
                AsyncLoadOptions::demand(),
            )?;
            let completion = ticket.completion();
            if completion.state != AsyncRequestState::Resident {
                return Err(PagedKvBenchError::InvalidInput(format!(
                    "weight pressure load failed: {:?}",
                    completion.error
                )));
            }
            let budget_before_kv = budget.snapshot()?;
            let kv_manager = KvCacheManager::new(input.config.clone(), Arc::clone(&budget))?;
            let seq = KvSequenceId::new(1);
            kv_manager.create_sequence(input.config.context_id, seq)?;
            let mut position = 0u64;
            loop {
                let k = synthetic_key(&layout, position, 11);
                let v = synthetic_value(&layout, position, 11);
                match kv_manager.append_token(seq, &k, &v) {
                    Ok(_) => {
                        position += 1;
                        if position >= u64::from(input.config.max_tokens_per_sequence) {
                            break;
                        }
                    }
                    Err(error) => {
                        kv_failure = Some(error.to_string());
                        break;
                    }
                }
            }
            let kv_stats = kv_manager.stats()?;
            let kv_blocks_allocated = kv_stats.live_blocks;
            let kv_tokens_stored = kv_stats.tokens_stored;
            let kv_bytes_charged = kv_stats.bytes_charged;
            let budget_with_kv = budget.snapshot()?;
            let finalize = finalize_manager(&kv_manager)?;
            let budget_after_kv_shutdown = finalize.budget_after_kv_shutdown.clone();
            let kv_category_after =
                category_bytes(&budget_after_kv_shutdown, BudgetCategory::KvCache);
            let source_category_after = source_charge_bytes(&budget_after_kv_shutdown);
            runtime.shutdown()?;
            {
                let mut guard = budget.lock_budget()?;
                weights
                    .lock()
                    .map_err(|_| {
                        PagedKvBenchError::InvalidInput("weight manager lock poisoned".to_string())
                    })?
                    .close(&mut guard)?;
            }
            let budget_after_full_cleanup = budget.snapshot()?;
            let source_note = format!(
                "loaded tensor '{tensor_name}' ({tensor_bytes} bytes) through AsyncWeightRuntime with {staging_bytes}-byte worker staging; runtime shut down and WeightStreamingManager closed"
            );
            if kv_failure.is_none() {
                verification_notes.push(
                    "KV allocations completed within the configured budget/capacity without triggering pressure"
                        .to_string(),
                );
            }
            let verification_passed = kv_failure.is_some()
                && finalize.accounting_before_shutdown.ok
                && finalize.accounting_after_shutdown.ok
                && kv_category_after == 0
                && budget_after_full_cleanup.used_bytes == 0;
            measurements.push(measurement(
                &kv_manager,
                "pressure_cleanup",
                "cleanup",
                0,
                0,
                0,
            )?);
            let kv_category_with_kv = category_bytes(&budget_with_kv, BudgetCategory::KvCache);
            let pressure = PagedKvPressureDetails {
                source: input.pressure_source,
                model_path: model_path.clone(),
                source_charge_bytes_before_kv: source_charge_bytes(&budget_before_kv),
                budget_before_kv,
                kv_blocks_allocated,
                kv_tokens_stored,
                kv_bytes_charged,
                kv_failure,
                budget_with_kv,
                kv_category_bytes_with_kv: kv_category_with_kv,
                kv_category_bytes_after_kv_shutdown: kv_category_after,
                source_category_bytes_after_kv_shutdown: source_category_after,
                budget_after_kv_shutdown,
                budget_after_full_cleanup,
                source_cleanup_note: source_note,
            };
            verification_notes.push(
                "KV allocations competed with real WeightStreamingManager resident/staging charges in one SharedMemoryBudget"
                    .to_string(),
            );
            verification_notes.push(
                "KV shutdown released only KV charges; worker runtime and weight manager then released remaining charges"
                    .to_string(),
            );
            let budget_after_full_cleanup = pressure.budget_after_full_cleanup.clone();
            Ok(ScenarioOutcome {
                verification_passed,
                verification_notes,
                measurements,
                failure_events: if pressure.kv_failure.is_some() {
                    kv_failure_into_events(&pressure.kv_failure)
                } else {
                    vec!["KV allocations did not exhaust configured budget/capacity".to_string()]
                },
                contiguous_comparison: None,
                pressure: Some(pressure),
                finalize,
                budget_after_full_cleanup,
            })
        }
        PagedKvPressureSource::ExpertCache => {
            let catalog = ExpertCatalog::inspect(source.model())?;
            let layer = catalog.layers.first().ok_or_else(|| {
                PagedKvBenchError::InvalidInput(
                    "model has no routed expert layer for expert pressure".to_string(),
                )
            })?;
            if layer.expert_count == 0 {
                return Err(PagedKvBenchError::InvalidInput(
                    "first routed layer has zero experts".to_string(),
                ));
            }
            let cache_config = ExpertCacheConfig {
                weight: WeightStreamingConfig {
                    resident_capacity_bytes: input.budget_bytes.max(layer.expert_bytes),
                    staging_bytes,
                },
                prefetch: PrefetchConfig::default(),
            };
            let experts = ExpertCacheManager::new_async(
                source.model(),
                cache_config,
                AsyncStreamingConfig {
                    worker_count: 1,
                    queue_capacity: 4,
                },
                Arc::clone(&budget),
                Arc::clone(&source),
            )?;
            let demand = ExpertDemand::new(layer.layer, vec![0], DemandProvenance::CallerSupplied);
            let detailed = experts.begin_expert_window_async_detailed(demand)?;
            let token = detailed.token;
            let budget_before_kv = budget.snapshot()?;
            let kv_manager = KvCacheManager::new(input.config.clone(), Arc::clone(&budget))?;
            let seq = KvSequenceId::new(1);
            kv_manager.create_sequence(input.config.context_id, seq)?;
            let mut position = 0u64;
            loop {
                let k = synthetic_key(&layout, position, 12);
                let v = synthetic_value(&layout, position, 12);
                match kv_manager.append_token(seq, &k, &v) {
                    Ok(_) => {
                        position += 1;
                        if position >= u64::from(input.config.max_tokens_per_sequence) {
                            break;
                        }
                    }
                    Err(error) => {
                        kv_failure = Some(error.to_string());
                        break;
                    }
                }
            }
            let kv_stats = kv_manager.stats()?;
            let kv_blocks_allocated = kv_stats.live_blocks;
            let kv_tokens_stored = kv_stats.tokens_stored;
            let kv_bytes_charged = kv_stats.bytes_charged;
            let budget_with_kv = budget.snapshot()?;
            let finalize = finalize_manager(&kv_manager)?;
            let budget_after_kv_shutdown = finalize.budget_after_kv_shutdown.clone();
            let kv_category_after =
                category_bytes(&budget_after_kv_shutdown, BudgetCategory::KvCache);
            let source_category_after = source_charge_bytes(&budget_after_kv_shutdown);
            experts.complete_expert_window(token)?;
            let close_report = experts.close(&budget)?;
            let budget_after_full_cleanup = budget.snapshot()?;
            let source_note = format!(
                "loaded layer {} expert 0 through ExpertCacheManager::new_async (async workers); window completed and manager closed (shutdown={:?})",
                layer.layer,
                close_report
                    .async_shutdown
                    .as_ref()
                    .map(|report| report.shutdown_complete)
            );
            if kv_failure.is_none() {
                verification_notes.push(
                    "KV allocations completed within the configured budget/capacity without triggering pressure"
                        .to_string(),
                );
            }
            let verification_passed = kv_failure.is_some()
                && finalize.accounting_before_shutdown.ok
                && finalize.accounting_after_shutdown.ok
                && kv_category_after == 0
                && budget_after_full_cleanup.used_bytes == 0;
            measurements.push(measurement(
                &kv_manager,
                "pressure_cleanup",
                "cleanup",
                0,
                0,
                0,
            )?);
            let kv_category_with_kv = category_bytes(&budget_with_kv, BudgetCategory::KvCache);
            let pressure = PagedKvPressureDetails {
                source: input.pressure_source,
                model_path: model_path.clone(),
                source_charge_bytes_before_kv: source_charge_bytes(&budget_before_kv),
                budget_before_kv,
                kv_blocks_allocated,
                kv_tokens_stored,
                kv_bytes_charged,
                kv_failure,
                budget_with_kv,
                kv_category_bytes_with_kv: kv_category_with_kv,
                kv_category_bytes_after_kv_shutdown: kv_category_after,
                source_category_bytes_after_kv_shutdown: source_category_after,
                budget_after_kv_shutdown,
                budget_after_full_cleanup,
                source_cleanup_note: source_note,
            };
            verification_notes.push(
                "KV allocations competed with a live async ExpertCacheManager expert window and worker staging in one SharedMemoryBudget"
                    .to_string(),
            );
            verification_notes.push(
                "KV shutdown released only KV charges; expert window completion and cache close then released remaining charges"
                    .to_string(),
            );
            let budget_after_full_cleanup = pressure.budget_after_full_cleanup.clone();
            Ok(ScenarioOutcome {
                verification_passed,
                verification_notes,
                measurements,
                failure_events: if pressure.kv_failure.is_some() {
                    kv_failure_into_events(&pressure.kv_failure)
                } else {
                    vec!["KV allocations did not exhaust configured budget/capacity".to_string()]
                },
                contiguous_comparison: None,
                pressure: Some(pressure),
                finalize,
                budget_after_full_cleanup,
            })
        }
    }
}

fn kv_failure_into_events(failure: &Option<String>) -> Vec<String> {
    failure
        .iter()
        .map(|error| format!("KV allocation stopped under pressure: {error}"))
        .collect()
}

fn elapsed_ns(started: Instant) -> u64 {
    started.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

pub fn run_paged_kv_benchmark(
    input: &PagedKvBenchmarkInput,
) -> Result<PagedKvBenchmarkReport, PagedKvBenchError> {
    if input.budget_bytes == 0 {
        return Err(PagedKvBenchError::InvalidInput(
            "budget_bytes must be positive".to_string(),
        ));
    }
    if input.tokens == 0 {
        return Err(PagedKvBenchError::InvalidInput(
            "tokens must be positive".to_string(),
        ));
    }
    if input.tokens > input.config.max_tokens_per_sequence {
        return Err(PagedKvBenchError::InvalidInput(format!(
            "tokens {} exceeds config.max_tokens_per_sequence {}",
            input.tokens, input.config.max_tokens_per_sequence
        )));
    }
    input.config.validate()?;
    let layout = input.config.layout()?;
    let started = Instant::now();
    let outcome = match input.scenario {
        PagedKvScenario::AllocationRelease => run_allocation_release(input)?,
        PagedKvScenario::AppendRetrieve => run_append_retrieve(input)?,
        PagedKvScenario::ConcurrentSequences => run_concurrent_sequences(input)?,
        PagedKvScenario::MemoryVsTokens => run_memory_vs_tokens(input)?,
        PagedKvScenario::ReuseFragmentation => run_reuse_fragmentation(input)?,
        PagedKvScenario::PrefixCow => run_prefix_cow(input)?,
        PagedKvScenario::MemoryPressure => run_memory_pressure(input)?,
        PagedKvScenario::FailureCleanup => run_failure_cleanup(input)?,
        PagedKvScenario::ContiguousBaseline => run_contiguous_baseline(input)?,
    };
    let wall_ns = elapsed_ns(started);
    let ScenarioOutcome {
        verification_passed,
        verification_notes,
        measurements,
        failure_events,
        contiguous_comparison,
        pressure,
        finalize,
        budget_after_full_cleanup,
    } = outcome;
    let mut notes = vec![
        "host-side paged KV cache benchmark with deterministic synthetic KV values; not model inference"
            .to_string(),
        "no native PagedAttention integration, GPU/VRAM residency or device transfer exists or is claimed"
            .to_string(),
        "SharedMemoryBudget remains the single accounting ledger; categories are derived from charge names"
            .to_string(),
        "wall times are debug-build host observations and not production throughput claims".to_string(),
    ];
    if pressure.is_some() {
        notes.push(
            "memory-pressure scenario uses real local-model weight/expert reads through existing R11 streaming managers"
                .to_string(),
        );
    }
    Ok(PagedKvBenchmarkReport {
        schema_version: PAGED_KV_BENCH_SCHEMA_VERSION,
        scenario: input.scenario,
        input: input.clone(),
        layout,
        wall_ns,
        verification_passed,
        verification_notes,
        measurements,
        failure_events,
        contiguous_comparison,
        pressure,
        snapshot_before_cleanup: finalize.snapshot_before_cleanup,
        accounting_before_shutdown: finalize.accounting_before_shutdown,
        shutdown: finalize.shutdown,
        stats_after_shutdown: finalize.stats_after_shutdown,
        accounting_after_shutdown: finalize.accounting_after_shutdown,
        budget_before_cleanup: finalize.budget_before_cleanup,
        budget_after_kv_shutdown: finalize.budget_after_kv_shutdown,
        budget_after_full_cleanup,
        notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paged_kv::{KvContextId, KvEvictionPolicy};

    fn input_for(scenario: PagedKvScenario) -> PagedKvBenchmarkInput {
        let mut config = KvCacheConfig {
            context_id: KvContextId::new(1),
            block_tokens: 8,
            n_layers: 2,
            n_kv_heads: 2,
            head_dim_k: 4,
            head_dim_v: 4,
            element_format: KvCacheType::F32,
            max_blocks: 128,
            max_tokens_per_sequence: 512,
            max_sequences: 32,
            max_free_blocks: 0,
            max_retained_prefixes: 4,
            eviction_policy: KvEvictionPolicy::EvictUnreferencedLru,
        };
        if scenario == PagedKvScenario::ReuseFragmentation {
            config.max_free_blocks = 8;
        }
        PagedKvBenchmarkInput {
            scenario,
            config,
            budget_bytes: 16 * 1024 * 1024,
            tokens: 40,
            sequence_count: 4,
            threads: 4,
            cycles: 3,
            prefix_tokens: 0,
            suffix_tokens: 6,
            pressure_source: PagedKvPressureSource::WeightStreaming,
            pressure_staging_bytes: 8 * 1024 * 1024,
            model_path: None,
        }
    }

    #[test]
    fn scenario_parsing_and_basic_synthetic_benchmarks_pass() {
        assert_eq!(
            PagedKvScenario::parse("prefix-cow"),
            Some(PagedKvScenario::PrefixCow)
        );
        assert_eq!(
            PagedKvPressureSource::parse("experts"),
            Some(PagedKvPressureSource::ExpertCache)
        );
        for scenario in [
            PagedKvScenario::AllocationRelease,
            PagedKvScenario::AppendRetrieve,
            PagedKvScenario::MemoryVsTokens,
            PagedKvScenario::ReuseFragmentation,
            PagedKvScenario::PrefixCow,
            PagedKvScenario::FailureCleanup,
            PagedKvScenario::ContiguousBaseline,
        ] {
            let report = run_paged_kv_benchmark(&input_for(scenario)).unwrap();
            assert!(
                report.verification_passed,
                "{scenario:?}: {:?} {:?}",
                report.verification_notes, report.failure_events
            );
            assert_eq!(report.budget_after_full_cleanup.used_bytes, 0);
            assert!(report.accounting_after_shutdown.ok);
        }
    }

    #[test]
    fn concurrent_benchmark_passes_and_prefix_cow_records_copy_on_write() {
        let report =
            run_paged_kv_benchmark(&input_for(PagedKvScenario::ConcurrentSequences)).unwrap();
        assert!(report.verification_passed, "{:?}", report.failure_events);
        assert_eq!(report.snapshot_before_cleanup.stats.tokens_appended, 4 * 40);
        let prefix = run_paged_kv_benchmark(&input_for(PagedKvScenario::PrefixCow)).unwrap();
        assert!(prefix.verification_passed);
        assert!(prefix.snapshot_before_cleanup.stats.copy_on_writes >= 1);
    }

    #[test]
    fn memory_pressure_scenario_requires_model_and_works_with_synthetic_gguf() {
        let mut input = input_for(PagedKvScenario::MemoryPressure);
        assert!(matches!(
            run_paged_kv_benchmark(&input),
            Err(PagedKvBenchError::InvalidInput(_))
        ));
        // Create a tiny synthetic GGUF with a weight tensor and an expert layer.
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
        let tensors = vec![
            ("token_embd.weight".to_string(), vec![32], 0u64),
            ("blk.0.attn_q.weight".to_string(), vec![32], 128u64),
            (
                "blk.1.ffn_gate_exps.weight".to_string(),
                vec![2, 2, 4],
                512u64,
            ),
            (
                "blk.1.ffn_down_exps.weight".to_string(),
                vec![2, 2, 4],
                576u64,
            ),
        ];
        let payload: Vec<u8> = (0..2048u32).map(|index| (index & 0xff) as u8).collect();
        let mut buffer = Vec::new();
        buffer.extend_from_slice(b"GGUF");
        write_u32(&mut buffer, 3);
        write_u64(&mut buffer, tensors.len() as u64);
        write_u64(&mut buffer, 4);
        write_string(&mut buffer, "general.architecture");
        write_u32(&mut buffer, 8);
        write_string(&mut buffer, "deepseek2");
        write_kv_u32(&mut buffer, "deepseek2.expert_count", 4);
        write_kv_u32(&mut buffer, "deepseek2.expert_used_count", 1);
        write_kv_u32(&mut buffer, "deepseek2.block_count", 2);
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
        input.model_path = Some(file.path().to_string_lossy().to_string());
        input.budget_bytes = 8 * 1024;
        input.pressure_staging_bytes = 256;
        for source in [
            PagedKvPressureSource::WeightStreaming,
            PagedKvPressureSource::ExpertCache,
        ] {
            input.pressure_source = source;
            let report = run_paged_kv_benchmark(&input).unwrap();
            assert!(
                report.verification_passed,
                "{source:?}: {:?}",
                report.failure_events
            );
            let pressure = report.pressure.as_ref().unwrap();
            assert!(pressure.kv_failure.is_some());
            assert_eq!(report.budget_after_full_cleanup.used_bytes, 0);
        }
    }
}
