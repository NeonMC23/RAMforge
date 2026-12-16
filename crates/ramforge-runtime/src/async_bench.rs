//! Reproducible asynchronous streaming benchmarks and structured evidence.
//!
//! These workloads are trace-driven or scripted runtime scenarios, not model
//! inference. Storage timings are host file-interface observations; page cache
//! is not dropped.

use std::sync::Arc;
use std::time::Instant;

use ramforge_core::datasource::GgufDataSource;
use serde::{Deserialize, Serialize};

use crate::async_streaming::{
    AsyncLoadCompletion, AsyncLoadOptions, AsyncRequestState, AsyncShutdownReport,
    AsyncStreamingConfig, AsyncStreamingStats, AsyncWeightRuntime, LoadPriority,
};
use crate::expert_cache::{
    generate_deterministic_trace_for_layers, process_io_delta, ExpertCacheCloseReport,
    ExpertCacheConfig, ExpertCacheError, ExpertCacheManager, ExpertCacheSnapshot, ExpertCacheStats,
    ExpertCatalog, ExpertWorkloadKind, PrefetchPolicy, TraceOrigin, TraceStorageIo,
};
use crate::shared_budget::{SharedBudgetError, SharedBudgetSnapshot, SharedMemoryBudget};
use crate::weight_streaming::{
    WeightStreamingConfig, WeightStreamingError, WeightStreamingManager, WeightStreamingSnapshot,
    WeightStreamingStats, WeightUnitId,
};

pub const ASYNC_BENCH_SCHEMA_VERSION: u32 = 1;
pub const MAX_REPORT_REQUESTS: usize = 2_048;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AsyncLoadMode {
    Sequential,
    Concurrent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AsyncExpertScenario {
    SequentialDemand,
    ConcurrentIndependent,
    DuplicateRequests,
    HighChurn,
    RepeatedReuse,
    DemandDuringPrefetch,
    QueueSaturation,
    Cancellation,
    Failure,
    ShutdownPending,
}

impl AsyncExpertScenario {
    pub fn label(self) -> &'static str {
        match self {
            Self::SequentialDemand => "sequential-demand",
            Self::ConcurrentIndependent => "concurrent-independent",
            Self::DuplicateRequests => "duplicate-requests",
            Self::HighChurn => "high-churn",
            Self::RepeatedReuse => "repeated-reuse",
            Self::DemandDuringPrefetch => "demand-during-prefetch",
            Self::QueueSaturation => "queue-saturation",
            Self::Cancellation => "cancellation",
            Self::Failure => "failure",
            Self::ShutdownPending => "shutdown-pending",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().replace('_', "-").as_str() {
            "sequential-demand" | "sequential" => Some(Self::SequentialDemand),
            "concurrent-independent" | "concurrent" => Some(Self::ConcurrentIndependent),
            "duplicate-requests" | "duplicate" => Some(Self::DuplicateRequests),
            "high-churn" | "churn" => Some(Self::HighChurn),
            "repeated-reuse" | "reuse" => Some(Self::RepeatedReuse),
            "demand-during-prefetch" | "prefetch-demand" => Some(Self::DemandDuringPrefetch),
            "queue-saturation" | "queue" => Some(Self::QueueSaturation),
            "cancellation" | "cancel" => Some(Self::Cancellation),
            "failure" => Some(Self::Failure),
            "shutdown-pending" | "shutdown" => Some(Self::ShutdownPending),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatencyDistribution {
    pub count: u64,
    pub total_ns: u64,
    pub min_ns: Option<u64>,
    pub median_ns: Option<u64>,
    pub p95_ns: Option<u64>,
    pub max_ns: Option<u64>,
    pub mean_ns: Option<u64>,
}

impl LatencyDistribution {
    pub fn from_samples(samples: &[u64]) -> Self {
        if samples.is_empty() {
            return Self {
                count: 0,
                total_ns: 0,
                min_ns: None,
                median_ns: None,
                p95_ns: None,
                max_ns: None,
                mean_ns: None,
            };
        }
        let mut sorted = samples.to_vec();
        sorted.sort_unstable();
        let count = sorted.len() as u64;
        let total_ns = sorted
            .iter()
            .fold(0u64, |total, sample| total.saturating_add(*sample));
        let min_ns = sorted.first().copied();
        let max_ns = sorted.last().copied();
        let median_ns = sorted.get(sorted.len() / 2).copied();
        let p95_index = ((sorted.len() * 95).div_ceil(100)).saturating_sub(1);
        let p95_ns = sorted.get(p95_index).copied();
        let mean_ns = Some(total_ns / count.max(1));
        Self {
            count,
            total_ns,
            min_ns,
            median_ns,
            p95_ns,
            max_ns,
            mean_ns,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncRequestSummary {
    pub request_id: u64,
    pub model: Option<String>,
    pub unit: WeightUnitId,
    pub priority: LoadPriority,
    pub state: AsyncRequestState,
    pub joined_existing: bool,
    pub queue_wait_ns: u64,
    pub load_ns: u64,
    pub total_ns: u64,
    pub hit: bool,
    pub bytes: u64,
    pub error: Option<String>,
}

impl AsyncRequestSummary {
    fn from_completion(completion: &AsyncLoadCompletion) -> Self {
        Self {
            request_id: completion.request_id,
            model: None,
            unit: completion.unit.clone(),
            priority: completion.priority,
            state: completion.state,
            joined_existing: completion.joined_existing,
            queue_wait_ns: completion.queue_wait_ns,
            load_ns: completion.load_ns,
            total_ns: completion.total_ns,
            hit: completion.hit,
            bytes: completion.bytes,
            error: completion.error.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncDedupSummary {
    pub submit_calls: u64,
    pub enqueued: u64,
    pub coalesced: u64,
    pub joined_tickets: u64,
    pub immediate_hits: u64,
    pub coalesced_bps: u32,
}

impl AsyncDedupSummary {
    fn from_stats(stats: &AsyncStreamingStats, completions: &[AsyncLoadCompletion]) -> Self {
        let joined_tickets = completions
            .iter()
            .filter(|completion| completion.joined_existing)
            .count() as u64;
        let coalesced_bps = if stats.submit_calls == 0 {
            0
        } else {
            (((u128::from(stats.coalesced) * 10_000) / u128::from(stats.submit_calls)) as u32)
                .min(10_000)
        };
        Self {
            submit_calls: stats.submit_calls,
            enqueued: stats.enqueued,
            coalesced: stats.coalesced,
            joined_tickets,
            immediate_hits: stats.immediate_hits,
            coalesced_bps,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncWeightBenchmarkReport {
    pub schema_version: u32,
    pub model_path: String,
    pub mode: AsyncLoadMode,
    pub weight_config: WeightStreamingConfig,
    pub async_config: AsyncStreamingConfig,
    pub budget_bytes: u64,
    pub requested_units: Vec<WeightUnitId>,
    pub requests: Vec<AsyncRequestSummary>,
    pub requests_truncated: bool,
    pub dedup: AsyncDedupSummary,
    pub latency_queue_wait: LatencyDistribution,
    pub latency_load: LatencyDistribution,
    pub latency_total: LatencyDistribution,
    pub async_stats: AsyncStreamingStats,
    pub async_shutdown: AsyncShutdownReport,
    pub weight_stats: WeightStreamingStats,
    pub weight_snapshot_before_close: WeightStreamingSnapshot,
    pub budget_before_close: SharedBudgetSnapshot,
    pub budget_after_close: SharedBudgetSnapshot,
    pub storage: TraceStorageIo,
    pub wall_ns: u64,
    pub notes: Vec<String>,
}

fn capture_storage_io(
    source: &GgufDataSource,
    process_before: Option<crate::memory_report::ProcessIo>,
    process_after: Option<crate::memory_report::ProcessIo>,
) -> TraceStorageIo {
    let io = source.io_profile();
    TraceStorageIo {
        storage_interface_bytes_read: io.bytes_read,
        logical_tensor_reads: io.logical_tensor_reads,
        logical_tensor_bytes: io.logical_tensor_bytes,
        read_operations: io.read_operations,
        coalesced_ranges: io.coalesced_ranges,
        coalesced_gap_bytes: io.coalesced_gap_bytes,
        read_buffer_reuses: io.read_buffer_reuses,
        read_elapsed_ns: io.elapsed.as_nanos().min(u64::MAX as u128) as u64,
        process_rchar_bytes: process_io_delta(process_before, process_after, |io| io.rchar_bytes),
        process_storage_read_bytes: process_io_delta(process_before, process_after, |io| {
            io.read_bytes
        }),
        process_read_syscalls: process_io_delta(process_before, process_after, |io| {
            io.read_syscalls
        }),
    }
}

fn elapsed_ns(started: Instant) -> u64 {
    started.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

fn lock_budget_error(error: SharedBudgetError) -> WeightStreamingError {
    WeightStreamingError::AsyncFailure(format!("shared budget lock: {error}"))
}

fn request_summaries(completions: &[AsyncLoadCompletion]) -> (Vec<AsyncRequestSummary>, bool) {
    let truncated = completions.len() > MAX_REPORT_REQUESTS;
    let take = completions.len().min(MAX_REPORT_REQUESTS);
    (
        completions[..take]
            .iter()
            .map(AsyncRequestSummary::from_completion)
            .collect(),
        truncated,
    )
}

fn latency_distributions(
    completions: &[AsyncLoadCompletion],
) -> (
    LatencyDistribution,
    LatencyDistribution,
    LatencyDistribution,
) {
    let queue: Vec<u64> = completions.iter().map(|c| c.queue_wait_ns).collect();
    let load: Vec<u64> = completions.iter().map(|c| c.load_ns).collect();
    let total: Vec<u64> = completions.iter().map(|c| c.total_ns).collect();
    (
        LatencyDistribution::from_samples(&queue),
        LatencyDistribution::from_samples(&load),
        LatencyDistribution::from_samples(&total),
    )
}

/// Asynchronous weight-unit benchmark supporting sequential or concurrent
/// submission. Duplicate units submitted concurrently coalesce in the runtime.
pub fn run_async_weight_benchmark(
    source: Arc<GgufDataSource>,
    weight_config: WeightStreamingConfig,
    async_config: AsyncStreamingConfig,
    budget_bytes: u64,
    units: &[WeightUnitId],
    mode: AsyncLoadMode,
) -> Result<AsyncWeightBenchmarkReport, WeightStreamingError> {
    let budget = Arc::new(SharedMemoryBudget::new(budget_bytes).map_err(lock_budget_error)?);
    let manager = Arc::new(std::sync::Mutex::new(WeightStreamingManager::new(
        weight_config,
    )?));
    let runtime = AsyncWeightRuntime::new(
        Arc::clone(&manager),
        Arc::clone(&budget),
        Arc::clone(&source),
        async_config,
    )?;
    source.set_profiling(true);
    source.reset_io_profile();
    let process_before = crate::memory_report::process_io();
    let started = Instant::now();
    let mut completions = Vec::with_capacity(units.len());
    match mode {
        AsyncLoadMode::Sequential => {
            for unit in units {
                let ticket = runtime.submit(unit.clone(), AsyncLoadOptions::demand())?;
                completions.push(ticket.completion());
            }
        }
        AsyncLoadMode::Concurrent => {
            let mut tickets = Vec::with_capacity(units.len());
            for unit in units {
                tickets.push(runtime.submit(unit.clone(), AsyncLoadOptions::demand())?);
            }
            for ticket in tickets {
                completions.push(ticket.completion());
            }
        }
    }
    let wall_ns = elapsed_ns(started);
    let storage = capture_storage_io(&source, process_before, crate::memory_report::process_io());
    let budget_before_close = budget.snapshot().map_err(lock_budget_error)?;
    let (weight_snapshot_before_close, weight_stats) = {
        let guard = manager
            .lock()
            .map_err(|_| WeightStreamingError::AsyncFailure("weight cache lock poisoned".into()))?;
        (guard.snapshot(), guard.stats())
    };
    let async_shutdown = runtime.shutdown()?;
    {
        let mut budget_guard = budget.lock_budget().map_err(lock_budget_error)?;
        manager
            .lock()
            .map_err(|_| WeightStreamingError::AsyncFailure("weight cache lock poisoned".into()))?
            .close(&mut budget_guard)?;
    }
    let async_stats = runtime.stats();
    let budget_after_close = budget.snapshot().map_err(lock_budget_error)?;
    let (requests, requests_truncated) = request_summaries(&completions);
    let (latency_queue_wait, latency_load, latency_total) = latency_distributions(&completions);
    let dedup = AsyncDedupSummary::from_stats(&async_stats, &completions);
    Ok(AsyncWeightBenchmarkReport {
        schema_version: ASYNC_BENCH_SCHEMA_VERSION,
        model_path: source.model().path.to_string_lossy().to_string(),
        mode,
        weight_config,
        async_config,
        budget_bytes,
        requested_units: units.to_vec(),
        requests,
        requests_truncated,
        dedup,
        latency_queue_wait,
        latency_load,
        latency_total,
        async_stats,
        async_shutdown,
        weight_stats,
        weight_snapshot_before_close,
        budget_before_close,
        budget_after_close,
        storage,
        wall_ns,
        notes: vec![
            "asynchronous storage-to-host loading benchmark; not inference".to_string(),
            "storage_interface_bytes_read counts bytes requested from GgufDataSource; OS page cache may serve them".to_string(),
            "process_storage_read_bytes is the optional /proc/self/io read_bytes delta and may be zero for cache-served reads".to_string(),
            "no device/VRAM transfer or ForgeCore execution overlap is claimed".to_string(),
        ],
    })
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncExpertBenchmarkInput {
    pub scenario: AsyncExpertScenario,
    pub tokens: u32,
    pub experts_per_window: Option<u32>,
    pub layers: Option<Vec<u32>>,
    pub workload_kind: Option<ExpertWorkloadKind>,
    pub seed: u64,
    pub duplicate_requests: u32,
    pub burst_requests: u32,
    pub cancel_after_windows: Option<u64>,
}

impl Default for AsyncExpertBenchmarkInput {
    fn default() -> Self {
        Self {
            scenario: AsyncExpertScenario::SequentialDemand,
            tokens: 8,
            experts_per_window: None,
            layers: None,
            workload_kind: None,
            seed: 1,
            duplicate_requests: 4,
            burst_requests: 16,
            cancel_after_windows: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncExpertBenchmarkReport {
    pub schema_version: u32,
    pub scenario: AsyncExpertScenario,
    pub trace_driven: bool,
    pub model_path: String,
    pub model_id: String,
    pub cache_config: ExpertCacheConfig,
    pub async_config: AsyncStreamingConfig,
    pub budget_bytes: u64,
    pub workload_name: Option<String>,
    pub trace_origin: Option<TraceOrigin>,
    pub windows_total: usize,
    pub windows_executed: usize,
    pub cancelled: bool,
    pub requests: Vec<AsyncRequestSummary>,
    pub requests_truncated: bool,
    pub windows: Vec<crate::expert_cache::ExpertWindowReport>,
    pub dedup: AsyncDedupSummary,
    pub latency_queue_wait: LatencyDistribution,
    pub latency_load: LatencyDistribution,
    pub latency_total: LatencyDistribution,
    pub expert_stats: ExpertCacheStats,
    pub async_stats: AsyncStreamingStats,
    pub cache_before_close: ExpertCacheSnapshot,
    pub close_report: ExpertCacheCloseReport,
    pub budget_before_close: SharedBudgetSnapshot,
    pub budget_after_close: SharedBudgetSnapshot,
    pub storage: TraceStorageIo,
    pub wall_ns: u64,
    pub notes: Vec<String>,
}

pub fn run_async_expert_benchmark(
    source: Arc<GgufDataSource>,
    cache_config: ExpertCacheConfig,
    async_config: AsyncStreamingConfig,
    budget_bytes: u64,
    input: &AsyncExpertBenchmarkInput,
) -> Result<AsyncExpertBenchmarkReport, ExpertCacheError> {
    let catalog = ExpertCatalog::inspect(source.model())?;
    let budget = Arc::new(SharedMemoryBudget::new(budget_bytes)?);
    let manager = ExpertCacheManager::new_async(
        source.model(),
        cache_config,
        async_config,
        Arc::clone(&budget),
        Arc::clone(&source),
    )?;
    source.set_profiling(true);
    source.reset_io_profile();
    let process_before = crate::memory_report::process_io();
    let started = Instant::now();
    let mut completions: Vec<AsyncLoadCompletion> = Vec::new();
    let mut window_reports = Vec::new();
    let mut windows_total = 0usize;
    let mut windows_executed = 0usize;
    let mut cancelled = false;
    let workload_name;
    let mut trace_origin = None;
    let mut trace_driven = false;
    let mut close_report_override: Option<ExpertCacheCloseReport> = None;
    let mut budget_before_close_override: Option<SharedBudgetSnapshot> = None;
    let mut cache_before_close_override: Option<ExpertCacheSnapshot> = None;

    let selected_layers = input.layers.as_deref();
    let default_kind = input.workload_kind.unwrap_or(ExpertWorkloadKind::HighChurn);
    let trace_for = |kind: ExpertWorkloadKind, tokens: u32| {
        generate_deterministic_trace_for_layers(
            &catalog,
            kind,
            tokens.max(1),
            input.experts_per_window,
            input.seed,
            selected_layers,
        )
    };

    match input.scenario {
        AsyncExpertScenario::SequentialDemand
        | AsyncExpertScenario::HighChurn
        | AsyncExpertScenario::RepeatedReuse => {
            let kind = match input.scenario {
                AsyncExpertScenario::HighChurn => ExpertWorkloadKind::HighChurn,
                AsyncExpertScenario::RepeatedReuse => ExpertWorkloadKind::RepeatedReuse,
                _ => default_kind,
            };
            let trace = trace_for(kind, input.tokens)?;
            trace_driven = true;
            workload_name = Some(trace.name.clone());
            trace_origin = Some(trace.origin);
            windows_total = trace.windows.len();
            for (index, window) in trace.windows.iter().enumerate() {
                if input
                    .cancel_after_windows
                    .is_some_and(|limit| windows_executed as u64 >= limit)
                {
                    cancelled = true;
                    break;
                }
                let detailed = manager.begin_expert_window_async_detailed(window.clone())?;
                completions.extend(detailed.completions.clone());
                window_reports.push(detailed.token.report.clone());
                manager.complete_expert_window(detailed.token)?;
                windows_executed += 1;
                if cache_config.prefetch.policy != PrefetchPolicy::DemandOnly
                    && index + 1 < trace.windows.len()
                {
                    let hints = if cache_config.prefetch.policy == PrefetchPolicy::Lookahead {
                        let end = trace
                            .windows
                            .len()
                            .min(index + 1 + cache_config.prefetch.lookahead_windows as usize);
                        trace.windows[index + 1..end].to_vec()
                    } else {
                        Vec::new()
                    };
                    let submission = manager.submit_prefetch_async(&hints)?;
                    let result = manager.finish_prefetch_async_detailed(submission)?;
                    completions.extend(result.completions);
                }
            }
        }
        AsyncExpertScenario::ConcurrentIndependent => {
            let trace = trace_for(default_kind, 1)?;
            trace_driven = true;
            workload_name = Some(trace.name.clone());
            trace_origin = Some(trace.origin);
            if let Some(window) = trace.windows.first() {
                windows_total = 1;
                let detailed = manager.begin_expert_window_async_detailed(window.clone())?;
                completions.extend(detailed.completions.clone());
                window_reports.push(detailed.token.report.clone());
                manager.complete_expert_window(detailed.token)?;
                windows_executed = 1;
            }
        }
        AsyncExpertScenario::DuplicateRequests => {
            let layer = catalog
                .layers
                .first()
                .ok_or_else(|| ExpertCacheError::NotMoeModel("catalog has no layers".into()))?;
            let expert = (input.seed % u64::from(layer.expert_count)) as u32;
            workload_name = Some(format!("duplicate:layer={}:expert={expert}", layer.layer));
            let count = input.duplicate_requests.max(2);
            let mut tickets = Vec::with_capacity(count as usize);
            for _ in 0..count {
                tickets.push(manager.submit_expert_async(
                    layer.layer,
                    expert,
                    LoadPriority::Demand,
                )?);
            }
            for ticket in tickets {
                completions.push(ticket.completion());
            }
        }
        AsyncExpertScenario::DemandDuringPrefetch => {
            if cache_config.prefetch.policy == PrefetchPolicy::DemandOnly {
                return Err(ExpertCacheError::InvalidConfig(
                    "demand-during-prefetch requires a prefetch policy other than demand-only"
                        .to_string(),
                ));
            }
            let trace = trace_for(ExpertWorkloadKind::HighChurn, input.tokens)?;
            trace_driven = true;
            workload_name = Some(trace.name.clone());
            trace_origin = Some(trace.origin);
            windows_total = trace.windows.len();
            for (index, window) in trace.windows.iter().enumerate() {
                let submission = if index + 1 < trace.windows.len() {
                    let hints = if cache_config.prefetch.policy == PrefetchPolicy::Lookahead {
                        let end = trace
                            .windows
                            .len()
                            .min(index + 1 + cache_config.prefetch.lookahead_windows as usize);
                        trace.windows[index + 1..end].to_vec()
                    } else {
                        Vec::new()
                    };
                    Some(manager.submit_prefetch_async(&hints)?)
                } else {
                    None
                };
                let detailed = manager.begin_expert_window_async_detailed(window.clone())?;
                completions.extend(detailed.completions.clone());
                window_reports.push(detailed.token.report.clone());
                manager.complete_expert_window(detailed.token)?;
                windows_executed += 1;
                if let Some(submission) = submission {
                    let result = manager.finish_prefetch_async_detailed(submission)?;
                    completions.extend(result.completions);
                }
            }
        }
        AsyncExpertScenario::QueueSaturation | AsyncExpertScenario::Cancellation => {
            let layer = catalog
                .layers
                .first()
                .ok_or_else(|| ExpertCacheError::NotMoeModel("catalog has no layers".into()))?;
            let burst = input.burst_requests.max(
                async_config
                    .worker_count
                    .saturating_add(async_config.queue_capacity)
                    .saturating_add(4),
            );
            workload_name = Some(format!("{}:layer={burst}", input.scenario.label()));
            let mut tickets = Vec::new();
            for index in 0..burst {
                let expert = index % layer.expert_count;
                match manager.submit_expert_async(layer.layer, expert, LoadPriority::Prefetch) {
                    Ok(ticket) => tickets.push(ticket),
                    Err(ExpertCacheError::Weight(WeightStreamingError::Backpressure(_))) => {}
                    Err(error) => return Err(error),
                }
            }
            if input.scenario == AsyncExpertScenario::Cancellation {
                for ticket in &tickets {
                    ticket.cancel();
                }
            }
            for ticket in tickets {
                completions.push(ticket.completion());
            }
        }
        AsyncExpertScenario::Failure => {
            let layer = catalog
                .layers
                .first()
                .ok_or_else(|| ExpertCacheError::NotMoeModel("catalog has no layers".into()))?;
            workload_name = Some(format!("failure-probe:layer={}", layer.layer));
            let ticket = manager.submit_expert_async(layer.layer, 0, LoadPriority::Demand)?;
            completions.push(ticket.completion());
        }
        AsyncExpertScenario::ShutdownPending => {
            let layer = catalog
                .layers
                .first()
                .ok_or_else(|| ExpertCacheError::NotMoeModel("catalog has no layers".into()))?;
            let burst = input.burst_requests.max(
                async_config
                    .worker_count
                    .saturating_add(async_config.queue_capacity)
                    .saturating_add(4),
            );
            workload_name = Some(format!("shutdown-pending:layer={}", layer.layer));
            let mut tickets = Vec::new();
            for index in 0..burst {
                let expert = index % layer.expert_count;
                match manager.submit_expert_async(layer.layer, expert, LoadPriority::Prefetch) {
                    Ok(ticket) => tickets.push(ticket),
                    Err(ExpertCacheError::Weight(WeightStreamingError::Backpressure(_))) => {}
                    Err(error) => return Err(error),
                }
            }
            budget_before_close_override = Some(budget.snapshot()?);
            cache_before_close_override = Some(manager.snapshot(&budget)?);
            close_report_override = Some(manager.close(&budget)?);
            for ticket in tickets {
                completions.push(ticket.completion());
            }
        }
    }

    let wall_ns = elapsed_ns(started);
    let storage = capture_storage_io(&source, process_before, crate::memory_report::process_io());
    let close_report = match close_report_override {
        Some(report) => report,
        None => {
            budget_before_close_override = Some(budget.snapshot()?);
            cache_before_close_override = Some(manager.snapshot(&budget)?);
            manager.close(&budget)?
        }
    };
    let budget_before_close = match budget_before_close_override {
        Some(snapshot) => snapshot,
        None => budget.snapshot()?,
    };
    let cache_before_close = match cache_before_close_override {
        Some(snapshot) => snapshot,
        None => manager
            .snapshot(&budget)
            .unwrap_or_else(|_| panic!("cache snapshot unavailable")),
    };
    let budget_after_close = budget.snapshot()?;
    let expert_stats = manager.stats()?;
    let async_stats = manager.async_runtime_stats()?.unwrap_or_default();
    let (requests, requests_truncated) = request_summaries(&completions);
    let (latency_queue_wait, latency_load, latency_total) = latency_distributions(&completions);
    let dedup = AsyncDedupSummary::from_stats(&async_stats, &completions);
    let trace_driven_note = if trace_driven {
        "trace-driven deterministic workload; not model inference or live routing"
    } else {
        "scripted runtime scenario; not model inference or live routing"
    };
    Ok(AsyncExpertBenchmarkReport {
        schema_version: ASYNC_BENCH_SCHEMA_VERSION,
        scenario: input.scenario,
        trace_driven,
        model_path: source.model().path.to_string_lossy().to_string(),
        model_id: catalog.model_id.clone(),
        cache_config,
        async_config,
        budget_bytes,
        workload_name,
        trace_origin,
        windows_total,
        windows_executed,
        cancelled,
        requests,
        requests_truncated,
        windows: window_reports,
        dedup,
        latency_queue_wait,
        latency_load,
        latency_total,
        expert_stats,
        async_stats,
        cache_before_close,
        close_report,
        budget_before_close,
        budget_after_close,
        storage,
        wall_ns,
        notes: vec![
            trace_driven_note.to_string(),
            "storage_interface_bytes_read counts bytes requested through GgufDataSource; OS page cache may serve them".to_string(),
            "process_storage_read_bytes is the optional /proc/self/io read_bytes delta and may be zero for cache-served reads".to_string(),
            "host-RAM cache only; no ForgeCore graph binding, device transfer or VRAM residency is claimed".to_string(),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latency_distribution_handles_empty_and_percentiles() {
        let empty = LatencyDistribution::from_samples(&[]);
        assert_eq!(empty.count, 0);
        assert!(empty.median_ns.is_none());
        let distribution = LatencyDistribution::from_samples(&[10, 40, 20, 30]);
        assert_eq!(distribution.count, 4);
        assert_eq!(distribution.total_ns, 100);
        assert_eq!(distribution.min_ns, Some(10));
        assert_eq!(distribution.max_ns, Some(40));
        assert_eq!(distribution.median_ns, Some(30));
        assert_eq!(distribution.p95_ns, Some(40));
        assert_eq!(distribution.mean_ns, Some(25));
    }

    #[test]
    fn scenario_and_mode_parsers_are_stable() {
        assert_eq!(
            AsyncExpertScenario::parse("demand-during-prefetch"),
            Some(AsyncExpertScenario::DemandDuringPrefetch)
        );
        assert_eq!(
            AsyncExpertScenario::parse("shutdown_pending"),
            Some(AsyncExpertScenario::ShutdownPending)
        );
        assert_eq!(AsyncExpertScenario::parse("nope"), None);
    }
}
