//! Bounded asynchronous storage-to-host weight loading.
//!
//! The runtime owns a small fixed worker pool and priority queue. Workers
//! reserve cache capacity and budget charges under brief locks, perform file
//! reads outside cache/budget locks into reusable worker staging buffers, and
//! publish or abort the reservation atomically. Demand requests have priority
//! over speculative prefetch and supersede speculative work.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use ramforge_core::datasource::GgufDataSource;
use ramforge_core::memory::MemoryBudget;
use serde::{Deserialize, Serialize};

use crate::shared_budget::{SharedBudgetError, SharedMemoryBudget};
use crate::weight_streaming::{
    read_plan_into_buffers, resolve_weight_unit, AsyncReservationOutcome, ReservedWeightUnit,
    WeightLoadReport, WeightStreamingError, WeightStreamingManager, WeightUnitId,
};

pub const ASYNC_STREAMING_SCHEMA_VERSION: u32 = 1;
const NO_ADMISSION_LIMIT: u64 = u64::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncStreamingConfig {
    pub worker_count: u32,
    pub queue_capacity: u32,
}

impl Default for AsyncStreamingConfig {
    fn default() -> Self {
        Self {
            worker_count: 2,
            queue_capacity: 16,
        }
    }
}

impl AsyncStreamingConfig {
    pub fn validate(&self) -> Result<(), WeightStreamingError> {
        if self.worker_count == 0 || self.worker_count > 64 {
            return Err(WeightStreamingError::InvalidConfig(
                "async worker_count must be in 1..=64".to_string(),
            ));
        }
        if self.queue_capacity == 0 || self.queue_capacity > 65_536 {
            return Err(WeightStreamingError::InvalidConfig(
                "async queue_capacity must be in 1..=65536".to_string(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoadPriority {
    Demand,
    Prefetch,
}

impl LoadPriority {
    pub fn label(self) -> &'static str {
        match self {
            Self::Demand => "demand",
            Self::Prefetch => "prefetch",
        }
    }

    fn rank(self) -> u8 {
        match self {
            Self::Demand => 0,
            Self::Prefetch => 1,
        }
    }

    fn from_rank(rank: u8) -> Self {
        if rank == 0 {
            Self::Demand
        } else {
            Self::Prefetch
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AsyncRequestState {
    Queued,
    Loading,
    Resident,
    Failed,
    Cancelled,
}

impl AsyncRequestState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Loading => "loading",
            Self::Resident => "resident",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Resident | Self::Failed | Self::Cancelled)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncLoadOptions {
    pub priority: LoadPriority,
    /// Pin the unit once when the request publishes or hits an already-resident
    /// unit. Used by expert execution windows; callers must later unpin.
    pub pin_on_publish: bool,
    /// Speculative requests must fit within this cache-byte ceiling without
    /// evicting resident entries. `None` uses full resident-capacity semantics.
    pub admission_limit: Option<u64>,
}

impl Default for AsyncLoadOptions {
    fn default() -> Self {
        Self {
            priority: LoadPriority::Demand,
            pin_on_publish: false,
            admission_limit: None,
        }
    }
}

impl AsyncLoadOptions {
    pub fn demand() -> Self {
        Self::default()
    }

    pub fn prefetch(admission_limit: Option<u64>) -> Self {
        Self {
            priority: LoadPriority::Prefetch,
            pin_on_publish: false,
            admission_limit,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncStreamingStats {
    pub worker_count: u32,
    pub queue_capacity: u32,
    pub submit_calls: u64,
    pub enqueued: u64,
    pub coalesced: u64,
    pub immediate_hits: u64,
    pub demand_submitted: u64,
    pub prefetch_submitted: u64,
    pub priority_upgrades: u64,
    pub prefetch_superseded: u64,
    pub started: u64,
    pub completed: u64,
    pub completed_hits: u64,
    pub completed_loads: u64,
    pub failed: u64,
    pub cancelled_queued: u64,
    pub cancelled_running: u64,
    pub queue_rejected: u64,
    pub worker_panics: u64,
    pub bytes_loaded: u64,
    pub bytes_discarded: u64,
    pub queue_wait_ns_total: u64,
    pub queue_wait_ns_max: u64,
    pub queue_wait_ns_min: Option<u64>,
    pub load_ns_total: u64,
    pub load_ns_max: u64,
    pub load_ns_min: Option<u64>,
    pub total_ns_total: u64,
    pub total_ns_max: u64,
    pub total_ns_min: Option<u64>,
    pub current_queue_depth: u64,
    pub peak_queue_depth: u64,
    pub in_flight: u64,
    pub peak_in_flight: u64,
    pub running: u64,
    pub peak_running: u64,
    pub staging_buffers_allocated: u64,
    pub peak_staging_buffers_allocated: u64,
    pub staging_allocations: u64,
    pub staging_buffer_reuses: u64,
    pub staging_bytes_charged: u64,
    pub peak_staging_bytes_charged: u64,
    pub staging_released_bytes: u64,
    pub shutdown_requested: bool,
    pub shutdown_complete: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncLoadCompletion {
    pub schema_version: u32,
    pub request_id: u64,
    pub unit: WeightUnitId,
    pub priority: LoadPriority,
    pub state: AsyncRequestState,
    pub joined_existing: bool,
    pub queue_wait_ns: u64,
    pub load_ns: u64,
    pub total_ns: u64,
    pub hit: bool,
    pub bytes: u64,
    pub report: Option<WeightLoadReport>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncShutdownReport {
    pub schema_version: u32,
    pub worker_count: u32,
    pub workers_joined: u64,
    pub queued_cancelled: u64,
    pub running_cancellation_requested: u64,
    pub remaining_in_flight: u64,
    pub staging_released_bytes: u64,
    pub worker_panics: u64,
    pub shutdown_complete: bool,
    pub repeated: bool,
}

struct RequestStatus {
    state: AsyncRequestState,
    result: Option<Result<WeightLoadReport, String>>,
    submitted_at: Instant,
    started_at: Option<Instant>,
    queue_wait_ns: u64,
    load_ns: u64,
    total_ns: u64,
}

struct RequestEntry {
    request_id: u64,
    unit: WeightUnitId,
    plan: crate::weight_streaming::WeightUnitPlan,
    priority: AtomicU8,
    cancel: AtomicBool,
    pin_on_publish: AtomicU32,
    admission_limit: AtomicU64,
    status: Mutex<RequestStatus>,
    status_cv: Condvar,
}

impl RequestEntry {
    fn new(
        request_id: u64,
        unit: WeightUnitId,
        plan: crate::weight_streaming::WeightUnitPlan,
        options: AsyncLoadOptions,
    ) -> Self {
        Self {
            request_id,
            unit,
            plan,
            priority: AtomicU8::new(options.priority.rank()),
            cancel: AtomicBool::new(false),
            pin_on_publish: AtomicU32::new(u32::from(options.pin_on_publish)),
            admission_limit: AtomicU64::new(
                options
                    .admission_limit
                    .map(|limit| limit.min(NO_ADMISSION_LIMIT - 1))
                    .unwrap_or(NO_ADMISSION_LIMIT),
            ),
            status: Mutex::new(RequestStatus {
                state: AsyncRequestState::Queued,
                result: None,
                submitted_at: Instant::now(),
                started_at: None,
                queue_wait_ns: 0,
                load_ns: 0,
                total_ns: 0,
            }),
            status_cv: Condvar::new(),
        }
    }

    fn priority(&self) -> LoadPriority {
        LoadPriority::from_rank(self.priority.load(Ordering::SeqCst))
    }

    fn effective_admission_limit(&self) -> Option<u64> {
        let value = self.admission_limit.load(Ordering::SeqCst);
        if value == NO_ADMISSION_LIMIT {
            None
        } else {
            Some(value)
        }
    }

    fn upgrade_to_demand(&self) -> bool {
        self.priority
            .compare_exchange(
                LoadPriority::Prefetch.rank(),
                LoadPriority::Demand.rank(),
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .is_ok()
    }
}

struct SchedulerState {
    queue: VecDeque<Arc<RequestEntry>>,
    in_flight: HashMap<WeightUnitId, Arc<RequestEntry>>,
    stats: AsyncStreamingStats,
    next_request_id: u64,
    shutdown: bool,
    shutdown_complete: bool,
}

struct RuntimeCore {
    scheduler: Mutex<SchedulerState>,
    queue_cv: Condvar,
    #[cfg(test)]
    panic_next_job: AtomicBool,
    #[cfg(test)]
    test_control: Mutex<TestControl>,
    #[cfg(test)]
    test_cv: Condvar,
}

#[cfg(test)]
#[derive(Default)]
struct TestControl {
    hold_workers: bool,
    held_workers: u32,
}

struct RuntimeLifecycle {
    workers: Option<Vec<JoinHandle<()>>>,
    shutdown_complete: bool,
}

struct WorkerStaging {
    buffer: Vec<u8>,
    charge_name: String,
    bytes: u64,
}

/// Bounded asynchronous storage-to-host runtime attached to a
/// `WeightStreamingManager` and one `SharedMemoryBudget`.
pub struct AsyncWeightRuntime {
    manager: Arc<Mutex<WeightStreamingManager>>,
    budget: Arc<SharedMemoryBudget>,
    source: Arc<GgufDataSource>,
    config: AsyncStreamingConfig,
    staging_bytes: u64,
    core: Arc<RuntimeCore>,
    lifecycle: Mutex<RuntimeLifecycle>,
}

impl AsyncWeightRuntime {
    pub fn new(
        manager: Arc<Mutex<WeightStreamingManager>>,
        budget: Arc<SharedMemoryBudget>,
        source: Arc<GgufDataSource>,
        config: AsyncStreamingConfig,
    ) -> Result<Self, WeightStreamingError> {
        config.validate()?;
        let (charge_prefix, staging_bytes) = {
            let mgr = manager.lock().map_err(|_| {
                WeightStreamingError::AsyncFailure("weight cache lock poisoned".into())
            })?;
            (mgr.charge_prefix().to_string(), mgr.config().staging_bytes)
        };
        let worker_budget = Arc::clone(&budget);
        let stats = AsyncStreamingStats {
            worker_count: config.worker_count,
            queue_capacity: config.queue_capacity,
            ..AsyncStreamingStats::default()
        };
        let core = Arc::new(RuntimeCore {
            scheduler: Mutex::new(SchedulerState {
                queue: VecDeque::new(),
                in_flight: HashMap::new(),
                stats,
                next_request_id: 1,
                shutdown: false,
                shutdown_complete: false,
            }),
            queue_cv: Condvar::new(),
            #[cfg(test)]
            panic_next_job: AtomicBool::new(false),
            #[cfg(test)]
            test_control: Mutex::new(TestControl::default()),
            #[cfg(test)]
            test_cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(config.worker_count as usize);
        for worker_index in 0..config.worker_count as usize {
            let worker_core = Arc::clone(&core);
            let worker_manager = Arc::clone(&manager);
            let worker_budget = Arc::clone(&worker_budget);
            let worker_source = Arc::clone(&source);
            let worker_prefix = charge_prefix.clone();
            let spawned = thread::Builder::new()
                .name(format!("ramforge-async-weight-{worker_index:02}"))
                .spawn(move || {
                    worker_loop(
                        worker_index,
                        worker_core,
                        worker_manager,
                        worker_budget,
                        worker_source,
                        worker_prefix,
                        staging_bytes,
                    )
                });
            match spawned {
                Ok(handle) => workers.push(handle),
                Err(error) => {
                    {
                        let mut scheduler = lock_scheduler(&core);
                        scheduler.shutdown = true;
                    }
                    core.queue_cv.notify_all();
                    for handle in workers {
                        let _ = handle.join();
                    }
                    return Err(WeightStreamingError::Allocation(format!(
                        "failed to spawn async weight worker: {error}"
                    )));
                }
            }
        }
        Ok(Self {
            manager,
            budget,
            source,
            config,
            staging_bytes,
            core,
            lifecycle: Mutex::new(RuntimeLifecycle {
                workers: Some(workers),
                shutdown_complete: false,
            }),
        })
    }

    pub fn config(&self) -> AsyncStreamingConfig {
        self.config
    }

    pub(crate) fn source(&self) -> &Arc<GgufDataSource> {
        &self.source
    }

    pub(crate) fn budget(&self) -> &Arc<SharedMemoryBudget> {
        &self.budget
    }

    pub fn stats(&self) -> AsyncStreamingStats {
        lock_scheduler(&self.core).stats.clone()
    }

    pub fn is_shutdown(&self) -> bool {
        lock_scheduler(&self.core).shutdown
    }

    #[cfg(test)]
    pub(crate) fn inject_panic_on_next_job(&self) {
        self.core.panic_next_job.store(true, Ordering::SeqCst);
    }

    #[cfg(test)]
    fn set_worker_hold(&self, hold: bool) {
        {
            let mut control = self
                .core
                .test_control
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            control.hold_workers = hold;
        }
        self.core.test_cv.notify_all();
    }

    #[cfg(test)]
    fn wait_for_held_workers(&self, expected: u32) {
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        let mut control = self
            .core
            .test_control
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while control.held_workers < expected {
            let now = Instant::now();
            assert!(now < deadline, "timed out waiting for held workers");
            let remaining = deadline.saturating_duration_since(now);
            let (next, _) = self
                .core
                .test_cv
                .wait_timeout(control, remaining)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            control = next;
        }
    }

    /// Submit a weight load without waiting for storage I/O. Duplicate
    /// in-flight requests for the same unit return a ticket joined to the
    /// existing request. A demand request upgrades an in-flight prefetch and
    /// cancels queued/running speculative work so demand is not starved.
    pub fn submit(
        &self,
        unit: WeightUnitId,
        options: AsyncLoadOptions,
    ) -> Result<WeightLoadTicket, WeightStreamingError> {
        let plan = resolve_weight_unit(self.source.model(), &unit)?;
        let max_range = plan
            .read_plan
            .ranges
            .iter()
            .map(|range| range.bytes)
            .max()
            .unwrap_or(0);
        if max_range > self.staging_bytes {
            return Err(WeightStreamingError::StagingTooSmall {
                unit: unit.to_string(),
                required_bytes: max_range,
                staging_bytes: self.staging_bytes,
            });
        }
        let now = Instant::now();
        let mut scheduler = lock_scheduler(&self.core);
        if scheduler.shutdown {
            scheduler.stats.queue_rejected = scheduler.stats.queue_rejected.saturating_add(1);
            return Err(WeightStreamingError::AsyncShutdown(
                "async weight runtime is shut down".to_string(),
            ));
        }
        scheduler.stats.submit_calls = scheduler.stats.submit_calls.saturating_add(1);
        match options.priority {
            LoadPriority::Demand => {
                scheduler.stats.demand_submitted =
                    scheduler.stats.demand_submitted.saturating_add(1);
            }
            LoadPriority::Prefetch => {
                scheduler.stats.prefetch_submitted =
                    scheduler.stats.prefetch_submitted.saturating_add(1);
            }
        }

        if let Some(existing) = scheduler.in_flight.get(&unit).cloned() {
            if existing.cancel.load(Ordering::SeqCst) {
                // Never coalesce fresh demand into a request that is already
                // being cancelled: the worker will abort it and the new caller
                // would inherit a cancellation it never requested.
                return Err(WeightStreamingError::AsyncFailure(format!(
                    "weight unit {unit} has a cancelled in-flight request; retry after cancellation completes"
                )));
            }
            let upgraded = options.priority == LoadPriority::Demand && existing.upgrade_to_demand();
            if upgraded {
                existing
                    .admission_limit
                    .store(NO_ADMISSION_LIMIT, Ordering::SeqCst);
                scheduler.stats.priority_upgrades =
                    scheduler.stats.priority_upgrades.saturating_add(1);
                // If this upgraded request is still queued while speculative
                // jobs occupy every worker, release a worker for the demand.
                let queued_and_all_workers_busy = {
                    let status = lock_status(&existing);
                    status.started_at.is_none()
                        && scheduler.stats.running >= self.config.worker_count as u64
                };
                if queued_and_all_workers_busy {
                    cancel_running_prefetch_locked(&mut scheduler);
                }
            }
            if options.pin_on_publish {
                existing.pin_on_publish.fetch_add(1, Ordering::SeqCst);
            }
            scheduler.stats.coalesced = scheduler.stats.coalesced.saturating_add(1);
            return Ok(WeightLoadTicket {
                core: Arc::clone(&self.core),
                entry: existing,
                joined_existing: true,
            });
        }

        // Quick cache-hit fast path avoids consuming queue capacity for a unit
        // that is already resident. The scheduler lock preserves exact
        // coalescing against worker publication/removal.
        let immediate = {
            let mut manager = self.manager.lock().map_err(|_| {
                WeightStreamingError::AsyncFailure("weight cache lock poisoned".to_string())
            })?;
            if let Some(report) = manager.record_hit_if_resident(&unit) {
                if options.pin_on_publish {
                    manager.pin(&unit)?;
                }
                Some(report)
            } else {
                None
            }
        };
        if let Some(report) = immediate {
            let entry = Arc::new(RequestEntry::new(
                scheduler.next_request_id,
                unit,
                plan,
                options,
            ));
            scheduler.next_request_id = scheduler.next_request_id.saturating_add(1);
            {
                let mut status = lock_status(&entry);
                status.state = AsyncRequestState::Resident;
                status.result = Some(Ok(report));
            }
            entry.status_cv.notify_all();
            scheduler.stats.immediate_hits = scheduler.stats.immediate_hits.saturating_add(1);
            scheduler.stats.completed = scheduler.stats.completed.saturating_add(1);
            scheduler.stats.completed_hits = scheduler.stats.completed_hits.saturating_add(1);
            return Ok(WeightLoadTicket {
                core: Arc::clone(&self.core),
                entry,
                joined_existing: false,
            });
        }

        if options.priority == LoadPriority::Demand {
            if scheduler.queue.len() >= self.config.queue_capacity as usize {
                cancel_queued_prefetch_locked(&mut scheduler, now);
            }
            if scheduler.queue.len() >= self.config.queue_capacity as usize {
                scheduler.stats.queue_rejected = scheduler.stats.queue_rejected.saturating_add(1);
                return Err(WeightStreamingError::Backpressure(format!(
                    "async queue is full ({} / {})",
                    scheduler.queue.len(),
                    self.config.queue_capacity
                )));
            }
            if scheduler.stats.running >= self.config.worker_count as u64 {
                cancel_running_prefetch_locked(&mut scheduler);
            }
        } else if scheduler.queue.len() >= self.config.queue_capacity as usize {
            scheduler.stats.queue_rejected = scheduler.stats.queue_rejected.saturating_add(1);
            return Err(WeightStreamingError::Backpressure(format!(
                "async queue is full ({} / {})",
                scheduler.queue.len(),
                self.config.queue_capacity
            )));
        }
        // `RequestEntry::new` uses its own submitted_at instant; preserve the
        // submit time captured under the scheduler lock.
        let entry = Arc::new(RequestEntry::new(
            scheduler.next_request_id,
            unit,
            plan,
            options,
        ));
        scheduler.next_request_id = scheduler.next_request_id.saturating_add(1);
        {
            let mut status = lock_status(&entry);
            status.submitted_at = now;
        }
        scheduler
            .in_flight
            .insert(entry.unit.clone(), Arc::clone(&entry));
        scheduler.queue.push_back(Arc::clone(&entry));
        scheduler.stats.enqueued = scheduler.stats.enqueued.saturating_add(1);
        scheduler.stats.current_queue_depth = scheduler.queue.len() as u64;
        scheduler.stats.peak_queue_depth = scheduler
            .stats
            .peak_queue_depth
            .max(scheduler.stats.current_queue_depth);
        scheduler.stats.in_flight = scheduler.in_flight.len() as u64;
        scheduler.stats.peak_in_flight = scheduler
            .stats
            .peak_in_flight
            .max(scheduler.stats.in_flight);
        drop(scheduler);
        self.core.queue_cv.notify_one();
        Ok(WeightLoadTicket {
            core: Arc::clone(&self.core),
            entry,
            joined_existing: false,
        })
    }

    /// Cancel a queued request immediately or mark an in-flight request for
    /// cancellation at the next safe read/publish boundary.
    pub fn cancel(&self, ticket: &WeightLoadTicket) -> bool {
        self.core.cancel_entry(&ticket.entry)
    }

    /// Shut down workers, cancel queued/running requests, release worker staging
    /// charges and join all threads. Idempotent.
    pub fn shutdown(&self) -> Result<AsyncShutdownReport, WeightStreamingError> {
        let mut lifecycle = self.lifecycle.lock().map_err(|_| {
            WeightStreamingError::AsyncFailure("async runtime lifecycle lock poisoned".to_string())
        })?;
        if lifecycle.shutdown_complete {
            let stats = lock_scheduler(&self.core).stats.clone();
            return Ok(AsyncShutdownReport {
                schema_version: ASYNC_STREAMING_SCHEMA_VERSION,
                worker_count: self.config.worker_count,
                workers_joined: 0,
                queued_cancelled: 0,
                running_cancellation_requested: 0,
                remaining_in_flight: 0,
                staging_released_bytes: stats.staging_released_bytes,
                worker_panics: stats.worker_panics,
                shutdown_complete: true,
                repeated: true,
            });
        }
        let now = Instant::now();
        let (queued_cancelled, running_cancellation_requested) = {
            let mut scheduler = lock_scheduler(&self.core);
            scheduler.shutdown = true;
            scheduler.stats.shutdown_requested = true;
            let mut queued_cancelled = 0u64;
            let queued: Vec<Arc<RequestEntry>> = scheduler.queue.drain(..).collect();
            for entry in queued {
                if lock_status(&entry).state == AsyncRequestState::Queued {
                    finish_terminal_locked(
                        &mut scheduler,
                        &entry,
                        AsyncRequestState::Cancelled,
                        Err("cancelled by runtime shutdown".to_string()),
                        0,
                        now,
                    );
                    queued_cancelled = queued_cancelled.saturating_add(1);
                }
            }
            let mut running_cancellation_requested = 0u64;
            let runners: Vec<Arc<RequestEntry>> = scheduler.in_flight.values().cloned().collect();
            for entry in runners {
                let loading = {
                    let status = lock_status(&entry);
                    status.started_at.is_some() && !status.state.is_terminal()
                };
                if loading && !entry.cancel.swap(true, Ordering::SeqCst) {
                    running_cancellation_requested =
                        running_cancellation_requested.saturating_add(1);
                }
            }
            (queued_cancelled, running_cancellation_requested)
        };
        self.core.queue_cv.notify_all();
        #[cfg(test)]
        self.core.test_cv.notify_all();
        let handles = lifecycle.workers.take().unwrap_or_default();
        let mut workers_joined = 0u64;
        let mut join_panics = 0u64;
        for handle in handles {
            match handle.join() {
                Ok(()) => workers_joined = workers_joined.saturating_add(1),
                Err(_) => join_panics = join_panics.saturating_add(1),
            }
        }
        let now = Instant::now();
        let (remaining_in_flight, stats) = {
            let mut scheduler = lock_scheduler(&self.core);
            scheduler.stats.worker_panics =
                scheduler.stats.worker_panics.saturating_add(join_panics);
            let mut remaining = 0u64;
            let leftovers: Vec<Arc<RequestEntry>> = scheduler.in_flight.values().cloned().collect();
            for entry in leftovers {
                let terminal = lock_status(&entry).state.is_terminal();
                if !terminal {
                    finish_terminal_locked(
                        &mut scheduler,
                        &entry,
                        AsyncRequestState::Failed,
                        Err("worker terminated before completing request".to_string()),
                        0,
                        now,
                    );
                    remaining = remaining.saturating_add(1);
                }
            }
            scheduler.shutdown_complete = true;
            scheduler.stats.shutdown_complete = true;
            scheduler.stats.in_flight = scheduler.in_flight.len() as u64;
            (remaining, scheduler.stats.clone())
        };
        lifecycle.shutdown_complete = true;
        Ok(AsyncShutdownReport {
            schema_version: ASYNC_STREAMING_SCHEMA_VERSION,
            worker_count: self.config.worker_count,
            workers_joined,
            queued_cancelled,
            running_cancellation_requested,
            remaining_in_flight,
            staging_released_bytes: stats.staging_released_bytes,
            worker_panics: stats.worker_panics,
            shutdown_complete: true,
            repeated: false,
        })
    }
}

impl Drop for AsyncWeightRuntime {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

fn lock_scheduler(core: &RuntimeCore) -> MutexGuard<'_, SchedulerState> {
    core.scheduler
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn lock_status(entry: &RequestEntry) -> MutexGuard<'_, RequestStatus> {
    entry
        .status
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn lock_budget(
    budget: &SharedMemoryBudget,
) -> Result<MutexGuard<'_, MemoryBudget>, WeightStreamingError> {
    budget.lock_budget().map_err(|error| match error {
        SharedBudgetError::LockPoisoned => {
            WeightStreamingError::AsyncFailure("shared memory budget lock poisoned".to_string())
        }
        other => WeightStreamingError::Budget(other.to_string()),
    })
}

fn lock_manager(
    manager: &Arc<Mutex<WeightStreamingManager>>,
) -> MutexGuard<'_, WeightStreamingManager> {
    manager
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[derive(Clone)]
pub struct WeightLoadTicket {
    core: Arc<RuntimeCore>,
    entry: Arc<RequestEntry>,
    joined_existing: bool,
}

impl fmt::Debug for WeightLoadTicket {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WeightLoadTicket")
            .field("request_id", &self.entry.request_id)
            .field("unit", &self.entry.unit)
            .field("state", &self.state())
            .field("joined_existing", &self.joined_existing)
            .finish()
    }
}

impl WeightLoadTicket {
    pub fn request_id(&self) -> u64 {
        self.entry.request_id
    }

    pub fn unit(&self) -> WeightUnitId {
        self.entry.unit.clone()
    }

    pub fn joined_existing(&self) -> bool {
        self.joined_existing
    }

    pub fn priority(&self) -> LoadPriority {
        self.entry.priority()
    }

    pub fn state(&self) -> AsyncRequestState {
        lock_status(&self.entry).state
    }

    pub fn cancel(&self) -> bool {
        self.core.cancel_entry(&self.entry)
    }

    pub fn try_completion(&self) -> Option<AsyncLoadCompletion> {
        completion_from_status(&self.entry, self.joined_existing)
    }

    pub fn completion(&self) -> AsyncLoadCompletion {
        let mut status = lock_status(&self.entry);
        while !status.state.is_terminal() {
            status = self
                .entry
                .status_cv
                .wait(status)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        completion_from_locked_status(&self.entry, &status, self.joined_existing)
    }

    pub fn wait(&self) -> Result<WeightLoadReport, WeightStreamingError> {
        let completion = self.completion();
        match completion.state {
            AsyncRequestState::Resident => Ok(completion
                .report
                .expect("resident completion must carry a report")),
            AsyncRequestState::Cancelled => Err(WeightStreamingError::Cancelled(
                completion
                    .error
                    .unwrap_or_else(|| format!("weight unit {} cancelled", completion.unit)),
            )),
            AsyncRequestState::Failed => Err(WeightStreamingError::AsyncFailure(
                completion
                    .error
                    .unwrap_or_else(|| format!("weight unit {} load failed", completion.unit)),
            )),
            AsyncRequestState::Queued | AsyncRequestState::Loading => {
                Err(WeightStreamingError::AsyncFailure(
                    "wait returned while request is still active".to_string(),
                ))
            }
        }
    }
}

fn completion_from_status(
    entry: &RequestEntry,
    joined_existing: bool,
) -> Option<AsyncLoadCompletion> {
    let status = lock_status(entry);
    if !status.state.is_terminal() {
        return None;
    }
    Some(completion_from_locked_status(
        entry,
        &status,
        joined_existing,
    ))
}

fn completion_from_locked_status(
    entry: &RequestEntry,
    status: &RequestStatus,
    joined_existing: bool,
) -> AsyncLoadCompletion {
    let (report, error, hit, bytes) = match &status.result {
        Some(Ok(report)) => (
            Some(report.clone()),
            None,
            report.hit,
            if report.hit { 0 } else { report.unit_bytes },
        ),
        Some(Err(error)) => (None, Some(error.clone()), false, 0),
        None => (None, None, false, 0),
    };
    AsyncLoadCompletion {
        schema_version: ASYNC_STREAMING_SCHEMA_VERSION,
        request_id: entry.request_id,
        unit: entry.unit.clone(),
        priority: entry.priority(),
        state: status.state,
        joined_existing,
        queue_wait_ns: status.queue_wait_ns,
        load_ns: status.load_ns,
        total_ns: status.total_ns,
        hit,
        bytes,
        report,
        error,
    }
}

impl RuntimeCore {
    #[cfg(test)]
    fn wait_if_test_held(&self, entry: &Arc<RequestEntry>) {
        let mut control = self
            .test_control
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut counted = false;
        loop {
            if !control.hold_workers
                || entry.cancel.load(Ordering::SeqCst)
                || lock_scheduler(self).shutdown
            {
                if counted {
                    control.held_workers = control.held_workers.saturating_sub(1);
                }
                self.test_cv.notify_all();
                return;
            }
            if !counted {
                control.held_workers = control.held_workers.saturating_add(1);
                counted = true;
                self.test_cv.notify_all();
            }
            let (next, _) = self
                .test_cv
                .wait_timeout(control, std::time::Duration::from_millis(10))
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            control = next;
        }
    }

    fn cancel_entry(&self, entry: &Arc<RequestEntry>) -> bool {
        let now = Instant::now();
        let mut scheduler = lock_scheduler(self);
        let (state, started_at, submitted_at) = {
            let status = lock_status(entry);
            (status.state, status.started_at, status.submitted_at)
        };
        if state.is_terminal() {
            return false;
        }
        entry.cancel.store(true, Ordering::SeqCst);
        #[cfg(test)]
        self.test_cv.notify_all();
        let was_started = started_at.is_some();
        if !was_started {
            let queued_position = scheduler
                .queue
                .iter()
                .position(|candidate| candidate.request_id == entry.request_id);
            if let Some(position) = queued_position {
                scheduler.queue.remove(position);
                scheduler.stats.current_queue_depth = scheduler.queue.len() as u64;
                finish_terminal_locked(
                    &mut scheduler,
                    entry,
                    AsyncRequestState::Cancelled,
                    Err("cancelled while queued".to_string()),
                    0,
                    now,
                );
                return true;
            }
            // If the entry was just popped by a worker, the worker will observe
            // the cancel token immediately after acquiring the scheduler lock.
            let _ = submitted_at;
        }
        true
    }
}

fn select_next_job(queue: &VecDeque<Arc<RequestEntry>>) -> Option<usize> {
    let mut best: Option<(u8, u64, usize)> = None;
    for (index, entry) in queue.iter().enumerate() {
        let candidate = (entry.priority().rank(), entry.request_id, index);
        if best
            .as_ref()
            .is_none_or(|current| (candidate.0, candidate.1) < (current.0, current.1))
        {
            best = Some(candidate);
        }
    }
    best.map(|(_, _, index)| index)
}

fn cancel_queued_prefetch_locked(scheduler: &mut SchedulerState, now: Instant) {
    let existing_queue: Vec<Arc<RequestEntry>> = scheduler.queue.drain(..).collect();
    let mut keep = VecDeque::new();
    let mut cancelled_queued = 0u64;
    for entry in existing_queue {
        if entry.priority() == LoadPriority::Prefetch {
            finish_terminal_locked(
                scheduler,
                &entry,
                AsyncRequestState::Cancelled,
                Err("cancelled by demand queue pressure".to_string()),
                0,
                now,
            );
            cancelled_queued = cancelled_queued.saturating_add(1);
        } else {
            keep.push_back(entry);
        }
    }
    scheduler.queue = keep;
    scheduler.stats.prefetch_superseded = scheduler
        .stats
        .prefetch_superseded
        .saturating_add(cancelled_queued);
    scheduler.stats.current_queue_depth = scheduler.queue.len() as u64;
    scheduler.stats.in_flight = scheduler.in_flight.len() as u64;
}

fn cancel_running_prefetch_locked(scheduler: &mut SchedulerState) {
    let runners: Vec<Arc<RequestEntry>> = scheduler.in_flight.values().cloned().collect();
    let mut cancelled_running = 0u64;
    for entry in runners {
        if entry.priority() != LoadPriority::Prefetch {
            continue;
        }
        let loading = {
            let status = lock_status(&entry);
            status.started_at.is_some() && !status.state.is_terminal()
        };
        if loading && !entry.cancel.swap(true, Ordering::SeqCst) {
            cancelled_running = cancelled_running.saturating_add(1);
        }
    }
    scheduler.stats.prefetch_superseded = scheduler
        .stats
        .prefetch_superseded
        .saturating_add(cancelled_running);
}

fn update_timing(total: &mut u64, max: &mut u64, min: &mut Option<u64>, value: u64) {
    *total = total.saturating_add(value);
    *max = (*max).max(value);
    *min = Some(min.map_or(value, |current| current.min(value)));
}

fn elapsed_ns(started: Instant) -> u64 {
    started.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

fn finish_terminal_locked(
    scheduler: &mut SchedulerState,
    entry: &Arc<RequestEntry>,
    state: AsyncRequestState,
    result: Result<WeightLoadReport, String>,
    bytes_discarded: u64,
    now: Instant,
) {
    let (was_started, queue_wait_ns, load_ns, total_ns, hit, loaded_bytes) = {
        let mut status = lock_status(entry);
        if status.state.is_terminal() {
            return;
        }
        let total_ns = now
            .duration_since(status.submitted_at)
            .as_nanos()
            .min(u64::MAX as u128) as u64;
        let (queue_wait_ns, load_ns) = match status.started_at {
            Some(started_at) => (
                status.queue_wait_ns,
                now.duration_since(started_at)
                    .as_nanos()
                    .min(u64::MAX as u128) as u64,
            ),
            None => (total_ns, 0),
        };
        let hit = matches!(&result, Ok(report) if report.hit);
        let loaded_bytes = match &result {
            Ok(report) if !report.hit => report.unit_bytes,
            _ => 0,
        };
        status.state = state;
        status.result = Some(result);
        status.queue_wait_ns = queue_wait_ns;
        status.load_ns = load_ns;
        status.total_ns = total_ns;
        entry.status_cv.notify_all();
        (
            status.started_at.is_some(),
            queue_wait_ns,
            load_ns,
            total_ns,
            hit,
            loaded_bytes,
        )
    };
    if scheduler
        .in_flight
        .get(&entry.unit)
        .is_some_and(|active| active.request_id == entry.request_id)
    {
        scheduler.in_flight.remove(&entry.unit);
    }
    let in_flight_len = scheduler.in_flight.len() as u64;
    let queue_depth = scheduler.queue.len() as u64;
    let stats = &mut scheduler.stats;
    if was_started {
        stats.running = stats.running.saturating_sub(1);
    }
    stats.in_flight = in_flight_len;
    stats.current_queue_depth = queue_depth;
    update_timing(
        &mut stats.queue_wait_ns_total,
        &mut stats.queue_wait_ns_max,
        &mut stats.queue_wait_ns_min,
        queue_wait_ns,
    );
    update_timing(
        &mut stats.load_ns_total,
        &mut stats.load_ns_max,
        &mut stats.load_ns_min,
        load_ns,
    );
    update_timing(
        &mut stats.total_ns_total,
        &mut stats.total_ns_max,
        &mut stats.total_ns_min,
        total_ns,
    );
    stats.bytes_discarded = stats.bytes_discarded.saturating_add(bytes_discarded);
    match state {
        AsyncRequestState::Resident => {
            stats.completed = stats.completed.saturating_add(1);
            if hit {
                stats.completed_hits = stats.completed_hits.saturating_add(1);
            } else {
                stats.completed_loads = stats.completed_loads.saturating_add(1);
                stats.bytes_loaded = stats.bytes_loaded.saturating_add(loaded_bytes);
            }
        }
        AsyncRequestState::Failed => {
            stats.failed = stats.failed.saturating_add(1);
        }
        AsyncRequestState::Cancelled => {
            if was_started {
                stats.cancelled_running = stats.cancelled_running.saturating_add(1);
            } else {
                stats.cancelled_queued = stats.cancelled_queued.saturating_add(1);
            }
        }
        AsyncRequestState::Queued | AsyncRequestState::Loading => {}
    }
}

fn allocate_worker_staging(
    budget: &mut MemoryBudget,
    charge_prefix: &str,
    worker_index: usize,
    staging_bytes: u64,
) -> Result<WorkerStaging, WeightStreamingError> {
    let charge_name = format!("{charge_prefix}:staging:async:{worker_index}");
    budget
        .allocate(charge_name.clone(), staging_bytes)
        .map_err(|error| WeightStreamingError::Budget(error.to_string()))?;
    let capacity = match usize::try_from(staging_bytes) {
        Ok(capacity) => capacity,
        Err(_) => {
            let _ = budget.release(&charge_name);
            return Err(WeightStreamingError::Allocation(format!(
                "async staging capacity {staging_bytes} does not fit this platform"
            )));
        }
    };
    let mut buffer = Vec::new();
    if let Err(error) = buffer.try_reserve_exact(capacity) {
        let _ = budget.release(&charge_name);
        return Err(WeightStreamingError::Allocation(format!(
            "failed to reserve {capacity}-byte async staging buffer: {error}"
        )));
    }
    Ok(WorkerStaging {
        buffer,
        charge_name,
        bytes: staging_bytes,
    })
}

#[allow(clippy::too_many_arguments)]
fn worker_loop(
    worker_index: usize,
    core: Arc<RuntimeCore>,
    manager: Arc<Mutex<WeightStreamingManager>>,
    budget: Arc<SharedMemoryBudget>,
    source: Arc<GgufDataSource>,
    charge_prefix: String,
    staging_bytes: u64,
) {
    let mut staging: Option<WorkerStaging> = None;
    loop {
        let (entry, job_started) = {
            let mut scheduler = lock_scheduler(&core);
            loop {
                if scheduler.shutdown && scheduler.queue.is_empty() {
                    break (None, Instant::now());
                }
                if let Some(index) = select_next_job(&scheduler.queue) {
                    let entry = scheduler
                        .queue
                        .remove(index)
                        .expect("selected queue entry exists");
                    scheduler.stats.current_queue_depth = scheduler.queue.len() as u64;
                    if entry.cancel.load(Ordering::SeqCst) {
                        finish_terminal_locked(
                            &mut scheduler,
                            &entry,
                            AsyncRequestState::Cancelled,
                            Err("cancelled while queued".to_string()),
                            0,
                            Instant::now(),
                        );
                        continue;
                    }
                    let now = Instant::now();
                    {
                        let mut status = lock_status(&entry);
                        if status.state != AsyncRequestState::Queued {
                            continue;
                        }
                        status.state = AsyncRequestState::Loading;
                        status.started_at = Some(now);
                        status.queue_wait_ns =
                            now.duration_since(status.submitted_at)
                                .as_nanos()
                                .min(u64::MAX as u128) as u64;
                    }
                    scheduler.stats.started = scheduler.stats.started.saturating_add(1);
                    scheduler.stats.running = scheduler.stats.running.saturating_add(1);
                    scheduler.stats.peak_running =
                        scheduler.stats.peak_running.max(scheduler.stats.running);
                    break (Some(entry), now);
                }
                if scheduler.shutdown {
                    break (None, Instant::now());
                }
                scheduler = core
                    .queue_cv
                    .wait(scheduler)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        };
        let Some(entry) = entry else {
            break;
        };
        let core_for_job = Arc::clone(&core);
        let manager_for_job = Arc::clone(&manager);
        let budget_for_job = Arc::clone(&budget);
        let source_for_job = Arc::clone(&source);
        let entry_for_job = Arc::clone(&entry);
        let charge_prefix_for_job = charge_prefix.clone();
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            process_job(
                worker_index,
                &core_for_job,
                &entry_for_job,
                job_started,
                &manager_for_job,
                &budget_for_job,
                &source_for_job,
                &charge_prefix_for_job,
                staging_bytes,
                &mut staging,
            );
        }));
        if outcome.is_err() {
            let mut scheduler = lock_scheduler(&core);
            scheduler.stats.worker_panics = scheduler.stats.worker_panics.saturating_add(1);
            let terminal = lock_status(&entry).state.is_terminal();
            if !terminal {
                finish_terminal_locked(
                    &mut scheduler,
                    &entry,
                    AsyncRequestState::Failed,
                    Err("worker panicked while processing request".to_string()),
                    0,
                    Instant::now(),
                );
            }
        }
    }
    if let Some(staging) = staging.take() {
        drop(staging.buffer);
        if let Ok(mut budget_guard) = budget.lock_budget() {
            let _ = budget_guard.release(&staging.charge_name);
        }
        let mut scheduler = lock_scheduler(&core);
        scheduler.stats.staging_buffers_allocated =
            scheduler.stats.staging_buffers_allocated.saturating_sub(1);
        scheduler.stats.staging_bytes_charged = scheduler
            .stats
            .staging_bytes_charged
            .saturating_sub(staging.bytes);
        scheduler.stats.staging_released_bytes = scheduler
            .stats
            .staging_released_bytes
            .saturating_add(staging.bytes);
    }
}

#[allow(clippy::too_many_arguments)]
fn process_job(
    worker_index: usize,
    core: &Arc<RuntimeCore>,
    entry: &Arc<RequestEntry>,
    job_started: Instant,
    manager: &Arc<Mutex<WeightStreamingManager>>,
    budget: &Arc<SharedMemoryBudget>,
    source: &Arc<GgufDataSource>,
    charge_prefix: &str,
    staging_bytes: u64,
    staging: &mut Option<WorkerStaging>,
) {
    #[cfg(test)]
    if core.panic_next_job.swap(false, Ordering::SeqCst) {
        panic!("injected worker panic");
    }

    let total_bytes = entry.plan.total_bytes;
    let prepared: Option<(ReservedWeightUnit, bool)> = {
        let mut scheduler = lock_scheduler(core);
        if entry.cancel.load(Ordering::SeqCst) {
            finish_terminal_locked(
                &mut scheduler,
                entry,
                AsyncRequestState::Cancelled,
                Err("cancelled before load".to_string()),
                0,
                Instant::now(),
            );
            return;
        }
        let mut budget_guard = match lock_budget(budget) {
            Ok(guard) => guard,
            Err(error) => {
                finish_terminal_locked(
                    &mut scheduler,
                    entry,
                    AsyncRequestState::Failed,
                    Err(error.to_string()),
                    0,
                    Instant::now(),
                );
                return;
            }
        };
        let mut manager_guard = match manager.lock() {
            Ok(guard) => guard,
            Err(_) => {
                finish_terminal_locked(
                    &mut scheduler,
                    entry,
                    AsyncRequestState::Failed,
                    Err("weight cache lock poisoned".to_string()),
                    0,
                    Instant::now(),
                );
                return;
            }
        };
        let admission_limit = entry.effective_admission_limit();
        match manager_guard.reserve_async_unit(
            &entry.unit,
            &entry.plan,
            &mut budget_guard,
            admission_limit,
        ) {
            Ok(AsyncReservationOutcome::Resident(report)) => {
                // A coalesced request may find the unit already resident when
                // the worker reserves it; apply pin_on_publish exactly like
                // the immediate-hit path so expert-window pins stay balanced.
                let pin_count = entry.pin_on_publish.load(Ordering::SeqCst);
                let mut pinned = 0u32;
                let mut pin_error = None;
                for _ in 0..pin_count {
                    match manager_guard.pin(&entry.unit) {
                        Ok(()) => pinned = pinned.saturating_add(1),
                        Err(error) => {
                            pin_error = Some(error.to_string());
                            break;
                        }
                    }
                }
                if let Some(error) = pin_error {
                    for _ in 0..pinned {
                        let _ = manager_guard.unpin(&entry.unit);
                    }
                    finish_terminal_locked(
                        &mut scheduler,
                        entry,
                        AsyncRequestState::Failed,
                        Err(format!(
                            "pin resident weight unit on coalesced publish: {error}"
                        )),
                        0,
                        Instant::now(),
                    );
                } else {
                    finish_terminal_locked(
                        &mut scheduler,
                        entry,
                        AsyncRequestState::Resident,
                        Ok(report),
                        0,
                        Instant::now(),
                    );
                }
                None
            }
            Err(error) => {
                let cancelled = entry.cancel.load(Ordering::SeqCst);
                finish_terminal_locked(
                    &mut scheduler,
                    entry,
                    if cancelled {
                        AsyncRequestState::Cancelled
                    } else {
                        AsyncRequestState::Failed
                    },
                    Err(error.to_string()),
                    0,
                    Instant::now(),
                );
                None
            }
            Ok(AsyncReservationOutcome::Reserved(reserved)) => {
                let staging_reused = staging.is_some();
                if staging.is_none() {
                    match allocate_worker_staging(
                        &mut budget_guard,
                        charge_prefix,
                        worker_index,
                        staging_bytes,
                    ) {
                        Ok(worker_staging) => {
                            *staging = Some(worker_staging);
                            scheduler.stats.staging_allocations =
                                scheduler.stats.staging_allocations.saturating_add(1);
                            scheduler.stats.staging_buffers_allocated =
                                scheduler.stats.staging_buffers_allocated.saturating_add(1);
                            scheduler.stats.peak_staging_buffers_allocated = scheduler
                                .stats
                                .peak_staging_buffers_allocated
                                .max(scheduler.stats.staging_buffers_allocated);
                            scheduler.stats.staging_bytes_charged = scheduler
                                .stats
                                .staging_bytes_charged
                                .saturating_add(staging_bytes);
                            scheduler.stats.peak_staging_bytes_charged = scheduler
                                .stats
                                .peak_staging_bytes_charged
                                .max(scheduler.stats.staging_bytes_charged);
                            Some((reserved, staging_reused))
                        }
                        Err(error) => {
                            let _ = manager_guard.abort_async_reserved(reserved, &mut budget_guard);
                            finish_terminal_locked(
                                &mut scheduler,
                                entry,
                                AsyncRequestState::Failed,
                                Err(error.to_string()),
                                total_bytes,
                                Instant::now(),
                            );
                            None
                        }
                    }
                } else {
                    scheduler.stats.staging_buffer_reuses =
                        scheduler.stats.staging_buffer_reuses.saturating_add(1);
                    Some((reserved, staging_reused))
                }
            }
        }
    };
    let Some((reserved, staging_reused)) = prepared else {
        return;
    };
    #[cfg(test)]
    core.wait_if_test_held(entry);

    let mut reserved = Some(reserved);
    let processing = catch_unwind(AssertUnwindSafe(|| {
        if entry.cancel.load(Ordering::SeqCst) {
            abort_and_finish(
                core,
                entry,
                manager,
                budget,
                reserved.take().expect("reserved weight unit available"),
                total_bytes,
                AsyncRequestState::Cancelled,
                Err("cancelled before read".to_string()),
                Instant::now(),
            );
            return;
        }
        let buffer = &mut staging
            .as_mut()
            .expect("staging buffer exists for reserved async load")
            .buffer;
        let read_result = catch_unwind(AssertUnwindSafe(|| {
            read_plan_into_buffers(
                &entry.plan,
                source,
                buffer,
                &mut reserved
                    .as_mut()
                    .expect("reserved weight unit available during read")
                    .data,
                Some(&entry.cancel),
            )
        }));
        match read_result {
            Ok(Ok(io)) => {
                let mut scheduler = lock_scheduler(core);
                let mut budget_guard = match lock_budget(budget) {
                    Ok(guard) => guard,
                    Err(error) => {
                        drop(scheduler);
                        let reserved = reserved.take().expect("reserved weight unit available");
                        abort_and_finish(
                            core,
                            entry,
                            manager,
                            budget,
                            reserved,
                            total_bytes,
                            AsyncRequestState::Failed,
                            Err(error.to_string()),
                            Instant::now(),
                        );
                        return;
                    }
                };
                let mut manager_guard = lock_manager(manager);
                if entry.cancel.load(Ordering::SeqCst) {
                    let reserved = reserved.take().expect("reserved weight unit available");
                    let discarded = manager_guard
                        .abort_async_reserved(reserved, &mut budget_guard)
                        .unwrap_or(total_bytes);
                    finish_terminal_locked(
                        &mut scheduler,
                        entry,
                        AsyncRequestState::Cancelled,
                        Err("cancelled during read".to_string()),
                        discarded,
                        Instant::now(),
                    );
                } else {
                    let pin_count = entry.pin_on_publish.load(Ordering::SeqCst);
                    let load_ns = elapsed_ns(job_started);
                    let reserved = reserved.take().expect("reserved weight unit available");
                    match manager_guard.publish_async_reserved(
                        reserved,
                        io,
                        load_ns,
                        &mut budget_guard,
                        pin_count,
                        staging_reused,
                    ) {
                        Ok(report) => {
                            finish_terminal_locked(
                                &mut scheduler,
                                entry,
                                AsyncRequestState::Resident,
                                Ok(report),
                                0,
                                Instant::now(),
                            );
                        }
                        Err(error) => {
                            finish_terminal_locked(
                                &mut scheduler,
                                entry,
                                AsyncRequestState::Failed,
                                Err(error.to_string()),
                                total_bytes,
                                Instant::now(),
                            );
                        }
                    }
                }
            }
            Ok(Err(WeightStreamingError::Cancelled(message))) => {
                abort_and_finish(
                    core,
                    entry,
                    manager,
                    budget,
                    reserved.take().expect("reserved weight unit available"),
                    total_bytes,
                    AsyncRequestState::Cancelled,
                    Err(message),
                    Instant::now(),
                );
            }
            Ok(Err(error)) => {
                abort_and_finish(
                    core,
                    entry,
                    manager,
                    budget,
                    reserved.take().expect("reserved weight unit available"),
                    total_bytes,
                    AsyncRequestState::Failed,
                    Err(error.to_string()),
                    Instant::now(),
                );
            }
            Err(_) => {
                abort_and_finish(
                    core,
                    entry,
                    manager,
                    budget,
                    reserved.take().expect("reserved weight unit available"),
                    total_bytes,
                    AsyncRequestState::Failed,
                    Err("worker panicked while reading weight unit".to_string()),
                    Instant::now(),
                );
                let mut scheduler = lock_scheduler(core);
                scheduler.stats.worker_panics = scheduler.stats.worker_panics.saturating_add(1);
            }
        }
    }));
    if processing.is_err() {
        // A panic after reservation but before publish/abort would otherwise
        // drop the reservation without releasing charges; abort it fail-closed.
        if let Some(reserved) = reserved.take() {
            abort_and_finish(
                core,
                entry,
                manager,
                budget,
                reserved,
                total_bytes,
                AsyncRequestState::Failed,
                Err("worker panicked while finalizing weight unit".to_string()),
                Instant::now(),
            );
        }
        let mut scheduler = lock_scheduler(core);
        scheduler.stats.worker_panics = scheduler.stats.worker_panics.saturating_add(1);
        if !lock_status(entry).state.is_terminal() {
            finish_terminal_locked(
                &mut scheduler,
                entry,
                AsyncRequestState::Failed,
                Err("worker panicked while finalizing weight unit".to_string()),
                0,
                Instant::now(),
            );
        }
    }
}
#[allow(clippy::too_many_arguments)]
fn abort_and_finish(
    core: &Arc<RuntimeCore>,
    entry: &Arc<RequestEntry>,
    manager: &Arc<Mutex<WeightStreamingManager>>,
    budget: &Arc<SharedMemoryBudget>,
    reserved: ReservedWeightUnit,
    total_bytes: u64,
    state: AsyncRequestState,
    error: Result<WeightLoadReport, String>,
    now: Instant,
) {
    let mut scheduler = lock_scheduler(core);
    let discarded = {
        let mut budget_guard = match lock_budget(budget) {
            Ok(guard) => guard,
            Err(_) => {
                finish_terminal_locked(&mut scheduler, entry, state, error, total_bytes, now);
                return;
            }
        };
        let mut manager_guard = lock_manager(manager);
        manager_guard
            .abort_async_reserved(reserved, &mut budget_guard)
            .unwrap_or(total_bytes)
    };
    finish_terminal_locked(&mut scheduler, entry, state, error, discarded, now);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared_budget::BudgetCategory;
    use crate::weight_streaming::WeightStreamingConfig;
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

    fn write_kv_string(buffer: &mut Vec<u8>, key: &str, value: &str) {
        write_string(buffer, key);
        write_u32(buffer, 8);
        write_string(buffer, value);
    }

    fn write_kv_u32(buffer: &mut Vec<u8>, key: &str, value: u32) {
        write_string(buffer, key);
        write_u32(buffer, 4);
        write_u32(buffer, value);
    }

    struct TestModel {
        file: NamedTempFile,
    }

    fn make_model() -> TestModel {
        let mut tensors: Vec<(String, Vec<u64>, u64)> = Vec::new();
        tensors.push(("token_embd.weight".to_string(), vec![64], 0));
        for layer in 0..7u32 {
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
        tensors.push((
            "blk.1.ffn_down_exps.weight".to_string(),
            vec![2, 2, 4],
            3904,
        ));
        tensors.push(("blk.7.attn_q.weight".to_string(), vec![128], 70 * 1024));
        tensors.sort_by_key(|(_, _, offset)| *offset);
        let payload: Vec<u8> = (0..(72 * 1024u32))
            .map(|index| ((index * 7 + 5) & 0xff) as u8)
            .collect();
        let mut buffer = Vec::new();
        buffer.extend_from_slice(b"GGUF");
        write_u32(&mut buffer, 3);
        write_u64(&mut buffer, tensors.len() as u64);
        write_u64(&mut buffer, 4);
        write_kv_string(&mut buffer, "general.architecture", "deepseek2");
        write_kv_u32(&mut buffer, "deepseek2.expert_count", 4);
        write_kv_u32(&mut buffer, "deepseek2.expert_used_count", 2);
        write_kv_u32(&mut buffer, "deepseek2.block_count", 8);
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
        TestModel { file }
    }

    fn setup(
        capacity: u64,
        staging: u64,
        budget_bytes: u64,
        workers: u32,
        queue: u32,
    ) -> (
        TestModel,
        Arc<GgufDataSource>,
        Arc<SharedMemoryBudget>,
        Arc<Mutex<WeightStreamingManager>>,
        AsyncWeightRuntime,
    ) {
        let model = make_model();
        let source = Arc::new(GgufDataSource::open(model.file.path()).unwrap());
        let budget = Arc::new(SharedMemoryBudget::new(budget_bytes).unwrap());
        let manager = Arc::new(Mutex::new(
            WeightStreamingManager::new(WeightStreamingConfig {
                resident_capacity_bytes: capacity,
                staging_bytes: staging,
            })
            .unwrap(),
        ));
        let runtime = AsyncWeightRuntime::new(
            Arc::clone(&manager),
            Arc::clone(&budget),
            Arc::clone(&source),
            AsyncStreamingConfig {
                worker_count: workers,
                queue_capacity: queue,
            },
        )
        .unwrap();
        (model, source, budget, manager, runtime)
    }

    fn tensor(name: &str) -> WeightUnitId {
        WeightUnitId::Tensor {
            name: name.to_string(),
        }
    }

    fn close_all(budget: &SharedMemoryBudget, manager: &Mutex<WeightStreamingManager>) {
        let mut guard = budget.lock_budget().unwrap();
        manager.lock().unwrap().close(&mut guard).unwrap();
    }

    #[test]
    fn config_validation_rejects_invalid_bounds() {
        assert!(AsyncStreamingConfig {
            worker_count: 0,
            queue_capacity: 1
        }
        .validate()
        .is_err());
        assert!(AsyncStreamingConfig {
            worker_count: 65,
            queue_capacity: 1
        }
        .validate()
        .is_err());
        assert!(AsyncStreamingConfig {
            worker_count: 1,
            queue_capacity: 0
        }
        .validate()
        .is_err());
        assert!(AsyncStreamingConfig {
            worker_count: 2,
            queue_capacity: 4
        }
        .validate()
        .is_ok());
    }

    #[test]
    fn concurrent_loads_complete_and_duplicate_requests_coalesce() {
        let (_model, _source, budget, manager, runtime) = setup(8 * 1024, 1024, 64 * 1024, 2, 8);
        // Hold a worker until the duplicate is submitted so coalescing does
        // not race with an already-completed first load on a busy machine.
        runtime.set_worker_hold(true);
        let first = runtime
            .submit(tensor("blk.0.attn_q.weight"), AsyncLoadOptions::demand())
            .unwrap();
        runtime.wait_for_held_workers(1);
        let duplicate = runtime
            .submit(tensor("blk.0.attn_q.weight"), AsyncLoadOptions::demand())
            .unwrap();
        assert_eq!(first.request_id(), duplicate.request_id());
        assert!(!first.joined_existing());
        assert!(duplicate.joined_existing());
        runtime.set_worker_hold(false);
        let tickets = [
            first,
            duplicate,
            runtime
                .submit(tensor("blk.2.attn_q.weight"), AsyncLoadOptions::demand())
                .unwrap(),
            runtime
                .submit(tensor("blk.3.attn_q.weight"), AsyncLoadOptions::demand())
                .unwrap(),
            runtime
                .submit(tensor("blk.4.attn_q.weight"), AsyncLoadOptions::demand())
                .unwrap(),
        ];
        let completions: Vec<_> = tickets.iter().map(|ticket| ticket.completion()).collect();
        assert!(completions
            .iter()
            .all(|completion| completion.state == AsyncRequestState::Resident));
        assert!(completions.iter().all(|completion| !completion.hit));
        assert_eq!(completions[0].report.as_ref().unwrap().unit_bytes, 512);
        assert_eq!(completions[1].report, completions[0].report);
        assert_eq!(completions[0].total_ns, completions[1].total_ns);
        let stats = runtime.stats();
        assert_eq!(stats.submit_calls, 5);
        assert_eq!(stats.enqueued, 4);
        assert_eq!(stats.coalesced, 1);
        assert_eq!(stats.started, 4);
        assert_eq!(stats.completed, 4);
        assert_eq!(stats.completed_loads, 4);
        assert_eq!(stats.failed, 0);
        assert!(stats.peak_in_flight <= 4);
        let manager_stats = manager.lock().unwrap().stats();
        assert_eq!(manager_stats.loads, 4);
        assert_eq!(manager_stats.current_entries, 4);
        assert_eq!(manager_stats.current_bytes, 4 * 512);
        assert_eq!(manager_stats.reserved_bytes, 0);
        let snapshot = budget.snapshot().unwrap();
        let weight_bytes = snapshot
            .categories
            .iter()
            .find(|entry| entry.category == BudgetCategory::ModelWeights)
            .unwrap()
            .bytes;
        assert_eq!(weight_bytes, 4 * 512);
        let staging_bytes = snapshot
            .categories
            .iter()
            .find(|entry| entry.category == BudgetCategory::Staging)
            .unwrap()
            .bytes;
        assert!(staging_bytes > 0);
        assert!(snapshot.used_bytes <= snapshot.total_bytes);
        let report = runtime.shutdown().unwrap();
        assert!(report.shutdown_complete);
        assert_eq!(report.workers_joined, 2);
        assert!(report.staging_released_bytes >= 1024);
        assert_eq!(runtime.stats().staging_bytes_charged, 0);
        close_all(&budget, &manager);
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);
    }

    #[test]
    fn demand_supersedes_prefetch_and_queue_saturation_backpressures() {
        let (_model, _source, budget, manager, runtime) = setup(8 * 1024, 1024, 64 * 1024, 1, 2);
        runtime.set_worker_hold(true);
        let running_prefetch = runtime
            .submit(
                tensor("blk.0.attn_q.weight"),
                AsyncLoadOptions::prefetch(None),
            )
            .unwrap();
        runtime.wait_for_held_workers(1);
        assert_eq!(running_prefetch.state(), AsyncRequestState::Loading);
        let queued_prefetch_one = runtime
            .submit(
                tensor("blk.2.attn_q.weight"),
                AsyncLoadOptions::prefetch(None),
            )
            .unwrap();
        let queued_prefetch_two = runtime
            .submit(
                tensor("blk.3.attn_q.weight"),
                AsyncLoadOptions::prefetch(None),
            )
            .unwrap();
        let rejected = runtime.submit(
            tensor("blk.4.attn_q.weight"),
            AsyncLoadOptions::prefetch(None),
        );
        assert!(matches!(
            rejected,
            Err(WeightStreamingError::Backpressure(_))
        ));
        assert_eq!(runtime.stats().queue_rejected, 1);
        let demand = runtime
            .submit(tensor("blk.5.attn_q.weight"), AsyncLoadOptions::demand())
            .unwrap();
        assert_eq!(
            queued_prefetch_one.completion().state,
            AsyncRequestState::Cancelled
        );
        assert_eq!(
            queued_prefetch_two.completion().state,
            AsyncRequestState::Cancelled
        );
        runtime.set_worker_hold(false);
        let demand_completion = demand.completion();
        assert_eq!(demand_completion.state, AsyncRequestState::Resident);
        let running_completion = running_prefetch.completion();
        assert_eq!(running_completion.state, AsyncRequestState::Cancelled);
        let stats = runtime.stats();
        assert_eq!(stats.queue_rejected, 1);
        assert!(stats.prefetch_superseded >= 3);
        assert!(stats.cancelled_queued >= 2);
        assert!(stats.cancelled_running >= 1);
        assert_eq!(stats.completed_loads, 1);
        assert!(stats.bytes_discarded >= 512);
        assert_eq!(manager.lock().unwrap().stats().reserved_bytes, 0);
        let shutdown = runtime.shutdown().unwrap();
        assert_eq!(shutdown.workers_joined, 1);
        assert_eq!(shutdown.staging_released_bytes, 1024);
        close_all(&budget, &manager);
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);
    }

    #[test]
    fn cancellation_removes_queued_and_stops_running_requests() {
        let (_model, _source, budget, manager, runtime) = setup(8 * 1024, 1024, 64 * 1024, 1, 4);
        runtime.set_worker_hold(true);
        let running = runtime
            .submit(tensor("blk.0.attn_q.weight"), AsyncLoadOptions::demand())
            .unwrap();
        runtime.wait_for_held_workers(1);
        assert_eq!(running.state(), AsyncRequestState::Loading);
        let queued = runtime
            .submit(tensor("blk.2.attn_q.weight"), AsyncLoadOptions::demand())
            .unwrap();
        assert_eq!(queued.state(), AsyncRequestState::Queued);
        assert!(queued.cancel());
        assert_eq!(queued.state(), AsyncRequestState::Cancelled);
        assert!(queued.try_completion().is_some());
        assert!(running.cancel());
        runtime.set_worker_hold(false);
        let completion = running.completion();
        assert_eq!(completion.state, AsyncRequestState::Cancelled);
        assert!(matches!(
            running.wait(),
            Err(WeightStreamingError::Cancelled(_))
        ));
        let stats = runtime.stats();
        assert_eq!(stats.cancelled_queued, 1);
        assert_eq!(stats.cancelled_running, 1);
        assert_eq!(stats.completed_loads, 0);
        let next = runtime
            .submit(tensor("blk.3.attn_q.weight"), AsyncLoadOptions::demand())
            .unwrap();
        assert_eq!(next.completion().state, AsyncRequestState::Resident);
        runtime.shutdown().unwrap();
        close_all(&budget, &manager);
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);
    }

    #[test]
    fn shutdown_with_pending_work_cancels_and_joins_cleanly() {
        let (_model, _source, budget, manager, runtime) = setup(8 * 1024, 1024, 64 * 1024, 2, 4);
        runtime.set_worker_hold(true);
        let mut tickets = Vec::new();
        for name in [
            "blk.0.attn_q.weight",
            "blk.2.attn_q.weight",
            "blk.3.attn_q.weight",
            "blk.4.attn_q.weight",
        ] {
            tickets.push(
                runtime
                    .submit(tensor(name), AsyncLoadOptions::prefetch(None))
                    .unwrap(),
            );
        }
        runtime.wait_for_held_workers(2);
        let waiting_ticket = tickets[0].clone();
        let waiter = thread::spawn(move || waiting_ticket.wait());
        let report = runtime.shutdown().unwrap();
        assert_eq!(report.workers_joined, 2);
        assert_eq!(report.queued_cancelled, 2);
        assert_eq!(report.running_cancellation_requested, 2);
        assert_eq!(report.remaining_in_flight, 0);
        assert_eq!(report.staging_released_bytes, 2 * 1024);
        assert!(report.worker_panics == 0);
        assert!(matches!(
            waiter.join().unwrap(),
            Err(WeightStreamingError::Cancelled(_))
        ));
        for ticket in &tickets {
            assert_eq!(ticket.completion().state, AsyncRequestState::Cancelled);
        }
        let repeated = runtime.shutdown().unwrap();
        assert!(repeated.repeated);
        assert_eq!(repeated.workers_joined, 0);
        assert_eq!(manager.lock().unwrap().stats().reserved_bytes, 0);
        assert!(matches!(
            runtime.submit(tensor("blk.5.attn_q.weight"), AsyncLoadOptions::demand()),
            Err(WeightStreamingError::AsyncShutdown(_))
        ));
        close_all(&budget, &manager);
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);
    }

    #[test]
    fn pinned_async_load_is_protected_and_budget_exhaustion_is_clean() {
        let (_model, _source, budget, manager, runtime) = setup(512, 512, 8 * 1024, 1, 4);
        let pinned = runtime
            .submit(
                tensor("blk.0.attn_q.weight"),
                AsyncLoadOptions {
                    priority: LoadPriority::Demand,
                    pin_on_publish: true,
                    admission_limit: None,
                },
            )
            .unwrap();
        assert_eq!(pinned.completion().state, AsyncRequestState::Resident);
        let unit = tensor("blk.0.attn_q.weight");
        assert_eq!(manager.lock().unwrap().pin_count(&unit), Some(1));
        let blocked = runtime
            .submit(tensor("blk.2.attn_q.weight"), AsyncLoadOptions::demand())
            .unwrap();
        let blocked_completion = blocked.completion();
        assert_eq!(blocked_completion.state, AsyncRequestState::Failed);
        assert!(blocked_completion
            .error
            .as_deref()
            .is_some_and(
                |error| error.contains("capacity exhausted") || error.contains("insufficient")
            ));
        assert!(manager.lock().unwrap().is_resident(&unit));
        assert_eq!(manager.lock().unwrap().stats().reserved_bytes, 0);
        {
            let mut mgr = manager.lock().unwrap();
            mgr.unpin(&unit).unwrap();
        }
        let next = runtime
            .submit(tensor("blk.2.attn_q.weight"), AsyncLoadOptions::demand())
            .unwrap();
        assert_eq!(next.completion().state, AsyncRequestState::Resident);
        assert!(!manager.lock().unwrap().is_resident(&unit));
        runtime.shutdown().unwrap();
        close_all(&budget, &manager);
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);

        // Budget exhaustion: staging buffer leaves insufficient room for unit.
        let (_model2, _source2, budget2, manager2, runtime2) = setup(512, 512, 900, 1, 2);
        let failed = runtime2
            .submit(tensor("blk.0.attn_q.weight"), AsyncLoadOptions::demand())
            .unwrap();
        assert_eq!(failed.completion().state, AsyncRequestState::Failed);
        assert_eq!(manager2.lock().unwrap().stats().reserved_bytes, 0);
        runtime2.shutdown().unwrap();
        close_all(&budget2, &manager2);
        assert_eq!(budget2.snapshot().unwrap().used_bytes, 0);
    }

    #[test]
    fn read_failure_releases_reservation_and_worker_panic_is_contained() {
        let model = make_model();
        let source = Arc::new(GgufDataSource::open(model.file.path()).unwrap());
        let budget = Arc::new(SharedMemoryBudget::new(64 * 1024).unwrap());
        let manager = Arc::new(Mutex::new(
            WeightStreamingManager::new(WeightStreamingConfig {
                resident_capacity_bytes: 8 * 1024,
                staging_bytes: 1024,
            })
            .unwrap(),
        ));
        let runtime = AsyncWeightRuntime::new(
            Arc::clone(&manager),
            Arc::clone(&budget),
            Arc::clone(&source),
            AsyncStreamingConfig {
                worker_count: 1,
                queue_capacity: 4,
            },
        )
        .unwrap();
        runtime.inject_panic_on_next_job();
        let panicked = runtime
            .submit(tensor("blk.0.attn_q.weight"), AsyncLoadOptions::demand())
            .unwrap();
        let panic_completion = panicked.completion();
        assert_eq!(panic_completion.state, AsyncRequestState::Failed);
        assert!(panic_completion
            .error
            .as_deref()
            .is_some_and(|error| error.contains("worker panicked")));
        assert_eq!(runtime.stats().worker_panics, 1);
        let after_panic = runtime
            .submit(tensor("blk.2.attn_q.weight"), AsyncLoadOptions::demand())
            .unwrap();
        assert_eq!(after_panic.completion().state, AsyncRequestState::Resident);
        runtime.shutdown().unwrap();
        close_all(&budget, &manager);
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);

        // Read failure: truncate past the 64 KiB fingerprint window but before
        // layer 7's tensor.
        let data_start = source.model().data_start_offset;
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(model.file.path())
            .unwrap();
        file.set_len(data_start + 70 * 1024 + 100).unwrap();
        drop(file);
        // Reopen the truncated file so the data source validates against the
        // actual truncated size while the fingerprint prefix stays intact.
        let truncated_source = Arc::new(GgufDataSource::open(model.file.path()).unwrap());
        let truncated_budget = Arc::new(SharedMemoryBudget::new(64 * 1024).unwrap());
        let truncated_manager = Arc::new(Mutex::new(
            WeightStreamingManager::new(WeightStreamingConfig {
                resident_capacity_bytes: 8 * 1024,
                staging_bytes: 1024,
            })
            .unwrap(),
        ));
        let truncated_runtime = AsyncWeightRuntime::new(
            Arc::clone(&truncated_manager),
            Arc::clone(&truncated_budget),
            Arc::clone(&truncated_source),
            AsyncStreamingConfig {
                worker_count: 1,
                queue_capacity: 4,
            },
        )
        .unwrap();
        let failed = truncated_runtime
            .submit(tensor("blk.7.attn_q.weight"), AsyncLoadOptions::demand())
            .unwrap();
        let failed_completion = failed.completion();
        assert_eq!(failed_completion.state, AsyncRequestState::Failed);
        let manager_stats = truncated_manager.lock().unwrap().stats();
        assert_eq!(manager_stats.reserved_bytes, 0);
        assert_eq!(manager_stats.current_entries, 0);
        assert_eq!(manager_stats.current_bytes, 0);
        let stats = truncated_runtime.stats();
        assert_eq!(stats.failed, 1);
        assert!(stats.bytes_discarded >= 512);
        truncated_runtime.shutdown().unwrap();
        assert_eq!(truncated_budget.snapshot().unwrap().used_bytes, 0);
    }

    #[test]
    fn expert_unit_async_load_uses_same_cache_and_budget() {
        let (_model, _source, budget, manager, runtime) = setup(8 * 1024, 1024, 64 * 1024, 2, 4);
        let expert = WeightUnitId::Expert {
            layer: 1,
            expert: 2,
        };
        let ticket = runtime
            .submit(expert.clone(), AsyncLoadOptions::demand())
            .unwrap();
        let completion = ticket.completion();
        assert_eq!(completion.state, AsyncRequestState::Resident);
        assert_eq!(completion.report.as_ref().unwrap().unit_bytes, 32);
        assert_eq!(completion.report.as_ref().unwrap().segments, 2);
        assert!(manager.lock().unwrap().is_resident(&expert));
        let snapshot = budget.snapshot().unwrap();
        let expert_bytes = snapshot
            .categories
            .iter()
            .find(|entry| entry.category == BudgetCategory::Experts)
            .unwrap()
            .bytes;
        assert_eq!(expert_bytes, 32);
        runtime.shutdown().unwrap();
        close_all(&budget, &manager);
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);
    }
}
