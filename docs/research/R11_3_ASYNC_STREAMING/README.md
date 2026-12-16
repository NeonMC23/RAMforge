# R11.3 — Asynchronous Weight & Expert Streaming Pipeline

R11.3 turns the bounded synchronous streaming and expert cache from R11.0/R11.2
into a concurrent, prioritized, cancellable storage-to-host pipeline. All cache
state, resident tensors, staging buffers and accounting remain in the existing
`WeightStreamingManager`/`ExpertCacheManager`/`MemoryBudget` path; no parallel
cache or second memory ledger was introduced.

This is a host-RAM streaming milestone. It does not implement GPU/VRAM
transfers, compute overlap, live graph binding or model inference.

## 1. Audit findings (baseline `8351371`)

1. **Synchronous cache-state lock across I/O.** `ExpertCacheManager` held its
   state mutex and `WeightStreamingManager` held the cache/budget for the full
   read in `begin_expert_window`/`prefetch`. Any concurrent request or cache
   metadata query waited for disk reads to finish.
2. **Per-shard file mutex across read syscall.** `GgufDataSource` used one
   `Mutex<FileState>` per shard and held it while `read_exact` ran. Even with
   multiple worker threads, reads against the same GGUF file serialized on that
   mutex.
3. **Single reusable staging buffer.** R11.0/R11.2 had one synchronous staging
   buffer; concurrent workers need independent bounded buffers with exclusive
   ownership.
4. **No in-flight request registry.** Repeated concurrent requests for the same
   unit would duplicate reads or serialize behind the cache lock; no request
   identity/state/lifecycle or completion coalescing existed.
5. **Coarse cancellation.** Prefetch cancellation was checked between
   candidates only; there was no queued/running request cancellation, queue
   backpressure or worker shutdown/join contract.
6. **Allocation/accounting bottleneck.** The synchronous path charged and
   allocated destination buffers immediately before reading while holding the
   caller lock; async workers need reservation-before-read with explicit
   rollback and publish/abort ownership.

## 2. Implemented architecture

### 2.1 Lock-free positional storage reads (`ramforge-core/src/datasource.rs`)

- Added an independent positional `File` handle per `GgufDataSource` shard.
- Added `read_tensor_range_into_positional` and
  `read_coalesced_tensor_range_into_positional` using Unix `pread`
  (`FileExt::read_at`) with short-read/EINTR handling and the same validation,
  coalescing and IO profiling semantics as the existing cursor methods.
- Weight streaming (sync and async) uses the positional read path. Existing
  cursor-based datasource APIs remain intact for backward compatibility and
  profiling tests.
- **Effect:** concurrent workers issue independent storage reads without holding
  the shard file mutex; non-Unix builds retain the serialized fallback.

### 2.2 Bounded async runtime (`ramforge-runtime/src/async_streaming.rs`)

`AsyncWeightRuntime` is a small fixed worker pool, not a general executor:

- **Configuration:** `worker_count` (1..=64), `queue_capacity` (1..=65536);
  each worker lazily owns one reusable staging buffer of the manager's
  `staging_bytes`, charged to the shared budget under a `:staging:async:`
  charge name.
- **Request identity and states:** `request_id`, `WeightUnitId`,
  `LoadPriority::{Demand, Prefetch}`, `AsyncRequestState::{Queued, Loading,
  Resident, Failed, Cancelled}`, per-request completion record with queue,
  load and total latency.
- **Non-blocking submission:** `submit` resolves metadata, checks resident hit
  under brief locks, coalesces duplicate in-flight requests and enqueues work
  without waiting for storage I/O.
- **Duplicate coalescing/shared completion:** `in_flight: HashMap<WeightUnitId,
  Arc<RequestEntry>>`; duplicate requests get a cloned ticket joined to the
  same request/completion (`joined_existing=true`). Demand joining a prefetch
  upgrades its priority and removes the speculative admission cap; pinned
  window requests account one pin per successful request.
- **Priorities and determinism:** workers select lowest `(priority rank,
  request_id)`; Demand rank 0, Prefetch rank 1. A new demand request:
  - cancels queued speculative work if the queue is full to make room;
  - cancels running speculative work only when all worker slots are occupied,
    so demand is not blocked by prefetch;
  - leaves prefetch running when a free worker exists (enabling concurrent
    demand/prefetch execution).
- **Queued cancellation:** `cancel` removes a queued request immediately, marks
  it `Cancelled`, notifies waiters and releases its scheduling slot.
- **Running cancellation:** sets the atomic cancel token; workers check before
  reservation, before each read range/member/copy, and before publish. A
  cancelled reservation is aborted: destination buffers are dropped and budget
  charges/reservations are released. Bytes discarded are accounted.
- **Reservation/publish protocol:** workers perform a short
  `scheduler -> shared budget -> WeightStreamingManager` critical section to
  reserve destination buffers and budget charges (`reserved_bytes` included in
  capacity checks), release all locks, read with reusable worker staging, then
  briefly reacquire the same order to publish atomically (including pins) or
  abort. Disk I/O holds no cache, budget or scheduler lock.
- **Backpressure:** `Backpressure` when the queue is full; reservation failure
  on capacity/budget for speculative requests skips without evicting;
  demand requests may evict unpinned LRU residents. Cache capacity and
  `MemoryBudget` can never be exceeded because reservations are counted.
- **Shutdown:** sets shutdown, cancels queued requests, marks running requests
  for cancellation, joins every worker, fails any unrecovered in-flight entry,
  drops worker staging buffers and releases their budget charges. Repeated
  shutdown is idempotent and returns `repeated=true`; submitting after
  shutdown returns `AsyncShutdown`.
- **Worker panic containment:** per-job `catch_unwind` plus a read-phase panic
  catch that aborts the reservation and marks the ticket `Failed`; the worker
  continues serving other requests. `worker_panics` is observable.

### 2.3 WeightStreamingManager integration (`weight_streaming.rs`)

- Added reservation state (`reserved_units`, `reserved_bytes`) on the existing
  manager; no second cache.
- `reserve_async_unit`: handles resident hits, duplicate reservation conflict,
  capacity/budget checks including other reservations, LRU eviction only for
  demand (`admission_limit=None`), speculative admission cap (no eviction),
  destination charge allocation and buffer allocation before read.
- `publish_async_reserved`: verifies reservation/charges/buffer layout,
  publishes resident segments atomically, updates existing stats, applies
  counted pins for expert windows and returns the normal `WeightLoadReport`.
- `abort_async_reserved`: validates charge accounting, drops buffers before
  releasing charges, decrements `reserved_bytes`, never leaves a partial
  resident entry.
- `close` refuses if async reservations remain; the runtime shutdown path
  drains them before manager close.
- `read_plan_into_buffers` and `allocate_unit_buffers` are shared by sync and
  async paths; R11.0 sync behavior and tests remain intact.

### 2.4 ExpertCacheManager async integration (`expert_cache.rs`)

- `ExpertCacheManager` now shares `Arc<Mutex<WeightStreamingManager>>` and an
  optional `Arc<AsyncWeightRuntime>` created by `new_async(model, config,
  async_config, shared_budget, source)`. Sync constructors still work without
  a runtime.
- Shared budget/manager locks remain the authority; sync methods and worker
  reservation/publish use a consistent `scheduler -> budget -> manager` /
  state ordering with no disk I/O under locks.
- **Async demand:**
  - `submit_expert_async(layer, expert, priority)` non-blocking ticket;
  - `ensure_expert_async` waits and updates expert demand/prefetch accounting;
  - `begin_expert_window_async_detailed` submits all selected experts as demand
    with `pin_on_publish=true`, waits outside the state lock, verifies
    residency, mirrors pin references in the expert window map and publishes
    an active window atomically. Failures/cancellation cancel peers, release
    any applied pins, roll back newly loaded units and increment rollback
    counters. `begin_expert_window_async` returns the existing
    `ExpertWindowToken`; `complete_expert_window`/`cancel_expert_window` work
    unchanged.
- **Async prefetch:**
  - `submit_prefetch_async(future_hints)` plans candidates from the existing
    policies (`DemandOnly`, `RecentReuse`, `Frequency`, `Lookahead`), enforces
    unit/byte/speculation-cap bounds and submits to the async runtime with
    `LoadPriority::Prefetch` and the speculative admission cap. Lookahead still
    requires explicit future hints and invents no identities.
  - `finish_prefetch_async_detailed` waits for tickets, updates loaded/useful/
    wasted/pending/skipped/cancelled/failed prefetch stats and returns
    completions; `prefetch_async` is the convenience submit+finish path.
  - `AsyncPrefetchSubmission::cancel_all()` cancels queued/running work.
  - Demand requests can supersede speculative requests; prefetched work used by
    a later demand window is marked useful; eviction/close marks unused
    prefetched bytes wasted.
- **Shutdown:** `close` calls runtime shutdown before taking cache/budget
  locks, releases active window pins/cache/staging charges and returns the
  async shutdown report inside `ExpertCacheCloseReport.async_shutdown`.
  `Drop` calls runtime shutdown.

### 2.5 Buffer ownership and truthfulness

- Each worker owns its reusable staging `Vec<u8>` exclusively; it is never
  shared while in use. Staging capacity is bounded by
  `workers * staging_bytes`, charged to `MemoryBudget` as `Staging`, and
  released on worker exit.
- Resident destination buffers are allocated and budget-charged during
  reservation; ownership transfers to the cache only on publish. On abort,
  buffers are dropped before charges are released.
- `cache_before_close` / `snapshot` expose resident segments and peak/current
  budget usage. No device buffer, GPU transfer or compute overlap exists.

### 2.6 CLI and observability

New commands:

```bash
ramforge io weights-async MODEL --ram 512MiB --cache 256MiB --staging 64MiB \
  --requests layer:0,layer:1 [--workers 2 --queue-capacity 8] \
  --mode sequential|concurrent --json

ramforge moe async-bench MODEL --scenario SCENARIO \
  --ram 256MiB --cache 64MiB --staging 8MiB --workers 2 --queue-capacity 8 \
  [--policy demand-only|recent-reuse|frequency|lookahead --lookahead 1 \
   --max-prefetch-units 2 --max-prefetch-bytes 16MiB] \
  [--tokens 8 --layers 1 --experts-per-window 2 --seed 1 \
   --duplicate-requests 4 --burst-requests 16 --cancel-after-windows N] --json
```

Scenarios: `sequential-demand`, `concurrent-independent`, `duplicate-requests`,
`high-churn`, `repeated-reuse`, `demand-during-prefetch`, `queue-saturation`,
`cancellation`, `failure`, `shutdown-pending`.

JSON reports expose worker/queue config, request summaries, queue/load/total
latency distributions (count/min/median/p95/max/mean), dedup summary, async
stats (submitted/enqueued/coalesced/immediate hits/started/completed/failed/
cancelled queued/running/queue rejected/priority upgrades/prefetch superseded/
worker panics/bytes loaded/discarded/peak queue/in-flight/running/staging),
shutdown report, storage interface/process-IO deltas, budget before/after close,
cache snapshot and prefetch useful/wasted stats.

## 3. Reproducible validation evidence

Raw JSON is in [`results/`](results/). All benchmarks used existing local
models; no downloads. These are trace-driven/scripted storage-to-host benchmarks,
**not inference benchmarks**.

### 3.1 Qwen2.5-1.5B Q4_0 weight regression (`io weights` vs `io weights-async`)

Requests: `layer:0,1,2,3,0`; 256 MiB cache, 64 MiB staging per worker; 2 workers,
queue 8; 4 unique layers loaded + 1 cache hit, 105,365,504 bytes in all runs.

| Run | Wall | Queue wait median/p95 | Load median/p95 | Total median/p95 | Dedup/hits | Peak budget |
|---|---:|---|---|---|---|---|
| Sync `io weights` | not recorded | n/a | n/a | n/a | 1 hit, 4 loads; 0 evictions | 172,474,368 B |
| Async sequential | 361.69 ms | 0.04/0.10 ms | 88.38/92.55 ms | 88.41/92.59 ms | 1 hit, 4 loads | 239,583,232 B |
| Async concurrent | 352.64 ms | 85.77/87.47 ms | 170.17/174.88 ms | 177.52/260.59 ms | 1 immediate hit, 4 loads; 2 workers active | 239,583,232 B |

All runs read the same 105,365,504 file-interface bytes and ended at 0 budget
usage. Process `/proc/self/io` deltas were 0 for the warm async re-runs; page
cache was not dropped. The concurrent run's raw wall time is only modestly lower
in this debug build/noisy warm-order comparison; it is not a throughput claim.
Its latency split shows both workers overlapping independent reads.

### 3.2 DeepSeek-Coder-V2-Lite scenarios

All runs used real DeepSeek expert slices (6,307,840 B per layer-1 expert).
Storage interface bytes equal logical tensor bytes unless noted.

| Scenario | Windows / requests | Wall | Queue wait med/p95 | Load med/p95 | Key behavior |
|---|---:|---:|---|---|---|
| Sync R11.2 trace (`seed=7`, 6 tokens, layer 1, 2 experts) | 6 / 12 | 241.17 ms | n/a | n/a | 3 hits, 9 misses, 56,770,560 B loaded, 0 evictions; process storage delta 57,208,832 B (first run) |
| Async sequential-demand (same trace) | 6 / 12 | 214.23 ms | 0.03/26.75 ms | 23.79/48.76 ms | 3 hits, 9 misses, 56,770,560 B; process delta 0 (warm); budget after close 0 |
| Async concurrent-independent (1 window, 4 experts) | 1 / 4 | 88.74 ms | 42.50/42.76 ms | 42.83/43.37 ms | peak_running=2, peak_in_flight=4, 2 staging buffers, 25,231,360 B loaded; process delta 12,673,024 B |
| Async duplicate-requests (6 identical requests) | 0 / 6 | 24.01 ms | 0.03/0.03 ms | 23.93/23.93 ms | 1 enqueued, 5 coalesced (8,333 bps), 1 load of 6,307,840 B, 5 joined tickets |
| Async high-churn (`seed=11`, 6 tokens, 2 experts) | 6 / 12 | 304.85 ms | 0.04/23.16 ms | 43.93/52.64 ms | 0 hits, 12 loads, 75,694,080 B, 2 evictions; process delta 63,152,128 B; 2 workers peak |
| Async repeated-reuse + lookahead (`seed=7`, 12 tokens) | 12 / 24 | 110.59 ms | 0.00/0.11 ms | 0.00/28.59 ms | 91.67% hits; lookahead loaded 2 units/12,615,680 B, both useful, 0 wasted |
| Async demand-during-prefetch (`seed=9`, 6 tokens, lookahead) | 6 / 12 demand + prefetch | 420.73 ms | 19.92/40.62 ms | 25.92/41.55 ms | 8 running prefetch cancelled/superseded, 50,462,720 B discarded; all 6 demand windows completed; 1 demand eviction; process delta 61,210,624 B |
| Async queue saturation (workers 1, queue 2, burst 12) | 0 / 12 | 64.76 ms | 21.55/23.18 ms | 21.55/21.69 ms | 3 enqueued, 9 queue_rejected Backpressure, peak queue 2, 18,923,520 B loaded |
| Async cancellation (workers 1, queue 2, burst 12) | 0 / 12 | 22.34 ms | 0.17/21.48 ms | 0.00/22.16 ms | 2 queued + 1 running cancelled, 9 queue_rejected, 6,307,840 B discarded, budget after close 0 |
| Async failure (cache 1 MiB < 6.02 MiB expert) | 0 / 1 | 0.09 ms | 0.03/0.03 ms | 0.02/0.02 ms | 1 failed ticket, 0 reservation/staging/bytes leaked; budget after close 0 |
| Async shutdown-pending (workers 1, queue 2, burst 12) | 0 / 12 | 23.11 ms | 21.74/21.78 ms | 0.00/22.67 ms | shutdown joined 1 worker, queued_cancelled 2, running_cancellation_requested 1, remaining_in_flight 0, staging_released 8,388,608 B, budget after close 0 |

Full latency distributions, samples, dedup, storage and prefetch fields are in
the corresponding JSON files under `results/`. Every completed run showed
`budget_after_close.used_bytes == 0`, `shutdown_complete == true`,
`remaining_in_flight == 0` and `worker_panics == 0`; all runs respected their
configured budget peaks (for example concurrent 40.06 MiB / 256 MiB, high-churn
76.16 MiB / 256 MiB, demand-during-prefetch 76.16 MiB / 256 MiB).

### 3.3 Qwen3.8-177B IQ2_M selective async expert read

`tokens=4`, layers `0,47`, 2 experts/window, 32 MiB cache, 4 MiB staging per
worker, 2 workers, lookahead 1 (8 windows total):

- 8/8 windows, 16 demand requests, 11 hits (68.75%), 5 misses;
- 9,856,000 B demand bytes loaded; lookahead loaded 11 units / 21,683,200 B,
  all 11 useful, 0 wasted; 3 capacity skips;
- peak queue 2, peak in-flight 2, peak running 2, peak staging buffers 2
  (8,388,608 B), 14 staging buffer reuses;
- 30 submitted tickets: 19 unique enqueued, 11 immediate hits, 0 failed;
- storage interface 31,539,200 B; process `/proc/self/io` delta 34,447,360 B
  (process-wide; slightly higher than interface bytes due process IO accounting);
- difficulty: `qwen4exp` execution remains unsupported; this is metadata/real
  expert-slice reading only.

### 3.4 Reliability/correctness tests

- `async_streaming` (8 tests): worker/queue validation, concurrent independent
  loads, duplicate coalescing, demand superseding prefetch/queue pressure,
  queued/running cancellation, shutdown with pending work + repeated shutdown,
  pinned async load protection, budget exhaustion, read failure + reservation
  cleanup, injected worker panic containment, expert unit loading through same
  cache/budget.
- `expert_cache` (17 tests, including 4 async integration tests): async window
  load/pin/complete/cancel cleanup, async window failure rollback, async
  lookahead prefetch useful/backpressure, four-thread concurrent windows;
  all R11.2 sync tests still pass.
- `ramforge-core` datasource (17 tests): positional read byte parity and buffer
  reuse, four-thread concurrent positional reads, plus all cursor/profile tests.
- `async_bench` (2 tests): latency percentiles and scenario parsing.
- **Full workspace test result:** 1,181 passed / 0 failed / 90 ignored
  (`cargo test --workspace`).

## 4. Working vs limitations

**Fully implemented / validated**

- Bounded async worker pool and priority queue with non-blocking submission,
  explicit request states/identity, duplicate coalescing/shared completion,
  queue/running cancellation, backpressure, deterministic scheduling, clean
  shutdown/join and worker-panic containment.
- Reservation-before-read, atomic publish/abort, budget/capacity enforcement
  under concurrency, reusable per-worker staging buffers and charged staging
  release.
- Lock-free positional (`pread`) storage reads; disk I/O outside cache, budget
  and scheduler locks.
- Async expert demand loading, async expert windows with pin/finalization and
  rollback, async prefetch policies with useful/wasted/cancelled/backpressure
  stats, async trace/scenario benchmarks and CLI observability.

**Trace-driven / scripted only**

- All benchmark scenarios are deterministic synthetic traces or scripted
  runtime scenarios; they are not model inference or live routing. Lookahead
  uses trace-supplied future identities.
- `demand-during-prefetch` is a scripted overlap scenario, not native decode
  scheduling.

**Metadata-only / real reads only**

- 177B `qwen4exp` selective expert reads are real GGUF/shard reads; execution
  remains blocked.

**Storage evidence distinction**

- `storage_interface_bytes_read` is exact bytes requested through
  `GgufDataSource`. Process `storage_read_bytes` is an optional `/proc/self/io`
  `read_bytes` delta; it was nonzero on cold/partially-cached runs and zero on
  warm page-cache runs. OS page cache was never dropped, so no run claims cold
  raw-SSD throughput. Wall/latency values include debug-build, filesystem and
  page-cache effects and are not performance guarantees.

**Remaining limitations / blockers**

- Host RAM only. No GPU/VRAM expert/weight transfer, compute overlap, live
  graph binding or ForgeCore execution callbacks; see
  [`FORGECORE_ASYNC_STREAMING_CONTRACT.md`](FORGECORE_ASYNC_STREAMING_CONTRACT.md).
- Synchronous R11.0/R11.2 APIs remain synchronous when called directly; only
  the async runtime/cache paths release locks during I/O.
- Cache/budget/scheduler locks are still held for short reservation and publish
  sections (including destination allocation/eviction), not during disk reads.
- Demand supersedes speculative work conservatively when queue/workers are
  saturated; queued/running speculative work can be cancelled as a unit.
- `AsyncWeightRuntime` is fixed-size; no dynamic worker scaling or async
  storage cancellation mid-syscall (cancellation lands at range/member/publish
  boundaries). Worker panic inside a poisoned lock is not recoverable; per-job
  panics outside locked sections are contained and tested.
- `SharedMemoryBudget` remains host accounting; device memory is out of scope.

## 5. Recommended next mission

**R11.4 — forgeCORE async completion boundary + static selected-expert
placement**: implement the minimal native/forgeCORE contract that accepts a
completed, pinned host `ResidentWeightUnit` window at a layer boundary (with
lifetime/release, error/cancel rollback and truthful assignment/residency
observation) and static per-tensor expert placement. This would let a real
DeepSeek decode consume the async pipeline safely; only after that should
device transfer overlap or dynamic expert movement be attempted.
