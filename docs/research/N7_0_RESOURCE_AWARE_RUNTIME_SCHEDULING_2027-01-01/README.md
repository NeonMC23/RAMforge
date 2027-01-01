# N7.0 — Resource-Aware Runtime Scheduling

**Date:** 2027-01-01  
**Status:** **Implemented (source-only), validation NOT EXECUTED.** Per the
N7.0 mission restriction, no build, `cargo check`, Clippy, unit test,
integration test, fixture, JSON-lines harness, benchmark, model, GPU or
hardware validation command was run. This report describes the implemented
source and added unexecuted regression tests; it does not claim compilation,
validation, hardware readiness or performance results.

**Starting public state (verified before changes):** the expected public HEAD
`341734782378278c8f476b5b3f6e7af53e4084e2` was an ancestor of the actual
GitHub `main`; GitHub `main` was `8b60d1498422b4fad392b5553f3d28acd7b4d707`,
ahead by two concurrently published commits (`d4430f3507cc2a0b5f1ac6b616bb90909f73e662`
and `8b60d1498422b4fad392b5553f3d28acd7b4d707`). The local canonical worktree
was clean at `3417347`; local `main` was fast-forwarded (`git merge --ff-only`)
to `8b60d149` without rewriting history, preserving both concurrent commits.
ForgeCORE pin remains `2be18b38a3416c02d064f03235defc17a16af0b1`; native
upstream `b13531` / 16-patch / 30-file manifest and CUDA artifact are
unchanged. No forgeCORE source, native patch, canonical native tree, Studio or
replay patch was modified.

**Implementation commit:** `bd13ef91ca4e4531fb990243dfded7ec9a542ec7`
(`feat(runtime): add resource-aware request scheduling`). Documentation and
report commit is the commit introducing this file.

**Tracking:** RAMforge issue [#66](https://github.com/NeonMC23/RAMforge/issues/66)
(open, Project #6 item `PVTI_lAHOBCifs84BwXpczhXET6E`, Status **Review** because
validation is not executed); no new forgeCORE issue/handoff is required for
this milestone: N7.0 consumes existing RAMforge resource observations and
forgeCORE-owned native facts without asking forgeCORE for a new capability.

## 1. Problem and smallest sound model

The N5.0 `RequestScheduler` (`crates/ramforge-runtime/src/request_scheduler.rs`)
owned a bounded queue, FIFO/fair-share ordering, deadlines, cancellation and
request lifetime, but admission considered only `max_queue` and static request
shape. Resource availability was enforced later inside
`generate_bounded`/`ExecutionSession` guards, after a request had already been
queued and selected. Concurrent submissions could all be admitted against the
same availability snapshot, and admission/scheduling diagnostics did not
explain resource decisions.

N7.0 extends that same scheduler rather than adding a parallel scheduler or a
second physical resource ledger:

- **Single source of reservation truth:** each `ScheduledRequestRecord` owns
  exactly one `ScheduledRequestResource`: its request resource demand, a
  reservation lifecycle state, acquisition/release timestamps, the observation
  timestamp used, the last explanatory decision and release reason. All
  outstanding totals, peaks-at-decision and resource summaries are derived by
  iterating request records. There is no separate stored total, queue or
  retirement ledger.
- **Existing runtime authorities only:** host availability comes from the
  existing generation resource snapshot (`/proc/meminfo` `MemAvailable` plus
  existing process anonymous/file-backed observations); the bounded-CPU
  policy's existing host stop floor and effective anonymous cap are reused;
  device availability is derived from existing GPU execution admission,
  observed native residency and existing `DeviceMemoryBudget` ledgers
  (`CudaPagedKvManager` and `CudaDynamicExpertBridge`); session budgets and
  per-request guards remain authoritative and unchanged.
- **Request envelope, not fabricated allocation:** a request's demand is
  derived from existing `GenerationResourceLimits` (`max_anonymous_growth_bytes`,
  absolute `max_anonymous_bytes` minus observed usage, file-backed
  equivalents, and `min_host_available_bytes`) plus effective bounded-CPU
  limits. When no byte-growth/absolute envelope is declared, zero bytes are
  reserved and only the runtime guard floor applies; no hidden per-token
  coefficient or model-specific estimate is invented. An absolute cap whose
  current usage is unknown is reserved in full rather than treated as zero.
  `device_bytes` is supported as a generic demand dimension and fails closed
  without a device observation; the current single-context service derives 0
  per-request device bytes because requests reuse the admitted
  model/context/expert budgets rather than allocating per-request device
  storage.
- **Domain separation:** host and device bytes use separate observations,
  demands, totals and checks. Bytes are never transferred between domains,
  and reserved device demand does not claim native model/context/compute bytes
  are included in RAMforge's device ledger. Native allocation and completion
  facts remain forgeCORE-owned.

## 2. Admission, observation freshness and reservation behavior

### 2.1 Resource policy and atomic transition

`RequestSchedulerConfig` gains additive `resource:
RequestSchedulerResourcePolicy` (`enabled` default true,
`allow_deferred_admission` default true, `max_observation_age_ms` default
5000, validated >0). The legacy `submit_at`/`select_next` API remains the
resource-unaware compatibility path used by existing N5 callers/tests.

The integrated path is `submit_at_with_resources(now_ms, ..., observation,
demand)` and `select_next_with_resources(now_ms, observation)`:

- Request validation, queue-capacity check, resource fit evaluation,
  reservation grant/queue state and record insertion happen in one
  `&mut RequestScheduler` transition. Two submissions cannot both claim the
  same free bytes from one observation; the second sees the first request's
  derived outstanding reservation and is deferred/rejected. The scheduler is
  single-owner and not moved across threads.
- Observations carry schema/domain validation, observed host/device
  available/capacity/used/floor bytes, source notes and an observation
  timestamp. An observation older than `max_observation_age_ms`, a future
  timestamp, malformed schema/domain, `available > capacity`, or missing host
  availability fails closed. Stale observations are counted and never grant a
  reservation.
- At admission and selection, required host bytes are checked against
  `available - max(service floor, outstanding request floors, request floor)`
  after outstanding reservations. Device bytes are checked analogously when
  non-zero. A request known to exceed total capacity (request envelope + floor
  > observed capacity) is rejected immediately as
  `ResourceCapacityExceeded`; a request that does not fit current availability
  but could fit after release is admitted as `waiting_for_resources` when
  deferred admission is enabled. Otherwise it returns `ResourceInsufficient`.
- Host availability unknown, required device availability unknown/missing and
  malformed observations return typed admission errors (`ResourceUnavailable`,
  `InvalidResourceObservation`). Rejected submissions consume neither a
  request ID nor queue capacity.
- `refresh_resources(now_ms, observation)` and selection revalidate
  outstanding reservations against fresh availability. If availability drops
  below the floors plus outstanding reservations, selection defers with
  `selection_deferred_reservations_exceed_availability` rather than
  executing against stale capacity.

### 2.2 Reservation lifecycle and cleanup

Per-request states: `not_evaluated` (legacy path), `waiting_for_resources`
(queued, no bytes held), `reserved` (queued, bytes held), `active` (selected
running/cancelling, bytes held), and `released` (terminal, bytes no longer
held).

- `submit` reserves immediately when the envelope fits; otherwise it queues
  waiting (or rejects when deferred admission is disabled).
- `waiting_for_resources` requests are reconsidered in the existing policy
  order (FIFO or fair-share key) whenever a fresh observation is accepted or a
  reservation is released. Only requests that fit are granted; smaller
  fitting requests are not blocked behind an ineligible larger request during
  selection. Existing fair-share served-work ordering and FIFO tie-break are
  preserved.
- Selection changes `reserved` -> `active` and sets the existing running state.
  An active request is not preempted.
- Every terminal path releases the reservation and records release reason:
  normal completion, timeout/resource/session failure, queued cancellation,
  active cancellation completion, queue-wait expiry, service shutdown/EOF
  queued cancellation, scheduler execution/transport failure, and rejected
  session execution. `prune_history` refuses to evict a terminal record that
  still has an unreleased reservation, keeping accounting inconsistencies
  visible/fail-closed. The summary exposes
  `terminal_records_with_unreleased_reservation` and
  `accounting_consistent`.
- Reservations are logical scheduler claims only; they do not allocate native
  memory or own provider handles. Dropping the scheduler drops logical records,
  not native resources (none are owned here).

### 2.3 Service integration and compatibility

- `InferenceService::scheduler_resource_context()` copies only existing
  service policy/observation facts needed to observe resources and derive
  request demand without borrowing the service while a scheduled request is
  executing. Host observations are sampled fresh at submit/status/selection
  time. Device availability is explicitly limited to the source recorded in
  `source`: GPU execution admission free bytes minus post-load observed native
  buffers and RAMforge `DeviceMemoryBudget` usage; it is not represented as a
  live external-process GPU probe. If budgets/availability cannot be
  established, device availability is absent and device-demand requests fail
  closed.
- The JSON-lines service uses resource-aware submit/select for all
  `scheduler_*` requests. `scheduler_status` refreshes observations and reports
  additive `resource` summary fields; `scheduler_submit` responses/records
  include additive resource state and decision diagnostics. When queued work
  is resource-deferred, the service loop retries with a bounded 100 ms receive
  timeout while still servicing incoming control lines and deadlines.
- Existing `fifo` and `fair_share` behavior, queue bounds, history bounds,
  request IDs, deadlines, cooperative cancellation, session budgets, bypass
  protection, direct/session idle behavior and `scheduler_busy` rules are
  preserved where resource constraints do not change the decision. Existing
  JSON-lines fields and commands remain; changes are additive (resource policy
  in config, resource record/summary fields, resource diagnostics) plus new
  fail-closed error kinds:
  `resource_observation_stale`, `invalid_resource_observation`,
  `resource_unavailable`, `resource_capacity_exceeded`,
  `resource_insufficient`.
- `SchedulerResourceDecision` records the request ID, decision code,
  observation timestamp, host/device available/floor/reserved-before/
  required/reserved-after bytes and detail for admission, candidate
  reservation, deferral and terminal release. `SchedulerResourceSummary`
  exposes derived outstanding anonymous/file-backed/device bytes, queued
  reserved vs active bytes, waiting/reserved/active counts, consistency flag,
  last observation/decision, counters (accepted/rejected observations, grants,
  releases, deferred admissions, selection deferrals, skipped candidates,
  cumulative reserved/released bytes, peaks) and explicit logical-claim notes.
- No multi-GPU, multi-model, multi-context, preemption or aging behavior was
  added. No NemoChonk/DeepSeek-specific branch exists. No new provider API or
  native change is used.

## 3. Code and test inventory

Tracked implementation files:

- `crates/ramforge-runtime/src/request_scheduler.rs` — resource observation/
  context/demand types, policy, reservation lifecycle, atomic admission/
  selection, reconciliation, cleanup, diagnostics and focused unit tests.
- `crates/ramforge-runtime/src/inference_service.rs` —
  `scheduler_resource_context()` and copied device/host resource facts from
  existing admission/residency/budget state.
- `crates/ramforge-runtime/src/service_server.rs` — resource-aware submit/
  status/selection, queued-deferred retry, additive diagnostics and new error
  kinds; existing tests updated for additive config field plus error-code label
  assertions.
- `crates/ramforge-runtime/src/lib.rs` — public re-exports of the additive
  resource types/constants.

Focused tests **added but NOT EXECUTED** in this milestone:

- `request_scheduler::tests::resource_aware_admission_reserves_against_outstanding_availability`
  — atomic reservation vs outstanding usage, deferred queueing, release on
  completion, waiting grant/selection, zero residual and counters.
- `request_scheduler::tests::resource_observation_stale_unavailable_and_over_capacity_fail_closed`
  — stale, unavailable host, capacity-exceeded and valid admission paths with
  no ID consumption on rejection.
- `request_scheduler::tests::resource_deferred_request_waits_for_observation_recovery`
  — constrained availability runs a smaller fitting request while a larger one
  waits, then reserves/selects it after recovery.
- `request_scheduler::tests::resource_reservations_release_on_cancel_expire_failure_and_shutdown`
  — reservation release across queued cancellation, queue-wait expiry, active
  failed completion and shutdown cancellation with consistency checks.
- `request_scheduler::tests::device_demand_fails_closed_without_device_observation_and_releases`
  — device-demand fail-closed behavior and device reservation release.
- `request_scheduler::tests::resource_context_demand_uses_effective_caps_and_unknown_absolute_cap_is_conservative`
  — existing bounded-CPU effective caps, observed absolute-cap subtraction and
  unknown-usage conservative reservation.
- `request_scheduler::tests::resource_refresh_defers_selection_when_availability_drops_below_reservations`
  — fresh observation drop defers selection and release restores consistency.
- `request_scheduler::tests::resource_policy_validation_rejects_zero_observation_age`.
- `service_server::tests::scheduler_protocol_error_codes_are_stable` extended
  for the five additive resource error kinds.

No test, build, Clippy, dependency-contract, native-verifier, fixture,
JSON-lines, model, GPU or hardware command was run. Existing and new tests
must be treated as compiled/unvalidated until a separately authorized
validation campaign executes them.

## 4. Validation status and readiness distinction

**Validation campaign status: NOT EXECUTED (authorized separately).**

- No compilation or test result is claimed. The implementation is
  **implementation-complete for review**, not compiled-verified and not
  validated. It must not be described as validated, hardware-ready or
  performance-improved.
- Static checks performed during implementation: repository state inspection,
  source review, and `git diff --check` (clean). These are not compile/test
  validation.
- Future separately authorized validation should cover at minimum:
  `cargo check --workspace --all-targets --offline --locked`; focused
  `request_scheduler`/`service_server` tests; Clippy; dependency contract;
  CPU workspace and dense-fixture N5/N4 JSON-lines regression; new resource-
  constrained scheduler protocol checks (admission, stale observation,
  deferred retry, cancellation/release, session limits); then optional
  GPU/CUDA-linked and bounded hardware checks only if separately authorized.
  Existing N5/N4/N6 validation evidence remains historical baseline evidence,
  not N7.0 validation.

## 5. Limitations and deferred work

- **Declared-envelope reservation, not a native allocation predictor:** only
  request-declared resource limits and existing bounded-CPU effective limits
  produce reserved bytes. Default requests without a byte-growth/absolute
  envelope reserve zero bytes and are still governed by existing per-request
  guards/floors; no speculative model/token memory estimator was added.
  Device demand is zero in the current single-context service except for
  callers using the public `RequestResourceDemand::with_device_bytes` API.
- **Device observation is derived, not a fresh external probe:** `InferenceService`
  derives device availability from GPU execution admission free bytes at load,
  post-load observed native buffers and existing RAMforge device budgets.
  External GPU allocations after admission and native allocator internals are
  not live-probed; this limitation is recorded in observation source/notes and
  requests declaring device bytes fail closed when the value is unknown.
- **Single-context serialization remains:** only one request executes at a
  time; resource reservations for queued requests provide accounting/fairness
  under constrained availability but do not create parallel execution,
  preemption, aging, priority classes, multi-model/multi-session scheduling or
  cross-process coordination.
- **Host floor reuse:** the service host floor reuses the existing bounded-CPU
  stop threshold when that policy is attached (otherwise 0 plus any
  request-declared minimum). No new global headroom policy/tuning was added.
- **No validation or hardware claim:** compilation, regression tests,
  protocol harnesses, performance, GPU/CUDA and NemoChonk/DeepSeek behavior
  remain unverified in this milestone. No forgeCORE handoff was needed; if a
  future workflow requires live per-device external availability or native
  per-request reservation facts, that should be scoped separately rather than
  inferred across the ownership boundary.

## 6. Recommended next milestone

Authorize a focused N7.0 validation campaign on the published tree: compile,
Clippy, focused scheduler/service tests, CPU/dense-fixture N5+N4 JSON-lines
regressions including resource-constrained admission/selection/cleanup, and
only then GPU/CUDA-linked/hardware checks if separately authorized. After
validation, consider additive aging/priority/weighted-fairness only with a
concrete constrained-workload requirement; do not add model-specific
scheduling estimates or multi-GPU/multi-model semantics speculatively.
