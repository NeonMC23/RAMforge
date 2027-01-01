# RAMforge local JSON-lines service protocol

Status: current reference for `ramforge serve --stdio` (N4.0 additive request
contract + N4.1 bounded ExecutionSession protocol + N5.0 bounded request
scheduler + N6.0 opt-in bounded session checkpoints + N7.0 resource-aware
scheduler admission/selection).
Scope: RAMforge-owned local-process transport only. No network daemon,
authentication, persistent sessions or concurrent request execution. One model
and one native context are owned by the process; N5.0 queues logical requests
but executes at most one at a time. N6.0 checkpoints are bounded, session-owned
host-RAM snapshots of contiguous native KV state within the same process.

> **N7.0 validation status (2027-01-01 campaign):** **partially validated.**
> CPU check/build/Clippy (exit 0; 189 warning lines), focused scheduler 20/20
> and service_server 13/13, dependency contract 4/4, CPU workspace
> **1,445/0/169 across 49 suites**, CUDA-linked workspace **1,445/0/169 across
> 49 suites**, N5/N4/N6 dense-CPU protocol **100/124/105**, and native verifier
> exit 0 all passed. RTX hardware validation is **partial/inconclusive**: first
> bounded GPU script passed 17 checks before a harness-only error; harness-fixed
> rerun was blocked by an unrelated NemoChonk process occupying ~3.46–3.50 GiB
> of the 4 GiB RTX 3050 (~288–330 MiB free) and was not interrupted. Remaining
> RTX checks are not a pass and no hardware-ready/performance claim is made.
> Validation cleanup commit `3f60bf4`; implementation `bd13ef9`; report
> `docs/research/N7_0_RESOURCE_AWARE_RUNTIME_SCHEDULING_2027-01-01/README.md`;
> evidence `/home/neon/Documents/CODE LOCAL/forge/n7-validation-evidence/`.
>
> **Validation status (updated 2026-12-31):** N4.0/N4.1 were validated on the
> dense CPU fixture, JSON-lines protocol checks and full workspace regression
> (`docs/research/N4_0_N4_1_VALIDATION_CAMPAIGN_2026-12-28/README.md`,
> workspace 1,405/0/160, 124 assertions, fix `441a3e5`). N5.0 scheduler was
> validated on the N4 base (`409b1b6`): workspace 1,417/0/160, focused tests
> 10/12/2/14/2, dense-fixture extras, N5 JSON-lines **100/100** and N4
> regression **124/124**. The concurrent forgeCORE `5e80585` compile blocker
> (issue #25) was corrected in public forgeCORE `10ed781...` and adopted by
> RAMforge (`3c8a75c`); the real public-dependency integrated CPU baseline
> passes check, Clippy (0 errors), workspace **1,419 passed / 0 failed / 160
> ignored**, dense-fixture suites, N5 JSON-lines **100/100**, N4 regression
> **124/124** and the 16-patch native CPU verifier on a separated tree. See
> `docs/research/FC_PAGED_KV_COMPILE_RECOVERY_2026-12-31/README.md` and
> `docs/research/N5_0_BOUNDED_REQUEST_SCHEDULER_2026-12-28/README.md`.
> **N6.0 session checkpoints were CPU validated on 2026-12-31** (check, Clippy
> 0 errors, focused 9/4/13/10 + dependency 3/0, workspace 1,424/0/161, fixture
> suites, N6 JSON-lines 105/105, N5 100/100, N4 124/124, native CPU verifier
> exit 0). See `docs/research/N6_0_CPU_VALIDATION_CAMPAIGN_2026-12-31/README.md`
> and `docs/research/N6_0_SESSION_CHECKPOINTS_AND_CONTEXT_BRANCH_2026-12-31/README.md`.
> **Bounded RTX 3050 GPU validation G1–G4 was completed on 2026-12-31** on a
> fresh 16-patch `build-cuda` (CUDA 13.5.37): supported GPU contiguous-KV
> checkpoint branch/restore matched fresh GPU baselines with full prefix reuse,
> provider-owned CUDA paged-KV checkpoint operations failed closed without
> state/accounting/cleanup corruption, and GPU admission/cancellation/clean
> unload passed (`docs/research/GPU_VALIDATION_CAMPAIGN_G1_G4_2026-12-31/README.md`).
> **FC-TRANSFER-LIFECYCLE consumer adoption was implemented and validated on
> 2026-12-31** against forgeCORE
> `2be18b38a3416c02d064f03235defc17a16af0b1` (unchanged native `b13531` +
> 16-patch/30-file series): additive paged-KV retirement diagnostics are
> exposed in `cuda_paged_kv_retirement` on status and `retirement` in
> `cuda_paged_kv_diagnostics`, including pending-copy ownership/retention,
> owner-thread drain pending, shutdown gate, restart-required and
> fully-released terminal fields, plus an additive `scratch_pool` mirror of the provider FC-PAGED-KV-D09/D10 transactional scratch cache counters. Cleanup disables the idle scratch cache so released preimage buffers are destroyed before verified shutdown. Pending native CUDA work is not interrupted;
> `try_shutdown()` is retryable (`Busy` while drain is pending,
> `DeviceUnavailable` after fail-closed failed-retained/restart-required,
> `CleanupIncomplete` for remaining blocks/sequences/budget). See
> `docs/research/FC_TRANSFER_LIFECYCLE_CONSUMER_INTEGRATION_2026-12-31/README.md`.
> **Dynamic-expert callback upload lifecycle integration was validated on
> 2027-01-01** (CPU/CUDA-linked workspace **1,434 passed / 0 failed / 169
> ignored across 49 suites** each; RTX 3050 focused dynamic lifecycle/race +
> existing regressions; bounded actual NemoChonk partial-GPU acceptance with
> 200/200 provider H2D jobs, outputs matching the bounded CPU reference at
> two-token scope and clean unload). The local `gpu_execution` command now
> exposes `dynamic_expert_callback_uploads` in its residency snapshot alongside
> `dynamic_expert_stats`; `unload_with_report` retries bridge `try_shutdown()`
> within a bounded window and records residual state on failure. The callback
> wrapper API gap is handed off as forgeCORE issue #37; no forgeCORE/native
> change. See `docs/research/DYNAMIC_EXPERT_UPLOAD_LIFECYCLE_INTEGRATION_2027-01-01/README.md`.
> NemoChonk/DeepSeek/large-model, long-context, performance/soak and hardware
> fault-injection validation beyond the bounded acceptance remains **Deferred /
> Not tested**; no production/performance claim is made.
> **Bounded RTX 3050 practical NemoChonk/DeepSeek validation was completed on
> 2027-01-01** on unchanged forgeCORE/native pins: 16-token prompt + 128-token
> real generation through the default GPU-MoE `serve` path (generic default
> batching **16/16** host-resident auto cache, **1/1** external device-model
> when `--batch`/`--ubatch` are unspecified; explicit values preserved),
> mid-generation cancellation, sampling/recovery, context-256
> termination/recovery, DeepSeek and external-strategy regressions all passed
> with clean unloads. Full long-context/context-growth, soak, hardware
> fault-injection, broad quality and manual validation remain **Deferred / Not
> tested**; no production/performance/quota claim is made. See
> `docs/research/FC_PRACTICAL_NEMOCHONK_HYBRID_INFERENCE_2027-01-01/README.md`.
> **GPU/MoE request-bounded adaptive context sizing was added on 2027-01-01**
> for `serve` with host-resident automatic MoE cache and configured context
> above the native 256-cell hybrid minimum. When the 256-cell admission
> preserves the exact loaded placement, the active native context starts at
> 256 and grows on demand in 256-token steps up to the configured maximum
> before a request that needs more positions. `capabilities.max_context_tokens`
> remains the configured maximum, `status.effective_context_tokens` reports the
> active context, and an additive capabilities note appears only while the
> active context is below the configured maximum. Growth recreates the context
> (new KV epoch); incompatible placement or admission falls back to the
> configured full context. See
> `docs/research/FC_MOE_RESIDENCY_EFFICIENCY_2027-01-01/README.md`.

## 1. Transport and modes

The service reads one JSON object per line from stdin and writes JSON event
objects to stdout. Each request may carry an `id`; responses echo it (default
`0`; malformed JSON uses `null`). Generation streams `token` events followed by
one terminal event (`done`, `cancelled`, or `error`).

The process owns one loaded model/plan and one native context at a time.

- **Direct mode (default):** existing service commands and N4.0 bounded
  requests operate directly on the service. Existing clients that never send
  `session_open` see unchanged behavior.
- **Active session mode:** at most one explicit `ExecutionSession` may be open
  at a time. `session_open` transfers service ownership into the existing
  `ExecutionSession`; `session_complete`/`session_cancel` unload and return the
  service to direct mode in the terminated state (a later `session_open` or
  direct `load` may reload it).
- **Opt-in scheduler mode (N5.0):** `scheduler_submit` admits bounded requests
  into a bounded single-context queue (direct or active-session scope). While
  the scheduler is active or has queued requests, all non-scheduler commands
  except the legacy cooperative `cancel` line are rejected with
  `scheduler_busy`. Once idle, direct/session mode is unchanged. See section 9.

While a session is active:

- read-only commands (`capabilities`, `status`, `bounded_cpu`,
  `gpu_execution`, `execution_policy`, `provider_safety`, `hybrid_pipeline`,
  `memory`, `architecture`, `hierarchy`) inspect the session-owned service;
- mutating direct commands (`load`, `session`, `unload`, `stage_prepare`,
  `stage_commit`, `stage_abort`, `generate`, `generate_bounded`,
  `release_mapping_pages`) are rejected with error kind `session_active` so
  direct requests cannot bypass session or request-level budgets;
- `cancel` remains the global cooperative cancellation flag for an in-flight
  generation/session request.

## 2. Shared request fields

`LineRequest` accepts additive serde-default fields:

```text
id, command, prompt, prompt_tokens, max_tokens, max_generated_tokens,
max_prompt_tokens, temperature, top_k, top_p, seed, stop_tokens,
timeout_ms, resource_limits, context_reuse, observation_profile,
session_id, session_policy, layers, budget_bytes, auto, safety_margin_bytes,
request_id, checkpoint_id, fairness_key, max_queue_wait_ms, scheduler_policy,
max_queue, max_history
```

- `prompt` and `prompt_tokens` are mutually exclusive; bounded/session request
  commands require exactly one non-empty source.
- `generate` accepts optional `seed` (non-greedy sampling uses a request-local
  `StdRng`; `stats.sampling_seed` echoes it; greedy remains argmax; default
  RNG behavior is unchanged) and `stop_tokens` (max 64; checked after EOS and
  not emitted; stop reason `stop_token`). Bounded-only fields on legacy
  `generate` are rejected with `kind: "invalid_request"`.
- `generate_bounded` consumes the full bounded request contract:
  `max_generated_tokens` (or `max_tokens`), `max_prompt_tokens`, sampling
  controls, `stop_tokens`, `timeout_ms`, `resource_limits`, `context_reuse`
  and `observation_profile`.
- `session_policy` is an `ExecutionSessionPolicy`:
  `max_requests` (required when the object is supplied; 1..=4096 in this
  protocol), optional `max_total_generated_tokens > 0`, optional
  `max_session_duration_ms > 0`, optional `resource_limits` guard thresholds
  (`min_host_available_bytes`, `max_anonymous_bytes`,
  `max_anonymous_growth_bytes`, `max_file_backed_resident_bytes`,
  `max_file_backed_growth_bytes`), `context_reuse`
  (`full_kv_reset_per_request` default or `allow_prefix_reuse`), and optional
  `checkpoint_cache` (`NativeKvStateConfig` bounds; requires
  `context_reuse = allow_prefix_reuse` and prefix-reuse-capable service/model;
  disabled by default). Omitted
  `session_policy` uses `ExecutionSessionPolicy::default()` (64 requests, full
  KV reset per request, no token/duration/resource caps beyond request guards).

## 3. Session protocol operations

Session commands are explicit and use `session_id` for association. Session IDs
are process-local monotonic integers starting at `1`; IDs are never reused.
Every `session_*` command except `session_open` requires `session_id`.

### 3.1 `session_open`

Request fields: optional `session_policy`. `session_id` must be omitted.

- Rejected with `session_active` if a session is already active.
- Policy is validated before consuming the service; invalid policy returns
  `invalid_session_policy` and leaves direct mode untouched.
- Consumes the current service and calls `ExecutionSession::open`, which
  adopts an already-ready context or loads/creates one as supported by the
  existing service lifecycle.
- Success (`state == ready`): `event: "result"` with `session_id`,
  `session` (`ExecutionSessionSnapshot`: state/health/recovery action,
  capabilities, policy, model/context IDs, counters, totals, peaks, resource
  observations/history, requests, last reset/release/unload reports, execution
  configuration/policy, hybrid pipeline, performance summary) and `budget`.
- Open failure after creation: `event: "error"`, `kind: "session_open_failed"`,
  `error`, `session_id`, `session` and `budget`. The failed session remains
  active so its state is observable and must be closed with
  `session_complete` or `session_cancel` (cleanup failure remains observable).
- `session_policy` is ignored by non-open commands.

### 3.2 `session_status`

Requires active `session_id`. Returns `event: "result"` with `session_id`,
`session` snapshot and `budget` even when the session is exhausted, failed,
needs-reset or terminated-by-error; it is a read-only observation and never
resets exhaustion or counters.

### 3.3 `session_request`

Requires active `session_id` plus the `generate_bounded` request fields.
Request shape/validation errors return `kind: "invalid_request"` with
`session_id` before `ExecutionSession::execute_bounded` and do not consume a
session attempt. Valid requests are delegated to
`ExecutionSession::execute_bounded`:

- Session policy budgets and other session admission checks are applied in
  addition to request-level bounded guards/timeout/resource limits and
  `generate_bounded` admission.
- Streaming `token` events carry `id`, `event: "token"`, `session_id`, `text`.
- Accepted completed request: terminal `event: "done"` with `session_id`,
  `sequence`, `accepted: true`, `successful`, `text`, `token_ids`, `stats`,
  `bounded` report, `record` (`SessionRequestRecord`), `budget`,
  `state_after`, `health_after`, `session_elapsed_ms`, `request_elapsed_ns`.
- Accepted cancelled request: terminal `event: "cancelled"` with the same
  structured fields (session remains usable if existing bounded/context
  disposition leaves state `ready`).
- Accepted request-level failure/timeout/resource-limit/sink error: terminal
  `event: "error"`, `kind` = typed stop-reason label (for example
  `resource_limit`, `timeout`, `sink_error`), with `accepted: true`,
  `bounded`, `record`, `budget`, state/health and error detail.
- Session admission rejection (for example not ready, needs context reset,
  exhausted, token budget, resource limit, unsupported context reuse):
  terminal `event: "error"`, `kind: "session_rejected"`, `error`,
  `accepted: false`, `rejection` (`SessionRequestRejection` with typed
  `SessionRequestRejectionCode`), `record`, `budget`, state/health,
  `session_elapsed_ms`, `request_elapsed_ns`; no native decode occurs.
- Sink/transport write failure terminates the stdio server with an I/O error,
  matching existing `generate`/`generate_bounded` behavior.

### 3.4 `session_reset_context`

Requires active `session_id`; allowed only in `ready` or
`needs_context_reset`. Any other state (including `exhausted`, `failed`,
`terminated`, `unloaded`) is rejected with `kind:
"invalid_session_transition"` and `session`/`budget`; reset never clears
exhaustion or resets counters.

- Success: `event: "result"`, `session_id`, `report`
  (`SessionContextResetReport`), `session`, `budget`.
- Provider/context reset failure: `event: "error"`, `kind:
  "session_operation_failed"`, `error`, `report`, `session`, `budget`. The
  session remains active in its resulting state (`needs_context_reset`,
  `failed`, or `terminated`) for reset/cancel/complete handling.

### 3.5 `session_release_mapping_pages`

Requires active `session_id`; allowed only in `ready`. Other states return
`invalid_session_transition` with snapshot/budget. Delegates to
`ExecutionSession::release_resident_mapping_pages`.

- Success: `event: "result"`, `session_id`, `report`
  (`SessionMappingReleaseReport`), `session`, `budget`.
- Release failure: `event: "error"`, `kind: "session_operation_failed"`,
  `error`, `report`, `session`, `budget`; existing behavior transitions the
  session to `needs_context_reset`.

### 3.6 `session_complete` and `session_cancel`

Require active `session_id`; allowed from any active state to guarantee
cleanup. `session_complete` records `terminal_reason: "completed"`;
`session_cancel` records `terminal_reason: "cancelled"`. Both:

1. Call `ExecutionSession::unload()` (existing service unload + lifecycle
   report + provider cleanup path).
2. Compute `cleanup_ok` from `state_after == terminated`, empty `errors`, no
   model/session/tokenizer present after unload, and mapping-after absent or
   `mapping_count == 0 && mapped_bytes == 0`.
3. Return ownership of the unloaded service to direct mode.
4. Return `event: "result"` with `session_id`, `terminal_reason`,
   `cleanup_ok: true`, `unload_report`, post-unload `session` snapshot and
   `budget` when clean; or `event: "error"`, `kind: "session_cleanup_failed"`,
   error detail, `cleanup_ok: false` and the same structured reports when
   cleanup verification fails. The failure remains observable in the response
   and in the returned service's unload report/errors.

After completion/cancellation the old `session_id` is no longer active: any
further `session_*` command is rejected (`no_active_session`, or
`invalid_session_id` if a different session became active). Direct mutating
commands operate on the returned terminated service (reload with `load` or
open a new session).

### 3.7 Session checkpoints, restore and context branching (N6.0)

Opt-in bounded host-RAM contiguous-KV checkpoints. Requires
`session_policy.checkpoint_cache` (`NativeKvStateConfig`:
`max_bytes`, `max_entries`, `max_snapshot_bytes`, `min_prefix_tokens`,
`eviction_policy`) and `context_reuse = allow_prefix_reuse` with a service
started using prefix reuse (`--prefix-reuse`). Checkpoints capture
forgeCORE serialized native KV sequence state for the exact resident token
sequence; they are not provider paged-KV snapshots, are not durable across
process restart, and are freed on session unload/cancel/complete (or explicit
release/eviction). Provider-owned CUDA paged-KV is rejected fail-closed with
`checkpoint_unsupported`.

- `session_checkpoint_create` (`session_id`): requires `ready` session/service
  state and an active reusable KV sequence from a completed bounded/session
  request. Exports exact contiguous KV state into the bounded checkpoint cache
  and returns `event: "result"` with `report` (`SessionCheckpointCreateReport`:
  `checkpoint_id`, full `tokens`, `token_count`, `bytes`, `context_key`,
  `state_after`, `health_after`, `cache_stats`, `budget`, `error:null`),
  plus session snapshot and budget. The returned `tokens` are the exact
  resident sequence (`prompt_tokens + token_ids[..continuation_tokens_decoded]`;
  the final sampled-but-undecoded token is excluded) for constructing branch
  prompts. Snapshot bytes are charged to the checkpoint cache budget, not
  session request/token budgets.
- `session_checkpoint_list` (`session_id`): read-only, allowed in any active
  session state; returns `report` (`SessionCheckpointListReport` with
  `active_kv_tokens`, bounded cache `snapshot` including entries/metadata/
  stats/budget, and `accounting`) plus session snapshot/budget.
- `session_checkpoint_restore` (`session_id`, `checkpoint_id`): allowed in
  `ready` or `needs_context_reset`. In `needs_context_reset` (or non-ready
  service) a fresh context is reconstructed first via session reset/recovery
  (report `context_reset_performed:true`), then compatibility is rechecked.
  Exact `NativeKvContextKey` equality is required; mismatch fails
  `checkpoint_incompatible` without mutating live KV. Success clears/replaces
  sequence-0 KV with the checkpoint snapshot, installs the checkpoint token
  sequence as the active reusable prefix, and returns `report`
  (`restored_tokens`, `imported_bytes`, `context_key`,
  `context_reset_performed`, `active_kv_tokens`, cache stats/budget) plus
  session snapshot/budget. Restore does not consume session request/token/
  duration budgets. A subsequent `session_request` whose prompt tokens begin
  with the checkpoint sequence plus a suffix reuses that prefix and decodes
  only the suffix, enabling repeated branches from one checkpoint; a request
  with `context_reuse=full_kv_reset` deliberately clears it. Native
  import/clear failure clears KV when possible and transitions to
  `needs_context_reset`/`failed` fail-closed (`checkpoint_native_state_error`).
- `session_checkpoint_release` (`session_id`, `checkpoint_id`): frees one
  retained host snapshot from the session cache without changing live context
  KV; returns `report` (`bytes_released`, cache stats/budget) or typed error
  (`checkpoint_not_found`, `checkpoint_pinned`). Releasing an active restored
  checkpoint affects only the host snapshot, not the current context KV.
- Session unload/cancel/complete shuts down the checkpoint cache and records
  `SessionCheckpointCleanupReport` in the session snapshot/close response
  (`checkpoint_cleanup`); `cleanup_ok` requires checkpoint cleanup success when
  configured.
- Checkpoint errors use `kind` values: `checkpoint_unsupported`,
  `checkpoint_not_ready`, `checkpoint_no_active_kv_state`,
  `checkpoint_not_found`, `checkpoint_incompatible`,
  `checkpoint_prefix_too_short`, `checkpoint_empty_snapshot`,
  `checkpoint_snapshot_too_large`, `checkpoint_capacity_exceeded`,
  `checkpoint_budget_exceeded`, `checkpoint_pinned`,
  `checkpoint_native_state_error`, `invalid_session_transition`, and
  `invalid_request` (missing `checkpoint_id`); responses include `report`,
  `session`, `budget` where applicable. While the N5.0 scheduler is active or
  queued, these non-scheduler commands are rejected with `scheduler_busy`.

## 4. Lifecycle semantics

| Session state | Meaning / allowed session operations |
|---|---|
| `unloaded` | Initial before open; `session_open` transitions to `ready` or `failed`. |
| `ready` | Healthy; `session_request`, `session_reset_context`, `session_release_mapping_pages`, `session_status`, `session_checkpoint_create/list/restore/release`, `session_complete`, `session_cancel`. `session_request` runs transiently as `busy` internally. |
| `busy` | In-flight request; synchronous transport does not accept another request until it completes. |
| `needs_context_reset` | Request/admission state requires `session_reset_context` (may recover a failed service context); requests are rejected with `needs_context_reset`, reset/release/close still governed by rules above. `session_checkpoint_restore` reconstructs a fresh context then restores; `session_checkpoint_list/release` remain available. |
| `failed` | Open or provider failure; requests/ resets rejected; `session_complete`/`session_cancel` cleanup required. |
| `exhausted` | A session budget is exhausted (request/token/time/resource); requests are rejected with `exhausted`; `session_reset_context`/`release` rejected; only status/complete/cancel. Exhaustion is never cleared in place. |
| `terminated` | Unload/cleanup state observed in close responses; protocol returns service to direct mode. |

Session request outcomes (`completed`, `cancelled`, `timed_out`,
`resource_limit`, `failed`) are recorded in `record.outcome` and counters;
`SessionRequestRejectionCode` covers `not_ready`, `needs_context_reset`,
`failed`, `terminated`, `exhausted`, `unsupported_context_reuse`,
`resource_limit`, `token_budget`, `stale_service_binding`.

## 5. Budget and remaining-budget semantics

`budget` in every session response has the shape
`ExecutionSessionBudgetStatus`:

```json
{
  "max_requests": 4,
  "accepted_requests": 1,
  "remaining_requests": 3,
  "attempts": 1,
  "rejected_requests": 0,
  "max_total_generated_tokens": 16,
  "total_generated_tokens": 4,
  "remaining_generated_tokens": 12,
  "max_session_duration_ms": 60000,
  "session_elapsed_ms": 1234,
  "remaining_session_duration_ms": 58766,
  "resource_limits": {"min_host_available_bytes": null, "max_anonymous_bytes": 1073741824, "max_anonymous_growth_bytes": null, "max_file_backed_resident_bytes": null, "max_file_backed_growth_bytes": null},
  "state": "ready",
  "exhausted": false,
  "exhaustion": null
}
```

- `remaining_requests = max_requests - accepted_requests` (saturating).
  Accepted includes accepted requests whose bounded outcome later failed,
  timed out, hit a request resource limit or was cancelled; rejected requests
  increment `attempts`/`rejected_requests` but not `accepted_requests`.
- `remaining_generated_tokens` is `None` when no session token cap is set,
  otherwise `max_total_generated_tokens - total_generated_tokens` (saturating).
  A request whose `max_generated_tokens` would exceed the remaining session
  token budget is rejected before decode with `token_budget`; once generated
  tokens reach the cap the session becomes `exhausted` with reason
  `token_budget`.
- `remaining_session_duration_ms` is `None` when uncapped, otherwise saturating
  remaining time. Duration limits are enforced at request boundaries (before
  and after accepted requests); an expired time budget rejects the next
  request and transitions to `exhausted` with reason `time_limit`. A status
  read between requests may show `remaining_session_duration_ms: 0` while the
  state is still the last observed state until a request/cleanup boundary
  applies exhaustion.
- `resource_limits` are configured guard thresholds, not consumable quotas;
  actual resource observations/peaks are in `session.resource_trend`,
  `session.peaks`, and per-request records. Breach before/after a request
  transitions the session to `exhausted` with reason `resource_limit`.
- `max_requests` exhaustion uses reason `request_limit`; exhausted state and
  `exhaustion` detail are never silently reset. Closing the session and
  opening a new session creates a new policy/counter set and a new ID.

## 6. Typed protocol error kinds

| Kind | Meaning |
|---|---|
| `invalid_request` | Malformed request shape/JSON, invalid bounded fields, or session_open supplied a `session_id`. |
| `missing_session_id` | A session command requiring `session_id` omitted it. |
| `no_active_session` | Session command sent when no session is active (including after completion/cancellation). |
| `invalid_session_id` | Supplied `session_id` does not match the active session; response includes `requested_session_id`, `active_session_id`, `session`, `budget`. |
| `session_active` | Direct mutating command rejected because a session is active; includes `active_session_id`, state/health, budget. |
| `invalid_session_policy` | Policy failed validation or exceeded protocol request bound 4096. |
| `invalid_session_transition` | Reset/release requested in disallowed session state; includes snapshot/budget. |
| `session_open_failed` | `ExecutionSession::open` ended not ready; failed session remains active for explicit cleanup. |
| `session_rejected` | `ExecutionSession` rejected a request (includes typed `rejection`). |
| `session_operation_failed` | Reset or mapping release failed (includes operation report/snapshot/budget). |
| `session_cleanup_failed` | Completion/cancellation unload verification failed; includes report/detail. |
| `checkpoint_unsupported` | Checkpoint cache not configured, service prefix reuse disabled, or provider-owned CUDA paged-KV active. |
| `checkpoint_not_ready` | Checkpoint creation/restore requires ready context (or reset before restore failed). |
| `checkpoint_no_active_kv_state` | Checkpoint creation attempted without a completed reusable KV token sequence. |
| `checkpoint_not_found` | Unknown or evicted checkpoint ID. |
| `checkpoint_incompatible` | Checkpoint context key does not match current/rebuilt context. |
| `checkpoint_prefix_too_short` / `checkpoint_empty_snapshot` / `checkpoint_snapshot_too_large` | Native KV snapshot rejected by configured `min_prefix_tokens` / zero size / `max_snapshot_bytes`. |
| `checkpoint_capacity_exceeded` / `checkpoint_budget_exceeded` | Checkpoint cache entry/byte capacity or explicit `SharedMemoryBudget` exhausted. |
| `checkpoint_pinned` | Release/operation refused while a checkpoint lease/pin is active. |
| `checkpoint_native_state_error` | Native export/import/clear/accounting failure; session may transition to `needs_context_reset`/`failed`. |
| `internal_state` | Invariant failure (service owner/session unavailable or ID space exhausted). |
| `invalid_scheduler_config` | `scheduler_configure` bounds or policy invalid (`max_queue`/`max_history` outside 1..=4096). |
| `scheduler_busy` | Config/direct/session command rejected while scheduler has active or queued work (or `scheduler_configure` while not idle). |
| `queue_full` | `scheduler_submit` rejected because queued requests already equal `max_queue`; request not admitted and ID not consumed. |
| `request_not_found` | `scheduler_request_status`/`scheduler_cancel` unknown request ID or evicted history record. |
| `request_already_terminal` | `scheduler_cancel` on a terminal request; includes terminal `request` record. |
| `resource_observation_stale` | Resource-aware `scheduler_submit` rejected because the observation age exceeds the configured maximum; includes `age_ms`/`max_age_ms`. |
| `invalid_resource_observation` | Resource-aware submit rejected because observation schema/domains/bytes are invalid. |
| `resource_unavailable` | Host availability or required device availability is unknown/missing; fail-closed, request not admitted/ID not consumed. |
| `resource_capacity_exceeded` | Request envelope plus floor exceeds known total host/device capacity; rejected, ID not consumed. |
| `resource_insufficient` | Current availability is insufficient and deferred admission is disabled; rejected, ID not consumed. |

## 7. Representative exchanges (not runtime-validated)

```json
{"id":1,"command":"session_open","session_policy":{"max_requests":2,"max_total_generated_tokens":8,"max_session_duration_ms":60000,"resource_limits":{"max_anonymous_bytes":1073741824},"context_reuse":"full_kv_reset_per_request"}}
{"id":2,"command":"session_status","session_id":1}
{"id":3,"command":"session_request","session_id":1,"prompt_tokens":[1],"max_generated_tokens":4,"temperature":0.7,"top_k":8,"seed":42,"timeout_ms":60000,"observation_profile":"performance"}
{"id":4,"command":"session_request","session_id":1,"prompt_tokens":[1],"max_generated_tokens":4,"temperature":0.7,"top_k":8,"seed":42,"timeout_ms":60000}
{"id":5,"command":"session_request","session_id":1,"prompt_tokens":[1],"max_generated_tokens":4,"timeout_ms":60000}
{"id":6,"command":"session_request","session_id":1,"prompt_tokens":[1],"max_generated_tokens":4,"timeout_ms":60000}
{"id":7,"command":"session_complete","session_id":1}
{"id":8,"command":"session_request","session_id":1,"prompt_tokens":[1],"max_generated_tokens":1,"timeout_ms":60000}
```

Expected semantics: id 4 uses the remaining/final accepted slot and transitions
to `exhausted` (`request_limit`) after completing; id 5/#6 are rejected with
`session_rejected` (`exhausted`) and never decode; id 7 returns cleanup result
and terminates the session; id 8 is rejected with `no_active_session` (no
implicit reload or session persistence). These exchanges are documentation of
intended behavior only until executed under future authorized validation.

## 8. Compatibility, ownership and limitations

- **Ownership:** RAMforge owns session orchestration, budgets, admission,
  association, drain scheduling/cancellation policy, lifecycle policy and this
  local protocol. forgeCORE/native own native allocations, generations, leases,
  retention, synchronization, completion, copy/fork/COW, owner-thread
  retirement/quarantine and shutdown gating. No forgeCORE/native change is made
  by this protocol; Studio remains a client of RAMforge only.
- **CUDA paged-KV retirement diagnostics (additive):** status exposes
  `cuda_paged_kv_retirement` and paged-KV diagnostics expose `retirement`
  (`CudaPagedKvRetirementSnapshot`) with contract versions, owner-queue
  pending/terminal counts, optional `pending_copy` (source/destination block
  ids, owner-queue pending, failed-retained, operation state/safety and
  `base_owner_buffers_retained`), `owner_thread_drain_pending`,
  `session_shutdown_blocked`, `shutdown_gate`, `process_restart_required` and
  `fully_released_terminal`. Context-created copies are caller-owned and
  unassociated with the provider streaming-session tracker; RAMforge retains
  base owner `GpuBuffer` lifetimes and budget until terminal drain. New typed
  errors `CopyPendingRetirement` and `CleanupIncomplete` map to service
  execution errors; `Busy`/`FailedRetained` retain their truthful retry/restart
  meaning.
- **Existing clients:** Direct mode and all pre-N4.1 commands are preserved
  when no session is active. N4.0 additive fields and `generate_bounded` remain
  available. While a session is active, direct mutating commands fail closed
  with `session_active`; read-only inspection remains available.
- **Single-context bounded scheduling and checkpoints:** one active
  session/context, at most one executing request at a time. N5.0 adds an opt-in
  bounded queue and deterministic `fifo`/`fair_share` selection (section 9);
  N6.0 adds opt-in bounded host-RAM session KV checkpoints/restore/branching
  (section 3.7). There is no preemption, parallel execution, multi-context/
  multi-model scheduling, aging, priority classes, concurrent daemon/network/
  auth, persistent or resumable sessions across process restart, durable
  checkpoint files, or concurrent context/session branching; N6.0 branching is
  sequential KV restore + subsequent request reuse within the single active
  context. `session_cancel` is processed at the command boundary after any
  in-flight request returns; use the compatible `{"command":"cancel"}` line or
  `scheduler_cancel` to cooperatively cancel an in-flight request between
  token decodes. `scheduler_cancel` of a queued request is immediate.
- **Model/context lifetime:** `session_complete` and `session_cancel` unload
  the model/context through existing cleanup rather than leaving a detached
  model loaded; opening a new session reloads using the existing plan. Session
  open adopts an already-ready direct service context when present.
- **Protocol bound:** `max_requests` is capped at 4096 by this local protocol
  to bound retained history; other configured limits retain existing runtime
  validation/semantics.

## 9. Bounded request scheduler (N5.0 + N7.0 resource-aware admission/selection)

The scheduler is additive and opt-in. It queues bounded requests over the
single direct service or active `ExecutionSession`; execution still runs
through `generate_bounded` / `ExecutionSession::execute_bounded`, so all
existing bounded guards, per-request timeouts/resource limits, session budgets,
cleanup and provider ownership rules remain authoritative.

### 9.1 Configuration and status

- `scheduler_configure` accepts optional `scheduler_policy` (`fifo` or
  `fair_share`, default `fair_share`), `max_queue` (default 16, 1..=4096;
  counts waiting requests only, excluding active), and `max_history` (default
  64, 1..=4096; retained terminal records). It is allowed only while idle;
  omitted fields retain current values. Busy returns `scheduler_busy` with
  `scheduler` status; invalid bounds return `invalid_scheduler_config`.
- `scheduler_status` returns `active_session_id` and `scheduler`:
  `schema_version` (1), `config`, `queued_count`, `active_request_id`,
  `retained_terminal_records`, `active` (`ScheduledRequestSummary` or null),
  ordered `queued` summaries, `fairness_groups` (`fairness_group`,
  `served_work_units`, `queued_requests`) and counters (`accepted`,
  `admission_rejected`, `completed`, `cancelled`, `expired`, `timed_out`,
  `rejected`, `failed`, `history_evicted`) plus additive `resource` summary
  (policy, last observation/decision, derived outstanding anonymous/
  file-backed/device bytes, queued-reserved vs active bytes, waiting/reserved/
  active counts, consistency flag, counters and notes).
- Request IDs are process-local monotonic integers from 1, assigned only when
  admitted; IDs are never reused and rejected submissions do not consume one.
  Terminal history eviction is oldest-finished-first and increments
  `history_evicted`; terminal records with an unreleased reservation are not
  evicted so accounting inconsistency remains visible.
- Additive `RequestSchedulerConfig.resource` policy:
  `enabled` (default true), `allow_deferred_admission` (default true) and
  `max_observation_age_ms` (default 5000, validated >0). Legacy direct Rust
  `submit_at`/`select_next` callers remain resource-unaware; the stdio service
  uses resource-aware submit/select.

### 9.2 `scheduler_submit`

Requires the normal bounded request fields (`prompt` xor `prompt_tokens`,
`max_generated_tokens`/`max_tokens`, guards/timeout/reuse/profile/sampling)
plus optional `fairness_key` (1..=64 bytes, no control characters),
`max_queue_wait_ms` (>0 when set), and `session_id` rules:

- direct mode: omit `session_id` (supplying one returns `no_active_session`);
- active session: include the active `session_id` (omitting returns
  `session_active`; wrong ID returns `invalid_session_id`).

Immediate success `result` contains `scheduled: true`, `request_id`,
`queue_depth`, `active_request_id`, `max_queue`, `policy`, the full `queued`
request record (including additive `resource` demand/state/decision fields) and
additive `resource` summary. Queue-full returns `error` `kind: "queue_full"`
with `max_queue`/`queue_depth` and does not admit or consume an ID. Invalid
request shape returns `invalid_request`. Resource-aware failures return the
`resource_*` error kinds in section 6 and also do not admit or consume an ID.

### 9.3 Ordering, fairness and limits

- Fairness group canonical form: `session:{session_id}:{fairness_key}` for
  session requests, `direct:{fairness_key}` for direct requests; omitted key is
  `default`.
- `fifo`: lowest `(submitted_at_ms, request_id)`.
- `fair_share` (default): lowest `(served_work_units_for_group,
  submitted_at_ms, request_id)`. Served work is cumulative per group over the
  scheduler lifetime: `1 + prompt_tokens + generated_tokens` from a bounded
  report (minimum 1 when no report exists), added when a request becomes
  terminal (including rejected session requests and cancelled/failed outcomes).
- Selection occurs only when no request is active; an active request is not
  preempted. Fair-share prevents a busy group from permanently starving another
  queued group in normal completion flow but has no aging/decay, priority
  classes, real-time guarantee or cross-process coordination; cumulative
  historical work is not reset by idle/`scheduler_configure`. FIFO can starve
  later submissions behind continuous earlier submissions. Queue capacity can
  be filled by a fast submitting client before slower clients submit.

### 9.4 Lifecycle, deadlines, cancellation and shutdown

States: `queued`, `running`, `cancelling`, terminal `completed`, `cancelled`,
`expired`, `timed_out`, `rejected`, `failed`.

- Queued -> `running` when selected (`started_at_ms`, `queue_wait_ms`);
  queued -> `cancelled` (`cancelled_while_queued`) by `scheduler_cancel`;
  queued -> `expired` (`queue_wait_timeout`) when
  `now_ms >= submitted_at_ms + max_queue_wait_ms`. Queue-wait expiry is checked
  on scheduler control-line handling/polls and before selection.
- Running execution deadline uses the existing bounded `timeout_ms`; expiry
  yields terminal `timed_out` (`execution_timeout`) with bounded report
  outcome `timed_out`. Bounded resource failures map to `failed`
  (`resource_limit` etc.); session budget rejections map to `rejected`
  (`session_rejected`) with typed `rejection` and `bounded: null`.
- `scheduler_cancel` on queued request: immediate `result` with
  `cancelled: true`, `cancel_requested: true`, `request`, and a
  `scheduler_terminal` event; on running/cancelling: sets the shared
  cooperative cancel flag, state becomes `cancelling`, returns
  `cancelled: false`, `cancel_requested: true`, and emits terminal
  `scheduler_terminal` when execution stops (`cancel_requested`, or
  `service_shutdown` on shutdown). Terminal/unknown IDs return
  `request_already_terminal` / `request_not_found`. Legacy
  `{"command":"cancel"}` remains accepted and cancels the active scheduler
  request cooperatively.
- `scheduler_request_status` returns `result` with the full request record
  (timing, deadline fields, `cancel_requested`, `terminal_reason`, optional
  `stop_reason`/`error`/`rejection`/`session_record`/`bounded`) or
  `request_not_found` (unknown or evicted).
- Streaming: scheduled execution emits async `scheduler_token` events
  (`id: null`, `request_id`, `session_id`, `text`) and one async
  `scheduler_terminal` (`id: null`, `request_id`, `session_id`, `state`,
  `request`). Immediate command replies still echo the request `id`.
- Input EOF / service shutdown: queued requests become `cancelled` with
  `terminal_reason: "service_shutdown"`; active execution is cooperatively
  cancelled and terminated with `service_shutdown`; terminal events are
  drained before process exit.
- Session association/budget: session scheduler requests execute inside the
  active `ExecutionSession`, consume/record session budgets, reject exhausted
  or oversize requests before decode (`rejected`), and never silently reset
  session exhaustion. Session cleanup/owners remain governed by N4.1; direct
  and mutating session commands are rejected with `scheduler_busy` while the
  scheduler is not idle.

### 9.5 Failure and bypass behavior

- While `active_request_id` is set or any request is `queued`, any command
  other than the scheduler commands and legacy `cancel` returns
  `scheduler_busy` without executing or mutating owner state (status includes
  `scheduler` and `active_session_id`). This prevents bypassing queue bounds,
  order, deadlines or session budgets via direct/session commands.
- `scheduler_configure` while busy returns `scheduler_busy`; invalid config
  updates leave prior configuration unchanged.
- Existing direct and session commands behave exactly as before whenever the
  scheduler is idle; direct mode on a terminated service fails closed through
  the existing bounded outcome (`failed`/`illegal_state` with report) until
  `load` succeeds.

### 9.6 N7.0 resource-aware admission, reservation, fairness and cleanup

- **Demand and observation:** each request derives a logical reservation
  envelope from existing `GenerationResourceLimits` (`max_anonymous_growth_bytes`,
  absolute anonymous cap minus observed anonymous usage, file-backed
  equivalents, `min_host_available_bytes`) plus effective bounded-CPU limits.
  No hidden per-token estimate is invented; a request with no declared
  byte envelope reserves zero bytes and is still subject to floors/guards.
  Host availability is sampled from the existing generation resource snapshot;
  device availability is derived from GPU admission/residency and existing
  `DeviceMemoryBudget` state and is explicitly not a live external GPU probe.
  Requests declaring device bytes require a device observation and fail closed
  otherwise. Host and device domains are never merged or transferred.
- **Atomic admission and stale prevention:** request validation, queue bound,
  resource fit, reservation and queue insertion occur in one scheduler
  transition. `scheduler_submit` passes an observation with
  `observed_at_ms`; age above `max_observation_age_ms`, future timestamps,
  malformed schema/domains/bytes, missing host availability, unknown required
  device availability or values above known total capacity fail closed with
  `resource_observation_stale` / `invalid_resource_observation` /
  `resource_unavailable` / `resource_capacity_exceeded` and no ID/queue
  consumption. If the envelope does not fit current availability after
  outstanding reservations, the request is queued `waiting_for_resources`
  (when deferred admission is enabled) or rejected with
  `resource_insufficient`.
- **Reservation states and cleanup:** request resource state is
  `waiting_for_resources` (queued, no bytes held), `reserved` (queued, bytes
  held), `active` (selected running/cancelling, bytes held), or `released`
  (terminal; reason/timestamp recorded). Outstanding totals are derived from
  records, not stored separately. Waiting requests are reconsidered in FIFO/
  fair-share policy order on fresh observations/releases; only fitting
  candidates are granted; smaller fitting candidates may run while a larger
  ineligible one waits. Fresh selection revalidates outstanding reservations
  and defers with `resource` decision
  `selection_deferred_reservations_exceed_availability` if availability
  dropped. Completion, timeout/resource/session failure, queued/active
  cancellation, expiry, shutdown/EOF and transport failure all release the
  reservation; active cancellation keeps it held until terminal completion.
- **Diagnostics:** records include `resource.demand`,
  `reservation_state`, acquisition/release timestamps, observation timestamp,
  last `SchedulerResourceDecision` and deferred attempts; summaries include
  outstanding/reserved/active bytes, waiting/reserved/active counts, consistency,
  last observation/decision and counters. Decision codes distinguish admitted
  reserved, queued waiting, candidate reserved, selection deferrals
  (insufficient/unavailable/stale/outstanding-exceed), no reservable request
  and released-on-terminal. `scheduler_status` refreshes observations and
  exposes the additive `resource` summary. When queued work is resource-deferred
  the service retries on a bounded 100 ms timeout while continuing to service
  control lines/deadlines.
- **Compatibility and limits:** existing FIFO/fair-share ordering, queue/history
  bounds, IDs, deadlines, session budgets, cancellation, `scheduler_busy`
  bypass protection and idle direct/session behavior are unchanged where
  resource constraints do not require a different decision. Still one active
  request at a time; no preemption, aging, priority classes, multi-GPU,
  multi-model, multi-context or cross-process scheduling. N7.0 CPU/CUDA-linked
  and protocol validation passed; full RTX hardware validation remains
  partial/inconclusive due external GPU occupancy.

### 9.7 Representative scheduler exchange (semantics validated on dense CPU fixture)

```json
{"id":1,"command":"scheduler_configure","scheduler_policy":"fair_share","max_queue":8,"max_history":32}
{"id":2,"command":"scheduler_submit","prompt_tokens":[1],"max_generated_tokens":2,"temperature":0,"timeout_ms":60000,"fairness_key":"a"}
{"id":3,"command":"scheduler_submit","prompt_tokens":[1],"max_generated_tokens":2,"temperature":0,"timeout_ms":60000,"fairness_key":"b","max_queue_wait_ms":5000}
{"id":4,"command":"scheduler_status"}
{"id":5,"command":"scheduler_request_status","request_id":2}
{"id":6,"command":"scheduler_cancel","request_id":2}
```

Expected: both submits return monotonic IDs/queue depth; while busy direct and
session commands return `scheduler_busy`; async `scheduler_token` events carry
request/session IDs; each request terminates with `scheduler_terminal` and
record; fair-share alternates groups by cumulative served work; cancellation of
a queued request is immediate, active cancellation is cooperative; after drain
`scheduler_status` is idle and direct/session commands work again.
