# RAMforge local JSON-lines service protocol

Status: current reference for `ramforge serve --stdio` (N4.0 additive request
contract + N4.1 bounded ExecutionSession protocol).
Scope: RAMforge-owned local-process transport only. No network daemon,
authentication, persistent sessions or concurrent request processing.

> **Validation status (updated 2026-12-28):** N4.0 and N4.1 are compile-verified
> and validated on the dense CPU fixture, JSON-lines protocol checks and full
> workspace regression; see
> `docs/research/N4_0_N4_1_VALIDATION_CAMPAIGN_2026-12-28/README.md`
> (workspace 1,405/0/160, 124 protocol assertions, validation fix `441a3e5`).
> GPU/CUDA/NemoChonk/DeepSeek hardware validation remains **Deferred / Not
> tested**; no hardware readiness, performance or production-readiness claim is
> made. The contract below is the validated local CPU/fixture contract; see the
> N4.0, N4.1 and validation campaign reports under `docs/research/`.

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
session_id, session_policy, layers, budget_bytes, auto, safety_margin_bytes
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
  `max_file_backed_growth_bytes`), and `context_reuse`
  (`full_kv_reset_per_request` default or `allow_prefix_reuse`). Omitted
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

## 4. Lifecycle semantics

| Session state | Meaning / allowed session operations |
|---|---|
| `unloaded` | Initial before open; `session_open` transitions to `ready` or `failed`. |
| `ready` | Healthy; `session_request`, `session_reset_context`, `session_release_mapping_pages`, `session_status`, `session_complete`, `session_cancel`. `session_request` runs transiently as `busy` internally. |
| `busy` | In-flight request; synchronous transport does not accept another request until it completes. |
| `needs_context_reset` | Request/admission state requires `session_reset_context` (may recover a failed service context); requests are rejected with `needs_context_reset`, reset/release/close still governed by rules above. |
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
| `internal_state` | Invariant failure (service owner/session unavailable or ID space exhausted). |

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
  association, lifecycle policy and this local protocol. forgeCORE/native own
  native allocations, generations, leases, retention, synchronization,
  completion, copy/fork/COW and quarantine. No forgeCORE/native change is made
  by this protocol; Studio remains a client of RAMforge only.
- **Existing clients:** Direct mode and all pre-N4.1 commands are preserved
  when no session is active. N4.0 additive fields and `generate_bounded` remain
  available. While a session is active, direct mutating commands fail closed
  with `session_active`; read-only inspection remains available.
- **Single-session synchronous model:** one active session, one request at a
  time, no queue/preemption, no concurrent daemon/network/auth, no persistent
  or resumable session across process restart, no session fork/branch.
  `session_cancel` is processed at the command boundary after any in-flight
  request returns; use the compatible `{"command":"cancel"}` line to
  cooperatively cancel an in-flight request between token decodes.
- **Model/context lifetime:** `session_complete` and `session_cancel` unload
  the model/context through existing cleanup rather than leaving a detached
  model loaded; opening a new session reloads using the existing plan. Session
  open adopts an already-ready direct service context when present.
- **Protocol bound:** `max_requests` is capped at 4096 by this local protocol
  to bound retained history; other configured limits retain existing runtime
  validation/semantics.
