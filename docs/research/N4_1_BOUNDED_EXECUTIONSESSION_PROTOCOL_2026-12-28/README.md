# N4.1 — Bounded ExecutionSession Protocol over the Local JSON-Lines Service

**Date:** 2026-12-28
**Repository:** `NeonMC23/RAMforge` only.

**Mission:** extend `serve --stdio` with a generic, bounded `ExecutionSession` lifecycle and budget protocol for a coherent sequence of related inference operations, reusing existing runtime session machinery, preserving fail-closed behavior and compatibility, and publishing without executing validation.

**Baseline:** published N4.0 public `main` `9d834918fe891beb229dd8d5b57ec6f85bfd6fa8` (N4.0 implementation `00bab95d683c4b6d8c109b01ba10d530b57815cb`, docs/evidence `9d834918...`). **N4.0 remains unverified**: its compilation/runtime validation was not executed and is not inherited here. Actual current source was inspected before implementation; public `main` matched local baseline at mission start.
**Implementation commit:** `1190397bfbb071e68a3e1ba9565784f3ad4a89bd` — `feat(runtime): add bounded execution session protocol to local service`.
**Docs/evidence publication:** this report, `docs/SERVICE_PROTOCOL.md`, tracked evidence, docs/README/roadmap/root README/RUNTIME_OPERATIONS updates are committed together; final public HEAD and integrity are recorded externally under `n4-1-evidence/` (`verification/publication.txt`, `final-post-publish-integrity.txt`).

> **Post-publication validation addendum (2026-12-28):** N4.1 was validated together with N4.0 in the authorized N4.0+N4.1 validation campaign (`docs/research/N4_0_N4_1_VALIDATION_CAMPAIGN_2026-12-28/README.md`). Validation found and fixed a genuine compile defect in `lookup_session` (`441a3e5`, duplicate mutable borrow patterns), formatted touched files, cleaned targeted internal Clippy warnings and added cleanup verification coverage. Final tree: compilation/check exit 0, Clippy exit 0, workspace **1,405 passed / 0 failed / 160 ignored**, dense CPU fixture session 8/0, and N4.1 JSON-lines **87/87 checks passed** (open/policy/identity/status/request streaming/budgets/exhaustion/reset/release/cancel/complete/cleanup/invalid IDs-transitions/bypass prevention/direct restoration). GPU/CUDA/NemoChonk/DeepSeek hardware validation and live cleanup-failure injection remain Deferred / Not tested; no hardware/performance/production claim. The original N4.1 validation prohibition/status below is retained as historical publication context.

**Validation boundary (critical):** under the explicit N4.1 mission prohibition, **NO validation was executed**: no unit/integration/workspace/regression tests, `cargo check`/build, Clippy/lints, `rustfmt`/format checks, benchmarks/performance experiments, model loads, inference/decode/generation, CUDA/GPU workloads, native verifier or hardware validation. No user workload was interrupted. **Neither N4.0 nor N4.1 is compile-verified, runtime-verified or production-ready.** N4.1 additions to `ExecutionSession`/`service_server` and source tests are **Implemented (source only) / Unexecuted / Untested**.

## 1. Limitation resolved and session capability delivered

N4.0 exposed bounded generation (`generate_bounded`) and lifecycle primitives over JSON-lines, but every request remained independent: clients had no protocol-level way to create a session with shared request/token/duration/resource budgets, associate a coherent sequence of requests, inspect remaining/exhausted budgets, recover/ reset context explicitly, or explicitly complete/cancel a session with observable cleanup. `ExecutionSession` (N3.2) already implemented this behavior as a Rust abstraction but was not reachable through the local JSON-lines service. Hand-rolling a second state machine in the transport would duplicate and risk diverging from established admission/budget/exhaustion/context/cleanup semantics.

N4.1 delivers a **single-active-session JSON-lines protocol** layered directly over `ExecutionSession`:

- one explicit `session_open` creates a monotonic, process-local `session_id` and wraps the existing `InferenceService` ownership;
- session requests use `ExecutionSession::execute_bounded` and the existing bounded-generation guards/observations/emissions/cancellation/timeout semantics;
- session policy budgets (`max_requests`, `max_total_generated_tokens`, `max_session_duration_ms`, `resource_limits`, `context_reuse`) are enforced by existing `ExecutionSession`; request-level bounded guards/limits/timeouts remain enforced by `generate_bounded`;
- status/reset/mapping-release/complete/cancel operations reuse existing `ExecutionSession` methods and structured reports;
- completion/cancellation unloads through existing `ExecutionSession::unload`/`InferenceService::unload_with_report` and returns service ownership to direct mode with cleanup verification;
- direct mutating commands are rejected while a session is active so session and request budgets cannot be bypassed; existing clients that never open a session retain N4.0/legacy direct behavior.

Minimal library additions in `crates/ramforge-runtime/src/execution_session.rs` (no duplicated session logic):

- `ExecutionSessionBudgetStatus` and read-only `ExecutionSession::budget_status()` reporting configured/remaining request, generated-token, duration and resource thresholds, attempts/rejections, state, and exhaustion without mutating counters or resetting exhaustion;
- `ExecutionSession::into_service(self) -> InferenceService` to return ownership after explicit unload in the transport; it performs no implicit cleanup itself and is documented accordingly.

## 2. Protocol operations and lifecycle semantics

Full contract is in `docs/SERVICE_PROTOCOL.md`. Representative unexecuted exchanges are in `evidence/future-session-exchanges.jsonl`.

### 2.1 Operations

| Operation | Association | Behavior / result |
|---|---|---|
| `session_open` | no `session_id` (must be omitted) | Validates optional `session_policy` (or `ExecutionSessionPolicy::default()`; `max_requests` protocol bound `1..=4096`). Rejects active-session duplicate with `session_active`. Consumes direct service into `ExecutionSession::open`. Success `result` includes `session_id`, `session` snapshot, `budget`. Non-ready open returns `session_open_failed` with `session_id`/snapshot/budget and leaves the failed session active for explicit cleanup. Invalid policy returns `invalid_session_policy` before consuming direct service. |
| `session_status` | requires active `session_id` | Read-only `result` with `session_id`, snapshot and budget even when `exhausted`, `needs_context_reset`, `failed` or otherwise non-ready; never resets counters/exhaustion. |
| `session_request` | requires active `session_id` + bounded request fields | Shape-invalid request returns `invalid_request` before execution and is not an attempt. Otherwise calls `ExecutionSession::execute_bounded`: streams `token` events with `session_id`; accepted completion -> `done`; accepted cancellation -> `cancelled`; accepted timeout/resource/failure -> `error` with typed stop-reason `kind` and `accepted:true`; session admission rejection -> `error` with `kind:"session_rejected"` and typed `rejection` plus `accepted:false`. All terminal outcomes include `sequence`, `record`, `budget`, state/health, elapsed fields, and `bounded` report when accepted. |
| `session_reset_context` | requires active `session_id` | Allowed only `ready`/`needs_context_reset`; else `invalid_session_transition` with snapshot/budget. Success `result` with `SessionContextResetReport`; failure `session_operation_failed` with report/session/budget. Does not clear exhaustion. |
| `session_release_mapping_pages` | requires active `session_id` | Allowed only `ready`; else `invalid_session_transition`. Delegates to existing provider-safe mapping release; success `result` or `session_operation_failed` with `SessionMappingReleaseReport`/session/budget. |
| `session_complete` / `session_cancel` | require active `session_id` | Allowed from any active state to guarantee cleanup. Calls `ExecutionSession::unload()`, verifies cleanup (`terminated`, empty errors, model/session/tokenizer absent, mapping-after zero/absent), returns service to direct mode terminated, and emits `result` with `terminal_reason` (`completed`/`cancelled`), `cleanup_ok:true`, `unload_report`, snapshot, budget; cleanup errors/residual state emit `session_cleanup_failed` with `cleanup_ok:false` and full reports. Old `session_id` is invalid afterward; no implicit reset/reload. |
| existing direct commands | unchanged in direct mode | Read-only commands still work while a session is active; mutating direct commands (`load`, `session`, `unload`, `stage_*`, `generate`, `generate_bounded`, `release_mapping_pages`) return `session_active` with active ID/state/budget. `cancel` remains the cooperative in-flight cancellation flag/command. |

### 2.2 Lifecycle transitions

- `session_open`: `unloaded` → `ready` (success) or `failed` (open failure); direct service is adopted if already ready or loaded/context-created by existing `ExecutionSession::open` semantics.
- `session_request`: `ready` → transient internal `busy` → `ready` on completed/cancelled/reusable requests; may become `needs_context_reset` after failed/uncertain context state, or `exhausted` after reaching request/token/duration/resource limits. Requests are rejected in every non-ready state with typed `SessionRequestRejectionCode`.
- `session_reset_context`: `ready` or `needs_context_reset` → `ready` on success, or `needs_context_reset`/`failed`/`terminated` on failure; rejected (never reset) in `exhausted`.
- `session_release_mapping_pages`: `ready` → `ready` on success; failure → `needs_context_reset` (existing contract).
- `session_complete`/`session_cancel`: any active state → `terminated` cleanup → protocol returns to direct mode; subsequent session commands with old ID reject with `no_active_session`; a new `session_open` gets a fresh monotonic ID and reloads as needed.

## 3. Session/request budget enforcement and failure behavior

- **Session policy budgets** are existing `ExecutionSessionPolicy` fields validated by `ExecutionSessionPolicy::validate()` plus the local protocol `max_requests <= 4096` history bound. `session_open` object omission uses default policy (64 requests, full KV reset per request); malformed/zero/bound-exceeding policies are rejected before moving direct service.
- **Request-level limits** remain the N4.0 bounded request fields (`max_generated_tokens`, `max_prompt_tokens`, `timeout_ms`, `resource_limits`, `stop_tokens`, `seed`, context reuse/observation profile) and existing `generate_bounded` validation/guards/checkpoints. Session-level and request-level guards both apply; clients cannot bypass session limits through legacy `generate`/`generate_bounded` because direct mutating commands reject `session_active`.
- **Remaining budgets:** `ExecutionSessionBudgetStatus` reports `max_requests`, `accepted_requests`, `remaining_requests` (`max - accepted`, saturating), `attempts`, `rejected_requests`, token cap/total/remaining (`None` if uncapped), duration cap/elapsed/remaining (`None` if uncapped), configured resource guard thresholds, session state, `exhausted` boolean and `exhaustion` reason/detail. Every open/status/request/reset/release/close response carries `budget`. Accepted counter includes accepted requests even if they later cancel/timeout/resource-limit/fail; rejected attempts increment attempts/rejections only. `session_status` can show remaining duration `0` after time expires between request boundaries; existing enforcement transitions to `time_limit` exhaustion at the next request boundary.
- **Exhaustion semantics:** reaching `max_requests`, token cap, session duration, or session resource breach sets `ExecutionSessionState::Exhausted` with typed `SessionExhaustionReason` (`request_limit`, `token_budget`, `time_limit`, `resource_limit`). Exhausted session requests return `session_rejected` with code `exhausted` (or typed `token_budget`/`resource_limit` pre-decode rejection where applicable); `session_reset_context` and release return `invalid_session_transition`; nothing clears `exhaustion` in place. Only `session_complete`/`session_cancel` cleanup ends the session; a new `session_open` creates a new budget/counter set and ID.
- **Failure behavior:** invalid/missing/unknown session IDs and invalid transitions return explicit typed error kinds (`missing_session_id`, `no_active_session`, `invalid_session_id`, `session_active`, `invalid_session_policy`, `invalid_session_transition`, `session_rejected`, `session_operation_failed`, `session_cleanup_failed`, `internal_state`). Request-level bounded failures/timeouts/resource limits return typed stop-reason `kind` with `accepted:true`, full `bounded`/`record`, updated budget and state/health; provider/context failures leave the session active in its resulting state for `session_reset_context` or cleanup. Cleanup failures are surfaced as `session_cleanup_failed` with `unload_report`/snapshot/budget and remain inspectable on the returned service. Transport sink write failures terminate the stdio server with an I/O error as in existing generation.
- **Cancellation:** existing `{"command":"cancel"}`/`cancel` line sets the shared cooperative flag for an in-flight request; `session_cancel` is the explicit session-termination command processed synchronously between requests. Because the transport is single-threaded, `session_cancel` does not preempt a request already executing.

## 4. Compatibility with N4.0 and existing clients

- Direct mode without an active session preserves N4.0/N3.x service behavior and command names; N4.0 `generate` seed/stop-token fields, `generate_bounded`, `release_mapping_pages`, and existing legacy commands remain present.
- Additive request fields (`session_id`, `session_policy`) and additive response fields are serde-defaulted/structured; existing responses are not removed or renamed. `ServiceCapabilities.api_version` remains `8` (consistent with prior additive extension precedent).
- While a session is active, read-only service inspection remains available; mutating direct commands fail closed with `session_active` rather than bypassing session budgets. Existing clients that never send `session_open` are unaffected.
- Existing `ExecutionSession` library behavior, session campaign runner, admission/budget/lifecycle, platform pins and provider/native contracts are unchanged; `into_service` and `budget_status` are additive library APIs.
- The protocol remains local-process only: no network transport, authentication, concurrent daemon, implicit persistent session, queue/priority scheduler, or cross-process resumption.

## 5. Ownership boundaries and known limitations

- **Ownership preserved:** RAMforge owns session orchestration, budgets, admission, association, lifecycle and local protocol; forgeCORE/native ownership (allocations, generations, leases, retention, synchronization, completion, copy/fork/COW, quarantine) is untouched. No forgeCORE/native/pin/manifest/artifact/Studio changes; no new handoff. Existing forgeCORE #20/#19 remain open (`evidence/provider-boundary-record-n41.md`).
- **Single session/single request:** one active session and one synchronous request at a time; no concurrency/queue/preemption; `session_cancel` acts between requests and explicit in-flight cancellation relies on existing cooperative cancel flag.
- **Completion/cancellation unloads the model/context** through existing cleanup rather than leaving detached loaded model state; a later session/direct load reloads through existing lifecycle. No session persistence, resume, checkpoint, fork/branch, or multi-session parallelism.
- **Open edge cases:** an internal `ExecutionSession::open` failure after creation leaves an active failed session requiring explicit `session_complete`/`session_cancel`; this is intentional to keep cleanup/state observable. Direct service state `model_loaded` (loaded without context) is not specially pre-transitioned by the protocol and may yield `session_open_failed`; normal `serve` startup provides a ready context and `session_open` after unload uses existing load/context path.
- **Resource budgets** are guard thresholds plus observed trends/peaks, not pre-reserved consumable quotas; remaining request/token/duration counters saturate at zero. Time budget is enforced at request boundaries.
- **Unverified status:** **no validation was executed**; implementation and added source tests are not compile- or runtime-verified. N4.0 remains unverified too. Production use requires the future validation pass below.

## 6. Validation explicitly not executed; future commands/questions

**N4.1 validation = NOT EXECUTED.** No tests, build/`cargo check`, Clippy/lints, rustfmt/format checks, benchmarks, model loads/inference, CUDA/GPU workloads, native verifier or hardware validation were run. N4.0/N4.1 have no validation results.

Exact future procedures and representative valid requests are in:
- `evidence/validation-plan-unexecuted.txt`
- `evidence/future-session-exchanges.jsonl`
- external `/home/neon/Documents/CODE LOCAL/forge/n4-1-evidence/verification/validation-not-executed.txt`

Future validation must first cover the combined N4.0+N4.1 diff:
1. `cargo check --workspace --all-targets --offline --locked`, Clippy, formatting/diff checks — expected exit 0/no new warnings. Focus on ownership enum/borrow changes in `service_server.rs`, `ExecutionSessionBudgetStatus` serde derives, and existing exhaustive matches if any signature changes.
2. Focused tests: `cargo test -p ramforge-runtime service_server::tests execution_session::tests bounded_generation::tests session_campaign::tests --offline --locked` (run separately as appropriate), including new session policy/request parsing/error-label tests.
3. Full workspace/fixture tests via `scripts/test.sh --workspace --offline --locked` and dense fixture `execution_session_fixture*`/`bounded_generation_fixture*`.
4. JSON-lines dense CPU fixture protocol runs using `future-session-exchanges.jsonl`: validate open/ID/status/request streaming+terminal shapes, remaining budget math, `max_requests` exhaustion, token budget pre-decode rejection and exhaustion, time/resource exhaustion, reset/release transitions, complete/cancel cleanup/return-to-direct, old-ID rejection, duplicate-session rejection, direct mutating `session_active` rejection, read-only access while active, cancel-during-request, cleanup failure observability.
5. Native/provider/artifact verifier and pins unchanged; optional GPU/hardware validation only in a separately authorized exclusive-GPU window (not required for N4.1 acceptance).
6. Questions to answer: do all N4.0/N4.1 sources compile cleanly? Do source tests pass and fixture tests preserve existing bounded/session behavior? Does `session_request` preserve deterministic seed/stop and timeout/resource/cancel semantics under session budgets? Do remaining request/token/duration budgets match exact counter transitions and never reset on exhaustion? Does cleanup verification pass and return service to direct mode? Do direct legacy commands remain unchanged with no active session while `session_active` rejects every bypass path?

## 7. Publication, integrity and Hub state

- **Implementation commit:** `1190397bfbb071e68a3e1ba9565784f3ad4a89bd` on top of public N4.0 `9d834918fe891beb229dd8d5b57ec6f85bfd6fa8`; provider/native/Cargo lock unchanged.
- **Docs/evidence commit:** this report, `docs/SERVICE_PROTOCOL.md`, tracked evidence, README/docs index/RUNTIME_OPERATIONS/roadmap updates; final local/origin/public HEADs and clean-worktree/zero-process integrity are recorded externally in `/home/neon/Documents/CODE LOCAL/forge/n4-1-evidence/verification/publication.txt` and `final-post-publish-integrity.txt`.
- **Hub:** RAMforge issue #58 (`N4.1 — Bounded ExecutionSession protocol over local JSON-lines service — RAMforge implementation/evidence`), Project #6 item `PVTI_lAHOBCifs84BwXpczhVpiWM` (RAMforge / Runtime / High / Feature / Owner RAMforge), synchronized to Done after publication. forgeCORE #20/#19 remain open; no new handoff.
- **Validation/process integrity:** clean worktree, no RAMforge process left; no validation binaries built or run; N4.0/N4.1 unverified status preserved.

## 8. Recommended next engineering step

1. **Authorize and execute the combined N4.0+N4.1 validation pass first** (compile/check/unit/workspace/fixture/JSON-lines protocol/native verifier) and fix any issues before adding further protocol surface or relying on either milestone.
2. After validation, the next generic opportunity is **concurrent bounded request queueing/priority scheduling over the single-context service** or explicit **session checkpoint/resume/context-branch integration** using provider-owned native state snapshot APIs, each requiring separate design, lifecycle/failure semantics and authorization; do not add a network daemon or provider-owned logic to RAMforge.
