# N6.0 — Bounded Session Checkpoints, Restore and Context Branching

**Date:** 2026-12-31  
**Repository:** RAMforge (`NeonMC23/RAMforge`) only.  
**Baseline public `main`:** `749fdbd4ba9e63b9cc21e15e169c309ec6219ca2` (N5.0 integrated CPU baseline; forgeCORE pin `10ed781afb45f712b7628a8b024ed6c9d2a79a70`).  
**Tracking:** RAMforge issue [#62](https://github.com/NeonMC23/RAMforge/issues/62); Project #6 item `PVTI_lAHOBCifs84BwXpczhW6TRM`.

> **Validation status update (2026-12-31):** the authorized CPU validation campaign subsequently completed and **PASSED** (check, Clippy 0 errors, focused native_kv_state 9/0, execution_session 4/0, service_server 13/0, request_scheduler 10/0, dependency contract 3/0, workspace 1,424/0/161, dense fixture suites, N6 JSON-lines 105/105, N5 regression 100/100, N4 regression 124/124, native CPU verifier exit 0). See `docs/research/N6_0_CPU_VALIDATION_CAMPAIGN_2026-12-31/README.md`. GPU/CUDA/hardware validation remains deferred.
>
> **Original implementation validation boundary:** at initial publication under the explicit source-only restriction, **NO compilation, build, unit/integration/workspace tests, Clippy, benchmarks, native patch replay, ABI probes, verification scripts, model loads, inference or GPU/hardware workloads were executed**. Static formatting (`rustfmt`) and `git diff --check` were executed. Runtime evidence at that point was source-level only; the authorized validation campaign above now supersedes the unexecuted status.

## 1. Selected architectural bottleneck and evidence

N4.0/N4.1 gave sessions shared budgets, bounded requests, context reuse and explicit reset; N5.0 added a bounded single-context request scheduler. However, a session still could not **capture, preserve and re-enter its current contiguous KV state**:

- `session_reset_context` reconstructs a fresh context and discards resident KV; long prompts/prefix work must be prefilled again.
- A session has only one resident context and no explicit state checkpoint; branching multiple continuations from the same prefix requires re-prefill or re-running requests.
- `NativeKvStateCache` already provides bounded host-RAM serialized native KV state snapshots with `SharedMemoryBudget` accounting, exact context compatibility keys, pinning/leases, LRU/reject eviction, restore/accounting and shutdown (`native_kv_state.rs`). It was used automatically for prefix caching/benchmarks and exposed as a service builder option, but was not part of `ExecutionSession` lifecycle or the local JSON-lines protocol.
- Provider-owned CUDA paged-KV state is owned by forgeCORE and cannot be exported/imported through generic state APIs; any checkpoint feature must fail closed there rather than bypassing provider contracts.

This makes explicit, bounded session checkpoint/restore/branching the highest-value next general-purpose runtime capability: it extends established `ExecutionSession` + `NativeKvStateCache` abstractions, improves long-lived/reset/recovery workflows, adds no multi-model/multi-context complexity, and requires no forgeCORE/native change.

## 2. Milestone delivered and concrete capabilities

- **Opt-in bounded per-session checkpoint cache** configured in `ExecutionSessionPolicy`:
  ```json
  {
    "max_requests": 64,
    "context_reuse": "allow_prefix_reuse",
    "checkpoint_cache": {
      "max_bytes": 67108864,
      "max_entries": 8,
      "max_snapshot_bytes": 33554432,
      "min_prefix_tokens": 4,
      "eviction_policy": "evict_unreferenced_lru"
    }
  }
  ```
  `checkpoint_cache` is optional/default `None`; validation requires `context_reuse = allow_prefix_reuse` and valid `NativeKvStateConfig` bounds. Session open requires prefix-reuse support on the service/architecture as before; cache creation fails open if its explicit `SharedMemoryBudget` cannot be created.
- **Explicit checkpoint lifecycle** (`ExecutionSession` methods and JSON-lines commands):
  - create: capture current contiguous native KV state for the exact resident token sequence into host-RAM snapshot; returns stable `checkpoint_id`, full token sequence, token count, snapshot bytes, compatibility key, cache stats/budget;
  - list: read-only bounded snapshot entries + cache accounting in any active session state;
  - restore: validate exact entry existence/context compatibility; restore into sequence 0, clear/replace current KV transactionally, install checkpoint tokens as the active reusable prefix, and report reset/restore/accounting facts;
  - release: free one retained host snapshot without altering live context KV.
- **Context branching:** restore a checkpoint, then submit a `session_request` whose token prompt starts with the checkpoint token sequence plus a new suffix (or exactly the checkpoint sequence). With session policy `allow_prefix_reuse`, the restored prefix is reused and only the new suffix is decoded, enabling repeated branches from one snapshot.
- **Reset/failure recovery:** restore is accepted in `ready` or `needs_context_reset`; in the latter case a fresh context is reconstructed first (reusing `reset_context`), then compatibility is rechecked and the snapshot imported. Native import/clear failures clear KV when possible and transition the session to `needs_context_reset`/`failed` fail-closed; compatibility/capacity/invalid-entry failures do not poison live KV.
- **Bounded cleanup:** `unload()` shuts down the session checkpoint cache, releases retained snapshots/budget charges, and records `SessionCheckpointCleanupReport` in the session snapshot; `session_complete`/`session_cancel` cleanup verification now also requires checkpoint cache cleanup success when configured.
- **Separate explicit host budget:** snapshot bytes are charged to the session checkpoint cache's `SharedMemoryBudget` (`kv:native_state:*` charges), with configured entry/byte/snapshot limits and LRU/reject policy; they are not silently folded into session request/token budgets or existing service prefix-cache state.
- **Provider fail-closed:** explicit checkpoints are rejected with `checkpoint_unsupported` while provider-owned CUDA paged-KV is active/configured; no generic state export/import or memory mutation bypass is introduced.

## 3. Design decisions and ownership boundaries

- **RAMforge owns** session policy, checkpoint cache budget/admission/lifecycle, context compatibility checks, token-sequence tracking, session protocol/reports/error mapping, cleanup verification and branch orchestration.
- **forgeCORE continues to own** native sequence-state export/import/clear, state safety, provider-owned paged-KV rejection, native context lifecycle and provider safety. N6.0 adds **no forgeCORE/native API, patch, pin or manifest change**; it uses existing pinned `10ed781...` contracts.
- **Compatibility key:** exact `NativeKvContextKey` equality is required (model path/size/params/vocab/layers/embedding/heads/context/sequence count/KV types/unified/flash-attn). Cross-model or changed-context snapshots fail `checkpoint_incompatible`.
- **Resident token tracking:** `ExecutionSession` records `active_kv_tokens` only after an accepted `Completed` bounded request with `Reusable` context disposition, computed as `prompt_tokens + token_ids[..continuation_tokens_decoded]` (the exact tokens decoded into KV; the final sampled token is not assumed decoded). Rejected pre-decode requests preserve prior resident state; failed/cancelled/reset/release-failure paths clear it. Checkpoint creation returns the exact tokens so clients can construct branch prompts.
- **Restore semantics:** restore replaces sequence-0 contiguous KV; it does not alter session request/token/duration counters or budgets. It requires `ready` or `needs_context_reset` (not exhausted/terminated/failed-other transitions). `session_request` with `ContextReusePolicy::FullKvReset` will still clear the restored prefix by explicit request; restoration is meaningful with service prefix reuse and session policy `allow_prefix_reuse`.
- **Default safety:** existing sessions with no `checkpoint_cache` are unchanged and checkpoint commands return `checkpoint_unsupported`; no new CLI flags, daemon, network, cross-process persistence or multi-context concurrency are introduced.
- **Protocol ordering:** checkpoint commands are session-scoped and are rejected by the existing `scheduler_busy` bypass protection whenever N5.0 scheduler work is active/queued.

## 4. Changed files and subsystems

- `crates/ramforge-runtime/src/native_kv_state.rs`: added `NativeKvStateCache::entry_info` and `lease_entry` (exact-entry pin/lease without lookup-counter mutation); added cache unit test for metadata/pinning/no-lookup-accounting/shutdown rejection.
- `crates/ramforge-runtime/src/inference_service.rs`: crate-private `native_kv_context_key`, `native_kv_checkpoint_unsupported_reason`, `store_native_kv_checkpoint`, `restore_native_kv_checkpoint` using existing cache/native state APIs and explicit KV clear/import rollback handling; no public service API change beyond crate-private helpers.
- `crates/ramforge-runtime/src/execution_session.rs`: `checkpoint_cache` policy field + validation; checkpoint report/error/cleanup types and schema version; cache initialization/shutdown; `active_kv_tokens` tracking; `create_checkpoint`, `list_checkpoints`, `restore_checkpoint`, `release_checkpoint`; snapshot cleanup field; policy/error-label unit tests.
- `crates/ramforge-runtime/src/service_server.rs`: `checkpoint_id` request field; `session_checkpoint_create/list/restore/release` handlers with structured result/error responses and session/budget snapshots; cleanup verification includes checkpoint cleanup; policy/request parsing and cleanup-failure unit tests.
- `crates/ramforge-runtime/src/lib.rs`: re-exports checkpoint schema/report/error types.
- `crates/ramforge-runtime/src/session_campaign.rs` and `crates/ramforge-runtime/tests/inference_service_real.rs`: existing `ExecutionSessionPolicy` literals updated with `checkpoint_cache: None`.
- `docs/SERVICE_PROTOCOL.md`, `README.md`, `docs/README.md`, `docs/roadmap/DEVELOPMENT_ROADMAP.md`: N6.0 protocol/status/index/roadmap documentation and evidence links.

## 5. Compatibility implications and known limitations

- Additive JSON-lines fields/commands and serde-defaulted `ExecutionSessionPolicy.checkpoint_cache` / `ExecutionSessionSnapshot.last_checkpoint_cleanup`; existing JSON clients and disabled-checkpoint sessions keep N4/N5/direct behavior. Rust code constructing `ExecutionSessionPolicy` literals without `..Default::default()` must add `checkpoint_cache: None` (or use Default); existing internal literals/tests were updated.
- Checkpoints are **process-local, session-owned host RAM snapshots**; they are not serialized across process restart, not durable files, not shared across independent `InferenceService`/session instances unless separately attached externally, and die on session unload/cleanup. Cache LRU may evict old unpinned entries under pressure; restore then returns `checkpoint_not_found`.
- Only contiguous native KV state supported by forgeCORE `seq_state_size`/`export_seq_state`/`import_seq_state`; provider-owned CUDA paged-KV and hybrid non-KV architectures without prefix-reuse capability fail closed (`checkpoint_unsupported`). CUDA/GPU checkpoint parity is not claimed.
- Checkpoint restore is a synchronous session operation and has no executor preemption; it is not allowed during scheduler busy work. It restores KV state but not tokenizer/sampler RNG state, session counters, budget consumption, mapping residency or native context identity; compatibility requires same model/context geometry.
- Running N6.0 has not been compiled or tested; all runtime behavior claims are source-level confidence only.

## 6. Added regression coverage (UNEXECUTED)

Added but **not executed**:
- `native_kv_state::tests::entry_info_and_lease_entry_pin_exact_snapshot_without_lookup_accounting` (metadata, pin count, no lookup accounting, shutdown refusal while pinned, unknown entry).
- `execution_session::tests::session_checkpoint_policy_requires_prefix_reuse_and_valid_cache_config` (policy validation and checkpoint error labels).
- Updated `execution_session::tests::session_policy_validation_rejects_invalid_bounds` for the new field.
- `service_server::tests::session_checkpoint_policy_and_request_fields_parse` (policy/checkpoint cache JSON, invalid prefix policy, checkpoint_id parsing).
- Updated `service_server::tests::session_cleanup_verification_detects_errors_and_residual_state` with checkpoint cleanup failure verification.
- Deferred protocol/branch validation plan and JSON-lines exchange set: `evidence/validation-plan-unexecuted.txt`, `evidence/future-checkpoint-exchanges.jsonl`.

## 7. Deferred validation commands and external prerequisites

**No validation was run.** Required future commands (run separately after authorization, with `--offline --locked`; use a clean 16-patch CPU native tree, e.g. `/var/tmp/ramforge-native-n50-cpu16`, and `FORGE_TEST_MODEL` dense fixture; do not touch canonical old 14-patch native tree):

```sh
cargo check --workspace --all-targets --offline --locked
cargo clippy --workspace --all-targets --offline --locked
cargo test -p ramforge-runtime --lib native_kv_state::tests --offline --locked
cargo test -p ramforge-runtime --lib execution_session::tests --offline --locked
cargo test -p ramforge-runtime --lib service_server::tests --offline --locked
cargo test -p ramforge-runtime --lib request_scheduler::tests --offline --locked
env -u FORGE_TEST_MODEL bash scripts/test.sh --workspace --offline --locked
cargo test -p ramforge-runtime --test inference_service_real bounded_generation_fixture --offline --locked -- --ignored
cargo test -p ramforge-runtime --test inference_service_real execution_session_fixture --offline --locked -- --ignored
cargo test -p ramforge-runtime --test inference_service_real prefix_reuse_matches_fresh_generation --offline --locked -- --ignored
cargo test -p ramforge-runtime --test forgecore_dependency_contract --offline --locked
bash scripts/verify-native-r124.sh --root /var/tmp/ramforge-native-n50-cpu16 --skip-cuda
```

Then run a dense CPU JSON-lines validation using `serve --stdio --prefix-reuse` and `future-checkpoint-exchanges.jsonl` (checkpoint create/list/restore/branch/release/cleanup, restored prefix reuse >0, identical greedy outputs vs fresh branch baseline, `checkpoint_incompatible` on changed context/policy, `checkpoint_unsupported` when cache disabled or provider paged-KV active, `scheduler_busy` while scheduler active, legacy sessions unchanged). Archive all logs and update this report status and Hub item only after execution.

## 8. Publication and next step

- Implementation/docs commits, final RAMforge HEAD, branch/worktree/remote and external publication/integrity records are recorded in `/home/neon/Documents/CODE LOCAL/forge/n6-0-checkpoint-evidence/verification/`.
- Branch/worktree at implementation: `main` / `/home/neon/Documents/CODE LOCAL/forge/RAMforge`; preserve canonical native/forgeCORE trees unchanged.
- Next logical step: authorize and execute the deferred N6.0 CPU validation (including the future JSON-lines checkpoint/branch campaign), then consider durable checkpoint export/import or resource-aware scheduler admission/fairness aging as a separate milestone; do not add multi-context or GPU checkpoint claims without evidence and ownership review.

## 9. Authorized CPU validation result (2026-12-31)

The authorized CPU validation campaign passed on final source state (validation
fix commit `cb68a22`): check exit 0; Clippy 0 errors/190 pre-existing warning
lines; focused tests native_kv_state 9/0, execution_session 4/0, service_server
13/0, request_scheduler 10/0, dependency contract 3/0; workspace 1,424 passed
/ 0 failed / 161 ignored across 48 suites; fixture suites bounded 3/0, session
8/0, prefix reuse 1/0, cancellation 1/0; N6 JSON-lines 105/105; N5 regression
100/100; N4.0/N4.1 regression 124/124; native CPU verifier exit 0; git diff
--check exit 0; no N6-added rustfmt diff. Full report and evidence:
`docs/research/N6_0_CPU_VALIDATION_CAMPAIGN_2026-12-31/README.md` and external
`/home/neon/Documents/CODE LOCAL/forge/n6-0-validation-evidence/`. GPU/CUDA/
hardware validation remains Deferred / Not tested.
