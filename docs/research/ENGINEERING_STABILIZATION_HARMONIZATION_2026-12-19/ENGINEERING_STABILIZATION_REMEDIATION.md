# Engineering Stabilization & Harmonization — Remediation Report

**Campaign:** ENGINEERING-STABILIZATION-HARMONIZATION (2026-12-19)  
**Repository:** `NeonMC23/RAMforge` only  
**Baseline revision:** `1bb3cfe94ad9a4e6fdbdf60f5485ae6823b38d3e` (see [`ENGINEERING_STABILIZATION_AUDIT.md`](ENGINEERING_STABILIZATION_AUDIT.md))  
**forgeCORE dependency pin:** `55166f98327187c45be245c7b734e90555ab2192` (unchanged)  
**Native substrate:** llama.cpp/ggml `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + 13 forgeCORE patches / 29 changed files (read-only verified)  
**Manual validation:** **NOT TESTED**

## 1. Remediation commits

| Commit | Scope | Findings addressed |
|---|---|---|
| `1576478` (`15764784ea4f748debf25fb64e2e024632ddabec`) | Phase 1 baseline audit document | F-001..F-022 baseline |
| `952d0c0` (`952d0c090420bd2cf9cb00a8ae5a4e4d9e81c013`) | Supervisor journal lock ownership, load ordering, journal tail/sequence integrity | F-001, F-003, F-004 |
| `e13b096` (`e13b096470355ef6e65fde3fc84af5d027c93010`) | Host-staging error propagation, pinned buffer ownership, stage/commit/abort cleanup and verified rollback | F-002, F-005, F-006, F-007 |
| `60c0ee3` (`60c0ee331bbe455b6c7abdf24c5c23db3689aa0a`) | Prefix-cache epoch invalidation; continuous release-failure tracking | F-008, F-009 |
| `d0cd20d` (`d0cd20d95b3229f79107fb69f1f257051145e0ae`) | CUDA deferred release/drain, handler Drop and lock-poison cleanup, static expert window rollback, CPU dynamic generation/counters/retention, ForgeCore adapter device placement, overwrite quiescence | F-010, F-011, F-012, F-013, F-014, F-015 |
| `bf7a4b7` (`bf7a4b7f05c77fe653d4cc7c20bee1b5886161e8`) | Async streaming pin/cancellation/accounting cleanup; paged-KV COW rollback, host COW buffer restore, release ordering/drain; budget poison recovery | F-016, F-017, F-018, F-019, F-020, F-021, partial F-022 |
| `ada97e4` (`ada97e48a92b687b67420f11fccc734baacbb253`) | Refine overwrite quiescence: active native operations/leases only, preserve persistent tensor bindings | F-013 |
| `6a0e907` (`6a0e9078305928700bb449352bf7b0de0d6c9c8a`) | Align native verification script, reference CUDA artifact hash, current pin/roadmap status | P3 tooling/docs |

## 2. Finding-by-finding status

Status vocabulary: **Fixed (source + test)**, **Fixed (source, no dedicated regression)**, **Partially fixed**, **Deferred**.

### P0

- **F-001 — Fixed (source + test), `952d0c0` (`952d0c090420bd2cf9cb00a8ae5a4e4d9e81c013`).**
  `JournalLock` now holds an OS advisory exclusive `File::try_lock()` for its lifetime. Reclamation is driven by lock availability (process exit/kill releases the kernel lock), never by lock age; the lock file is never unlinked on release and locked inode identity is verified against the path after acquisition. `status` reports `stale=true` only when the file is actually unlockable. Tests in `runtime_intel::supervisor::tests`: `live_owner_lock_is_never_stale_by_age_and_release_keeps_ownership_safe`, plus existing second-writer/stale-dead-PID tests. Hook names `lock-release-before-unlink`/`after-unlink` are retained for fault-injection/test compatibility; their semantics now delimit OS-lock release, not file unlink.
- **F-002 — Fixed (source + test), `e13b096` (`e13b096470355ef6e65fde3fc84af5d027c93010`).**
  `read_file_groups` now checks `state.queue.error` after joining workers and returns the recorded read error instead of success; lock poisoning after join is explicit. Test `parallel_read_group_short_read_is_reported_as_error` in `host_staging`.

### P1

- **F-003 — Fixed (source + test), `952d0c0` (`952d0c090420bd2cf9cb00a8ae5a4e4d9e81c013`).** `RuntimeSupervisor::load` acquires the journal lock before reading the snapshot/journal. Covered by assertion in `live_owner_lock_is_never_stale_by_age_and_release_keeps_ownership_safe` (missing snapshot + held lock returns the lock-conflict error, not a snapshot read).
- **F-004 — Fixed (source + tests), `952d0c0` (`952d0c090420bd2cf9cb00a8ae5a4e4d9e81c013`).** `DurableJournal::open` parses newline boundaries from raw bytes, distinguishes malformed lines vs unterminated trailing fragments, records a repair marker without mutating on read-only open, and fixes duplicate/gap/out-of-order accounting. `repair_trailing_incomplete` truncates the torn tail under lock; `append_with_hook` repairs the boundary before writing and writes json+newline in one buffer. `start_with_config`/`recover_with_hook` repair after opening under the lock. Tests: `journal_reports_and_repairs_torn_trailing_fragments`, `journal_diagnostics_distinguish_duplicates_gaps_and_out_of_order`, existing round-trip/checksum test.
- **F-005 — Fixed (source; hardware test added but not executable with available fixture), `e13b096` (`e13b096470355ef6e65fde3fc84af5d027c93010`).**
  `stage_layer_data` evicts any layer that failed after native `stage_layer_cuda` and reports eviction failures. `replace_staged_layers` verifies the native staged layer set matches the old selection after rollback before returning `rolled_back=true`; mismatches fail closed. `prepare_staged_pipeline` discards pending layers on every post-stage failure and combines cleanup errors. Added ignored test `post_stage_failure_evicts_partial_layer_and_rolls_back` in `crates/ramforge-cli/tests/staging_lifecycle.rs`; attempted execution with the tiny fixture failed before reaching staging because that fixture lacks layer 2/preflight metadata (test environment/fixture mismatch, not a pass).
- **F-006 — Fixed (source; no dedicated regression), `e13b096` (`e13b096470355ef6e65fde3fc84af5d027c93010`).** `HostReadJob::prepare` returns the owned pinned buffer on every error path; callers release it through `PinnedPool`. `PinnedPool::release` no longer pushes a zero-capacity idle entry or silently under-subtracts when `info()` fails; it fails closed by releasing the buffer and retaining the charge. Direct ownership regression test not added.
- **F-007 — Fixed (source; hardware tests unexecuted), `e13b096` (`e13b096470355ef6e65fde3fc84af5d027c93010`).** `commit_staged_pipeline` validates session/engine before taking pending state, returns host buffers to the pool on transfer/query/wait/invalidation/commit failures, attempts pending discard with error propagation, and marks the service `Failed` when commit/discard is unverified. `abort_staged_pipeline` handles wait/finish/discard failures, releases buffers, and fails closed on cleanup failure. Existing ignored lifecycle tests remain the future hardware coverage; no hardware commit/abort failure injection was executed in this campaign.
- **F-008 — Fixed (source + test), `60c0ee3` (`60c0ee331bbe455b6c7abdf24c5c23db3689aa0a`).** `prefix_cache` is invalidated in `unload`, `load`, `create_session`, sequence probe/generation, contiguous probe, paged-generate entry, batched generate, continuous generate, speculative start, and at entry to both `generate`/`generate_speculative` paths (re-stored only after success when `prefix_reuse` applies). Unit test `prefix_cache_is_invalidated_at_session_and_model_epoch_boundaries` in `inference_service`; existing model-backed tests remain unexecuted in this campaign.
- **F-009 — Fixed (source + test), `60c0ee3` (`60c0ee331bbe455b6c7abdf24c5c23db3689aa0a`).** Continuous session tracks `unreleased_sequences` when `release_sequence` fails, includes them in `sequences_remaining`/reconciliation status/checks, and reports `RecoveryRequired` for release or reservation failures on completion, cancellation, step-failure, output-mismatch, sampling-failure and budget-exhaustion paths. Test `release_sequence_failure_is_tracked_and_not_reported_reconciled`.
- **F-010 — Fixed (source + fixture tests), `d0cd20d` (`d0cd20d95b3229f79107fb69f1f257051145e0ae`).** Deferred CUDA release marks the device-budget reservation pending exactly once at deferred registration; `finalize_pending_release` no longer calls `mark_pending_release` again and uses `finalize_release` (which accepts committed or pending-release). Failed drain entries and owners are retained for retry instead of dropped; pending transition errors still enqueue the entry fail-closed. Fixture CUDA dynamic tests passed normally; the deferred-completion branch itself remains without dedicated hardware fault injection. No bridge-level external drain API was added (upgrade/API surface note; handlers drain at demand/release/drop boundaries).
- **F-011 — Fixed (source; fixture normal path passed), `d0cd20d` (`d0cd20d95b3229f79107fb69f1f257051145e0ae`).** Post-build lock-poison path now cleans resources, retains failures, cancels cache window with error aggregation. Cleanup failures are retained in `pending_cleanup` and retried on later demand/release. `Drop` drains releases, records unreconciled resources/pending cleanup/pending releases/cancellation failures, and keeps budget charges fail-closed rather than pretending cleanup. Poison/Drop failure paths have no dedicated injected test; CUDA fixture callback/service tests passed.
- **F-012 — Fixed (source; no dedicated regression), `d0cd20d` (`d0cd20d95b3229f79107fb69f1f257051145e0ae`).** `bind_static_experts` cancels the cache window on `expert_info`, missing/failed-resident-segment and bind errors (with rollback failure aggregation); `complete_expert_window` errors are surfaced explicitly. No new injected `expert_info`/missing-segment hardware test was run.
- **F-013 — Fixed (source + fixture test), `d0cd20d` (`d0cd20d95b3229f79107fb69f1f257051145e0ae`) then refined in `ada97e4` (`ada97e48a92b687b67420f11fccc734baacbb253`).** `write_resource_bytes` checks owner-buffer active operations, native per-resource streaming observations (active readers/writers/in-flight operations/release-requested), and session aggregate streaming state before overwrite; persistent tensor bindings are allowed at a synchronized quiescent boundary because overwrite is defined for installed bindings between decodes. Fixture `cuda_external_experts_tiny_qwen2moe_quiescent_boundary_consumption` passed (2/2 test in that suite), including in-place overwrite after synchronized decode and changed logits.
- **F-014 — Fixed (source + test), `d0cd20d` (`d0cd20d95b3229f79107fb69f1f257051145e0ae`).** `load_for_execution_with_options` rejects non-CPU execution selection when `gpu_layers==0`, rejects CPU selection when `gpu_layers>0`, and requires the resolved GPU registry index to be among requested model device indices. Test `gpu_selection_cannot_silently_load_cpu_or_mismatched_gpu_placement` in `forgecore` verifies all three mismatches fail with `Configuration` before model loading.
- **F-015 — Fixed (source + fixture tests), `d0cd20d` (`d0cd20d95b3229f79107fb69f1f257051145e0ae`).** CPU dynamic handler tracks binding generation from outcomes and passes the exact expected generation for bind/unbind/unregister; `record_failure` increments both `demand_requests` and `demand_failures`; `external_bytes` is summed from resources independent of observation success; failed native cleanup/budget release retains resources for retry and Drop reports fail-closed residue. Fixture CPU dynamic tests `dynamic_expert_tiny_qwen2moe_callback_scoped_cpu_consumption` and `dynamic_expert_service_integration_tiny_qwen2moe` passed; DeepSeek test returned early without `FORGE_TEST_MODEL` and is not claimed.
- **F-016 — Fixed (source; existing async tests pass), `bf7a4b7` (`bf7a4b7f05c77fe653d4cc7c20bee1b5886161e8`).** Async worker `Resident` reservation outcome now applies `pin_on_publish` pins to `WeightStreamingManager` (with rollback of partial pins on error) before terminal `Resident`. No dedicated resident-hit race test was added; existing async streaming lifecycle tests pass.
- **F-017 — Fixed (source; existing cancellation tests pass), `bf7a4b7` (`bf7a4b7f05c77fe653d4cc7c20bee1b5886161e8`).** Submission no longer coalesces into an in-flight entry whose `cancel` flag is set; it returns an explicit retryable `AsyncFailure` instead of inheriting the cancellation. No dedicated cancelled-coalescing test was added.
- **F-018 — Fixed (source + test), `bf7a4b7` (`bf7a4b7f05c77fe653d4cc7c20bee1b5886161e8`).** `SharedMemoryBudget::lock_budget` recovers a poisoned mutex so cleanup can run; async job cleanup uses poison-recovering manager locks; post-reservation work is wrapped in `catch_unwind` with fail-closed abort of any still-owned reservation; publish/abort accounting mismatch branches remove the record and release charge names best-effort without panic. Test `shared_budget_recovers_lock_after_closure_panic_for_cleanup`; existing async failure/panic tests pass. Mismatch cleanup is source-verified without a dedicated corrupted-ledger test.
- **F-019 — Fixed (source; no dedicated injection test), `bf7a4b7` (`bf7a4b7f05c77fe653d4cc7c20bee1b5886161e8`).** `cuda_paged_kv::prepare_cow_write` retains allocated destination blocks fail-closed when a native COW report mismatch requires restore and the native table restore failed; it no longer releases blocks that the native table may still reference. It also propagates native observation errors instead of treating them as mutable. Existing paged-KV unit/source tests compile and pass; restore-failure injection requires native mismatch/fault and was not executed.
- **F-020 — Fixed (source; existing host tests pass), `bf7a4b7` (`bf7a4b7f05c77fe653d4cc7c20bee1b5886161e8`).** `paged_kv::append_token` validates old slot existence and K/V lengths before taking the destination buffers; after the take, copy/store paths restore buffers or return without leaving empty slot vectors/orphan refs. Existing host paged-KV tests pass; dedicated injected missing-slot/size-mismatch test not added.
- **F-021 — Fixed (source; fixture paged-KV tests not rerun), `bf7a4b7` (`bf7a4b7f05c77fe653d4cc7c20bee1b5886161e8`).** Paged-KV release performs the budget transition before block mutation/finalization ordering as feasible; `drain_pending_releases` no longer returns on the first `Failed` completion and drains other pending blocks, returning an aggregated error while leaving failed blocks visible/charged. Dedicated Failed-completion hardware injection remains untested; existing lib tests pass.
- **F-022 — Partially fixed / remaining P2 deferred.** Fixed opportunistically: paged-KV native observation error propagation; shared budget poison recovery; fail-closed pinned pool release; deterministic paged-KV budget-exhaustion test bound. Deferred items and rationale are listed in §4.

## 3. Validation executed for this campaign

All commands were run on the current worktree at `ada97e4` (`ada97e48a92b687b67420f11fccc734baacbb253`) (docs/tooling commit follows). No model downloads, copies, conversions, deletions or OS/driver/package changes were made. Local toolchain/fixture paths are intentionally omitted from this public report.

| Check | Result |
|---|---|
| `cargo check --workspace --all-targets` | **Passed**, exit 0 |
| `cargo clippy --workspace --all-targets --locked` | **Passed**, exit 0; existing non-fatal warnings remain (unused `mut` in preflight, unused optional dependencies in `ramforge-core`, CLI style warnings) |
| `cargo test --workspace --locked` | **Passed**: **1273 passed / 0 failed / 138 ignored** across 45 top-level summaries (run after code remediation before final doc-only changes) |
| `scripts/verify-native-r124.sh --root "$FORGE_LLAMA_DIR"` | **Passed**, exit 0: pinned upstream `7fe450e...`, 29 changed files / 13-patch series, critical source hashes, CPU libraries, CUDA artifact SHA `3e7319f0...`, 7 required symbols |
| `scripts/verify-native-r124.sh --root "$FORGE_LLAMA_DIR" --skip-cuda` | **Passed**, exit 0 |
| Focused supervisor/journal tests | **34 passed / 0 failed** |
| Focused host-staging tests | **5 passed / 0 failed** |
| Focused shared-budget tests | **5 passed / 0 failed** (includes poison-recovery test) |
| Focused inference-service unit tests | **10 passed / 0 failed** |
| Focused continuous-session unit tests | **21 passed / 0 failed** |
| Focused paged-KV host unit tests | **24 passed / 0 failed** (includes deterministic budget-exhaustion test) |
| Focused ForgeCore adapter unit tests | **7 passed / 0 failed** |
| Async streaming filtered unit tests | **9 passed / 0 failed** |
| Fixture real-CUDA callback-demand tests (`cuda_dynamic_expert_real`, tiny fixture) | **2 passed / 0 failed** |
| Fixture real-CUDA quiescent external-expert tests (`cuda_external_experts_real`, tiny fixture) | **2 passed / 0 failed** (includes quiescent overwrite + validation rollback) |
| Fixture CPU dynamic-expert tests (`dynamic_expert_real`, tiny fixture) | **2 passed / 0 failed**; DeepSeek real-model test skipped (no `FORGE_TEST_MODEL` supplied) and not claimed |
| Staging lifecycle post-stage-failure hardware test | **Not validated**: attempted with the tiny fixture, which lacks layer 2/preflight metadata; test returned before staging. Manual/hardware coverage remains open |
| Manual validation | **NOT TESTED** |

## 4. Deferred P2/P3 items and justification

These are recorded in the baseline (`F-022` and P2/P3 sections) and were not silently claimed fixed. They are deferred because they require either fault-injection test infrastructure, API/contract decisions outside this campaign, or are lower-risk diagnostic/rare-path issues after higher-severity P0/P1 ownership/state fixes:

- `expert_cache.rs`: token-mismatch removal ordering/pin cleanup, synchronous prefetch capacity check with async reserved bytes, cleanup-error propagation.
- `host_staging.rs`: checked arithmetic in group/sum construction; single-group outstanding-limit semantics; read-only host buffer ownership refactor for capacity tracking across release (current release fail-closed instead of corrupting).
- `datasource.rs`: uninitialized spare-capacity `&mut [u8]` validity (requires API/layout change) and overlap/duplicate descriptor validation.
- `async_streaming.rs`: shutdown timestamp capture ordering relative to submit; test coverage for poisoned manager/reservation mismatch paths.
- `runtime_intel/streaming.rs`: explicit `chunk_bytes` platform/allocation bound.
- `paged_kv.rs`/`native_kv_state.rs`/`cuda_paged_kv.rs`/`gpu_operational.rs`/`gpu_admission.rs`: remaining transactional mutation ordering, shutdown flag/rollback, native completion failed-state modeling, context-drop finalization assumptions, admission readiness validation, ignored drain error propagation in paged-generate paths, budget ID saturation.
- `supervisor.rs`/docs: historical handoff documents retain dated "stale lock reclaim"/50/60-minute ownership wording; release hook names retain `unlink` for test compatibility although unlink no longer occurs. Baseline audit records them as historical context; no broad rewrite of old handoff files.

## 5. Remaining limitations and non-claims

- No async SSD→RAM→VRAM pipeline, transfer scheduler, prefetch/overlap implementation, or speculative future-pipeline API was added.
- No forgeCORE, RAMforge-Studio, root Forge, or llama.cpp/ggml source was modified; forgeCORE pin remains `55166f98327187c45be245c7b734e90555ab2192`.
- Hardware validation is limited to fixture callback/quiescent tests listed above; staging rollback/commit failure paths, deferred-release failure injection, CUDA paged-KV real lifecycle after release-ordering changes, and real-model manual validation were not rerun. Historical evidence from earlier campaigns remains historical and is not re-labelled as current-campaign hardware proof.
- Manual validation remains **NOT TESTED**.
