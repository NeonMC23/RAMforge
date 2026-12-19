# Engineering Stabilization & Harmonization — Phase 1 Baseline Audit

**Campaign:** ENGINEERING-STABILIZATION-HARMONIZATION (2026-12-19)  
**Repository:** `NeonMC23/RAMforge` only (read-only audit of all other repositories)  
**Baseline revision:** `main` `1bb3cfe94ad9a4e6fdbdf60f5485ae6823b38d3e` (clean worktree before this campaign)  
**forgeCORE dependency pin:** `55166f98327187c45be245c7b734e90555ab2192` (declared in `Cargo.toml`, `Cargo.lock`, and `crates/ramforge-runtime/tests/forgecore_dependency_contract.rs`; unchanged)  
**Audit date:** 2026-12-19  
**Mode:** read-only static audit of current source, manifests, documentation and scripts. No source/model/OS changes, no model loads, no test execution during Phase 1.  
**Manual validation:** **NOT TESTED** (this campaign has not executed manual validation; hardware tests from earlier campaigns at this revision are historical evidence only and are not re-claimed here).

## 1. Scope and evidence classification

Audited areas inside RAMforge:

- Supervisor/journal persistence: `crates/ramforge-runtime/src/runtime_intel/supervisor.rs`, `reconciliation.rs`, `adaptation.rs`.
- Inference/session lifecycle, prefix cache, staged pipeline, paged-KV service wrappers: `crates/ramforge-runtime/src/inference_service.rs`, `gpu_operational.rs`, `cuda_paged_kv.rs`.
- Host staging and weight streaming: `crates/ramforge-runtime/src/host_staging.rs`, `weight_streaming.rs`, `async_streaming.rs`, `expert_cache.rs`, `shared_budget.rs`, `datasource.rs`.
- Expert bridges: `expert_boundary.rs`, `dynamic_expert.rs`, `cuda_dynamic_expert.rs`, `cuda_external_experts.rs`, `forgecore.rs`.
- Continuous batching accounting: `runtime_intel/continuous.rs`.
- Tooling/docs/revision constants: `scripts/verify-native-r124.sh`, `crates/ramforge-runtime/src/gpu_runtime.rs`, `README.md`, `docs/FORGECORE_INTEGRATION.md`, `docs/roadmap/DEVELOPMENT_ROADMAP.md`.

Evidence classes used in this document:

- **Verified (source trace):** defect reproduced by reading the exact current file/line path at `1bb3cfe`; the failing control/data flow is stated in the finding.
- **Ownership:** `RAMforge` unless explicitly stated. forgeCORE is read-only for this campaign; where a defect depends on a forgeCORE contract, the finding says so.
- **Historical hardware evidence:** tests previously executed at this baseline are listed only as context for regression scope, not as proof of the current audit's fixes.
- **Not tested in this phase:** no compilation/tests were run in Phase 1; every remediation must add/extend focused tests and run them.

## 2. Findings baseline (ordered by severity)

### P0

#### F-001 — P0 — Supervisor journal lock stolen from a live owner by age; release unlinks another owner's lock
- **Owner:** RAMforge. **Path:** `crates/ramforge-runtime/src/runtime_intel/supervisor.rs:487-605`.
- **Trace:** `JournalLock::status_with_stale` marks a lock stale when `now - acquired_at_unix_ms > stale_after_ms` (`:567-572`) even if the owning PID is alive. `JournalLock::acquire` then unconditionally `remove_file`s the lock path and retries (`:523-530`). `release_with_hook` unconditionally removes the path (`:591-598`) without checking ownership.
- **Failure mode:** a live supervisor holding the journal lock longer than the stale window (10 min default caller value) can have its lock deleted by another supervisor, producing two simultaneous writers to the append journal/snapshot; the original owner can later unlink the new owner's lock. Violates single-writer ownership and can corrupt journal/snapshot state.
- **Test gap:** `second_writer_is_rejected_and_lock_recovers_after_drop` and `stale_lock_is_reclaimed` only cover same-process drop and a dead-PID lock file. No live-owner-older-than-window test, no ownership-token test.
- **Planned remediation:** kernel-backed advisory file lock (`File::try_lock` on the lock file, held for the lifetime of `JournalLock`), reclaim only when the OS lock is obtainable (dead/orphan owner) or a verified stale/incomplete file cannot be locked; never reclaim by age; never unlink a lock file owned by another process. Keep status diagnostics (`pid`, `acquired_at_unix_ms`, `stale`) meaningful under the new lock.

#### F-002 — P0 — Multi-worker host staging silently discards read errors and reports success
- **Owner:** RAMforge. **Path:** `crates/ramforge-runtime/src/host_staging.rs:367-463` (error stored at `:437-439`; workers return `Ok(())` at `:441-443`; join loop at `:447-457`; queue error never inspected at `:461-462`).
- **Trace:** when `workers > 1`, a failed `pread`/short read/open stores `queue.error = Some(error)` and the worker exits `Ok(())`. `join()` therefore returns `Ok(Ok(()))`, the outer loop leaves `error = None`, and after the scope the function reads only `queue.peak`, returning `Ok((groups.len(), peak))`.
- **Failure mode:** short/failed reads in concurrent host staging are reported as successful reads; stale/partially-filled pinned host bytes are then submitted to the GPU (`inference_service.rs:4952-4968`, `5043-5067`). This silently corrupts model weights and defeats upstream read validation.
- **Test gap:** `host_staging.rs:692-742` covers only successful multi-worker reads; no failing multi-worker test.
- **Planned remediation:** propagate `queue.error` after joining workers and never return success if any worker recorded an error or panicked; add a deterministic multi-worker failure test (e.g., truncated file/short read) asserting `Err`.

### P1

#### F-003 — P1 — `RuntimeSupervisor::load` reads snapshot before acquiring the journal lock
- **Owner:** RAMforge. **Path:** `crates/ramforge-runtime/src/runtime_intel/supervisor.rs:1642-1657` (snapshot load `:1647-1648`, lock acquire `:1649`).
- **Failure mode:** a second process can load a snapshot concurrently with a live writer, then acquire the lock after the writer persists a newer sequence; the loaded stale state is used for subsequent operations/overwrites. `start_with_config` correctly locks first (`:1512-1514`), `recover_with_hook` locks first (`:3650-3653`).
- **Planned remediation:** acquire the journal lock before opening the journal/loading the snapshot in `load`.

#### F-004 — P1 — Durable journal accepts torn/unterminated tails, appends without a record boundary, and misclassifies sequence anomalies
- **Owner:** RAMforge. **Path:** `crates/ramforge-runtime/src/runtime_intel/supervisor.rs:635-772`.
- **Trace:**
  - `open` uses `BufReader::lines()` (`:654-690`), which accepts a final line without a newline; a malformed unterminated tail increments both `corrupt_records` and `trailing_incomplete` (`:662-670`) but leaves the file bytes untouched.
  - `append_with_hook` opens the file in append mode and writes JSON bytes and newline in two separate `write_all` calls (`:754-762`) without checking whether the existing file ends with a newline. If a torn tail exists, the new valid record is concatenated onto the torn line and becomes unreadable on the next open, losing a synced record.
  - Sequence diagnostics: duplicate check (`:681-686`) is unreachable for adjacent duplicates because `< expected_sequence` (`:677-680`) increments `out_of_order_records` and `continue`s first; gaps (`sequence > expected_sequence`) are silently accepted without diagnostic.
- **Planned remediation:** parse journal bytes by newline boundaries, distinguish newline-terminated malformed lines from an unterminated tail; under mutation (`append_with_hook`), repair/truncate the torn trailing bytes at the last newline before writing (read-only `open` remains non-mutating); write record+newline in one buffer/write; fix duplicate/out-of-order/gap accounting.

#### F-005 — P1 — Staged layers leak on failures after native `stage_layer_cuda` (replace rollback can report `rolled_back=true` with partial layers)
- **Owner:** RAMforge. **Path:** `crates/ramforge-runtime/src/inference_service.rs:5199-5405` (rollback `:5332-5368`), `stage_layer_data:7335-7427`, and `prepare_staged_pipeline:4632-4996`.
- **Trace:**
  - `stage_layer_data` calls `session.stage_layer_cuda(layer)` at `:7364-7366`, then can fail afterward on tensor enumeration/pool acquire/read/submit/wait/info (`:7367-7416`). Callers treat that layer as not staged. In `replace_staged_layers`, only layers pushed into `staged_now` are evicted on failure (`:5277-5318`, `:5335-5337`); a layer that failed after native staging remains active. Rollback then skips old layers for which `session.staged_layer_info(layer).is_ok()` (`:5339-5342`), and computes `restored = statuses_for_layers(session, &old_layers)` (`:5358`) without verifying the session has no extra active layers; if no restage call returned an error, it reports `rolled_back: true` (`:5359-5360`) even though the partially staged new layer remains active and `self.staged_layers` is stale.
  - `prepare_staged_pipeline` stages pending layers in a loop (`:4775-4801`), then has fallible operations before/while constructing `PendingPipeline`: `pending_tensor_count/pending_tensor_info` (`:4804-4818`), pool `acquire`/`host.info` (`:4870-4874`, `:4932`), `HostReadJob::prepare` (`:4875-4888`), `read_tensors_into_host` (`:4933-4948`), submit (`:4952-4961`), and `wait_started` (`:4964-4966`). Several error paths return with `?` or miss `discard_pending_cuda()`/host release: tensor enumeration `?` (`:4808-4818`), pool acquire `?` (`:4870`, `:4932`), `host.info` `?` (`:4871-4874`), `read_tensors_into_host` Err (releases host at `:4945` but never discards pending layers), and `wait_started` Err (`:4964-4966`, no host release, no discard). The `HostReadJob::prepare` error path consumes the pooled `StagingBuffer` by value (see F-006).
- **Planned remediation:** make each post-stage failure path clean up fully (discard pending layers and release pool buffers, reporting secondary failures) and never leave a failed layer staged; in `replace_staged_layers`, evict the layer being attempted on any post-stage failure, validate the exact resident/staged layer set after rollback (no extra layers, all old layers present) before reporting `rolled_back=true`, else fail closed.

#### F-006 — P1 — Pinned staging pool accounting leaks on `HostReadJob::prepare` error and on buffer-release metadata failure
- **Owner:** RAMforge. **Path:** `crates/ramforge-runtime/src/host_staging.rs:136-177`, `478-542`; caller `inference_service.rs:4870-4888`.
- **Trace:** `HostReadJob::prepare` takes `host: StagingBuffer` by value and returns `Err` on non-file-backed specs (`:487-492`), `host.info()` error (`:494-497`), or capacity mismatch (`:498-502`); the buffer is dropped without returning to `PinnedPool`, leaving `in_use_bytes` charged and losing a pooled buffer. `PinnedPool::release` derives capacity from `buffer.info()` with `unwrap_or(0)` (`:169`); on info failure it subtracts 0 and can push a zero-capacity entry into `idle` while releasing the buffer.
- **Planned remediation:** return ownership on `prepare` error (or validate before taking the buffer) and release through the pool at the call site; track the acquired capacity in the pool so release does not depend on a fallible post-transfer query (or fail closed without corrupting accounting).

#### F-007 — P1 — `commit_staged_pipeline` / `abort_staged_pipeline` lose cleanup on invalidation, commit and transfer-wait failures
- **Owner:** RAMforge. **Path:** `crates/ramforge-runtime/src/inference_service.rs:5001-5186`.
- **Trace:**
  - `commit_staged_pipeline` takes `pending_pipeline` out at `:5002-5008`. On `job.finish()` error it releases returned host and discards pending CUDA (`:5029-5039`), but ignores the discard result. On submit/wait failure it releases host and discards (`:5048-5064`). However after `engine.wait()` succeeds (`:5056-5067`) or when `pending.host` is used (`:5068-5090`), any failure in `invalidate_graph` (`:5091-5094`), `commit_pending_delta_cuda` (`:5097-5102`), or `commit_pending_cuda` (`:5103-5107`) returns early without discarding pending CUDA and without releasing `pending.host` or `async_host`; the buffers drop outside the pool, leaking `in_use_bytes` and losing the pending layer cleanup. `session.invalidate_graph()` is also invoked without cleanup rollback.
  - `abort_staged_pipeline` ignores `engine.wait()` errors (`:5166-5168`) and then calls `discard_pending_cuda` even if the transfer may still be in flight; it releases host/read-job buffers first, returns the discard error without marking the service failed, and has no failure path if `session` is missing after pending was taken (pending buffers dropped).
- **Planned remediation:** perform transfers/wait/cleanup transactionally: ensure buffers are always returned to the pool on every failure path, only discard pending layers after a verified wait (or fail closed with explicit state), and propagate/report discard errors. Preserve `pending_pipeline` or explicitly mark service state `Failed` when cleanup cannot be verified.

#### F-008 — P1 — Prefix cache is not invalidated across session/KV epochs
- **Owner:** RAMforge. **Path:** `crates/ramforge-runtime/src/inference_service.rs:1092`, `3026-3050`, `4410-4525`, `5990-6130`, `6994-7280`, `7278-7293`.
- **Trace:** `prefix_cache` stores a prompt token prefix plus a key of model/context/batch/KV/flash parameters (`:3026-3050`), but is not cleared by `create_session` (`:4410-4525`, which drops and recreates the context/KV cache), `unload` (`:7278-7293`), `load`/reload paths, or `batched_generate`/`continuous_generate` when they clear/start KV state. `generate` and `generate_cuda_paged_kv` clear it only in some local error paths.
- **Failure mode:** after a new context or after KV-clearing batched/continuous execution, a later generation can reuse a cached prefix and skip prefill against an empty/different KV cache, producing wrong logits or position/sequence mismatch errors; in paged-KV mode it can bypass prefill with stale cache metadata.
- **Planned remediation:** clear `prefix_cache` on every context/KV-epoch change and on any KV-clearing/error path; add focused tests covering create_session/unload/batched/continuous transitions.

#### F-009 — P1 — Continuous session drops sequences from tracking when `release_sequence` fails
- **Owner:** RAMforge. **Path:** `crates/ramforge-runtime/src/runtime_intel/continuous.rs:277-285`, `1130-1180`, `1590-1660`, `1683-1708`, `1749-1800`, `1937-1968`, `2060-2110`.
- **Trace:** each completion/cancel/failure path calls `active.remove(&id)` before `engine.release_sequence(active_request.sequence)` (`:1142-1144`, `:1596-1600`, `:1630-1636`, `:1687-1690`, `:1750-1754`, `:1942-1944`). If release returns `Err`, the sequence is not pushed to `free_sequences` and no record of the still-live native sequence remains. The final report computes `sequences_remaining = active.len()` (`:2062`) and reconciliation from `ledger_active_bytes`/`sequences_remaining` (`:2083-2090`), so a failed release can report `sequences_remaining=0` and `reconciled` while the native sequence is still live. Several paths also record `Failed` rather than `RecoveryRequired` when release fails (`:1608`, `:1644`, `:1699`, `:1954-1959`).
- **Planned remediation:** track unreleased sequences explicitly, count them in `sequences_remaining`/reconciliation, set `RecoveryRequired` when either sequence release or reservation release fails, and expose the failed sequence IDs in report checks.

#### F-010 — P1 — CUDA dynamic deferred release always fails its own budget transition; failed drain loses the pending entry
- **Owner:** RAMforge. **Path:** `crates/ramforge-runtime/src/cuda_dynamic_expert.rs:547-629`, `517-545`, `655-718`; `crates/ramforge-runtime/src/device_budget.rs:373-433`.
- **Trace:** in the deferred release path, `release_active_resource` calls `device_budget.mark_pending_release(reservation_id)` once (`cuda_dynamic_expert.rs:597-606`) and pushes `PendingCudaRelease`. Later `finalize_pending_release` calls `mark_pending_release(entry.reservation_id)` again (`:670-679`). `DeviceMemoryBudget::mark_pending_release` accepts only `Committed` entries (`device_budget.rs:379-385`); the reservation is already `PendingRelease`, so every deferred finalization returns `InvalidTransition`. `drain_pending_releases` does `std::mem::take(&mut self.pending_releases)` (`:521`) and on error only records the message (`:529-543`) without retaining the errored entry, dropping the owner buffer metadata and losing the budget release tracking. There is no public bridge method to drain pending releases from outside the handler.
- **Planned remediation:** mark pending exactly once at deferred-release creation; finalize via `finalize_release` (which accepts pending-release or committed) without re-marking; retain failed entries and owner buffers for retry, and expose a bounded drain/close API so close cannot silently leave deferred entries untracked.

#### F-011 — P1 — CUDA dynamic handler Drop and lock-poison failure paths leak budget/owner accounting and skip cleanup
- **Owner:** RAMforge. **Path:** `crates/ramforge-runtime/src/cuda_dynamic_expert.rs:1373-1396`, `1397-1435`, `1703-1742`.
- **Trace:**
  - In `on_expert_demand`, `build_window_resources` can succeed with bound external resources, then `lock_shared(&self.shared)` fails (`:1393-1396`): the code cancels only the cache window and returns `Err` without calling `cleanup_resources` or recording the failure; resources/bindings/budget reservations are abandoned on the handler stack while the callback error causes native rollback, leaving RAMforge budget state inconsistent.
  - `Drop for CudaDynamicExpertHandler` (`:1703-1742`) clears `active` and cancels cache windows but never releases/owner-finalizes the resources' device reservations or records individual cleanup failures; `pending_releases` are left untouched and `active_windows` is set to 0 while `device_bytes_outstanding`/budget reservations remain charged. It cannot call execution APIs in `Drop`, but it must reconcile/report budget/owner state fail-closed rather than dropping metadata.
  - Duplicate window-id path (`:1381-1392`) cancels cache window and cleans resources but ignores cancellation errors and resources that fail cleanup (see F-015/F-010 retained-entry fix).
- **Planned remediation:** on post-build lock failure, run `cleanup_resources` + cancel window and return combined error; retain failed cleanup resources in a tracked list for retry; make Drop reconcile pending/active ownership fail-closed and report remaining charges (and ensure `close` refuses while leaked charge metadata remains).

#### F-012 — P1 — Static expert bind failure leaks the cache window on `expert_info`/resident-segment errors
- **Owner:** RAMforge. **Path:** `crates/ramforge-runtime/src/expert_boundary.rs:473-560`.
- **Trace:** `bind_static_experts` starts `manager.begin_expert_window(...)` (`:507-510`), then calls `session.model().expert_info()?` (`:511`) and loops over `resident_segments(...)?` / `ok_or_else(MissingResidentSegment)?` (`:514-524`). Any error returns via `?` without `cancel_expert_window`, leaking window pins/charges and leaving the cache window active. Only the later `bind_expert_slices` error path cancels (`:533-539`); errors after bind (`expert_bindings()?`, `stats()?` etc. `:541-560`) also drop without completing/cancelling if the bind itself succeeded.
- **Planned remediation:** ensure every error after `begin_expert_window` cancels (or, after successful native bind, decides explicitly whether to complete or cancel) before returning; add failure-path tests for missing resident segment/expert_info/bindings errors.

#### F-013 — P1 — External CUDA expert overwrite quiescence guard ignores session/native leases and streaming state
- **Owner:** RAMforge. **Path:** `crates/ramforge-runtime/src/cuda_external_experts.rs:756-820` (check at `:788-792`, `session` ignored at `:793`).
- **Trace:** `write_resource_bytes` only calls `owner_has_no_active_operations(owner)` (`:788`), which checks `GpuBufferInfo` active readers/writers/pending operations (`:317-321`). It ignores the `session` parameter entirely (`let _ = session`) and does not query native streaming observations/leases for the resource (`session.gpu_expert_resources()` / bindings / active session execution state), so it can overwrite an external expert buffer that is still bound or has an active native streaming lease/consumption while the parent `GpuBuffer` operation counters are zero.
- **Planned remediation:** at minimum require the resource not bound in cached tensor bindings and verify via public session resources observations that the resource has no active binding/lease/streaming operation, and reject overwrite while the session is inflight; keep the parent buffer operation check.

#### F-014 — P1 — ForgeCore adapter accepts a GPU device selection but silently loads/executes on CPU when `gpu_layers == 0`
- **Owner:** RAMforge. **Path:** `crates/ramforge-runtime/src/forgecore.rs:303-351`, `353-447`, `509-515`; `crates/ramforge-runtime/src/execution.rs:373-431`.
- **Trace:** `load_for_execution_with_options` resolves `execution.device` through the registry (`:328-341`) and verifies the selected device's capability (`:342-348`), then calls `load_native(path, options, execution, selected.info())`. In `load_native`, when `options.gpu_layers == 0` (`:361-403`) it pins `model_options.devices` to CPU only and sets `GpuLayers::Cpu`, ignoring `execution.device`; it only rejects `options.gpu_device_index.is_some()`. The model is stored with `device: selected.info()` (`:509-515`) even though it was loaded CPU-only. Thus `ExecutionConfig::new(DeviceSelection::ById(gpu), ...)` with default options returns a CPU model that reports the GPU device.
- **Planned remediation:** fail explicitly when a non-CPU device is selected with `gpu_layers == 0` (preserve CPU-only semantics); when `gpu_layers > 0`, require the resolved selected device to be one of the options' selected native device indices (and match `gpu_device_index`/multi list), so the recorded device always matches native placement.

#### F-015 — P1 — CPU dynamic expert bridge uses wildcard binding generation, miscounts failures, loses external bytes on query error, and drops failed cleanup resources
- **Owner:** RAMforge. **Path:** `crates/ramforge-runtime/src/dynamic_expert.rs:288-294`, `304-316`, `341-418`, `435-855`, `857-884`.
- **Trace:**
  - `on_expert_demand` passes `0` as `expected_binding_generation` for `bind_expert_resource` (`:593-600`); `cleanup_pending_resources` passes `0` for `unbind_resource` (`:372-376`) and `unregister_resource` (`:391-396`). `0` is documented/native wildcard semantics (`llama-model.cpp` accepts expected generation `0` as wildcard), and returned `StreamingBindOutcome.binding_generation` values are ignored; stale-generation protection is therefore disabled on every operation.
  - `record_failure` (`:304-309`) increments `demand_failures` without incrementing `demand_requests`, while success increments `demand_requests` and `demand_successes` (`:645-647`); `demand_requests = demand_successes + demand_failures` does not hold.
  - In `on_expert_release`, `external_bytes` is accumulated only inside the `Ok(observations)` branch (`:714-773`); if observation query fails, the window report reports `external_bytes=0` despite registered resources (`:775-776`, `:815`).
  - `cleanup_pending_resources` returns only error strings; the caller has already removed the active window (`:691`) and drops `active.resources` after cleanup (`:777-782`), so an unbind failure (making unregister fail) or unregister failure loses the resource and its reserved external-bytes charge permanently; no retry or drop reconciliation exists (`:857-884` Drop only cancels cache windows).
- **Planned remediation:** track/query binding generation per handler and pass the exact expected generation on bind/unbind/unregister, updating it from outcomes; maintain `demand_requests == demand_successes + demand_failures`; compute `external_bytes` independent of observation success; retain failed cleanup resources for retry and reconcile budget/ownership in Drop/close fail-closed.

#### F-016 — P1 — Async weight streaming worker resident-hit path ignores `pin_on_publish`
- **Owner:** RAMforge. **Path:** `crates/ramforge-runtime/src/async_streaming.rs:1425-1441`, `1584-1594`, `587-599`; `crates/ramforge-runtime/src/weight_streaming.rs:1093-1102`; `crates/ramforge-runtime/src/expert_cache.rs:1953-1956`, `2027-2043`.
- **Trace:** a submit with `pin_on_publish=true` can be queued/coalesced; by the time a worker calls `manager_guard.reserve_async_unit(...)`, the unit may already be resident. `reserve_async_unit` returns `AsyncReservationOutcome::Resident(report)` (`weight_streaming.rs:1100-1102`) without pinning. `process_job` handles that outcome by calling `finish_terminal_locked(...)` directly (`async_streaming.rs:1431-1440`), never applying `entry.pin_on_publish`; only the immediate-hit fast path pins (`:587-599`). Expert cache records a window ref assuming exactly one pin was applied (`expert_cache.rs:1953-1956`) and unpins on completion (`:2027-2043`).
- **Failure mode:** the window's pin protection is missing from `WeightStreamingManager`; cleanup/completion can unpin another window's pin and release protection for a live expert window, or cause pin count underflow / eviction of a still-needed unit.
- **Planned remediation:** in the Resident outcome branch, apply `pin_count = entry.pin_on_publish.load(...)` pins before marking Resident (and fail the request if pinning fails); keep publish path consistent. Add a race test that forces worker resident-hit and asserts pin counts/refcounts.

#### F-017 — P1 — Async streaming coalesces new demand into an already-cancelled in-flight request
- **Owner:** RAMforge. **Path:** `crates/ramforge-runtime/src/async_streaming.rs:554-581`, `993-1029`, `1082-1089`, `1350-1400`.
- **Trace:** `submit` finds any `scheduler.in_flight` entry for the unit and coalesces into it (`:554-581`) without checking `existing.cancel`; cancellation marks the entry's `cancel` flag (`:1003`, `:1086`) but leaves it in `in_flight` until the worker reaches a cancellation boundary. A fresh demand arriving in that window joins the doomed request and receives its `Cancelled` outcome; a coalesced caller with `pin_on_publish` can also have its pin requirement attached to a request that will never publish.
- **Planned remediation:** never coalesce into a cancelled entry; return a clear retryable result or wait for the cancelled entry to leave `in_flight` before creating a fresh request. Add a deterministic test submitting demand after cancellation while the worker is held before its cancellation check.

#### F-018 — P1 — Async reservation/charge cleanup can leak on poison/accounting-error paths
- **Owner:** RAMforge. **Path:** `crates/ramforge-runtime/src/async_streaming.rs:1329-1355`, `1543-1571`, `1674-1683`; `crates/ramforge-runtime/src/weight_streaming.rs:1252-1311`, `1401-1440`; `crates/ramforge-runtime/src/shared_budget.rs:89-93`, `129-138`.
- **Trace:**
  - After read success, `lock_budget` failure (`async_streaming.rs:1544-1556`) or `manager.lock()` failure (`:1558-1570`) finishes the request as Failed and returns while `reserved: ReservedWeightUnit` is dropped without `abort_async_reserved`; charges/reserved_units remain live.
  - `abort_and_finish` (`:1674-1683`) falls back to `total_bytes` and drops `reserved` when either lock fails, leaking the same reservation; outer worker-panic handler (`:1329-1342`) marks Failed without releasing an already-created reservation; worker staging charge release ignores budget lock poison (`:1345-1349`).
  - `publish_async_reserved` accounting-mismatch branches (`weight_streaming.rs:1269-1294`) and buffer-size mismatch branch (`:1295-1311` — releases charges but `abort_async_reserved` mismatch branch at `:1408-1432` returns without removing record/releasing charges) can leave charges/reserved records stuck; `SharedMemoryBudget::lock_budget` permanently errors once poisoned (`shared_budget.rs:89-93`), which makes those paths reachable after any closure panic in `with_budget`.
- **Planned remediation:** make cleanup poison-tolerant (recover the inner mutex guard where safe for ledger cleanup), ensure every error exit after reservation calls an abort/rollback path, and make publish/abort mismatch branches remove the record and release existing charge names best-effort while reporting the accounting error. Add tests for poisoned-lock/accounting-error cleanup.

#### F-019 — P1 — Paged-KV COW rollback releases destination blocks even when native table restore failed
- **Owner:** RAMforge. **Path:** `crates/ramforge-runtime/src/cuda_paged_kv.rs:4197-4242`.
- **Trace:** `prepare_cow_write` allocates destination blocks and invokes native `gpu_paged_kv_cow_prepare_write` (`:4175-4181`). On a native report mismatch (`:4197-4200`) it tries to restore the original sequence table (`:4214-4231`). If that restore fails, `restore_status` is formatted into the error (`:4228-4230`) but the code still unconditionally calls `rollback_reserved_blocks(&allocated)` (`:4233-4242`). Native sequence state may still reference destination blocks that RAMforge has physically released/unregistered and removed from its budget/block ledger.
- **Failure mode:** native dangling block references, inconsistent manager/native ownership, later decode/cleanup failures; reports rollback when native state was not restored.
- **Test gap:** existing `cuda_paged_kv_m3_real.rs` tests cover failure before native commit and rollback success; not `restore_failed`.
- **Planned remediation:** never release allocated destination blocks while native restore is unverified; retain them and return an explicit unrecoverable native-inconsistency error for cleanup/verification.

#### F-020 — P1 — Host paged-KV COW error path leaks new block and corrupts slot after `mem::take`
- **Owner:** RAMforge. **Path:** `crates/ramforge-runtime/src/paged_kv.rs:1372-1429`.
- **Trace:** `append_token` shared-block COW allocates a new block (`:1373-1381`) then `std::mem::take`s the new slot's key/value buffers (`:1390-1391`). If `state.slots.get(&old_slot_id)` fails (`:1395-1399`) or slot sizes mismatch (`:1400-1406`), it returns early without restoring `new_slot`, without linking the block into the sequence table, and without `release_block_ref(new_block_id)`. The new block remains orphaned in `state.blocks` with budget charged; the slot's key/value vecs are empty and later reads/writes slice them and can panic.
- **Test gap:** existing host paged-KV tests cover injected write failure after restore, not missing-old-slot/size-mismatch paths.
- **Planned remediation:** validate old slot existence/sizes before `mem::take`/mutation (or restore buffers and release the new block ref on every error path); add error-injection tests.

#### F-021 — P1 — Paged-KV GPU release-completion failure permanently wedges drain/cleanup; budget transition not ordered with block mutation
- **Owner:** RAMforge. **Path:** `crates/ramforge-runtime/src/cuda_paged_kv.rs:2325-2381`, `2515-2547`.
- **Trace:**
  - In `release_block_internal`, the deferred branch mutates the block to `PendingRelease`, clears owners, stores the completion, then calls `budget.mark_pending_release` (`:2342-2351`). If the budget transition fails, block state and budget diverge. If the completion state is `NativeStreamingReleaseState::Failed` (`:2331-2334`, `:2356-2360`), the block is retained pending with a Failed completion and the function returns `Err`.
  - `drain_pending_releases` returns `Err` immediately when it encounters the first Failed completion (`:2543-2547`), aborting processing of all other pending blocks. `cleanup` (`:3154-3159`) turns this into an error but leaves the block pending/charged; repeated cleanup/drain can never clear it.
  - In the immediate-release branch (`:2369-2376`) `mark_pending_release` and then block removal/drop happen before `finalize_release`; a finalize failure leaves an orphan pending budget entry with no block to drain.
- **Test gap:** `cuda_paged_kv_m3_real.rs`/`m32` cover deferred completion and timeout successes, not Failed completion or mark/finalize failure.
- **Planned remediation:** order budget transition before block mutation (compensate on failure); handle `Failed` completions as a distinct explicit failed state so drain continues for other blocks and reports partial failure without wedging; avoid removing the block before its budget finalization can succeed or retain a record for retry.

#### F-022 — P2 recorded from paged-KV audit (deferred)
- `cuda_paged_kv.rs`: generation-overflow rollback missing (`:2183-2201`); `fork_sequence` partial owner mutation (`:3910-3927`); native observation error converted to `immutable=false` can skip COW (`:4003-4024`); `cleanup` ignores `verify_consistency` query error (`:3163-3191`); partial-unbind report/counter semantics (`:2698-2765`); `allocate_fresh_block` commit-failure path (`:1751-1758`); `finalize_after_context_drop` sequence/block consistency and quarantined-context assumption (`:3216-3239`); string-based error classification (`:200-221`).
- `paged_kv.rs`: mutating release/share loops not transactionally ordered (`:1756-1810`, `:1873-1888`, `:1976-1997`, `:2040-2103`); `shutdown` flag set before successful clear (`:2345-2393`); slot rollback ignores budget release errors (`:866-930`).
- `native_kv_state.rs`: replacement removes existing duplicate before capacity/budget succeeds (`:565-653`); restore can mask import error on accounting failure (`:775-813`).
- `gpu_operational.rs`: cleanup orchestration after attachment already present in `Shutdown`/`Uninitialized` (`:993-1044`, `:1158-1173`); forced-shutdown/recovery diagnostics counters (`:635-727`).
- `gpu_admission.rs`/`inference_service.rs`: stale cached readiness in admission context and unvalidated pure-context pool counts/decode sequence bounds (`inference_service.rs:755-849`, `gpu_admission.rs:903-921`, `648-750`); `generate_cuda_paged_kv` ignores `drain_pending_releases` errors on three paths (`inference_service.rs:6591`, `6898`, `6903`).
- `device_budget.rs`: reservation ID saturation reuse (`:288-297`).

The earlier concern about unconditional `record_operation_error` in paged-KV service wrappers is not treated as a blanket P1: several paths genuinely isolate a sequence failure via `isolate_sequence_failure`/`escalate_operation_failure` and intentionally keep `Ready`. The audit identified concrete escalation gaps (e.g. ignored drain errors, stale admission readiness and partial-state error paths above) which are tracked separately rather than asserting all wrappers should escalate.

### P2 (recorded; justified remediation after P0/P1)

- `expert_cache.rs`: token validation after removing active window (`~1352-1400`) can leak pins/refs on mismatched token; synchronous prefetch capacity check does not include async `reserved_bytes` (`~1641-1667` vs `weight_streaming.rs:986-1007`), so prefetch can evict residents; failed async window cleanup swallows cleanup errors (`~1855-2045`).
- `host_staging.rs`: unchecked arithmetic in group building/offset sums (`~201-286`, `~493`, `~576`) can overflow; single group may exceed configured outstanding limit by design ambiguity (`~419-429`); `read_file_groups` reports peak not configured limit in `max_outstanding_bytes`.
- `crates/ramforge-core/src/datasource.rs`: `&mut [u8]` formed over uninitialized spare capacity (`~850-857`, `~906-914`, `~1002-1013`) is UB under Rust validity rules; coalesced-range validation (`~462-497`) does not reject overlapping/duplicate descriptors whose logical bytes fit the physical span.
- `async_streaming.rs:711-714`: `shutdown` captures `now` before acquiring scheduler mutex; concurrent submit timestamp can exceed `now`, zeroing timing.
- `runtime_intel/streaming.rs:848-860`: `chunk_bytes` is not bounded by `usize::MAX`/maximum allocation before `vec![0u8; ...]` (`~1081`, `~1160`).
- `runtime_intel/supervisor.rs`: journal lock release fault-injection hook names still say `unlink`; docs/handoff old claims and test helper lock deletions need harmonization after F-001.

### P3 — Tooling, documentation, revision-constant harmonization

- `scripts/verify-native-r124.sh`: stale header/hashes still target an older 11-patch manifest; fails on pinned native tree (`ggml/include/ggml-cuda.h` actual source hash differs from expected). Must align with pinned `native_patches.py` manifest (13 patches / 29 files) or delegate to it without weakening verification.
- `crates/ramforge-runtime/src/gpu_runtime.rs`: stale `R12_4_FORGECORE_REV = c7d80731...` and stale reference CUDA hash used in paged-KV benchmark evidence; update to current public pin/native reference or clearly mark historical constants.
- Root `README.md` and `docs/FORGECORE_INTEGRATION.md`/roadmap: stale dependency pins/status (e.g. `113d30f...`/`52dd15a`) and old R14/native status; add documentation index; keep historical docs dated and reconcile current state.
- No public docs/Hub records should contain absolute/private local paths or model paths; sanitize evidence.

## 3. Priority and remediation plan

1. **P0 first:**
   - F-001 supervisor lock ownership (advisory OS lock, no age theft, no cross-owner unlink).
   - F-002 multi-worker host-staging error propagation.
2. **P1 persistence and state integrity:**
   - F-003/F-004 supervisor load ordering and journal torn-tail/sequence diagnostics.
   - F-005/F-006/F-007 staging prepare/replace/commit/abort cleanup and pinned-pool ownership.
   - F-008 prefix cache epoch invalidation; F-009 continuous release tracking.
3. **P1 expert/bridge safety:**
   - F-010/F-011 CUDA dynamic deferred release and Drop/poison cleanup.
   - F-012 static expert window rollback; F-013 overwrite quiescence; F-014 adapter device-selection mismatch; F-015 CPU dynamic generation/counters/cleanup.
4. **P1 streaming concurrency:**
   - F-016 async resident-hit pin; F-017 cancelled coalescing; F-018 poisoned/accounting cleanup.
5. **Paged-KV (F-019..F-021)** after finishing read-only verification.
6. **P2/P3:** apply low-risk P2 corrections (checked arithmetic, datasource UB, validation gaps, timing, chunk bounds) with tests where feasible; otherwise document deferred with rationale; harmonize tooling/docs/constants and produce:
   - `ENGINEERING_STABILIZATION_REMEDIATION.md`
   - `ASYNC_PIPELINE_READINESS.md`
   - cross-repository contract matrix
   - sanitized evidence under `docs/research/ENGINEERING_STABILIZATION_HARMONIZATION_2026-12-19/results/`.

## 4. What this baseline does not claim

- No remediation is implemented in this baseline; no defect above is fixed yet.
- No new tests were executed in this phase; `NOT TESTED` for manual validation and for all new regression tests until run.
- Historical hardware evidence (F32/DeepSeek CPU/CUDA partial-offload tests at `1bb3cfe`) remains historical; it does not validate asynchronous SSD→RAM→VRAM scheduling, overlapped transfer, cancellation, device-loss, or the fixes listed here.
- forgeCORE, RAMforge-Studio and root Forge were not modified; forgeCORE pin is unchanged at `55166f98327187c45be245c7b734e90555ab2192`.

## 5. Post-baseline status

This document is the Phase 1 read-only baseline. Remediation status, commits, validation results and deferred P2 rationale are recorded in [`ENGINEERING_STABILIZATION_REMEDIATION.md`](ENGINEERING_STABILIZATION_REMEDIATION.md); the async pipeline verdict is in [`ASYNC_PIPELINE_READINESS.md`](ASYNC_PIPELINE_READINESS.md). Finding identifiers are preserved across both documents.
