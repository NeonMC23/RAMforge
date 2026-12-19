# Async SSD → RAM → VRAM Pipeline Readiness

> **Current cross-repository reconciliation update (2026-12-19):** this document is the RAMforge stabilization-campaign readiness report at RAMforge `061bdf6` / forgeCORE pin `55166f9` and provider snapshot `6bf5e93`. The subsequent [cross-repository async readiness reconciliation](../CROSS_REPOSITORY_ASYNC_READINESS_RECONCILIATION_2026-12-19/RECONCILIATION_REPORT.md) reconciles it with forgeCORE public `635cc40` (14-patch native series), records that the provider stabilization fixes/patch 0014 are not in RAMforge's pinned tree, resolves the populated paged-KV fork / `Memory::copy_seq` discrepancy, and publishes the current readiness gates and unresolved-issue register. Where they differ in current-state scope, the reconciliation report takes precedence; historical evidence remains dated to its recorded revisions.

**Campaign:** ENGINEERING-STABILIZATION-HARMONIZATION (2026-12-19)  
**Baseline:** `1bb3cfe94ad9a4e6fdbdf60f5485ae6823b38d3e`; remediation through `ada97e4`  
**Scope:** readiness assessment only. **No async pipeline, transfer scheduler, prefetch/overlap logic or speculative future-pipeline API was implemented or modified.**  
**Pin:** forgeCORE `55166f98327187c45be245c7b734e90555ab2192` unchanged.  
**Manual validation:** **NOT TESTED**.

## 1. Verdict

**Go with prerequisites** — for starting a separate, bounded **design/validation** phase, not for implementing or claiming a production async SSD→RAM→VRAM overlapped pipeline from the current state.

Explicit non-claims:

- The runtime is **not** yet a proven asynchronous SSD→RAM→VRAM pipeline.
- There is no integrated scheduler coordinating storage reads, host staging, device transfers and compute overlap across the current subsystems.
- No performance/overlap claim is made; no hardware validation of an overlapped pipeline was executed in this campaign.

## 2. Current capability inventory (evidence classification)

| Component | Current capability | Classification | Evidence/limits |
|---|---|---|---|
| Host staging (`host_staging.rs`, `inference_service.rs`) | Synchronous direct/pinned host reads and coalesced batching; multi-worker bounded reads with byte-limit accounting; optional asynchronous host read job; pinned pool reuse | Implemented + Tested for unit paths; fixture staging lifecycle not hardware-rerun this campaign | P0 multi-worker silent error fixed (`e13b096`); prepare/commit/abort cleanup fixed (`F-005..F-007`); pre-existing ignored staging lifecycle tests require a suitable multi-layer fixture and were not validated here |
| Staged layer pipeline (`InferenceService::prepare/commit/abort/replace_staged_layers`) | Single-context staged layer replacement with pending double-buffer selection, host→device submit and graph invalidation; rollback and pool reuse | Implemented; unit/source coverage; hardware failure injection unexecuted | Fixes verify post-stage failures evict partial layers and commit/abort failures release pool buffers/fail closed; no overlap scheduler or cross-layer pipelining |
| CPU expert cache/window/async weight streaming (`expert_cache.rs`, `weight_streaming.rs`, `async_streaming.rs`) | On-demand CPU expert cache windows, bounded host cache, optional async worker runtime reading storage into host memory, pins/cancellation/budget accounting | Implemented + Tested; fixture hardware tests | F-016/F-017/F-018 fixes improve pin/cancel/cleanup correctness; storage→RAM only, no RAM→VRAM orchestration |
| Callback-scoped CPU dynamic expert streaming (`dynamic_expert.rs`) | Post-top-k native callback demand loads/binds host external resources; exact binding generation and cleanup/budget accounting | Implemented; fixture hardware tests passed | F-015 fixed wildcard generation/counter/retention issues; DeepSeek real-model test skipped in this campaign |
| Callback-scoped CUDA dynamic experts (`cuda_dynamic_expert.rs`) | Post-top-k demand uploads/binds external device buffers, tracks device/host budgets, observes native consumption/fallback, deferred releases | Implemented; fixture hardware tests passed; deferred/failure injection incomplete | F-010/F-011 fixed double budget transition, failed drain retention, poison/Drop cleanup; deferred release completion branch lacks dedicated hardware fault injection |
| Quiescent external CUDA experts (`cuda_external_experts.rs`) | Explicit quiescent-boundary registration/binding/overwrite/release with deferred completion and separate device budget | Implemented; fixture hardware tests passed | F-013 checks session/native active operations; persistent bindings allowed at synchronized boundary; explicit overwrite test passed |
| CUDA paged KV (`cuda_paged_kv.rs`, `paged_kv.rs`, `native_kv_state.rs`) | Device paged-KV lifecycle, fork/COW/release completion, separate host/device ledgers, compatibility/admission/operational diagnostics | Implemented; source fixes + host unit tests; real GPU paged tests not rerun this campaign | F-019..F-021 fixes COW restore-failure rollback, host COW restore, release ordering/drain; existing hardware paged-KV suites require real fixtures/models and were not executed here |
| Supervisor/journal (`runtime_intel/supervisor.rs`) | Durable supervisor lifecycle, checksummed append journal, snapshot generations/manifests, crash recovery classification (no replay of unknown outcomes), cross-process lock | Implemented + Tested | F-001/F-003/F-004 fixed kernel lock ownership, lock-first load, torn-tail repair and sequence diagnostics; 34 focused tests passed |
| Continuous batching (`runtime_intel/continuous.rs`) | Iteration-level admission/decode/stop/release accounting with budget reconciliation | Implemented + Tested | F-009 tracks failed sequence releases and reports recovery-required; 21 focused tests passed |
| Supervisor/rollout/tooling | CLI/service status, fault-injection hooks, native verification script, roadmap/audit docs | Implemented + harmonized | Native verification now passes for pinned 13-patch tree; docs/pin/status aligned |

## 3. Prerequisites before implementing an async SSD→RAM→VRAM pipeline

1. **Contract design (blocking):** Define a bounded pipeline/transfer-scheduler contract and ownership model across RAMforge and forgeCORE (host staging buffers, VRAM reservations, event/stream ordering, cancellation/quiescence, rollback/completion). Do not add speculative API placeholders before contract review; coordinate read-only with forgeCORE via issue #5 and the shared parent Project item.
2. **Preserve single-writer/journal invariants:** F-001/F-003/F-004 fixes must remain covered when pipeline jobs are persisted/scheduled across processes; no background worker may bypass `JournalLock` or append outside the locked journal boundary.
3. **Native failure completion model:** Implement an explicit failed-release state path for paged-KV/dynamic deferred completions (visible, non-wedging, operator-recoverable) and exercise it through injected native failures on hardware.
4. **Hardware rollback/cancellation coverage:** Execute the ignored staging lifecycle, deferred-release, paged-KV COW/fork/release and cancellation tests on a suitable fixture/model and RTX 3050; add deterministic post-stage/transfer-wait/invalidation/commit failure tests and measure cleanup/budget residue.
5. **Cancellation and concurrency tests:** Add dedicated race tests for async coalescing after cancellation, worker resident-hit `pin_on_publish`, poisoned/accounting-mismatch cleanup, and concurrent demand/prefetch/admission pressure; no pipeline overlap should be claimed without these plus fault/device-loss coverage.
6. **Overlap/performance protocol:** Define separate measured evidence for SSD→RAM prefetch, RAM→VRAM transfer, compute and overlap (with device synchronize/event timing and memory peaks); keep raw measurements distinct from performance claims and avoid conflating historical baselines.
7. **Resolve deferred P2 items that touch pipeline safety:** checked arithmetic/overflow in staging and geometry paths, paged-KV transactional mutation ordering and shutdown, native KV replacement/restore error paths, admission stale-readiness validation, and ignored drain errors in paged-generate paths.
8. **Manual validation plan:** Provide a written manual validation procedure and record execution separately from automated tests. Current manual validation is **NOT TESTED**.

## 4. Readiness gate summary

| Gate | State | Blocking for implementation? |
|---|---|---|
| Single-writer supervisor/journal ownership and crash-tail handling | Fixed and tested at baseline level | No, for design phase; regressions must be guarded |
| Host staging error propagation / ownership | Core P0/P1 fixed; hardware lifecycle unverified | Yes for production claim, not for design |
| Staged pipeline rollback/commit failure handling | Source fixed; hardware test unexecuted | Yes for production claim |
| Prefix/KV epoch correctness and continuous release accounting | Fixed and unit-tested | No for design; tests must run in hardware integration |
| Deferred device release and Drop fail-closed accounting | Source fixed; failure injection incomplete | Yes for production claim |
| Quiescent external overwrite and device placement matching | Fixed; fixture hardware tests passed | No for design |
| Async streaming pin/cancel/accounting | Fixed; dedicated race/fault tests partial | Yes for production claim |
| Paged-KV rollback/release ordering | Source fixed; real GPU suite not rerun | Yes for production claim |
| Pipeline scheduler/overlap contract and hardware overlap evidence | Absent by scope | Yes — prerequisite for implementation |

**Bottom line:** correctness stabilization removed critical ownership, rollback and accounting hazards that would otherwise make an overlapped pipeline unsafe to attempt, but the repository has no integrated async pipeline contract or overlap hardware evidence yet. Proceed only to a separate bounded design/validation phase with the prerequisites above; do not claim or ship async SSD→RAM→VRAM overlap yet.
