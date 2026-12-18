# R12.4 M3 — forgeCORE R14 ownership, deferred-release completion and paged-KV copy/fork/COW integration

Date: 2026-12-18. Repository: RAMforge. Branch: `main`.

Status: **M3 complete for the documented scope**. RAMforge integrates the
stable public ownership/copy/fork/COW APIs of forgeCORE R14
`52dd15a949915c27042aa3f603487ee4bf8dffba` without changing forgeCORE, adding
a local `[patch]`, or treating `forge-sys`/ggml/llama.cpp as direct RAMforge
dependencies. This is a correctness/lifecycle milestone, not a performance or
full-model-coverage claim. Subsequent M3.1 COW-aware admission planning is
documented in [`M31_COW_AWARE_ADMISSION.md`](M31_COW_AWARE_ADMISSION.md).

> Historical M1/M2 evidence remains recorded in the R12.4 README and results
> at the earlier `c7d80731...` pin. M2/R15 explicit COW rejection is superseded
> for the current pin by this M3 integration; R15 operational state, admission,
> cleanup and read-only CLI status remain in force.

## 1. Dependency and native baseline

- forgeCORE pin in `Cargo.toml`/`Cargo.lock`:
  `52dd15a949915c27042aa3f603487ee4bf8dffba` (R14 ownership extension).
- Contracts consumed:
  - `NativeStreamingReleaseCompletion` / `NativeStreamingReleaseState`
    (`NATIVE_STREAMING_RELEASE_COMPLETION_CONTRACT_VERSION = 1`);
  - `CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION = 1` with
    `GpuPagedKvCopyOperation`, `GpuPagedKvCowDestination`,
    `GpuPagedKvCowReport` and shared-block observation.
- `crates/ramforge-runtime/tests/forgecore_dependency_contract.rs` guards the
  exact revision; `forge-core` remains the only direct forgeCORE dependency.
- Native tree used for validation: `/var/tmp/forge-toolchain/native-r1211`,
  upstream `v0.5.0` (`7fe450e19305b828c199d602c23a8337aaa1f03b`) with the
  unchanged 12-patch / 29-file forgeCORE native series (R14 required no new
  native patch). CPU/CUDA artifacts:
  - `build/bin/libllama.so.0.5.0` SHA-256
    `2ecd6269c94a5b8441b59818e39697a407551998fd292bf577dd959208e65a1b`;
  - `build-cuda/bin/libggml-cuda.so.0.25.1` SHA-256
    `64c614ddb7d64d018861fc3d6efe36383e2643d6ba6d51a57217736c430cb192`.
- Hardware/model for real GPU validation: NVIDIA GeForce RTX 3050 Laptop GPU
  (CUDA device 0), local Qwen2.5-1.5B-Instruct Q4_0 GGUF
  (`1,016,227,232` bytes), F16 KV, `block_tokens=3`, `context=64`, full CUDA
  paged-KV placement.

## 2. Stable forgeCORE APIs used

All native access goes through `ForgeCoreSession` wrappers in
`crates/ramforge-runtime/src/forgecore.rs`:

- `Context::gpu_paged_kv_release_block_with_completion(resource_id, generation)`
  returning `(NativeStreamingReleaseOutcome,
  NativeStreamingReleaseCompletion)`; completion `query()` / `wait_timeout()`;
- `Context::gpu_paged_kv_release_completion(resource_id, generation)` forwarding
  support for exact-generation completion lookup;
- `Context::gpu_paged_kv_copy_block(source_id, source_gen, destination_id,
  destination_gen, &stream)` returning `GpuPagedKvCopyOperation` with
  `wait_timeout`, `observation`, `transfer_reports`, `completion_fence`;
- `Context::gpu_paged_kv_fork_sequence(source, destination,
  destination_generation, expected_destination_generation)`;
- `Context::gpu_paged_kv_cow_prepare_write(sequence, positions, destinations,
  expected_generation, &stream)` with `GpuPagedKvCowDestination::new`;
- `Context::gpu_paged_kv_shared_blocks()` and block observations;
- `Context::memory()` -> `Memory::copy_seq` / `Memory::remove_range` for
  model-context native KV cell metadata synchronization/rollback.

No `forge_sys` symbols, ggml calls, raw CUDA pointers, or private forgeCORE
modules are used by RAMforge.

## 3. Implementation

### 3.1 Per-resource deferred-release completion

`CudaPagedKvManager` (`crates/ramforge-runtime/src/cuda_paged_kv.rs`) stores the
exact `NativeStreamingReleaseCompletion` on every deferred block and exposes:

- `pending_release_report(finalized)` / `wait_pending_releases(timeout)`;
- `CudaPagedKvReleaseCompletionSnapshot` in block snapshots
  (`resource_id`, `resource_generation`, state, flags, outstanding
  operations/read/write leases/retained references);
- counters `release_completions_destroyed_total`,
  `release_completion_timeouts_total`, `blocks_pending_release_deferred_total`,
  `blocks_pending_release_drained_total`;
- service APIs `cuda_paged_kv_wait_pending_releases`,
  `cuda_paged_kv_pending_release_report`, `cuda_paged_kv_drain_pending_releases`,
  `cuda_paged_kv_reserve_block`, `cuda_paged_kv_release_block`, plus
  diagnostics fields `pending_release_report` and `shared_block_resources`.

Ownership/lifetime guarantees:

- A block is finalized (owners dropped, VRAM reservation finalized, block
  removed from the reusable pool) only when the exact completion observation
  reports `Destroyed` **and** the owner buffers are quiescent (`view_count==0`
  and zero active readers/writers/pending operations). `deferred=true`, a
  successful release request, zero logical owners or a missing native active
  record are never treated as destruction proof.
- Until then the block stays in `pending-release`, stays charged in
  `DeviceMemoryBudget`, cannot be reused, and a second release returns
  `BlockInUse`.
- `wait_pending_releases` is bounded by a deadline and uses the per-resource
  completion `wait_timeout` (targeted polling, no global device
  synchronization); timeout returns `PendingReleaseTimeout` and increments the
  timeout counter. A `Failed` completion is surfaced as an error and never
  finalized.
- `finalize_after_context_drop` (forced-unload fallback after failed cleanup)
  only finalizes blocks whose tracked completion is `Destroyed`; records with
  unproven completion are retained, not counted as finalized.
- ABA/stale-generation isolation of completion handles is owned by forgeCORE
  R14's `(resource_id, resource_generation)` tracker; RAMforge never invents a
  second completion token and never matches only by resource id.

### 3.2 Native paged-KV D2D copy

`CudaPagedKvManager::copy_block(source_block_id, destination_block_id)`:

- validates distinct blocks; source must be live (not pending-release),
  destination must be reserved, unowned and mutable;
- submits only `gpu_paged_kv_copy_block` with exact resource ids/generations on
  an owner-thread `GpuStreamKind::Transfer` stream;
- waits with a 30 s timeout, requires `Completed`, `async_d2d=true`, both K/V
  directions `DeviceToDevice`, `host_staging_bytes=0`, and completed
  asynchronous D2D transfer reports;
- increments `blocks_copied_total`/`copy_bytes_total` and returns
  `CudaPagedKvCopyReport`;
- on failure rolls the provisional destination back through the normal release
  completion path and surfaces any rollback failure alongside the copy error;
  no host-staging fallback exists.
- `copy_block_for_cow` is retained as a compatibility wrapper returning the
  same native D2D evidence. Service `cuda_paged_kv_copy_block` returns
  `CudaPagedKvCopyReport`; `cuda_paged_kv_reserve_block` reserves a spare.

### 3.3 Sequence fork and shared ownership

`CudaPagedKvManager::fork_sequence(source, destination)` validates source
ownership and slot, commits a new sequence table through forgeCORE R14
`gpu_paged_kv_fork_sequence`, and mirrors a `BTreeSet<u32>` of owners per block
(snapshot `owners`/`shared`, `shared_blocks_retained` on unbind, native
`gpu_paged_kv_shared_blocks` observations). No block or VRAM budget increase is
required; mapped block release is `Busy`; unbinding one sequence removes only
that owner and retains shared blocks for remaining owners.

Model-context integration detail: native `paged_kv_set_sequence` in forgeCORE
R14 requires the destination native committed-token count to equal its
`seq_pos_max()+1`, while a fresh destination has no KV cells. RAMforge therefore
performs, using only public APIs:

1. computes the next sequence generation and binds a placeholder destination
   table at that future generation with the source table and zero committed
   tokens; if this destination validation fails (for example because stale
   native destination cells exist), the typed error is returned directly and
   the source sequence has not been mutated or synced;
2. rebinds the unchanged source table at that same next generation with the
   manager's committed token count so forgeCORE's mirror and native state
   agree, then queries the native source table to verify generation, block ids
   and committed tokens;
3. public `Memory::copy_seq(source, destination)`, which clones only native
   cell position/sequence metadata and shares paged blocks (no K/V payload
   copy in paged mode);
4. `gpu_paged_kv_fork_sequence(source, destination, next_generation + 1,
   next_generation)` which commits forgeCORE retentions/refcounts and native
   table generation;
5. rollback of the proven placeholder (unbind + `remove_range`) on any later
   failure, surfacing any rollback error alongside the original error, before
   mirroring manager owners/sequence. Unbinding an absent destination is never
   attempted as placeholder cleanup.

This is an integration workaround around R14's native cell-position invariant,
not a modification of forgeCORE.

### 3.4 Transactional COW preparation

`CudaPagedKvManager::prepare_cow_write(sequence, positions)`:

1. validates positions and identifies touched blocks that are shared by more
   than one manager owner or natively immutable; a private-only request returns
   `changed=false`, no allocation/copy and no counter change;
2. allocates spare blocks under RAMforge's `DeviceMemoryBudget` **before**
   mutating sequence/native metadata, and prevalidates reserved/unowned state and
   assignment-generation overflow;
3. synchronizes the unchanged sequence table committed-token mirror through
   forgeCORE (advancing sequence generation by one);
4. precomputes the complete destination block table and binding generations
   before native commit;
5. calls `gpu_paged_kv_cow_prepare_write` with exact spare resource ids and
   generations; forgeCORE validates destinations, performs D2D K/V copies with
   targeted fence waits, atomically republishes the native table (`changed=true`,
   `host_staging_bytes=0`) or fails before commit;
6. mirrors owners (removes sequence from source, adds to destination), mapped
   state, assignment generation, sequence generation/table and counters with no
   fallible manager step after native success;
7. rolls provisional blocks back on allocation/native failure, including after
   a successful spare allocation when source native sync fails, leaving the
   original mapping/generation and shared ownership unchanged; adapter-level
   stale generation, missing destination and mapped destination requests are
   also validated to leave mapping unchanged. If native unexpectedly returns a
   mismatched COW result, the manager restores the original table only when
   native actually changed it, aligns its sequence generation after a
   successful restore, and surfaces restore/rollback failures explicitly.
   Cancel propagates pending-release drain failures instead of reporting a
   clean cancellation with an unresolved pending completion.

`InferenceService::cuda_paged_kv_decode_sequence` calls
`prepare_cow_write` for every position in `committed..total_tokens` before native
decode, so decoding on a forked sequence automatically copies a shared block
once and then writes privately. Service APIs:
`cuda_paged_kv_fork_sequence`, `cuda_paged_kv_prepare_cow_write`,
`cuda_paged_kv_copy_block`, `cuda_paged_kv_shared_blocks`,
`cuda_paged_kv_cow_capability` (`supported=true`), plus the release APIs above.

The M2 benchmark `cuda_paged_kv_m2_qwen_benchmark_passes` now records R14
`copy_supported=true` / `copy_rejected=false` capability evidence; its real
copy/fork/COW correctness evidence lives in the dedicated M3 test suite.

## 4. Validation

All results are with forgeCORE R14 `52dd15a...`, `native-r1211`, the local
Qwen2.5-1.5B-Instruct Q4_0 GGUF and RTX 3050 unless noted.

| Command | Result |
|---|---|
| `cargo check --workspace --all-targets --locked` | passed; only pre-existing warnings |
| `cargo test --workspace --locked --lib --tests -- --test-threads=1` | **1249 passed, 0 failed, 114 ignored** |
| `cargo test --workspace --locked --lib --tests` (default parallel) | **1249 passed, 0 failed, 114 ignored** |
| `cargo test -p ramforge-runtime --test cuda_paged_kv_m3_real --locked -- --ignored --nocapture --test-threads=1` | **5 passed, 0 failed** (5.78 s) |
| `cargo test -p ramforge-runtime --test cuda_paged_kv_real --locked -- --ignored --nocapture --test-threads=1` | **13 passed, 0 failed** (33.06 s; tiny-qwen2moe fixture executed with `FORGE_TINY_QWEN2MOE` set, no skip) |
| `cargo test -p ramforge-runtime --test native_kv_state_real --locked -- --ignored --nocapture --test-threads=1` | **3 passed, 0 failed** (13.61 s, R11.6) |
| `cargo test -p ramforge-runtime --test native_streaming_execution_real --locked -- --ignored --nocapture --test-threads=1` | **1 passed, 0 failed** (34.66 s, R11.7) |
| `cargo test -p ramforge-cli --test cuda_paged_status --locked -- --ignored --nocapture --test-threads=1` | **1 passed, 0 failed** (0.90 s) |
| `cargo test -p ramforge-runtime --doc --locked` | 0 doc tests, passed |
| `cargo clippy --workspace --all-targets --locked` | no warnings in M3 changed code; pre-existing workspace warnings remain |

Audit note: the previously timing-sensitive
`async_streaming::tests::concurrent_loads_complete_and_duplicate_requests_coalesce`
test now holds a worker with the existing deterministic test hook until the
duplicate request is submitted, removing its race with an already-completed
first load. Both serial and default-parallel full-workspace runs pass after
that fix.

M3 real test coverage (`crates/ramforge-runtime/tests/cuda_paged_kv_m3_real.rs`):

- `cuda_paged_kv_m3_release_completion_and_d2d_copy`:
  - operation lease defers release; completion snapshot reports exact
    resource id/generation, `release_requested=true`, `destroyed=false`,
    outstanding operations; timeout `PendingReleaseTimeout`; second release
    while pending rejected; pending block not reused; after lease drop
    completion reports `Destroyed` and drain finalizes; budget returns to
    source-only usage.
  - native D2D copy of one full K/V block: `async_d2d=true`, K/V D2D,
    `host_staging_bytes=0`, runtime `d2d_bytes` delta equals block bytes while
    H2D/D2H deltas are zero; same-block and mapped-destination rejected; cleanup
    and runtime stats reach zero owned bytes/in-flight operations.
- `cuda_paged_kv_m3_fork_cow_rollback_and_ownership_lifecycle`:
  - fork after 3 committed tokens shares 2 blocks (`owners=[0,1]`, native shared
    blocks 2, no budget increase); mapped release Busy; duplicate destination
    and missing source rejected;
  - stale generation, missing resource and mapped destination adapter COW calls
    leave manager mapping unchanged;
  - budget-exhausted manager COW allocation fails before sync/mutation and
    preserves sequence snapshot/native sharing; reserved blocks then drain;
  - successful COW copies 1 block with D2D-only runtime delta and zero host
    staging; sequence table/generation updates; source sequence unchanged;
    shared ownership drops to remaining block; consistency ok; private request
    is a deterministic no-op with no new counter; second shared block COWs;
    forked decode works; finishing owner retains shared blocks for remaining
    owner; final finish/cleanup returns budgets and native/runtime state to zero.
- `cuda_paged_kv_m3_service_fork_auto_cow_copy_and_release`:
  - service begins seq0 with 2 tokens, forks to seq1, shared resource appears in
    diagnostics;
  - decoding one token on seq1 auto-COWs shared block, charges one extra block,
    leaves seq0 mapping intact, reports shared=false and COW counters/consistency;
  - decoding the same token on seq0 yields logits matching seq1 within `1e-3`
    (narrow fork/COW prefix parity check);
  - explicit private COW no-op; service reserves a spare, performs native D2D
    copy with zero host staging, releases spare, waits pending releases, sees
    empty shared diagnostics and `cow_capability.supported=true`; finish both
    sequences and cleanup complete with zero budget; unload clean.
- `cuda_paged_kv_m3_fork_and_cow_failure_rollback_without_manager_mutation`:
  - deterministic native-sync failure injected after a provisional COW
    destination allocation (deliberately desynchronized manager committed-token
    mirror rejected by native `set_sequence`) returns a typed error, rolls back
    the destination and budget to the baseline, preserves sequence mapping and
    generation, leaves shared blocks unchanged and restores consistency;
  - stale native destination cells on an unmanaged slot reject fork placeholder
    binding with typed `StaleGeneration` instead of a spurious placeholder
    rollback/internal error, leave the source snapshot unchanged and create no
    destination manager sequence/budget delta; context/runtime teardown returns
    to zero owned bytes/leases/operations.
- `cuda_paged_kv_m3_finalize_after_context_drop_waits_for_destroyed_completion`:
  - a deferred-release block with a native operation lease survives context
    drop: `finalize_after_context_drop` retains the pending record and charged
    VRAM reservation while completion is not `Destroyed`;
  - dropping the last native operation retention lets forgeCORE complete
    destruction; only then does `finalize_after_context_drop` drop owner
    buffers, finalize the ledger and report zero residue.

Records: `results/m3_rtx3050_tests.log` and
`results/m3_cpu_tests_summary.log`.

## 5. Limitations and non-claims

- COW preparation is transactional and synchronous with targeted waits; there
  is no async COW commit scheduling, in-flight CUDA kernel cancellation,
  overlapped copy/decode policy, or host-staged copy fallback.
- Completion handles are owner-thread handles; `Send + Sync` is not claimed.
- No quantized KV, MLA/SWA/PLE/multi-position support, mixed CPU/CUDA paged
  placement, arbitrary-model compatibility, or performance claim.
- Real-model evidence is deliberately narrow: Qwen2.5-1.5B Q4_0, F16 KV,
  `block_tokens=3`, RTX 3050, one fork/auto-COW decode plus single-token source
  parity. It is not a claim of exhaustive/full real-model COW decode coverage
  across architectures, context lengths, sampling, speculative decode or other
  GPUs.
- The model-level fork path requires the public `Memory::copy_seq` native cell
  metadata sync described in §3.3 because of forgeCORE R14's native committed
  token invariant; it does not copy K/V payload bytes.
- Native model/context/compute VRAM remains outside RAMforge's
  `DeviceMemoryBudget`; only RAMforge-owned paged-KV block reservations are in
  that ledger.
- forgeCORE exposes no CUDA fault-injection hook. Deterministic manager/adapter
  failure tests cover native-sync rejection after spare allocation, stale
  destination placeholder-bind rejection, pending completion retention across
  context drop, lease-forced deferred release/timeouts and rollback/error
  propagation; a hardware asynchronous D2D transfer failure or a native
  `NativeStreamingReleaseState::Failed` completion cannot be injected through
  the public API and remains a validation gap (the failed-completion path is
  reviewed to remain charged, un-reused and error-surfaced, never finalized).
- Broader validation and any future asynchronous/overlapped COW or kernel
  cancellation contract remain later milestones. forgeCORE R14 remains at
  `52dd15a...`; RAMforge changed no forgeCORE files.
