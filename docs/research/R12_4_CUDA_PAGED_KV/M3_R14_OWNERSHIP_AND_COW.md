# R12.4 M3 — forgeCORE R14 ownership, deferred-release completion and paged-KV copy/fork/COW integration

Date: 2026-12-18. Repository: RAMforge. Branch: `main`.

Status: **M3 complete for the documented scope**. RAMforge integrates the
stable public ownership/copy/fork/COW APIs of forgeCORE R14
`52dd15a949915c27042aa3f603487ee4bf8dffba` without changing forgeCORE, adding
a local `[patch]`, or treating `forge-sys`/ggml/llama.cpp as direct RAMforge
dependencies. This is a correctness/lifecycle milestone, not a performance or
full-model-coverage claim.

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
  completion path; no host-staging fallback exists.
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

1. an unchanged-table metadata rebind of the source with the manager's committed
   token count so forgeCORE's mirror and native state agree (advances source
   table generation by one);
2. a placeholder destination bind with the source table and generation at
   committed 0;
3. public `Memory::copy_seq(source, destination)`, which clones only native
   cell position/sequence metadata and shares paged blocks (no K/V payload
   copy in paged mode);
4. `gpu_paged_kv_fork_sequence(source, destination, source_generation + 1,
   source_generation)` which commits forgeCORE retentions/refcounts and native
   table generation;
5. rollback of the placeholder (unbind + `remove_range`) and provisional cells
   on any failure, before mirroring managers owners/sequence.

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
7. rolls provisional blocks back on allocation/native failure. Budget failure
   occurs before native sync and leaves sequence generation/table unchanged.
   Adapter-level stale generation, missing destination and mapped destination
   requests are also validated to leave mapping unchanged.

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
| `cargo test --workspace --locked --lib --tests -- --test-threads=1` | **1249 passed, 0 failed, 112 ignored** |
| `cargo test -p ramforge-runtime --test cuda_paged_kv_m3_real --locked -- --ignored --nocapture --test-threads=1` | **3 passed, 0 failed** (4.36 s) |
| `cargo test -p ramforge-runtime --test cuda_paged_kv_real --locked -- --ignored --nocapture --test-threads=1` | **13 passed, 0 failed** (23.12 s; tiny-qwen2moe test SKIPs without fixture env) |
| `cargo test -p ramforge-cli --test cuda_paged_status --locked -- --ignored --nocapture --test-threads=1` | **1 passed, 0 failed** (0.75 s) |
| `cargo test -p ramforge-runtime --doc --locked` | 0 doc tests, passed |
| `cargo clippy --workspace --all-targets --locked` | no warnings in M3 changed code; pre-existing workspace warnings remain |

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
- Broader validation and any future asynchronous/overlapped COW or kernel
  cancellation contract remain later milestones. forgeCORE R14 remains at
  `52dd15a...`; RAMforge changed no forgeCORE files.
