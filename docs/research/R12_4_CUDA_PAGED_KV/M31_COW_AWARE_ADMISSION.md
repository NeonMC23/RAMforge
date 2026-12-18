# R12.4 M3.1 — COW-aware paged-KV admission and budget planning

Date: 2026-12-18. Repository: RAMforge. Branch: `main`.

Status: **implemented for the documented scope**. This is a RAMforge-only
admission-planning improvement over M3. It does not modify forgeCORE, the root
Forge repository, the dependency pin (`forgeCORE R14
52dd15a949915c27042aa3f603487ee4bf8dffba`), native CUDA code, resource
ownership, generations, leases, completion tracking or COW execution.

## 1. Problem addressed

R15/M3 admission planned logical page growth from continuation token count and
the sequence's existing physical block count. When a planned decode write
touched a block shared by another sequence (or a natively immutable block), the
manager needed an additional private COW destination block, but admission did
not include that spare-block demand. Tight-budget requests could therefore be
accepted during preflight and then fail at the manager allocation boundary.

M3.1 distinguishes logical page growth from COW spare-destination demand so
the admission decision and diagnostics reflect the full physical block plan.
The manager/budget boundary remains authoritative and unchanged as the final
safety check; admission remains a read-only planning decision, not a
reservation.

## 2. Sources of truth (no duplicated native state)

Admission planning consumes only the existing RAMforge manager snapshot,
DeviceMemoryBudget snapshot and native observations already embedded in that
snapshot:

| Fact | Source of truth |
|---|---|
| Logical page growth | `GpuPagedKvAdmissionRequest::DecodeSequence.continuation_tokens` + sequence `committed_tokens`, `block_tokens`, and existing `blocks` |
| Shared-block ownership | `CudaPagedKvManager` sequence `logical_mapping` and block `owners` (`owners.len() > 1`) |
| Immutable existing pages | snapshot block `native_observation.observation.immutable` (from public forgeCORE observation) |
| Existing COW-required pages | `GpuAdmissionSequenceState.cow_blocks: Vec<GpuAdmissionCowBlock { logical_index, block_id }>` built from the live snapshot |
| Immediately reusable free blocks | `snapshot.pool_counts.reusable_blocks` — free blocks passing manager/native quiescence checks only |
| Blocked/mapped/pending blocks | `blocked_free_blocks`, mapped state, and `pending_release_blocks` are never treated as reusable |
| Pending/deferred release capacity | `DeviceMemoryBudget.pending_release_bytes` remains charged and excluded from `available_bytes` until exact completion destroys the resource |
| Device capacity/budget | `DeviceMemoryBudget` snapshot (`available_bytes`, `used_bytes`, `effective_limit_bytes`, pending bytes) |
| Sequence-local decision | pure `evaluate_gpu_paged_kv_admission`; caller records counters only |

No forgeCORE registry, native resource, completion handle, CUDA object or
owner/lease logic was duplicated. The inference service reads the manager
snapshot to build each sequence's `cow_blocks` metadata; sequence state is
empty when no mapped page is shared or immutable.

## 3. Accounting model

For a `DecodeSequence` request with `continuation_tokens > 0`:

- `logical_new_blocks = block_count(committed + continuation) - existing_blocks`
  (saturating at zero).
- `logical_blocks_required = existing_blocks + logical_new_blocks`.
- The planned write positions are `[committed, committed + continuation)`.
  Their logical page range is
  `[committed / block_tokens, (total_tokens - 1) / block_tokens]`.
- `cow_blocks_required` is the number of **unique physical `block_id`s** among
  `state.cow_blocks` whose `logical_index` is in that range and `<
  state.blocks`. Existing-only pages are considered: logical growth pages are
  freshly allocated private pages and need no COW destination. Multiple
  positions in the same shared block, duplicate metadata entries, and repeated
  physical block IDs are deduplicated with a `BTreeSet`.
- `planned_physical_new_blocks = logical_new_blocks + cow_blocks_required`.
- `planned_physical_blocks_total = logical_blocks_required + cow_blocks_required`.
- `reusable_free_blocks_applied = min(planned_physical_new_blocks, reusable_free_blocks)`.
- `new_blocks_required = planned_physical_new_blocks - reusable_free_blocks_applied`.
- `new_bytes_required = new_blocks_required * block_bytes`.

`BeginSequence` and `AllocateBlocks` have `cow_blocks_required = 0` and retain
their existing logical-growth/block-demand behavior. Private-only decode
requests also produce `cow_blocks_required = 0` and preserve prior admission
results. `new_blocks_required` continues to mean fresh physical blocks that
must be budgeted after reusable free blocks are applied; it now includes COW
spare demand, while `logical_new_blocks` and `cow_blocks_required` expose the
two components separately.

## 4. Decision diagnostics and rejection reasons

`GpuAdmissionDecision` now carries (serde-defaulted additive fields for older
JSON readers):

- `logical_blocks_required`, `logical_new_blocks`;
- `cow_blocks_required`;
- `planned_physical_new_blocks`, `planned_physical_blocks_total`;
- `reusable_free_blocks_applied`, `new_blocks_required`, `new_bytes_required`;
- `available_bytes_at_evaluation`, `pending_release_bytes_reserved`;
- `reusable_free_blocks_available`;
- `pending_release_blocks_at_evaluation`, `blocked_free_blocks_at_evaluation`;
- existing state/generation/active-sequence/rejection/notes fields.

`GpuAdmissionRejection` carries the matching planning fields plus existing
available/capacity/pending/reusable/sequence limit details. Its message also
prints logical growth, COW demand, total planned physical demand, available
capacity, pending-release bytes/blocks and eviction policy.

Rejection classification preserves existing behavior where no COW demand is
involved and adds one specific code:

- `pending_release_reserved` — pending-release bytes could cover the total
  shortfall (`required_new_bytes <= available_bytes + pending_release_bytes`),
  but those bytes remain charged and unavailable until exact completion.
- `cow_spare_capacity_insufficient` — `cow_blocks_required > 0`, the total
  physical demand exceeds available capacity, pending releases do not cover the
  shortfall, and logical-growth-only demand would fit available capacity. This
  identifies a shortage caused specifically by COW destinations.
- `budget_insufficient` — remaining non-pending budget shortfall (including
  logical growth exceeding capacity), as before.
- Existing configuration/geometry/sequence/device/capability/consistency
  rejections are unchanged.

The new code is counted by `GpuAdmissionState` with every other typed rejection
and is visible through the existing admission snapshot/status/diagnostics.

## 5. Reservation, concurrency and allocation boundaries

- `evaluate_gpu_paged_kv_admission` remains pure and read-only. It allocates,
  reserves or mutates nothing. Rejected, cancelled or abandoned admission
  decisions therefore acquire no reservation to leak; tests assert budget
  snapshots remain unchanged.
- Actual reservations happen only in the existing single-owner-thread manager
  and `DeviceMemoryBudget` mutex-backed ledger. No scheduler, async execution
  or new synchronization was added.
- Admission is not a capacity promise. If capacity or COW ownership changes
  between planning and execution (for example a fork shares a formerly private
  block, or another allocation consumes spare capacity), the manager
  revalidates ownership, COW destination allocation and budget at execution
  and rolls back provisional destinations on failure.
- Explicit low-level manager/service preparation APIs (`cuda_paged_kv_prepare_cow_write`,
  `cuda_paged_kv_copy_block`, direct manager calls) are not admission-gated;
  they are authoritative manager-boundary operations. Admission planning
  covers the decode write path and the existing request operations.

## 6. Limitations and non-claims

- The estimate uses the current snapshot of shared/immutable ownership and the
  requested decode continuation range. It does not predict future writes,
  speculative forks or ownership changes after planning; the manager boundary
  handles those safely.
- Admission accounts only RAMforge-owned paged-KV blocks in its device budget.
  Native model/context/compute VRAM remains outside that ledger.
- COW preparation remains synchronous with targeted waits; no async COW commit
  scheduling, kernel cancellation, host-staged fallback, quantized KV, or new
  native execution capability is introduced.
- Hardware validation below is automated real-GPU evidence on the available
  RTX 3050 and local Qwen model. **Manual validation: NOT TESTED** — no manual
  interactive CLI/service run was performed by the user.

## 7. Tests and validation

### Deterministic CPU tests (`gpu_admission.rs`)

Added/updated tests cover:

- no shared blocks / private-only decode: `cow_blocks_required = 0` and prior
  logical-growth/block-demand fields preserved;
- one shared block requiring one destination, with repeated continuation
  positions and duplicate COW metadata deduplicated to one block;
- multiple shared blocks with logical growth: logical-growth and COW demand
  reported separately and combined;
- sufficient total capacity for logical growth plus COW demand;
- sufficient logical-growth capacity but insufficient COW capacity ->
  `CowSpareCapacityInsufficient` with exact plan fields;
- reusable free blocks applied to COW demand and pending-release bytes
  blocking COW capacity with `PendingReleaseReserved`;
- rejected/abandoned admission leaving `DeviceMemoryBudget` untouched;
- two concurrent admission plans competing through the existing mutex-backed
  budget reservation path with a deterministic barrier: exactly one reservation
  wins, the loser is rejected without leak, and cancelling/rolling back the
  winner restores zero usage;
- existing non-COW admission and failure/state tests remain green.

### Automated real-GPU validation (RTX 3050, Qwen2.5-1.5B-Instruct Q4_0, F16)

`cuda_paged_kv_m31_cow_aware_admission_and_manager_boundary_enforcement` in
`crates/ramforge-runtime/tests/cuda_paged_kv_m3_real.rs` verified:

- live service admission context built from the real manager snapshot; begin
  sequence 0 with 2 committed tokens in one block and three-block budget;
- pre-fork decode of seq0 accepted with zero COW/logical growth;
- fork seq0 -> seq1 sharing the block; subsequent sandboxed decode preflight
  reports `logical_blocks_required=1`, `logical_new_blocks=0`,
  `cow_blocks_required=1`, `planned_physical_new_blocks=1`,
  `planned_physical_blocks_total=2`, `new_blocks_required=1`,
  `new_bytes_required=block_bytes`, and remains read-only/no-reservation;
- after reserving the two spare blocks (full budget), the explicit manager
  preparation boundary rejects COW allocation after the previously accepted
  admission (and after fork changed COW demand from 0 to 1), preserving both
  sequence mappings/generations, shared ownership, three-block budget and
  consistency;
- COW-aware preflight rejects with `cow_spare_capacity_insufficient` and
  matching decision/rejection diagnostics; actual service decode returns
  `AdmissionRejected`, increments rejection counters/kinds, records zero
  boundary rejections, and leaves budget/mappings/consistency unchanged;
- releasing the temporary reservations and draining pending releases restores
  the admitted plan; actual `cuda_paged_kv_decode_sequence` then executes native
  COW (budget becomes two blocks, mappings diverge, no shared block remains,
  consistency ok, COW counters increase), followed by clean finish/cleanup.

Validation commands and results (forgeCORE R14
`52dd15a949915c27042aa3f603487ee4bf8dffba`, `native-r1211`, local Qwen and
DeepSeek models, RTX 3050 where applicable):

| Command | Result |
|---|---|
| `cargo check --workspace --all-targets --locked` | passed; pre-existing warnings only |
| `cargo clippy --workspace --all-targets --locked` | exit 0; no warnings in changed M3.1 code; pre-existing workspace warnings remain |
| `cargo test --workspace --locked` (default parallel) | **1255 passed, 0 failed, 115 ignored** |
| `cargo test --workspace --locked --lib --tests -- --test-threads=1` | **1255 passed, 0 failed, 115 ignored** |
| `cuda_paged_kv_m3_real` (RTX 3050, ignored suite) | **6 passed, 0 failed** |
| `cuda_paged_kv_real` (RTX 3050, ignored suite, tiny fixture executed) | **13 passed, 0 failed** |
| `cuda_paged_status` CLI ignored read-only test | **1 passed, 0 failed** |
| R11.6 `native_kv_state_real` | **3 passed, 0 failed** |
| R11.7 `native_streaming_execution_real` | **1 passed, 0 failed** |

Records: `results/m31_cpu_tests_summary.log` and
`results/m31_rtx3050_tests.log`.
