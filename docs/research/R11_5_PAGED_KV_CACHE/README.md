# R11.5 — Paged KV Cache & Context Memory Engine

Date: 2026-12-16. Repository: RAMforge. Branch: `main`.

> **Milestone identifier note.** The mission brief called this work "R11.4",
> but `docs/research/R11_4_EXPERT_BOUNDARY/` already records the completed
> R11.4 forgeCORE expert-boundary / static-placement milestone (commit
> `1504aa0`). To avoid a documentation/evidence collision, the paged KV work is
> recorded here as **R11.5** and is scoped entirely to RAMforge.

R11.5 implements a bounded, host-side paged KV cache and context memory manager
integrated with the existing `SharedMemoryBudget` (`MemoryBudget` remains the
single accounting authority). It is a **host memory-management foundation** for
future long-context and multi-sequence work.

## 1. Mandatory audit (initial HEAD `1504aa0`)

- Repository state at audit: RAMforge `main` clean, local HEAD `1504aa0`
  (`feat: integrate forgeCORE expert boundary and static MoE placement`), one
  commit ahead of `origin/main` (`c39a9d1` R11.3). No untracked RAMforge files
  were present. forgeCORE was being changed by a parallel session; it was not
  modified by this mission.
- **Existing KV code to preserve:** `crates/ramforge-runtime/src/kv_cache.rs`
  contains the contiguous `KvCache` used by the legacy CPU inference engine
  (`inference.rs`, `streaming_model.rs`, `streaming_overlap.rs`). It stores
  per-layer contiguous `Vec<Vec<f32>>` K and V in
  `[position][kv_head][head_dim]`, grows in 256-token chunks via
  `new_with_budget`/`grow_to_with_budget`, and already follows the
  reserve-before-allocate / release-after-drop budget rules. It is preserved
  unchanged.
- **Existing KV intelligence:** `kv_intel::{architecture, formats, registry}`
  provides metadata-level KV architecture inspection, 256-token allocation
  estimates, format capability/quality evidence and CLI `kv inspect/estimate/
  allocation/quality/budget/reuse/sequences/history`. It does not allocate
  paged storage and does not provide a token-to-block table or attention
  integration.
- **Existing shared budget:** `shared_budget.rs` wraps one
  `ramforge_core::MemoryBudget` in a mutex, reports pressure and category bytes,
  and already classifies `kv:*` / `*:kv:*` charges as `BudgetCategory::KvCache`.
  R11.0 weights, R11.2 experts and R11.3 async staging already use the same
  budget. No parallel ledger or category redesign was needed.
- **Existing runtime abstractions:** R11.0 `WeightStreamingManager` (resident
  weight units + staging), R11.2 `ExpertCacheManager` (expert windows and
  prefetch), R11.3 `AsyncWeightRuntime` (bounded worker pool + charged staging)
  and `forgeCORE` static expert boundary. Native execution still owns a
  contiguous/native KV cache; R10/R11 capability docs explicitly state there is
  no native paged KV block table or KV tier migration.
- **Milestone conflict:** R11.4 is already occupied by the forgeCORE expert
  boundary; see the note above.

## 2. Architecture (`paged_kv.rs`)

### 2.1 Core abstractions

| Type | Purpose |
|---|---|
| `KvCacheConfig` | context id, block/page token size, layer/head/dimension counts, element format, max blocks, max tokens/sequence, max sequences, max free blocks, max retained prefixes, eviction policy |
| `KvBlockLayout` | metadata-only arithmetic: K/V bytes per token and per block, element size, separate K/V dimensions |
| `KvBlockId` | monotonic logical block id (never reused) |
| `KvBlockTable` | sequence logical block list plus mapping of token position to `(logical_block, slot_in_block)` |
| `KvBlock` | public block descriptor: physical slot, refcount, immutable flag, last-used tick, K/V byte sizes |
| `KvSequence` | explicit `KvSequenceId`, `KvContextId`, `token_count`, block table, last-used tick |
| `KvPrefixInfo` | retained immutable prefix handle with token count and shared block ids |
| `KvCacheManager` | thread-safe owner of sequence tables, prefix handles, logical blocks, physical slots and the shared budget |
| `KvCacheStats` / `KvCacheSnapshot` | accounting, reuse, COW, prefix, allocation-failure and pressure diagnostics |
| `KvAccountingCheck` | verifies every slot has matching budget charges and no stale `kv:paged:*` charge remains |

### 2.2 Block layout and token-to-block mapping

Each physical slot owns **separate K and V byte buffers** sized
`n_layers * block_tokens * n_kv_heads * head_dim_side * element_bytes`. Within
each side:

```text
[layer][slot_in_block][kv_head][head_dim]
```

A logical token position `p` maps to logical block `p / block_tokens` and
slot-in-block `p % block_tokens`. A sequence allocates a new block only when
`p` crosses a block boundary; creating an empty sequence allocates **no** KV
storage and no contiguous maximum-context buffer. `append_token` writes all
layers for one token atomically in sequence-visibility terms: a failed append
leaves `token_count` and committed history unchanged (verified by an injected
K-written / V-failed test). `read_token` and `read_layer_range` decode
committed positions only and validate sequence, layer, position and range.

### 2.3 Physical slots, logical blocks and lifecycle

- Logical `KvBlockId`s and physical slot ids are separate monotonic id spaces.
  A block id is never reused, avoiding stale-id aliasing to another sequence.
- A block has `ref_count` references from sequence block tables and retained
  prefix handles. It is freed only when `ref_count` reaches zero.
- When freed, the physical slot is either retained in the bounded free-slot pool
  (`max_free_blocks`, still charged) for reuse, or its buffers are dropped and
  both budget charges are released. `trim_free_blocks` explicitly drops retained
  free slots.
- `KvCacheManager` holds an internal `Mutex` for tables/slots and takes the
  shared budget lock inside it (consistent order: **manager state → budget**).
  Async streaming workers use scheduler → budget → weight-manager ordering and
  never acquire the KV manager lock; there is no cross-manager lock cycle.

### 2.4 Sequence operations

- `create_sequence(context_id, sequence_id)` — explicit context match and
  duplicate/limit checks.
- `append_token(sequence_id, k, v)` — validates input lengths, allocates/COWs a
  block if needed, writes K/V for every layer, advances `token_count`.
- `read_token` / `read_layer_range` / `position_mapping` — retrieval and
  mapping diagnostics.
- `truncate_sequence(sequence_id, keep_tokens)` — partial release; blocks past
  the kept range decrement refs/free; a partial kept block remains visible only
  to `keep_tokens`.
- `release_sequence` / `cancel_sequence` — complete cleanup; duplicate release
  returns `UnknownSequence` without touching the budget.
- `fork_sequence` / `fork_prefix` — clone/fork a sequence or prefix sharing
  immutable blocks with incremented refcounts.
- `seal_prefix` / `create_sequence_from_prefix` / `release_prefix` — retained
  prefix handle lifecycle.
- `shutdown` — idempotent manager shutdown: cancels active sequences, drops
  prefixes/blocks/slots, drops buffers before releasing every budget charge, and
  returns a report. `Drop` provides best-effort cleanup for callers that forget
  explicit shutdown.

### 2.5 Prefix sharing, copy-on-write and retention

- Sealing a prefix or forking/attaching a prefix marks shared blocks
  `immutable = true` and increments their refcount. Shared block contents are
  never mutated in place.
- Any append into a block with `ref_count > 1` or `immutable = true` triggers
  copy-on-write: a fresh logical block/fresh slot is allocated and charged, the
  old K/V payload is copied into it without an uncharged temporary buffer, the
  table entry is swapped, the old block ref is released, and only then is the
  new token written. The new block slot co-exists with the old slot during the
  copy, so the real peak is accounted.
- `trim`/release of a sequence only decrements refcounts for shared blocks.
  Other sequences and retained prefixes keep their blocks intact.
- Eviction policy:
  - `Reject`: capacity or budget exhaustion fails explicitly; retained prefixes
    at the retention cap are rejected rather than evicted.
  - `EvictUnreferencedLru`: under capacity/budget pressure, retained prefix
    entries are evicted in LRU order; **only blocks whose refcount reaches zero**
    are freed. Blocks referenced by any active sequence are never evicted.
    Prefix handles are cache entries and may become stale (`UnknownPrefix`)
    after retention eviction; active sequence data is never sacrificed.
- `seal_prefix` respects `max_retained_prefixes`; with `Reject` it returns
  `PrefixCapacityExceeded`, with `EvictUnreferencedLru` it evicts the oldest
  retained prefix.

### 2.6 Representation and future formats

- Metadata (`KvCacheConfig`/`KvBlockLayout`) is separated from physical slot
  buffers; K and V head dimensions can differ.
- Implemented element storage: **F32**, **F16**, **BF16** with explicit
  encoding/decoding. F16/BF16 are lossy precision formats; synthetic round-trip
  tests check tolerance only. No model-quality validation is claimed, and no
  quantized KV is used.
- Quantized formats (`Q8_0`, `Q5_1`, `Q5_0`, `Q4_1`, `Q4_0`, mirrored from
  existing `KvCacheType`) are rejected with `UnsupportedFormat` in this
  milestone. Extension path: add a format descriptor with block width/bytes and
  per-layer-slot packing to the metadata/layout layer, keep physical storage as
  opaque host buffers, and add validation/quality gates before admitting any
  quantized KV. No lossy quantization was introduced.
- Host buffers are ordinary `Vec<u8>` slots. Nothing pretends they are GPU
  buffers; a future device tier would need explicit transfer handles and
  separate device accounting.

## 3. Shared memory budget integration

Every physical slot is charged as two `kv:*` entries:

```text
kv:paged:{manager_id}:slot:{slot_id}:key
kv:paged:{manager_id}:slot:{slot_id}:value
```

`shared_budget::classify_charge_name` maps these to `BudgetCategory::KvCache`
without changing the existing classification rule. `MemoryBudget` remains the
single ledger; `SharedMemoryBudget` provides pressure, availability and category
snapshots.

Rules enforced:

1. **Reserve before allocation.** K is reserved before its `Vec` is allocated;
   V is reserved before its `Vec` is allocated. A K-then-V failure drops the
   buffers and releases the K charge (`budget_rollbacks` counter); injected host
   allocation failure after K allocation is tested to roll back the same way.
2. **Release after drop.** Slot buffers are dropped before their charges are
   released. Free-slot retention keeps the charge live until explicit trim,
   eviction or shutdown.
3. **No double-free/stale reservations.** Slot ids are monotonic and removed
   from the slot table exactly once; a second release is rejected with
   `UnknownSequence`/`UnknownPrefix`. `verify_accounting()` checks every slot's
   two charges, totals and absence of stale `kv:paged:*` names.
4. **Shared pressure.** Weight streaming, MoE expert cache, async worker staging
   and KV blocks all compete in one `MemoryBudget`. Real pressure evidence loads
   actual local-model weights/expert slices through the existing R11.3/R11.2
   managers while KV allocations consume the remainder. Existing R11.0/R11.2/
   R11.3 behavior is untouched because they already share `SharedMemoryBudget`.
5. **Explicit failures.** Insufficient budget returns
   `KvError::InsufficientMemory` with requested/available/total/used; capacity
   exhaustion returns `KvError::CapacityExceeded`; allocation/rollback failures
   are counted in stats and surfaced to callers.

## 4. CLI usage and benchmark interpretation

New command:

```bash
ramforge kv paged-bench --scenario SCENARIO [options] [--json]
```

Common options: `--context-id`, `--block-tokens`, `--layers`, `--kv-heads`,
`--head-dim-k`, `--head-dim-v`, `--format f32|f16|bf16`, `--ram`,
`--tokens`, `--sequences`, `--threads`, `--cycles`, `--prefix-tokens`,
`--suffix-tokens`, `--max-blocks`, `--max-tokens-per-sequence`,
`--max-sequences`, `--free-blocks`, `--retained-prefixes`,
`--eviction-policy reject|evict-unreferenced-lru`, `--model PATH`,
`--pressure-source weight-streaming|expert-cache`, `--pressure-staging`, and
`--json`.

Scenarios:

- `allocation-release` — allocate/append/release at several token lengths,
  reporting bytes and block counts at each step.
- `append-retrieve` — append deterministic synthetic tokens, read all tokens
  and layer ranges, verify round-trip.
- `concurrent-sequences` — multiple OS threads create/append/read/release
  distinct sequences against one manager.
- `memory-vs-tokens` — token-by-token growth, showing bytes change only at block
  boundaries.
- `reuse-fragmentation` — enable `--free-blocks`, release/reallocate across
  cycles, report free-slot reuse and explicit trim.
- `prefix-cow` — seal a prefix, attach/fork sequences, append divergent suffix,
  verify shared prefix preservation and count copy-on-write.
- `failure-cleanup` — constrained-budget append failure/rollback, duplicate
  release rejection and clean shutdown.
- `contiguous-baseline` — compare paged F32 allocation against the existing
  contiguous `KvCache` for the same shape.
- `memory-pressure` — requires a real local `--model PATH`; runs real
  weight-streaming or async expert-cache allocations in the same
  `SharedMemoryBudget`, then allocates KV blocks until explicit pressure
  exhaustion, releases KV, and then releases the streaming/expert source.

Interpretation constraints:

- All synthetic KV values are deterministic; scenarios validate **host memory
  management**, not model attention, model quality, inference or production
  throughput.
- Engine timings are debug-build wall times on this machine; they include lock
  and allocation overhead and are not performance guarantees.
- `memory-pressure` performs real local-model reads through existing streaming
  managers; OS page cache is not controlled, and no storage throughput claim is
  made.
- No native PagedAttention, GPU/VRAM KV residency or device transfer is
  implemented or implied.

### 4.1 Reproducible commands

```bash
export LD_LIBRARY_PATH="/home/neon/Documents/CODE LOCAL/forge/native/build/bin"

# Synthetic host-KV scenarios (examples mirror docs/research/R11_5_PAGED_KV_CACHE/results)
target/debug/ramforge kv paged-bench --scenario append-retrieve \
  --tokens 64 --block-tokens 16 --layers 4 --kv-heads 4 \
  --head-dim-k 64 --head-dim-v 64 --max-blocks 256 \
  --max-tokens-per-sequence 512 --ram 64MiB --json

target/debug/ramforge kv paged-bench --scenario prefix-cow \
  --tokens 40 --block-tokens 8 --suffix-tokens 6 --layers 4 --kv-heads 4 \
  --head-dim-k 64 --head-dim-v 64 --max-blocks 256 \
  --max-tokens-per-sequence 512 --retained-prefixes 8 --ram 64MiB --json

target/debug/ramforge kv paged-bench --scenario memory-pressure \
  --pressure-source expert-cache \
  --model "/mnt/ssd-2tb/models/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf" \
  --layers 2 --kv-heads 2 --head-dim-k 64 --head-dim-v 64 \
  --block-tokens 16 --tokens 64 --ram 20MiB --pressure-staging 8MiB \
  --max-blocks 2048 --max-tokens-per-sequence 4096 --json
```

## 5. Validation evidence

Raw JSON is in [`results/`](results/). All commands exited 0 and reported
`verification_passed=true`, `accounting_before_shutdown.ok=true`,
`accounting_after_shutdown.ok=true`, and `budget_after_full_cleanup.used_bytes=0`.

### 5.1 Synthetic host KV scenarios

Default synthetic layout: 4 layers, 4 KV heads, K/V head dim 64, F32, block 16
tokens; a block is 65,536 B K + 65,536 B V = 131,072 B (8,192 B/token).

| Scenario | Key observed result |
|---|---|
| `allocation-release` | 1/16/32/64 tokens used 1/1/2/4 blocks = 128 KiB/128 KiB/256 KiB/512 KiB; every release returned budget to 0; `tokens_appended=113`, `blocks_allocated=freed=8` |
| `append-retrieve` | 64 tokens → 4 blocks, 524,288 B, 8,192 B/token; append 5.87 ms, full read 11.57 ms; `tokens_read=192` including ranges |
| `append-retrieve` F16 | 64 tokens → 4 blocks, 262,144 B, 4,096 B/token; verified within F16 tolerance |
| `concurrent-sequences` | 4 threads × 1 sequence × 64 tokens: 256 appended/read, 16 blocks allocated/freed, budget 0, accounting ok |
| `memory-vs-tokens` | bytes grew only at block boundaries: 0 tokens → 0 B; 1 token → 131,072 B; 17 → 262,144 B; 33 → 393,216 B; 49 → 524,288 B; release → 0 B |
| `reuse-fragmentation` | 4 cycles × 64 tokens with `max_free_blocks=8`: 4 physical slots created, reused 12 times; 4 free slots retained while charged (524,288 B) then trimmed to 0 |
| `prefix-cow` | 36-token prefix (block 8, non-aligned), 3 sequence references, 2 forks/attach, 1 copy-on-write of 65,536 B; source/child/fork prefix data verified; all released to 0 |
| `failure-cleanup` | forced V reservation failure after K reservation: rollback counted, used bytes stayed 0; duplicate release rejected (`UnknownSequence`); clean shutdown |
| `contiguous-baseline` | 64 tokens: paged 4 blocks = 524,288 B equals contiguous actual-token bytes 524,288 B; contiguous max-context preallocation (512 tokens) = 4,194,304 B (8× larger); both verified |

### 5.2 Shared-budget pressure with real local models

- **Weight streaming (Qwen2.5-1.5B-Instruct Q4_0):** 1 worker staging 1 MiB +
  1,024 B resident tensor = 1,049,600 B before KV. With an 8 MiB total budget,
  KV allocated 223 blocks / 3,568 tokens / 7,307,264 B, then failed explicitly
  on `kv:paged:1:slot:224:value` (`requested 16384, available 15360`). KV
  shutdown released 7,307,264 B and left weight + staging charges 1,049,600 B
  intact; runtime shutdown + weight manager close returned the budget to 0.
- **Async expert cache (DeepSeek-Coder-V2-Lite-Instruct Q4_K_M):** one pinned
  async expert window used 6,307,840 B expert bytes + 8,388,608 B worker
  staging = 14,696,448 B before KV. With a 20 MiB total budget, KV allocated
  191 blocks / 3,056 tokens / 6,258,688 B, then failed explicitly on the V
  reservation at full budget. KV shutdown released 6,258,688 B and left expert
  + staging charges 14,696,448 B intact; window completion and cache close
  returned the budget to 0.
- Both runs show distinct `ModelWeights`/`Experts`, `Staging` and `KvCache`
  category bytes in one `SharedMemoryBudget` snapshot, verifying shared
  contention without a second ledger.

### 5.3 Tests

New unit tests cover:

- `paged_kv` (14 tests): config/layout validation; block-table mapping and
  usage-proportional growth; incremental append/read and range retrieval;
  F16/BF16 round-trip tolerance; invalid IDs/lengths and duplicate release;
  partial truncate and cancel; shared prefix fork/attach/COW/retention; eviction
  policy (`Reject` vs `EvictUnreferencedLru`) protecting active sequences;
  allocation failure and host-allocation rollback; partial K-write/V-failure
  atomicity; free-slot reuse and trim; concurrent threads; budget exhaustion
  with live async streaming workers (`AsyncWeightRuntime`); shared-budget
  category checks; shutdown idempotence and zero residual charges.
- `paged_kv_bench` (3 tests): scenario parsing and synthetic scenario suite;
  concurrent/prefix COW; memory-pressure path with weight streaming and expert
  cache on a synthetic GGUF fixture.

**Full workspace validation:** `cargo test --workspace` — **1,200 passed /
0 failed / 91 ignored** (exit 0). Targeted clippy on `ramforge-runtime` and
`ramforge-cli` reported no new warnings in the new paged KV modules; existing
unrelated baseline warnings remain.

## 6. Current limitations and explicit distinction of claims

1. **Implemented host-side KV management:** bounded paged host-RAM KV manager
   with block tables, explicit context/sequence IDs, K/V separation, incremental
   append/retrieve, multi-sequence concurrency, partial/complete release,
   prefix sharing/COW/retention, eviction policy, shared-budget accounting,
   failure rollback and clean shutdown.
2. **Validated synthetic KV operations:** deterministic synthetic append/read,
   concurrency, prefix/COW, reuse, failure injection and cleanup tests and CLI
   benchmarks. These are not model attention or inference measurements.
3. **Not implemented — native attention integration:** the legacy contiguous
   `KvCache` remains the only KV path consumed by the current CPU inference
   engine; native/forgeCORE attention does not consume `KvCacheManager` yet. No
   native PagedAttention kernel/page table exists.
4. **Not implemented — GPU KV residency/transfer:** no VRAM KV buffers,
   host↔device KV transfer, pinning or device placement. Host slots are not GPU
   buffers.
5. **Not validated — long-context inference:** no model was run with paged KV
   attention or long contexts; no throughput/quality claim is made.

Other limitations:

- `KvCacheManager` uses one manager-scoped context id (explicitly passed when
  creating sequences; mismatches are rejected). Multiple managers/contexts can
  share the budget but do not share blocks or prefixes.
- The internal state lock is held for metadata updates and budget operations;
  no storage I/O occurs in the KV manager. Future integration must keep native
  compute outside this lock.
- Prefix retention eviction can invalidate an old prefix handle (`UnknownPrefix`);
  sequence data is never evicted. Shared immutable blocks are copied on write
  rather than mutated.
- F16/BF16 are precision-reduced formats without model-quality evidence;
  quantized KV formats are rejected until a layout/quality gate is added.
- Free-slot retention is bounded by `max_free_blocks` and remains charged until
  reused, trimmed or shut down.
- The `memory-pressure` scenario requires a local model and performs real
  reads; page cache is uncontrolled and timings are not storage throughput
  benchmarks.

## 7. Future forgeCORE contract

See [`FORGECORE_PAGED_KV_CONTRACT.md`](FORGECORE_PAGED_KV_CONTRACT.md). The
minimum next step is a safe forgeCORE/native KV-handle contract at attention /
layer boundaries with explicit block-table consumption, buffer lifetime, COW/
prefix semantics, cancellation and truthful residency observation. Device KV
tiers/transfer and dynamic movement remain blocked until that host contract
exists.

## 8. Recommended next mission

**R11.6 — forgeCORE paged KV boundary (host first):** expose a safe native
attention/context API that accepts a RAMforge-owned paged KV handle (or a
layer/KV block descriptor + buffer handoff) and consumes it for validated
token append/read, with explicit lifetime, COW/prefix and rollback semantics.
Validate against a real model baseline before attempting device KV residency or
transfer. R11.5 is prerequisite memory management; native integration is the
blocking dependency.
