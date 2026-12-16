# R11.6 — Native KV State Cache & Context Checkpointing

Date: 2026-12-16. Repository: RAMforge. Branch: `main`.
Initial HEAD: `9374817131004191e3be1e49d9700c197d9ff8b3` (clean; equals
`origin/main` at audit start).

R11.6 implements a bounded cache of **native serialized KV sequence-state
snapshots** through forgeCORE's public safe API, charged to the existing
`SharedMemoryBudget`, and integrates snapshot restore into the real
`InferenceService::generate` path. It advances native inference by allowing a
compatible fresh native context (including after model/context unload/reload) to
restore a previously prefilled prefix instead of recomputing it.

This is **not** native paged attention and does **not** connect RAMforge's R11.5
host paged KV manager to native attention. forgeCORE at the pinned revision has
no public paged-KV block-table or external KV-buffer contract; that blocker is
documented precisely in
[`FORGECORE_CAPABILITY_AND_BLOCKERS.md`](FORGECORE_CAPABILITY_AND_BLOCKERS.md).

## 1. Mandatory initial audit

### 1.1 Repository and dependency state

- RAMforge `main` at `9374817`, worktree clean, `origin/main` matching.
- forgeCORE dependency is pinned by full immutable commit SHA in
  `Cargo.toml`/`Cargo.lock`:
  `forge-core = { git = "https://github.com/NeonMC23/forgeCORE.git", rev = "113d30febbec9542a14460d1033fd71aaea13908" }`.
- RAMforge has no direct dependency on `forge-sys`, `forge-staging`, llama.cpp
  or ggml. Only `ramforge-runtime` consumes `forge-core` through the existing
  `ForgeCoreModel` / `ForgeCoreSession` adapter.
- Pre-existing work preserved: R11.0 weight streaming, R11.2 expert cache, R11.3
  async streaming, R11.4 expert boundary/static placement, R11.5 host paged KV
  manager, existing ForgeCore adapter and CLI behavior.

### 1.2 What is genuinely connected to native inference

| Capability | Actual state at audit |
|---|---|
| ForgeCore model/context/decode/logits | Real native execution used by `InferenceService` and `ramforge run --backend forgecore` |
| R11.0 `WeightStreamingManager` | Host GGUF cache; benchmarked standalone; used as storage layer by expert cache; native dense execution still uses ForgeCore/libllama model mapping |
| R11.2 `ExpertCacheManager` | Real GGUF expert-slice cache; R11.4 bridge loads actual routed experts on native demand and can statically bind selected slices into native host slabs |
| R11.3 `AsyncWeightRuntime` | Real async storage-to-host worker engine; used by async expert API/benchmarks; not wired into live decode |
| R11.4 expert boundary | Native actual-routing demand callback and static host-slab binding validated on real DeepSeek; live decode demand windows load/pin RAMforge cache entries, but native `MUL_MAT_ID` consumes streamed slices only for pre-bound static slices; safe public API does not let `ExpertDemandHandler` call context binding from inside decode |
| R11.5 `KvCacheManager` | Bounded host paged KV manager; isolated from native attention because forgeCORE has no paged KV block/buffer contract |
| forgeCORE KV state snapshots | Public safe API exists (`seq_state_size`, `export_seq_state`, `import_seq_state`) but was not exposed by the RAMforge adapter or used by any runtime path |
| forgeCORE residency/page APIs | Used by CLI residency/observation/staging evidence; between-operation mapping page hints, not RAMforge-controlled weight streaming |

### 1.3 Evaluation of preferred directions

- **A — native weight streaming:** **Blocked on forgeCORE public API.** The
  pinned revision exposes model load/placement, mapping page hints and bounded
  `read_tensor_bytes`, but no dense tensor/layer buffer handoff into a live
  graph. RAMforge cannot supply streamed dense weight buffers to native compute
  without bypassing forgeCORE or modifying it.
- **B — live MoE expert execution:** **Partially connected; full dynamic
  streamed-expert consumption blocked on safe public API.** Static pre-decode
  binding works and is validated (R11.4). Native callback-scoped binding exists
  only at the native/raw-FFI layer; the safe `ExpertDemandHandler` trait receives
  no context/binding handle during decode, and binding outside the callback
  requires quiescence. Making `MUL_MAT_ID` consume RAMforge cache bytes for
  per-layer actual demand would require a new forgeCORE public callback-binding
  API.
- **D — paged KV native integration:** **Blocked on forgeCORE public API.**
  There is no native paged KV block table, external KV buffer override or paged
  attention kernel. Native KV is contiguous and context-owned. The supported
  native KV state interface is opaque sequence-state serialization, which is what
  R11.6 uses.
- **C — shared runtime memory orchestration / native context lifecycle:**
  **Achievable now and selected.** forgeCORE's stable sequence-state snapshot
  API was unused; wiring it through a bounded `SharedMemoryBudget` manager and
  the real `InferenceService` generation path creates a genuine native
  capability (cross-context/session prefix-state restore with exact baseline
  equivalence), respects the existing single memory ledger and has no
  unsupported backend assumptions.

## 2. Architecture and implementation

### 2.1 forgeCORE adapter additions (`forgecore.rs`)

`ForgeCoreSession` now exposes the pinned forgeCORE public sequence-state
surface (no raw FFI, no direct `forge-sys`):

- `seq_state_size(sequence) -> Result<u64, ForgeCoreAdapterError>`
- `export_seq_state(sequence) -> Result<forge_core::SeqState, ForgeCoreAdapterError>`
- `import_seq_state(sequence, &SeqState) -> Result<(), ForgeCoreAdapterError>`

Errors map to a new `ForgeCoreAdapterError::State(String)` domain. `SeqState`
is re-exported from `ramforge-runtime` for callers that need to handle native
snapshots directly. Existing `state_size`, `clear_kv`, `remove_kv_range` and
decode APIs are preserved.

### 2.2 Bounded native KV state cache (`native_kv_state.rs`)

Core types:

- `NativeKvStateConfig`: `max_bytes`, `max_entries` (1..=4096),
  `max_snapshot_bytes`, `min_prefix_tokens`, and reuses existing
  `KvEvictionPolicy` (`Reject` / `EvictUnreferencedLru`) rather than creating a
  parallel policy enum.
- `NativeKvContextKey`: conservative exact-match compatibility key containing
  model path/size/params/vocab/layer/embedding/head counts, effective context
  length, sequence max, requested KV types, KV unified mode and flash-attention
  mode. Snapshots are restored only when every field matches.
- `NativeKvStateCache`: thread-safe (`Mutex` state + `SharedMemoryBudget`)
  owner of entries, pending export reservations and statistics.
- `NativeKvStateLease<'_>`: pins one entry while a native import copies its
  bytes; pinned entries cannot be evicted, explicitly released or shut down.
- `NativeKvExportReservation<'_>`: RAII guard that reserves budget for a native
  export before `export_seq_state` allocates/copies bytes; dropping without
  `commit` releases the reservation.
- `NativeKvStateSnapshot`, `NativeKvStateStats`, `NativeKvStateAccountingCheck`,
  store/restore/release/reclaim/shutdown reports for diagnostics and evidence.

### 2.3 Ownership and lifetime

- Each entry owns an immutable `Arc<SeqState>` and `Arc<[u32]>` prefix token
  list plus a budget charge name. Snapshot bytes are never mutated.
- `store_from_session`:
  1. Computes the conservative context key.
  2. Queries native `seq_state_size(0)`.
  3. `reserve_export` validates prefix length/snapshot size, makes room
     (evicting LRU unpinned entries only under `EvictUnreferencedLru`), and
     reserves the budget charge **before** native export allocates bytes.
  4. Calls native `export_seq_state(0)` and commits the exact expected-size
     snapshot. Export failure or size mismatch drops the reservation and
     releases the charge.
- `lookup_prefix` finds the longest compatible cached prefix (bounded by
  `max_prefix_tokens`) and returns a lease that increments the entry pin count.
- `restore_to_session` clears the native context KV, imports the pinned
  snapshot into sequence 0, records success/failure, and on import failure
  clears the KV again so callers can safely fall back to a full prefill.
- `shutdown` refuses while leases or pending exports exist, otherwise drops all
  snapshots before releasing charges, is idempotent (`repeated=true` on repeat)
  and returns a structured report. `Drop` performs best-effort cleanup.
- Entry IDs are monotonic and never reused. Accounting verification checks every
  entry/pending charge and rejects stale `kv:native_state:*` names.

### 2.4 Shared budget integration

Charges use the existing KV convention:

```text
kv:native_state:{manager_id}:entry:{entry_id}
```

`shared_budget::classify_charge_name` already maps `kv:*` to
`BudgetCategory::KvCache`; no second ledger or category redesign was added.
`MemoryBudget` remains the sole accounting authority. The cache competes with
R11.0/R11.2/R11.3/R11.5 charges in the same budget when constructed with a
shared `Arc<SharedMemoryBudget>`; pressure from another tier can reject an
export or evict an unpinned snapshot (LRU policy), while pinned snapshots are
protected. Snapshot bytes are serialized KV bytes; native model/context/KV
allocations remain native-owned and are not claimed as RAMforge-managed memory.

### 2.5 InferenceService integration

`InferenceService` gains:

- `with_native_kv_state_cache(Arc<NativeKvStateCache>)` — share an externally
  owned cache across services/contexts;
- `with_native_kv_cache(NativeKvStateConfig)` — create an internal
  `SharedMemoryBudget` of `config.max_bytes` and attach the cache;
- `native_kv_state_cache()` — diagnostics accessor.

In `generate` (the standard generation path):

1. Existing in-session prefix reuse is computed as before.
2. If a native cache is attached, the longest compatible cached prefix is
   looked up. If it is longer than the in-session prefix, the context KV is
   cleared and the snapshot is imported; on success the prefix token count is
   reported as `prompt_reused_tokens`. On import failure the cache records the
   failure, the context KV is cleared and generation falls back to a full
   prefill (fail-open, output remains correct).
3. With a cache attached, prompt decoding is split so the prefix
   `prompt[..len-1]` is resident first: after that prefill, `store_from_session`
   snapshots the native prefix state; the final prompt token is then decoded to
   produce logits. Cache pressure/export failure is best-effort and never fails
   generation. If the exact cached prefix was just restored, redundant
   re-export is skipped.
4. Existing speculative/batched/continuous generation paths are unchanged and
   do not use the cache; this is documented as a scope limit.

## 3. forgeCORE interfaces consumed

Through the safe adapter only:

- `Context::{seq_state_size, export_seq_state, import_seq_state}`,
  `SeqState::{len, as_bytes, from_bytes}` (via `ForgeCoreSession`);
- `Context::memory().clear(true)` (via `ForgeCoreSession::clear_kv`);
- existing `ForgeCoreModel` load/options, `Context::open`, `BatchBuilder`/decode,
  `logits`, `synchronize`, metadata and effective context configuration used by
  the validation benchmark;
- `ModelLoadMode::MmapNoPrefetch` via existing adapter options in the benchmark.

No forgeCORE, forgeCORE native patch, llama.cpp/ggml, Studio or other
repository code was modified.

## 4. CLI usage and benchmark interpretation

New command:

```bash
ramforge kv native-state-bench MODEL \
  --prompt "The capital of France is" \
  --context 256 --threads 4 --max-tokens 4 --trials 3 \
  --ram 64MiB --max-entries 8 --max-snapshot 32MiB \
  --min-prefix-tokens 4 --no-repack --no-prefetch --json
```

It loads a real local model, runs one untimed warmup decode, stores one native
prefix snapshot, then runs `--trials` timed warm trials for:

- full-prompt single-batch baseline;
- split-prefill baseline (prefix then final prompt token, no cache);
- cached restore path (import snapshot then final prompt token);

and reports medians, per-trial samples, logit differences, greedy-token
equivalence, cache stats, accounting checks, shutdown report and budget
before/after cleanup.

Interpretation constraints:

- Snapshot export and model load are excluded from cached prompt-path timing;
  one untimed warmup precedes timed trials; OS page cache is not dropped.
- These are single-machine debug-build host observations with variable system
  noise, not controlled sustained inference throughput claims.
- The strict equivalence baseline is split prefill because native full-prompt
  batch and split-prefill kernels can differ numerically on some architectures
  (observed on DeepSeek below); greedy continuation is compared with both.
- Snapshots are native serialized KV cells, not R11.5 paged KV blocks; no native
  paged attention or GPU/VRAM KV transfer is claimed.

## 5. Real-model validation evidence

Raw machine-readable reports are in [`results/`](results/). All commands exited
0 and reported `verification_passed=true`, accounting true before/after
shutdown, zero active leases, and `budget_after_shutdown.used_bytes=0`.

### 5.1 Qwen2.5-1.5B-Instruct Q4_0 (CPU, 4 threads, context 256)

File: [`results/qwen1_5b_native_kv_state_restore.json`](results/qwen1_5b_native_kv_state_restore.json).

- Prompt tokenized to 5 tokens; 4-token prefix cached; snapshot 115,432 bytes.
- 3 warm trials after warmup; medians:
  - full-prompt baseline: 81.137 ms (samples 81.137 / 84.059 / 80.073 ms);
  - split baseline prefix/last: 58.826 ms / 38.014 ms, total 95.308 ms;
  - restore import: 0.342 ms (samples 0.447 / 0.342 / 0.255 ms);
  - cached last-token decode: 38.422 ms; cached prompt path 38.765 ms
    (samples 39.643 / 38.765 / 38.150 ms);
  - observed median cached-vs-split-prefill ratio: **2.46×** (single-machine
    warm observation, not a throughput guarantee).
- Equivalence: max abs logit diff vs full-prompt baseline `0.0`; vs split
  baseline `0.0`; greedy tokens equal to both:
  `[12095, 11, 323, 279]`.
- Cache: 1 entry, 115,432 bytes resident/peak, stores succeeded 1, lookups 3,
  hits 3, restores succeeded 3 / failed 0, active leases 0; shutdown released
  115,432 bytes; budget before 115,432 → after 0.

### 5.2 DeepSeek-Coder-V2-Lite-Instruct Q4_K_M (CPU, 4 threads, context 256)

File: [`results/deepseek_coder_v2_lite_native_kv_state_restore.json`](results/deepseek_coder_v2_lite_native_kv_state_restore.json).

- Prompt tokenized to 6 tokens; 5-token prefix cached; snapshot 1,383,132 bytes.
- 3 warm trials after warmup; medians:
  - full-prompt baseline: 235.800 ms (samples 235.800 / 273.758 / 235.440 ms);
  - split baseline prefix/last: 219.527 ms / 64.440 ms, total 283.970 ms;
  - restore import: 3.112 ms (samples 4.876 / 3.112 / 2.145 ms);
  - cached last-token decode: 99.110 ms; cached prompt path 102.222 ms
    (samples 111.785 / 102.222 / 73.852 ms);
  - observed median cached-vs-split-prefill ratio: **2.78×** (same caveats).
- Equivalence: greedy tokens equal to both baselines: `[8913, 13]`.
  Max abs logit diff vs split-prefill baseline `0.0`. Max abs logit diff vs
  full-prompt single-batch baseline was `0.5008788`, demonstrating native
  batch/kernel numeric ordering difference rather than snapshot corruption;
  this is why the strict equivalence baseline is same-schedule split prefill.
- Cache: 1 entry, 1,383,132 bytes resident/peak, stores succeeded 1, lookups 3,
  hits 3, restores succeeded 3 / failed 0, active leases 0; shutdown released
  1,383,132 bytes; budget before 1,383,132 → after 0.

### 5.3 Real-model integration tests

`crates/ramforge-runtime/tests/native_kv_state_real.rs` (opt-in, ignored by
default; requires `FORGE_TEST_MODEL`):

1. `native_sequence_snapshot_restore_matches_baseline_and_cleans_up` — real
   export/restore, strict split-baseline logits/greedy equivalence, shutdown
   cleanup.
2. `inference_service_restores_native_kv_state_across_context_lifecycle` —
   first `InferenceService` generates and stores a snapshot; service unloads;
   a fresh `InferenceService` (fresh model/context) restores the snapshot and
   produces identical greedy tokens with `prompt_reused_tokens > 0`.
3. `corrupt_cached_snapshot_falls_back_to_full_prefill_without_changing_output`
   — commits structurally corrupt snapshot bytes under a matching key; real
   service restore fails, falls back to full prefill, records
   `restores_failed=1`, preserves output equivalence and cleans accounting.

Both Qwen2.5-1.5B and DeepSeek-Coder-V2-Lite were run explicitly against these
tests; all 3 passed for each model (exit 0).

## 6. Tests and validation

- `native_kv_state` unit tests (8): config validation; reserve/commit budget
  charging and longest-prefix lookup; reservation drop and size-mismatch
  rollback; capacity/LRU eviction with pinned lease protection and Reject
  policy; shared-budget pressure with another runtime tier charge; prefix/size
  bounds; concurrent threads; default config.
- `inference_service` unit test: cache builder attachment/validation.
- Full workspace: **1,211 passed / 0 failed / 94 ignored** (`cargo test
  --workspace`, exit 0; includes 3 new ignored real-model tests).
- Targeted real-model tests: 3 passed on Qwen2.5-1.5B and 3 passed on
  DeepSeek-Coder-V2-Lite (explicitly run with `--ignored`).
- Clippy: `ramforge-runtime` and `ramforge-cli` exit 0; no new warnings in the
  new/modified code. One pre-existing `inference_service.rs` warning ("items
  after a test module") remains and is not caused by R11.6.
- `git diff --check`: clean.

## 7. Known limitations and remaining blockers

- **No native paged KV integration:** R11.5 paged KV blocks are not consumed by
  forgeCORE; native snapshots are opaque contiguous state bytes. The precise
  missing native contract is documented in the companion file.
- **No native weight streaming into live graphs:** dense model weights remain
  ForgeCore/native-owned; R11.0/R11.3 managers are not wired into native dense
  execution.
- **No dynamic streamed-expert consumption:** R11.4 static binding and live
  demand windows remain as delivered; safe public API lacks callback-scoped
  binding during decode.
- **No GPU/VRAM KV residency or transfer:** snapshots live in host RAM and are
  restored into native CPU/context KV; no device transfer or overlap is claimed.
- **In-memory only:** snapshots are not persisted to disk and are lost when the
  cache is dropped/shutdown; cross-process persistence is not implemented.
- **Conservative compatibility key:** includes model path/size/metadata and
  requested context geometry; identical architecture loaded from a different
  path or with different requested KV settings will not share snapshots even if
  native might accept them.
- **Scope of service integration:** only standard `generate` uses the cache;
  `generate_speculative`, `batched_generate`, `continuous_generate`, and direct
  CLI `run` loop are unchanged. Sequence id 0 only in service integration.
- **Native snapshot validation:** forgeCORE validates structure/model/cache
  geometry, not checksums of KV payload bytes; corrupt payload bytes inside
  valid headers could be accepted by native. RAMforge trusts native validation
  and clears on import error.
- **Best-effort caching in generation:** cache reserve/export failure does not
  fail generation; diagnostics count failures where they reach cache stats, but
  pre-reservation rejections (for example snapshot too large) are silent to the
  caller in the service path.
- **Performance evidence:** single-machine debug-build, warm-cache, short-prompt
  observations with system noise; not a sustained inference benchmark or a
  production speedup guarantee.

## 8. Recommended next milestone

**R11.7 — Native execution orchestration for streaming and MoE (requires a
forgeCORE public API update first):** add a safe public callback-scoped
expert-binding handoff (or equivalent demand callback context) and dense
weight/layer buffer handoff in forgeCORE, then wire R11.0 weight streaming,
R11.3 async runtime and R11.4 expert boundary into the live
`InferenceService`/CLI decode path with real consumption proofs. In parallel,
a RAMforge-only increment can extend the native KV state cache to
multi-sequence/continuous scheduling and persistent bounded checkpoints; native
paged KV remains blocked until forgeCORE exposes a block-table/buffer contract.
